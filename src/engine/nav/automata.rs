//! Four linear-guaranteed preorder-tape navigation evaluators:
//! 1. Interval-Frontier ASTA (`k` `u32` registers, 0 heap) for pure descendant chains.
//! 2. Bit-Parallel ASTA (`u64` masks, `O(depth)` stack, dead-subtree skips) for mixed `/`/`//`.
//! 3. Reverse-Preorder Sibling-Folding Stack Automaton (`O(N)`, `<= depth+1` frames) for `:has()`.
//! 4. Grust Staircase Pruning with L1-resident `TapeBitSet` deduplication.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::ir::nav::{HasScope, NavAxis};
use crate::model::{Node, NodeKind, NodeRole, hash_name16, node_ns};

use super::NavError;
use super::eval::EvalCtx;
use super::index::{ElementView, TapeBitSet, TapeIndex, is_vns};

pub(crate) const MAX_INTERVAL_STEPS: usize = 32;
pub(crate) const MAX_BITPAR_STEPS: usize = 64;

pub(crate) const BLOOM_TAG: u8 = 1 << 0;
pub(crate) const BLOOM_CLASS: u8 = 1 << 1;
pub(crate) const BLOOM_ID: u8 = 1 << 2;

#[inline(always)]
pub(crate) const fn bloom_bit(hash16: u16, salt: u16) -> u64 {
    let h = hash16 ^ salt;
    1u64 << (((h ^ (h >> 6)) as u32) & 63)
}

#[inline]
fn elem_bloom_bits(idx: &TapeIndex<'_, '_>, elem: u32, node: Node, flags: u8, html: bool) -> u64 {
    let mut bits = if (flags & BLOOM_TAG) != 0 {
        let h = node.name_hash16();
        let h = if h != 0 {
            h
        } else {
            hash_name16(idx.element_view(elem).local_name())
        };
        bloom_bit(h, 0)
    } else {
        0
    };
    if (flags & (BLOOM_CLASS | BLOOM_ID)) == 0 || node.attr_count() == 0 {
        return bits;
    }
    let (tape, nodes) = (idx.tape(), idx.tape().nodes());
    let (fc, ci) = (
        tape.first_content(elem),
        node.is_html_ns() || (html && node.ns_id() == node_ns::NONE),
    );
    for c in (elem as usize + 2..fc.saturating_sub(1)).step_by(2) {
        if let (Some(k), Some(v)) = (tape.raw_bytes(nodes[c]), tape.raw_bytes(nodes[c + 1])) {
            if (flags & BLOOM_CLASS) != 0
                && (k == b"class" || (ci && k.eq_ignore_ascii_case(b"class")))
            {
                for tok in v.split(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0C)) {
                    if !tok.is_empty() {
                        bits |= bloom_bit(hash_name16(tok), 0x5A3C);
                    }
                }
            } else if (flags & BLOOM_ID) != 0
                && (k == b"id" || (ci && k.eq_ignore_ascii_case(b"id")))
            {
                bits |= bloom_bit(hash_name16(v), 0xA5C3);
            }
        }
    }
    bits
}

/// 1. Interval-Frontier ASTA: pure descendant chain using `k` `u32` registers and 0 heap.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_interval_descendant_chain<F>(
    idx: &TapeIndex<'_, '_>,
    root_start: u32,
    root_end: u32,
    k: usize,
    steps: &mut usize,
    max_steps: usize,
    mut matches_step: F,
    out: &mut Vec<u32>,
) -> Result<(), NavError>
where
    F: FnMut(usize, u32) -> bool,
{
    debug_assert!((1..=MAX_INTERVAL_STEPS).contains(&k));
    let nodes = idx.tape().nodes();
    let end = (root_end as usize).min(nodes.len());
    let mut frontier = [0u32; MAX_INTERVAL_STEPS];
    frontier[0] = end as u32;
    for (i, &node) in nodes
        .iter()
        .enumerate()
        .take(end)
        .skip((root_start as usize).min(end))
    {
        *steps += 1;
        if *steps > max_steps {
            return Err(NavError::StepLimitExceeded);
        }
        if node.role() == Some(NodeRole::Key) || node.kind() == Some(NodeKind::Attr) {
            continue;
        }
        let (u, node_end) = (i as u32, idx.node_end(i as u32));
        for s in (0..k).rev() {
            if u < frontier[s] && matches_step(s, u) {
                if s + 1 == k {
                    out.push(u);
                } else {
                    frontier[s + 1] = frontier[s + 1].max(node_end);
                }
            }
        }
    }
    Ok(())
}

/// 2. Bit-Parallel ASTA: mixed `Child`/`Descendant` chains (`k <= 64`) with dead-subtree skips,
///    redundant-step & leaf-element pruning, inline `name_hash16`/`attr_count` screening, and
///    attribute-slot jumps (`first_content`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_bit_parallel_chain<F>(
    idx: &TapeIndex<'_, '_>,
    root: u32,
    axes: &[NavAxis],
    step_hashes: &[u16],
    needs_attr_mask: u64,
    all_elem: bool,
    steps: &mut usize,
    max_steps: usize,
    mut matches_step: F,
    out: &mut Vec<u32>,
) -> Result<(), NavError>
where
    F: FnMut(usize, u32) -> bool,
{
    let k = axes.len();
    debug_assert!((1..=MAX_BITPAR_STEPS).contains(&k));
    let nodes = idx.tape().nodes();
    if (root as usize) >= nodes.len() {
        return Ok(());
    }
    let root_end = idx.node_end(root) as usize;
    let last_bit = 1u64 << (k - 1);
    let mut is_desc = 0u64;
    for (s, &ax) in axes.iter().enumerate() {
        if matches!(ax, NavAxis::Descendant | NavAxis::DescendantOrSelf) {
            is_desc |= 1u64 << s;
        }
    }
    let mut stack: Vec<(usize, u64, u64)> = Vec::with_capacity(32);
    let (mut child_m, mut desc_m) = (if (is_desc & 1) == 0 { 1u64 } else { 0 }, is_desc & 1);
    let mut i = idx.first_content(root) as usize;
    while i < root_end {
        *steps += 1;
        if *steps > max_steps {
            return Err(NavError::StepLimitExceeded);
        }
        while let Some(&(end, pc, pd)) = stack.last() {
            if i >= end {
                child_m = pc;
                desc_m = pd;
                stack.pop();
            } else {
                break;
            }
        }
        let active = child_m | desc_m;
        let node = nodes[i];
        let node_end = if node.is_container() {
            (i + node.n() as usize).min(nodes.len())
        } else {
            i + 1
        };
        if active == 0 {
            i = node_end;
            continue;
        }
        if all_elem {
            if node.kind() != Some(NodeKind::Element) {
                if node.is_container() {
                    if desc_m == 0 {
                        i = node_end;
                    } else {
                        stack.push((node_end, child_m, desc_m));
                        child_m = 0;
                        i = idx.first_content(i as u32) as usize;
                    }
                } else {
                    i += 1;
                }
                continue;
            }
        } else if node.role() == Some(NodeRole::Key) || node.kind() == Some(NodeKind::Attr) {
            i += 1;
            continue;
        }
        let fc = if node.is_container() {
            idx.first_content(i as u32) as usize
        } else {
            node_end
        };
        let has_children = fc < node_end
            && !(all_elem && fc + 1 == node_end && nodes[fc].kind() != Some(NodeKind::Element));
        // Prune steps whose descendant successor is already active in `desc_m`, non-terminal steps
        // on childless leaves, and attr-requiring steps on attribute-free elements.
        let mut m = active & !(desc_m >> 1);
        if !has_children {
            m &= last_bit;
        }
        if all_elem && node.attr_count() == 0 {
            m &= !needs_attr_mask;
        }
        let (mut next_c, mut next_d) = (0u64, desc_m);
        if m != 0 {
            let nh = node.name_hash16();
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let sh = step_hashes[s];
                if sh != 0 && nh != 0 && nh != sh {
                    continue;
                }
                if matches_step(s, i as u32) {
                    if s + 1 == k {
                        out.push(i as u32);
                    } else {
                        let nb = 1u64 << (s + 1);
                        if (is_desc & nb) != 0 {
                            next_d |= nb;
                        } else {
                            next_c |= nb;
                        }
                    }
                }
            }
        }
        if has_children && (next_c | next_d) != 0 {
            stack.push((node_end, child_m, desc_m));
            child_m = next_c;
            desc_m = next_d;
            i = fc;
        } else {
            i = node_end;
        }
    }
    Ok(())
}

/// 2b. Rooted element DFS with per-frame `u64` cumulative ancestor tag/class/id bloom mask.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_ancestor_bloom_dfs<S, P>(
    ctx: &mut EvalCtx<'_, '_>,
    subj_h16: u16,
    req_mask: u64,
    bloom_flags: u8,
    mut matches_subject: S,
    mut eval_candidate: P,
    out: &mut Vec<u32>,
) -> Result<(), NavError>
where
    S: FnMut(&TapeIndex<'_, '_>, u32) -> bool,
    P: FnMut(&mut EvalCtx<'_, '_>, u32, bool) -> Result<bool, NavError>,
{
    let (idx, html) = (ctx.idx, ctx.html_mode);
    let nodes = idx.tape().nodes();
    if nodes.is_empty() {
        return Ok(());
    }
    let (root_end, mut stack) = (
        idx.node_end(0) as usize,
        Vec::<(usize, u64)>::with_capacity(32),
    );
    let mut anc = if nodes[0].kind() == Some(NodeKind::Element) {
        elem_bloom_bits(idx, 0, nodes[0], bloom_flags, html)
    } else {
        0
    };
    let mut i = idx.first_content(0) as usize;
    while i < root_end {
        ctx.charge_step()?;
        while let Some(&(end, prev)) = stack.last() {
            if i < end {
                break;
            }
            anc = prev;
            stack.pop();
        }
        let node = nodes[i];
        let node_end = if node.is_container() {
            (i + node.n() as usize).min(nodes.len())
        } else {
            i + 1
        };
        let is_elem = node.kind() == Some(NodeKind::Element);
        if is_elem {
            let nh = node.name_hash16();
            if (subj_h16 == 0 || nh == 0 || nh == subj_h16)
                && matches_subject(idx, i as u32)
                && eval_candidate(ctx, i as u32, (anc & req_mask) == req_mask)?
            {
                out.push(i as u32);
            }
        }
        if node.is_container() {
            let fc = idx.first_content(i as u32) as usize;
            if fc < node_end && !(fc + 1 == node_end && nodes[fc].kind() != Some(NodeKind::Element))
            {
                if is_elem {
                    let next = anc | elem_bloom_bits(idx, i as u32, node, bloom_flags, html);
                    if next != anc {
                        stack.push((node_end, anc));
                        anc = next;
                    }
                }
                i = fc;
                continue;
            }
        }
        i = node_end;
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct FoldFrame {
    parent: u32,
    left_idx: u32,
    any_child: bool,
    any_desc: bool,
    next_self: bool,
    after_self: bool,
}

/// 3. Reverse-Preorder Sibling-Folding Stack Automaton (`O(N)`, `<= depth + 1` frames) resolving
///    all 4 `:has()` scopes in one backward pass.
pub(crate) fn eval_relative_has_fold(
    idx: &TapeIndex<'_, '_>,
    scope: HasScope,
    target_hits: &TapeBitSet,
) -> TapeBitSet {
    let nodes = idx.tape().nodes();
    let n = nodes.len();
    let mut out = TapeBitSet::new(n);
    if n == 0 {
        return out;
    }
    let parents = idx.parents();
    let mut stack: Vec<FoldFrame> = Vec::with_capacity(32);
    let mut i = n;
    while i > 0 {
        i -= 1;
        let node = nodes[i];
        let next_is_pi = nodes
            .get(i + 1)
            .is_some_and(|nx| nx.kind() == Some(NodeKind::Pi));
        if node.kind() == Some(NodeKind::Attr)
            || (node.role() == Some(NodeRole::Key) && !next_is_pi)
        {
            continue;
        }
        if node.kind() == Some(NodeKind::Pi) && i > 0 && nodes[i - 1].role() == Some(NodeRole::Key)
        {
            continue;
        }
        let (u, u_parent) = (i as u32, parents[i]);
        let is_pi_key = node.role() == Some(NodeRole::Key) && next_is_pi;
        let (self_idx, end_u, is_elem, is_cont) = if is_pi_key {
            (u + 1, u + 2, false, false)
        } else {
            (
                u,
                idx.node_end(u),
                node.kind() == Some(NodeKind::Element),
                node.is_container(),
            )
        };
        let (mut child_hit, mut sub_hit) = (false, false);
        if is_cont {
            while let Some(&top) = stack.last() {
                if top.parent == u {
                    child_hit |= top.any_child;
                    sub_hit |= top.any_desc;
                    stack.pop();
                } else {
                    break;
                }
            }
        }
        let self_hit = target_hits.contains(self_idx as usize);
        let merge = stack
            .last()
            .is_some_and(|t| t.parent == u_parent && t.left_idx == end_u);
        let (ns, aself) = if merge {
            let t = stack.last().unwrap();
            (t.next_self, t.after_self)
        } else {
            (false, false)
        };
        if is_elem {
            let hit = match scope {
                HasScope::Descendant => sub_hit,
                HasScope::Child => child_hit,
                HasScope::NextSibling => ns,
                HasScope::SubsequentSibling => aself,
            };
            if hit {
                out.set(u as usize);
            }
        }
        let sub_or_self = self_hit | sub_hit;
        if merge {
            let t = stack.last_mut().unwrap();
            t.left_idx = u;
            t.any_child |= self_hit;
            t.any_desc |= sub_or_self;
            if is_elem {
                t.next_self = self_hit;
                t.after_self |= self_hit;
            }
        } else {
            stack.push(FoldFrame {
                parent: u_parent,
                left_idx: u,
                any_child: self_hit,
                any_desc: sub_or_self,
                next_self: is_elem && self_hit,
                after_self: is_elem && self_hit,
            });
        }
    }
    out
}

/// 4. Grust Staircase Pruning for `DedupDocOrder` bulk axes (`Descendant*`, `Ancestor*`, `Following`, `Preceding`).
pub(crate) fn eval_staircase_axis<F>(
    idx: &TapeIndex<'_, '_>,
    inputs: &[u32],
    axis: NavAxis,
    steps: &mut usize,
    max_steps: usize,
    mut matches_node: F,
    out: &mut Vec<u32>,
) -> Result<(), NavError>
where
    F: FnMut(u32) -> bool,
{
    let nodes = idx.tape().nodes();
    let n = nodes.len();
    if inputs.is_empty() || n == 0 {
        return Ok(());
    }
    let skip_slot = |u: usize| {
        nodes[u].role() == Some(NodeRole::Key) || nodes[u].kind() == Some(NodeKind::Attr)
    };
    let mut charge = || -> Result<(), NavError> {
        *steps += 1;
        if *steps > max_steps {
            Err(NavError::StepLimitExceeded)
        } else {
            Ok(())
        }
    };

    match axis {
        NavAxis::Descendant | NavAxis::DescendantOrSelf => {
            let inc_self = axis == NavAxis::DescendantOrSelf;
            let mut max_end = 0u32;
            let mut emitted_attr_or_vns = false;
            for &h in inputs {
                if is_vns(h) || idx.is_attr(h) {
                    charge()?;
                    if inc_self && matches_node(h) {
                        out.push(h);
                        emitted_attr_or_vns = true;
                    }
                    continue;
                }
                if h < max_end {
                    continue;
                }
                let end = idx.node_end(h);
                max_end = end;
                charge()?;
                if inc_self && matches_node(h) {
                    out.push(h);
                }
                for cur in (idx.first_content(h) as usize)..(end as usize) {
                    charge()?;
                    if !skip_slot(cur) && matches_node(cur as u32) {
                        out.push(cur as u32);
                    }
                }
            }
            if inputs.len() > 1 && emitted_attr_or_vns {
                idx.sort_dedup_doc_order(out);
            }
        }
        NavAxis::Ancestor | NavAxis::AncestorOrSelf => {
            let inc_self = axis == NavAxis::AncestorOrSelf;
            if let &[h] = inputs {
                let (mut vns_hit, mut cur) = (
                    None,
                    if inc_self && !is_vns(h) {
                        Some(h)
                    } else {
                        idx.parent_of(h)
                    },
                );
                if inc_self && is_vns(h) && matches_node(h) {
                    vns_hit = Some(h);
                }
                let start = out.len();
                while let Some(c) = cur {
                    charge()?;
                    if matches_node(c) {
                        out.push(c);
                    }
                    cur = idx.parent_of(c);
                }
                out[start..].reverse();
                out.extend(vns_hit);
                return Ok(());
            }
            let (mut seen, mut vns_hits) = (TapeBitSet::new(n), Vec::new());
            for &h in inputs {
                let mut cur = if inc_self && is_vns(h) {
                    if matches_node(h) {
                        vns_hits.push(h);
                    }
                    idx.parent_of(h)
                } else if inc_self {
                    Some(h)
                } else {
                    idx.parent_of(h)
                };
                while let Some(c) = cur {
                    charge()?;
                    if !seen.insert(c as usize) {
                        break;
                    }
                    cur = idx.parent_of(c);
                }
            }
            let mut tmp = Vec::new();
            seen.collect_into(&mut tmp);
            for c in tmp {
                if matches_node(c) {
                    out.push(c);
                }
            }
            if !vns_hits.is_empty() {
                out.extend(vns_hits);
                idx.sort_dedup_doc_order(out);
            }
        }
        NavAxis::Following => {
            // Attr/Namespace `following::` starts at `first_content(owner_elem)`, NOT `node_end(owner_elem)`!
            let min_start = inputs
                .iter()
                .map(|&h| {
                    idx.attr_or_vns_owner(h)
                        .map_or_else(|| idx.node_end(h), |o| idx.first_content(o))
                })
                .min()
                .unwrap_or(n as u32);
            for cur in (min_start as usize)..n {
                charge()?;
                if !skip_slot(cur) && matches_node(cur as u32) {
                    out.push(cur as u32);
                }
            }
        }
        NavAxis::Preceding => {
            // Grust Staircase Pruning: `Union_{h in inputs} preceding(h) == preceding(h_max)`
            // where `cur < bound` is a non-ancestor iff `node_end(cur) <= bound` (0 B sidecar).
            let bound = inputs
                .iter()
                .map(|&h| idx.attr_or_vns_owner(h).unwrap_or(h) as usize)
                .max()
                .unwrap_or(0);
            for cur in 0..bound {
                charge()?;
                if (idx.node_end(cur as u32) as usize) <= bound
                    && !skip_slot(cur)
                    && matches_node(cur as u32)
                {
                    out.push(cur as u32);
                }
            }
        }
        _ => {}
    }
    Ok(())
}
