//! Unified preorder-tape navigation evaluator dispatching fast paths to the 4 linear-guaranteed
//! automata, `DedupDocOrder` vs `PreserveList`, and RFC 9535 §2.7 normalized path tracking.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::nav::{
    HasScope, NavAxis, NavCmpOp, NavDialect, NavOp, NavPlan, NavPred, NavResultOrder, NodeTest,
    XPathFunc,
};
use crate::model::{NodeKind, NodeRole, hash_name16};

use super::automata::{
    BLOOM_CLASS, BLOOM_ID, BLOOM_TAG, MAX_BITPAR_STEPS, MAX_INTERVAL_STEPS, bloom_bit,
    eval_ancestor_bloom_dfs, eval_bit_parallel_chain, eval_interval_descendant_chain,
    eval_relative_has_fold, eval_staircase_axis,
};
use super::index::{TapeBitSet, TapeIndex, decode_node_str, is_vns, push_normalized_key};
use super::iregexp::{IRegexp, IRegexpScratch};
use super::pred::{
    XPathVal, eval_css_pred_single, eval_inline_step_pred, eval_json_pred, eval_xpath_expr,
    eval_xpath_pred, is_inline_step_pred, match_json_key, matches_node_test,
};
use super::{NavError, NavOptions, NavResult, NavValue};

pub(crate) struct EvalCtx<'a, 'src> {
    pub(crate) idx: &'a TapeIndex<'a, 'src>,
    pub(crate) steps: usize,
    pub(crate) max_steps: usize,
    pub(crate) html_mode: bool,
    pub(crate) quirks_mode: bool,
    pub(crate) has_cache: Vec<(HasScope, *const NavPlan, TapeBitSet)>,
    pub(crate) iregexp_cache: BTreeMap<String, Option<IRegexp>>,
    pub(crate) iregexp_scratch: IRegexpScratch,
    pub(crate) child_elems_cache: BTreeMap<u32, Vec<u32>>,
}

impl<'a, 'src> EvalCtx<'a, 'src> {
    #[inline(always)]
    pub(crate) fn charge_step(&mut self) -> Result<(), NavError> {
        self.steps += 1;
        if self.steps > self.max_steps {
            Err(NavError::StepLimitExceeded)
        } else {
            Ok(())
        }
    }

    /// Returns all direct `NodeKind::Element` children of `parent` in document order, cached per
    /// parent so structural pseudo-classes (`:nth-child`, `:first-child`, etc.) run in `O(K log K)`.
    pub(crate) fn child_elements(&mut self, parent: u32) -> Result<&[u32], NavError> {
        if !self.child_elems_cache.contains_key(&parent) {
            let nodes = self.idx.tape().nodes();
            let p_end = self.idx.node_end(parent);
            let mut kids = Vec::new();
            let mut cur = self.idx.first_content(parent);
            while cur < p_end {
                self.charge_step()?;
                if nodes[cur as usize].kind() == Some(NodeKind::Element) {
                    kids.push(cur);
                }
                cur = self.idx.node_end(cur);
            }
            self.child_elems_cache.insert(parent, kids);
        }
        Ok(self
            .child_elems_cache
            .get(&parent)
            .map_or(&[], Vec::as_slice))
    }
}

fn auto_step_ok(ax: NavAxis, t: &NodeTest, ps: &[NavPred], d: NavDialect) -> bool {
    matches!(ax, NavAxis::Child | NavAxis::Descendant)
        && !matches!(
            t,
            NodeTest::Key { .. } | NodeTest::Index(_) | NodeTest::Slice { .. }
        )
        && ps.iter().all(|p| is_inline_step_pred(p, d))
}

pub(crate) fn classify_strategy(plan: &NavPlan) -> &'static str {
    use NavOp as O;
    use NavPred as P;
    if plan.dialect == NavDialect::JsonPath
        || plan.order != NavResultOrder::DedupDocOrder
        || matches!(plan.ops.as_slice(), [O::EvalExpr(_)])
    {
        return "Eval";
    }
    let ops = plan.ops.strip_prefix(&[O::Root]).unwrap_or(&plan.ops);
    let (mut n, mut ad, mut ae, mut pr, mut ok) = (0usize, true, true, false, !ops.is_empty());
    for op in ops {
        match op {
            O::Step { axis, test } => {
                ok &= auto_step_ok(*axis, test, &[], plan.dialect);
                ad &= *axis == NavAxis::Descendant;
                ae &= matches!(test, NodeTest::Element(_));
                n += 1;
            }
            O::StepFiltered { axis, test, preds } => {
                ok &= auto_step_ok(*axis, test, preds, plan.dialect);
                ad &= *axis == NavAxis::Descendant;
                ae &= matches!(test, NodeTest::Element(_));
                pr |= !preds.is_empty();
                n += 1;
            }
            O::Filter(p) if n > 0 && is_inline_step_pred(p, plan.dialect) => pr = true,
            _ => ok = false,
        }
    }
    let auto = ok && n > 0 && !(n == 1 && !pr && !ae);
    let fold = plan.ops.iter().any(|o| match o {
        O::RelativeHas { .. } | O::Filter(P::RelativeHas { .. }) => true,
        O::Filter(P::Not(x)) => matches!(x.as_ref(), P::RelativeHas { .. }),
        O::StepFiltered { preds, .. } => preds.iter().any(|p| matches!(p, P::RelativeHas { .. })),
        _ => false,
    });
    let st = |o: &O| matches!(o, O::Step { axis, .. } | O::StepFiltered { axis, .. } if ((0x0666u16 >> (*axis as u8)) & 1) != 0);
    match () {
        _ if auto && ad && !pr && !ae && n <= MAX_INTERVAL_STEPS => "IntervalAsta",
        _ if auto && n <= MAX_BITPAR_STEPS => "BitParallelAsta",
        _ if fold => "SiblingFold",
        _ if plan.ops.iter().any(st) => "GrustStaircase",
        _ => "Eval",
    }
}

pub(crate) fn execute_plan(
    idx: &TapeIndex<'_, '_>,
    plan: &NavPlan,
    opts: &NavOptions,
) -> Result<NavResult, NavError> {
    let mut ctx = EvalCtx {
        idx,
        steps: 0,
        max_steps: opts.max_steps,
        html_mode: plan.html_mode || opts.html_mode,
        quirks_mode: plan.quirks_mode || opts.quirks_mode,
        has_cache: Vec::new(),
        iregexp_cache: BTreeMap::new(),
        iregexp_scratch: IRegexpScratch::new(),
        child_elems_cache: BTreeMap::new(),
    };
    if idx.is_empty() {
        return Ok(NavResult {
            value: NavValue::NodeSet(Vec::new()),
            normalized_paths: Vec::new(),
            display_suffix: plan.display_suffix.clone(),
        });
    }
    if plan.ops.len() == 1
        && let NavOp::EvalExpr(pred) = &plan.ops[0]
    {
        let value = match eval_xpath_expr(&mut ctx, 0, 1, 1, pred)? {
            XPathVal::NodeSet(ns) => NavValue::NodeSet(ns),
            XPathVal::Bool(b) => NavValue::Boolean(b),
            XPathVal::Num(n) => NavValue::Number(n),
            XPathVal::Str(s) => NavValue::String(s),
        };
        return Ok(NavResult {
            value,
            normalized_paths: Vec::new(),
            display_suffix: plan.display_suffix.clone(),
        });
    }
    if plan.dialect == NavDialect::JsonPath {
        let track = plan.track_normalized_paths || opts.track_normalized_paths;
        let mut nodes = vec![0u32];
        let mut paths = track.then(|| vec![String::from("$")]);
        eval_json_ops(&mut ctx, &mut nodes, paths.as_mut(), &plan.ops)?;
        return Ok(NavResult {
            value: NavValue::NodeSet(nodes),
            normalized_paths: paths.unwrap_or_default(),
            display_suffix: plan.display_suffix.clone(),
        });
    }
    Ok(NavResult {
        value: NavValue::NodeSet(eval_plan_from(&mut ctx, &[0], plan)?),
        normalized_paths: Vec::new(),
        display_suffix: plan.display_suffix.clone(),
    })
}

pub(crate) fn eval_plan_from(
    ctx: &mut EvalCtx<'_, '_>,
    start_nodes: &[u32],
    plan: &NavPlan,
) -> Result<Vec<u32>, NavError> {
    ctx.charge_step()?;
    if ctx.idx.is_empty()
        || (start_nodes.is_empty()
            && !matches!(plan.ops.first(), Some(NavOp::Root | NavOp::Union(_))))
    {
        return Ok(Vec::new());
    }
    if plan.dialect == NavDialect::JsonPath {
        let mut nodes = start_nodes.to_vec();
        eval_json_ops(ctx, &mut nodes, None, &plan.ops)?;
        return Ok(nodes);
    }
    if plan.order == NavResultOrder::DedupDocOrder {
        if let Some(fast) = try_automata_fast_path(ctx, start_nodes, plan)? {
            return Ok(fast);
        }
        if let Some(fast) = try_ancestor_bloom_fast_path(ctx, plan)? {
            return Ok(fast);
        }
    }
    eval_ops_from(ctx, start_nodes, &plan.ops, plan.dialect, plan.order)
}

fn eval_ops_from(
    ctx: &mut EvalCtx<'_, '_>,
    start_nodes: &[u32],
    ops: &[NavOp],
    dialect: NavDialect,
    order: NavResultOrder,
) -> Result<Vec<u32>, NavError> {
    let mut cur = start_nodes.to_vec();
    for op in ops {
        ctx.charge_step()?;
        if cur.is_empty() && !matches!(op, NavOp::Root | NavOp::Union(_)) {
            break;
        }
        cur = eval_op(ctx, &cur, op, dialect, order)?;
    }
    Ok(cur)
}

#[inline]
fn pred_needs_attr(pred: &NavPred) -> bool {
    match pred {
        NavPred::Class(_) | NavPred::Id(_) | NavPred::AttrMatch { .. } => true,
        NavPred::And(l, r) => pred_needs_attr(l) || pred_needs_attr(r),
        _ => false,
    }
}

fn pred_is_pos_free(pred: &NavPred) -> bool {
    match pred {
        NavPred::Bool(_)
        | NavPred::String(_)
        | NavPred::Null
        | NavPred::AttrMatch { .. }
        | NavPred::Query { .. }
        | NavPred::RelativeHas { .. } => true,
        NavPred::Not(e) => pred_is_pos_free(e),
        NavPred::And(l, r) | NavPred::Or(l, r) => pred_is_pos_free(l) && pred_is_pos_free(r),
        _ => false,
    }
}

fn extract_anc_bloom(pred: &NavPred, in_anc: bool, m: &mut u64, f: &mut u8) {
    match pred {
        NavPred::Class(c) if in_anc => {
            *m |= bloom_bit(hash_name16(c.as_bytes()), 0x5A3C);
            *f |= BLOOM_CLASS;
        }
        NavPred::Id(id) if in_anc => {
            *m |= bloom_bit(hash_name16(id.as_bytes()), 0xA5C3);
            *f |= BLOOM_ID;
        }
        NavPred::And(l, r) => {
            extract_anc_bloom(l, in_anc, m, f);
            extract_anc_bloom(r, in_anc, m, f);
        }
        NavPred::Query { plan, .. } if !in_anc => {
            let mut on_anc = false;
            for op in &plan.ops {
                let (ax, test, preds): (NavAxis, Option<&NodeTest>, &[NavPred]) = match op {
                    NavOp::Step { axis, test } => (*axis, Some(test), &[]),
                    NavOp::StepFiltered { axis, test, preds } => (*axis, Some(test), preds),
                    NavOp::Filter(p) if on_anc => {
                        (NavAxis::SelfNode, None, core::slice::from_ref(p))
                    }
                    _ => break,
                };
                if matches!(ax, NavAxis::Ancestor | NavAxis::Parent) {
                    on_anc = true;
                    if let Some(NodeTest::Element(nt)) = test
                        && nt.hash16 != 0
                    {
                        *m |= bloom_bit(nt.hash16, 0);
                        *f |= BLOOM_TAG;
                    }
                } else if ax != NavAxis::SelfNode {
                    break;
                }
                if on_anc {
                    for p in preds {
                        extract_anc_bloom(p, true, m, f);
                    }
                }
            }
        }
        _ => {}
    }
}

fn try_ancestor_bloom_fast_path(
    ctx: &mut EvalCtx<'_, '_>,
    plan: &NavPlan,
) -> Result<Option<Vec<u32>>, NavError> {
    let [NavOp::Root, first, rest @ ..] = plan.ops.as_slice() else {
        return Ok(None);
    };
    let (test, mut filters): (&NodeTest, Vec<&NavPred>) = match first {
        NavOp::Step {
            axis: NavAxis::Descendant,
            test,
        } if !rest.is_empty() => (test, Vec::new()),
        NavOp::StepFiltered {
            axis: NavAxis::Descendant,
            test,
            preds,
        } if !preds.is_empty() => (test, preds.iter().collect()),
        _ => return Ok(None),
    };
    let NodeTest::Element(nt) = test else {
        return Ok(None);
    };
    for op in rest {
        let NavOp::Filter(p) = op else {
            return Ok(None);
        };
        filters.push(p);
    }
    let dialect = plan.dialect;
    if dialect == NavDialect::XPath && !filters.iter().all(|p| pred_is_pos_free(p)) {
        return Ok(None);
    }
    let (mut pos_m, mut flags, mut neg) = (0u64, 0u8, None);
    for (fi, &f) in filters.iter().enumerate() {
        let (mut m, mut fl) = (0u64, 0u8);
        extract_anc_bloom(f, false, &mut m, &mut fl);
        if m != 0 {
            pos_m |= m;
            flags |= fl;
        } else if neg.is_none()
            && let NavPred::Not(inner) = f
        {
            extract_anc_bloom(inner, false, &mut m, &mut fl);
            if m != 0 {
                neg = Some((fi, m));
                flags |= fl;
            }
        }
    }
    let (req_mask, neg_idx) = match (pos_m, neg) {
        (m, _) if m != 0 => (m, usize::MAX),
        (_, Some((fi, m))) => (m, fi),
        _ => return Ok(None),
    };
    let mut out = Vec::new();
    eval_ancestor_bloom_dfs(
        ctx,
        nt.hash16,
        req_mask,
        flags,
        |idx, u| matches_node_test(idx, u, NavAxis::Descendant, test),
        |ctx, u, hit| {
            if neg_idx == usize::MAX && !hit {
                return Ok(false);
            }
            for (fi, &f) in filters.iter().enumerate() {
                if fi == neg_idx && !hit {
                    continue;
                }
                let ok = if dialect == NavDialect::Css {
                    eval_css_pred_single(ctx, u, f)?
                } else {
                    eval_xpath_pred(ctx, u, 1, 1, f)?
                };
                if !ok {
                    return Ok(false);
                }
            }
            Ok(true)
        },
        &mut out,
    )?;
    Ok(Some(out))
}

fn try_automata_fast_path(
    ctx: &mut EvalCtx<'_, '_>,
    start_nodes: &[u32],
    plan: &NavPlan,
) -> Result<Option<Vec<u32>>, NavError> {
    let (root, ops) = match plan.ops.first() {
        Some(NavOp::Root) => (0u32, &plan.ops[1..]),
        _ if start_nodes.len() == 1 && !is_vns(start_nodes[0]) => {
            (start_nodes[0], plan.ops.as_slice())
        }
        _ => return Ok(None),
    };
    if ops.is_empty() {
        return Ok(None);
    }
    let dialect = plan.dialect;
    let mut axes: Vec<NavAxis> = Vec::with_capacity(ops.len());
    let mut tests: Vec<&NodeTest> = Vec::with_capacity(ops.len());
    let mut step_hashes = [0u16; MAX_BITPAR_STEPS];
    let mut needs_attr_mask = 0u64;
    let mut preds_flat: Vec<&NavPred> = Vec::new();
    let mut pred_ranges: Vec<(usize, usize)> = Vec::with_capacity(ops.len());
    let (mut all_desc, mut all_elem, mut has_preds) = (true, true, false);
    for op in ops {
        let (axis, test, preds): (NavAxis, &NodeTest, &[NavPred]) = match op {
            NavOp::Step { axis, test } => (*axis, test, &[]),
            NavOp::StepFiltered { axis, test, preds } => (*axis, test, preds.as_slice()),
            NavOp::Filter(pred) if !axes.is_empty() && is_inline_step_pred(pred, dialect) => {
                has_preds = true;
                let s = axes.len() - 1;
                if s < MAX_BITPAR_STEPS && pred_needs_attr(pred) {
                    needs_attr_mask |= 1u64 << s;
                }
                preds_flat.push(pred);
                pred_ranges.last_mut().unwrap().1 += 1;
                continue;
            }
            _ => return Ok(None),
        };
        if !auto_step_ok(axis, test, preds, dialect) {
            return Ok(None);
        }
        let s = axes.len();
        if s < MAX_BITPAR_STEPS {
            if let NodeTest::Element(nt) = test {
                step_hashes[s] = nt.hash16;
            }
            if preds.iter().any(pred_needs_attr) {
                needs_attr_mask |= 1u64 << s;
            }
        }
        all_desc &= axis == NavAxis::Descendant;
        all_elem &= matches!(test, NodeTest::Element(_));
        has_preds |= !preds.is_empty();
        axes.push(axis);
        tests.push(test);
        let p0 = preds_flat.len();
        preds_flat.extend(preds.iter());
        pred_ranges.push((p0, preds_flat.len()));
    }
    if axes.is_empty() || (axes.len() == 1 && !has_preds && !all_elem) {
        return Ok(None);
    }
    let mut out = Vec::new();
    let idx = ctx.idx;
    if all_desc && !has_preds && !all_elem && axes.len() <= MAX_INTERVAL_STEPS {
        eval_interval_descendant_chain(
            idx,
            idx.first_content(root),
            idx.node_end(root),
            axes.len(),
            &mut ctx.steps,
            ctx.max_steps,
            |s, u| matches_node_test(idx, u, NavAxis::Descendant, tests[s]),
            &mut out,
        )?;
        return Ok(Some(out));
    }
    if axes.len() <= MAX_BITPAR_STEPS {
        let (html_mode, quirks_mode) = (ctx.html_mode, ctx.quirks_mode);
        eval_bit_parallel_chain(
            idx,
            root,
            &axes,
            &step_hashes[..axes.len()],
            needs_attr_mask,
            all_elem,
            &mut ctx.steps,
            ctx.max_steps,
            |s, u| {
                let (p0, p1) = pred_ranges[s];
                matches_node_test(idx, u, axes[s], tests[s])
                    && preds_flat[p0..p1]
                        .iter()
                        .all(|&p| eval_inline_step_pred(idx, u, p, dialect, html_mode, quirks_mode))
            },
            &mut out,
        )?;
        return Ok(Some(out));
    }
    Ok(None)
}

pub(crate) fn eval_relative_has_cached(
    ctx: &mut EvalCtx<'_, '_>,
    scope: HasScope,
    sub: &NavPlan,
) -> Result<usize, NavError> {
    let ptr = core::ptr::from_ref(sub);
    if let Some(pos) = ctx
        .has_cache
        .iter()
        .position(|(sc, p, _)| *sc == scope && core::ptr::eq(*p, ptr))
    {
        return Ok(pos);
    }
    let bs = eval_relative_has_bitset(ctx, scope, sub)?;
    let pos = ctx.has_cache.len();
    ctx.has_cache.push((scope, ptr, bs));
    Ok(pos)
}

pub(crate) fn eval_relative_has_contains(
    ctx: &mut EvalCtx<'_, '_>,
    scope: HasScope,
    sub: &NavPlan,
    handle: u32,
) -> Result<bool, NavError> {
    if is_vns(handle) {
        return Ok(false);
    }
    let cache_idx = eval_relative_has_cached(ctx, scope, sub)?;
    Ok(ctx.has_cache[cache_idx].2.contains(handle as usize))
}

fn eval_relative_has_bitset(
    ctx: &mut EvalCtx<'_, '_>,
    scope: HasScope,
    sub: &NavPlan,
) -> Result<TapeBitSet, NavError> {
    if let Some(folded) = try_fold_multi_step_has(ctx, scope, sub)? {
        return Ok(folded);
    }
    let nodes = ctx.idx.tape().nodes();
    let mut target_hits = TapeBitSet::new(nodes.len());
    for (i, &node) in nodes.iter().enumerate() {
        ctx.charge_step()?;
        if node.kind() == Some(NodeKind::Element) && matches_compound_ops(ctx, i as u32, &sub.ops)?
        {
            target_hits.set(i);
        }
    }
    Ok(eval_relative_has_fold(ctx.idx, scope, &target_hits))
}

fn try_fold_multi_step_has(
    ctx: &mut EvalCtx<'_, '_>,
    outer_scope: HasScope,
    sub: &NavPlan,
) -> Result<Option<TapeBitSet>, NavError> {
    if sub.ops.len() == 1
        && let NavOp::Union(branches) = &sub.ops[0]
    {
        let mut combined = TapeBitSet::new(ctx.idx.len());
        for b in branches {
            let cache_idx = eval_relative_has_cached(ctx, outer_scope, b)?;
            combined.union_with(&ctx.has_cache[cache_idx].2);
        }
        return Ok(Some(combined));
    }
    let mut segs: Vec<(Option<HasScope>, Vec<&NavOp>)> = Vec::new();
    let mut cur_ops: Vec<&NavOp> = Vec::new();
    let mut cur_scope: Option<HasScope> = None;
    for op in &sub.ops {
        let next_sc = match op {
            NavOp::Step {
                axis: NavAxis::SelfNode,
                ..
            }
            | NavOp::Filter(_)
            | NavOp::RelativeHas { .. } => {
                cur_ops.push(op);
                continue;
            }
            NavOp::Step {
                axis: NavAxis::Child,
                ..
            } => HasScope::Child,
            NavOp::Step {
                axis: NavAxis::Descendant,
                ..
            } => HasScope::Descendant,
            NavOp::Step {
                axis: NavAxis::FollowingSibling,
                ..
            } => HasScope::SubsequentSibling,
            NavOp::NextElemSibling(_) => HasScope::NextSibling,
            _ => return Ok(None),
        };
        if !cur_ops.is_empty() {
            segs.push((cur_scope, core::mem::take(&mut cur_ops)));
        }
        cur_scope = Some(next_sc);
        cur_ops.push(op);
    }
    if !cur_ops.is_empty() {
        segs.push((cur_scope, cur_ops));
    }
    if segs.len() <= 1 && segs.first().is_none_or(|(sc, _)| sc.is_none()) {
        return Ok(None);
    }

    let nodes = ctx.idx.tape().nodes();
    let mut active = TapeBitSet::new(nodes.len());
    for (seg_idx, (incoming, ops)) in segs.iter().enumerate().rev() {
        let mut hits = TapeBitSet::new(nodes.len());
        for (i, &node) in nodes.iter().enumerate() {
            ctx.charge_step()?;
            if node.kind() != Some(NodeKind::Element)
                || (seg_idx + 1 < segs.len() && !active.contains(i))
            {
                continue;
            }
            if ops.iter().try_fold(true, |ok, op| {
                if !ok {
                    return Ok(false);
                }
                match op {
                    NavOp::Step { test, .. } | NavOp::NextElemSibling(test) => {
                        Ok(matches_node_test(ctx.idx, i as u32, NavAxis::Child, test))
                    }
                    NavOp::Filter(p) => eval_css_pred_single(ctx, i as u32, p),
                    NavOp::RelativeHas { scope, sub } => {
                        eval_relative_has_contains(ctx, *scope, sub, i as u32)
                    }
                    _ => Ok(true),
                }
            })? {
                hits.set(i);
            }
        }
        if seg_idx == 0 {
            if let Some(inc) = incoming {
                let inner = eval_relative_has_fold(ctx.idx, *inc, &hits);
                active = eval_relative_has_fold(ctx.idx, outer_scope, &inner);
            } else {
                active = eval_relative_has_fold(ctx.idx, outer_scope, &hits);
            }
        } else {
            let fold_sc = incoming.unwrap_or(HasScope::Descendant);
            active = eval_relative_has_fold(ctx.idx, fold_sc, &hits);
        }
    }
    Ok(Some(active))
}

fn matches_compound_ops(
    ctx: &mut EvalCtx<'_, '_>,
    elem: u32,
    ops: &[NavOp],
) -> Result<bool, NavError> {
    for (i, op) in ops.iter().enumerate() {
        let ok = match op {
            NavOp::Step {
                axis: NavAxis::SelfNode,
                test,
            } => matches_node_test(ctx.idx, elem, NavAxis::SelfNode, test),
            NavOp::Filter(p) => eval_css_pred_single(ctx, elem, p)?,
            NavOp::RelativeHas { scope, sub } => {
                eval_relative_has_contains(ctx, *scope, sub, elem)?
            }
            NavOp::Union(branches) => {
                let mut any = false;
                for b in branches {
                    if matches_compound_ops(ctx, elem, &b.ops)? {
                        any = true;
                        break;
                    }
                }
                any
            }
            _ => {
                return Ok(!eval_ops_from(
                    ctx,
                    &[elem],
                    &ops[i..],
                    NavDialect::Css,
                    NavResultOrder::DedupDocOrder,
                )?
                .is_empty());
            }
        };
        if !ok {
            return Ok(false);
        }
    }
    Ok(true)
}

fn eval_op(
    ctx: &mut EvalCtx<'_, '_>,
    cur: &[u32],
    op: &NavOp,
    dialect: NavDialect,
    order: NavResultOrder,
) -> Result<Vec<u32>, NavError> {
    match op {
        NavOp::Root => Ok(vec![0]),
        NavOp::Step { axis, test } => eval_step(ctx, cur, *axis, test, dialect, order),
        NavOp::StepFiltered { axis, test, preds } => {
            eval_xpath_step_filtered(ctx, cur, *axis, test, preds)
        }
        NavOp::NextElemSibling(test) => {
            let nodes = ctx.idx.tape().nodes();
            let mut out = Vec::new();
            for &h in cur {
                ctx.charge_step()?;
                if is_vns(h) || ctx.idx.is_attr(h) {
                    continue;
                }
                let Some(p) = ctx.idx.parent_of(h) else {
                    continue;
                };
                let (mut c, p_end) = (ctx.idx.node_end(h), ctx.idx.node_end(p));
                while c < p_end {
                    if nodes[c as usize].kind() == Some(NodeKind::Element) {
                        if matches_node_test(ctx.idx, c, NavAxis::FollowingSibling, test) {
                            out.push(c);
                        }
                        break;
                    }
                    c = ctx.idx.node_end(c);
                }
            }
            if order == NavResultOrder::DedupDocOrder {
                ctx.idx.sort_dedup_doc_order(&mut out);
            }
            Ok(out)
        }
        NavOp::Filter(pred) => eval_filter(ctx, cur, pred, dialect),
        NavOp::Union(branches) => {
            let mut out = Vec::new();
            for b in branches {
                out.extend(eval_plan_from(ctx, cur, b)?);
            }
            if order == NavResultOrder::DedupDocOrder {
                ctx.idx.sort_dedup_doc_order(&mut out);
            }
            Ok(out)
        }
        NavOp::DescendantApply(_) | NavOp::JsonFilterChildren(_) => Ok(Vec::new()),
        NavOp::RelativeHas { scope, sub } => {
            let cache_idx = eval_relative_has_cached(ctx, *scope, sub)?;
            let hits = &ctx.has_cache[cache_idx].2;
            Ok(cur
                .iter()
                .copied()
                .filter(|&h| !is_vns(h) && hits.contains(h as usize))
                .collect())
        }
        NavOp::EvalExpr(pred) => {
            let mut out = Vec::new();
            let last = cur.len();
            for (i, &h) in cur.iter().enumerate() {
                match eval_xpath_expr(ctx, h, i + 1, last, pred)? {
                    XPathVal::NodeSet(ns) => out.extend(ns),
                    _ => {
                        return Err(NavError::TypeError("path expression requires a node-set"));
                    }
                }
            }
            if order == NavResultOrder::DedupDocOrder {
                ctx.idx.sort_dedup_doc_order(&mut out);
            }
            Ok(out)
        }
    }
}

fn eval_filter(
    ctx: &mut EvalCtx<'_, '_>,
    cur: &[u32],
    pred: &NavPred,
    dialect: NavDialect,
) -> Result<Vec<u32>, NavError> {
    if cur.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(cur.len());
    if dialect == NavDialect::Css {
        for &h in cur {
            if eval_css_pred_single(ctx, h, pred)? {
                out.push(h);
            }
        }
    } else {
        let last = cur.len();
        for (i, &h) in cur.iter().enumerate() {
            if eval_xpath_pred(ctx, h, i + 1, last, pred)? {
                out.push(h);
            }
        }
    }
    Ok(out)
}

fn eval_step(
    ctx: &mut EvalCtx<'_, '_>,
    cur: &[u32],
    axis: NavAxis,
    test: &NodeTest,
    _dialect: NavDialect,
    order: NavResultOrder,
) -> Result<Vec<u32>, NavError> {
    let mut out = Vec::new();
    if order == NavResultOrder::DedupDocOrder
        && matches!(
            axis,
            NavAxis::Descendant
                | NavAxis::DescendantOrSelf
                | NavAxis::Ancestor
                | NavAxis::AncestorOrSelf
                | NavAxis::Following
                | NavAxis::Preceding
        )
    {
        eval_staircase_axis(
            ctx.idx,
            cur,
            axis,
            &mut ctx.steps,
            ctx.max_steps,
            |u| matches_node_test(ctx.idx, u, axis, test),
            &mut out,
        )?;
        return Ok(out);
    }
    let nodes = ctx.idx.tape().nodes();
    for &h in cur {
        ctx.charge_step()?;
        match axis {
            NavAxis::SelfNode => {
                if matches_node_test(ctx.idx, h, axis, test) {
                    out.push(h);
                }
            }
            NavAxis::Parent => {
                if let Some(p) = ctx.idx.parent_of(h)
                    && matches_node_test(ctx.idx, p, axis, test)
                {
                    out.push(p);
                }
            }
            NavAxis::Child | NavAxis::FollowingSibling => {
                if is_vns(h) || ctx.idx.is_attr(h) {
                    continue;
                }
                let (mut c, end) = if axis == NavAxis::Child {
                    (ctx.idx.first_content(h), ctx.idx.node_end(h))
                } else {
                    let Some(p) = ctx.idx.parent_of(h) else {
                        continue;
                    };
                    (ctx.idx.node_end(h), ctx.idx.node_end(p))
                };
                while c < end {
                    ctx.charge_step()?;
                    let val = if nodes[c as usize].role() == Some(NodeRole::Key)
                        && (c as usize + 1) < nodes.len()
                    {
                        c + 1
                    } else {
                        c
                    };
                    if matches_node_test(ctx.idx, val, axis, test) {
                        out.push(val);
                    }
                    c = ctx.idx.node_end(val);
                }
            }
            NavAxis::Attribute => {
                if !is_vns(h)
                    && nodes.get(h as usize).and_then(|n| n.kind()) == Some(NodeKind::Element)
                {
                    let (mut c, fc) = (h + 2, ctx.idx.first_content(h));
                    while c + 1 < fc {
                        ctx.charge_step()?;
                        if matches_node_test(ctx.idx, c + 1, axis, test) {
                            out.push(c + 1);
                        }
                        c += 2;
                    }
                }
            }
            NavAxis::Namespace => {
                if !is_vns(h) {
                    let mut vns = Vec::new();
                    ctx.idx.namespaces_of(h, &mut vns);
                    for vh in vns {
                        ctx.charge_step()?;
                        if matches_node_test(ctx.idx, vh, axis, test) {
                            out.push(vh);
                        }
                    }
                }
            }
            NavAxis::PrecedingSibling => {
                let mut sibs = Vec::new();
                ctx.idx.collect_preceding_siblings_doc_order(h, &mut sibs);
                for s in sibs {
                    ctx.charge_step()?;
                    if matches_node_test(ctx.idx, s, axis, test) {
                        out.push(s);
                    }
                }
            }
            _ => eval_staircase_axis(
                ctx.idx,
                &[h],
                axis,
                &mut ctx.steps,
                ctx.max_steps,
                |u| matches_node_test(ctx.idx, u, axis, test),
                &mut out,
            )?,
        }
    }
    if order == NavResultOrder::DedupDocOrder {
        ctx.idx.sort_dedup_doc_order(&mut out);
    }
    Ok(out)
}

#[inline]
fn reverse_pos_kind(pred: &NavPred) -> Option<bool> {
    let is_fn = |p: &NavPred, f: XPathFunc| matches!(p, NavPred::XPathFunc(x, a) if *x == f && a.is_empty());
    let is_one = |p: &NavPred| matches!(p, NavPred::Int(1) | NavPred::Number(1.0));
    if is_one(pred) {
        Some(false)
    } else if is_fn(pred, XPathFunc::Last) {
        Some(true)
    } else if let NavPred::CmpXPath(NavCmpOp::Eq, l, r) = pred {
        if (is_fn(l, XPathFunc::Position) && is_one(r))
            || (is_fn(r, XPathFunc::Position) && is_one(l))
        {
            Some(false)
        } else if (is_fn(l, XPathFunc::Position) && is_fn(r, XPathFunc::Last))
            || (is_fn(r, XPathFunc::Position) && is_fn(l, XPathFunc::Last))
        {
            Some(true)
        } else {
            None
        }
    } else {
        None
    }
}

fn eval_reverse_pos_fast(
    ctx: &mut EvalCtx<'_, '_>,
    h: u32,
    axis: NavAxis,
    test: &NodeTest,
    want_last: bool,
) -> Result<Option<u32>, NavError> {
    let (idx, nodes) = (ctx.idx, ctx.idx.tape().nodes());
    match (axis, want_last) {
        (NavAxis::PrecedingSibling, false) => {
            let mut walk = h;
            while let Some(sib) = idx.prev_sibling(walk) {
                ctx.charge_step()?;
                if matches_node_test(idx, sib, axis, test) {
                    return Ok(Some(sib));
                }
                walk = sib;
            }
            Ok(None)
        }
        (NavAxis::PrecedingSibling, true) => {
            let Some(p) = (!is_vns(h) && h > 0 && !idx.is_attr(h))
                .then(|| idx.parent_of(h))
                .flatten()
            else {
                return Ok(None);
            };
            let first = idx.first_content(p);
            let paired = matches!(nodes[p as usize].kind(), Some(NodeKind::Object))
                || nodes[h as usize].kind() == Some(NodeKind::Pi);
            let stop =
                if paired && h > first && nodes[(h - 1) as usize].role() == Some(NodeRole::Key) {
                    h - 1
                } else {
                    h
                };
            let mut cur = first;
            while cur < stop {
                ctx.charge_step()?;
                let val = if nodes[cur as usize].role() == Some(NodeRole::Key)
                    && (cur as usize + 1) < nodes.len()
                {
                    cur + 1
                } else {
                    cur
                };
                if matches_node_test(idx, val, axis, test) {
                    return Ok(Some(val));
                }
                cur = idx.node_end(val);
            }
            Ok(None)
        }
        (NavAxis::Preceding, _) => {
            let bound = idx.attr_or_vns_owner(h).unwrap_or(h);
            let check = |cur: u32| {
                let n = nodes[cur as usize];
                idx.node_end(cur) <= bound
                    && n.role() != Some(NodeRole::Key)
                    && n.kind() != Some(NodeKind::Attr)
                    && matches_node_test(idx, cur, axis, test)
            };
            if want_last {
                for cur in 0..bound {
                    ctx.charge_step()?;
                    if check(cur) {
                        return Ok(Some(cur));
                    }
                }
            } else {
                for cur in (0..bound).rev() {
                    ctx.charge_step()?;
                    if check(cur) {
                        return Ok(Some(cur));
                    }
                }
            }
            Ok(None)
        }
        (NavAxis::Ancestor | NavAxis::AncestorOrSelf, _) => {
            let mut cur = if axis == NavAxis::AncestorOrSelf {
                Some(h)
            } else {
                idx.parent_of(h)
            };
            let mut hit = None;
            while let Some(c) = cur {
                ctx.charge_step()?;
                if matches_node_test(idx, c, axis, test) {
                    if !want_last {
                        return Ok(Some(c));
                    }
                    hit = Some(c);
                }
                cur = idx.parent_of(c);
            }
            Ok(hit)
        }
        _ => Ok(None),
    }
}

fn eval_xpath_step_filtered(
    ctx: &mut EvalCtx<'_, '_>,
    cur: &[u32],
    axis: NavAxis,
    test: &NodeTest,
    preds: &[NavPred],
) -> Result<Vec<u32>, NavError> {
    let mut out = Vec::new();
    let rev_pos = axis
        .is_reverse()
        .then(|| preds.first().and_then(reverse_pos_kind))
        .flatten();
    for &h in cur {
        let (mut nodes, pred_start) = if let Some(want_last) = rev_pos {
            (
                eval_reverse_pos_fast(ctx, h, axis, test, want_last)?
                    .into_iter()
                    .collect(),
                1,
            )
        } else {
            let mut n = eval_step(
                ctx,
                &[h],
                axis,
                test,
                NavDialect::XPath,
                NavResultOrder::DedupDocOrder,
            )?;
            if axis.is_reverse() {
                n.reverse();
            }
            (n, 0)
        };
        for pred in &preds[pred_start..] {
            let last = nodes.len();
            let mut next = Vec::with_capacity(last);
            for (i, &c) in nodes.iter().enumerate() {
                if eval_xpath_pred(ctx, c, i + 1, last, pred)? {
                    next.push(c);
                }
            }
            nodes = next;
            if nodes.is_empty() {
                break;
            }
        }
        out.extend(nodes);
    }
    if cur.len() > 1 || axis.is_reverse() {
        ctx.idx.sort_dedup_doc_order(&mut out);
    }
    Ok(out)
}

fn slice_indices(len: usize, start: Option<i64>, end: Option<i64>, step: i64) -> Vec<usize> {
    if step == 0 || len == 0 {
        return Vec::new();
    }
    let len_i = len as i128;
    let norm = |v: i64| {
        let vi = i128::from(v);
        if vi >= 0 { vi } else { len_i + vi }
    };
    let (mut out, st) = (Vec::new(), i128::from(step));
    if step > 0 {
        let (mut i, e) = (
            norm(start.unwrap_or(0)).clamp(0, len_i),
            norm(end.unwrap_or(len as i64)).clamp(0, len_i),
        );
        while i < e {
            out.push(i as usize);
            i += st;
        }
    } else {
        let (mut i, e) = (
            start.map_or(len_i - 1, norm).clamp(-1, len_i - 1),
            end.map_or(-1, norm).clamp(-1, len_i - 1),
        );
        while i > e {
            out.push(i as usize);
            i += st;
        }
    }
    out
}

/// Unified JSON child step emitter serving both plain evaluation (`path = None`) and RFC 9535
/// §2.7 normalized path tracking (`path = Some(base)`).
fn emit_json_step(
    idx: &TapeIndex<'_, '_>,
    h: u32,
    path: Option<&str>,
    test: &NodeTest,
    mut emit: impl FnMut(u32, Option<String>),
) {
    let tape = idx.tape();
    let nodes = tape.nodes();
    let Some(&n) = nodes.get(h as usize) else {
        return;
    };
    let end = idx.node_end(h) as usize;
    let mk_key_path = |k: &str| {
        path.map(|p| {
            let mut s = String::from(p);
            push_normalized_key(&mut s, k);
            s
        })
    };
    let mk_idx_path = |i: usize| path.map(|p| format!("{p}[{i}]"));
    match (n.kind(), test) {
        (Some(NodeKind::Object), NodeTest::Key { name, hash16 }) => {
            let mut c = h as usize + 1;
            while c + 1 < end {
                let v = (c + 1) as u32;
                if match_json_key(tape, nodes[c], name, *hash16) {
                    emit(v, mk_key_path(name));
                }
                c = idx.node_end(v) as usize;
            }
        }
        (Some(NodeKind::Array), NodeTest::Index(k)) => {
            let len = tape.container_len(h).unwrap_or(0) as i64;
            let norm = if *k >= 0 { *k } else { len + *k };
            if norm < 0 || norm >= len {
                return;
            }
            let target = norm as usize;
            if tape.is_all_scalar_array(h) {
                emit(h + 1 + target as u32, mk_idx_path(target));
                return;
            }
            let mut c = h as usize + 1;
            for pos in 0..=target {
                if pos == target {
                    emit(c as u32, mk_idx_path(target));
                    return;
                }
                c = idx.node_end(c as u32) as usize;
            }
        }
        (
            Some(NodeKind::Array),
            NodeTest::Slice {
                start,
                end: e,
                step,
            },
        ) => {
            let len = tape.container_len(h).unwrap_or(0) as usize;
            let indices = slice_indices(len, *start, *e, *step);
            if indices.is_empty() {
                return;
            }
            if tape.is_all_scalar_array(h) {
                for pos in indices {
                    emit(h + 1 + pos as u32, mk_idx_path(pos));
                }
                return;
            }
            let (mut items, mut c) = (Vec::with_capacity(len), h as usize + 1);
            while c < end {
                items.push(c as u32);
                c = idx.node_end(c as u32) as usize;
            }
            for pos in indices {
                if let Some(&id) = items.get(pos) {
                    emit(id, mk_idx_path(pos));
                }
            }
        }
        (Some(NodeKind::Object), NodeTest::Any) => {
            let mut c = h as usize + 1;
            while c + 1 < end {
                let v = (c + 1) as u32;
                emit(
                    v,
                    path.map(|p| {
                        let mut s = String::from(p);
                        push_normalized_key(&mut s, &decode_node_str(tape, nodes[c]));
                        s
                    }),
                );
                c = idx.node_end(v) as usize;
            }
        }
        (Some(NodeKind::Array), NodeTest::Any) => {
            let (mut c, mut i) = (h as usize + 1, 0usize);
            while c < end {
                emit(c as u32, mk_idx_path(i));
                c = idx.node_end(c as u32) as usize;
                i += 1;
            }
        }
        _ => {}
    }
}

/// Unified JSONPath evaluator serving both plain evaluation (`paths = None`, zero `String`
/// allocations) and RFC 9535 §2.7 normalized path tracking (`paths = Some(...)`).
fn eval_json_ops(
    ctx: &mut EvalCtx<'_, '_>,
    cur: &mut Vec<u32>,
    mut paths: Option<&mut Vec<String>>,
    ops: &[NavOp],
) -> Result<(), NavError> {
    for op in ops {
        ctx.charge_step()?;
        if cur.is_empty() && !matches!(op, NavOp::Root | NavOp::Union(_)) {
            break;
        }
        let mut next_nodes = Vec::new();
        let mut next_paths = paths.as_ref().map(|_| Vec::new());
        match op {
            NavOp::Root => {
                next_nodes.push(0);
                if let Some(np) = next_paths.as_mut() {
                    np.push(String::from("$"));
                }
            }
            NavOp::Step { test, .. } => {
                for (i, &h) in cur.iter().enumerate() {
                    ctx.charge_step()?;
                    let p = paths.as_deref().map(|ps| ps[i].as_str());
                    emit_json_step(ctx.idx, h, p, test, |c, cp| {
                        next_nodes.push(c);
                        if let (Some(np), Some(s)) = (next_paths.as_mut(), cp) {
                            np.push(s);
                        }
                    });
                }
            }
            NavOp::Union(branches) => {
                for (i, &h) in cur.iter().enumerate() {
                    for b in branches {
                        let mut sub_n = vec![h];
                        let mut sub_p = paths.as_deref().map(|ps| vec![ps[i].clone()]);
                        eval_json_ops(ctx, &mut sub_n, sub_p.as_mut(), &b.ops)?;
                        next_nodes.extend(sub_n);
                        if let (Some(np), Some(sp)) = (next_paths.as_mut(), sub_p) {
                            np.extend(sp);
                        }
                    }
                }
            }
            NavOp::JsonFilterChildren(pred) => {
                if let Some(cur_paths) = paths.as_deref() {
                    let np = next_paths.as_mut().unwrap();
                    let (mut kids_n, mut kids_p) = (Vec::new(), Vec::new());
                    for (i, &h) in cur.iter().enumerate() {
                        kids_n.clear();
                        kids_p.clear();
                        emit_json_step(
                            ctx.idx,
                            h,
                            Some(cur_paths[i].as_str()),
                            &NodeTest::Any,
                            |c, cp| {
                                kids_n.push(c);
                                if let Some(s) = cp {
                                    kids_p.push(s);
                                }
                            },
                        );
                        for (ki, &c) in kids_n.iter().enumerate() {
                            if eval_json_pred(ctx, c, pred)? {
                                next_nodes.push(c);
                                np.push(core::mem::take(&mut kids_p[ki]));
                            }
                        }
                    }
                } else {
                    let nodes = ctx.idx.tape().nodes();
                    for &h in cur.iter() {
                        let Some(&n) = nodes.get(h as usize) else {
                            continue;
                        };
                        let end = ctx.idx.node_end(h) as usize;
                        match n.kind() {
                            Some(NodeKind::Array) => {
                                let mut c = h as usize + 1;
                                while c < end {
                                    let cid = c as u32;
                                    if eval_json_pred(ctx, cid, pred)? {
                                        next_nodes.push(cid);
                                    }
                                    c = ctx.idx.node_end(cid) as usize;
                                }
                            }
                            Some(NodeKind::Object) => {
                                let mut c = h as usize + 1;
                                while c + 1 < end {
                                    let v = (c + 1) as u32;
                                    if eval_json_pred(ctx, v, pred)? {
                                        next_nodes.push(v);
                                    }
                                    c = ctx.idx.node_end(v) as usize;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            NavOp::DescendantApply(branches) => {
                if let Some(cur_paths) = paths.as_deref() {
                    let np = next_paths.as_mut().unwrap();
                    for (&root, root_p) in cur.iter().zip(cur_paths.iter()) {
                        let mut stack = vec![(root, root_p.clone())];
                        while let Some((h, p)) = stack.pop() {
                            ctx.charge_step()?;
                            for b in branches {
                                let mut sub_n = vec![h];
                                let mut sub_p = vec![p.clone()];
                                eval_json_ops(ctx, &mut sub_n, Some(&mut sub_p), &b.ops)?;
                                next_nodes.extend(sub_n);
                                np.extend(sub_p);
                            }
                            let mut kids = Vec::new();
                            emit_json_step(ctx.idx, h, Some(&p), &NodeTest::Any, |c, cp| {
                                kids.push((c, cp.unwrap()))
                            });
                            for k in kids.into_iter().rev() {
                                stack.push(k);
                            }
                        }
                    }
                } else if let [b] = branches.as_slice()
                    && let [NavOp::Step { test, .. }] = b.ops.as_slice()
                {
                    let tape = ctx.idx.tape();
                    let nodes = tape.nodes();
                    if let NodeTest::Key { name, hash16 } = test {
                        for &root in cur.iter() {
                            let end = ctx.idx.node_end(root) as usize;
                            let mut i = root as usize;
                            while i < end {
                                ctx.charge_step()?;
                                let n = nodes[i];
                                match n.kind() {
                                    Some(NodeKind::Object) => {
                                        let obj_end = (i + n.n() as usize).min(nodes.len());
                                        let mut c = i + 1;
                                        while c + 1 < obj_end {
                                            let v = (c + 1) as u32;
                                            if match_json_key(tape, nodes[c], name, *hash16) {
                                                next_nodes.push(v);
                                            }
                                            let vn = nodes[c + 1];
                                            c = (c + 1)
                                                + if vn.is_container() {
                                                    vn.n() as usize
                                                } else {
                                                    1
                                                };
                                        }
                                        i += 1;
                                    }
                                    Some(NodeKind::Array) if tape.is_all_scalar_array(i as u32) => {
                                        i = (i + n.n() as usize).min(nodes.len());
                                    }
                                    _ => i += 1,
                                }
                            }
                        }
                    } else {
                        for &root in cur.iter() {
                            let end = ctx.idx.node_end(root) as usize;
                            for (i, &n) in nodes.iter().enumerate().take(end).skip(root as usize) {
                                ctx.charge_step()?;
                                if n.role() == Some(NodeRole::Key)
                                    || n.kind() == Some(NodeKind::Attr)
                                {
                                    continue;
                                }
                                emit_json_step(ctx.idx, i as u32, None, test, |c, _| {
                                    next_nodes.push(c)
                                });
                            }
                        }
                    }
                } else {
                    let nodes = ctx.idx.tape().nodes();
                    let mut sub_n = Vec::with_capacity(8);
                    for &root in cur.iter() {
                        let end = ctx.idx.node_end(root) as usize;
                        for (i, &n) in nodes.iter().enumerate().take(end).skip(root as usize) {
                            ctx.charge_step()?;
                            if n.role() == Some(NodeRole::Key) || n.kind() == Some(NodeKind::Attr) {
                                continue;
                            }
                            for b in branches {
                                sub_n.clear();
                                sub_n.push(i as u32);
                                eval_json_ops(ctx, &mut sub_n, None, &b.ops)?;
                                next_nodes.extend_from_slice(&sub_n);
                            }
                        }
                    }
                }
            }
            NavOp::Filter(pred) => {
                for (i, &h) in cur.iter().enumerate() {
                    if eval_json_pred(ctx, h, pred)? {
                        next_nodes.push(h);
                        if let (Some(np), Some(cp)) = (next_paths.as_mut(), paths.as_deref()) {
                            np.push(cp[i].clone());
                        }
                    }
                }
            }
            _ => {}
        }
        *cur = next_nodes;
        if let (Some(dst), Some(src)) = (paths.as_deref_mut(), next_paths) {
            *dst = src;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::nav::{AttrCase, AttrOp, CssPseudo, NameTest, XPathFunc};
    use crate::model::{Node, TreeTape, node_ns, pack_span_meta};

    type TestElem<'a> = (&'a [u8], u8, &'a [(&'a [u8], &'a [u8])]);

    fn make_elem_tape(children: &[TestElem<'_>]) -> (Vec<u8>, Vec<Node>) {
        let mut buf = Vec::new();
        let mut nodes = Vec::new();
        let push_span = |buf: &mut Vec<u8>, bytes: &[u8]| -> (u64, u32) {
            let off = buf.len() as u64;
            buf.extend_from_slice(bytes);
            (off, bytes.len() as u32)
        };
        nodes.push(Node::new_raw(0, 0, NodeKind::Document, NodeRole::Value, 0));
        let root_idx = nodes.len();
        nodes.push(Node::new_raw(0, 0, NodeKind::Element, NodeRole::Value, 0));
        let (ro, rl) = push_span(&mut buf, b"root");
        nodes.push(Node::new_raw(
            pack_span_meta(ro, node_ns::NONE, 0),
            rl,
            NodeKind::String,
            NodeRole::Key,
            0,
        ));
        for &(tag, ns_id, attrs) in children {
            let e_idx = nodes.len();
            let elem_flags = if attrs.is_empty() { 0u8 } else { 1u8 }
                | if ns_id == node_ns::HTML { 2u8 } else { 0u8 };
            let lo = (attrs.len() as u64) | ((elem_flags as u64) << 32) | ((ns_id as u64) << 40);
            nodes.push(Node::new_raw(lo, 0, NodeKind::Element, NodeRole::Value, 0));
            let (to, tl) = push_span(&mut buf, tag);
            nodes.push(Node::new_raw(
                pack_span_meta(to, node_ns::NONE, 0),
                tl,
                NodeKind::String,
                NodeRole::Key,
                0,
            ));
            for &(ak, av) in attrs {
                let (ko, kl) = push_span(&mut buf, ak);
                nodes.push(Node::new_raw(
                    pack_span_meta(ko, node_ns::NONE, 0),
                    kl,
                    NodeKind::String,
                    NodeRole::Key,
                    0,
                ));
                let (vo, vl) = push_span(&mut buf, av);
                nodes.push(Node::new_raw(
                    pack_span_meta(vo, node_ns::NONE, 0),
                    vl,
                    NodeKind::Attr,
                    NodeRole::Value,
                    0,
                ));
            }
            let width = (nodes.len() - e_idx) as u32;
            nodes[e_idx] = Node::new_raw(lo, width, NodeKind::Element, NodeRole::Value, 0);
        }
        let root_w = (nodes.len() - root_idx) as u32;
        nodes[root_idx] = Node::new_raw(0, root_w, NodeKind::Element, NodeRole::Value, 0);
        let doc_w = nodes.len() as u32;
        nodes[0] = Node::new_raw(0, doc_w, NodeKind::Document, NodeRole::Value, 0);
        (buf, nodes)
    }

    #[test]
    fn css_nth_child_cached_and_step_limit_enforced() {
        let items: Vec<TestElem<'_>> = vec![(b"item", node_ns::NONE, &[]); 500];
        let (buf, nodes) = make_elem_tape(&items);
        let tape = TreeTape::from_parallel_parts(&buf, nodes, Vec::new(), Vec::new(), 0);

        let mut plan = NavPlan::with_ops(
            NavDialect::Css,
            vec![
                NavOp::Root,
                NavOp::Step {
                    axis: NavAxis::Descendant,
                    test: NodeTest::element(None, true, Some(String::from("item")), false),
                },
                NavOp::Filter(NavPred::CssPseudo(CssPseudo::NthChild {
                    a: 2,
                    b: 0,
                    from_end: false,
                    of_filter: None,
                })),
            ],
        );
        plan.order = NavResultOrder::DedupDocOrder;
        let opts = NavOptions {
            max_steps: 4_000,
            ..NavOptions::default()
        };
        let res = crate::engine::nav::eval_plan(&tape, &plan, &opts).unwrap();
        assert_eq!(res.value.as_nodes().unwrap().len(), 250);

        let tiny = NavOptions {
            max_steps: 20,
            ..NavOptions::default()
        };
        assert_eq!(
            crate::engine::nav::eval_plan(&tape, &plan, &tiny),
            Err(NavError::StepLimitExceeded)
        );
        let id_plan = NavPlan::with_ops(
            NavDialect::XPath,
            vec![NavOp::EvalExpr(NavPred::XPathFunc(
                XPathFunc::Id,
                vec![NavPred::String(String::from("missing"))],
            ))],
        );
        assert_eq!(
            crate::engine::nav::eval_plan(&tape, &id_plan, &tiny),
            Err(NavError::StepLimitExceeded)
        );
    }

    #[test]
    fn html_case_folding_skips_foreign_svg_namespace() {
        let foreign_ns = node_ns::FIRST_INTERNED;
        let items: &[TestElem<'_>] = &[
            (b"DIV", node_ns::HTML, &[(b"VIEWBOX", b"1")]),
            (b"linearGradient", foreign_ns, &[(b"viewBox", b"0 0 10 10")]),
        ];
        let (buf, nodes) = make_elem_tape(items);
        let tape = TreeTape::from_parallel_parts(&buf, nodes, Vec::new(), Vec::new(), 0);
        let html_opts = NavOptions {
            html_mode: true,
            ..NavOptions::default()
        };

        let div_plan = NavPlan::with_ops(
            NavDialect::Css,
            vec![
                NavOp::Root,
                NavOp::Step {
                    axis: NavAxis::Descendant,
                    test: NodeTest::element(None, true, Some(String::from("div")), true),
                },
                NavOp::Filter(NavPred::AttrMatch {
                    name: NameTest::new(None, false, Some(String::from("viewbox")), true),
                    op: AttrOp::Eq,
                    value: String::from("1"),
                    case: AttrCase::HtmlAuto,
                }),
            ],
        );
        assert_eq!(
            crate::engine::nav::eval_plan(&tape, &div_plan, &html_opts)
                .unwrap()
                .value
                .as_nodes()
                .unwrap()
                .len(),
            1
        );

        let svg_wrong = NavPlan::with_ops(
            NavDialect::Css,
            vec![
                NavOp::Root,
                NavOp::Step {
                    axis: NavAxis::Descendant,
                    test: NodeTest::element(None, true, Some(String::from("lineargradient")), true),
                },
            ],
        );
        assert!(
            crate::engine::nav::eval_plan(&tape, &svg_wrong, &html_opts)
                .unwrap()
                .value
                .as_nodes()
                .unwrap()
                .is_empty()
        );

        let svg_exact = NavPlan::with_ops(
            NavDialect::Css,
            vec![
                NavOp::Root,
                NavOp::Step {
                    axis: NavAxis::Descendant,
                    test: NodeTest::element(None, true, Some(String::from("linearGradient")), true),
                },
                NavOp::Filter(NavPred::AttrMatch {
                    name: NameTest::new(None, false, Some(String::from("viewbox")), true),
                    op: AttrOp::Exists,
                    value: String::new(),
                    case: AttrCase::HtmlAuto,
                }),
            ],
        );
        assert!(
            crate::engine::nav::eval_plan(&tape, &svg_exact, &html_opts)
                .unwrap()
                .value
                .as_nodes()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn xpath_nodeset_cmp_and_following_sibling_honor_max_steps() {
        use crate::ir::nav::NavCmpOp;
        use alloc::boxed::Box;

        let mut items_storage: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for i in 0..300 {
            items_storage.push((alloc::format!("item{i}").into_bytes(), Vec::new()));
        }
        let items: Vec<TestElem<'_>> = items_storage
            .iter()
            .map(|(n, _)| (n.as_slice(), node_ns::NONE, &[][..]))
            .collect();
        let (buf, nodes) = make_elem_tape(&items);
        let tape = TreeTape::from_parallel_parts(&buf, nodes, Vec::new(), Vec::new(), 0);
        let any_elem = NodeTest::element(None, true, None, false);

        let all_elems = NavPlan::with_ops(
            NavDialect::XPath,
            vec![
                NavOp::Root,
                NavOp::Step {
                    axis: NavAxis::Descendant,
                    test: any_elem.clone(),
                },
            ],
        );
        // `//* < //*` compares every pair of nodes when all string values are non-numeric (`NaN`).
        let cmp_plan = NavPlan::with_ops(
            NavDialect::XPath,
            vec![NavOp::EvalExpr(NavPred::CmpXPath(
                NavCmpOp::Lt,
                Box::new(NavPred::Query {
                    plan: all_elems.clone(),
                    singular: false,
                }),
                Box::new(NavPred::Query {
                    plan: all_elems,
                    singular: false,
                }),
            ))],
        );
        let sib_plan = NavPlan::with_ops(
            NavDialect::XPath,
            vec![
                NavOp::Root,
                NavOp::Step {
                    axis: NavAxis::Descendant,
                    test: any_elem.clone(),
                },
                NavOp::Step {
                    axis: NavAxis::FollowingSibling,
                    test: any_elem,
                },
            ],
        );
        let opts = NavOptions {
            max_steps: 2_000,
            ..NavOptions::default()
        };
        assert_eq!(
            crate::engine::nav::eval_plan(&tape, &cmp_plan, &opts),
            Err(NavError::StepLimitExceeded)
        );
        assert_eq!(
            crate::engine::nav::eval_plan(&tape, &sib_plan, &opts),
            Err(NavError::StepLimitExceeded)
        );
    }
}
