//! Unified preorder-tape navigation evaluator dispatching fast paths to the 4 linear-guaranteed
//! automata, `DedupDocOrder` vs `PreserveList`, and RFC 9535 §2.7 normalized path tracking.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::nav::{
    HasScope, NavAxis, NavDialect, NavOp, NavPlan, NavPred, NavResultOrder, NodeTest,
};
use crate::model::{NodeKind, NodeRole};

use super::automata::{
    MAX_BITPAR_STEPS, MAX_INTERVAL_STEPS, eval_bit_parallel_chain, eval_interval_descendant_chain,
    eval_relative_has_fold, eval_staircase_axis,
};
use super::index::{TapeBitSet, TapeIndex, decode_node_str, is_vns, push_normalized_key};
use super::iregexp::IRegexp;
use super::pred::{
    XPathVal, eval_css_pred_single, eval_json_pred, eval_xpath_expr, eval_xpath_pred,
    match_json_key, matches_node_test,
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
    };
    if idx.is_empty() {
        return Ok(NavResult {
            value: NavValue::NodeSet(Vec::new()),
            normalized_paths: Vec::new(),
            display_suffix: plan.display_suffix.clone(),
            virtual_namespaces: Vec::new(),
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
            virtual_namespaces: idx.snapshot_vns(),
        });
    }
    if (plan.track_normalized_paths || opts.track_normalized_paths)
        && plan.dialect == NavDialect::JsonPath
    {
        let mut cur = vec![(0u32, String::from("$"))];
        eval_json_with_paths(&mut ctx, &mut cur, &plan.ops)?;
        let (nodes, normalized_paths): (Vec<u32>, Vec<String>) = cur.into_iter().unzip();
        return Ok(NavResult {
            value: NavValue::NodeSet(nodes),
            normalized_paths,
            display_suffix: plan.display_suffix.clone(),
            virtual_namespaces: Vec::new(),
        });
    }
    Ok(NavResult {
        value: NavValue::NodeSet(eval_plan_from(&mut ctx, &[0], plan)?),
        normalized_paths: Vec::new(),
        display_suffix: plan.display_suffix.clone(),
        virtual_namespaces: idx.snapshot_vns(),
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
    if plan.order == NavResultOrder::DedupDocOrder
        && let Some(fast) = try_automata_fast_path(ctx, start_nodes, plan)
    {
        return Ok(fast);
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

fn try_automata_fast_path(
    ctx: &mut EvalCtx<'_, '_>,
    start_nodes: &[u32],
    plan: &NavPlan,
) -> Option<Vec<u32>> {
    let (root, ops) = match plan.ops.first() {
        Some(NavOp::Root) => (0u32, &plan.ops[1..]),
        _ if start_nodes.len() == 1 && !is_vns(start_nodes[0]) => {
            (start_nodes[0], plan.ops.as_slice())
        }
        _ => return None,
    };
    if ops.len() < 2 {
        return None;
    }
    let (mut axes, mut tests, mut all_desc) = (
        Vec::with_capacity(ops.len()),
        Vec::with_capacity(ops.len()),
        true,
    );
    for op in ops {
        let NavOp::Step { axis, test } = op else {
            return None;
        };
        if !matches!(axis, NavAxis::Child | NavAxis::Descendant)
            || matches!(
                test,
                NodeTest::Key { .. } | NodeTest::Index(_) | NodeTest::Slice { .. }
            )
        {
            return None;
        }
        if *axis != NavAxis::Descendant {
            all_desc = false;
        }
        axes.push(*axis);
        tests.push(test);
    }
    let mut out = Vec::new();
    if all_desc && axes.len() <= MAX_INTERVAL_STEPS {
        eval_interval_descendant_chain(
            ctx.idx,
            ctx.idx.first_content(root),
            ctx.idx.node_end(root),
            axes.len(),
            |s, u| matches_node_test(ctx.idx, u, NavAxis::Descendant, tests[s]),
            &mut out,
        );
        return Some(out);
    }
    if axes.len() <= MAX_BITPAR_STEPS {
        eval_bit_parallel_chain(
            ctx.idx,
            root,
            &axes,
            |s, u| matches_node_test(ctx.idx, u, axes[s], tests[s]),
            &mut out,
        );
        return Some(out);
    }
    None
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
            if order == NavResultOrder::PreserveList {
                for &h in cur {
                    for b in branches {
                        out.extend(eval_plan_from(ctx, &[h], b)?);
                    }
                }
            } else {
                for b in branches {
                    out.extend(eval_plan_from(ctx, cur, b)?);
                }
                ctx.idx.sort_dedup_doc_order(&mut out);
            }
            Ok(out)
        }
        NavOp::DescendantApply(branches) => {
            let (mut out, nodes) = (Vec::new(), ctx.idx.tape().nodes());
            for &root in cur {
                let end = ctx.idx.node_end(root) as usize;
                for (i, &n) in nodes.iter().enumerate().take(end).skip(root as usize) {
                    ctx.charge_step()?;
                    if n.role() == Some(NodeRole::Key) || n.kind() == Some(NodeKind::Attr) {
                        continue;
                    }
                    for b in branches {
                        out.extend(eval_plan_from(ctx, &[i as u32], b)?);
                    }
                }
            }
            Ok(out)
        }
        NavOp::RelativeHas { scope, sub } => {
            let cache_idx = eval_relative_has_cached(ctx, *scope, sub)?;
            let hits = &ctx.has_cache[cache_idx].2;
            Ok(cur
                .iter()
                .copied()
                .filter(|&h| !is_vns(h) && hits.contains(h as usize))
                .collect())
        }
        NavOp::JsonFilterChildren(pred) => {
            let (mut out, mut kids) = (Vec::new(), Vec::new());
            for &h in cur {
                kids.clear();
                emit_json_step(ctx.idx, h, None, &NodeTest::Any, |c, _| kids.push(c));
                for &c in &kids {
                    if eval_json_pred(ctx, c, pred)? {
                        out.push(c);
                    }
                }
            }
            Ok(out)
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
    match dialect {
        NavDialect::Css => {
            for &h in cur {
                if eval_css_pred_single(ctx, h, pred)? {
                    out.push(h);
                }
            }
        }
        NavDialect::JsonPath => {
            for &h in cur {
                if eval_json_pred(ctx, h, pred)? {
                    out.push(h);
                }
            }
        }
        NavDialect::XPath => {
            let last = cur.len();
            for (i, &h) in cur.iter().enumerate() {
                if eval_xpath_pred(ctx, h, i + 1, last, pred)? {
                    out.push(h);
                }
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
    dialect: NavDialect,
    order: NavResultOrder,
) -> Result<Vec<u32>, NavError> {
    let mut out = Vec::new();
    if matches!(
        test,
        NodeTest::Key { .. } | NodeTest::Index(_) | NodeTest::Slice { .. }
    ) || (dialect == NavDialect::JsonPath && matches!(test, NodeTest::Any))
    {
        for &h in cur {
            ctx.charge_step()?;
            emit_json_step(ctx.idx, h, None, test, |c, _| out.push(c));
        }
        if order == NavResultOrder::DedupDocOrder {
            ctx.idx.sort_dedup_doc_order(&mut out);
        }
        return Ok(out);
    }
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
fn is_pos_one(pred: &NavPred) -> bool {
    match pred {
        NavPred::Int(1) => true,
        NavPred::Number(n) => *n == 1.0,
        _ => false,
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
    let fast_prev_one = axis == NavAxis::PrecedingSibling && preds.first().is_some_and(is_pos_one);
    for &h in cur {
        let (mut nodes, pred_start) = if fast_prev_one {
            let mut found = Vec::new();
            let mut walk = h;
            while let Some(sib) = ctx.idx.prev_sibling(walk) {
                ctx.charge_step()?;
                if matches_node_test(ctx.idx, sib, NavAxis::PrecedingSibling, test) {
                    found.push(sib);
                    break;
                }
                walk = sib;
            }
            (found, 1)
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
    ctx.idx.sort_dedup_doc_order(&mut out);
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

fn eval_json_with_paths(
    ctx: &mut EvalCtx<'_, '_>,
    cur: &mut Vec<(u32, String)>,
    ops: &[NavOp],
) -> Result<(), NavError> {
    for op in ops {
        ctx.charge_step()?;
        let mut next: Vec<(u32, String)> = Vec::new();
        match op {
            NavOp::Root => next.push((0, String::from("$"))),
            NavOp::Step { test, .. } => {
                for (h, p) in cur.iter() {
                    emit_json_step(ctx.idx, *h, Some(p), test, |c, cp| {
                        next.push((c, cp.unwrap()))
                    });
                }
            }
            NavOp::Union(branches) => {
                for (h, p) in cur.iter() {
                    for b in branches {
                        let mut sub = vec![(*h, p.clone())];
                        eval_json_with_paths(ctx, &mut sub, &b.ops)?;
                        next.extend(sub);
                    }
                }
            }
            NavOp::JsonFilterChildren(pred) => {
                let mut kids = Vec::new();
                for (h, p) in cur.iter() {
                    kids.clear();
                    emit_json_step(ctx.idx, *h, Some(p), &NodeTest::Any, |c, cp| {
                        kids.push((c, cp.unwrap()))
                    });
                    for (c, cp) in kids.drain(..) {
                        if eval_json_pred(ctx, c, pred)? {
                            next.push((c, cp));
                        }
                    }
                }
            }
            NavOp::DescendantApply(branches) => {
                for (root, root_p) in cur.iter() {
                    let mut stack = vec![(*root, root_p.clone())];
                    while let Some((h, p)) = stack.pop() {
                        ctx.charge_step()?;
                        for b in branches {
                            let mut sub = vec![(h, p.clone())];
                            eval_json_with_paths(ctx, &mut sub, &b.ops)?;
                            next.extend(sub);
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
            }
            NavOp::Filter(pred) => {
                for (h, p) in cur.iter() {
                    if eval_json_pred(ctx, *h, pred)? {
                        next.push((*h, p.clone()));
                    }
                }
            }
            _ => {}
        }
        *cur = next;
    }
    Ok(())
}
