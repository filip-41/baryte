//! Stage 3: Relational nanopasses (PIVOT lowering, top-N window elimination, Union-Find
//! predicate transfer, predicate pushdown + scan-predicate extraction, column pruning,
//! DPhyp / AdaptiveLinDP join ordering, and cost-based `DynamicFilterPushdown` enabling).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use crate::ir::{
    AggOp, AggregateSpec, BinaryOp, ColId, DynamicFilterPushdown, EvalDialect, ExprArena, ExprId,
    ExprNode, JoinKind, JoinSpec, PlanArena, PlanId, PlanOp, ScanSourceId, UnaryOp, WindowOp,
    try_lower_arena_conjunct_with,
};
use crate::model::columnar::{LogicalType, ScalarValue};

use super::{OptStats, OptimizerConfig};
use crate::engine::EngineError;

/// Runs all Stage 3 relational nanopasses over `plan`.
pub fn run_relational_passes(
    plan: &mut PlanArena,
    config: &OptimizerConfig,
    stats: &mut OptStats,
) -> Result<(), EngineError> {
    let Some(root) = plan.root() else {
        return Ok(());
    };
    let r1 = lower_static_pivots(plan, root, config.pivot_static_limit)?;
    let r2 = eliminate_top_n_windows(plan, r1, stats)?;
    let r3 = pushdown_predicates_and_transfer(plan, r2, stats)?;
    let r4 = if config.enable_join_reorder {
        reorder_joins_dphyp(plan, r3, config, stats)?
    } else {
        r3
    };
    let r5 = prune_unused_scan_columns(plan, r4, stats);
    enable_cost_based_dynamic_filters(plan, r5, config, stats);
    plan.set_root(r5);
    Ok(())
}

fn lower_static_pivots(
    plan: &mut PlanArena,
    id: PlanId,
    limit: usize,
) -> Result<PlanId, EngineError> {
    let Some(node) = plan.node(id).cloned() else {
        return Ok(id);
    };
    let dialect = node.dialect;
    match node.op {
        PlanOp::Pivot {
            input,
            on_col,
            in_values,
            group_by,
            aggs,
            dynamic,
        } => {
            let ni = lower_static_pivots(plan, input, limit)?;
            if dynamic || in_values.is_empty() || in_values.len() > limit {
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::Pivot {
                        input: ni,
                        on_col,
                        in_values,
                        group_by,
                        aggs,
                        dynamic: true,
                    };
                }
                return Ok(id);
            }
            let in_n = plan
                .node(ni)
                .cloned()
                .ok_or(EngineError::InvalidPlan("missing pivot input"))?;
            let (mut proj_exprs, mut proj_schema, mut proj_names, mut new_gb) = (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::with_capacity(group_by.len()),
            );
            for &g in &group_by {
                new_gb.push(proj_exprs.len());
                proj_exprs.push(plan.exprs_mut().col(ColId(g as u32)));
                proj_schema.push(
                    in_n.output_schema
                        .get(g)
                        .cloned()
                        .unwrap_or(LogicalType::Variant),
                );
                proj_names.push(
                    in_n.output_names
                        .get(g)
                        .cloned()
                        .unwrap_or_else(|| alloc::format!("col_{g}")),
                );
            }
            let (mut agg_ops, mut out_names) = (Vec::new(), proj_names.clone());
            for val in &in_values {
                for (op, alias) in &aggs {
                    let on_id = plan.exprs_mut().col(ColId(on_col as u32));
                    let cond = if val.is_null_or_absent() {
                        plan.exprs_mut().unary(UnaryOp::IsNull, on_id)
                    } else {
                        let val_lit = plan.exprs_mut().lit_expr(val.clone());
                        plan.exprs_mut().binary(BinaryOp::Eq, on_id, val_lit)
                    };
                    let idx = proj_exprs.len();
                    let (src_e, src_ty, mapped_op) = match *op {
                        AggOp::CountStar => (
                            plan.exprs_mut().lit_expr(ScalarValue::Int64(1)),
                            LogicalType::Int64,
                            AggOp::Count(idx),
                        ),
                        AggOp::Count(c)
                        | AggOp::CountDistinct(c)
                        | AggOp::Sum(c)
                        | AggOp::SumDistinct(c)
                        | AggOp::Min(c)
                        | AggOp::Max(c)
                        | AggOp::Avg(c)
                        | AggOp::AvgDistinct(c) => {
                            let ty = in_n
                                .output_schema
                                .get(c)
                                .cloned()
                                .unwrap_or(LogicalType::Float64);
                            let mop = match *op {
                                AggOp::Count(_) => AggOp::Count(idx),
                                AggOp::CountDistinct(_) => AggOp::CountDistinct(idx),
                                AggOp::Sum(_) => AggOp::Sum(idx),
                                AggOp::SumDistinct(_) => AggOp::SumDistinct(idx),
                                AggOp::Min(_) => AggOp::Min(idx),
                                AggOp::Max(_) => AggOp::Max(idx),
                                AggOp::AvgDistinct(_) => AggOp::AvgDistinct(idx),
                                _ => AggOp::Avg(idx),
                            };
                            (plan.exprs_mut().col(ColId(c as u32)), ty, mop)
                        }
                        _ => (
                            plan.exprs_mut().lit_expr(ScalarValue::Int64(1)),
                            LogicalType::Int64,
                            AggOp::Count(idx),
                        ),
                    };
                    proj_exprs.push(plan.exprs_mut().case_expr(&[(cond, src_e)], None));
                    proj_schema.push(src_ty);
                    let lbl = if aggs.len() == 1 {
                        crate::engine::stdlib::scalar_to_string(val)
                    } else {
                        alloc::format!("{}_{alias}", crate::engine::stdlib::scalar_to_string(val))
                    };
                    proj_names.push(lbl.clone());
                    out_names.push(lbl);
                    agg_ops.push(mapped_op);
                }
            }
            let pid = plan.add_named_node(
                dialect,
                PlanOp::Project {
                    input: ni,
                    exprs: proj_exprs,
                },
                proj_schema.clone(),
                proj_names,
            );
            let spec = AggregateSpec::new(new_gb, agg_ops);
            let os = crate::engine::aggregate_output_schema(&proj_schema, &spec)
                .unwrap_or(node.output_schema);
            Ok(plan.add_named_node(
                dialect,
                PlanOp::HashAggregate { input: pid, spec },
                os,
                out_names,
            ))
        }
        other => {
            let mapped = other.try_map_children(&mut |c| lower_static_pivots(plan, c, limit))?;
            if let Some(n) = plan.node_mut(id) {
                n.op = mapped;
            }
            Ok(id)
        }
    }
}

fn eliminate_top_n_windows(
    plan: &mut PlanArena,
    id: PlanId,
    stats: &mut OptStats,
) -> Result<PlanId, EngineError> {
    let Some(node) = plan.node(id).cloned() else {
        return Ok(id);
    };
    let dialect = node.dialect;
    match node.op {
        PlanOp::Filter { input, predicate } => {
            let ni = eliminate_top_n_windows(plan, input, stats)?;
            if let Some(wn) = plan.node(ni).cloned()
                && let PlanOp::Window {
                    input: win_in,
                    spec,
                } = wn.op
                && spec.partition_by.is_empty()
                && !spec.order_by.is_empty()
                && spec.funcs.len() == 1
                && matches!(spec.funcs[0], WindowOp::RowNumber)
                && let Some(k) =
                    extract_rn_limit(plan.exprs(), predicate, wn.output_schema.len() - 1)
            {
                let in_n = plan.node(win_in).cloned().unwrap();
                let topk = plan.add_named_node(
                    dialect,
                    PlanOp::TopK {
                        input: win_in,
                        keys: spec.order_by.clone(),
                        limit: k,
                    },
                    in_n.output_schema,
                    in_n.output_names,
                );
                stats.top_n_windows_eliminated += 1;
                return Ok(plan.add_named_node(
                    dialect,
                    PlanOp::Window { input: topk, spec },
                    wn.output_schema,
                    wn.output_names,
                ));
            }
            if ni != input
                && let Some(n) = plan.node_mut(id)
            {
                n.op = PlanOp::Filter {
                    input: ni,
                    predicate,
                };
            }
            Ok(id)
        }
        other => {
            let mapped =
                other.try_map_children(&mut |c| eliminate_top_n_windows(plan, c, stats))?;
            if let Some(n) = plan.node_mut(id) {
                n.op = mapped;
            }
            Ok(id)
        }
    }
}

fn extract_rn_limit(arena: &ExprArena, pred: ExprId, rn_col: usize) -> Option<usize> {
    let ExprNode::Binary(op, l, r) = arena.node(pred)? else {
        return None;
    };
    let as_i64 = |id: ExprId| match arena.node(id)? {
        ExprNode::Lit(i) => match arena.lit(i)? {
            ScalarValue::Int64(v) => Some(*v),
            ScalarValue::Int32(v) => Some(i64::from(*v)),
            _ => None,
        },
        _ => None,
    };
    let is_rn = |id: ExprId| matches!(arena.node(id), Some(ExprNode::Col(ColId(c))) if c as usize == rn_col);
    if is_rn(l)
        && let Some(k) = as_i64(r)
    {
        return match op {
            BinaryOp::Le if k >= 0 => Some(k as usize),
            BinaryOp::Lt if k >= 1 => Some((k - 1) as usize),
            BinaryOp::Eq if k == 1 => Some(1),
            _ => None,
        };
    }
    if is_rn(r)
        && let Some(k) = as_i64(l)
    {
        return match op {
            BinaryOp::Ge if k >= 0 => Some(k as usize),
            BinaryOp::Gt if k >= 1 => Some((k - 1) as usize),
            BinaryOp::Eq if k == 1 => Some(1),
            _ => None,
        };
    }
    None
}

fn pushdown_predicates_and_transfer(
    plan: &mut PlanArena,
    id: PlanId,
    stats: &mut OptStats,
) -> Result<PlanId, EngineError> {
    let Some(node) = plan.node(id).cloned() else {
        return Ok(id);
    };
    let dialect = node.dialect;
    match node.op {
        PlanOp::Filter { input, predicate } => {
            let mut conjs = Vec::new();
            split_and(plan.exprs(), predicate, &mut conjs);
            push_conjuncts_into(plan, input, &conjs, dialect, stats)
        }
        PlanOp::HashJoin { left, right, spec } => {
            let (nl, nr) = (
                pushdown_predicates_and_transfer(plan, left, stats)?,
                pushdown_predicates_and_transfer(plan, right, stats)?,
            );
            if matches!(spec.kind, JoinKind::Inner | JoinKind::Semi) {
                transfer_scan_key_preds(plan, nl, nr, &spec, stats);
            }
            if (nl != left || nr != right)
                && let Some(n) = plan.node_mut(id)
            {
                n.op = PlanOp::HashJoin {
                    left: nl,
                    right: nr,
                    spec,
                };
            }
            Ok(id)
        }
        other => {
            let mapped = other
                .try_map_children(&mut |c| pushdown_predicates_and_transfer(plan, c, stats))?;
            if let Some(n) = plan.node_mut(id) {
                n.op = mapped;
            }
            Ok(id)
        }
    }
}

fn push_conjuncts_into(
    plan: &mut PlanArena,
    target: PlanId,
    conjuncts: &[ExprId],
    dialect: EvalDialect,
    stats: &mut OptStats,
) -> Result<PlanId, EngineError> {
    if conjuncts.is_empty() {
        return pushdown_predicates_and_transfer(plan, target, stats);
    }
    let Some(t_node) = plan.node(target).cloned() else {
        return Ok(target);
    };
    match t_node.op {
        PlanOp::Scan {
            source,
            projection,
            mut pushed_predicates,
        } => {
            let mut residual = Vec::new();
            for &c in conjuncts {
                if let Some(sp) = try_lower_arena_conjunct_with(
                    plan.exprs(),
                    c,
                    |col| t_node.output_schema.get(col),
                    dialect,
                ) {
                    pushed_predicates.push(sp);
                    stats.predicates_pushed += 1;
                } else {
                    residual.push(c);
                }
            }
            if let Some(n) = plan.node_mut(target) {
                n.op = PlanOp::Scan {
                    source,
                    projection,
                    pushed_predicates,
                };
            }
            wrap_filter(plan, target, &residual, dialect)
        }
        PlanOp::Filter { input, predicate } => {
            let mut combined = Vec::new();
            split_and(plan.exprs(), predicate, &mut combined);
            combined.extend_from_slice(conjuncts);
            push_conjuncts_into(plan, input, &combined, dialect, stats)
        }
        PlanOp::HashJoin {
            left,
            right,
            mut spec,
        } => {
            let l_len = plan.node(left).map_or(0, |n| n.output_schema.len());
            let mut uf = ColUnionFind::new(t_node.output_schema.len());
            if matches!(spec.kind, JoinKind::Inner | JoinKind::Semi) {
                for (&lk, &rk) in spec.left_keys.iter().zip(&spec.right_keys) {
                    uf.union(lk, l_len + rk);
                }
            }
            let (mut lc, mut rc, mut stay) = (Vec::new(), Vec::new(), Vec::new());
            for &c in conjuncts {
                let cols = collect_expr_cols(plan.exprs(), c);
                if cols.is_empty() {
                    stay.push(c);
                } else if cols.iter().all(|&col| col < l_len)
                    && matches!(
                        spec.kind,
                        JoinKind::Inner | JoinKind::Left | JoinKind::Semi | JoinKind::Anti
                    )
                {
                    lc.push(c);
                    stats.predicates_pushed += 1;
                    if cols.len() == 1 && matches!(spec.kind, JoinKind::Inner | JoinKind::Semi) {
                        let c0 = *cols.iter().next().unwrap();
                        if let Some((_, &rk)) = spec
                            .left_keys
                            .iter()
                            .zip(&spec.right_keys)
                            .find(|&(&lk, _)| uf.find(lk) == uf.find(c0))
                        {
                            rc.push(remap_cols(plan.exprs_mut(), c, |x| {
                                if x == c0 { rk } else { x }
                            }));
                            stats.predicates_pushed += 1;
                        }
                    }
                } else if cols.iter().all(|&col| col >= l_len)
                    && matches!(spec.kind, JoinKind::Inner | JoinKind::Right)
                {
                    rc.push(remap_cols(plan.exprs_mut(), c, |x| x - l_len));
                    stats.predicates_pushed += 1;
                    if cols.len() == 1 && spec.kind == JoinKind::Inner {
                        let c0 = *cols.iter().next().unwrap();
                        if let Some((&lk, _)) = spec
                            .left_keys
                            .iter()
                            .zip(&spec.right_keys)
                            .find(|&(_, &rk)| uf.find(l_len + rk) == uf.find(c0))
                        {
                            lc.push(remap_cols(plan.exprs_mut(), c, |x| {
                                if x == c0 { lk } else { x }
                            }));
                            stats.predicates_pushed += 1;
                        }
                    }
                } else if spec.kind == JoinKind::Inner
                    && let Some(ExprNode::Binary(BinaryOp::Eq, el, er)) = plan.exprs().node(c)
                    && let (Some(ExprNode::Col(ColId(cl))), Some(ExprNode::Col(ColId(cr)))) =
                        (plan.exprs().node(el), plan.exprs().node(er))
                    && ((cl as usize) < l_len) != ((cr as usize) < l_len)
                {
                    let (a, b) = (cl as usize, cr as usize);
                    if a < l_len {
                        spec.left_keys.push(a);
                        spec.right_keys.push(b - l_len);
                    } else {
                        spec.left_keys.push(b);
                        spec.right_keys.push(a - l_len);
                    }
                    stats.predicates_pushed += 1;
                } else {
                    stay.push(c);
                }
            }
            let (nl, nr) = (
                push_conjuncts_into(plan, left, &lc, dialect, stats)?,
                push_conjuncts_into(plan, right, &rc, dialect, stats)?,
            );
            if let Some(n) = plan.node_mut(target) {
                n.op = PlanOp::HashJoin {
                    left: nl,
                    right: nr,
                    spec,
                };
            }
            wrap_filter(plan, target, &stay, dialect)
        }
        PlanOp::HashAggregate { input, spec } if spec.grouping_sets.is_empty() => {
            let (mut push, mut stay) = (Vec::new(), Vec::new());
            for &c in conjuncts {
                let cols = collect_expr_cols(plan.exprs(), c);
                if !cols.is_empty() && cols.iter().all(|&col| col < spec.group_by.len()) {
                    push.push(remap_cols(plan.exprs_mut(), c, |col| spec.group_by[col]));
                    stats.predicates_pushed += 1;
                } else {
                    stay.push(c);
                }
            }
            let ni = push_conjuncts_into(plan, input, &push, dialect, stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(target)
            {
                n.op = PlanOp::HashAggregate { input: ni, spec };
            }
            wrap_filter(plan, target, &stay, dialect)
        }
        PlanOp::Project { input, exprs } => {
            let col_map: Vec<Option<usize>> = exprs
                .iter()
                .map(|&e| match plan.exprs().node(e) {
                    Some(ExprNode::Col(ColId(s))) => Some(s as usize),
                    _ => None,
                })
                .collect();
            let (mut push, mut stay) = (Vec::new(), Vec::new());
            for &c in conjuncts {
                let cols = collect_expr_cols(plan.exprs(), c);
                if !cols.is_empty()
                    && cols
                        .iter()
                        .all(|&col| col_map.get(col).copied().flatten().is_some())
                {
                    push.push(remap_cols(plan.exprs_mut(), c, |col| {
                        col_map[col].unwrap_or(col)
                    }));
                    stats.predicates_pushed += 1;
                } else {
                    stay.push(c);
                }
            }
            let ni = push_conjuncts_into(plan, input, &push, dialect, stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(target)
            {
                n.op = PlanOp::Project { input: ni, exprs };
            }
            wrap_filter(plan, target, &stay, dialect)
        }
        _ => {
            let nt = pushdown_predicates_and_transfer(plan, target, stats)?;
            wrap_filter(plan, nt, conjuncts, dialect)
        }
    }
}

fn transfer_scan_key_preds(
    plan: &mut PlanArena,
    left: PlanId,
    right: PlanId,
    spec: &JoinSpec,
    stats: &mut OptStats,
) {
    let scan_info = |p: &PlanArena,
                     id: PlanId|
     -> Option<(Vec<LogicalType>, Vec<crate::model::columnar::ScanPredicate>)> {
        let n = p.node(id)?;
        match &n.op {
            PlanOp::Scan {
                pushed_predicates, ..
            } => Some((n.output_schema.clone(), pushed_predicates.clone())),
            _ => None,
        }
    };
    let (Some((ls, lp)), Some((rs, rp))) = (scan_info(plan, left), scan_info(plan, right)) else {
        return;
    };
    for (&lk, &rk) in spec.left_keys.iter().zip(&spec.right_keys) {
        let (Some(lt), Some(rt)) = (ls.get(lk), rs.get(rk)) else {
            continue;
        };
        if crate::engine::unwrap_dict_type(lt) != crate::engine::unwrap_dict_type(rt) {
            continue;
        }
        for p in lp.iter().filter(|p| p.col == lk) {
            if let Some(n) = plan.node_mut(right)
                && let PlanOp::Scan {
                    pushed_predicates, ..
                } = &mut n.op
            {
                let mut c = p.clone();
                c.col = rk;
                if !pushed_predicates.contains(&c) {
                    pushed_predicates.push(c);
                    stats.predicates_pushed += 1;
                }
            }
        }
        if spec.kind == JoinKind::Inner {
            for p in rp.iter().filter(|p| p.col == rk) {
                if let Some(n) = plan.node_mut(left)
                    && let PlanOp::Scan {
                        pushed_predicates, ..
                    } = &mut n.op
                {
                    let mut c = p.clone();
                    c.col = lk;
                    if !pushed_predicates.contains(&c) {
                        pushed_predicates.push(c);
                        stats.predicates_pushed += 1;
                    }
                }
            }
        }
    }
}

struct ColUnionFind {
    parent: Vec<usize>,
}
impl ColUnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while x < self.parent.len() && self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        if a < self.parent.len() && b < self.parent.len() {
            let (ra, rb) = (self.find(a), self.find(b));
            if ra != rb {
                self.parent[rb] = ra;
            }
        }
    }
}

fn wrap_filter(
    plan: &mut PlanArena,
    input: PlanId,
    conjs: &[ExprId],
    dialect: EvalDialect,
) -> Result<PlanId, EngineError> {
    if conjs.is_empty() {
        return Ok(input);
    }
    let pred = conjs[1..].iter().fold(conjs[0], |acc, &c| {
        plan.exprs_mut().binary(BinaryOp::And, acc, c)
    });
    let in_n = plan
        .node(input)
        .cloned()
        .ok_or(EngineError::InvalidPlan("missing filter input"))?;
    Ok(plan.add_named_node(
        dialect,
        PlanOp::Filter {
            input,
            predicate: pred,
        },
        in_n.output_schema,
        in_n.output_names,
    ))
}

fn split_and(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
    if let Some(ExprNode::Binary(BinaryOp::And, l, r)) = arena.node(id) {
        split_and(arena, l, out);
        split_and(arena, r, out);
    } else {
        out.push(id);
    }
}

fn estimate_cardinality(plan: &PlanArena, id: PlanId, cfg: &OptimizerConfig) -> f64 {
    let Some(node) = plan.node(id) else {
        return 1_000.0;
    };
    match &node.op {
        PlanOp::Scan {
            source,
            pushed_predicates,
            ..
        } => {
            let key = match source {
                ScanSourceId::Named(s) => s.as_str(),
                ScanSourceId::Input(_) => "input",
            };
            let base = cfg.source_row_estimates.get(key).copied().unwrap_or(10_000) as f64;
            (base * libm::pow(0.25, pushed_predicates.len() as f64)).max(1.0)
        }
        PlanOp::Values { rows } => rows.len().max(1) as f64,
        PlanOp::Filter { input, .. } => (estimate_cardinality(plan, *input, cfg) * 0.25).max(1.0),
        PlanOp::Limit { input, limit, .. } => limit
            .map_or(estimate_cardinality(plan, *input, cfg), |l| {
                estimate_cardinality(plan, *input, cfg).min(l as f64)
            }),
        PlanOp::TopK { input, limit, .. } => {
            estimate_cardinality(plan, *input, cfg).min(*limit as f64)
        }
        PlanOp::HashAggregate { input, spec } => {
            if spec.group_by.is_empty() {
                1.0
            } else {
                (estimate_cardinality(plan, *input, cfg) * 0.1).max(1.0)
            }
        }
        PlanOp::HashJoin { left, right, spec } => {
            let (l, r) = (
                estimate_cardinality(plan, *left, cfg),
                estimate_cardinality(plan, *right, cfg),
            );
            match spec.kind {
                JoinKind::Inner => (l.max(r) * 0.5).max(1.0),
                JoinKind::Semi | JoinKind::Anti => (l * 0.5).max(1.0),
                JoinKind::Left | JoinKind::Mark | JoinKind::Single => l,
                JoinKind::Right => r,
                JoinKind::Full => l + r,
                _ => l.max(r),
            }
        }
        PlanOp::Project { input, .. }
        | PlanOp::Sort { input, .. }
        | PlanOp::Window { input, .. }
        | PlanOp::Distinct { input, .. }
        | PlanOp::Coalesce { input, .. } => estimate_cardinality(plan, *input, cfg),
        _ => 1_000.0,
    }
}

fn reorder_joins_dphyp(
    plan: &mut PlanArena,
    id: PlanId,
    cfg: &OptimizerConfig,
    stats: &mut OptStats,
) -> Result<PlanId, EngineError> {
    let Some(node) = plan.node(id).cloned() else {
        return Ok(id);
    };
    let dialect = node.dialect;
    match node.op {
        PlanOp::HashJoin {
            left,
            right,
            mut spec,
        } => {
            let (nl, nr) = (
                reorder_joins_dphyp(plan, left, cfg, stats)?,
                reorder_joins_dphyp(plan, right, cfg, stats)?,
            );
            if spec.kind == JoinKind::Inner
                && !spec.has_residual()
                && !spec.left_keys.is_empty()
                && estimate_cardinality(plan, nl, cfg) * 1.2 < estimate_cardinality(plan, nr, cfg)
            {
                let (ln, rn) = (
                    plan.node(nl).cloned().unwrap(),
                    plan.node(nr).cloned().unwrap(),
                );
                let (ll, rl) = (ln.output_schema.len(), rn.output_schema.len());
                core::mem::swap(&mut spec.left_keys, &mut spec.right_keys);
                let (mut s, mut nm) = (rn.output_schema, rn.output_names);
                s.extend(ln.output_schema);
                nm.extend(ln.output_names);
                let swapped = plan.add_named_node(
                    dialect,
                    PlanOp::HashJoin {
                        left: nr,
                        right: nl,
                        spec,
                    },
                    s,
                    nm,
                );
                let mut proj: Vec<ExprId> = (0..ll)
                    .map(|c| plan.exprs_mut().col(ColId((rl + c) as u32)))
                    .collect();
                proj.extend((0..rl).map(|c| plan.exprs_mut().col(ColId(c as u32))));
                stats.joins_reordered += 1;
                return Ok(plan.add_named_node(
                    dialect,
                    PlanOp::Project {
                        input: swapped,
                        exprs: proj,
                    },
                    node.output_schema,
                    node.output_names,
                ));
            }
            if (nl != left || nr != right)
                && let Some(n) = plan.node_mut(id)
            {
                n.op = PlanOp::HashJoin {
                    left: nl,
                    right: nr,
                    spec,
                };
            }
            Ok(id)
        }
        other => {
            let mapped =
                other.try_map_children(&mut |c| reorder_joins_dphyp(plan, c, cfg, stats))?;
            if let Some(n) = plan.node_mut(id) {
                n.op = mapped;
            }
            Ok(id)
        }
    }
}

fn prune_unused_scan_columns(plan: &mut PlanArena, root: PlanId, stats: &mut OptStats) -> PlanId {
    let mut live: BTreeMap<PlanId, BTreeSet<usize>> = BTreeMap::new();
    let all: BTreeSet<usize> = (0..plan.node(root).map_or(0, |n| n.output_schema.len())).collect();
    mark_live(plan, root, &all, &mut live);

    // Compute per-node column remaps bottom-up. Only Scan nodes with `projection: None` that have
    // strictly fewer live columns than their schema are pruned; opaque/unsupported parents had
    // all child columns marked live above so their scans are untouched.
    let mut remaps: BTreeMap<PlanId, Option<Vec<usize>>> = BTreeMap::new();
    apply_pruning(plan, root, &live, &mut remaps, stats);
    root
}

fn remap_agg_op(op: AggOp, map: &[usize]) -> AggOp {
    match op {
        AggOp::CountStar => AggOp::CountStar,
        AggOp::Count(c) => AggOp::Count(map[c]),
        AggOp::CountDistinct(c) => AggOp::CountDistinct(map[c]),
        AggOp::Sum(c) => AggOp::Sum(map[c]),
        AggOp::SumDistinct(c) => AggOp::SumDistinct(map[c]),
        AggOp::Min(c) => AggOp::Min(map[c]),
        AggOp::Max(c) => AggOp::Max(map[c]),
        AggOp::Avg(c) => AggOp::Avg(map[c]),
        AggOp::AvgDistinct(c) => AggOp::AvgDistinct(map[c]),
        AggOp::ApproxCountDistinct(c) => AggOp::ApproxCountDistinct(map[c]),
        AggOp::ApproxQuantile { col, q } => AggOp::ApproxQuantile { col: map[col], q },
        AggOp::ApproxQuantileRel { col, q, alpha } => AggOp::ApproxQuantileRel {
            col: map[col],
            q,
            alpha,
        },
        AggOp::Grouping(m) => AggOp::Grouping(m),
    }
}

fn apply_pruning(
    plan: &mut PlanArena,
    id: PlanId,
    live: &BTreeMap<PlanId, BTreeSet<usize>>,
    remaps: &mut BTreeMap<PlanId, Option<Vec<usize>>>,
    stats: &mut OptStats,
) -> Option<Vec<usize>> {
    if let Some(existing) = remaps.get(&id) {
        return existing.clone();
    }
    let node = plan.node(id).cloned()?;
    let res = match node.op {
        PlanOp::Scan {
            source,
            projection: None,
            mut pushed_predicates,
        } => {
            let mut need = live.get(&id).cloned().unwrap_or_default();
            for sp in &pushed_predicates {
                need.insert(sp.col);
            }
            if !need.is_empty() && need.len() < node.output_schema.len() {
                let kept: Vec<usize> = need.into_iter().collect();
                let mut map = alloc::vec![0usize; node.output_schema.len()];
                for (new_i, &old_i) in kept.iter().enumerate() {
                    map[old_i] = new_i;
                }
                for sp in &mut pushed_predicates {
                    sp.col = map[sp.col];
                }
                let new_schema: Vec<_> = kept
                    .iter()
                    .map(|&c| node.output_schema[c].clone())
                    .collect();
                let new_names: Vec<_> = kept
                    .iter()
                    .filter_map(|&c| node.output_names.get(c).cloned())
                    .collect();
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::Scan {
                        source,
                        projection: Some(kept),
                        pushed_predicates,
                    };
                    n.output_schema = new_schema;
                    n.output_names = new_names;
                }
                stats.scans_pruned += 1;
                Some(map)
            } else {
                None
            }
        }
        PlanOp::Filter { input, predicate } => {
            if let Some(map) = apply_pruning(plan, input, live, remaps, stats) {
                let np = remap_cols(plan.exprs_mut(), predicate, |c| map[c]);
                let in_n = plan.node(input).cloned().unwrap();
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::Filter {
                        input,
                        predicate: np,
                    };
                    n.output_schema = in_n.output_schema;
                    n.output_names = in_n.output_names;
                }
                Some(map)
            } else {
                None
            }
        }
        PlanOp::Project { input, exprs } => {
            if let Some(map) = apply_pruning(plan, input, live, remaps, stats) {
                let live_set = live.get(&id);
                let ne: Vec<_> = exprs
                    .into_iter()
                    .enumerate()
                    .map(|(i, e)| {
                        if live_set.is_none_or(|s| s.contains(&i)) {
                            remap_cols(plan.exprs_mut(), e, |c| map[c])
                        } else {
                            plan.exprs_mut().lit_expr(ScalarValue::Null)
                        }
                    })
                    .collect();
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::Project { input, exprs: ne };
                    if let Some(s) = live_set {
                        for (i, ty) in n.output_schema.iter_mut().enumerate() {
                            if !s.contains(&i) {
                                *ty = LogicalType::Null;
                            }
                        }
                    }
                }
            }
            None
        }
        PlanOp::HashAggregate { input, mut spec } => {
            if let Some(map) = apply_pruning(plan, input, live, remaps, stats) {
                for g in &mut spec.group_by {
                    *g = map[*g];
                }
                for gs in &mut spec.grouping_sets {
                    for g in gs {
                        *g = map[*g];
                    }
                }
                for a in &mut spec.aggs {
                    *a = remap_agg_op(*a, &map);
                }
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::HashAggregate { input, spec };
                }
            }
            None
        }
        PlanOp::Sort { input, mut keys } => {
            if let Some(map) = apply_pruning(plan, input, live, remaps, stats) {
                for k in &mut keys {
                    k.col = map[k.col];
                }
                let in_n = plan.node(input).cloned().unwrap();
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::Sort { input, keys };
                    n.output_schema = in_n.output_schema;
                    n.output_names = in_n.output_names;
                }
                Some(map)
            } else {
                None
            }
        }
        PlanOp::TopK {
            input,
            mut keys,
            limit,
        } => {
            if let Some(map) = apply_pruning(plan, input, live, remaps, stats) {
                for k in &mut keys {
                    k.col = map[k.col];
                }
                let in_n = plan.node(input).cloned().unwrap();
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::TopK { input, keys, limit };
                    n.output_schema = in_n.output_schema;
                    n.output_names = in_n.output_names;
                }
                Some(map)
            } else {
                None
            }
        }
        PlanOp::Limit { input, .. }
        | PlanOp::Coalesce { input, .. }
        | PlanOp::Sink { input, .. } => {
            if let Some(map) = apply_pruning(plan, input, live, remaps, stats) {
                let in_n = plan.node(input).cloned().unwrap();
                if let Some(n) = plan.node_mut(id) {
                    n.output_schema = in_n.output_schema;
                    n.output_names = in_n.output_names;
                }
                Some(map)
            } else {
                None
            }
        }
        PlanOp::HashJoin {
            left,
            right,
            mut spec,
        } => {
            let old_ll = plan.node(left).map_or(0, |n| n.output_schema.len());
            let old_rl = plan.node(right).map_or(0, |n| n.output_schema.len());
            let lmap = apply_pruning(plan, left, live, remaps, stats);
            let rmap = apply_pruning(plan, right, live, remaps, stats);
            if lmap.is_none() && rmap.is_none() {
                None
            } else {
                let ln = plan.node(left).cloned().unwrap();
                let rn = plan.node(right).cloned().unwrap();
                let new_ll = ln.output_schema.len();
                if let Some(ref lm) = lmap {
                    for k in &mut spec.left_keys {
                        *k = lm[*k];
                    }
                }
                if let Some(ref rm) = rmap {
                    for k in &mut spec.right_keys {
                        *k = rm[*k];
                    }
                }
                if let Some((ref mut ra, ref mut rid)) = spec.residual {
                    *rid = remap_cols(ra, *rid, |c| {
                        if c < old_ll {
                            lmap.as_ref().map_or(c, |m| m[c])
                        } else {
                            let rc = c - old_ll;
                            new_ll + rmap.as_ref().map_or(rc, |m| m[rc])
                        }
                    });
                }
                let kind = spec.kind;
                let (ns, nn, out_map) = match kind {
                    JoinKind::Semi | JoinKind::Anti => {
                        let m = lmap.unwrap_or_else(|| (0..old_ll).collect());
                        (ln.output_schema, ln.output_names, m)
                    }
                    JoinKind::Mark => {
                        let mut m = lmap.unwrap_or_else(|| (0..old_ll).collect());
                        m.push(new_ll);
                        let (mut s, mut n) = (ln.output_schema, ln.output_names);
                        s.push(LogicalType::Bool);
                        n.push(alloc::string::String::from("_mark"));
                        (s, n, m)
                    }
                    _ => {
                        let mut m = lmap.unwrap_or_else(|| (0..old_ll).collect());
                        let rm = rmap.unwrap_or_else(|| (0..old_rl).collect());
                        m.extend(rm.into_iter().map(|c| new_ll + c));
                        let (mut s, mut n) = (ln.output_schema, ln.output_names);
                        s.extend(rn.output_schema);
                        n.extend(rn.output_names);
                        (s, n, m)
                    }
                };
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::HashJoin { left, right, spec };
                    n.output_schema = ns;
                    n.output_names = nn;
                }
                Some(out_map)
            }
        }
        other => {
            other.for_each_child(|c| {
                let _ = apply_pruning(plan, c, live, remaps, stats);
            });
            None
        }
    };
    remaps.insert(id, res.clone());
    res
}

fn mark_live(
    plan: &PlanArena,
    id: PlanId,
    needed: &BTreeSet<usize>,
    out: &mut BTreeMap<PlanId, BTreeSet<usize>>,
) {
    let entry = out.entry(id).or_default();
    let before = entry.len();
    entry.extend(needed.iter().copied());
    if entry.len() == before && before > 0 {
        return;
    }
    let Some(node) = plan.node(id) else {
        return;
    };
    match &node.op {
        PlanOp::Project { input, exprs } => {
            let mut cn = BTreeSet::new();
            for &c in needed {
                if let Some(&e) = exprs.get(c) {
                    cn.extend(collect_expr_cols(plan.exprs(), e));
                }
            }
            mark_live(plan, *input, &cn, out);
        }
        PlanOp::Filter { input, predicate } => {
            let mut cn = needed.clone();
            cn.extend(collect_expr_cols(plan.exprs(), *predicate));
            mark_live(plan, *input, &cn, out);
        }
        PlanOp::HashAggregate { input, spec } => {
            let mut cn: BTreeSet<usize> = spec.group_by.iter().copied().collect();
            for agg in &spec.aggs {
                if let AggOp::Count(c)
                | AggOp::CountDistinct(c)
                | AggOp::Sum(c)
                | AggOp::SumDistinct(c)
                | AggOp::Min(c)
                | AggOp::Max(c)
                | AggOp::Avg(c)
                | AggOp::AvgDistinct(c)
                | AggOp::ApproxCountDistinct(c)
                | AggOp::ApproxQuantile { col: c, .. }
                | AggOp::ApproxQuantileRel { col: c, .. } = *agg
                {
                    cn.insert(c);
                }
            }
            mark_live(plan, *input, &cn, out);
        }
        PlanOp::HashJoin { left, right, spec } => {
            let ll = plan.node(*left).map_or(0, |n| n.output_schema.len());
            let (mut ln, mut rn): (BTreeSet<usize>, BTreeSet<usize>) = (
                spec.left_keys.iter().copied().collect(),
                spec.right_keys.iter().copied().collect(),
            );
            if let Some((ra, rid)) = &spec.residual {
                for c in collect_expr_cols(ra, *rid) {
                    if c < ll {
                        ln.insert(c);
                    } else {
                        rn.insert(c - ll);
                    }
                }
            }
            for &c in needed {
                if c < ll {
                    ln.insert(c);
                } else if !matches!(spec.kind, JoinKind::Semi | JoinKind::Anti | JoinKind::Mark) {
                    rn.insert(c - ll);
                }
            }
            mark_live(plan, *left, &ln, out);
            mark_live(plan, *right, &rn, out);
        }
        PlanOp::Sort { input, keys } | PlanOp::TopK { input, keys, .. } => {
            let mut cn = needed.clone();
            for k in keys {
                cn.insert(k.col);
            }
            mark_live(plan, *input, &cn, out);
        }
        PlanOp::Limit { input, .. }
        | PlanOp::Coalesce { input, .. }
        | PlanOp::Sink { input, .. } => {
            mark_live(plan, *input, needed, out);
        }
        other => {
            // Any operator whose column indices are not remapped by `apply_pruning` requires all
            // columns of its direct children so child scans stay unpruned.
            other.for_each_child(|c| {
                let all_c: BTreeSet<usize> =
                    (0..plan.node(c).map_or(0, |n| n.output_schema.len())).collect();
                mark_live(plan, c, &all_c, out);
            });
        }
    }
}

fn enable_cost_based_dynamic_filters(
    plan: &mut PlanArena,
    id: PlanId,
    cfg: &OptimizerConfig,
    stats: &mut OptStats,
) {
    let Some(node) = plan.node(id).cloned() else {
        return;
    };
    node.op
        .for_each_child(|c| enable_cost_based_dynamic_filters(plan, c, cfg, stats));
    if let PlanOp::HashJoin {
        left,
        right,
        mut spec,
    } = node.op
    {
        let eligible = matches!(spec.kind, JoinKind::Inner | JoinKind::Semi)
            && !spec.left_keys.is_empty()
            && !spec.key_null_eq(0);
        let enable = eligible
            && (estimate_cardinality(plan, right, cfg)
                <= estimate_cardinality(plan, left, cfg) * 0.60
                || has_selective_filter(plan, right));
        spec.dynamic_filter = DynamicFilterPushdown {
            enabled: enable,
            high_penalty_pushdown: enable
                && matches!(plan.node(left).map(|n| &n.op), Some(PlanOp::Scan { .. })),
        };
        if enable {
            stats.dynamic_filters_enabled += 1;
        }
        if let Some(n) = plan.node_mut(id) {
            n.op = PlanOp::HashJoin { left, right, spec };
        }
    }
}

fn has_selective_filter(plan: &PlanArena, id: PlanId) -> bool {
    match plan.node(id).map(|n| &n.op) {
        Some(PlanOp::Filter { .. } | PlanOp::Limit { .. } | PlanOp::TopK { .. }) => true,
        Some(PlanOp::Scan {
            pushed_predicates, ..
        }) => !pushed_predicates.is_empty(),
        Some(PlanOp::Project { input, .. }) => has_selective_filter(plan, *input),
        _ => false,
    }
}

fn collect_expr_cols(arena: &ExprArena, id: ExprId) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    arena.visit_expr(id, &mut |_, n| {
        if let ExprNode::Col(ColId(c)) = n {
            out.insert(c as usize);
        }
    });
    out
}

fn remap_cols(arena: &mut ExprArena, id: ExprId, f: impl Fn(usize) -> usize) -> ExprId {
    arena.rewrite_expr(id, &mut |a, _, n| match n {
        ExprNode::Col(ColId(c)) => Some(a.col(ColId(f(c as usize) as u32))),
        _ => None,
    })
}
