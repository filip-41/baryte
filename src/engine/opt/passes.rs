//! Stage 3: Relational nanopasses (PIVOT lowering, top-N window elimination, Union-Find
//! predicate transfer, predicate pushdown + scan-predicate extraction, column pruning,
//! DPhyp / AdaptiveLinDP join ordering, and cost-based `DynamicFilterPushdown` enabling).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::{
    AggOp, AggregateSpec, BinaryOp, ColId, DynamicFilterPushdown, EvalDialect, ExprArena, ExprId,
    ExprNode, JoinKind, JoinSpec, PlanArena, PlanId, PlanOp, ScanSourceId, UnaryOp, WindowOp,
    try_lower_arena_conjunct_with,
};
use crate::model::columnar::{CmpOp, LogicalType, PredicateOp, ScalarValue, eval_stats_may_match};

use super::{OptStats, OptimizerConfig};
use crate::engine::EngineError;

/// Runs all Stage 3 relational nanopasses over `plan`.
pub(crate) fn run_relational_passes(
    plan: &mut PlanArena,
    config: &OptimizerConfig,
    stats: &mut OptStats,
) -> Result<(), EngineError> {
    let Some(root) = plan.root() else {
        return Ok(());
    };
    let r1 = lower_static_pivots(plan, root, config.pivot_static_limit)?;
    let r2 = pushdown_predicates_and_transfer(plan, r1, stats)?;
    let prev_elim = stats.top_n_windows_eliminated;
    let r3 = eliminate_top_n_windows(plan, r2, None, stats)?;
    let r4 = if stats.top_n_windows_eliminated > prev_elim {
        pushdown_predicates_and_transfer(plan, r3, stats)?
    } else {
        r3
    };
    let r5 = pushdown_scan_limits(plan, r4);
    let r6 = if config.enable_join_reorder {
        reorder_joins_dphyp(plan, r5, config, stats)?
    } else {
        r5
    };
    let r7 = prune_unused_scan_columns(plan, r6, stats);
    let r8 = simplify_projects(plan, r7)?;
    let r9 = pushdown_scan_limits(plan, r8);
    enable_cost_based_dynamic_filters(plan, r9, config, stats);
    plan.set_root(r9);
    Ok(())
}

fn map_node_children(
    plan: &mut PlanArena,
    id: PlanId,
    op: PlanOp,
    mut f: impl FnMut(&mut PlanArena, PlanId) -> Result<PlanId, EngineError>,
) -> Result<PlanId, EngineError> {
    let mapped = op.try_map_children(&mut |c| f(plan, c))?;
    if let Some(n) = plan.node_mut(id) {
        n.op = mapped;
    }
    Ok(id)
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
                    let (src_e, src_ty, mapped_op) = match agg_op_col(*op) {
                        Some(c) => {
                            let ty = in_n
                                .output_schema
                                .get(c)
                                .cloned()
                                .unwrap_or(LogicalType::Float64);
                            (
                                plan.exprs_mut().col(ColId(c as u32)),
                                ty,
                                replace_agg_col(*op, idx),
                            )
                        }
                        None => (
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
        other => map_node_children(plan, id, other, |p, c| lower_static_pivots(p, c, limit)),
    }
}

fn is_minmax_supported_type(ty: &LogicalType) -> bool {
    matches!(
        crate::engine::unwrap_dict_type(ty),
        LogicalType::Int32
            | LogicalType::Date32
            | LogicalType::Int64
            | LogicalType::Timestamp64 { .. }
            | LogicalType::Bool
            | LogicalType::Decimal { .. }
            | LogicalType::UInt64
            | LogicalType::Float64
            | LogicalType::Utf8
            | LogicalType::Binary
            | LogicalType::Variant
    )
}

fn eliminate_top_n_windows(
    plan: &mut PlanArena,
    id: PlanId,
    needed: Option<&BTreeSet<usize>>,
    stats: &mut OptStats,
) -> Result<PlanId, EngineError> {
    let Some(node) = plan.node(id).cloned() else {
        return Ok(id);
    };
    let dialect = node.dialect;
    match node.op {
        PlanOp::Project { input, exprs } => {
            let mut child_need = BTreeSet::new();
            match needed {
                Some(cols) => {
                    for &c in cols {
                        if let Some(&e) = exprs.get(c) {
                            child_need.extend(collect_expr_cols(plan.exprs(), e));
                        }
                    }
                }
                None => {
                    for &e in &exprs {
                        child_need.extend(collect_expr_cols(plan.exprs(), e));
                    }
                }
            }
            let ni = eliminate_top_n_windows(plan, input, Some(&child_need), stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(id)
            {
                n.op = PlanOp::Project { input: ni, exprs };
            }
            Ok(id)
        }
        PlanOp::Sort { input, .. } | PlanOp::TopK { input, .. } | PlanOp::Limit { input, .. } => {
            let child_need = needed.map(|s| {
                let mut cn = s.clone();
                if let PlanOp::Sort { keys, .. } | PlanOp::TopK { keys, .. } = &node.op {
                    cn.extend(keys.iter().map(|k| k.col));
                }
                cn
            });
            let ni = eliminate_top_n_windows(plan, input, child_need.as_ref(), stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(id)
            {
                n.op = match node.op {
                    PlanOp::Sort { keys, .. } => PlanOp::Sort { input: ni, keys },
                    PlanOp::TopK { keys, limit, .. } => PlanOp::TopK {
                        input: ni,
                        keys,
                        limit,
                    },
                    PlanOp::Limit { limit, offset, .. } => PlanOp::Limit {
                        input: ni,
                        limit,
                        offset,
                    },
                    _ => unreachable!(),
                };
            }
            Ok(id)
        }
        PlanOp::Filter { input, predicate } => {
            if let Some(wn) = plan.node(input).cloned()
                && let PlanOp::Window {
                    input: win_in,
                    spec,
                } = wn.op
                && spec.funcs.len() == 1
                && matches!(spec.funcs[0], WindowOp::RowNumber)
                && !wn.output_schema.is_empty()
            {
                let rn_col = wn.output_schema.len() - 1;
                let mut conjs = Vec::new();
                plan.exprs().split_and(predicate, &mut conjs);
                if let Some((rn_idx, k)) = conjs
                    .iter()
                    .enumerate()
                    .find_map(|(i, &c)| extract_rn_limit(plan.exprs(), c, rn_col).map(|k| (i, k)))
                {
                    let residual: Vec<ExprId> = conjs
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &c)| (i != rn_idx).then_some(c))
                        .collect();

                    // Case 1: Unpartitioned Top-N (`ROW_NUMBER() OVER (ORDER BY ...) <= k`).
                    if spec.partition_by.is_empty() && !spec.order_by.is_empty() {
                        let new_win_in = eliminate_top_n_windows(plan, win_in, None, stats)?;
                        let in_n = plan.node(new_win_in).cloned().unwrap();
                        let topk = plan.add_named_node(
                            dialect,
                            PlanOp::TopK {
                                input: new_win_in,
                                keys: spec.order_by.clone(),
                                limit: k,
                            },
                            in_n.output_schema,
                            in_n.output_names,
                        );
                        stats.top_n_windows_eliminated += 1;
                        let new_win = plan.add_named_node(
                            dialect,
                            PlanOp::Window { input: topk, spec },
                            wn.output_schema,
                            wn.output_names,
                        );
                        return wrap_filter(plan, new_win, &residual, dialect);
                    }

                    // Case 2: Partitioned Top-1 (`ROW_NUMBER() OVER (PARTITION BY K... [ORDER BY O]) = 1`)
                    // lowered directly to streaming `HashAggregate` when every live column is in
                    // `K... ∪ {O, rn}` (handling ties and `NULLS FIRST`/`NULLS LAST` exactly).
                    if !spec.partition_by.is_empty()
                        && k == 1
                        && dialect == EvalDialect::Sql3vl
                        && wn.dialect == EvalDialect::Sql3vl
                    {
                        let mut live_win: BTreeSet<usize> = match needed {
                            Some(s) => s.clone(),
                            None => (0..wn.output_schema.len()).collect(),
                        };
                        for &rc in &residual {
                            live_win.extend(collect_expr_cols(plan.exprs(), rc));
                        }
                        let mut group_by: Vec<usize> = Vec::with_capacity(spec.partition_by.len());
                        for &p in &spec.partition_by {
                            if !group_by.contains(&p) {
                                group_by.push(p);
                            }
                        }
                        let eff_order: Vec<_> = spec
                            .order_by
                            .iter()
                            .copied()
                            .filter(|sk| !group_by.contains(&sk.col))
                            .collect();
                        let mut needs_ord = false;
                        let mut legal = true;
                        for &c in &live_win {
                            if c == rn_col || group_by.contains(&c) {
                                continue;
                            }
                            if eff_order.len() == 1 && c == eff_order[0].col {
                                needs_ord = true;
                            } else {
                                legal = false;
                                break;
                            }
                        }
                        if legal {
                            let new_win_in = eliminate_top_n_windows(plan, win_in, None, stats)?;
                            let in_n = plan.node(new_win_in).cloned().unwrap();
                            let ord_ok = !needs_ord
                                || in_n
                                    .output_schema
                                    .get(eff_order[0].col)
                                    .is_some_and(is_minmax_supported_type);
                            if ord_ok {
                                let aggs = if needs_ord {
                                    let sk = eff_order[0];
                                    let mm = if sk.descending {
                                        AggOp::Max(sk.col)
                                    } else {
                                        AggOp::Min(sk.col)
                                    };
                                    if sk.nulls_first {
                                        alloc::vec![mm, AggOp::CountStar, AggOp::Count(sk.col)]
                                    } else {
                                        alloc::vec![mm]
                                    }
                                } else {
                                    Vec::new()
                                };
                                let agg_spec = AggregateSpec::new(group_by.clone(), aggs);
                                if let Ok(agg_schema) = crate::engine::aggregate_output_schema(
                                    &in_n.output_schema,
                                    &agg_spec,
                                ) {
                                    let mut agg_names: Vec<_> = group_by
                                        .iter()
                                        .map(|&c| {
                                            in_n.output_names
                                                .get(c)
                                                .cloned()
                                                .unwrap_or_else(|| alloc::format!("col_{c}"))
                                        })
                                        .collect();
                                    if needs_ord {
                                        let sk = eff_order[0];
                                        agg_names.push(
                                            in_n.output_names.get(sk.col).cloned().unwrap_or_else(
                                                || alloc::format!("col_{}", sk.col),
                                            ),
                                        );
                                        if sk.nulls_first {
                                            agg_names
                                                .push(alloc::string::String::from("_top1_cnt_all"));
                                            agg_names
                                                .push(alloc::string::String::from("_top1_cnt_nn"));
                                        }
                                    }
                                    let agg_id = plan.add_named_node(
                                        dialect,
                                        PlanOp::HashAggregate {
                                            input: new_win_in,
                                            spec: agg_spec,
                                        },
                                        agg_schema,
                                        agg_names,
                                    );
                                    let g_len = group_by.len();
                                    let mut proj_exprs = Vec::with_capacity(wn.output_schema.len());
                                    let mut proj_schema = wn.output_schema.clone();
                                    for (c, ty) in proj_schema.iter_mut().enumerate() {
                                        if c == rn_col {
                                            proj_exprs.push(
                                                plan.exprs_mut().lit_expr(ScalarValue::Int64(1)),
                                            );
                                        } else if let Some(gi) =
                                            group_by.iter().position(|&p| p == c)
                                        {
                                            proj_exprs.push(plan.exprs_mut().col(ColId(gi as u32)));
                                        } else if needs_ord && c == eff_order[0].col {
                                            let mm_col = plan.exprs_mut().col(ColId(g_len as u32));
                                            if eff_order[0].nulls_first {
                                                let cnt_all =
                                                    plan.exprs_mut().col(ColId((g_len + 1) as u32));
                                                let cnt_nn =
                                                    plan.exprs_mut().col(ColId((g_len + 2) as u32));
                                                let has_null = plan.exprs_mut().binary(
                                                    BinaryOp::Gt,
                                                    cnt_all,
                                                    cnt_nn,
                                                );
                                                let null_lit =
                                                    plan.exprs_mut().lit_expr(ScalarValue::Null);
                                                proj_exprs.push(plan.exprs_mut().case_expr(
                                                    &[(has_null, null_lit)],
                                                    Some(mm_col),
                                                ));
                                            } else {
                                                proj_exprs.push(mm_col);
                                            }
                                        } else {
                                            *ty = LogicalType::Null;
                                            proj_exprs
                                                .push(plan.exprs_mut().lit_expr(ScalarValue::Null));
                                        }
                                    }
                                    let proj_id = plan.add_named_node(
                                        dialect,
                                        PlanOp::Project {
                                            input: agg_id,
                                            exprs: proj_exprs,
                                        },
                                        proj_schema,
                                        wn.output_names,
                                    );
                                    stats.top_n_windows_eliminated += 1;
                                    return wrap_filter(plan, proj_id, &residual, dialect);
                                }
                            }
                        }
                    }
                }
            }
            let child_need = needed.map(|s| {
                let mut cn = s.clone();
                cn.extend(collect_expr_cols(plan.exprs(), predicate));
                cn
            });
            let ni = eliminate_top_n_windows(plan, input, child_need.as_ref(), stats)?;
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
        other => map_node_children(plan, id, other, |p, c| {
            eliminate_top_n_windows(p, c, None, stats)
        }),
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
    let (eff_op, k) = if is_rn(l) {
        (op, as_i64(r)?)
    } else if is_rn(r) {
        let flipped = match op {
            BinaryOp::Ge => BinaryOp::Le,
            BinaryOp::Gt => BinaryOp::Lt,
            BinaryOp::Eq => BinaryOp::Eq,
            _ => return None,
        };
        (flipped, as_i64(l)?)
    } else {
        return None;
    };
    match eff_op {
        BinaryOp::Le if k >= 0 => usize::try_from(k).ok(),
        BinaryOp::Lt if k >= 1 => usize::try_from(k - 1).ok(),
        BinaryOp::Eq if k == 1 => Some(1),
        _ => None,
    }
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
            plan.exprs().split_and(predicate, &mut conjs);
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
        other => map_node_children(plan, id, other, |p, c| {
            pushdown_predicates_and_transfer(p, c, stats)
        }),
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
            limit: None,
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
                    limit: None,
                };
            }
            wrap_filter(plan, target, &residual, dialect)
        }
        PlanOp::Filter { input, predicate } => {
            let mut combined = Vec::new();
            plan.exprs().split_and(predicate, &mut combined);
            combined.extend_from_slice(conjuncts);
            push_conjuncts_into(plan, input, &combined, dialect, stats)
        }
        PlanOp::HashJoin {
            left,
            right,
            mut spec,
        } => {
            let left_schema = plan
                .node(left)
                .map_or(&[][..], |n| n.output_schema.as_slice())
                .to_vec();
            let right_schema = plan
                .node(right)
                .map_or(&[][..], |n| n.output_schema.as_slice())
                .to_vec();
            let l_len = left_schema.len();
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
                    if matches!(spec.kind, JoinKind::Inner | JoinKind::Semi)
                        && try_transfer_join_pred(
                            plan.exprs_mut(),
                            &spec,
                            &mut uf,
                            &left_schema,
                            &right_schema,
                            l_len,
                            c,
                            &cols,
                            true,
                            &mut rc,
                        )
                    {
                        stats.predicates_pushed += 1;
                    }
                } else if cols.iter().all(|&col| col >= l_len)
                    && matches!(spec.kind, JoinKind::Inner | JoinKind::Right)
                {
                    rc.push(plan.exprs_mut().remap_cols(c, |x| x - l_len));
                    stats.predicates_pushed += 1;
                    if spec.kind == JoinKind::Inner
                        && try_transfer_join_pred(
                            plan.exprs_mut(),
                            &spec,
                            &mut uf,
                            &left_schema,
                            &right_schema,
                            l_len,
                            c,
                            &cols,
                            false,
                            &mut lc,
                        )
                    {
                        stats.predicates_pushed += 1;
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
        PlanOp::HashAggregate { input, .. } | PlanOp::Project { input, .. } if !matches!(&t_node.op, PlanOp::HashAggregate { spec, .. } if !spec.grouping_sets.is_empty()) =>
        {
            let col_map: Vec<Option<usize>> = match &t_node.op {
                PlanOp::HashAggregate { spec, .. } => {
                    spec.group_by.iter().map(|&c| Some(c)).collect()
                }
                PlanOp::Project { exprs, .. } => exprs
                    .iter()
                    .map(|&e| match plan.exprs().node(e) {
                        Some(ExprNode::Col(ColId(s))) => Some(s as usize),
                        _ => None,
                    })
                    .collect(),
                _ => unreachable!(),
            };
            let (push, stay) = partition_mapped_conjuncts(
                plan.exprs_mut(),
                conjuncts,
                |col| col_map.get(col).copied().flatten(),
                stats,
            );
            let ni = push_conjuncts_into(plan, input, &push, dialect, stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(target)
            {
                n.op = match t_node.op {
                    PlanOp::HashAggregate { spec, .. } => PlanOp::HashAggregate { input: ni, spec },
                    PlanOp::Project { exprs, .. } => PlanOp::Project { input: ni, exprs },
                    _ => unreachable!(),
                };
            }
            wrap_filter(plan, target, &stay, dialect)
        }
        _ => {
            let nt = pushdown_predicates_and_transfer(plan, target, stats)?;
            wrap_filter(plan, nt, conjuncts, dialect)
        }
    }
}

fn partition_mapped_conjuncts(
    exprs: &mut ExprArena,
    conjuncts: &[ExprId],
    map_col: impl Fn(usize) -> Option<usize>,
    stats: &mut OptStats,
) -> (Vec<ExprId>, Vec<ExprId>) {
    let (mut push, mut stay) = (Vec::new(), Vec::new());
    for &c in conjuncts {
        let cols = collect_expr_cols(exprs, c);
        if !cols.is_empty() && cols.iter().all(|&col| map_col(col).is_some()) {
            push.push(exprs.remap_cols(c, |col| map_col(col).unwrap_or(col)));
            stats.predicates_pushed += 1;
        } else {
            stay.push(c);
        }
    }
    (push, stay)
}

#[allow(clippy::too_many_arguments)]
fn try_transfer_join_pred(
    exprs: &mut ExprArena,
    spec: &JoinSpec,
    uf: &mut ColUnionFind,
    left_schema: &[LogicalType],
    right_schema: &[LogicalType],
    l_len: usize,
    c: ExprId,
    cols: &BTreeSet<usize>,
    left_to_right: bool,
    target: &mut Vec<ExprId>,
) -> bool {
    if cols.len() != 1 {
        return false;
    }
    let c0 = *cols.iter().next().unwrap();
    let pair = if left_to_right {
        spec.left_keys
            .iter()
            .zip(&spec.right_keys)
            .find(|&(&lk, _)| uf.find(lk) == uf.find(c0))
            .map(|(_, &rk)| (left_schema.get(c0), right_schema.get(rk), rk))
    } else {
        spec.left_keys
            .iter()
            .zip(&spec.right_keys)
            .find(|&(_, &rk)| uf.find(l_len + rk) == uf.find(c0))
            .map(|(&lk, _)| (right_schema.get(c0 - l_len), left_schema.get(lk), lk))
    };
    if let Some((st, dt, dk)) = pair
        && can_transfer_join_pred(exprs, c, c0, st, dt)
    {
        target.push(exprs.remap_cols(c, |x| if x == c0 { dk } else { x }));
        return true;
    }
    false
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
                pushed_predicates,
                limit: None,
                ..
            } => Some((n.output_schema.clone(), pushed_predicates.clone())),
            _ => None,
        }
    };
    let (Some((ls, lp)), Some((rs, rp))) = (scan_info(plan, left), scan_info(plan, right)) else {
        return;
    };
    let push_preds = |plan: &mut PlanArena,
                      dst: PlanId,
                      src_preds: &[crate::model::columnar::ScanPredicate],
                      src_k: usize,
                      dst_k: usize,
                      stats: &mut OptStats| {
        for p in src_preds.iter().filter(|p| p.col == src_k) {
            if let Some(n) = plan.node_mut(dst)
                && let PlanOp::Scan {
                    pushed_predicates,
                    limit: None,
                    ..
                } = &mut n.op
            {
                let mut c = p.clone();
                c.col = dst_k;
                if !pushed_predicates.contains(&c) {
                    pushed_predicates.push(c);
                    stats.predicates_pushed += 1;
                }
            }
        }
    };
    for (&lk, &rk) in spec.left_keys.iter().zip(&spec.right_keys) {
        let (Some(lt), Some(rt)) = (ls.get(lk), rs.get(rk)) else {
            continue;
        };
        if crate::engine::unwrap_dict_type(lt) != crate::engine::unwrap_dict_type(rt) {
            continue;
        }
        push_preds(plan, right, &lp, lk, rk, stats);
        if spec.kind == JoinKind::Inner {
            push_preds(plan, left, &rp, rk, lk, stats);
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

fn lookup_source_map<'a, V>(source: &ScanSourceId, map: &'a BTreeMap<String, V>) -> Option<&'a V> {
    match source {
        ScanSourceId::Named(s) => map
            .get(s.as_str())
            .or_else(|| map.get(s.to_ascii_lowercase().as_str())),
        ScanSourceId::Input(_) => map.get("input"),
    }
}

fn pushdown_scan_limits(plan: &mut PlanArena, root: PlanId) -> PlanId {
    fn count_refs(plan: &PlanArena, id: PlanId, counts: &mut [u32]) {
        if let Some(c) = counts.get_mut(id.0 as usize) {
            *c = c.saturating_add(1);
            if *c > 1 {
                return;
            }
        }
        if let Some(n) = plan.node(id) {
            n.op.for_each_child(|ch| count_refs(plan, ch, counts));
        }
    }
    fn push(plan: &mut PlanArena, id: PlanId, cap: usize, refs: &[u32]) -> bool {
        if refs.get(id.0 as usize).copied().unwrap_or(2) != 1 {
            return false;
        }
        match plan.node(id).map(|n| &n.op) {
            Some(PlanOp::Scan {
                pushed_predicates, ..
            }) if pushed_predicates.is_empty() => {
                if let Some(n) = plan.node_mut(id)
                    && let PlanOp::Scan { limit, .. } = &mut n.op
                {
                    *limit = Some(limit.map_or(cap, |p| p.min(cap)));
                    return true;
                }
                false
            }
            Some(PlanOp::Project { input, .. }) => {
                let inp = *input;
                push(plan, inp, cap, refs)
            }
            _ => false,
        }
    }
    fn rewrite(plan: &mut PlanArena, id: PlanId, refs: &[u32]) -> PlanId {
        let Some(node) = plan.node(id).cloned() else {
            return id;
        };
        if let PlanOp::Limit {
            input,
            limit: Some(n),
            offset,
        } = node.op
        {
            let ni = rewrite(plan, input, refs);
            if refs.get(id.0 as usize).copied().unwrap_or(2) == 1
                && push(plan, ni, offset.saturating_add(n), refs)
                && offset == 0
            {
                return ni;
            }
            if ni != input
                && let Some(s) = plan.node_mut(id)
            {
                s.op = PlanOp::Limit {
                    input: ni,
                    limit: Some(n),
                    offset,
                };
            }
            return id;
        }
        let mapped = node
            .op
            .try_map_children(&mut |c| Ok::<_, ()>(rewrite(plan, c, refs)))
            .unwrap();
        if let Some(s) = plan.node_mut(id) {
            s.op = mapped;
        }
        id
    }
    let mut refs = alloc::vec![0u32; plan.len()];
    count_refs(plan, root, &mut refs);
    rewrite(plan, root, &refs)
}

fn estimate_cardinality(plan: &PlanArena, id: PlanId, cfg: &OptimizerConfig) -> f64 {
    let Some(node) = plan.node(id) else {
        return 1_000.0;
    };
    match &node.op {
        PlanOp::Scan {
            source,
            projection,
            pushed_predicates,
            limit,
        } => {
            let tstats = lookup_source_map(source, &cfg.table_stats);
            let base = tstats.map_or_else(
                || {
                    lookup_source_map(source, &cfg.source_row_estimates)
                        .copied()
                        .unwrap_or(10_000) as f64
                },
                |ts| ts.row_count as f64,
            );
            let sel: f64 = pushed_predicates
                .iter()
                .map(|pred| {
                    let orig = projection
                        .as_ref()
                        .and_then(|p| p.get(pred.col).copied())
                        .unwrap_or(pred.col);
                    tstats
                        .and_then(|ts| ts.columns.get(orig).map(|cs| (ts.row_count, cs)))
                        .map_or(0.25, |(rc, cs)| {
                            if let (Some(min), Some(max)) = (&cs.min, &cs.max)
                                && !eval_stats_may_match(
                                    pred,
                                    min,
                                    max,
                                    cs.null_count.unwrap_or(0),
                                    rc,
                                )
                            {
                                return 0.0;
                            }
                            match &pred.op {
                                PredicateOp::IsNull if rc > 0 => {
                                    cs.null_count.map_or(0.1, |nc| nc as f64 / rc as f64)
                                }
                                PredicateOp::IsNotNull if rc > 0 => cs
                                    .null_count
                                    .map_or(0.9, |nc| rc.saturating_sub(nc) as f64 / rc as f64),
                                PredicateOp::Cmp(CmpOp::Eq, _) => {
                                    cs.ndv.map_or(0.25, |ndv| 1.0 / ndv.max(1) as f64)
                                }
                                PredicateOp::InList(vs) => cs.ndv.map_or(0.25, |ndv| {
                                    (vs.len() as f64 / ndv.max(1) as f64).min(1.0)
                                }),
                                _ => 0.25,
                            }
                        })
                })
                .product();
            let est = (base * sel).max(1.0);
            limit.map_or(est, |l| est.min(l as f64))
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
        | PlanOp::Distinct { input, .. } => estimate_cardinality(plan, *input, cfg),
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
        other => map_node_children(plan, id, other, |p, c| {
            reorder_joins_dphyp(p, c, cfg, stats)
        }),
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

fn agg_op_col(op: AggOp) -> Option<usize> {
    match op {
        AggOp::Count(c)
        | AggOp::CountDistinct(c)
        | AggOp::Sum(c)
        | AggOp::SumDistinct(c)
        | AggOp::Min(c)
        | AggOp::Max(c)
        | AggOp::Avg(c)
        | AggOp::AvgDistinct(c)
        | AggOp::ApproxCountDistinct(c)
        | AggOp::ApproxQuantile { col: c, .. }
        | AggOp::ApproxQuantileRel { col: c, .. } => Some(c),
        AggOp::CountStar | AggOp::Grouping(_) | AggOp::GroupingOrdered { .. } => None,
    }
}

fn replace_agg_col(op: AggOp, c: usize) -> AggOp {
    match op {
        AggOp::Count(_) => AggOp::Count(c),
        AggOp::CountDistinct(_) => AggOp::CountDistinct(c),
        AggOp::Sum(_) => AggOp::Sum(c),
        AggOp::SumDistinct(_) => AggOp::SumDistinct(c),
        AggOp::Min(_) => AggOp::Min(c),
        AggOp::Max(_) => AggOp::Max(c),
        AggOp::Avg(_) => AggOp::Avg(c),
        AggOp::AvgDistinct(_) => AggOp::AvgDistinct(c),
        AggOp::ApproxCountDistinct(_) => AggOp::ApproxCountDistinct(c),
        AggOp::ApproxQuantile { q, .. } => AggOp::ApproxQuantile { col: c, q },
        AggOp::ApproxQuantileRel { q, alpha, .. } => AggOp::ApproxQuantileRel { col: c, q, alpha },
        other => other,
    }
}

fn copy_input_meta(plan: &mut PlanArena, id: PlanId, input: PlanId, new_op: Option<PlanOp>) {
    let in_n = plan.node(input).cloned().unwrap();
    if let Some(n) = plan.node_mut(id) {
        if let Some(op) = new_op {
            n.op = op;
        }
        n.output_schema = in_n.output_schema;
        n.output_names = in_n.output_names;
    }
}

fn remap_agg_spec(spec: &mut AggregateSpec, map: &[usize]) {
    for g in &mut spec.group_by {
        *g = map[*g];
    }
    for gs in &mut spec.grouping_sets {
        for g in gs {
            *g = map[*g];
        }
    }
    for a in &mut spec.aggs {
        *a = remap_agg_op(*a, map);
    }
}

fn remap_agg_op(op: AggOp, map: &[usize]) -> AggOp {
    agg_op_col(op).map_or(op, |c| replace_agg_col(op, map[c]))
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
            limit,
        } => {
            let mut need = live.get(&id).cloned().unwrap_or_default();
            for sp in &pushed_predicates {
                need.insert(sp.col);
            }
            if need.len() < node.output_schema.len() {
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
                        limit,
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
        PlanOp::Filter { input, .. }
        | PlanOp::Sort { input, .. }
        | PlanOp::TopK { input, .. }
        | PlanOp::Limit { input, .. } => {
            apply_pruning(plan, input, live, remaps, stats).map(|map| {
                let new_op = match node.op {
                    PlanOp::Filter { predicate, .. } => Some(PlanOp::Filter {
                        input,
                        predicate: plan.exprs_mut().remap_cols(predicate, |c| map[c]),
                    }),
                    PlanOp::Sort { mut keys, .. } => {
                        keys.iter_mut().for_each(|k| k.col = map[k.col]);
                        Some(PlanOp::Sort { input, keys })
                    }
                    PlanOp::TopK {
                        mut keys, limit, ..
                    } => {
                        keys.iter_mut().for_each(|k| k.col = map[k.col]);
                        Some(PlanOp::TopK { input, keys, limit })
                    }
                    PlanOp::Limit { .. } => None,
                    _ => unreachable!(),
                };
                copy_input_meta(plan, id, input, new_op);
                map
            })
        }
        PlanOp::Project { input, exprs } => {
            if let Some(map) = apply_pruning(plan, input, live, remaps, stats) {
                let live_set = live.get(&id);
                let ne: Vec<_> = exprs
                    .into_iter()
                    .enumerate()
                    .map(|(i, e)| {
                        if live_set.is_none_or(|s| s.contains(&i)) {
                            plan.exprs_mut().remap_cols(e, |c| map[c])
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
                remap_agg_spec(&mut spec, &map);
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::HashAggregate { input, spec };
                }
            }
            None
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
                    spec.left_keys.iter_mut().for_each(|k| *k = lm[*k]);
                }
                if let Some(ref rm) = rmap {
                    spec.right_keys.iter_mut().for_each(|k| *k = rm[*k]);
                }
                if let Some((ref mut ra, ref mut rid)) = spec.residual {
                    *rid = ra.remap_cols(*rid, |c| {
                        if c < old_ll {
                            lmap.as_ref().map_or(c, |m| m[c])
                        } else {
                            let rc = c - old_ll;
                            new_ll + rmap.as_ref().map_or(rc, |m| m[rc])
                        }
                    });
                }
                let (ns, nn) = PlanArena::join_output_meta(
                    spec.kind,
                    &ln.output_schema,
                    &ln.output_names,
                    &rn.output_schema,
                    &rn.output_names,
                );
                let mut out_map = lmap.unwrap_or_else(|| (0..old_ll).collect());
                match spec.kind {
                    JoinKind::Semi | JoinKind::Anti => {}
                    JoinKind::Mark => out_map.push(new_ll),
                    _ => {
                        let rm = rmap.unwrap_or_else(|| (0..old_rl).collect());
                        out_map.extend(rm.into_iter().map(|c| new_ll + c));
                    }
                }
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
                if let Some(c) = agg_op_col(*agg) {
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
        PlanOp::Limit { input, .. } => {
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

fn is_identity_project(
    plan: &PlanArena,
    input: PlanId,
    exprs: &[ExprId],
    out_schema: &[LogicalType],
) -> bool {
    let Some(in_n) = plan.node(input) else {
        return false;
    };
    exprs.len() == in_n.output_schema.len()
        && out_schema == in_n.output_schema.as_slice()
        && exprs
            .iter()
            .enumerate()
            .all(|(i, &e)| matches!(plan.exprs().node(e), Some(ExprNode::Col(ColId(c))) if c as usize == i))
}

fn can_fuse_projects(arena: &ExprArena, inner: &[ExprId], outer: &[ExprId]) -> bool {
    let mut counts = alloc::vec![0usize; inner.len()];
    let mut oob = false;
    for &e in outer {
        arena.visit_expr(e, &mut |_, n| {
            if let ExprNode::Col(ColId(c)) = n {
                if let Some(slot) = counts.get_mut(c as usize) {
                    *slot += 1;
                } else {
                    oob = true;
                }
            }
        });
    }
    if oob {
        return false;
    }
    inner.iter().enumerate().all(|(i, &ie)| {
        counts[i] == 1 || matches!(arena.node(ie), Some(ExprNode::Col(_) | ExprNode::Lit(_)))
    })
}

fn simplify_projects(plan: &mut PlanArena, id: PlanId) -> Result<PlanId, EngineError> {
    let Some(node) = plan.node(id).cloned() else {
        return Ok(id);
    };
    match node.op {
        PlanOp::Project { input, mut exprs } => {
            let mut cur_in = simplify_projects(plan, input)?;
            while let Some(in_n) = plan.node(cur_in).cloned() {
                if let PlanOp::Project {
                    input: grand_in,
                    exprs: inner_exprs,
                } = in_n.op
                    && can_fuse_projects(plan.exprs(), &inner_exprs, &exprs)
                {
                    for e in &mut exprs {
                        *e = plan.exprs_mut().rewrite_expr(*e, &mut |_, _, n| match n {
                            ExprNode::Col(ColId(c)) => inner_exprs.get(c as usize).copied(),
                            _ => None,
                        });
                    }
                    cur_in = grand_in;
                    continue;
                }
                break;
            }
            if is_identity_project(plan, cur_in, &exprs, &node.output_schema) {
                if let Some(in_n) = plan.node_mut(cur_in)
                    && !node.output_names.is_empty()
                    && node.output_names.len() == in_n.output_schema.len()
                    && !in_n.output_names.iter().any(|n| n == "_delim_match")
                {
                    in_n.output_names = node.output_names;
                }
                return Ok(cur_in);
            }
            if let Some(n) = plan.node_mut(id) {
                n.op = PlanOp::Project {
                    input: cur_in,
                    exprs,
                };
            }
            Ok(id)
        }
        PlanOp::HashAggregate { input, mut spec } => {
            let mut cur_in = simplify_projects(plan, input)?;
            if let Some(in_n) = plan.node(cur_in).cloned()
                && let PlanOp::Project {
                    input: grand_in,
                    exprs,
                } = in_n.op
            {
                let bare: Option<Vec<usize>> = exprs
                    .iter()
                    .map(|&e| match plan.exprs().node(e) {
                        Some(ExprNode::Col(ColId(c))) => Some(c as usize),
                        _ => None,
                    })
                    .collect();
                if let Some(map) = bare {
                    remap_agg_spec(&mut spec, &map);
                    cur_in = grand_in;
                }
            }
            if let Some(n) = plan.node_mut(id) {
                n.op = PlanOp::HashAggregate {
                    input: cur_in,
                    spec,
                };
            }
            Ok(id)
        }
        other => map_node_children(plan, id, other, simplify_projects),
    }
}

fn is_scan_backed(plan: &PlanArena, id: PlanId) -> bool {
    match plan.node(id).map(|n| &n.op) {
        Some(PlanOp::Scan { .. }) => true,
        Some(PlanOp::Filter { input, .. } | PlanOp::Project { input, .. }) => {
            is_scan_backed(plan, *input)
        }
        _ => false,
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
        let left_est = estimate_cardinality(plan, left, cfg);
        let right_est = estimate_cardinality(plan, right, cfg);
        let enable =
            eligible && (right_est <= left_est * 0.60 || has_selective_filter(plan, right));
        let high_leverage = right_est > 0.0 && (left_est / right_est) >= 25.0;
        spec.dynamic_filter = DynamicFilterPushdown {
            enabled: enable,
            high_penalty_pushdown: enable && is_scan_backed(plan, left) && high_leverage,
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
            pushed_predicates,
            limit,
            ..
        }) => !pushed_predicates.is_empty() || limit.is_some(),
        Some(PlanOp::Project { input, .. }) => has_selective_filter(plan, *input),
        _ => false,
    }
}

fn can_transfer_join_pred(
    arena: &ExprArena,
    pred: ExprId,
    col_idx: usize,
    src_ty: Option<&LogicalType>,
    dst_ty: Option<&LogicalType>,
) -> bool {
    let (Some(st), Some(dt)) = (src_ty, dst_ty) else {
        return false;
    };
    let (st, dt) = (
        crate::engine::unwrap_dict_type(st),
        crate::engine::unwrap_dict_type(dt),
    );
    if st != dt || matches!(st, LogicalType::Variant) {
        return false;
    }
    let is_col = |id: ExprId| matches!(arena.node(id), Some(ExprNode::Col(ColId(c))) if c as usize == col_idx);
    let is_lit = |id: ExprId| matches!(arena.node(id), Some(ExprNode::Lit(_)));
    match arena.node(pred) {
        Some(ExprNode::Unary(UnaryOp::IsNotNull, a)) => is_col(a),
        Some(ExprNode::Binary(op, l, r)) if op.to_cmp_op().is_some() => {
            (is_col(l) && is_lit(r)) || (is_lit(l) && is_col(r))
        }
        Some(ExprNode::Between(a, lo, hi, _, _)) => is_col(a) && is_lit(lo) && is_lit(hi),
        Some(ExprNode::InList(a, start, n)) => {
            is_col(a) && arena.args(start, n).iter().all(|&id| is_lit(id))
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn make_join_plan(
        left_ty: LogicalType,
        right_ty: LogicalType,
        build_pred: impl FnOnce(&mut ExprArena) -> ExprId,
    ) -> (PlanArena, PlanId, PlanId) {
        let mut plan = PlanArena::new();
        let l = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("l")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![left_ty.clone()],
            vec![String::from("a")],
        );
        let r = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("r")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![right_ty.clone()],
            vec![String::from("b")],
        );
        let j = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::HashJoin {
                left: l,
                right: r,
                spec: JoinSpec::new(JoinKind::Inner, vec![0], vec![0]),
            },
            vec![left_ty.clone(), right_ty.clone()],
            vec![String::from("a"), String::from("b")],
        );
        let pred = build_pred(plan.exprs_mut());
        let f = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Filter {
                input: j,
                predicate: pred,
            },
            vec![left_ty, right_ty],
            vec![String::from("a"), String::from("b")],
        );
        plan.set_root(f);
        (plan, l, r)
    }

    #[test]
    fn join_predicate_transfer_guards_heterogeneous_and_cast_exprs() {
        // 1. Matching Int64 keys + direct comparison transfers to right scan.
        let (mut plan, _l, r) = make_join_plan(LogicalType::Int64, LogicalType::Int64, |a| {
            let c0 = a.col(ColId(0));
            let ten = a.lit_expr(ScalarValue::Int64(10));
            a.binary(BinaryOp::Gt, c0, ten)
        });
        let mut stats = OptStats::default();
        let cfg = OptimizerConfig {
            enable_join_reorder: false,
            ..OptimizerConfig::default()
        };
        run_relational_passes(&mut plan, &cfg, &mut stats).unwrap();
        let PlanOp::Scan {
            pushed_predicates, ..
        } = &plan.node(r).unwrap().op
        else {
            panic!("expected right scan");
        };
        assert_eq!(pushed_predicates.len(), 1);

        // 2. Heterogeneous Int64 vs Float64 keys must NOT transfer predicate across keys.
        let (mut het_plan, _l2, r2) =
            make_join_plan(LogicalType::Int64, LogicalType::Float64, |a| {
                let c0 = a.col(ColId(0));
                let ten = a.lit_expr(ScalarValue::Int64(10));
                a.binary(BinaryOp::Gt, c0, ten)
            });
        let mut stats2 = OptStats::default();
        run_relational_passes(&mut het_plan, &cfg, &mut stats2).unwrap();
        let PlanOp::Scan {
            pushed_predicates: rp2,
            ..
        } = &het_plan.node(r2).unwrap().op
        else {
            panic!("expected right scan");
        };
        assert!(rp2.is_empty());

        // 3. Float64 CAST predicate (sensitive to -0.0 vs +0.0) must NOT transfer to right side.
        let (mut f_plan, _l3, r3) =
            make_join_plan(LogicalType::Float64, LogicalType::Float64, |a| {
                let c0 = a.col(ColId(0));
                let cast = a.cast(c0, LogicalType::Utf8);
                let neg_zero = a.lit_expr(ScalarValue::Utf8(String::from("-0.0")));
                a.binary(BinaryOp::Eq, cast, neg_zero)
            });
        let mut stats3 = OptStats::default();
        run_relational_passes(&mut f_plan, &cfg, &mut stats3).unwrap();
        // Right child of HashJoin must still be bare Scan (no Filter pushed onto right).
        let root_node = f_plan.node(f_plan.root().unwrap()).unwrap();
        let PlanOp::HashJoin { right, .. } = root_node.op else {
            panic!("expected HashJoin root");
        };
        assert_eq!(right, r3);
        let PlanOp::Scan {
            pushed_predicates: rp3,
            ..
        } = &f_plan.node(r3).unwrap().op
        else {
            panic!("expected right scan");
        };
        assert!(rp3.is_empty());
    }

    #[test]
    fn count_star_prunes_scan_to_zero_columns() {
        let mut plan = PlanArena::new();
        let scan = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("events")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64, LogicalType::Utf8, LogicalType::Float64],
            vec![String::from("id"), String::from("tag"), String::from("val")],
        );
        let agg = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::HashAggregate {
                input: scan,
                spec: AggregateSpec::new(Vec::new(), vec![AggOp::CountStar]),
            },
            vec![LogicalType::Int64],
            vec![String::from("cnt")],
        );
        plan.set_root(agg);

        let mut stats = OptStats::default();
        run_relational_passes(&mut plan, &OptimizerConfig::default(), &mut stats).unwrap();
        assert_eq!(stats.scans_pruned, 1);
        let PlanOp::Scan { projection, .. } = &plan.node(scan).unwrap().op else {
            panic!("expected scan");
        };
        assert_eq!(projection.as_deref(), Some(&[][..]));
        assert!(plan.node(scan).unwrap().output_schema.is_empty());
    }

    #[test]
    fn scan_limit_pushdown_and_table_stats_join_reorder() {
        use crate::model::columnar::{ColumnStats, IndexStats, TableStats};

        // 1. Limit(Project(Scan)) with offset=0 pushes limit into Scan and drops Limit.
        let mut p = PlanArena::new();
        let sc = p.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("t")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64],
            vec![String::from("a")],
        );
        let c0 = p.exprs_mut().col(ColId(0));
        let one = p.exprs_mut().lit_expr(ScalarValue::Int64(1));
        let add = p.exprs_mut().binary(BinaryOp::Add, c0, one);
        let pr = p.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Project {
                input: sc,
                exprs: vec![add],
            },
            vec![LogicalType::Int64],
            vec![String::from("x")],
        );
        let lim = p.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Limit {
                input: pr,
                limit: Some(5),
                offset: 0,
            },
            vec![LogicalType::Int64],
            vec![String::from("x")],
        );
        p.set_root(lim);
        let mut stats = OptStats::default();
        run_relational_passes(&mut p, &OptimizerConfig::default(), &mut stats).unwrap();
        assert_eq!(p.root(), Some(pr));
        assert!(matches!(
            p.node(sc).unwrap().op,
            PlanOp::Scan { limit: Some(5), .. }
        ));

        // 2. Limit(Scan) with offset > 0 pushes cap = offset + limit and preserves Limit.
        let mut p2 = PlanArena::new();
        let sc2 = p2.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("t")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64],
            vec![String::from("a")],
        );
        let lim2 = p2.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Limit {
                input: sc2,
                limit: Some(5),
                offset: 10,
            },
            vec![LogicalType::Int64],
            vec![String::from("a")],
        );
        p2.set_root(lim2);
        run_relational_passes(&mut p2, &OptimizerConfig::default(), &mut stats).unwrap();
        assert_eq!(p2.root(), Some(lim2));
        assert!(matches!(
            p2.node(sc2).unwrap().op,
            PlanOp::Scan {
                limit: Some(15),
                ..
            }
        ));

        // 3. TableStats drives join reorder (swaps small-left / large-right).
        let (mut jp, _l, _r) = make_join_plan(LogicalType::Int64, LogicalType::Int64, |a| {
            a.lit_expr(ScalarValue::Bool(true))
        });
        let mut cfg = OptimizerConfig::default();
        cfg.table_stats.insert(
            String::from("l"),
            TableStats {
                row_count: 100,
                columns: vec![ColumnStats {
                    ndv: Some(50),
                    null_count: Some(0),
                    min: Some(ScalarValue::Int64(1)),
                    max: Some(ScalarValue::Int64(100)),
                }],
                sorted_prefix: vec![0],
                indexes: vec![IndexStats {
                    name: String::from("pk_l"),
                    cols: vec![0],
                    unique: true,
                }],
            },
        );
        cfg.table_stats.insert(
            String::from("r"),
            TableStats {
                row_count: 100_000,
                ..TableStats::default()
            },
        );
        let mut jstats = OptStats::default();
        run_relational_passes(&mut jp, &cfg, &mut jstats).unwrap();
        assert_eq!(jstats.joins_reordered, 1);
    }
}
