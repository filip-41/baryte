//! Stage 3: Relational nanopasses (PIVOT lowering, top-N window elimination, Union-Find
//! predicate transfer, predicate pushdown + scan-predicate extraction, column pruning,
//! DPhyp / AdaptiveLinDP join ordering, and cost-based `DynamicFilterPushdown` enabling).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::{
    AggOp, AggregateSpec, BinaryOp, BuiltinId, ColId, DynamicFilterPushdown, EvalDialect,
    ExprArena, ExprId, ExprNode, JoinKind, JoinSpec, PlanArena, PlanId, PlanOp, ScanSourceId,
    SetOpKind, UnaryOp, WindowOp, try_lower_arena_conjunct_with,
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
    let has_pivot = plan
        .nodes()
        .iter()
        .any(|n| matches!(n.op, PlanOp::Pivot { .. }));
    let r1 = if has_pivot {
        lower_static_pivots(plan, root, config.pivot_static_limit)?
    } else {
        root
    };
    let has_filter_or_join = plan
        .nodes()
        .iter()
        .any(|n| matches!(n.op, PlanOp::Filter { .. } | PlanOp::HashJoin { .. }));
    let r2 = if has_filter_or_join {
        pushdown_predicates_and_transfer(plan, r1, stats)?
    } else {
        r1
    };
    let prev_elim = stats.top_n_windows_eliminated;
    let has_window = plan
        .nodes()
        .iter()
        .any(|n| matches!(n.op, PlanOp::Window { .. }));
    let r3 = if has_window {
        eliminate_top_n_windows(plan, r2, None, stats)?
    } else {
        r2
    };
    let r4 = if stats.top_n_windows_eliminated > prev_elim {
        pushdown_predicates_and_transfer(plan, r3, stats)?
    } else {
        r3
    };
    let has_limit = plan
        .nodes()
        .iter()
        .any(|n| matches!(n.op, PlanOp::Limit { .. }));
    let r5 = if has_limit {
        pushdown_scan_limits(plan, r4)
    } else {
        r4
    };
    let has_join = plan
        .nodes()
        .iter()
        .any(|n| matches!(n.op, PlanOp::HashJoin { .. }));
    let r6 = if config.enable_join_reorder && has_join {
        reorder_joins_dphyp(plan, r5, config, stats)?
    } else {
        r5
    };
    let has_scan = plan
        .nodes()
        .iter()
        .any(|n| matches!(n.op, PlanOp::Scan { .. }));
    let r7 = if has_scan {
        prune_unused_scan_columns(plan, r6, stats)
    } else {
        r6
    };
    let r8 = simplify_projects(plan, r7)?;
    let r9 = if has_limit {
        pushdown_scan_limits(plan, r8)
    } else {
        r8
    };
    if has_join {
        enable_cost_based_dynamic_filters(plan, r9, config, stats);
    }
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
                return push_pivot_preagg(
                    plan,
                    id,
                    ni,
                    dialect,
                    on_col,
                    in_values,
                    group_by,
                    aggs,
                    node.output_schema,
                    node.output_names,
                );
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

/// Pushes a streaming `HashAggregate(GROUP BY [group_by..., on_col], aggs)` below a dynamic or
/// wide `PlanOp::Pivot` so parallel `PipelineGraph` execution collapses millions of raw input rows
/// into at most one row per distinct `(group_by..., on_col)` cell before pivoting.
#[allow(clippy::too_many_arguments)]
fn push_pivot_preagg(
    plan: &mut PlanArena,
    id: PlanId,
    ni: PlanId,
    dialect: EvalDialect,
    on_col: usize,
    in_values: Vec<ScalarValue>,
    group_by: Vec<usize>,
    aggs: Vec<(AggOp, String)>,
    out_schema: Vec<LogicalType>,
    out_names: Vec<String>,
) -> Result<PlanId, EngineError> {
    macro_rules! keep_as_is {
        () => {{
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
        }};
    }
    let Some(in_n) = plan.node(ni).cloned() else {
        keep_as_is!();
    };
    if aggs.is_empty() || matches!(in_n.op, PlanOp::HashAggregate { .. }) {
        keep_as_is!();
    }

    let mut stage1_gb = Vec::with_capacity(group_by.len() + 1);
    let mut intern_gb = |c: usize| {
        stage1_gb.iter().position(|&x| x == c).unwrap_or_else(|| {
            stage1_gb.push(c);
            stage1_gb.len() - 1
        })
    };
    let new_gb: Vec<usize> = group_by.iter().map(|&g| intern_gb(g)).collect();
    let new_on_col = intern_gb(on_col);

    let stage1_ops: Vec<AggOp> = aggs.iter().map(|(op, _)| *op).collect();
    let stage1_spec = AggregateSpec::new(stage1_gb.clone(), stage1_ops);
    let Ok(stage1_schema) =
        crate::engine::aggregate_output_schema(&in_n.output_schema, &stage1_spec)
    else {
        keep_as_is!();
    };

    let static_vals = !in_values.is_empty();
    let mut outer_aggs = Vec::with_capacity(aggs.len());
    let mut needs_zero_coalesce = Vec::with_capacity(aggs.len());
    let mut any_zero_coalesce = false;
    for (i, (op, alias)) in aggs.iter().enumerate() {
        let c_out = stage1_gb.len() + i;
        let mapped = match *op {
            AggOp::Sum(_) => Some((AggOp::Sum(c_out), false)),
            AggOp::Avg(_) => Some((AggOp::Avg(c_out), false)),
            AggOp::Min(_) => Some((AggOp::Min(c_out), false)),
            AggOp::Max(_) => Some((AggOp::Max(c_out), false)),
            AggOp::ApproxQuantile { .. } | AggOp::ApproxQuantileRel { .. }
                if c_out < stage1_schema.len()
                    && crate::engine::hash_agg::agg_state_kind(
                        AggOp::Min(c_out),
                        &stage1_schema,
                    )
                    .is_ok() =>
            {
                Some((AggOp::Min(c_out), false))
            }
            AggOp::CountStar | AggOp::Count(_) | AggOp::ApproxCountDistinct(_) if static_vals => {
                Some((AggOp::Min(c_out), true))
            }
            _ => None,
        };
        let Some((outer_op, zc)) = mapped else {
            keep_as_is!();
        };
        any_zero_coalesce |= zc;
        needs_zero_coalesce.push(zc);
        outer_aggs.push((outer_op, alias.clone()));
    }
    let expected_out_cols = group_by.len() + in_values.len() * aggs.len();
    if any_zero_coalesce
        && (out_schema.len() != expected_out_cols || out_names.len() != expected_out_cols)
    {
        keep_as_is!();
    }

    let mut stage1_names: Vec<String> = stage1_gb
        .iter()
        .map(|&c| {
            in_n.output_names
                .get(c)
                .cloned()
                .unwrap_or_else(|| alloc::format!("col_{c}"))
        })
        .collect();
    for (i, (_, alias)) in aggs.iter().enumerate() {
        stage1_names.push(alloc::format!("_piv_agg_{i}_{alias}"));
    }
    let stage1_id = plan.add_named_node(
        dialect,
        PlanOp::HashAggregate {
            input: ni,
            spec: stage1_spec,
        },
        stage1_schema,
        stage1_names,
    );
    let num_vals = in_values.len();
    let num_gb = group_by.len();
    let num_aggs = aggs.len();
    if let Some(n) = plan.node_mut(id) {
        n.op = PlanOp::Pivot {
            input: stage1_id,
            on_col: new_on_col,
            in_values,
            group_by: new_gb,
            aggs: outer_aggs,
            dynamic: true,
        };
    }
    if !any_zero_coalesce {
        return Ok(id);
    }
    let mut proj_exprs = Vec::with_capacity(expected_out_cols);
    for g in 0..num_gb {
        proj_exprs.push(plan.exprs_mut().col(ColId(g as u32)));
    }
    for vi in 0..num_vals {
        for (ai, &zc) in needs_zero_coalesce.iter().enumerate() {
            let col_idx = num_gb + vi * num_aggs + ai;
            let col_e = plan.exprs_mut().col(ColId(col_idx as u32));
            if zc {
                let zero = plan.exprs_mut().lit_expr(ScalarValue::Int64(0));
                proj_exprs.push(plan.exprs_mut().call(BuiltinId::Coalesce, &[col_e, zero]));
            } else {
                proj_exprs.push(col_e);
            }
        }
    }
    Ok(plan.add_named_node(
        dialect,
        PlanOp::Project {
            input: id,
            exprs: proj_exprs,
        },
        out_schema,
        out_names,
    ))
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
        PlanOp::HashAggregate { input, spec } => {
            let mut child_need: BTreeSet<usize> = spec.group_by.iter().copied().collect();
            for gs in &spec.grouping_sets {
                child_need.extend(gs.iter().copied());
            }
            for &agg in &spec.aggs {
                if let Some(c) = agg_op_col(agg) {
                    child_need.insert(c);
                }
            }
            let ni = eliminate_top_n_windows(plan, input, Some(&child_need), stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(id)
            {
                n.op = PlanOp::HashAggregate { input: ni, spec };
            }
            Ok(id)
        }
        PlanOp::HashJoin { left, right, spec } => {
            let ll = plan.node(left).map_or(0, |n| n.output_schema.len());
            let (l_need, r_need) = match needed {
                Some(cols) => {
                    let mut ln: BTreeSet<usize> = spec.left_keys.iter().copied().collect();
                    let mut rn: BTreeSet<usize> = spec.right_keys.iter().copied().collect();
                    if let Some((ra, rid)) = &spec.residual {
                        for c in collect_expr_cols(ra, *rid) {
                            if c < ll {
                                ln.insert(c);
                            } else {
                                rn.insert(c - ll);
                            }
                        }
                    }
                    for &c in cols {
                        if c < ll {
                            ln.insert(c);
                        } else if !matches!(
                            spec.kind,
                            JoinKind::Semi | JoinKind::Anti | JoinKind::Mark
                        ) {
                            rn.insert(c - ll);
                        }
                    }
                    (Some(ln), Some(rn))
                }
                None => (None, None),
            };
            let nl = eliminate_top_n_windows(plan, left, l_need.as_ref(), stats)?;
            let nr = eliminate_top_n_windows(plan, right, r_need.as_ref(), stats)?;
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
        PlanOp::Distinct { input, on_cols } => {
            let child_need = if on_cols.is_empty() {
                None
            } else {
                needed.map(|s| {
                    let mut cn = s.clone();
                    cn.extend(on_cols.iter().copied());
                    cn
                })
            };
            let ni = eliminate_top_n_windows(plan, input, child_need.as_ref(), stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(id)
            {
                n.op = PlanOp::Distinct { input: ni, on_cols };
            }
            Ok(id)
        }
        PlanOp::Filter { input, predicate } => {
            // Strictly guarded on tie-free `WindowOp::RowNumber`: NEVER rewrite `RANK` or
            // `DENSE_RANK`, where ties at rank `k` can produce arbitrarily more than `k` rows.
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
                if let Some((rn_idx, k, subsumed)) = conjs.iter().enumerate().find_map(|(i, &c)| {
                    extract_rn_limit(plan.exprs(), c, rn_col).map(|(k, sub)| (i, k, sub))
                }) {
                    let residual: Vec<ExprId> = conjs
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &c)| (!subsumed || i != rn_idx).then_some(c))
                        .collect();
                    let mut live_win: BTreeSet<usize> = match needed {
                        Some(s) => s.clone(),
                        None => (0..wn.output_schema.len()).collect(),
                    };
                    for &rc in &residual {
                        live_win.extend(collect_expr_cols(plan.exprs(), rc));
                    }

                    // Case 1: Unpartitioned Top-N (`ROW_NUMBER() OVER ([ORDER BY ...]) <= k`)
                    // with arbitrary payload columns. When `rn_col` is dead and the predicate is
                    // fully subsumed, eliminate `Window` completely into `Project(TopK|Limit)`.
                    if spec.partition_by.is_empty() {
                        let mut in_need: BTreeSet<usize> =
                            live_win.iter().copied().filter(|&c| c < rn_col).collect();
                        for sk in &spec.order_by {
                            in_need.insert(sk.col);
                        }
                        let new_win_in =
                            eliminate_top_n_windows(plan, win_in, Some(&in_need), stats)?;
                        let in_n = plan.node(new_win_in).cloned().unwrap();
                        let bounded = if !spec.order_by.is_empty() {
                            plan.add_named_node(
                                wn.dialect,
                                PlanOp::TopK {
                                    input: new_win_in,
                                    keys: spec.order_by.clone(),
                                    limit: k,
                                },
                                in_n.output_schema.clone(),
                                in_n.output_names.clone(),
                            )
                        } else {
                            plan.add_named_node(
                                wn.dialect,
                                PlanOp::Limit {
                                    input: new_win_in,
                                    limit: Some(k),
                                    offset: 0,
                                },
                                in_n.output_schema.clone(),
                                in_n.output_names.clone(),
                            )
                        };
                        stats.top_n_windows_eliminated += 1;
                        let out_node = if subsumed && !live_win.contains(&rn_col) {
                            let mut proj_exprs: Vec<ExprId> = (0..rn_col)
                                .map(|c| plan.exprs_mut().col(ColId(c as u32)))
                                .collect();
                            proj_exprs.push(plan.exprs_mut().lit_expr(ScalarValue::Int64(0)));
                            plan.add_named_node(
                                wn.dialect,
                                PlanOp::Project {
                                    input: bounded,
                                    exprs: proj_exprs,
                                },
                                wn.output_schema,
                                wn.output_names,
                            )
                        } else {
                            plan.add_named_node(
                                wn.dialect,
                                PlanOp::Window {
                                    input: bounded,
                                    spec,
                                },
                                wn.output_schema,
                                wn.output_names,
                            )
                        };
                        return wrap_filter(plan, out_node, &residual, dialect);
                    }

                    // Case 2: Partitioned Top-1 / `DISTINCT ON`
                    // (`ROW_NUMBER() OVER (PARTITION BY K... [ORDER BY O...]) = 1`)
                    // lowered directly to streaming `HashAggregate` when:
                    // - every live column is in `K... ∪ {O_0, rn}` (tiebreakers `O_1..` cannot
                    //   change `O_0`'s winning value!), OR
                    // - `eff_order` is empty and at most one payload column `P` is live (`MIN(P)`
                    //   always belongs to an actual row of partition `K`).
                    if !spec.partition_by.is_empty()
                        && k == 1
                        && subsumed
                        && dialect == EvalDialect::Sql3vl
                        && wn.dialect == EvalDialect::Sql3vl
                    {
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
                        // `(col_idx, descending, nulls_first)` for the single extra aggregated col.
                        let mut extra_agg: Option<(usize, bool, bool)> = None;
                        let mut legal = true;
                        for &c in &live_win {
                            if c == rn_col || group_by.contains(&c) {
                                continue;
                            }
                            if !eff_order.is_empty() {
                                if c == eff_order[0].col {
                                    extra_agg = Some((
                                        eff_order[0].col,
                                        eff_order[0].descending,
                                        eff_order[0].nulls_first,
                                    ));
                                } else {
                                    legal = false;
                                    break;
                                }
                            } else if extra_agg.is_none() {
                                // Unordered `DISTINCT ON (K)` with a single payload column:
                                // `MIN(c)` is guaranteed to come from an existing row in group `K`.
                                extra_agg = Some((c, false, false));
                            } else {
                                // Two or more independent payload columns could come from
                                // different rows under `MIN`/`MAX`; refuse rewrite.
                                legal = false;
                                break;
                            }
                        }
                        if legal {
                            let new_win_in = eliminate_top_n_windows(plan, win_in, None, stats)?;
                            let in_n = plan.node(new_win_in).cloned().unwrap();
                            let ord_ok = extra_agg.is_none_or(|(col, _, _)| {
                                col < in_n.output_schema.len()
                                    && crate::engine::hash_agg::agg_state_kind(
                                        AggOp::Min(col),
                                        &in_n.output_schema,
                                    )
                                    .is_ok()
                            });
                            if ord_ok {
                                let aggs = if let Some((col, descending, nulls_first)) = extra_agg {
                                    let mm = if descending {
                                        AggOp::Max(col)
                                    } else {
                                        AggOp::Min(col)
                                    };
                                    if nulls_first {
                                        alloc::vec![mm, AggOp::CountStar, AggOp::Count(col)]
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
                                    if let Some((col, _, nulls_first)) = extra_agg {
                                        agg_names.push(
                                            in_n.output_names
                                                .get(col)
                                                .cloned()
                                                .unwrap_or_else(|| alloc::format!("col_{col}")),
                                        );
                                        if nulls_first {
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
                                        } else if let Some((col, _, nulls_first)) = extra_agg
                                            && c == col
                                        {
                                            let mm_col = plan.exprs_mut().col(ColId(g_len as u32));
                                            if nulls_first {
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

/// Extracts `(upper_limit, fully_subsumed)` from a 1-based `ROW_NUMBER()` predicate.
fn extract_rn_limit(arena: &ExprArena, pred: ExprId, rn_col: usize) -> Option<(usize, bool)> {
    let as_i64 = |id: ExprId| match arena.node(id)? {
        ExprNode::Lit(i) => match arena.lit(i)? {
            ScalarValue::Int64(v) => Some(*v),
            ScalarValue::Int32(v) => Some(i64::from(*v)),
            _ => None,
        },
        _ => None,
    };
    let is_rn = |id: ExprId| matches!(arena.node(id), Some(ExprNode::Col(ColId(c))) if c as usize == rn_col);
    match arena.node(pred)? {
        ExprNode::Binary(op, l, r) => {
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
                BinaryOp::Le => Some((usize::try_from(k.max(0)).ok()?, true)),
                BinaryOp::Lt => Some((usize::try_from(k.saturating_sub(1).max(0)).ok()?, true)),
                BinaryOp::Eq if k <= 0 => Some((0, true)),
                BinaryOp::Eq if k == 1 => Some((1, true)),
                BinaryOp::Eq => Some((usize::try_from(k).ok()?, false)),
                _ => None,
            }
        }
        ExprNode::Between(col, lo, hi, negated, symmetric) if !negated => {
            if !is_rn(col) {
                return None;
            }
            let (mut a, mut b) = (as_i64(lo)?, as_i64(hi)?);
            if symmetric && a > b {
                core::mem::swap(&mut a, &mut b);
            }
            if a > b || b < 1 {
                return Some((0, true));
            }
            let hi_u = usize::try_from(b).ok()?;
            Some((hi_u, a <= 1))
        }
        ExprNode::InList(col, start, n) if is_rn(col) && n > 0 => {
            let mut vals = Vec::with_capacity(n as usize);
            for &arg in arena.args(start, n) {
                vals.push(as_i64(arg)?);
            }
            let max_v = vals.iter().copied().max().unwrap_or(0);
            if max_v < 1 {
                return Some((0, true));
            }
            let max_u = usize::try_from(max_v).ok()?;
            let subsumed = vals.len() <= max_u
                && vals.iter().all(|&v| v >= 1)
                && (1..=max_v).all(|target| vals.contains(&target));
            Some((max_u, subsumed))
        }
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
                    if !pushed_predicates.contains(&sp) {
                        pushed_predicates.push(sp);
                        stats.predicates_pushed += 1;
                    }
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
        PlanOp::Sort { input, keys } => {
            stats.predicates_pushed += conjuncts.len();
            let ni = push_conjuncts_into(plan, input, conjuncts, dialect, stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(target)
            {
                n.op = PlanOp::Sort { input: ni, keys };
            }
            Ok(target)
        }
        PlanOp::Distinct { input, on_cols } => {
            let (push, stay) = partition_mapped_conjuncts(
                plan.exprs_mut(),
                conjuncts,
                |col| (on_cols.is_empty() || on_cols.contains(&col)).then_some(col),
                stats,
            );
            let ni = push_conjuncts_into(plan, input, &push, dialect, stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(target)
            {
                n.op = PlanOp::Distinct { input: ni, on_cols };
            }
            wrap_filter(plan, target, &stay, dialect)
        }
        PlanOp::Window { input, spec } => {
            // Only conjuncts referencing solely `partition_by` columns are partition-invariant
            // under SQL3VL and safe to push below `Window`.
            let (push, stay) = partition_mapped_conjuncts(
                plan.exprs_mut(),
                conjuncts,
                |col| spec.partition_by.contains(&col).then_some(col),
                stats,
            );
            let ni = push_conjuncts_into(plan, input, &push, dialect, stats)?;
            if ni != input
                && let Some(n) = plan.node_mut(target)
            {
                n.op = PlanOp::Window { input: ni, spec };
            }
            wrap_filter(plan, target, &stay, dialect)
        }
        PlanOp::SetOp {
            kind: SetOpKind::Union,
            left,
            right,
            all,
        } => {
            let union_schema = &t_node.output_schema;
            let left_schema = plan
                .node(left)
                .map_or(&[][..], |n| n.output_schema.as_slice())
                .to_vec();
            let right_schema = plan
                .node(right)
                .map_or(&[][..], |n| n.output_schema.as_slice())
                .to_vec();
            let schemas_aligned =
                left_schema.len() == union_schema.len() && right_schema.len() == union_schema.len();
            let (mut lc, mut rc, mut stay) = (Vec::new(), Vec::new(), Vec::new());
            for &c in conjuncts {
                let cols = collect_expr_cols(plan.exprs(), c);
                if !schemas_aligned || cols.is_empty() {
                    stay.push(c);
                    continue;
                }
                if let (Some(l_expr), Some(r_expr)) = (
                    remap_union_branch_expr(plan.exprs_mut(), c, &cols, &left_schema, union_schema),
                    remap_union_branch_expr(
                        plan.exprs_mut(),
                        c,
                        &cols,
                        &right_schema,
                        union_schema,
                    ),
                ) {
                    lc.push(l_expr);
                    rc.push(r_expr);
                    stats.predicates_pushed += 1;
                } else {
                    stay.push(c);
                }
            }
            let (nl, nr) = if left == right {
                let nl = push_conjuncts_into(plan, left, &lc, dialect, stats)?;
                (nl, nl)
            } else {
                (
                    push_conjuncts_into(plan, left, &lc, dialect, stats)?,
                    push_conjuncts_into(plan, right, &rc, dialect, stats)?,
                )
            };
            if (nl != left || nr != right)
                && let Some(n) = plan.node_mut(target)
            {
                n.op = PlanOp::SetOp {
                    kind: SetOpKind::Union,
                    left: nl,
                    right: nr,
                    all,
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

fn is_safe_union_widening(branch_ty: &LogicalType, union_ty: &LogicalType) -> bool {
    matches!(
        (branch_ty, union_ty),
        (LogicalType::Null, _)
            | (
                LogicalType::Int32,
                LogicalType::Int64 | LogicalType::Float64
            )
            | (LogicalType::Int64, LogicalType::Float64)
    )
}

fn remap_union_branch_expr(
    exprs: &mut ExprArena,
    pred: ExprId,
    cols: &BTreeSet<usize>,
    branch_schema: &[LogicalType],
    union_schema: &[LogicalType],
) -> Option<ExprId> {
    let mut needs_cast = false;
    for &c in cols {
        let bt = crate::engine::unwrap_dict_type(branch_schema.get(c)?);
        let ut = crate::engine::unwrap_dict_type(union_schema.get(c)?);
        if bt != ut {
            if is_safe_union_widening(&bt, &ut) {
                needs_cast = true;
            } else {
                return None;
            }
        }
    }
    if !needs_cast {
        return Some(exprs.remap_cols(pred, |c| c));
    }
    Some(exprs.rewrite_expr(pred, &mut |arena, _, node| match node {
        ExprNode::Col(ColId(c)) => {
            let idx = c as usize;
            let bt = crate::engine::unwrap_dict_type(&branch_schema[idx]);
            let ut = crate::engine::unwrap_dict_type(&union_schema[idx]);
            if bt != ut {
                let col_e = arena.col(ColId(c));
                Some(arena.cast(col_e, ut))
            } else {
                None
            }
        }
        _ => None,
    }))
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

const DPHYP_MAX_RELS: usize = 12;

#[derive(Clone)]
struct JoinGraphLeaf {
    plan_id: PlanId,
    n_cols: usize,
    card: f64,
    base_card: f64,
    col_ndvs: Vec<Option<f64>>,
}

#[derive(Clone, Copy)]
struct JoinGraphEdge {
    a_rel: usize,
    a_col: usize,
    b_rel: usize,
    b_col: usize,
    null_eq: bool,
}

#[derive(Clone)]
enum JoinTree {
    Leaf(usize),
    Join {
        left: alloc::boxed::Box<JoinTree>,
        right: alloc::boxed::Box<JoinTree>,
    },
}

#[derive(Clone, Copy)]
struct DpEntry {
    card: f64,
    cost: f64,
    left: u32,
    right: u32,
}

fn is_eligible_inner_join(plan: &PlanArena, id: PlanId, root_dialect: EvalDialect) -> bool {
    plan.node(id).is_some_and(|n| {
        n.dialect == root_dialect
            && matches!(
                &n.op,
                PlanOp::HashJoin { spec, .. }
                    if spec.kind == JoinKind::Inner
                        && !spec.has_residual()
                        && !spec.left_keys.is_empty()
            )
    })
}

fn extract_leaf_stats(
    plan: &PlanArena,
    id: PlanId,
    cfg: &OptimizerConfig,
) -> (f64, Vec<Option<f64>>) {
    let mut cur = id;
    let out_len = plan.node(id).map_or(0, |n| n.output_schema.len());
    let mut col_map: Vec<Option<usize>> = (0..out_len).map(Some).collect();
    for _ in 0..16 {
        let Some(n) = plan.node(cur) else { break };
        match &n.op {
            PlanOp::Scan {
                source, projection, ..
            } => {
                let tstats = lookup_source_map(source, &cfg.table_stats);
                let base_card = tstats.map_or_else(
                    || {
                        lookup_source_map(source, &cfg.source_row_estimates)
                            .copied()
                            .unwrap_or(10_000) as f64
                    },
                    |ts| ts.row_count.max(1) as f64,
                );
                let ndvs = col_map
                    .into_iter()
                    .map(|mc| {
                        let c = mc?;
                        let orig = projection
                            .as_ref()
                            .and_then(|p| p.get(c).copied())
                            .unwrap_or(c);
                        tstats?.columns.get(orig)?.ndv.map(|v| v.max(1) as f64)
                    })
                    .collect();
                return (base_card.max(1.0), ndvs);
            }
            PlanOp::Filter { input, .. }
            | PlanOp::Sort { input, .. }
            | PlanOp::TopK { input, .. }
            | PlanOp::Limit { input, .. }
            | PlanOp::Distinct { input, .. } => {
                cur = *input;
            }
            PlanOp::Project { input, exprs } => {
                for mc in &mut col_map {
                    *mc = mc.and_then(|c| {
                        let e = *exprs.get(c)?;
                        match plan.exprs().node(e) {
                            Some(ExprNode::Col(ColId(s))) => Some(s as usize),
                            _ => None,
                        }
                    });
                }
                cur = *input;
            }
            _ => break,
        }
    }
    (
        estimate_cardinality(plan, id, cfg).max(1.0),
        alloc::vec![None; out_len],
    )
}

#[allow(clippy::too_many_arguments)]
fn collect_inner_join_graph(
    plan: &mut PlanArena,
    id: PlanId,
    root_dialect: EvalDialect,
    cfg: &OptimizerConfig,
    stats: &mut OptStats,
    leaves: &mut Vec<JoinGraphLeaf>,
    edges: &mut Vec<JoinGraphEdge>,
    any_leaf_changed: &mut bool,
) -> Result<(Vec<(usize, usize)>, JoinTree), EngineError> {
    let Some(node) = plan.node(id).cloned() else {
        return Err(EngineError::InvalidPlan("missing join node"));
    };
    if node.dialect == root_dialect
        && let PlanOp::HashJoin { left, right, spec } = &node.op
        && spec.kind == JoinKind::Inner
        && !spec.has_residual()
        && !spec.left_keys.is_empty()
    {
        let (l_map, l_tree) = collect_inner_join_graph(
            plan,
            *left,
            root_dialect,
            cfg,
            stats,
            leaves,
            edges,
            any_leaf_changed,
        )?;
        let (r_map, r_tree) = collect_inner_join_graph(
            plan,
            *right,
            root_dialect,
            cfg,
            stats,
            leaves,
            edges,
            any_leaf_changed,
        )?;
        for (ki, (&lk, &rk)) in spec.left_keys.iter().zip(&spec.right_keys).enumerate() {
            let &(a_rel, a_col) = l_map
                .get(lk)
                .ok_or(EngineError::InvalidPlan("join left key out of bounds"))?;
            let &(b_rel, b_col) = r_map
                .get(rk)
                .ok_or(EngineError::InvalidPlan("join right key out of bounds"))?;
            edges.push(JoinGraphEdge {
                a_rel,
                a_col,
                b_rel,
                b_col,
                null_eq: spec.key_null_eq(ki),
            });
        }
        let mut combined = l_map;
        combined.extend(r_map);
        return Ok((
            combined,
            JoinTree::Join {
                left: alloc::boxed::Box::new(l_tree),
                right: alloc::boxed::Box::new(r_tree),
            },
        ));
    }
    if node.dialect == root_dialect
        && let PlanOp::Project { input, exprs } = &node.op
        && is_eligible_inner_join(plan, *input, root_dialect)
        && exprs
            .iter()
            .all(|&e| matches!(plan.exprs().node(e), Some(ExprNode::Col(_))))
    {
        let (inner_map, tree) = collect_inner_join_graph(
            plan,
            *input,
            root_dialect,
            cfg,
            stats,
            leaves,
            edges,
            any_leaf_changed,
        )?;
        let mapped: Vec<(usize, usize)> = exprs
            .iter()
            .map(|&e| {
                let Some(ExprNode::Col(ColId(c))) = plan.exprs().node(e) else {
                    unreachable!()
                };
                inner_map[c as usize]
            })
            .collect();
        return Ok((mapped, tree));
    }

    let opt_leaf = reorder_joins_dphyp(plan, id, cfg, stats)?;
    if opt_leaf != id {
        *any_leaf_changed = true;
    }
    let leaf_node = plan
        .node(opt_leaf)
        .cloned()
        .ok_or(EngineError::InvalidPlan("missing join leaf"))?;
    let card = estimate_cardinality(plan, opt_leaf, cfg).max(1.0);
    let (base_card, col_ndvs) = extract_leaf_stats(plan, opt_leaf, cfg);
    let idx = leaves.len();
    let n_cols = leaf_node.output_schema.len();
    leaves.push(JoinGraphLeaf {
        plan_id: opt_leaf,
        n_cols,
        card,
        base_card,
        col_ndvs,
    });
    Ok(((0..n_cols).map(|c| (idx, c)).collect(), JoinTree::Leaf(idx)))
}

#[inline]
fn leaf_ndv(leaf: &JoinGraphLeaf, col: usize) -> f64 {
    leaf.col_ndvs
        .get(col)
        .copied()
        .flatten()
        .unwrap_or(leaf.base_card.max(leaf.card))
        .max(1.0)
}

#[inline]
fn join_step_cost(left_card: f64, right_card: f64, out_card: f64) -> f64 {
    left_card + 2.5 * right_card + 0.25 * out_card
}

fn estimate_subset_join_card(
    leaves: &[JoinGraphLeaf],
    edges: &[JoinGraphEdge],
    in_s1: impl Fn(usize) -> bool,
    in_s2: impl Fn(usize) -> bool,
    c1: f64,
    c2: f64,
) -> Option<f64> {
    let mut connected = false;
    let mut denom = 1.0f64;
    for e in edges {
        let crosses = (in_s1(e.a_rel) && in_s2(e.b_rel)) || (in_s1(e.b_rel) && in_s2(e.a_rel));
        if crosses {
            connected = true;
            let ndv = leaf_ndv(&leaves[e.a_rel], e.a_col)
                .max(leaf_ndv(&leaves[e.b_rel], e.b_col))
                .max(1.0);
            denom = (denom * ndv).min(c1 * c2);
        }
    }
    connected.then(|| ((c1 * c2) / denom.max(1.0)).clamp(1.0, c1 * c2))
}

fn is_graph_connected(n: usize, edges: &[JoinGraphEdge]) -> bool {
    if n <= 1 {
        return true;
    }
    let mut seen = alloc::vec![false; n];
    let mut stack = alloc::vec![0usize];
    seen[0] = true;
    let mut count = 1usize;
    while let Some(u) = stack.pop() {
        for e in edges {
            let next = if e.a_rel == u {
                Some(e.b_rel)
            } else if e.b_rel == u {
                Some(e.a_rel)
            } else {
                None
            };
            if let Some(v) = next
                && !seen[v]
            {
                seen[v] = true;
                count += 1;
                stack.push(v);
            }
        }
    }
    count == n
}

fn eval_tree_cost(
    tree: &JoinTree,
    leaves: &[JoinGraphLeaf],
    edges: &[JoinGraphEdge],
) -> (Vec<usize>, f64, f64) {
    fn rec(
        tree: &JoinTree,
        leaves: &[JoinGraphLeaf],
        edges: &[JoinGraphEdge],
        marks: &mut [u32],
        epoch: &mut u32,
    ) -> (Vec<usize>, f64, f64) {
        match tree {
            JoinTree::Leaf(i) => (alloc::vec![*i], leaves[*i].card, 0.0),
            JoinTree::Join { left, right } => {
                let (ls, lc, lcost) = rec(left, leaves, edges, marks, epoch);
                let (rs, rc, rcost) = rec(right, leaves, edges, marks, epoch);
                *epoch = epoch.wrapping_add(2);
                if *epoch < 2 {
                    marks.fill(0);
                    *epoch = 2;
                }
                let (l_tag, r_tag) = (*epoch - 1, *epoch);
                for &r in &ls {
                    marks[r] = l_tag;
                }
                for &r in &rs {
                    marks[r] = r_tag;
                }
                let out_card = estimate_subset_join_card(
                    leaves,
                    edges,
                    |r| marks[r] == l_tag,
                    |r| marks[r] == r_tag,
                    lc,
                    rc,
                )
                .unwrap_or_else(|| (lc * rc).max(1.0));
                let cost = lcost + rcost + join_step_cost(lc, rc, out_card);
                let mut all = ls;
                all.extend(rs);
                (all, out_card, cost)
            }
        }
    }
    let mut marks = alloc::vec![0u32; leaves.len()];
    let mut epoch = 0u32;
    rec(tree, leaves, edges, &mut marks, &mut epoch)
}

struct DpHypSolver<'a> {
    n: usize,
    leaves: &'a [JoinGraphLeaf],
    edges: &'a [JoinGraphEdge],
    adj: Vec<u32>,
    dp: Vec<Option<DpEntry>>,
}

impl<'a> DpHypSolver<'a> {
    fn solve(leaves: &'a [JoinGraphLeaf], edges: &'a [JoinGraphEdge]) -> Option<(JoinTree, f64)> {
        let n = leaves.len();
        let mut adj = alloc::vec![0u32; n];
        for e in edges {
            if e.a_rel != e.b_rel {
                adj[e.a_rel] |= 1u32 << e.b_rel;
                adj[e.b_rel] |= 1u32 << e.a_rel;
            }
        }
        let mut dp = alloc::vec![None; 1usize << n];
        for (i, leaf) in leaves.iter().enumerate() {
            dp[1usize << i] = Some(DpEntry {
                card: leaf.card,
                cost: 0.0,
                left: 0,
                right: 0,
            });
        }
        let mut solver = Self {
            n,
            leaves,
            edges,
            adj,
            dp,
        };
        for i in (0..n).rev() {
            let s = 1u32 << i;
            let forbid = (1u32 << (i + 1)) - 1;
            solver.emit_csg(s);
            solver.enumerate_csg_rec(s, forbid);
        }
        let full = (1u32 << n) - 1;
        let top = solver.dp[full as usize]?;
        Some((solver.build_tree(full), top.cost))
    }

    #[inline]
    fn neighbors(&self, s: u32, excluded: u32) -> u32 {
        let mut nb = 0u32;
        let mut m = s;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            nb |= self.adj[i];
            m &= m - 1;
        }
        nb & !(s | excluded)
    }

    fn enumerate_csg_rec(&mut self, s: u32, x: u32) {
        let ns = self.neighbors(s, x);
        if ns == 0 {
            return;
        }
        let mut sub = 0u32;
        loop {
            sub = sub.wrapping_sub(ns) & ns;
            if sub == 0 {
                break;
            }
            let cand = s | sub;
            if self.dp[cand as usize].is_some() {
                self.emit_csg(cand);
            }
        }
        let next_x = x | ns;
        let mut sub = 0u32;
        loop {
            sub = sub.wrapping_sub(ns) & ns;
            if sub == 0 {
                break;
            }
            self.enumerate_csg_rec(s | sub, next_x);
        }
    }

    fn emit_csg(&mut self, s1: u32) {
        let min_i = s1.trailing_zeros() as usize;
        let x = s1 | ((1u32 << (min_i + 1)) - 1);
        let n1 = self.neighbors(s1, x);
        if n1 == 0 {
            return;
        }
        for v in (min_i + 1..self.n).rev() {
            if (n1 & (1u32 << v)) == 0 {
                continue;
            }
            let s2 = 1u32 << v;
            if self.dp[s2 as usize].is_some() {
                self.emit_csg_cmp(s1, s2);
            }
            let x2 = x | (n1 & ((1u32 << (v + 1)) - 1));
            self.enumerate_cmp_rec(s1, s2, x2);
        }
    }

    fn enumerate_cmp_rec(&mut self, s1: u32, s2: u32, x: u32) {
        let n2 = self.neighbors(s2, x);
        if n2 == 0 {
            return;
        }
        let mut sub = 0u32;
        loop {
            sub = sub.wrapping_sub(n2) & n2;
            if sub == 0 {
                break;
            }
            let cand = s2 | sub;
            if self.dp[cand as usize].is_some() {
                self.emit_csg_cmp(s1, cand);
            }
        }
        let next_x = x | n2;
        let mut sub = 0u32;
        loop {
            sub = sub.wrapping_sub(n2) & n2;
            if sub == 0 {
                break;
            }
            self.enumerate_cmp_rec(s1, s2 | sub, next_x);
        }
    }

    fn emit_csg_cmp(&mut self, s1: u32, s2: u32) {
        let (Some(e1), Some(e2)) = (self.dp[s1 as usize], self.dp[s2 as usize]) else {
            return;
        };
        let Some(out_card) = estimate_subset_join_card(
            self.leaves,
            self.edges,
            |r| (s1 & (1u32 << r)) != 0,
            |r| (s2 & (1u32 << r)) != 0,
            e1.card,
            e2.card,
        ) else {
            return;
        };
        let cost_lr = e1.cost + e2.cost + join_step_cost(e1.card, e2.card, out_card);
        let cost_rl = e2.cost + e1.cost + join_step_cost(e2.card, e1.card, out_card);
        let (best_l, best_r, best_cost) = if cost_rl < cost_lr {
            (s2, s1, cost_rl)
        } else {
            (s1, s2, cost_lr)
        };
        let union = (s1 | s2) as usize;
        if self.dp[union].is_none_or(|prev| best_cost < prev.cost) {
            self.dp[union] = Some(DpEntry {
                card: out_card,
                cost: best_cost,
                left: best_l,
                right: best_r,
            });
        }
    }

    fn build_tree(&self, mask: u32) -> JoinTree {
        if mask.count_ones() == 1 {
            return JoinTree::Leaf(mask.trailing_zeros() as usize);
        }
        let e = self.dp[mask as usize].expect("dp entry populated");
        JoinTree::Join {
            left: alloc::boxed::Box::new(self.build_tree(e.left)),
            right: alloc::boxed::Box::new(self.build_tree(e.right)),
        }
    }
}

fn solve_connected_greedy(
    leaves: &[JoinGraphLeaf],
    edges: &[JoinGraphEdge],
) -> Option<(JoinTree, f64)> {
    use alloc::collections::BinaryHeap;
    use core::cmp::Ordering;

    struct Comp {
        alive: bool,
        card: f64,
        cost: f64,
        tree: Option<JoinTree>,
        adj: BTreeMap<usize, f64>,
    }
    #[derive(Clone, Copy)]
    struct Cand {
        cost: f64,
        out_card: f64,
        u: usize,
        v: usize,
        swap: bool,
    }
    impl PartialEq for Cand {
        fn eq(&self, other: &Self) -> bool {
            self.cost.to_bits() == other.cost.to_bits() && self.u == other.u && self.v == other.v
        }
    }
    impl Eq for Cand {}
    impl Ord for Cand {
        fn cmp(&self, other: &Self) -> Ordering {
            // Min-heap by cost, deterministic tie-break by (u, v).
            other
                .cost
                .total_cmp(&self.cost)
                .then_with(|| other.u.cmp(&self.u))
                .then_with(|| other.v.cmp(&self.v))
        }
    }
    impl PartialOrd for Cand {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    let eval_pair = |u: usize, v: usize, cu: &Comp, cv: &Comp, denom: f64| -> Cand {
        let prod = cu.card * cv.card;
        let d = denom.min(prod).max(1.0);
        let out_card = (prod / d).clamp(1.0, prod);
        let cost_uv = cu.cost + cv.cost + join_step_cost(cu.card, cv.card, out_card);
        let cost_vu = cv.cost + cu.cost + join_step_cost(cv.card, cu.card, out_card);
        let (swap, cost) = if cost_vu < cost_uv {
            (true, cost_vu)
        } else {
            (false, cost_uv)
        };
        Cand {
            cost,
            out_card,
            u,
            v,
            swap,
        }
    };

    let n = leaves.len();
    if n == 0 {
        return None;
    }
    let mut comps: Vec<Comp> = Vec::with_capacity(n.saturating_mul(2));
    for (i, l) in leaves.iter().enumerate() {
        comps.push(Comp {
            alive: true,
            card: l.card,
            cost: 0.0,
            tree: Some(JoinTree::Leaf(i)),
            adj: BTreeMap::new(),
        });
    }
    for e in edges {
        if e.a_rel == e.b_rel {
            continue;
        }
        let ndv = leaf_ndv(&leaves[e.a_rel], e.a_col)
            .max(leaf_ndv(&leaves[e.b_rel], e.b_col))
            .max(1.0);
        *comps[e.a_rel].adj.entry(e.b_rel).or_insert(1.0) *= ndv;
        *comps[e.b_rel].adj.entry(e.a_rel).or_insert(1.0) *= ndv;
    }

    let mut heap = BinaryHeap::new();
    for u in 0..n {
        for (&v, &d) in &comps[u].adj {
            if u < v {
                heap.push(eval_pair(u, v, &comps[u], &comps[v], d));
            }
        }
    }

    let mut remaining = n;
    let mut last_idx = 0usize;
    while remaining > 1 {
        let cand = loop {
            let c = heap.pop()?;
            if comps[c.u].alive && comps[c.v].alive {
                break c;
            }
        };
        comps[cand.u].alive = false;
        comps[cand.v].alive = false;
        let mut adj_u = core::mem::take(&mut comps[cand.u].adj);
        let mut adj_v = core::mem::take(&mut comps[cand.v].adj);
        adj_u.remove(&cand.v);
        adj_v.remove(&cand.u);

        for &nb in adj_u.keys() {
            comps[nb].adj.remove(&cand.u);
        }
        for &nb in adj_v.keys() {
            comps[nb].adj.remove(&cand.v);
        }

        let (mut big, small) = if adj_u.len() >= adj_v.len() {
            (adj_u, adj_v)
        } else {
            (adj_v, adj_u)
        };
        for (nb, d) in small {
            *big.entry(nb).or_insert(1.0) *= d;
        }

        let w = comps.len();
        for (&nb, &d) in &big {
            comps[nb].adj.insert(w, d);
        }

        let tu = comps[cand.u].tree.take()?;
        let tv = comps[cand.v].tree.take()?;
        let (left_t, right_t) = if cand.swap { (tv, tu) } else { (tu, tv) };
        comps.push(Comp {
            alive: true,
            card: cand.out_card,
            cost: cand.cost,
            tree: Some(JoinTree::Join {
                left: alloc::boxed::Box::new(left_t),
                right: alloc::boxed::Box::new(right_t),
            }),
            adj: big,
        });
        for (&nb, &d) in &comps[w].adj {
            heap.push(eval_pair(w, nb, &comps[w], &comps[nb], d));
        }
        last_idx = w;
        remaining -= 1;
    }

    let root = comps.get_mut(last_idx)?;
    Some((root.tree.take()?, root.cost))
}

fn materialize_join_tree(
    plan: &mut PlanArena,
    tree: &JoinTree,
    leaves: &[JoinGraphLeaf],
    edges: &[JoinGraphEdge],
    dialect: EvalDialect,
) -> (PlanId, Vec<(usize, usize)>) {
    match tree {
        JoinTree::Leaf(idx) => {
            let l = &leaves[*idx];
            let cols = (0..l.n_cols).map(|c| (*idx, c)).collect();
            (l.plan_id, cols)
        }
        JoinTree::Join { left, right } => {
            let (l_id, l_map) = materialize_join_tree(plan, left, leaves, edges, dialect);
            let (r_id, r_map) = materialize_join_tree(plan, right, leaves, edges, dialect);
            let l_rels: BTreeSet<usize> = l_map.iter().map(|&(r, _)| r).collect();
            let r_rels: BTreeSet<usize> = r_map.iter().map(|&(r, _)| r).collect();
            let (mut lk_vec, mut rk_vec, mut neq_vec) = (Vec::new(), Vec::new(), Vec::new());
            for e in edges {
                let (l_key, r_key) = if l_rels.contains(&e.a_rel) && r_rels.contains(&e.b_rel) {
                    (
                        l_map.iter().position(|&p| p == (e.a_rel, e.a_col)),
                        r_map.iter().position(|&p| p == (e.b_rel, e.b_col)),
                    )
                } else if l_rels.contains(&e.b_rel) && r_rels.contains(&e.a_rel) {
                    (
                        l_map.iter().position(|&p| p == (e.b_rel, e.b_col)),
                        r_map.iter().position(|&p| p == (e.a_rel, e.a_col)),
                    )
                } else {
                    continue;
                };
                if let (Some(lk), Some(rk)) = (l_key, r_key)
                    && !lk_vec
                        .iter()
                        .zip(&rk_vec)
                        .any(|(&a, &b)| a == lk && b == rk)
                {
                    lk_vec.push(lk);
                    rk_vec.push(rk);
                    neq_vec.push(e.null_eq);
                }
            }
            let mut spec = JoinSpec::new(JoinKind::Inner, lk_vec, rk_vec).with_dialect(dialect);
            if neq_vec.iter().any(|&b| b) {
                spec = spec.with_null_eq(neq_vec);
            }
            let ln = plan.node(l_id).cloned().unwrap();
            let rn = plan.node(r_id).cloned().unwrap();
            let (s, nm) = PlanArena::join_output_meta(
                JoinKind::Inner,
                &ln.output_schema,
                &ln.output_names,
                &rn.output_schema,
                &rn.output_names,
            );
            let jid = plan.add_named_node(
                dialect,
                PlanOp::HashJoin {
                    left: l_id,
                    right: r_id,
                    spec,
                },
                s,
                nm,
            );
            let mut combined = l_map;
            combined.extend(r_map);
            (jid, combined)
        }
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
            ref spec,
        } if spec.kind == JoinKind::Inner && !spec.has_residual() && !spec.left_keys.is_empty() => {
            let (mut leaves, mut edges, mut any_leaf_changed) = (Vec::new(), Vec::new(), false);
            let (orig_col_map, orig_tree) = collect_inner_join_graph(
                plan,
                id,
                dialect,
                cfg,
                stats,
                &mut leaves,
                &mut edges,
                &mut any_leaf_changed,
            )?;
            let n = leaves.len();
            if n < 2 || !is_graph_connected(n, &edges) {
                let (nl, nr) = (
                    reorder_joins_dphyp(plan, left, cfg, stats)?,
                    reorder_joins_dphyp(plan, right, cfg, stats)?,
                );
                if (nl != left || nr != right)
                    && let Some(nd) = plan.node_mut(id)
                {
                    nd.op = PlanOp::HashJoin {
                        left: nl,
                        right: nr,
                        spec: spec.clone(),
                    };
                }
                return Ok(id);
            }

            let best = if n == 2 {
                // Keep 1.2x hysteresis on 2-way joins to avoid churning near-equal sides.
                (leaves[0].card * 1.2 < leaves[1].card).then(|| {
                    (
                        JoinTree::Join {
                            left: alloc::boxed::Box::new(JoinTree::Leaf(1)),
                            right: alloc::boxed::Box::new(JoinTree::Leaf(0)),
                        },
                        0.0,
                    )
                })
            } else {
                let (_, _, orig_cost) = eval_tree_cost(&orig_tree, &leaves, &edges);
                let solved = if n <= DPHYP_MAX_RELS {
                    DpHypSolver::solve(&leaves, &edges)
                } else {
                    solve_connected_greedy(&leaves, &edges)
                };
                solved.filter(|(_, best_cost)| *best_cost < orig_cost * 0.999)
            };

            let (chosen_tree, reordered) = match best {
                Some((t, _)) => (t, true),
                None if !any_leaf_changed => return Ok(id),
                None => (orig_tree, false),
            };

            let (new_root, new_col_map) =
                materialize_join_tree(plan, &chosen_tree, &leaves, &edges, dialect);
            if reordered {
                stats.joins_reordered += 1;
            }
            if new_col_map == orig_col_map {
                return Ok(new_root);
            }
            let proj: Vec<ExprId> = orig_col_map
                .iter()
                .map(|target| {
                    let pos = new_col_map
                        .iter()
                        .position(|p| p == target)
                        .expect("join output column preserved");
                    plan.exprs_mut().col(ColId(pos as u32))
                })
                .collect();
            Ok(plan.add_named_node(
                dialect,
                PlanOp::Project {
                    input: new_root,
                    exprs: proj,
                },
                node.output_schema,
                node.output_names,
            ))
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
        PlanOp::Pivot {
            input,
            mut on_col,
            in_values,
            mut group_by,
            mut aggs,
            dynamic,
        } => {
            if let Some(map) = apply_pruning(plan, input, live, remaps, stats) {
                on_col = map[on_col];
                for g in &mut group_by {
                    *g = map[*g];
                }
                for (op, _) in &mut aggs {
                    if let Some(c) = agg_op_col(*op) {
                        *op = replace_agg_col(*op, map[c]);
                    }
                }
                if let Some(n) = plan.node_mut(id) {
                    n.op = PlanOp::Pivot {
                        input,
                        on_col,
                        in_values,
                        group_by,
                        aggs,
                        dynamic,
                    };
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
        PlanOp::Pivot {
            input,
            on_col,
            group_by,
            aggs,
            ..
        } => {
            let mut cn: BTreeSet<usize> = group_by.iter().copied().collect();
            cn.insert(*on_col);
            for (op, _) in aggs {
                if let Some(c) = agg_op_col(*op) {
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

    #[test]
    fn dphyp_reorders_multiway_chain_and_greedy_large_graph() {
        let mut plan = PlanArena::new();
        let make_scan = |p: &mut PlanArena, name: &str| {
            p.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Scan {
                    source: ScanSourceId::Named(String::from(name)),
                    projection: None,
                    pushed_predicates: Vec::new(),
                    limit: None,
                },
                vec![LogicalType::Int64, LogicalType::Int64],
                vec![alloc::format!("{name}_k1"), alloc::format!("{name}_k2")],
            )
        };
        let a = make_scan(&mut plan, "a");
        let b = make_scan(&mut plan, "b");
        let c = make_scan(&mut plan, "c");
        // Original left-deep chain: (A ⋈ B) ⋈ C where A=1_000_000, B=10_000, C=10.
        let ab = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::HashJoin {
                left: a,
                right: b,
                spec: JoinSpec::new(JoinKind::Inner, vec![0], vec![0]),
            },
            vec![LogicalType::Int64; 4],
            vec![
                String::from("a_k1"),
                String::from("a_k2"),
                String::from("b_k1"),
                String::from("b_k2"),
            ],
        );
        let abc = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::HashJoin {
                left: ab,
                right: c,
                spec: JoinSpec::new(JoinKind::Inner, vec![3], vec![0]),
            },
            vec![LogicalType::Int64; 6],
            vec![
                String::from("a_k1"),
                String::from("a_k2"),
                String::from("b_k1"),
                String::from("b_k2"),
                String::from("c_k1"),
                String::from("c_k2"),
            ],
        );
        plan.set_root(abc);

        let mut cfg = OptimizerConfig::default();
        cfg.source_row_estimates
            .insert(String::from("a"), 1_000_000);
        cfg.source_row_estimates.insert(String::from("b"), 10_000);
        cfg.source_row_estimates.insert(String::from("c"), 10);

        let mut stats = OptStats::default();
        run_relational_passes(&mut plan, &cfg, &mut stats).unwrap();
        assert_eq!(stats.joins_reordered, 1);

        // Root (or inner join under column-reordering Project) should join B with C first
        // and use A as probe side against the tiny (B ⋈ C) build side!
        let root_id = plan.root().unwrap();
        let top_join = match &plan.node(root_id).unwrap().op {
            PlanOp::Project { input, .. } => *input,
            _ => root_id,
        };
        let PlanOp::HashJoin { left, right, .. } = plan.node(top_join).unwrap().op else {
            panic!("expected top HashJoin");
        };
        assert_eq!(left, a);
        assert!(matches!(
            plan.node(right).unwrap().op,
            PlanOp::HashJoin { .. }
        ));

        // Large 14-relation chain triggers connected greedy fallback (> DPHYP_MAX_RELS).
        let n_large = 14usize;
        let mut lp = PlanArena::new();
        let mut lcfg = OptimizerConfig::default();
        let mut cur = make_scan(&mut lp, "t0");
        lcfg.source_row_estimates
            .insert(String::from("t0"), 1_000_000);
        for i in 1..n_large {
            let name = alloc::format!("t{i}");
            let sc = make_scan(&mut lp, &name);
            let rows = if i == n_large - 1 {
                5
            } else {
                (n_large - i) * 5_000
            };
            lcfg.source_row_estimates.insert(name, rows);
            let prev_len = lp.node(cur).unwrap().output_schema.len();
            let mut s = lp.node(cur).unwrap().output_schema.clone();
            s.extend(vec![LogicalType::Int64; 2]);
            let mut nm = lp.node(cur).unwrap().output_names.clone();
            nm.extend(lp.node(sc).unwrap().output_names.clone());
            cur = lp.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::HashJoin {
                    left: cur,
                    right: sc,
                    spec: JoinSpec::new(JoinKind::Inner, vec![prev_len - 1], vec![0]),
                },
                s,
                nm,
            );
        }
        lp.set_root(cur);
        let mut lstats = OptStats::default();
        run_relational_passes(&mut lp, &lcfg, &mut lstats).unwrap();
        assert_eq!(lstats.joins_reordered, 1);
        assert_eq!(
            lp.node(lp.root().unwrap()).unwrap().output_schema.len(),
            n_large * 2
        );
    }

    #[test]
    fn pushdown_through_window_union_distinct_and_sort() {
        use crate::ir::{SortKey, WindowFrame, WindowSpec};

        // 1. Window: partition_by predicate pushes into Scan; non-partition predicate stays above.
        let mut pw = PlanArena::new();
        let sc = pw.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("emp")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64, LogicalType::Int64],
            vec![String::from("dept"), String::from("sal")],
        );
        let win = pw.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Window {
                input: sc,
                spec: WindowSpec::new(
                    vec![0],
                    vec![SortKey::desc(1)],
                    WindowFrame::default(),
                    vec![WindowOp::RowNumber],
                ),
            },
            vec![LogicalType::Int64, LogicalType::Int64, LogicalType::Int64],
            vec![
                String::from("dept"),
                String::from("sal"),
                String::from("rn"),
            ],
        );
        let c_dept = pw.exprs_mut().col(ColId(0));
        let c_sal = pw.exprs_mut().col(ColId(1));
        let l5 = pw.exprs_mut().lit_expr(ScalarValue::Int64(5));
        let l100 = pw.exprs_mut().lit_expr(ScalarValue::Int64(100));
        let p_dept = pw.exprs_mut().binary(BinaryOp::Eq, c_dept, l5);
        let p_sal = pw.exprs_mut().binary(BinaryOp::Gt, c_sal, l100);
        let both = pw.exprs_mut().binary(BinaryOp::And, p_dept, p_sal);
        let flt = pw.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Filter {
                input: win,
                predicate: both,
            },
            vec![LogicalType::Int64, LogicalType::Int64, LogicalType::Int64],
            vec![
                String::from("dept"),
                String::from("sal"),
                String::from("rn"),
            ],
        );
        pw.set_root(flt);
        let mut stw = OptStats::default();
        run_relational_passes(&mut pw, &OptimizerConfig::default(), &mut stw).unwrap();
        let PlanOp::Scan {
            pushed_predicates, ..
        } = &pw.node(sc).unwrap().op
        else {
            panic!("expected scan");
        };
        assert_eq!(pushed_predicates.len(), 1);
        assert_eq!(pushed_predicates[0].col, 0);
        // Non-partition `sal > 100` must remain above `Window`.
        assert!(matches!(
            pw.node(pw.root().unwrap()).unwrap().op,
            PlanOp::Filter { .. }
        ));

        // 2. Union: predicate pushes into both branches.
        let mut pu = PlanArena::new();
        let s1 = pu.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("u1")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64],
            vec![String::from("x")],
        );
        let s2 = pu.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("u2")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64],
            vec![String::from("x")],
        );
        let un = pu.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::SetOp {
                kind: SetOpKind::Union,
                left: s1,
                right: s2,
                all: true,
            },
            vec![LogicalType::Int64],
            vec![String::from("x")],
        );
        let cx = pu.exprs_mut().col(ColId(0));
        let l10 = pu.exprs_mut().lit_expr(ScalarValue::Int64(10));
        let px = pu.exprs_mut().binary(BinaryOp::Gt, cx, l10);
        let fu = pu.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Filter {
                input: un,
                predicate: px,
            },
            vec![LogicalType::Int64],
            vec![String::from("x")],
        );
        pu.set_root(fu);
        let mut stu = OptStats::default();
        run_relational_passes(&mut pu, &OptimizerConfig::default(), &mut stu).unwrap();
        assert!(matches!(
            pu.node(pu.root().unwrap()).unwrap().op,
            PlanOp::SetOp { .. }
        ));
        for sid in [s1, s2] {
            let PlanOp::Scan {
                pushed_predicates, ..
            } = &pu.node(sid).unwrap().op
            else {
                panic!("expected scan");
            };
            assert_eq!(pushed_predicates.len(), 1);
        }

        // 3. Distinct + Sort: predicate pushes all the way into Scan.
        let mut pds = PlanArena::new();
        let sds = pds.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("ds")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64, LogicalType::Utf8],
            vec![String::from("k"), String::from("v")],
        );
        let dist = pds.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Distinct {
                input: sds,
                on_cols: Vec::new(),
            },
            vec![LogicalType::Int64, LogicalType::Utf8],
            vec![String::from("k"), String::from("v")],
        );
        let srt = pds.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Sort {
                input: dist,
                keys: vec![SortKey::asc(0)],
            },
            vec![LogicalType::Int64, LogicalType::Utf8],
            vec![String::from("k"), String::from("v")],
        );
        let ck = pds.exprs_mut().col(ColId(0));
        let l7 = pds.exprs_mut().lit_expr(ScalarValue::Int64(7));
        let pk = pds.exprs_mut().binary(BinaryOp::Ge, ck, l7);
        let fds = pds.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Filter {
                input: srt,
                predicate: pk,
            },
            vec![LogicalType::Int64, LogicalType::Utf8],
            vec![String::from("k"), String::from("v")],
        );
        pds.set_root(fds);
        let mut stds = OptStats::default();
        run_relational_passes(&mut pds, &OptimizerConfig::default(), &mut stds).unwrap();
        assert!(matches!(
            pds.node(pds.root().unwrap()).unwrap().op,
            PlanOp::Sort { .. }
        ));
        let PlanOp::Scan {
            pushed_predicates, ..
        } = &pds.node(sds).unwrap().op
        else {
            panic!("expected scan");
        };
        assert_eq!(pushed_predicates.len(), 1);
    }

    #[test]
    fn top_n_window_elim_handles_payloads_distinct_on_and_refuses_rank() {
        use crate::ir::{SortKey, WindowFrame, WindowSpec};

        // 1. Unpartitioned ROW_NUMBER() <= 5 with payload columns and dead `rn` drops Window completely.
        let mut p1 = PlanArena::new();
        let sc1 = p1.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("t")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64, LogicalType::Utf8, LogicalType::Float64],
            vec![
                String::from("k"),
                String::from("name"),
                String::from("score"),
            ],
        );
        let w1 = p1.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Window {
                input: sc1,
                spec: WindowSpec::new(
                    Vec::new(),
                    vec![SortKey::desc(2)],
                    WindowFrame::default(),
                    vec![WindowOp::RowNumber],
                ),
            },
            vec![
                LogicalType::Int64,
                LogicalType::Utf8,
                LogicalType::Float64,
                LogicalType::Int64,
            ],
            vec![
                String::from("k"),
                String::from("name"),
                String::from("score"),
                String::from("rn"),
            ],
        );
        let rn = p1.exprs_mut().col(ColId(3));
        let five = p1.exprs_mut().lit_expr(ScalarValue::Int64(5));
        let pred = p1.exprs_mut().binary(BinaryOp::Le, rn, five);
        let f1 = p1.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Filter {
                input: w1,
                predicate: pred,
            },
            vec![
                LogicalType::Int64,
                LogicalType::Utf8,
                LogicalType::Float64,
                LogicalType::Int64,
            ],
            vec![
                String::from("k"),
                String::from("name"),
                String::from("score"),
                String::from("rn"),
            ],
        );
        let e0 = p1.exprs_mut().col(ColId(0));
        let e1 = p1.exprs_mut().col(ColId(1));
        let e2 = p1.exprs_mut().col(ColId(2));
        let pr1 = p1.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Project {
                input: f1,
                exprs: vec![e0, e1, e2],
            },
            vec![LogicalType::Int64, LogicalType::Utf8, LogicalType::Float64],
            vec![
                String::from("k"),
                String::from("name"),
                String::from("score"),
            ],
        );
        p1.set_root(pr1);
        let mut st1 = OptStats::default();
        run_relational_passes(&mut p1, &OptimizerConfig::default(), &mut st1).unwrap();
        assert_eq!(st1.top_n_windows_eliminated, 1);
        // Window node is completely eliminated: root is TopK directly (identity Project simplified).
        assert!(matches!(
            p1.node(p1.root().unwrap()).unwrap().op,
            PlanOp::TopK { limit: 5, .. }
        ));

        // 2. DISTINCT ON (k) with multi-key ORDER BY (k, o1 DESC, o2 ASC) selecting (k, o1)
        //    lowers directly to HashAggregate.
        let mut p2 = PlanArena::new();
        let sc2 = p2.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("t2")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64, LogicalType::Int64, LogicalType::Int64],
            vec![String::from("k"), String::from("o1"), String::from("o2")],
        );
        let w2 = p2.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Window {
                input: sc2,
                spec: WindowSpec::new(
                    vec![0],
                    vec![SortKey::asc(0), SortKey::desc(1), SortKey::asc(2)],
                    WindowFrame::default(),
                    vec![WindowOp::RowNumber],
                ),
            },
            vec![LogicalType::Int64; 4],
            vec![
                String::from("k"),
                String::from("o1"),
                String::from("o2"),
                String::from("rn"),
            ],
        );
        let rn2 = p2.exprs_mut().col(ColId(3));
        let one2 = p2.exprs_mut().lit_expr(ScalarValue::Int64(1));
        let eq2 = p2.exprs_mut().binary(BinaryOp::Eq, rn2, one2);
        let f2 = p2.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Filter {
                input: w2,
                predicate: eq2,
            },
            vec![LogicalType::Int64; 4],
            vec![
                String::from("k"),
                String::from("o1"),
                String::from("o2"),
                String::from("rn"),
            ],
        );
        let c0 = p2.exprs_mut().col(ColId(0));
        let c1 = p2.exprs_mut().col(ColId(1));
        let pr2 = p2.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Project {
                input: f2,
                exprs: vec![c0, c1],
            },
            vec![LogicalType::Int64; 2],
            vec![String::from("k"), String::from("o1")],
        );
        p2.set_root(pr2);
        let mut st2 = OptStats::default();
        run_relational_passes(&mut p2, &OptimizerConfig::default(), &mut st2).unwrap();
        assert_eq!(st2.top_n_windows_eliminated, 1);
        assert!(matches!(
            p2.node(p2.root().unwrap()).unwrap().op,
            PlanOp::HashAggregate { .. }
        ));

        // 3. RANK() <= 5 and DENSE_RANK() <= 5 MUST NOT be rewritten (ties change row count!).
        for op in [WindowOp::Rank, WindowOp::DenseRank] {
            let mut pr = PlanArena::new();
            let scr = pr.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Scan {
                    source: ScanSourceId::Named(String::from("tr")),
                    projection: None,
                    pushed_predicates: Vec::new(),
                    limit: None,
                },
                vec![LogicalType::Int64],
                vec![String::from("x")],
            );
            let wr = pr.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Window {
                    input: scr,
                    spec: WindowSpec::new(
                        Vec::new(),
                        vec![SortKey::desc(0)],
                        WindowFrame::default(),
                        vec![op],
                    ),
                },
                vec![LogicalType::Int64, LogicalType::Int64],
                vec![String::from("x"), String::from("rk")],
            );
            let rk = pr.exprs_mut().col(ColId(1));
            let five_r = pr.exprs_mut().lit_expr(ScalarValue::Int64(5));
            let pred_r = pr.exprs_mut().binary(BinaryOp::Le, rk, five_r);
            let fr = pr.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Filter {
                    input: wr,
                    predicate: pred_r,
                },
                vec![LogicalType::Int64, LogicalType::Int64],
                vec![String::from("x"), String::from("rk")],
            );
            pr.set_root(fr);
            let mut strk = OptStats::default();
            run_relational_passes(&mut pr, &OptimizerConfig::default(), &mut strk).unwrap();
            assert_eq!(strk.top_n_windows_eliminated, 0);
        }
    }

    #[test]
    fn dynamic_and_wide_pivot_push_streaming_preagg_and_prune_scan_cols() {
        // 1. Dynamic PIVOT with SUM pushes HashAggregate(group_by=[cat, part], aggs=[SUM(val)])
        //    and prunes unused scan columns (ts, tag).
        let mut p = PlanArena::new();
        let scan = p.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("events")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![
                LogicalType::Int64,
                LogicalType::Int64,
                LogicalType::Utf8,
                LogicalType::Int64,
                LogicalType::Float64,
            ],
            vec![
                String::from("ts"),
                String::from("cat"),
                String::from("tag"),
                String::from("part"),
                String::from("val"),
            ],
        );
        let piv = p.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Pivot {
                input: scan,
                on_col: 3,
                in_values: Vec::new(),
                group_by: vec![1],
                aggs: vec![(AggOp::Sum(4), String::from("sum"))],
                dynamic: true,
            },
            vec![LogicalType::Int64],
            vec![String::from("cat")],
        );
        p.set_root(piv);
        let mut st = OptStats::default();
        run_relational_passes(&mut p, &OptimizerConfig::default(), &mut st).unwrap();
        assert_eq!(st.scans_pruned, 1);
        let root_node = p.node(p.root().unwrap()).unwrap();
        let PlanOp::Pivot {
            input: agg_id,
            on_col,
            group_by,
            aggs,
            ..
        } = &root_node.op
        else {
            panic!("expected Pivot root");
        };
        assert_eq!(*group_by, vec![0]);
        assert_eq!(*on_col, 1);
        assert_eq!(aggs.len(), 1);
        assert!(matches!(aggs[0].0, AggOp::Sum(2)));
        let PlanOp::HashAggregate {
            input: sc_id, spec, ..
        } = &p.node(*agg_id).unwrap().op
        else {
            panic!("expected pushed HashAggregate below Pivot");
        };
        assert_eq!(spec.group_by.len(), 2);
        let PlanOp::Scan {
            projection: Some(proj),
            ..
        } = &p.node(*sc_id).unwrap().op
        else {
            panic!("expected pruned Scan below HashAggregate");
        };
        assert_eq!(proj, &vec![1, 3, 4]);

        // 2. Dynamic PIVOT with COUNT(*) cannot coalesce unknown dynamic columns, so it stays
        //    PlanOp::Pivot directly over Scan while still pruning unused Scan columns.
        let mut p2 = PlanArena::new();
        let sc2 = p2.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("events")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![
                LogicalType::Int64,
                LogicalType::Int64,
                LogicalType::Utf8,
                LogicalType::Int64,
            ],
            vec![
                String::from("ts"),
                String::from("cat"),
                String::from("tag"),
                String::from("part"),
            ],
        );
        let piv2 = p2.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Pivot {
                input: sc2,
                on_col: 3,
                in_values: Vec::new(),
                group_by: vec![1],
                aggs: vec![(AggOp::CountStar, String::from("cnt"))],
                dynamic: true,
            },
            vec![LogicalType::Int64],
            vec![String::from("cat")],
        );
        p2.set_root(piv2);
        let mut st2 = OptStats::default();
        run_relational_passes(&mut p2, &OptimizerConfig::default(), &mut st2).unwrap();
        assert_eq!(st2.scans_pruned, 1);
        let PlanOp::Scan {
            projection: Some(proj2),
            ..
        } = &p2.node(sc2).unwrap().op
        else {
            panic!("expected pruned Scan under dynamic COUNT(*) Pivot");
        };
        assert_eq!(proj2, &vec![1, 3]);

        // 3. Programmatic static wide COUNT(*) Pivot with empty out_names skips the Project
        //    coalesce wrapper so exec_dynamic_pivot derives column names; named Pivot wraps cleanly.
        let mut p3 = PlanArena::new();
        let sc3 = p3.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("events")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64, LogicalType::Int64],
            vec![String::from("cat"), String::from("part")],
        );
        let in_vals: Vec<ScalarValue> = (0..3).map(ScalarValue::Int64).collect();
        let piv3 = p3.add_node(
            EvalDialect::Sql3vl,
            PlanOp::Pivot {
                input: sc3,
                on_col: 1,
                in_values: in_vals.clone(),
                group_by: vec![0],
                aggs: vec![(AggOp::CountStar, String::from("cnt"))],
                dynamic: true,
            },
            vec![LogicalType::Int64; 4],
        );
        p3.set_root(piv3);
        run_relational_passes(
            &mut p3,
            &OptimizerConfig {
                pivot_static_limit: 1,
                ..OptimizerConfig::default()
            },
            &mut OptStats::default(),
        )
        .unwrap();
        assert!(matches!(
            p3.node(p3.root().unwrap()).unwrap().op,
            PlanOp::Pivot { .. }
        ));

        let mut p4 = PlanArena::new();
        let sc4 = p4.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("events")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64, LogicalType::Int64],
            vec![String::from("cat"), String::from("part")],
        );
        let expected_names = vec![
            String::from("cat"),
            String::from("0"),
            String::from("1"),
            String::from("2"),
        ];
        let piv4 = p4.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Pivot {
                input: sc4,
                on_col: 1,
                in_values: in_vals,
                group_by: vec![0],
                aggs: vec![(AggOp::CountStar, String::from("cnt"))],
                dynamic: true,
            },
            vec![LogicalType::Int64; 4],
            expected_names.clone(),
        );
        p4.set_root(piv4);
        run_relational_passes(
            &mut p4,
            &OptimizerConfig {
                pivot_static_limit: 1,
                ..OptimizerConfig::default()
            },
            &mut OptStats::default(),
        )
        .unwrap();
        let r4 = p4.node(p4.root().unwrap()).unwrap();
        assert!(matches!(r4.op, PlanOp::Project { .. }));
        assert_eq!(r4.output_names, expected_names);
    }

    #[test]
    fn greedy_join_solver_scales_to_512_relations_and_typecheck_is_linear() {
        let n = if cfg!(miri) { 32 } else { 512 };
        let leaves: Vec<JoinGraphLeaf> = (0..n)
            .map(|i| JoinGraphLeaf {
                plan_id: PlanId(i as u32),
                n_cols: 2,
                card: ((i % 7) + 1) as f64 * 100.0,
                base_card: 1000.0,
                col_ndvs: vec![Some(500.0), Some(500.0)],
            })
            .collect();
        let edges: Vec<JoinGraphEdge> = (0..n - 1)
            .map(|i| JoinGraphEdge {
                a_rel: i,
                a_col: 1,
                b_rel: i + 1,
                b_col: 0,
                null_eq: false,
            })
            .collect();
        let (tree, cost) = solve_connected_greedy(&leaves, &edges).expect("greedy plan");
        assert!(cost.is_finite() && cost > 0.0);
        let (all, _, eval_cost) = eval_tree_cost(&tree, &leaves, &edges);
        assert_eq!(all.len(), n);
        assert!((cost - eval_cost).abs() <= cost * 1e-9 + 1e-6);

        // Verify O(N) typecheck_plan on an 800-deep fused arithmetic expression tree.
        let depth = if cfg!(miri) { 64 } else { 800 };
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
        let mut expr = p.exprs_mut().col(ColId(0));
        let one = p.exprs_mut().lit_expr(ScalarValue::Int64(1));
        for _ in 0..depth {
            expr = p.exprs_mut().binary(BinaryOp::Add, expr, one);
        }
        let proj = p.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Project {
                input: sc,
                exprs: vec![expr],
            },
            vec![LogicalType::Int64],
            vec![String::from("a")],
        );
        p.set_root(proj);
        super::super::typecheck_plan(&mut p);
        assert_eq!(
            p.exprs().expr_type(expr).map(|t| &t.ty),
            Some(&LogicalType::Int64)
        );
    }
}
