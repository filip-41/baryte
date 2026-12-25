//! Stage 1: Neumann–Kemper top-down LCA subquery unnesting with Lemma 4.2 `Deliminator` and
//! empty-group aggregate null-value guards (ensuring `COUNT(*)`, `COUNT(*) + 1`, and
//! `COALESCE(SUM(x), 0)` over an empty correlated group produce their SQL defaults rather than
//! `NULL`).

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    AggOp, BinaryOp, BuiltinId, ColId, EvalDialect, ExprArena, ExprId, ExprNode, JoinKind,
    JoinSpec, PlanArena, PlanId, PlanOp, SetOpKind, SortKey, SubqueryExpr, SubqueryKind, UnaryOp,
    WindowFrame, WindowOp, WindowSpec,
};
use crate::model::columnar::{LogicalType, OwnedBatch, ScalarValue};

use crate::engine::{EngineError, apply_project_arena};

/// Runs Stage 1 decorrelation over `plan`, returning the number of unnested subqueries/joins.
pub fn decorrelate_plan(plan: &mut PlanArena) -> Result<usize, EngineError> {
    let Some(root) = plan.root() else {
        return Ok(0);
    };
    let mut ctx = DecorrelateCtx {
        next_delim_id: 1,
        unnested_count: 0,
    };
    let new_root = decorrelate_node(plan, root, &mut ctx)?;
    plan.set_root(new_root);

    // Verify ZERO live Subquery/OuterCol/DependentJoin survive in the reachable plan.
    let mut live_exprs = BTreeSet::new();
    let mut visited_plans = BTreeSet::new();
    verify_decorrelated(plan, new_root, &mut visited_plans, &mut live_exprs)?;

    // Only clear dead unreachable Subquery/OuterCol slots left in the arena after rewriting.
    let null_id = plan.exprs_mut().lit_expr(ScalarValue::Null);
    let null_node = plan.exprs().node(null_id).unwrap();
    for i in 0..plan.exprs().len() {
        let eid = ExprId(i as u32);
        if !live_exprs.contains(&eid)
            && matches!(
                plan.exprs().node(eid),
                Some(ExprNode::Subquery(_) | ExprNode::OuterCol(..))
            )
        {
            plan.exprs_mut().set_node(eid, null_node);
        }
    }
    Ok(ctx.unnested_count)
}

fn verify_expr_clean(
    arena: &ExprArena,
    id: ExprId,
    live_exprs: Option<&mut BTreeSet<ExprId>>,
) -> Result<(), EngineError> {
    let mut bad = false;
    let mut seen = Vec::new();
    arena.visit_expr(id, &mut |eid, node| {
        seen.push(eid);
        if matches!(node, ExprNode::Subquery(_) | ExprNode::OuterCol(..)) {
            bad = true;
        }
    });
    if bad {
        return Err(EngineError::InvalidPlan(
            "unresolved correlated subquery or outer column after decorrelation",
        ));
    }
    if let Some(live) = live_exprs {
        live.extend(seen);
    }
    Ok(())
}

fn verify_decorrelated(
    plan: &PlanArena,
    id: PlanId,
    visited: &mut BTreeSet<PlanId>,
    live_exprs: &mut BTreeSet<ExprId>,
) -> Result<(), EngineError> {
    if !visited.insert(id) {
        return Ok(());
    }
    let Some(node) = plan.node(id) else {
        return Err(EngineError::InvalidPlan("PlanId out of bounds"));
    };
    if matches!(node.op, PlanOp::DependentJoin { .. }) {
        return Err(EngineError::InvalidPlan(
            "unresolved DependentJoin after decorrelation",
        ));
    }
    try_visit_op_exprs(&node.op, plan.exprs(), &mut |a, e, in_plan| {
        verify_expr_clean(a, e, in_plan.then_some(&mut *live_exprs))
    })?;
    let mut children = Vec::new();
    node.op.for_each_child(|c| children.push(c));
    for c in children {
        verify_decorrelated(plan, c, visited, live_exprs)?;
    }
    Ok(())
}

struct DecorrelateCtx {
    next_delim_id: u32,
    unnested_count: usize,
}

fn decorrelate_node(
    plan: &mut PlanArena,
    id: PlanId,
    ctx: &mut DecorrelateCtx,
) -> Result<PlanId, EngineError> {
    let node = plan
        .node(id)
        .cloned()
        .ok_or(EngineError::InvalidPlan("PlanId out of bounds"))?;
    let dialect = node.dialect;
    match node.op {
        PlanOp::Filter { input, predicate } => {
            let mut cur = decorrelate_node(plan, input, ctx)?;
            let subs = collect_subqueries(plan.exprs(), predicate);
            if subs.is_empty() {
                if cur != input
                    && let Some(n) = plan.node_mut(id)
                {
                    n.op = PlanOp::Filter {
                        input: cur,
                        predicate,
                    };
                }
                return Ok(id);
            }
            let orig_cols = plan.node(cur).map_or(0, |n| n.output_schema.len());
            let mut reps = Vec::with_capacity(subs.len());
            for (eid, sub) in subs {
                let (joined, rep) = lower_expr_subquery(plan, cur, &sub, dialect, ctx)?;
                cur = joined;
                reps.push((eid, rep));
            }
            let new_pred = substitute_exprs(plan.exprs_mut(), predicate, &reps);
            let cur_node = plan.node(cur).cloned().unwrap();
            let flt = plan.add_named_node(
                dialect,
                PlanOp::Filter {
                    input: cur,
                    predicate: new_pred,
                },
                cur_node.output_schema,
                cur_node.output_names,
            );
            if plan.node(flt).map_or(0, |n| n.output_schema.len()) > orig_cols {
                let proj = (0..orig_cols)
                    .map(|c| plan.exprs_mut().col(ColId(c as u32)))
                    .collect();
                Ok(plan.add_named_node(
                    dialect,
                    PlanOp::Project {
                        input: flt,
                        exprs: proj,
                    },
                    node.output_schema,
                    node.output_names,
                ))
            } else {
                Ok(flt)
            }
        }
        PlanOp::Project { input, exprs } => {
            let mut cur = decorrelate_node(plan, input, ctx)?;
            if !exprs
                .iter()
                .any(|&e| !collect_subqueries(plan.exprs(), e).is_empty())
            {
                if cur != input
                    && let Some(n) = plan.node_mut(id)
                {
                    n.op = PlanOp::Project { input: cur, exprs };
                }
                return Ok(id);
            }
            let mut new_exprs = Vec::with_capacity(exprs.len());
            for e in exprs {
                let subs = collect_subqueries(plan.exprs(), e);
                if subs.is_empty() {
                    new_exprs.push(e);
                } else {
                    let mut reps = Vec::with_capacity(subs.len());
                    for (eid, sub) in subs {
                        let (joined, rep) = lower_expr_subquery(plan, cur, &sub, dialect, ctx)?;
                        cur = joined;
                        reps.push((eid, rep));
                    }
                    new_exprs.push(substitute_exprs(plan.exprs_mut(), e, &reps));
                }
            }
            Ok(plan.add_named_node(
                dialect,
                PlanOp::Project {
                    input: cur,
                    exprs: new_exprs,
                },
                node.output_schema,
                node.output_names,
            ))
        }
        PlanOp::Values { rows } => {
            let has_sub = rows.iter().any(|r| {
                r.iter()
                    .any(|&e| !collect_subqueries(plan.exprs(), e).is_empty())
            });
            if !has_sub {
                return Ok(id);
            }
            let mut row_plans = Vec::with_capacity(rows.len());
            for r in rows {
                let one = plan.exprs_mut().lit_expr(ScalarValue::Int64(1));
                let seed = plan.add_named_node(
                    dialect,
                    PlanOp::Values {
                        rows: vec![vec![one]],
                    },
                    vec![LogicalType::Int64],
                    vec![String::from("_one")],
                );
                let proj = plan.add_named_node(
                    dialect,
                    PlanOp::Project {
                        input: seed,
                        exprs: r,
                    },
                    node.output_schema.clone(),
                    node.output_names.clone(),
                );
                row_plans.push(decorrelate_node(plan, proj, ctx)?);
            }
            let mut acc = row_plans[0];
            for next in row_plans.into_iter().skip(1) {
                acc = plan.add_named_node(
                    dialect,
                    PlanOp::SetOp {
                        kind: SetOpKind::Union,
                        left: acc,
                        right: next,
                        all: true,
                    },
                    node.output_schema.clone(),
                    node.output_names.clone(),
                );
            }
            Ok(acc)
        }
        PlanOp::DependentJoin {
            left,
            right,
            kind,
            correlated_cols,
            residual,
            agg_null_defaults,
        } => {
            let (nl, nr) = (
                decorrelate_node(plan, left, ctx)?,
                decorrelate_node(plan, right, ctx)?,
            );
            lower_dependent_join(
                plan,
                nl,
                nr,
                kind,
                &correlated_cols,
                residual,
                &agg_null_defaults,
                dialect,
                node.output_schema,
                node.output_names,
                ctx,
            )
        }
        other => {
            let mapped = other.try_map_children(&mut |c| decorrelate_node(plan, c, ctx))?;
            if let Some(n) = plan.node_mut(id) {
                n.op = mapped;
            }
            Ok(id)
        }
    }
}

fn lower_expr_subquery(
    plan: &mut PlanArena,
    outer_input: PlanId,
    sub: &SubqueryExpr,
    dialect: EvalDialect,
    ctx: &mut DecorrelateCtx,
) -> Result<(PlanId, ExprId), EngineError> {
    let inner_root = decorrelate_node(plan, sub.plan_id, ctx)?;
    let corr: Vec<usize> = sub.outer_cols.iter().map(|c| c.0 as usize).collect();
    let outer = plan
        .node(outer_input)
        .cloned()
        .ok_or(EngineError::InvalidPlan("missing outer"))?;
    let inner = plan
        .node(inner_root)
        .cloned()
        .ok_or(EngineError::InvalidPlan("missing inner"))?;
    let outer_len = outer.output_schema.len();

    match sub.kind {
        SubqueryKind::Scalar => {
            let agg_defs = detect_ungrouped_agg_defaults(plan, inner_root);
            let (mut s, mut nm) = (outer.output_schema, outer.output_names);
            s.push(
                inner
                    .output_schema
                    .first()
                    .cloned()
                    .unwrap_or(LogicalType::Null),
            );
            nm.push(String::from("_subquery"));
            let kind = if agg_defs.is_empty() {
                JoinKind::Single
            } else {
                JoinKind::Left
            };
            let joined = lower_dependent_join(
                plan,
                outer_input,
                inner_root,
                kind,
                &corr,
                None,
                &agg_defs,
                dialect,
                s,
                nm,
                ctx,
            )?;
            Ok((joined, plan.exprs_mut().col(ColId(outer_len as u32))))
        }
        SubqueryKind::Exists { negated } => {
            let (mut s, mut nm) = (outer.output_schema, outer.output_names);
            s.push(LogicalType::Bool);
            nm.push(String::from("_exists_mark"));
            let joined = lower_dependent_join(
                plan,
                outer_input,
                inner_root,
                JoinKind::Mark,
                &corr,
                None,
                &[],
                dialect,
                s,
                nm,
                ctx,
            )?;
            let mc = plan.exprs_mut().col(ColId(outer_len as u32));
            Ok((
                joined,
                if negated {
                    plan.exprs_mut().unary(UnaryOp::Not, mc)
                } else {
                    mc
                },
            ))
        }
        SubqueryKind::In { expr, negated } => {
            let (mut eval_out, lhs_col) = materialize_expr_col(plan, outer_input, expr, dialect)?;
            let on = plan.node(eval_out).cloned().unwrap();
            let mark_idx = on.output_schema.len();
            let (mut s, mut nm) = (on.output_schema.clone(), on.output_names.clone());
            s.push(LogicalType::Bool);
            nm.push(String::from("_in_mark"));
            ctx.unnested_count += 1;
            if corr.is_empty() {
                let inner_dec = decrement_plan_outer_depth(plan, inner_root);
                let spec =
                    JoinSpec::new(JoinKind::Mark, vec![lhs_col], vec![0]).with_dialect(dialect);
                eval_out = plan.add_named_node(
                    dialect,
                    PlanOp::HashJoin {
                        left: eval_out,
                        right: inner_dec,
                        spec,
                    },
                    s,
                    nm,
                );
            } else {
                let delim_id = ctx.next_delim_id;
                ctx.next_delim_id += 1;
                let c_tys: Vec<LogicalType> = corr
                    .iter()
                    .map(|&c| {
                        on.output_schema
                            .get(c)
                            .cloned()
                            .unwrap_or(LogicalType::Variant)
                    })
                    .collect();
                let ds = DelimSpec {
                    id: delim_id,
                    cols: &corr,
                    types: &c_tys,
                };
                let (ur, mut rk) = push_delim_get(plan, inner_root, ds)?;
                let mut lk = corr.clone();
                lk.push(lhs_col);
                rk.push(0);
                let mut neq = vec![true; corr.len()];
                neq.push(false);
                let spec = JoinSpec::new(JoinKind::Mark, lk, rk)
                    .with_null_eq(neq)
                    .with_dialect(dialect);
                eval_out = plan.add_named_node(
                    dialect,
                    PlanOp::DelimJoin {
                        left: eval_out,
                        right: ur,
                        spec,
                        delim_id,
                        delim_cols: corr,
                        agg_null_defaults: Vec::new(),
                    },
                    s,
                    nm,
                );
            }
            let mc = plan.exprs_mut().col(ColId(mark_idx as u32));
            Ok((
                eval_out,
                if negated {
                    plan.exprs_mut().unary(UnaryOp::Not, mc)
                } else {
                    mc
                },
            ))
        }
        SubqueryKind::Quantified { op, expr, all } => {
            let (eval_out, lhs_col) = materialize_expr_col(plan, outer_input, expr, dialect)?;
            let on = plan.node(eval_out).cloned().unwrap();
            let mark_idx = on.output_schema.len();
            let (mut s, mut nm) = (on.output_schema, on.output_names);
            s.push(LogicalType::Bool);
            nm.push(String::from("_quant_mark"));
            let eff_op = if all { invert_cmp(op) } else { op };
            let (li, ri) = (
                plan.exprs_mut().col(ColId(lhs_col as u32)),
                plan.exprs_mut().col(ColId(mark_idx as u32)),
            );
            let res_pred = plan.exprs_mut().binary(eff_op, li, ri);
            let joined = lower_dependent_join(
                plan,
                eval_out,
                inner_root,
                JoinKind::Mark,
                &corr,
                Some(res_pred),
                &[],
                dialect,
                s,
                nm,
                ctx,
            )?;
            let mc = plan.exprs_mut().col(ColId(mark_idx as u32));
            Ok((
                joined,
                if all {
                    plan.exprs_mut().unary(UnaryOp::Not, mc)
                } else {
                    mc
                },
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_dependent_join(
    plan: &mut PlanArena,
    left: PlanId,
    right: PlanId,
    kind: JoinKind,
    corr_cols: &[usize],
    residual: Option<ExprId>,
    agg_null_defaults: &[(usize, ScalarValue)],
    dialect: EvalDialect,
    out_schema: Vec<LogicalType>,
    out_names: Vec<String>,
    ctx: &mut DecorrelateCtx,
) -> Result<PlanId, EngineError> {
    ctx.unnested_count += 1;
    let l_node = plan
        .node(left)
        .cloned()
        .ok_or(EngineError::InvalidPlan("missing left"))?;
    let l_len = l_node.output_schema.len();
    let res_arena = residual.map(|eid| {
        let mut a = ExprArena::new();
        let r = a.import_subtree(plan.exprs(), eid, &mut |c| c);
        (a, r)
    });
    if corr_cols.is_empty() {
        let nr = decrement_plan_outer_depth(plan, right);
        let mut spec = JoinSpec::new(kind, Vec::new(), Vec::new()).with_dialect(dialect);
        if let Some((ra, rid)) = res_arena {
            spec = spec.with_residual_arena(ra, rid);
        }
        return Ok(plan.add_named_node(
            dialect,
            PlanOp::HashJoin {
                left,
                right: nr,
                spec,
            },
            out_schema,
            out_names,
        ));
    }
    let delim_id = ctx.next_delim_id;
    ctx.next_delim_id += 1;
    let c_tys: Vec<LogicalType> = corr_cols
        .iter()
        .map(|&c| {
            l_node
                .output_schema
                .get(c)
                .cloned()
                .unwrap_or(LogicalType::Variant)
        })
        .collect();
    let orig_r_len = plan.node(right).map_or(0, |n| n.output_schema.len());
    let ds = DelimSpec {
        id: delim_id,
        cols: corr_cols,
        types: &c_tys,
    };
    let (ur, delim_out) = push_delim_get(plan, right, ds)?;
    let r_node = plan.node(ur).cloned().unwrap();
    let mut spec = JoinSpec::new(kind, corr_cols.to_vec(), delim_out.clone())
        .with_null_eq(vec![true; corr_cols.len()])
        .with_dialect(dialect);
    if let Some((ra, rid)) = res_arena {
        spec = spec.with_residual_arena(ra, rid);
    }
    let shifted_defs: Vec<(usize, ScalarValue)> = agg_null_defaults
        .iter()
        .map(|(i, v)| (l_len + i, v.clone()))
        .collect();
    let (js, jn) = match kind {
        JoinKind::Semi | JoinKind::Anti => (l_node.output_schema, l_node.output_names),
        JoinKind::Mark => {
            let (mut s, mut n) = (l_node.output_schema, l_node.output_names);
            s.push(LogicalType::Bool);
            n.push(String::from("_mark"));
            (s, n)
        }
        _ => {
            let (mut s, mut n) = (l_node.output_schema, l_node.output_names);
            s.extend(r_node.output_schema.iter().cloned());
            n.extend(r_node.output_names.iter().cloned());
            (s, n)
        }
    };
    let dj = plan.add_named_node(
        dialect,
        PlanOp::DelimJoin {
            left,
            right: ur,
            spec,
            delim_id,
            delim_cols: corr_cols.to_vec(),
            agg_null_defaults: shifted_defs,
        },
        js,
        jn,
    );
    if !matches!(kind, JoinKind::Semi | JoinKind::Anti | JoinKind::Mark)
        && r_node.output_schema.len() > orig_r_len
    {
        let mut proj: Vec<ExprId> = (0..l_len)
            .map(|c| plan.exprs_mut().col(ColId(c as u32)))
            .collect();
        for c in 0..r_node.output_schema.len() {
            if !delim_out.contains(&c) {
                proj.push(plan.exprs_mut().col(ColId((l_len + c) as u32)));
            }
        }
        if !out_schema.is_empty() && proj.len() > out_schema.len() {
            proj.truncate(out_schema.len());
        }
        return Ok(plan.add_named_node(
            dialect,
            PlanOp::Project {
                input: dj,
                exprs: proj,
            },
            out_schema,
            out_names,
        ));
    }
    Ok(dj)
}

#[derive(Clone, Copy)]
struct DelimSpec<'a> {
    id: u32,
    cols: &'a [usize],
    types: &'a [LogicalType],
}

impl DelimSpec<'_> {
    fn names(self) -> Vec<String> {
        (0..self.cols.len())
            .map(|i| alloc::format!("_delim_{i}"))
            .collect()
    }

    fn add_get(self, plan: &mut PlanArena, dialect: EvalDialect) -> PlanId {
        plan.add_named_node(
            dialect,
            PlanOp::DelimGet {
                delim_id: self.id,
                cols: self.cols.to_vec(),
            },
            self.types.to_vec(),
            self.names(),
        )
    }

    fn extend_meta(self, s: &mut Vec<LogicalType>, nm: &mut Vec<String>) {
        s.extend(self.types.iter().cloned());
        nm.extend(self.names());
    }

    fn project(
        self,
        plan: &mut PlanArena,
        input: PlanId,
        mut exprs: Vec<ExprId>,
        delim_exprs: Vec<ExprId>,
        (mut s, mut nm): (Vec<LogicalType>, Vec<String>),
        dialect: EvalDialect,
    ) -> (PlanId, Vec<usize>) {
        let dstart = exprs.len();
        exprs.extend(delim_exprs);
        self.extend_meta(&mut s, &mut nm);
        let pid = plan.add_named_node(dialect, PlanOp::Project { input, exprs }, s, nm);
        (pid, (dstart..dstart + self.cols.len()).collect())
    }
}

fn cross_with_delim(
    plan: &mut PlanArena,
    node_id: PlanId,
    dialect: EvalDialect,
    ds: DelimSpec<'_>,
) -> (PlanId, Vec<usize>) {
    let node = plan.node(node_id).cloned().unwrap();
    let dget = ds.add_get(plan, dialect);
    let orig_len = node.output_schema.len();
    let (mut s, mut nm) = (node.output_schema, node.output_names);
    ds.extend_meta(&mut s, &mut nm);
    let spec = JoinSpec::new(JoinKind::Inner, Vec::new(), Vec::new()).with_dialect(dialect);
    let cross = plan.add_named_node(
        dialect,
        PlanOp::HashJoin {
            left: node_id,
            right: dget,
            spec,
        },
        s,
        nm,
    );
    (cross, (orig_len..orig_len + ds.cols.len()).collect())
}

fn remap_join_residual(
    spec: &mut JoinSpec,
    old_ll: usize,
    left_shift: usize,
    corr_cols: &[usize],
    delim_cols_in_join: &[usize],
) {
    if let Some((ref mut ra, ref mut rid)) = spec.residual {
        let shifted = ra.rewrite_expr(*rid, &mut |a, _, n| match n {
            ExprNode::Col(ColId(c)) if (c as usize) >= old_ll && left_shift > 0 => {
                Some(a.col(ColId((c as usize + left_shift) as u32)))
            }
            ExprNode::OuterCol(0, ColId(c)) => corr_cols
                .iter()
                .position(|&cc| cc == c as usize)
                .map(|p| a.col(ColId(delim_cols_in_join[p] as u32))),
            ExprNode::OuterCol(d, col) if d > 0 => Some(a.outer_col(d - 1, col)),
            _ => None,
        });
        *rid = shifted;
    }
}

fn append_delim_keys(spec: &mut JoinSpec, l_dc: &[usize], r_dc: &[usize]) {
    let orig_k = spec.left_keys.len();
    if spec.null_eq.len() < orig_k {
        let mut neq = Vec::with_capacity(orig_k + l_dc.len());
        for i in 0..orig_k {
            neq.push(spec.key_null_eq(i));
        }
        spec.null_eq = neq;
    } else {
        spec.null_eq.truncate(orig_k);
    }
    spec.left_keys.extend_from_slice(l_dc);
    spec.right_keys.extend_from_slice(r_dc);
    spec.null_eq.extend(core::iter::repeat_n(true, l_dc.len()));
}

fn col_exprs(plan: &mut PlanArena, cols: impl IntoIterator<Item = usize>) -> Vec<ExprId> {
    cols.into_iter()
        .map(|c| plan.exprs_mut().col(ColId(c as u32)))
        .collect()
}

type InnerDelimInfo = (u32, Vec<usize>, Vec<(usize, ScalarValue)>);

#[allow(clippy::too_many_arguments)]
fn push_delim_through_join(
    plan: &mut PlanArena,
    meta: (Vec<LogicalType>, Vec<String>),
    dialect: EvalDialect,
    left: PlanId,
    right: PlanId,
    mut spec: JoinSpec,
    inner_delim: Option<InnerDelimInfo>,
    ds: DelimSpec<'_>,
) -> Result<(PlanId, Vec<usize>), EngineError> {
    let k = ds.cols.len();
    let old_ll = plan.node(left).map_or(0, |n| n.output_schema.len());
    let old_rl = plan.node(right).map_or(0, |n| n.output_schema.len());
    let lh = plan_has_outer_col(plan, left);
    let rh = plan_has_outer_col(plan, right);
    let res_h = spec_residual_has_outer_col(&spec);

    // Single-side pushdown onto right is only sound for Inner joins without left/residual correlation
    // (and without inner DelimJoin whose DelimGet lives inside right).
    if inner_delim.is_none() && spec.kind == JoinKind::Inner && rh && !lh && !res_h {
        let (nr, rd) = push_delim_get(plan, right, ds)?;
        let (mut s, mut nm) = meta;
        ds.extend_meta(&mut s, &mut nm);
        let hj = plan.add_named_node(
            dialect,
            PlanOp::HashJoin {
                left,
                right: nr,
                spec,
            },
            s,
            nm,
        );
        return Ok((hj, rd.into_iter().map(|c| old_ll + c).collect()));
    }

    // For Right outer joins, right side is always preserved so push into right (and left if needed).
    if inner_delim.is_none() && spec.kind == JoinKind::Right {
        let (nr, rd) = push_delim_get(plan, right, ds)?;
        let (nl, left_shift) = if lh || res_h {
            let (nl, ld) = push_delim_get(plan, left, ds)?;
            append_delim_keys(&mut spec, &ld, &rd);
            (nl, k)
        } else {
            (left, 0)
        };
        let r_delim_in_join: Vec<usize> = rd.iter().map(|&c| old_ll + left_shift + c).collect();
        remap_join_residual(&mut spec, old_ll, left_shift, ds.cols, &r_delim_in_join);
        let (ln, rn) = (
            plan.node(nl).cloned().unwrap(),
            plan.node(nr).cloned().unwrap(),
        );
        let (mut js, mut jn) = (ln.output_schema, ln.output_names);
        js.extend(rn.output_schema);
        jn.extend(rn.output_names);
        let jid = plan.add_named_node(
            dialect,
            PlanOp::HashJoin {
                left: nl,
                right: nr,
                spec,
            },
            js,
            jn,
        );
        if left_shift == 0 {
            return Ok((jid, r_delim_in_join));
        }
        let proj = col_exprs(plan, (0..old_ll).chain((0..old_rl).map(|c| old_ll + k + c)));
        let delim = col_exprs(plan, r_delim_in_join);
        return Ok(ds.project(plan, jid, proj, delim, meta, dialect));
    }

    // Standard path: push into left, and also push into right when right has outer refs or Full join.
    let (nl, ld) = push_delim_get(plan, left, ds)?;
    let (nr, rd_opt) = if rh || spec.kind == JoinKind::Full {
        let (nr, rd) = push_delim_get(plan, right, ds)?;
        append_delim_keys(&mut spec, &ld, &rd);
        (nr, Some(rd))
    } else {
        (right, None)
    };
    remap_join_residual(&mut spec, old_ll, k, ds.cols, &ld);

    let (ln, rn) = (
        plan.node(nl).cloned().unwrap(),
        plan.node(nr).cloned().unwrap(),
    );
    let (js, jn) = match spec.kind {
        JoinKind::Semi | JoinKind::Anti => (ln.output_schema, ln.output_names),
        JoinKind::Mark => {
            let (mut s, mut n) = (ln.output_schema, ln.output_names);
            s.push(LogicalType::Bool);
            n.push(String::from("_mark"));
            (s, n)
        }
        _ => {
            let (mut s, mut n) = (ln.output_schema, ln.output_names);
            s.extend(rn.output_schema);
            n.extend(rn.output_names);
            (s, n)
        }
    };
    let kind = spec.kind;
    let jop = match inner_delim {
        Some((inner_id, inner_cols, defs)) => {
            let shifted_defs = defs
                .into_iter()
                .map(|(ci, v)| (if ci >= old_ll { ci + k } else { ci }, v))
                .collect();
            PlanOp::DelimJoin {
                left: nl,
                right: nr,
                spec,
                delim_id: inner_id,
                delim_cols: inner_cols,
                agg_null_defaults: shifted_defs,
            }
        }
        None => PlanOp::HashJoin {
            left: nl,
            right: nr,
            spec,
        },
    };
    let jid = plan.add_named_node(dialect, jop, js, jn);

    // Maintain column-preservation invariant: `[orig_out..., delim...]`.
    if matches!(kind, JoinKind::Semi | JoinKind::Anti) {
        return Ok((jid, ld));
    }
    if kind == JoinKind::Mark {
        // `[orig_left (0..old_ll), mark (old_ll + k), delim (old_ll..old_ll+k)]`
        let proj = col_exprs(plan, (0..old_ll).chain(core::iter::once(old_ll + k)));
        let delim = col_exprs(plan, ld);
        return Ok(ds.project(plan, jid, proj, delim, meta, dialect));
    }
    // `[orig_left (0..old_ll), orig_right (old_ll + k .. old_ll + k + old_rl), delim...]`
    let proj = col_exprs(plan, (0..old_ll).chain((0..old_rl).map(|c| old_ll + k + c)));
    let delim = if kind == JoinKind::Full
        && let Some(rd) = rd_opt
    {
        ld.iter()
            .zip(&rd)
            .map(|(&lc, &rc)| {
                let le = plan.exprs_mut().col(ColId(lc as u32));
                let re = plan.exprs_mut().col(ColId((old_ll + k + rc) as u32));
                plan.exprs_mut().call(BuiltinId::Coalesce, &[le, re])
            })
            .collect()
    } else {
        col_exprs(plan, ld)
    };
    Ok(ds.project(plan, jid, proj, delim, meta, dialect))
}

fn push_delim_window_limit(
    plan: &mut PlanArena,
    input: PlanId,
    order_by: Vec<SortKey>,
    limit: Option<usize>,
    offset: usize,
    dialect: EvalDialect,
    ds: DelimSpec<'_>,
) -> Result<(PlanId, Vec<usize>), EngineError> {
    let (ni, in_dc) = push_delim_get(plan, input, ds)?;
    if offset == 0 && limit.is_none_or(|l| l > i64::MAX as usize) {
        return Ok((ni, in_dc));
    }
    let in_n = plan.node(ni).cloned().unwrap();
    let in_cols = in_n.output_schema.len();
    let (mut ws, mut wn) = (in_n.output_schema.clone(), in_n.output_names.clone());
    ws.push(LogicalType::Int64);
    wn.push(String::from("_delim_rn"));
    let wspec = WindowSpec::new(
        in_dc.clone(),
        order_by,
        WindowFrame::default(),
        vec![WindowOp::RowNumber],
    );
    let wid = plan.add_named_node(
        dialect,
        PlanOp::Window {
            input: ni,
            spec: wspec,
        },
        ws.clone(),
        wn.clone(),
    );
    let rn_expr = plan.exprs_mut().col(ColId(in_cols as u32));
    let pred = if offset >= i64::MAX as usize || limit == Some(0) {
        plan.exprs_mut().lit_expr(ScalarValue::Bool(false))
    } else {
        let mut p = if offset > 0 {
            let off_lit = plan.exprs_mut().lit_expr(ScalarValue::Int64(offset as i64));
            Some(plan.exprs_mut().binary(BinaryOp::Gt, rn_expr, off_lit))
        } else {
            None
        };
        if let Some(lim) = limit
            && let Some(hi) = offset.checked_add(lim).filter(|&v| v <= i64::MAX as usize)
        {
            let hi_lit = plan.exprs_mut().lit_expr(ScalarValue::Int64(hi as i64));
            let le = plan.exprs_mut().binary(BinaryOp::Le, rn_expr, hi_lit);
            p = Some(match p {
                Some(prev) => plan.exprs_mut().binary(BinaryOp::And, prev, le),
                None => le,
            });
        }
        p.expect("non-empty window limit predicate")
    };
    let flt = plan.add_named_node(
        dialect,
        PlanOp::Filter {
            input: wid,
            predicate: pred,
        },
        ws,
        wn,
    );
    let proj = col_exprs(plan, 0..in_cols);
    let pid = plan.add_named_node(
        dialect,
        PlanOp::Project {
            input: flt,
            exprs: proj,
        },
        in_n.output_schema,
        in_n.output_names,
    );
    Ok((pid, in_dc))
}

fn push_delim_get(
    plan: &mut PlanArena,
    node_id: PlanId,
    ds: DelimSpec<'_>,
) -> Result<(PlanId, Vec<usize>), EngineError> {
    let node = plan
        .node(node_id)
        .cloned()
        .ok_or(EngineError::InvalidPlan("PlanId out of bounds"))?;
    let (dialect, k) = (node.dialect, ds.cols.len());
    let meta = (node.output_schema, node.output_names);
    match node.op {
        PlanOp::Filter { input, predicate } => {
            let (ni, dc) = push_delim_get(plan, input, ds)?;
            let np = replace_outer_cols(plan.exprs_mut(), predicate, ds.cols, &dc);
            let in_n = plan.node(ni).cloned().unwrap();
            Ok((
                plan.add_named_node(
                    dialect,
                    PlanOp::Filter {
                        input: ni,
                        predicate: np,
                    },
                    in_n.output_schema,
                    in_n.output_names,
                ),
                dc,
            ))
        }
        PlanOp::Project { input, exprs } => {
            let (ni, in_dc) = push_delim_get(plan, input, ds)?;
            let ne = exprs
                .iter()
                .map(|&e| replace_outer_cols(plan.exprs_mut(), e, ds.cols, &in_dc))
                .collect();
            let delim = col_exprs(plan, in_dc);
            Ok(ds.project(plan, ni, ne, delim, meta, dialect))
        }
        PlanOp::Values { rows } => {
            let has_outer = rows
                .iter()
                .any(|r| r.iter().any(|&e| expr_has_outer_col(plan.exprs(), e)));
            if !has_outer {
                return Ok(cross_with_delim(plan, node_id, dialect, ds));
            }
            let dget = ds.add_get(plan, dialect);
            let (mut s, mut nm) = meta;
            let orig_len = s.len();
            ds.extend_meta(&mut s, &mut nm);
            if rows.is_empty() {
                return Ok((
                    plan.add_named_node(dialect, PlanOp::Values { rows: Vec::new() }, s, nm),
                    (orig_len..orig_len + k).collect(),
                ));
            }
            let dcols: Vec<usize> = (0..k).collect();
            let mut acc: Option<PlanId> = None;
            for r in rows {
                let mut pe: Vec<ExprId> = r
                    .iter()
                    .map(|&e| replace_outer_cols(plan.exprs_mut(), e, ds.cols, &dcols))
                    .collect();
                pe.extend(col_exprs(plan, 0..k));
                let pid = plan.add_named_node(
                    dialect,
                    PlanOp::Project {
                        input: dget,
                        exprs: pe,
                    },
                    s.clone(),
                    nm.clone(),
                );
                acc = Some(match acc {
                    None => pid,
                    Some(prev) => plan.add_named_node(
                        dialect,
                        PlanOp::SetOp {
                            kind: SetOpKind::Union,
                            left: prev,
                            right: pid,
                            all: true,
                        },
                        s.clone(),
                        nm.clone(),
                    ),
                });
            }
            Ok((acc.unwrap(), (orig_len..orig_len + k).collect()))
        }
        PlanOp::HashAggregate { input, mut spec } => {
            // Lemma 4.2 Deliminator: append delim keys to GROUP BY, then project `[groups, aggs, delim]`.
            let (ni, in_dc) = push_delim_get(plan, input, ds)?;
            let (og, oa) = (spec.group_by.len(), spec.aggs.len());
            spec.group_by.extend_from_slice(&in_dc);
            for set in &mut spec.grouping_sets {
                set.extend_from_slice(&in_dc);
            }
            let mut agg_s = meta.0[..og].to_vec();
            agg_s.extend(ds.types.iter().cloned());
            agg_s.extend(meta.0[og..].iter().cloned());
            let mut agg_nm: Vec<String> = meta.1.get(..og).unwrap_or(&[]).to_vec();
            agg_nm.extend(ds.names());
            if meta.1.len() > og {
                agg_nm.extend(meta.1[og..].iter().cloned());
            }
            let aid = plan.add_named_node(
                dialect,
                PlanOp::HashAggregate { input: ni, spec },
                agg_s,
                agg_nm,
            );
            let proj = col_exprs(plan, (0..og).chain((0..oa).map(|a| og + k + a)));
            let delim = col_exprs(plan, (0..k).map(|d| og + d));
            Ok(ds.project(plan, aid, proj, delim, meta, dialect))
        }
        PlanOp::Window { input, mut spec } => {
            let orig_in_len = plan.node(input).map_or(0, |n| n.output_schema.len());
            let n_funcs = spec.funcs.len();
            let (ni, in_dc) = push_delim_get(plan, input, ds)?;
            let mut new_pb = in_dc.clone();
            new_pb.extend(spec.partition_by);
            spec.partition_by = new_pb;
            let in_n = plan.node(ni).cloned().unwrap();
            let (mut ws, mut wn) = (in_n.output_schema, in_n.output_names);
            ws.extend(meta.0[orig_in_len..].iter().cloned());
            if meta.1.len() > orig_in_len {
                wn.extend(meta.1[orig_in_len..].iter().cloned());
            }
            let wid = plan.add_named_node(dialect, PlanOp::Window { input: ni, spec }, ws, wn);
            // Project `[orig_in (0..m), funcs (m+k..m+k+f), delim (m..m+k)]`.
            let proj = col_exprs(
                plan,
                (0..orig_in_len).chain((0..n_funcs).map(|f| orig_in_len + k + f)),
            );
            let delim = col_exprs(plan, in_dc);
            Ok(ds.project(plan, wid, proj, delim, meta, dialect))
        }
        PlanOp::TopK { input, keys, limit } => {
            push_delim_window_limit(plan, input, keys, Some(limit), 0, dialect, ds)
        }
        PlanOp::Limit {
            input,
            limit,
            offset,
        } => {
            let (base_in, order_by) = match plan.node(input).map(|n| &n.op) {
                Some(PlanOp::Sort {
                    input: sort_in,
                    keys,
                }) => (*sort_in, keys.clone()),
                _ => (input, Vec::new()),
            };
            push_delim_window_limit(plan, base_in, order_by, limit, offset, dialect, ds)
        }
        PlanOp::HashJoin { left, right, spec } => {
            push_delim_through_join(plan, meta, dialect, left, right, spec, None, ds)
        }
        PlanOp::DelimJoin {
            left,
            right,
            spec,
            delim_id: inner_id,
            delim_cols: inner_cols,
            agg_null_defaults,
        } => push_delim_through_join(
            plan,
            meta,
            dialect,
            left,
            right,
            spec,
            Some((inner_id, inner_cols, agg_null_defaults)),
            ds,
        ),
        PlanOp::Distinct { input, mut on_cols } => {
            let (ni, dc) = push_delim_get(plan, input, ds)?;
            if !on_cols.is_empty() {
                on_cols.extend_from_slice(&dc);
            }
            let in_n = plan.node(ni).cloned().unwrap();
            Ok((
                plan.add_named_node(
                    dialect,
                    PlanOp::Distinct { input: ni, on_cols },
                    in_n.output_schema,
                    in_n.output_names,
                ),
                dc,
            ))
        }
        PlanOp::Sort { input, keys } => {
            let (ni, dc) = push_delim_get(plan, input, ds)?;
            let in_n = plan.node(ni).cloned().unwrap();
            Ok((
                plan.add_named_node(
                    dialect,
                    PlanOp::Sort { input: ni, keys },
                    in_n.output_schema,
                    in_n.output_names,
                ),
                dc,
            ))
        }
        PlanOp::SetOp {
            kind,
            left,
            right,
            all,
        } => {
            let (nl, dc) = push_delim_get(plan, left, ds)?;
            let (nr, _) = push_delim_get(plan, right, ds)?;
            let ln = plan.node(nl).cloned().unwrap();
            Ok((
                plan.add_named_node(
                    dialect,
                    PlanOp::SetOp {
                        kind,
                        left: nl,
                        right: nr,
                        all,
                    },
                    ln.output_schema,
                    ln.output_names,
                ),
                dc,
            ))
        }
        PlanOp::Unnest {
            input,
            col,
            with_ordinality,
            outer,
        } => {
            let orig_in_len = plan.node(input).map_or(0, |n| n.output_schema.len());
            let standalone = meta.0.len() == 1 + usize::from(with_ordinality) && orig_in_len == 1;
            let (ni, in_dc) = push_delim_get(plan, input, ds)?;
            let in_n = plan.node(ni).cloned().unwrap();
            let extra_start = in_n.output_schema.len();
            let elem_ty = meta
                .0
                .get(if standalone { 0 } else { orig_in_len })
                .cloned()
                .unwrap_or(LogicalType::Variant);
            let (mut us, mut un) = (in_n.output_schema, in_n.output_names);
            us.push(elem_ty);
            un.push(String::from("_unnest"));
            if with_ordinality {
                us.push(LogicalType::Int64);
                un.push(String::from("_ord"));
            }
            let uid = plan.add_named_node(
                dialect,
                PlanOp::Unnest {
                    input: ni,
                    col,
                    with_ordinality,
                    outer,
                },
                us,
                un,
            );
            let mut cols = Vec::new();
            if !standalone {
                cols.extend(0..orig_in_len);
            }
            cols.push(extra_start);
            if with_ordinality {
                cols.push(extra_start + 1);
            }
            let proj = col_exprs(plan, cols);
            let delim = col_exprs(plan, in_dc);
            Ok(ds.project(plan, uid, proj, delim, meta, dialect))
        }
        _ => Ok(cross_with_delim(plan, node_id, dialect, ds)),
    }
}

fn eval_empty_group_batch(plan: &PlanArena, root: PlanId) -> Option<OwnedBatch> {
    let node = plan.node(root)?;
    match &node.op {
        PlanOp::HashAggregate { spec, .. } if spec.group_by.is_empty() => {
            let mut cols = Vec::with_capacity(spec.aggs.len());
            for (i, agg) in spec.aggs.iter().enumerate() {
                let ty = node
                    .output_schema
                    .get(i)
                    .cloned()
                    .unwrap_or(LogicalType::Null);
                let val = match agg {
                    AggOp::CountStar
                    | AggOp::Count(_)
                    | AggOp::CountDistinct(_)
                    | AggOp::ApproxCountDistinct(_)
                    | AggOp::Grouping(_) => ScalarValue::Int64(0),
                    _ => ScalarValue::Null,
                };
                cols.push(crate::engine::stdlib::scalars_to_column(ty, &[val]).ok()?);
            }
            Some(OwnedBatch {
                columns: cols,
                sel: None,
                raw_len: 1,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            })
        }
        PlanOp::Project { input, exprs } => {
            let in_batch = eval_empty_group_batch(plan, *input)?;
            apply_project_arena(&in_batch, plan.exprs(), exprs, node.dialect).ok()
        }
        _ => None,
    }
}

fn detect_ungrouped_agg_defaults(plan: &PlanArena, root: PlanId) -> Vec<(usize, ScalarValue)> {
    let Some(batch) = eval_empty_group_batch(plan, root) else {
        return Vec::new();
    };
    batch
        .columns
        .iter()
        .enumerate()
        .filter_map(|(i, col)| {
            let v = col.slice_row_typed_scalar(0);
            (!v.is_null_or_absent()).then_some((i, v))
        })
        .collect()
}

fn materialize_expr_col(
    plan: &mut PlanArena,
    input: PlanId,
    expr: ExprId,
    dialect: EvalDialect,
) -> Result<(PlanId, usize), EngineError> {
    if let Some(ExprNode::Col(c)) = plan.exprs().node(expr) {
        return Ok((input, c.0 as usize));
    }
    let in_n = plan
        .node(input)
        .cloned()
        .ok_or(EngineError::InvalidPlan("missing input"))?;
    let n = in_n.output_schema.len();
    let mut proj: Vec<ExprId> = (0..n)
        .map(|c| plan.exprs_mut().col(ColId(c as u32)))
        .collect();
    proj.push(expr);
    let ty = crate::engine::project_schema_arena(&in_n.output_schema, plan.exprs(), &[expr])
        .ok()
        .and_then(|v| v.into_iter().next())
        .unwrap_or(LogicalType::Variant);
    let (mut s, mut nm) = (in_n.output_schema, in_n.output_names);
    s.push(ty);
    nm.push(String::from("_sub_lhs"));
    Ok((
        plan.add_named_node(dialect, PlanOp::Project { input, exprs: proj }, s, nm),
        n,
    ))
}

const fn invert_cmp(op: BinaryOp) -> BinaryOp {
    match op {
        BinaryOp::Eq => BinaryOp::Ne,
        BinaryOp::Ne => BinaryOp::Eq,
        BinaryOp::Lt => BinaryOp::Ge,
        BinaryOp::Le => BinaryOp::Gt,
        BinaryOp::Gt => BinaryOp::Le,
        BinaryOp::Ge => BinaryOp::Lt,
        o => o,
    }
}

fn collect_subqueries(arena: &ExprArena, id: ExprId) -> Vec<(ExprId, SubqueryExpr)> {
    let mut out = Vec::new();
    arena.visit_expr(id, &mut |eid, node| {
        if let ExprNode::Subquery(idx) = node
            && let Some(sub) = arena.subquery(idx)
        {
            out.push((eid, sub.clone()));
        }
    });
    out
}

fn expr_has_outer_col(arena: &ExprArena, e: ExprId) -> bool {
    let mut hit = false;
    arena.visit_expr(e, &mut |_, n| {
        if matches!(n, ExprNode::OuterCol(..)) {
            hit = true;
        }
    });
    hit
}

fn spec_residual_has_outer_col(spec: &JoinSpec) -> bool {
    spec.residual
        .as_ref()
        .is_some_and(|(ra, rid)| expr_has_outer_col(ra, *rid))
}

fn try_visit_op_exprs<E>(
    op: &PlanOp,
    plan_exprs: &ExprArena,
    f: &mut impl FnMut(&ExprArena, ExprId, bool) -> Result<(), E>,
) -> Result<(), E> {
    match op {
        PlanOp::Filter { predicate, .. } => f(plan_exprs, *predicate, true)?,
        PlanOp::Project { exprs, .. } => {
            for &e in exprs {
                f(plan_exprs, e, true)?;
            }
        }
        PlanOp::Values { rows } => {
            for r in rows {
                for &e in r {
                    f(plan_exprs, e, true)?;
                }
            }
        }
        PlanOp::HashJoin { spec, .. }
        | PlanOp::SortMergeJoin { spec, .. }
        | PlanOp::DelimJoin { spec, .. } => {
            if let Some((ra, rid)) = &spec.residual {
                f(ra, *rid, false)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn rewrite_op_exprs(
    op: &mut PlanOp,
    plan_exprs: &mut ExprArena,
    f: &mut impl FnMut(&mut ExprArena, ExprId) -> ExprId,
) {
    match op {
        PlanOp::Filter { predicate, .. } => *predicate = f(plan_exprs, *predicate),
        PlanOp::Project { exprs, .. } => {
            for e in exprs {
                *e = f(plan_exprs, *e);
            }
        }
        PlanOp::Values { rows } => {
            for r in rows {
                for e in r {
                    *e = f(plan_exprs, *e);
                }
            }
        }
        PlanOp::HashJoin { spec, .. }
        | PlanOp::SortMergeJoin { spec, .. }
        | PlanOp::DelimJoin { spec, .. } => {
            if let Some((ra, rid)) = &mut spec.residual {
                *rid = f(ra, *rid);
            }
        }
        _ => {}
    }
}

fn plan_has_outer_col(plan: &PlanArena, id: PlanId) -> bool {
    let Some(node) = plan.node(id) else {
        return false;
    };
    if try_visit_op_exprs(&node.op, plan.exprs(), &mut |a, e, _| {
        if expr_has_outer_col(a, e) {
            Err(())
        } else {
            Ok(())
        }
    })
    .is_err()
    {
        return true;
    }
    let mut child_hit = false;
    node.op
        .for_each_child(|c| child_hit |= plan_has_outer_col(plan, c));
    child_hit
}

fn decrement_outer_depth_expr(arena: &mut ExprArena, id: ExprId) -> ExprId {
    arena.rewrite_expr(id, &mut |a, _, node| match node {
        ExprNode::OuterCol(d, col) if d > 0 => Some(a.outer_col(d - 1, col)),
        _ => None,
    })
}

fn decrement_plan_outer_depth(plan: &mut PlanArena, id: PlanId) -> PlanId {
    if !plan_has_outer_col(plan, id) {
        return id;
    }
    let Some(node) = plan.node(id).cloned() else {
        return id;
    };
    let mut new_op = node
        .op
        .try_map_children::<()>(&mut |c| Ok(decrement_plan_outer_depth(plan, c)))
        .unwrap();
    rewrite_op_exprs(
        &mut new_op,
        plan.exprs_mut(),
        &mut decrement_outer_depth_expr,
    );
    if let Some(n) = plan.node_mut(id) {
        n.op = new_op;
    }
    id
}

fn replace_outer_cols(
    arena: &mut ExprArena,
    id: ExprId,
    corr: &[usize],
    delim: &[usize],
) -> ExprId {
    arena.rewrite_expr(id, &mut |a, _, node| match node {
        ExprNode::OuterCol(0, ColId(c)) => corr
            .iter()
            .position(|&cc| cc == c as usize)
            .map(|p| a.col(ColId(delim[p] as u32))),
        ExprNode::OuterCol(d, col) if d > 0 => Some(a.outer_col(d - 1, col)),
        _ => None,
    })
}

fn substitute_exprs(arena: &mut ExprArena, id: ExprId, reps: &[(ExprId, ExprId)]) -> ExprId {
    arena.rewrite_expr(id, &mut |_, eid, _| {
        reps.iter()
            .find(|&&(from, _)| from == eid)
            .map(|&(_, to)| to)
    })
}
