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
use crate::model::columnar::{LogicalType, ScalarValue};

use super::aegraph::ScopedAegraph;
use crate::engine::EngineError;

/// Runs Stage 1 decorrelation over `plan`, returning the number of unnested subqueries/joins.
pub fn decorrelate_plan(plan: &mut PlanArena) -> Result<usize, EngineError> {
    let Some(root) = plan.root() else {
        return Ok(0);
    };
    let has_subq_or_dep = plan
        .nodes()
        .iter()
        .any(|n| matches!(n.op, PlanOp::DependentJoin { .. }))
        || plan
            .exprs()
            .nodes()
            .iter()
            .any(|e| matches!(e, ExprNode::Subquery(_) | ExprNode::OuterCol(..)));
    if !has_subq_or_dep {
        return Ok(0);
    }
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
    node.op
        .try_visit_exprs(plan.exprs(), &mut |a, e, in_plan| {
            verify_expr_clean(a, e, in_plan.then_some(&mut *live_exprs))
        })?;
    let mut children = Vec::new();
    node.op.for_each_child(|c| children.push(c));
    for c in children {
        verify_decorrelated(plan, c, visited, live_exprs)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mark_subquery_join(
    plan: &mut PlanArena,
    outer: PlanId,
    inner: PlanId,
    corr: &[usize],
    residual: Option<ExprId>,
    mark_name: &str,
    negated: bool,
    dialect: EvalDialect,
    ctx: &mut DecorrelateCtx,
) -> Result<(PlanId, ExprId), EngineError> {
    let on = plan
        .node(outer)
        .cloned()
        .ok_or(EngineError::InvalidPlan("missing outer"))?;
    let mark_idx = on.output_schema.len();
    let (mut s, mut nm) = (on.output_schema, on.output_names);
    s.push(LogicalType::Bool);
    nm.push(String::from(mark_name));
    let joined = lower_dependent_join(
        plan,
        outer,
        inner,
        JoinKind::Mark,
        corr,
        residual,
        &[],
        dialect,
        s,
        nm,
        ctx,
    )?;
    let mc = plan.exprs_mut().col(ColId(mark_idx as u32));
    Ok((
        joined,
        if negated {
            plan.exprs_mut().unary(UnaryOp::Not, mc)
        } else {
            mc
        },
    ))
}

fn fold_const_expr(arena: &mut ExprArena, id: ExprId, dialect: EvalDialect) -> ExprId {
    ScopedAegraph::new(dialect).optimize_expr(arena, id)
}

fn case_bool_guard(arena: &mut ExprArena, cond: ExprId, when_true: bool) -> ExprId {
    let (t, f) = (
        arena.lit_expr(ScalarValue::Bool(when_true)),
        arena.lit_expr(ScalarValue::Bool(!when_true)),
    );
    arena.case_expr(&[(cond, t)], Some(f))
}

fn combine_guard(arena: &mut ExprArena, prev: Option<ExprId>, next: ExprId) -> ExprId {
    match prev {
        Some(p) => arena.binary(BinaryOp::And, p, next),
        None => next,
    }
}

fn advance_case_guard(
    arena: &mut ExprArena,
    prev: Option<ExprId>,
    cond: ExprId,
) -> (ExprId, ExprId) {
    let w_true = case_bool_guard(arena, cond, true);
    let w_false = case_bool_guard(arena, cond, false);
    (
        combine_guard(arena, prev, w_true),
        combine_guard(arena, prev, w_false),
    )
}

fn push_delim_for_corr(
    plan: &mut PlanArena,
    outer_schema: &[LogicalType],
    inner: PlanId,
    corr: &[usize],
    ctx: &mut DecorrelateCtx,
) -> Result<(u32, PlanId, Vec<usize>), EngineError> {
    let delim_id = ctx.next_delim_id;
    ctx.next_delim_id += 1;
    let c_tys: Vec<LogicalType> = corr
        .iter()
        .map(|&c| outer_schema.get(c).cloned().unwrap_or(LogicalType::Variant))
        .collect();
    let ds = DelimSpec {
        id: delim_id,
        cols: corr,
        types: &c_tys,
    };
    let (ur, delim_out) = push_delim_get(plan, inner, ds)?;
    Ok((delim_id, ur, delim_out))
}
fn collect_top_subquery_cases(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
    let Some(node) = arena.node(id) else { return };
    if matches!(node, ExprNode::Case(..)) {
        if !collect_subqueries(arena, id).is_empty() && !out.contains(&id) {
            out.push(id);
        }
        return;
    }
    if matches!(node, ExprNode::Subquery(_)) {
        return;
    }
    arena.for_each_child(id, |x| collect_top_subquery_cases(arena, x, out));
}

fn expr_join_sides(arena: &ExprArena, id: ExprId, l_len: usize) -> (bool, bool) {
    let (mut uses_l, mut uses_r) = (false, false);
    arena.visit_expr(id, &mut |_, n| match n {
        ExprNode::Col(ColId(c)) => {
            if (c as usize) < l_len {
                uses_l = true;
            } else {
                uses_r = true;
            }
        }
        ExprNode::Subquery(idx) => {
            if let Some(sub) = arena.subquery(idx) {
                for &ColId(c) in &sub.outer_cols {
                    if (c as usize) < l_len {
                        uses_l = true;
                    } else {
                        uses_r = true;
                    }
                }
            }
        }
        _ => {}
    });
    (uses_l, uses_r)
}

fn shift_right_expr(plan: &mut PlanArena, id: ExprId, shift: usize) -> ExprId {
    let mut sub_plans = Vec::new();
    plan.exprs().visit_expr(id, &mut |_, n| {
        if let ExprNode::Subquery(idx) = n
            && let Some(sub) = plan.exprs().subquery(idx)
            && !sub_plans.contains(&sub.plan_id)
        {
            sub_plans.push(sub.plan_id);
        }
    });
    for pid in sub_plans {
        remap_plan_outer_cols_at(plan, pid, shift, 0);
    }
    fn rewrite_shifted(a: &mut ExprArena, id: ExprId, shift: usize) -> ExprId {
        a.rewrite_expr(id, &mut |a, _, n| match n {
            ExprNode::Col(ColId(c)) if (c as usize) >= shift => {
                Some(a.col(ColId((c as usize - shift) as u32)))
            }
            ExprNode::Subquery(idx) => {
                let mut sub = a.subquery(idx)?.clone();
                for c in &mut sub.outer_cols {
                    if (c.0 as usize) >= shift {
                        c.0 -= shift as u32;
                    }
                }
                match &mut sub.kind {
                    SubqueryKind::In { expr, .. } | SubqueryKind::Quantified { expr, .. } => {
                        *expr = rewrite_shifted(a, *expr, shift);
                    }
                    _ => {}
                }
                Some(a.subquery_expr(sub))
            }
            _ => None,
        })
    }
    rewrite_shifted(plan.exprs_mut(), id, shift)
}

#[allow(clippy::too_many_arguments)]
fn lift_join_side(
    plan: &mut PlanArena,
    side: &mut PlanId,
    l_len: usize,
    is_right: bool,
    expr: ExprId,
    guard: Option<ExprId>,
    dialect: EvalDialect,
    ctx: &mut DecorrelateCtx,
    reps: &mut Vec<(ExprId, ExprId)>,
) -> Result<(), EngineError> {
    if collect_subqueries(plan.exprs(), expr).is_empty() {
        return Ok(());
    }
    let (uses_l, uses_r) = expr_join_sides(plan.exprs(), expr, l_len);
    if is_right && !uses_r {
        return Ok(());
    }
    if (is_right && !uses_l) || (!is_right && !uses_r) {
        let target = if is_right {
            shift_right_expr(plan, expr, l_len)
        } else {
            expr
        };
        let (next, rep) = lift_subqueries_guarded(plan, *side, target, guard, dialect, ctx)?;
        *side = next;
        let out_rep = if is_right {
            plan.exprs_mut().remap_cols(rep, |c| c + l_len)
        } else {
            rep
        };
        reps.push((expr, out_rep));
        return Ok(());
    }
    match plan.exprs().node(expr) {
        Some(ExprNode::Subquery(_)) => {
            if is_right {
                Err(EngineError::InvalidPlan(
                    "outer join ON subquery referencing both join sides is unsupported",
                ))
            } else {
                Ok(())
            }
        }
        Some(ExprNode::Case(s, n, el)) => {
            let raw = plan.exprs().args(s, n * 2).to_vec();
            let mut prev_not_taken = guard;
            for ch in raw.as_chunks::<2>().0 {
                lift_join_side(
                    plan,
                    side,
                    l_len,
                    is_right,
                    ch[0],
                    prev_not_taken,
                    dialect,
                    ctx,
                    reps,
                )?;
                let nw = reps
                    .iter()
                    .rev()
                    .find(|&&(from, _)| from == ch[0])
                    .map_or(ch[0], |&(_, to)| to);
                let (w_l, w_r) = expr_join_sides(plan.exprs(), nw, l_len);
                let same_side = if is_right { !w_l } else { !w_r };
                let branch_guard = if same_side {
                    let gw = if is_right {
                        shift_right_expr(plan, nw, l_len)
                    } else {
                        nw
                    };
                    let (bg, next_not) = advance_case_guard(plan.exprs_mut(), prev_not_taken, gw);
                    prev_not_taken = Some(next_not);
                    Some(bg)
                } else {
                    prev_not_taken
                };
                lift_join_side(
                    plan,
                    side,
                    l_len,
                    is_right,
                    ch[1],
                    branch_guard,
                    dialect,
                    ctx,
                    reps,
                )?;
            }
            if let Some(e) = el {
                lift_join_side(
                    plan,
                    side,
                    l_len,
                    is_right,
                    e,
                    prev_not_taken,
                    dialect,
                    ctx,
                    reps,
                )?;
            }
            Ok(())
        }
        _ => {
            let mut children = Vec::new();
            plan.exprs().for_each_child(expr, |c| children.push(c));
            for c in children {
                lift_join_side(plan, side, l_len, is_right, c, guard, dialect, ctx, reps)?;
            }
            Ok(())
        }
    }
}

fn lift_subqueries(
    plan: &mut PlanArena,
    cur: PlanId,
    expr: ExprId,
    dialect: EvalDialect,
    ctx: &mut DecorrelateCtx,
) -> Result<(PlanId, ExprId), EngineError> {
    let folded = fold_const_expr(plan.exprs_mut(), expr, dialect);
    lift_subqueries_guarded(plan, cur, folded, None, dialect, ctx)
}

fn lift_subqueries_guarded(
    plan: &mut PlanArena,
    mut cur: PlanId,
    mut expr: ExprId,
    guard: Option<ExprId>,
    dialect: EvalDialect,
    ctx: &mut DecorrelateCtx,
) -> Result<(PlanId, ExprId), EngineError> {
    if collect_subqueries(plan.exprs(), expr).is_empty() {
        return Ok((cur, expr));
    }
    let mut cases = Vec::new();
    collect_top_subquery_cases(plan.exprs(), expr, &mut cases);
    if !cases.is_empty() {
        let mut case_reps = Vec::with_capacity(cases.len());
        for cid in cases {
            let Some(ExprNode::Case(s, n, el)) = plan.exprs().node(cid) else {
                continue;
            };
            let raw = plan.exprs().args(s, n * 2).to_vec();
            let mut pairs = Vec::with_capacity(n as usize);
            let mut prev_not_taken = guard;
            for ch in raw.as_chunks::<2>().0 {
                let (c1, nw) =
                    lift_subqueries_guarded(plan, cur, ch[0], prev_not_taken, dialect, ctx)?;
                cur = c1;
                let (branch_guard, next_not) =
                    advance_case_guard(plan.exprs_mut(), prev_not_taken, nw);
                let (c2, nt) =
                    lift_subqueries_guarded(plan, cur, ch[1], Some(branch_guard), dialect, ctx)?;
                cur = c2;
                pairs.push((nw, nt));
                prev_not_taken = Some(next_not);
            }
            let nel = match el {
                Some(e) => {
                    let (c3, ne) =
                        lift_subqueries_guarded(plan, cur, e, prev_not_taken, dialect, ctx)?;
                    cur = c3;
                    Some(ne)
                }
                None => None,
            };
            case_reps.push((cid, plan.exprs_mut().case_expr(&pairs, nel)));
        }
        expr = substitute_exprs(plan.exprs_mut(), expr, &case_reps);
    }
    let subs = collect_subqueries(plan.exprs(), expr);
    if subs.is_empty() {
        return Ok((cur, expr));
    }
    let mut reps = Vec::with_capacity(subs.len());
    for (eid, mut sub) in subs {
        if matches!(sub.kind, SubqueryKind::Scalar)
            && let Some(g) = guard
        {
            let g_bool = case_bool_guard(plan.exprs_mut(), g, true);
            let (next_cur, g_col) = materialize_expr_col(plan, cur, g_bool, dialect)?;
            cur = next_cur;
            let g_cid = ColId(g_col as u32);
            if !sub.outer_cols.contains(&g_cid) {
                sub.outer_cols.push(g_cid);
            }
            let pred = plan.exprs_mut().outer_col(0, g_cid);
            sub.plan_id = add_like(
                plan,
                sub.plan_id,
                dialect,
                PlanOp::Filter {
                    input: sub.plan_id,
                    predicate: pred,
                },
            );
        }
        let (joined, rep) = lower_expr_subquery(plan, cur, &sub, dialect, ctx)?;
        cur = joined;
        reps.push((eid, rep));
    }
    Ok((cur, substitute_exprs(plan.exprs_mut(), expr, &reps)))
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
            let cur = decorrelate_node(plan, input, ctx)?;
            let orig_cols = plan.node(cur).map_or(0, |n| n.output_schema.len());
            let (lifted, new_pred) = lift_subqueries(plan, cur, predicate, dialect, ctx)?;
            if lifted == cur && new_pred == predicate {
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
            let flt = add_like(
                plan,
                lifted,
                dialect,
                PlanOp::Filter {
                    input: lifted,
                    predicate: new_pred,
                },
            );
            if plan.node(flt).map_or(0, |n| n.output_schema.len()) > orig_cols {
                let proj = col_exprs(plan, 0..orig_cols);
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
            let mut changed = false;
            let mut new_exprs = Vec::with_capacity(exprs.len());
            for e in exprs {
                let (next, ne) = lift_subqueries(plan, cur, e, dialect, ctx)?;
                changed |= next != cur || ne != e;
                cur = next;
                new_exprs.push(ne);
            }
            if !changed {
                if cur != input
                    && let Some(n) = plan.node_mut(id)
                {
                    n.op = PlanOp::Project {
                        input: cur,
                        exprs: new_exprs,
                    };
                }
                return Ok(id);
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
        PlanOp::HashJoin {
            left,
            right,
            mut spec,
        } => {
            let mut nl = decorrelate_node(plan, left, ctx)?;
            let mut nr = decorrelate_node(plan, right, ctx)?;
            let has_res_sub = spec
                .residual
                .as_ref()
                .is_some_and(|(ra, rid)| !collect_subqueries(ra, *rid).is_empty());
            if !has_res_sub {
                if (nl, nr) != (left, right)
                    && let Some(n) = plan.node_mut(id)
                {
                    n.op = PlanOp::HashJoin {
                        left: nl,
                        right: nr,
                        spec,
                    };
                }
                return Ok(id);
            }
            let (ra, rid) = spec.residual.take().unwrap();
            let pred = plan.exprs_mut().import_subtree(&ra, rid, &mut |c| c);
            if spec.kind == JoinKind::Inner {
                let hj = plan.add_named_node(
                    dialect,
                    PlanOp::HashJoin {
                        left: nl,
                        right: nr,
                        spec,
                    },
                    node.output_schema.clone(),
                    node.output_names.clone(),
                );
                let flt = plan.add_named_node(
                    dialect,
                    PlanOp::Filter {
                        input: hj,
                        predicate: pred,
                    },
                    node.output_schema,
                    node.output_names,
                );
                return decorrelate_node(plan, flt, ctx);
            }
            // Non-inner join with subqueries in `ON`: lift right-side subqueries/CASEs on `nr`
            // and left-side subqueries/CASEs on `nl` with guarded CASE lowering.
            let l_len = plan.node(nl).map_or(0, |n| n.output_schema.len());
            let r_len = plan.node(nr).map_or(0, |n| n.output_schema.len());
            let mut cur_pred = fold_const_expr(plan.exprs_mut(), pred, dialect);
            let mut right_reps = Vec::new();
            lift_join_side(
                plan,
                &mut nr,
                l_len,
                true,
                cur_pred,
                None,
                dialect,
                ctx,
                &mut right_reps,
            )?;
            if !right_reps.is_empty() {
                cur_pred = substitute_exprs(plan.exprs_mut(), cur_pred, &right_reps);
            }
            let mut left_reps = Vec::new();
            lift_join_side(
                plan,
                &mut nl,
                l_len,
                false,
                cur_pred,
                None,
                dialect,
                ctx,
                &mut left_reps,
            )?;
            let new_l_len = plan.node(nl).map_or(l_len, |n| n.output_schema.len());
            let new_r_len = plan.node(nr).map_or(r_len, |n| n.output_schema.len());
            let l_shift = new_l_len - l_len;
            if l_shift > 0 || !left_reps.is_empty() {
                cur_pred = plan.exprs_mut().rewrite_expr(cur_pred, &mut |a, eid, n| {
                    if let Some(&(_, rep)) = left_reps.iter().find(|&&(from, _)| from == eid) {
                        return Some(rep);
                    }
                    match n {
                        ExprNode::Col(ColId(c)) if l_shift > 0 && (c as usize) >= l_len => {
                            Some(a.col(ColId((c as usize + l_shift) as u32)))
                        }
                        _ => None,
                    }
                });
            }
            let mut new_ra = ExprArena::new();
            let new_rid = new_ra.import_subtree(plan.exprs(), cur_pred, &mut |c| c);
            spec = spec.with_residual_arena(new_ra, new_rid);
            let hj = add_join_node(plan, dialect, nl, nr, spec, None);
            if new_l_len == l_len && new_r_len == r_len {
                Ok(hj)
            } else {
                let mut proj = col_exprs(plan, 0..l_len);
                if !matches!(
                    plan.node(hj).map(|n| &n.op),
                    Some(PlanOp::HashJoin {
                        spec: JoinSpec {
                            kind: JoinKind::Semi | JoinKind::Anti,
                            ..
                        },
                        ..
                    })
                ) {
                    proj.extend(col_exprs(plan, new_l_len..new_l_len + r_len));
                }
                Ok(plan.add_named_node(
                    dialect,
                    PlanOp::Project {
                        input: hj,
                        exprs: proj,
                    },
                    node.output_schema,
                    node.output_names,
                ))
            }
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
            let (mut s, mut nm) = (outer.output_schema, outer.output_names);
            s.push(
                inner
                    .output_schema
                    .first()
                    .cloned()
                    .unwrap_or(LogicalType::Null),
            );
            nm.push(String::from("_subquery"));
            let joined = lower_dependent_join(
                plan,
                outer_input,
                inner_root,
                JoinKind::Single,
                &corr,
                None,
                &[],
                dialect,
                s,
                nm,
                ctx,
            )?;
            Ok((joined, plan.exprs_mut().col(ColId(outer_len as u32))))
        }
        SubqueryKind::Exists { negated } => mark_subquery_join(
            plan,
            outer_input,
            inner_root,
            &corr,
            None,
            "_exists_mark",
            negated,
            dialect,
            ctx,
        ),
        SubqueryKind::In { expr, negated } => {
            let (outer_input, expr) = lift_subqueries(plan, outer_input, expr, dialect, ctx)?;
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
                let (delim_id, ur, mut rk) =
                    push_delim_for_corr(plan, &on.output_schema, inner_root, &corr, ctx)?;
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
            let (outer_input, expr) = lift_subqueries(plan, outer_input, expr, dialect, ctx)?;
            let (eval_out, lhs_col) = materialize_expr_col(plan, outer_input, expr, dialect)?;
            let mark_idx = plan.node(eval_out).unwrap().output_schema.len();
            let eff_op = if all { invert_cmp(op) } else { op };
            let (li, ri) = (
                plan.exprs_mut().col(ColId(lhs_col as u32)),
                plan.exprs_mut().col(ColId(mark_idx as u32)),
            );
            let res_pred = plan.exprs_mut().binary(eff_op, li, ri);
            mark_subquery_join(
                plan,
                eval_out,
                inner_root,
                &corr,
                Some(res_pred),
                "_quant_mark",
                all,
                dialect,
                ctx,
            )
        }
    }
}

/// Returns `true` only when `id` is guaranteed to emit a row for every non-empty outer group
/// without an intervening row-dropping or cardinality-changing wrapper (`Window`, `Distinct`,
/// `Filter`/`HAVING`, `Limit`, `TopK`, `Unnest`, `SetOp`, or `Join`).
///
/// Guards against DuckDB #27734: propagating empty-group aggregate defaults onto the outer
/// `DelimJoin` when a correlated scalar aggregate is wrapped in `Window` or `Distinct` (or any
/// wrapper that can yield 0 rows) would spuriously replace `NULL` with `0`.
fn can_propagate_null_values(plan: &PlanArena, id: PlanId) -> bool {
    let Some(node) = plan.node(id) else {
        return false;
    };
    match &node.op {
        PlanOp::Project { input, .. } | PlanOp::Sort { input, .. } => {
            can_propagate_null_values(plan, *input)
        }
        PlanOp::HashAggregate { spec, .. } => {
            spec.group_by.is_empty() && spec.grouping_sets.is_empty()
        }
        _ => false,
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
    let orig_r_len = plan.node(right).map_or(0, |n| n.output_schema.len());
    let (delim_id, ur, delim_out) =
        push_delim_for_corr(plan, &l_node.output_schema, right, corr_cols, ctx)?;
    let r_node = plan.node(ur).cloned().unwrap();
    let mut spec = JoinSpec::new(kind, corr_cols.to_vec(), delim_out.clone())
        .with_null_eq(vec![true; corr_cols.len()])
        .with_dialect(dialect);
    if let Some((ra, rid)) = res_arena {
        spec = spec.with_residual_arena(ra, rid);
    }
    let propagate_null_values =
        !agg_null_defaults.is_empty() && can_propagate_null_values(plan, right);
    let shifted_defs: Vec<(usize, ScalarValue)> = if propagate_null_values {
        agg_null_defaults
            .iter()
            .map(|(i, v)| (l_len + i, v.clone()))
            .collect()
    } else {
        Vec::new()
    };
    let (js, jn) = PlanArena::join_output_meta(
        kind,
        &l_node.output_schema,
        &l_node.output_names,
        &r_node.output_schema,
        &r_node.output_names,
    );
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
        let mut proj = col_exprs(
            plan,
            (0..l_len).chain(
                (0..r_node.output_schema.len())
                    .filter(|c| !delim_out.contains(c))
                    .map(|c| l_len + c),
            ),
        );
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

fn add_like(plan: &mut PlanArena, like: PlanId, dialect: EvalDialect, op: PlanOp) -> PlanId {
    let n = plan.node(like).cloned().unwrap();
    plan.add_named_node(dialect, op, n.output_schema, n.output_names)
}

type InnerDelimInfo = (u32, Vec<usize>, Vec<(usize, ScalarValue)>);

fn add_join_node(
    plan: &mut PlanArena,
    dialect: EvalDialect,
    left: PlanId,
    right: PlanId,
    spec: JoinSpec,
    inner_delim: Option<InnerDelimInfo>,
) -> PlanId {
    let (ln, rn) = (
        plan.node(left).cloned().unwrap(),
        plan.node(right).cloned().unwrap(),
    );
    let (js, jn) = PlanArena::join_output_meta(
        spec.kind,
        &ln.output_schema,
        &ln.output_names,
        &rn.output_schema,
        &rn.output_names,
    );
    let op = match inner_delim {
        Some((delim_id, delim_cols, agg_null_defaults)) => PlanOp::DelimJoin {
            left,
            right,
            spec,
            delim_id,
            delim_cols,
            agg_null_defaults,
        },
        None => PlanOp::HashJoin { left, right, spec },
    };
    plan.add_named_node(dialect, op, js, jn)
}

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
    let res_h = spec
        .residual
        .as_ref()
        .is_some_and(|(ra, rid)| expr_has_outer_col(ra, *rid));

    if inner_delim.is_none() && spec.kind == JoinKind::Inner && rh && !lh && !res_h {
        let (nr, rd) = push_delim_get(plan, right, ds)?;
        let hj = add_join_node(plan, dialect, left, nr, spec, None);
        return Ok((hj, rd.into_iter().map(|c| old_ll + c).collect()));
    }
    if inner_delim.is_none() && spec.kind == JoinKind::Right {
        let (nr, rd) = push_delim_get(plan, right, ds)?;
        let (nl, left_shift) = if lh || res_h {
            let (nl, ld) = push_delim_get(plan, left, ds)?;
            append_delim_keys(&mut spec, &ld, &rd);
            (nl, k)
        } else {
            (left, 0)
        };
        let r_delim: Vec<usize> = rd.iter().map(|&c| old_ll + left_shift + c).collect();
        remap_join_residual(&mut spec, old_ll, left_shift, ds.cols, &r_delim);
        let jid = add_join_node(plan, dialect, nl, nr, spec, None);
        if left_shift == 0 {
            return Ok((jid, r_delim));
        }
        let proj = col_exprs(plan, (0..old_ll).chain((0..old_rl).map(|c| old_ll + k + c)));
        let delim = col_exprs(plan, r_delim);
        return Ok(ds.project(plan, jid, proj, delim, meta, dialect));
    }

    let (nl, ld) = push_delim_get(plan, left, ds)?;
    let (nr, rd_opt) = if rh || spec.kind == JoinKind::Full {
        let (nr, rd) = push_delim_get(plan, right, ds)?;
        append_delim_keys(&mut spec, &ld, &rd);
        (nr, Some(rd))
    } else {
        (right, None)
    };
    remap_join_residual(&mut spec, old_ll, k, ds.cols, &ld);
    let kind = spec.kind;
    let shifted_inner = inner_delim.map(|(id, cols, defs)| {
        let sd = defs
            .into_iter()
            .map(|(ci, v)| (if ci >= old_ll { ci + k } else { ci }, v))
            .collect();
        (id, cols, sd)
    });
    let jid = add_join_node(plan, dialect, nl, nr, spec, shifted_inner);
    if matches!(kind, JoinKind::Semi | JoinKind::Anti) {
        return Ok((jid, ld));
    }
    if kind == JoinKind::Mark {
        let proj = col_exprs(plan, (0..old_ll).chain(core::iter::once(old_ll + k)));
        let delim = col_exprs(plan, ld);
        return Ok(ds.project(plan, jid, proj, delim, meta, dialect));
    }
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
    if offset == 0 && limit.is_none_or(|l| i64::try_from(l).is_err()) {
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
    let pred = if i64::try_from(offset).ok().is_none_or(|o| o == i64::MAX) || limit == Some(0) {
        plan.exprs_mut().lit_expr(ScalarValue::Bool(false))
    } else {
        let mut p = if offset > 0 {
            let off_i64 = i64::try_from(offset).expect("checked offset < i64::MAX");
            let off_lit = plan.exprs_mut().lit_expr(ScalarValue::Int64(off_i64));
            Some(plan.exprs_mut().binary(BinaryOp::Gt, rn_expr, off_lit))
        } else {
            None
        };
        if let Some(lim) = limit
            && let Some(hi) = offset.checked_add(lim).and_then(|v| i64::try_from(v).ok())
        {
            let hi_lit = plan.exprs_mut().lit_expr(ScalarValue::Int64(hi));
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
        PlanOp::Filter { input, .. }
        | PlanOp::Distinct { input, .. }
        | PlanOp::Sort { input, .. } => {
            let (ni, dc) = push_delim_get(plan, input, ds)?;
            let op = match node.op {
                PlanOp::Filter { predicate, .. } => PlanOp::Filter {
                    input: ni,
                    predicate: replace_outer_cols(plan.exprs_mut(), predicate, ds.cols, &dc),
                },
                PlanOp::Distinct { mut on_cols, .. } => {
                    if !on_cols.is_empty() {
                        on_cols.extend_from_slice(&dc);
                    }
                    PlanOp::Distinct { input: ni, on_cols }
                }
                PlanOp::Sort { keys, .. } => PlanOp::Sort { input: ni, keys },
                _ => unreachable!(),
            };
            Ok((add_like(plan, ni, dialect, op), dc))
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
            if !rows
                .iter()
                .any(|r| r.iter().any(|&e| expr_has_outer_col(plan.exprs(), e)))
            {
                return Ok(cross_with_delim(plan, node_id, dialect, ds));
            }
            let dget = ds.add_get(plan, dialect);
            let (mut s, mut nm) = meta;
            let orig_len = s.len();
            ds.extend_meta(&mut s, &mut nm);
            let dc: Vec<usize> = (orig_len..orig_len + k).collect();
            if rows.is_empty() {
                return Ok((
                    plan.add_named_node(dialect, PlanOp::Values { rows: Vec::new() }, s, nm),
                    dc,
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
                    Some(left) => plan.add_named_node(
                        dialect,
                        PlanOp::SetOp {
                            kind: SetOpKind::Union,
                            left,
                            right: pid,
                            all: true,
                        },
                        s.clone(),
                        nm.clone(),
                    ),
                });
            }
            Ok((acc.unwrap(), dc))
        }
        PlanOp::HashAggregate { input, mut spec } => {
            // Lemma 4.2 Deliminator: append delim keys to GROUP BY, then project `[groups, aggs, delim]`.
            let (ni, in_dc) = push_delim_get(plan, input, ds)?;
            let (og, oa) = (spec.group_by.len(), spec.aggs.len());
            let has_empty_gset = spec.grouping_sets.iter().any(Vec::is_empty);
            let needs_empty_guard = (og == 0 && spec.grouping_sets.is_empty()) || has_empty_gset;
            let orig_aggs = spec.aggs.clone();
            spec.group_by.extend_from_slice(&in_dc);
            for set in &mut spec.grouping_sets {
                set.extend_from_slice(&in_dc);
            }
            let mut agg_s = meta.0[..og].to_vec();
            agg_s.extend(ds.types.iter().cloned());
            agg_s.extend(meta.0[og..].iter().cloned());
            let mut agg_nm = meta.1.get(..og).unwrap_or(&[]).to_vec();
            agg_nm.extend(ds.names());
            agg_nm.extend(meta.1.get(og..).unwrap_or(&[]).iter().cloned());
            let aid = plan.add_named_node(
                dialect,
                PlanOp::HashAggregate { input: ni, spec },
                agg_s,
                agg_nm,
            );
            if needs_empty_guard {
                // Ungrouped correlated aggregate or grouping sets containing `()` must emit
                // 1 grand-total row per DelimGet key (with COUNT -> 0, GROUPING -> all-1s)
                // BEFORE any post-agg Project / HAVING runs.
                let dget = ds.add_get(plan, dialect);
                let lkeys: Vec<usize> = (0..k).collect();
                let rkeys: Vec<usize> = (og..og + k).collect();
                let lspec = JoinSpec::new(JoinKind::Left, lkeys, rkeys)
                    .with_null_eq(vec![true; k])
                    .with_dialect(dialect);
                let lj = add_join_node(plan, dialect, dget, aid, lspec, None);
                let mut proj = col_exprs(plan, k..k + og);
                for (a, op) in orig_aggs.iter().enumerate() {
                    let col = plan.exprs_mut().col(ColId((2 * k + og + a) as u32));
                    let def_val = match op {
                        AggOp::CountStar
                        | AggOp::Count(_)
                        | AggOp::CountDistinct(_)
                        | AggOp::ApproxCountDistinct(_) => Some(0i64),
                        AggOp::Grouping(mask) => {
                            let n_bits = if *mask == 0 {
                                og
                            } else {
                                (0..og.min(64)).filter(|&i| ((*mask >> i) & 1) != 0).count()
                            };
                            Some(if n_bits == 0 {
                                0
                            } else {
                                (1i64 << n_bits.min(63)) - 1
                            })
                        }
                        AggOp::GroupingOrdered { len, .. } => {
                            let n_bits = usize::from(*len).min(63);
                            Some(if n_bits == 0 { 0 } else { (1i64 << n_bits) - 1 })
                        }
                        _ => None,
                    };
                    proj.push(match def_val {
                        Some(v) => {
                            let lit = plan.exprs_mut().lit_expr(ScalarValue::Int64(v));
                            plan.exprs_mut().call(BuiltinId::Coalesce, &[col, lit])
                        }
                        None => col,
                    });
                }
                let delim = col_exprs(plan, 0..k);
                return Ok(ds.project(plan, lj, proj, delim, meta, dialect));
            }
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
            wn.extend(meta.1.get(orig_in_len..).unwrap_or(&[]).iter().cloned());
            let wid = plan.add_named_node(dialect, PlanOp::Window { input: ni, spec }, ws, wn);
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
            delim_id,
            delim_cols,
            agg_null_defaults,
        } => push_delim_through_join(
            plan,
            meta,
            dialect,
            left,
            right,
            spec,
            Some((delim_id, delim_cols, agg_null_defaults)),
            ds,
        ),
        PlanOp::SetOp {
            kind,
            left,
            right,
            all,
        } => {
            let (nl, dc) = push_delim_get(plan, left, ds)?;
            let (nr, _) = push_delim_get(plan, right, ds)?;
            Ok((
                add_like(
                    plan,
                    nl,
                    dialect,
                    PlanOp::SetOp {
                        kind,
                        left: nl,
                        right: nr,
                        all,
                    },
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
    let mut proj = col_exprs(plan, 0..n);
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
    fn rec(arena: &ExprArena, id: ExprId, out: &mut Vec<(ExprId, SubqueryExpr)>) {
        if let Some(ExprNode::Subquery(idx)) = arena.node(id) {
            if let Some(sub) = arena.subquery(idx) {
                out.push((id, sub.clone()));
            }
            return;
        }
        arena.for_each_child(id, |c| rec(arena, c, out));
    }
    let mut out = Vec::new();
    rec(arena, id, &mut out);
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

fn plan_has_outer_col(plan: &PlanArena, id: PlanId) -> bool {
    let Some(node) = plan.node(id) else {
        return false;
    };
    if node
        .op
        .try_visit_exprs(plan.exprs(), &mut |a, e, _| {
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

fn rewrite_plan_exprs(
    plan: &mut PlanArena,
    id: PlanId,
    f: &mut impl FnMut(&mut ExprArena, ExprId) -> ExprId,
) -> PlanId {
    let Some(node) = plan.node(id).cloned() else {
        return id;
    };
    let mut new_op = node
        .op
        .try_map_children::<()>(&mut |c| Ok(rewrite_plan_exprs(plan, c, f)))
        .unwrap();
    new_op.rewrite_exprs(plan.exprs_mut(), f);
    if let Some(n) = plan.node_mut(id) {
        n.op = new_op;
    }
    id
}

fn decrement_plan_outer_depth(plan: &mut PlanArena, id: PlanId) -> PlanId {
    if !plan_has_outer_col(plan, id) {
        return id;
    }
    rewrite_plan_exprs(plan, id, &mut |a, e| {
        a.rewrite_expr(e, &mut |a, _, node| match node {
            ExprNode::OuterCol(d, col) if d > 0 => Some(a.outer_col(d - 1, col)),
            _ => None,
        })
    })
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

fn remap_plan_outer_cols_at(plan: &mut PlanArena, id: PlanId, shift: usize, depth: u32) -> PlanId {
    if shift == 0 {
        return id;
    }
    let mut nested_plans = Vec::new();
    let res = rewrite_plan_exprs(plan, id, &mut |a, e| {
        a.visit_expr(e, &mut |_, n| {
            if let ExprNode::Subquery(idx) = n
                && let Some(sub) = a.subquery(idx)
                && !nested_plans.contains(&sub.plan_id)
            {
                nested_plans.push(sub.plan_id);
            }
        });
        a.rewrite_expr(e, &mut |a, _, n| match n {
            ExprNode::OuterCol(d, ColId(c)) if d == depth && (c as usize) >= shift => {
                Some(a.outer_col(d, ColId((c as usize - shift) as u32)))
            }
            _ => None,
        })
    });
    for np in nested_plans {
        remap_plan_outer_cols_at(plan, np, shift, depth + 1);
    }
    res
}

fn substitute_exprs(arena: &mut ExprArena, id: ExprId, reps: &[(ExprId, ExprId)]) -> ExprId {
    arena.rewrite_expr(id, &mut |_, eid, _| {
        reps.iter()
            .find(|&&(from, _)| from == eid)
            .map(|&(_, to)| to)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AggregateSpec, ScanSourceId};

    fn build_correlated_agg_plan(wrap: impl FnOnce(&mut PlanArena, PlanId) -> PlanId) -> PlanArena {
        let mut plan = PlanArena::new();
        let outer = plan.add_named_node(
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
        let inner_scan = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("s")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64],
            vec![String::from("a")],
        );
        let eq = {
            let e = plan.exprs_mut();
            let l = e.col(ColId(0));
            let r = e.outer_col(0, ColId(0));
            e.binary(BinaryOp::Eq, l, r)
        };
        let flt = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Filter {
                input: inner_scan,
                predicate: eq,
            },
            vec![LogicalType::Int64],
            vec![String::from("a")],
        );
        let agg = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::HashAggregate {
                input: flt,
                spec: AggregateSpec::new(Vec::new(), vec![AggOp::CountStar]),
            },
            vec![LogicalType::Int64],
            vec![String::from("cnt")],
        );
        let wrapped = wrap(&mut plan, agg);
        let dep = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::DependentJoin {
                left: outer,
                right: wrapped,
                kind: JoinKind::Single,
                correlated_cols: vec![0],
                residual: None,
                agg_null_defaults: vec![(0, ScalarValue::Int64(0))],
            },
            vec![LogicalType::Int64, LogicalType::Int64],
            vec![String::from("a"), String::from("sub")],
        );
        plan.set_root(dep);
        plan
    }

    fn delim_join_null_defaults(plan: &PlanArena) -> Vec<&[(usize, ScalarValue)]> {
        (0..plan.len())
            .filter_map(|i| plan.node(PlanId(i as u32)))
            .filter_map(|n| match &n.op {
                PlanOp::DelimJoin {
                    agg_null_defaults, ..
                } => Some(agg_null_defaults.as_slice()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn propagate_null_values_disabled_for_window_and_distinct_wrappers() {
        // 1. Plain correlated scalar aggregate (no wrapper) propagates `agg_null_defaults`.
        let mut plain = build_correlated_agg_plan(|_, agg| agg);
        decorrelate_plan(&mut plain).unwrap();
        assert_eq!(
            delim_join_null_defaults(&plain),
            vec![&[(1, ScalarValue::Int64(0))][..]]
        );

        // 2. Window-wrapped correlated scalar aggregate (DuckDB #27734) must NOT propagate
        //    `agg_null_defaults` onto the outer `DelimJoin`, so 0-row wrappers stay `NULL`.
        let mut win_plan = build_correlated_agg_plan(|p, agg| {
            let having_false = p.exprs_mut().lit_expr(ScalarValue::Bool(false));
            let h = p.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Filter {
                    input: agg,
                    predicate: having_false,
                },
                vec![LogicalType::Int64],
                vec![String::from("cnt")],
            );
            let win = p.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Window {
                    input: h,
                    spec: WindowSpec::new(
                        Vec::new(),
                        Vec::new(),
                        WindowFrame::default(),
                        vec![WindowOp::Sum(0)],
                    ),
                },
                vec![LogicalType::Int64, LogicalType::Int64],
                vec![String::from("cnt"), String::from("w")],
            );
            let w_col = p.exprs_mut().col(ColId(1));
            p.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Project {
                    input: win,
                    exprs: vec![w_col],
                },
                vec![LogicalType::Int64],
                vec![String::from("w")],
            )
        });
        decorrelate_plan(&mut win_plan).unwrap();
        assert_eq!(delim_join_null_defaults(&win_plan), vec![&[][..]]);

        // 3. Direct Window wrapper without Filter also disables outer `propagate_null_values`.
        let mut direct_win = build_correlated_agg_plan(|p, agg| {
            let win = p.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Window {
                    input: agg,
                    spec: WindowSpec::new(
                        Vec::new(),
                        Vec::new(),
                        WindowFrame::default(),
                        vec![WindowOp::RowNumber],
                    ),
                },
                vec![LogicalType::Int64, LogicalType::Int64],
                vec![String::from("cnt"), String::from("rn")],
            );
            let rn_col = p.exprs_mut().col(ColId(1));
            p.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Project {
                    input: win,
                    exprs: vec![rn_col],
                },
                vec![LogicalType::Int64],
                vec![String::from("rn")],
            )
        });
        decorrelate_plan(&mut direct_win).unwrap();
        assert_eq!(delim_join_null_defaults(&direct_win), vec![&[][..]]);

        // 4. DISTINCT-wrapped correlated scalar aggregate (DuckDB #27734) must NOT propagate
        //    `agg_null_defaults` onto the outer `DelimJoin`.
        let mut distinct_plan = build_correlated_agg_plan(|p, agg| {
            p.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Distinct {
                    input: agg,
                    on_cols: Vec::new(),
                },
                vec![LogicalType::Int64],
                vec![String::from("cnt")],
            )
        });
        decorrelate_plan(&mut distinct_plan).unwrap();
        assert_eq!(delim_join_null_defaults(&distinct_plan), vec![&[][..]]);
    }
}
