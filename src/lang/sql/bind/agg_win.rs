//! Aggregation, `GROUPING SETS` / `ROLLUP` / `CUBE`, window lowering, and post-aggregate stages.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    AggOp, AggregateSpec, BinaryOp, ColId, ExprId, ExprNode, FrameBound, FrameKind, NullTreatment,
    PlanArena, PlanId, PlanOp, SortKey, UnaryOp, WindowFrame, WindowOp, WindowSpec,
};
use crate::model::columnar::{LogicalType, ScalarValue};

use super::super::SqlError;
use super::super::ast::*;
use super::expr::{
    canonical_expr_key, expand_select_aliases, ident_expr, infer_expr_name, map_sql_expr,
    materialize_col, visit_sql_expr, write_expr_key, write_window_key,
};
use super::{AliasedExpr, Binder, BoundCol, Scope, sem};

pub(super) fn is_agg_name(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "count"
            | "sum"
            | "avg"
            | "mean"
            | "min"
            | "max"
            | "approx_count_distinct"
            | "approx_distinct"
            | "approx_quantile"
            | "approx_percentile"
            | "approx_quantile_rel"
            | "grouping"
    )
}

pub(super) fn bind_standard_agg_op(
    lname: &str,
    col: usize,
    distinct: bool,
    arg_ty: &LogicalType,
) -> Option<(AggOp, LogicalType)> {
    let sum_ty = sum_output_type(arg_ty);
    Some(match (lname, distinct) {
        ("count", false) => (AggOp::Count(col), LogicalType::Int64),
        ("count", true) => (AggOp::CountDistinct(col), LogicalType::Int64),
        ("sum", false) => (AggOp::Sum(col), sum_ty),
        ("sum", true) => (AggOp::SumDistinct(col), sum_ty),
        ("avg" | "mean", false) => (AggOp::Avg(col), LogicalType::Float64),
        ("avg" | "mean", true) => (AggOp::AvgDistinct(col), LogicalType::Float64),
        ("min", _) => (AggOp::Min(col), arg_ty.clone()),
        ("max", _) => (AggOp::Max(col), arg_ty.clone()),
        _ => return None,
    })
}

fn sum_output_type(arg_ty: &LogicalType) -> LogicalType {
    match arg_ty.unwrap_dict() {
        LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64 => LogicalType::Decimal {
            precision: 38,
            scale: 0,
        },
        LogicalType::Decimal { scale, .. } => LogicalType::Decimal {
            precision: 38,
            scale: *scale,
        },
        _ => LogicalType::Float64,
    }
}

pub(super) fn expr_contains_agg(expr: &SqlExpr) -> bool {
    let mut found = false;
    visit_sql_expr(expr, &mut |e| {
        if found {
            return false;
        }
        if let ExprKind::Call {
            name, over: None, ..
        } = &e.kind
            && is_agg_name(name)
        {
            found = true;
            return false;
        }
        true
    });
    found
}

#[derive(Clone)]
struct AggCallInfo {
    name: String,
    args: Vec<SqlExpr>,
    star: bool,
    distinct: bool,
    filter: Option<SqlExpr>,
    sig_key: String,
    offset: usize,
}

fn agg_sig_key(
    name: &str,
    star: bool,
    distinct: bool,
    args: &[SqlExpr],
    filter: Option<&SqlExpr>,
) -> String {
    let mut s = alloc::format!("_agg_{}", name.to_ascii_lowercase());
    if distinct {
        s.push_str("_dist");
    }
    if star {
        s.push_str("_star");
    } else {
        for a in args {
            s.push('_');
            write_expr_key(a, &mut s);
        }
    }
    if let Some(f) = filter {
        s.push_str("_flt_");
        write_expr_key(f, &mut s);
    }
    s
}

fn collect_agg_calls(expr: &SqlExpr, out: &mut Vec<AggCallInfo>) {
    visit_sql_expr(expr, &mut |e| {
        if let ExprKind::Call {
            name,
            args,
            star,
            distinct,
            filter,
            over: None,
            ..
        } = &e.kind
            && is_agg_name(name)
        {
            let sig = agg_sig_key(name, *star, *distinct, args, filter.as_deref());
            if !out.iter().any(|c| c.sig_key == sig) {
                out.push(AggCallInfo {
                    name: name.clone(),
                    args: args.clone(),
                    star: *star,
                    distinct: *distinct,
                    filter: filter.as_deref().cloned(),
                    sig_key: sig,
                    offset: e.offset,
                });
            }
            return false;
        }
        true
    });
}

#[derive(Clone)]
struct WinCallInfo {
    name: String,
    args: Vec<SqlExpr>,
    star: bool,
    null_treatment: NullTreatment,
    over: WindowClause,
    sig_key: String,
    offset: usize,
}

fn win_sig_key(
    name: &str,
    star: bool,
    args: &[SqlExpr],
    null_treatment: NullTreatment,
    over: &WindowClause,
) -> String {
    let mut s = alloc::format!("_w_{}_{null_treatment:?}", name.to_ascii_lowercase());
    if star {
        s.push_str("_star");
    } else {
        for a in args {
            s.push('_');
            write_expr_key(a, &mut s);
        }
    }
    s.push('_');
    write_window_key(over, &mut s);
    s
}

fn collect_win_calls(
    expr: &SqlExpr,
    named: &[NamedWindow],
    out: &mut Vec<WinCallInfo>,
) -> Result<(), SqlError> {
    let mut err: Option<SqlError> = None;
    visit_sql_expr(expr, &mut |e| {
        if err.is_some() {
            return false;
        }
        if let ExprKind::Call {
            name,
            args,
            star,
            distinct,
            null_treatment,
            filter,
            over: Some(ov),
        } = &e.kind
        {
            if *distinct {
                err = Some(sem(
                    e.offset,
                    "DISTINCT is not supported in window functions",
                ));
                return false;
            }
            if filter.is_some() {
                err = Some(sem(
                    e.offset,
                    "FILTER clause is not supported on window functions",
                ));
                return false;
            }
            let resolved = match resolve_window_clause(ov, named, e.offset) {
                Ok(c) => c,
                Err(er) => {
                    err = Some(er);
                    return false;
                }
            };
            let sig = win_sig_key(name, *star, args, *null_treatment, &resolved);
            if !out.iter().any(|w| w.sig_key == sig) {
                out.push(WinCallInfo {
                    name: name.clone(),
                    args: args.clone(),
                    star: *star,
                    null_treatment: *null_treatment,
                    over: resolved,
                    sig_key: sig,
                    offset: e.offset,
                });
            }
            return false;
        }
        true
    });
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn rewrite_win_expr(
    expr: &SqlExpr,
    named: &[NamedWindow],
    win_map: &[(String, String)],
) -> SqlExpr {
    map_sql_expr(expr, &mut |e| {
        if let ExprKind::Call {
            name,
            args,
            star,
            null_treatment,
            over: Some(ov),
            ..
        } = &e.kind
            && let Ok(resolved) = resolve_window_clause(ov, named, e.offset)
        {
            let sig = win_sig_key(name, *star, args, *null_treatment, &resolved);
            if let Some((_, col_name)) = win_map.iter().find(|(k, _)| k == &sig) {
                return Some(ident_expr(col_name, e.offset));
            }
        }
        None
    })
}

fn resolve_window_clause(
    clause: &WindowClause,
    named: &[NamedWindow],
    offset: usize,
) -> Result<WindowClause, SqlError> {
    let Some(base_name) = &clause.base_name else {
        return Ok(clause.clone());
    };
    let base = named
        .iter()
        .find(|w| w.name.eq_ignore_ascii_case(base_name))
        .ok_or_else(|| {
            sem(
                offset,
                alloc::format!("named window '{base_name}' not found"),
            )
        })?;
    let mut merged = base.spec.clone();
    if !clause.partition_by.is_empty() {
        merged.partition_by = clause.partition_by.clone();
    }
    if !clause.order_by.is_empty() {
        merged.order_by = clause.order_by.clone();
    }
    if clause.frame.is_some() {
        merged.frame = clause.frame;
    }
    Ok(merged)
}

const MAX_GROUPING_SETS: usize = 4096;

fn cross_grouping_sets(
    existing: &[Vec<usize>],
    added: &[Vec<usize>],
) -> Result<Vec<Vec<usize>>, SqlError> {
    if existing.is_empty() {
        if added.len() > MAX_GROUPING_SETS {
            return Err(sem(
                0,
                "GROUPING SETS / CUBE / ROLLUP exceeds maximum of 4096 grouping sets",
            ));
        }
        return Ok(added.to_vec());
    }
    let total = existing
        .len()
        .checked_mul(added.len())
        .filter(|&n| n <= MAX_GROUPING_SETS)
        .ok_or_else(|| {
            sem(
                0,
                "GROUPING SETS / CUBE / ROLLUP exceeds maximum of 4096 grouping sets",
            )
        })?;
    let mut out = Vec::with_capacity(total);
    for a in existing {
        for b in added {
            let mut m = a.clone();
            for &x in b {
                if !m.contains(&x) {
                    m.push(x);
                }
            }
            out.push(m);
        }
    }
    Ok(out)
}

fn extract_const_f64(e: &SqlExpr) -> Option<f64> {
    match &e.kind {
        ExprKind::Lit(ScalarValue::Float64(f)) => Some(*f),
        ExprKind::Lit(ScalarValue::Int64(i)) => Some(*i as f64),
        ExprKind::Lit(ScalarValue::Int32(i)) => Some(f64::from(*i)),
        _ => None,
    }
}

fn extract_const_i64(e: &SqlExpr) -> Option<i64> {
    match &e.kind {
        ExprKind::Lit(ScalarValue::Int64(i)) => Some(*i),
        ExprKind::Lit(ScalarValue::Int32(i)) => Some(i64::from(*i)),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            arg,
        } => extract_const_i64(arg)?.checked_neg(),
        _ => None,
    }
}

fn extract_const_scalar(e: &SqlExpr) -> Option<ScalarValue> {
    match &e.kind {
        ExprKind::Lit(v) => Some(v.clone()),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            arg,
        } => match extract_const_scalar(arg)? {
            ScalarValue::Int32(n) => Some(ScalarValue::Int32(n.wrapping_neg())),
            ScalarValue::Int64(n) => Some(ScalarValue::Int64(n.wrapping_neg())),
            ScalarValue::Int128(n) => Some(ScalarValue::Int128(n.wrapping_neg())),
            ScalarValue::Float64(f) => Some(ScalarValue::Float64(-f)),
            ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            } => Some(ScalarValue::Decimal128 {
                value: value.wrapping_neg(),
                precision,
                scale,
            }),
            _ => None,
        },
        _ => None,
    }
}

impl<'a> Binder<'a> {
    #[allow(clippy::type_complexity)]
    pub(super) fn bind_aggregation(
        &mut self,
        input: PlanId,
        in_scope: &Scope,
        sel: &SelectStmt,
        items: &[AliasedExpr],
    ) -> Result<
        (
            PlanId,
            Scope,
            Vec<AliasedExpr>,
            Option<SqlExpr>,
            Vec<OrderByItem>,
            Option<SqlExpr>,
        ),
        SqlError,
    > {
        // `(expr, post_scope_col_name, canonical_ast_key, optional_in_scope_col_idx)`
        let mut group_exprs: Vec<(SqlExpr, String, String, Option<usize>)> = Vec::new();
        let mut gsets: Vec<Vec<usize>> = Vec::new();
        let mut plain_prefix: Vec<usize> = Vec::new();
        let resolve_in_col = |e: &SqlExpr| -> Option<usize> {
            match &e.kind {
                ExprKind::Ident { name, quoted } => in_scope
                    .find_col(None, name, *quoted, e.offset)
                    .ok()
                    .flatten(),
                ExprKind::CompoundIdent(parts) if parts.len() == 2 => in_scope
                    .find_col(Some(&parts[0].0), &parts[1].0, parts[1].1, e.offset)
                    .ok()
                    .flatten(),
                _ => None,
            }
        };
        let add_ge =
            |e: &SqlExpr, ge: &mut Vec<(SqlExpr, String, String, Option<usize>)>| -> usize {
                let resolved = if let ExprKind::Lit(ScalarValue::Int64(ord)) = e.kind
                    && let Ok(ord_u) = usize::try_from(ord)
                    && (1..=items.len()).contains(&ord_u)
                {
                    &items[ord_u - 1].0
                } else {
                    e
                };
                let ckey = canonical_expr_key(resolved);
                let col_idx = resolve_in_col(resolved);
                if let Some(pos) = ge
                    .iter()
                    .position(|(_, _, ck, ci)| ck == &ckey || (col_idx.is_some() && *ci == col_idx))
                {
                    return pos;
                }
                let base = infer_expr_name(resolved);
                let gname = if ge.iter().any(|(_, n, _, _)| n.eq_ignore_ascii_case(&base)) {
                    alloc::format!("_grp_{}", ge.len())
                } else {
                    base
                };
                ge.push((resolved.clone(), gname, ckey, col_idx));
                ge.len() - 1
            };

        match &sel.group_by {
            GroupByClause::None => {}
            GroupByClause::All => {
                for (e, _) in items {
                    if !expr_contains_agg(e) {
                        let _ = add_ge(e, &mut group_exprs);
                    }
                }
            }
            GroupByClause::Items(gitems) => {
                fn push_sets(
                    gsets: &mut Vec<Vec<usize>>,
                    plain_prefix: &mut Vec<usize>,
                    added: &[Vec<usize>],
                ) -> Result<(), SqlError> {
                    if gsets.is_empty() && !plain_prefix.is_empty() {
                        gsets.push(core::mem::take(plain_prefix));
                    }
                    *gsets = cross_grouping_sets(gsets, added)?;
                    Ok(())
                }
                for gi in gitems {
                    match gi {
                        GroupByItem::Expr(e) => {
                            let idx = add_ge(e, &mut group_exprs);
                            if gsets.is_empty() {
                                if !plain_prefix.contains(&idx) {
                                    plain_prefix.push(idx);
                                }
                            } else {
                                for s in &mut gsets {
                                    if !s.contains(&idx) {
                                        s.push(idx);
                                    }
                                }
                            }
                        }
                        GroupByItem::Rollup(list) | GroupByItem::Cube(list) => {
                            let is_cube = matches!(gi, GroupByItem::Cube(_));
                            let idxs: Vec<usize> =
                                list.iter().map(|e| add_ge(e, &mut group_exprs)).collect();
                            if is_cube && idxs.len() > 12 {
                                return Err(sem(
                                    0,
                                    "CUBE exceeds maximum of 4096 grouping sets (at most 12 columns)",
                                ));
                            }
                            if !is_cube && idxs.len() >= MAX_GROUPING_SETS {
                                return Err(sem(0, "ROLLUP exceeds maximum of 4096 grouping sets"));
                            }
                            let sets = if is_cube {
                                AggregateSpec::cube(idxs, Vec::new()).grouping_sets
                            } else {
                                AggregateSpec::rollup(idxs, Vec::new()).grouping_sets
                            };
                            push_sets(&mut gsets, &mut plain_prefix, &sets)?;
                        }
                        GroupByItem::GroupingSets(sets) => {
                            let mapped: Vec<Vec<usize>> = sets
                                .iter()
                                .map(|s| s.iter().map(|e| add_ge(e, &mut group_exprs)).collect())
                                .collect();
                            push_sets(&mut gsets, &mut plain_prefix, &mapped)?;
                        }
                    }
                }
            }
        }

        let is_in_or_group = |name: &str| {
            in_scope
                .find_col(None, name, false, 0)
                .ok()
                .flatten()
                .is_some()
                || group_exprs
                    .iter()
                    .any(|(_, gn, _, _)| gn.eq_ignore_ascii_case(name))
        };
        // Resolve SELECT aliases inside HAVING and QUALIFY before collecting aggregates.
        let having_resolved = sel
            .having
            .as_ref()
            .map(|h| expand_select_aliases(h, items, &is_in_or_group));
        let qualify_resolved = sel
            .qualify
            .as_ref()
            .map(|q| expand_select_aliases(q, items, &is_in_or_group));

        let mut agg_calls = Vec::new();
        for (e, _) in items {
            collect_agg_calls(e, &mut agg_calls);
        }
        if let Some(h) = &having_resolved {
            collect_agg_calls(h, &mut agg_calls);
        }
        if let Some(q) = &qualify_resolved {
            collect_agg_calls(q, &mut agg_calls);
        }
        for oi in &sel.order_by {
            collect_agg_calls(&oi.expr, &mut agg_calls);
        }

        let (mut pre_exprs, mut pre_cols, mut post_cols, mut gb_cols) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::with_capacity(group_exprs.len()),
        );
        for (ge, gname, _, col_idx) in &group_exprs {
            let (eid, ty) = self.bind_expr(ge, in_scope)?;
            gb_cols.push(pre_exprs.len());
            pre_exprs.push(eid);
            pre_cols.push(BoundCol::bare(gname.clone(), ty.clone()));
            let mut pc = BoundCol::bare(gname.clone(), ty);
            if let Some(sc) = col_idx.and_then(|ci| in_scope.cols.get(ci))
                && gname.eq_ignore_ascii_case(&sc.name)
            {
                pc.table = sc.table.clone();
                pc.extra_tables = sc.extra_tables.clone();
            }
            post_cols.push(pc);
        }

        let mut agg_ops = Vec::with_capacity(agg_calls.len());
        let mut agg_sigs = Vec::with_capacity(agg_calls.len());
        for (ai, call) in agg_calls.iter().enumerate() {
            let lname = call.name.to_ascii_lowercase();
            let (op, out_ty) = if lname == "grouping" {
                let mut mask = 0u64;
                let mut ordered = Vec::with_capacity(call.args.len());
                for arg in &call.args {
                    let ak = canonical_expr_key(arg);
                    let ac = resolve_in_col(arg);
                    if let Some(gpos) = group_exprs
                        .iter()
                        .position(|(_, _, ck, ci)| ck == &ak || (ac.is_some() && *ci == ac))
                    {
                        if gpos < 64 {
                            mask |= 1u64 << gpos;
                        }
                        ordered.push(gpos);
                    }
                }
                let agg_op = if !ordered.is_empty()
                    && ordered.len() <= 22
                    && ordered.iter().all(|&p| p <= usize::from(u8::MAX))
                {
                    let mut args = [0u8; 22];
                    for (i, &p) in ordered.iter().enumerate() {
                        args[i] = p as u8;
                    }
                    AggOp::GroupingOrdered {
                        args,
                        len: ordered.len() as u8,
                    }
                } else {
                    AggOp::Grouping(mask)
                };
                (agg_op, LogicalType::Int64)
            } else if lname == "count" && call.star && call.filter.is_none() && !call.distinct {
                (AggOp::CountStar, LogicalType::Int64)
            } else {
                let (arg_eid, arg_ty) = if call.star {
                    (
                        self.plan.exprs_mut().lit_expr(ScalarValue::Int64(1)),
                        LogicalType::Int64,
                    )
                } else {
                    let first = call.args.first().ok_or_else(|| {
                        sem(
                            call.offset,
                            alloc::format!("aggregate '{lname}' requires an argument"),
                        )
                    })?;
                    self.bind_expr(first, in_scope)?
                };
                let eff = if let Some(flt) = &call.filter {
                    let (f_id, _) = self.bind_expr(flt, in_scope)?;
                    self.plan.exprs_mut().case_expr(&[(f_id, arg_eid)], None)
                } else {
                    arg_eid
                };
                let pi = pre_exprs.len();
                pre_exprs.push(eff);
                pre_cols.push(BoundCol::bare(
                    alloc::format!("_agg_in_{ai}"),
                    arg_ty.clone(),
                ));
                if let Some(res) = bind_standard_agg_op(&lname, pi, call.distinct, &arg_ty) {
                    res
                } else {
                    match (lname.as_str(), call.distinct) {
                        ("approx_count_distinct" | "approx_distinct", _) => {
                            (AggOp::ApproxCountDistinct(pi), LogicalType::Int64)
                        }
                        ("approx_quantile" | "approx_percentile", false) => {
                            let q =
                                call.args
                                    .get(1)
                                    .and_then(extract_const_f64)
                                    .ok_or_else(|| {
                                        sem(
                                            call.offset,
                                            "APPROX_QUANTILE requires a numeric quantile in [0, 1]",
                                        )
                                    })?;
                            (AggOp::ApproxQuantile { col: pi, q }, LogicalType::Float64)
                        }
                        ("approx_quantile_rel", false) => (
                            AggOp::ApproxQuantileRel {
                                col: pi,
                                q: call.args.get(1).and_then(extract_const_f64).unwrap_or(0.5),
                                alpha: call.args.get(2).and_then(extract_const_f64).unwrap_or(0.01),
                            },
                            LogicalType::Float64,
                        ),
                        (_, true) => {
                            return Err(sem(
                                call.offset,
                                alloc::format!(
                                    "DISTINCT is not supported for aggregate '{}'",
                                    call.name
                                ),
                            ));
                        }
                        _ => {
                            return Err(sem(
                                call.offset,
                                alloc::format!("unsupported aggregate '{}'", call.name),
                            ));
                        }
                    }
                }
            };
            agg_sigs.push(call.sig_key.clone());
            post_cols.push(BoundCol::bare(call.sig_key.clone(), out_ty));
            agg_ops.push(op);
        }

        let pre_id = if pre_exprs.is_empty() {
            input
        } else {
            self.add(
                PlanOp::Project {
                    input,
                    exprs: pre_exprs,
                },
                &Scope { cols: pre_cols },
            )
        };
        let spec = if gsets.is_empty() {
            AggregateSpec::new(gb_cols, agg_ops)
        } else {
            let mapped = gsets
                .into_iter()
                .map(|s| s.into_iter().map(|i| gb_cols[i]).collect())
                .collect();
            AggregateSpec::with_grouping_sets(gb_cols, agg_ops, mapped)
        };
        let post_scope = Scope { cols: post_cols };
        let agg_id = self.add(
            PlanOp::HashAggregate {
                input: pre_id,
                spec,
            },
            &post_scope,
        );
        let rewrite_post = |expr: &SqlExpr| -> SqlExpr {
            map_sql_expr(expr, &mut |sub| {
                if !expr_contains_agg(sub) {
                    let sk = canonical_expr_key(sub);
                    let sc = resolve_in_col(sub);
                    if let Some((_, gn, _, _)) = group_exprs
                        .iter()
                        .find(|(_, _, ck, ci)| ck == &sk || (sc.is_some() && *ci == sc))
                    {
                        return Some(ident_expr(gn, sub.offset));
                    }
                }
                if let ExprKind::Call {
                    name,
                    args,
                    star,
                    distinct,
                    filter,
                    over: None,
                    ..
                } = &sub.kind
                    && is_agg_name(name)
                {
                    let sig = agg_sig_key(name, *star, *distinct, args, filter.as_deref());
                    if agg_sigs.iter().any(|k| k == &sig) {
                        return Some(ident_expr(&sig, sub.offset));
                    }
                }
                None
            })
        };
        let post_items = items
            .iter()
            .map(|(e, alias)| {
                (
                    rewrite_post(e),
                    alias.clone().or_else(|| Some(infer_expr_name(e))),
                )
            })
            .collect();
        let post_having = having_resolved.as_ref().map(rewrite_post);
        let post_qualify = qualify_resolved.as_ref().map(rewrite_post);
        let post_order = sel
            .order_by
            .iter()
            .map(|oi| OrderByItem {
                expr: rewrite_post(&oi.expr),
                descending: oi.descending,
                nulls_first: oi.nulls_first,
            })
            .collect();
        Ok((
            agg_id,
            post_scope,
            post_items,
            post_having,
            post_order,
            post_qualify,
        ))
    }

    pub(super) fn bind_post_agg_stages(
        &mut self,
        mut cur: PlanId,
        mut scope: Scope,
        sel: &SelectStmt,
        items: &[(SqlExpr, Option<String>)],
        order_by: &[OrderByItem],
        qualify: Option<&SqlExpr>,
    ) -> Result<(PlanId, Scope), SqlError> {
        let qualify_resolved = qualify.map(|q| {
            expand_select_aliases(q, items, &|name| {
                scope
                    .find_col(None, name, false, 0)
                    .ok()
                    .flatten()
                    .is_some()
            })
        });

        let mut win_calls = Vec::new();
        for (e, _) in items {
            collect_win_calls(e, &sel.windows, &mut win_calls)?;
        }
        if let Some(q) = &qualify_resolved {
            collect_win_calls(q, &sel.windows, &mut win_calls)?;
        }
        for oi in order_by {
            collect_win_calls(&oi.expr, &sel.windows, &mut win_calls)?;
        }
        let mut win_map: Vec<(String, String)> = Vec::new();
        for (wi, wc) in win_calls.iter().enumerate() {
            let clause = &wc.over;
            let (mut extra_exprs, mut extra_cols) = (Vec::new(), Vec::new());
            let mut plan_tmp = core::mem::take(&mut self.plan);
            let mut bind_mat = |e: &SqlExpr, p: &mut PlanArena| -> Result<usize, SqlError> {
                let (eid, ty) = self.bind_expr_into(e, &scope, p)?;
                Ok(materialize_col(
                    p,
                    eid,
                    ty,
                    &scope,
                    &mut extra_exprs,
                    &mut extra_cols,
                ))
            };
            let part_cols = clause
                .partition_by
                .iter()
                .map(|pe| bind_mat(pe, &mut plan_tmp))
                .collect::<Result<Vec<_>, _>>()?;
            let order_keys = clause
                .order_by
                .iter()
                .map(|oi| {
                    Ok(SortKey {
                        col: bind_mat(&oi.expr, &mut plan_tmp)?,
                        descending: oi.descending,
                        nulls_first: oi.nulls_first.unwrap_or(oi.descending),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (win_op, win_ty) =
                self.build_window_op(wc, &scope, &mut plan_tmp, &mut extra_exprs, &mut extra_cols)?;
            self.plan = plan_tmp;

            (cur, scope) = self.append_extra_proj(cur, &scope, extra_exprs, extra_cols);
            let frame = match clause.frame {
                Some(f) => WindowFrame::new(f.kind, f.start, f.end).with_exclude(f.exclude),
                None if order_keys.is_empty() => WindowFrame::new(
                    FrameKind::Rows,
                    FrameBound::UnboundedPreceding,
                    FrameBound::UnboundedFollowing,
                ),
                None => WindowFrame::default(),
            };
            let wname = alloc::format!("_win_{wi}");
            scope.cols.push(BoundCol::bare(wname.clone(), win_ty));
            cur = self.add(
                PlanOp::Window {
                    input: cur,
                    spec: WindowSpec::new(part_cols, order_keys, frame, vec![win_op]),
                },
                &scope,
            );
            win_map.push((wc.sig_key.clone(), wname));
        }

        if let Some(q) = &qualify_resolved {
            let (predicate, _) =
                self.bind_expr(&rewrite_win_expr(q, &sel.windows, &win_map), &scope)?;
            cur = self.add(
                PlanOp::Filter {
                    input: cur,
                    predicate,
                },
                &scope,
            );
        }

        let (mut proj_exprs, mut out_cols) = (
            Vec::with_capacity(items.len()),
            Vec::with_capacity(items.len()),
        );
        for (e, alias) in items {
            let (eid, ty) = self.bind_expr(&rewrite_win_expr(e, &sel.windows, &win_map), &scope)?;
            proj_exprs.push(eid);
            let out_name = alias.clone().unwrap_or_else(|| infer_expr_name(e));
            let mut bc = BoundCol::bare(out_name.clone(), ty);
            if let Some(ExprNode::Col(ColId(c))) = self.plan.exprs().node(eid)
                && let Some(sc) = scope.cols.get(c as usize)
                && out_name.eq_ignore_ascii_case(&sc.name)
            {
                bc.table = sc.table.clone();
                bc.extra_tables = sc.extra_tables.clone();
            }
            out_cols.push(bc);
        }
        let visible_count = proj_exprs.len();
        let visible_scope = Scope {
            cols: out_cols.clone(),
        };
        let mut hidden_order_cols: Vec<Option<usize>> = Vec::with_capacity(order_by.len());
        let mut has_hidden = false;
        for oi in order_by {
            if matches!(oi.expr.kind, ExprKind::Lit(ScalarValue::Int64(_)))
                || self.bind_expr_probe(&oi.expr, &visible_scope).is_ok()
            {
                hidden_order_cols.push(None);
                continue;
            }
            if matches!(sel.distinct, DistinctClause::All) {
                let ok_key = canonical_expr_key(&oi.expr);
                if let Some(pos) = items
                    .iter()
                    .position(|(e, _)| canonical_expr_key(e) == ok_key)
                {
                    hidden_order_cols.push(Some(pos));
                    continue;
                }
                return Err(sem(
                    oi.expr.offset,
                    "for SELECT DISTINCT, ORDER BY expressions must appear in select list",
                ));
            }
            if let Ok((eid, ty)) =
                self.bind_expr(&rewrite_win_expr(&oi.expr, &sel.windows, &win_map), &scope)
            {
                let idx = proj_exprs.len();
                proj_exprs.push(eid);
                out_cols.push(BoundCol::bare(alloc::format!("_ord_{idx}"), ty));
                hidden_order_cols.push(Some(idx));
                has_hidden = true;
            } else {
                hidden_order_cols.push(None);
            }
        }

        let distinct_on_cols = if let DistinctClause::On(exprs) = &sel.distinct {
            let mut on_cols = Vec::with_capacity(exprs.len());
            for e in exprs {
                let rewritten = rewrite_win_expr(e, &sel.windows, &win_map);
                let prev_sup = self.suppress_null_missing;
                self.suppress_null_missing = true;
                let in_res = self.bind_expr(&rewritten, &scope);
                self.suppress_null_missing = prev_sup;
                let resolved = if let Ok((eid, ty)) = in_res {
                    match self.plan.exprs().node(eid) {
                        Some(ExprNode::Col(cid)) => proj_exprs
                            .iter()
                            .position(|&pe| {
                                matches!(self.plan.exprs().node(pe), Some(ExprNode::Col(pc)) if pc == cid)
                            })
                            .map(Ok)
                            .unwrap_or(Err((eid, ty))),
                        _ => Err((eid, ty)),
                    }
                } else {
                    let cur_out_scope = Scope {
                        cols: out_cols.clone(),
                    };
                    if let Ok((eid, _)) = self.bind_expr(e, &cur_out_scope)
                        && let Some(ExprNode::Col(ColId(c))) = self.plan.exprs().node(eid)
                    {
                        Ok(c as usize)
                    } else {
                        Err(self.bind_expr(&rewritten, &scope)?)
                    }
                };
                match resolved {
                    Ok(pos) => on_cols.push(pos),
                    Err((eid, ty)) => {
                        let idx = proj_exprs.len();
                        proj_exprs.push(eid);
                        out_cols.push(BoundCol::bare(alloc::format!("_don_{idx}"), ty));
                        on_cols.push(idx);
                        has_hidden = true;
                    }
                }
            }
            Some(on_cols)
        } else {
            None
        };

        let proj_scope = Scope {
            cols: out_cols.clone(),
        };
        cur = self.add(
            PlanOp::Project {
                input: cur,
                exprs: proj_exprs,
            },
            &proj_scope,
        );

        match &sel.distinct {
            DistinctClause::None => {}
            DistinctClause::All => {
                cur = self.add(
                    PlanOp::Distinct {
                        input: cur,
                        on_cols: Vec::new(),
                    },
                    &proj_scope,
                );
            }
            DistinctClause::On(_) => {
                let on_cols = distinct_on_cols.unwrap_or_default();
                let (win_keys, extra_exprs, extra_cols) = self.resolve_order_keys(
                    &proj_scope,
                    order_by,
                    &hidden_order_cols,
                    visible_count,
                )?;
                let (next_cur, work) =
                    self.append_extra_proj(cur, &proj_scope, extra_exprs, extra_cols);
                let rn_col = work.cols.len();
                let mut wscope = work;
                wscope
                    .cols
                    .push(BoundCol::bare("_don_rn", LogicalType::Int64));
                let frame = WindowFrame::new(
                    FrameKind::Rows,
                    FrameBound::UnboundedPreceding,
                    FrameBound::UnboundedFollowing,
                );
                cur = self.add(
                    PlanOp::Window {
                        input: next_cur,
                        spec: WindowSpec::new(on_cols, win_keys, frame, vec![WindowOp::RowNumber]),
                    },
                    &wscope,
                );
                let rn_ref = self.plan.exprs_mut().col(ColId(rn_col as u32));
                let one = self.plan.exprs_mut().lit_expr(ScalarValue::Int64(1));
                let predicate = self.plan.exprs_mut().binary(BinaryOp::Eq, rn_ref, one);
                cur = self.add(
                    PlanOp::Filter {
                        input: cur,
                        predicate,
                    },
                    &wscope,
                );
                let exprs = self.col_exprs(0..proj_scope.cols.len());
                cur = self.add(PlanOp::Project { input: cur, exprs }, &proj_scope);
            }
        }
        cur = self.apply_order_limit(
            cur,
            &proj_scope,
            order_by,
            sel.limit,
            sel.offset,
            &hidden_order_cols,
            visible_count,
        )?;

        if has_hidden {
            let trimmed = Scope {
                cols: out_cols[..visible_count].to_vec(),
            };
            let exprs = self.col_exprs(0..visible_count);
            cur = self.add(PlanOp::Project { input: cur, exprs }, &trimmed);
            Ok((cur, trimmed))
        } else {
            Ok((cur, proj_scope))
        }
    }

    fn build_window_op(
        &mut self,
        wc: &WinCallInfo,
        scope: &Scope,
        plan: &mut PlanArena,
        extra_exprs: &mut Vec<ExprId>,
        extra_cols: &mut Vec<BoundCol>,
    ) -> Result<(WindowOp, LogicalType), SqlError> {
        let lname = wc.name.to_ascii_lowercase();
        let nt = wc.null_treatment;
        if let Some((op, ret_ty)) = match lname.as_str() {
            "row_number" => Some((WindowOp::RowNumber, LogicalType::Int64)),
            "rank" => Some((WindowOp::Rank, LogicalType::Int64)),
            "dense_rank" => Some((WindowOp::DenseRank, LogicalType::Int64)),
            "percent_rank" => Some((WindowOp::PercentRank, LogicalType::Float64)),
            "cume_dist" => Some((WindowOp::CumeDist, LogicalType::Float64)),
            _ => None,
        } {
            if !wc.args.is_empty() || wc.star {
                return Err(sem(
                    wc.offset,
                    alloc::format!("window function '{}' takes no arguments", wc.name),
                ));
            }
            return Ok((op, ret_ty));
        }
        if lname == "count" && wc.star {
            return Ok((WindowOp::CountStar, LogicalType::Int64));
        }
        if !matches!(
            lname.as_str(),
            "count"
                | "avg"
                | "sum"
                | "min"
                | "max"
                | "first_value"
                | "last_value"
                | "nth_value"
                | "lag"
                | "lead"
        ) {
            return Err(sem(
                wc.offset,
                alloc::format!("unsupported window function '{}'", wc.name),
            ));
        }
        let arg = wc.args.first().ok_or_else(|| {
            sem(
                wc.offset,
                alloc::format!("window function '{}' requires an argument", wc.name),
            )
        })?;
        let (eid, ty) = self.bind_expr_into(arg, scope, plan)?;
        let col = materialize_col(plan, eid, ty.clone(), scope, extra_exprs, extra_cols);
        Ok(match lname.as_str() {
            "count" => (WindowOp::Count(col), LogicalType::Int64),
            "avg" => (WindowOp::Avg(col), LogicalType::Float64),
            "sum" => (WindowOp::Sum(col), sum_output_type(&ty)),
            "min" => (WindowOp::Min(col), ty),
            "max" => (WindowOp::Max(col), ty),
            "first_value" => (
                WindowOp::FirstValue {
                    col,
                    null_treatment: nt,
                },
                ty,
            ),
            "last_value" => (
                WindowOp::LastValue {
                    col,
                    null_treatment: nt,
                },
                ty,
            ),
            "nth_value" => {
                let arg1 = wc.args.get(1).ok_or_else(|| {
                    sem(
                        wc.offset,
                        "window function 'nth_value' requires 2 arguments",
                    )
                })?;
                let raw_n = extract_const_i64(arg1).ok_or_else(|| {
                    sem(
                        arg1.offset,
                        "window function 'nth_value' position must be a constant integer",
                    )
                })?;
                let n = if raw_n <= 0 {
                    0
                } else {
                    usize::try_from(raw_n).unwrap_or(usize::MAX)
                };
                (
                    WindowOp::NthValue {
                        col,
                        n,
                        null_treatment: nt,
                    },
                    ty,
                )
            }
            "lag" | "lead" => {
                let mut is_lag = lname == "lag";
                let offset = match wc.args.get(1) {
                    None => 1usize,
                    Some(arg1) => {
                        let raw = extract_const_i64(arg1).ok_or_else(|| {
                            sem(
                                arg1.offset,
                                alloc::format!(
                                    "window function '{}' offset must be a constant integer",
                                    wc.name
                                ),
                            )
                        })?;
                        if raw < 0 {
                            is_lag = !is_lag;
                            usize::try_from(raw.unsigned_abs()).unwrap_or(usize::MAX)
                        } else {
                            usize::try_from(raw).unwrap_or(usize::MAX)
                        }
                    }
                };
                let default = match wc.args.get(2) {
                    None => None,
                    Some(arg2) => Some(extract_const_scalar(arg2).ok_or_else(|| {
                        sem(
                            arg2.offset,
                            alloc::format!(
                                "window function '{}' default value must be a constant expression",
                                wc.name
                            ),
                        )
                    })?),
                };
                let op = if is_lag {
                    WindowOp::Lag {
                        col,
                        offset,
                        default,
                        null_treatment: nt,
                    }
                } else {
                    WindowOp::Lead {
                        col,
                        offset,
                        default,
                        null_treatment: nt,
                    }
                };
                (op, ty)
            }
            _ => unreachable!("checked above"),
        })
    }
}
