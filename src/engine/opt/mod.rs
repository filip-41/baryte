//! Three-stage deterministic multi-dialect query optimizer (~1 ms compile time, zero Volcano/
//! Cascades search overhead):
//!
//! 1. **Stage 1 (`decorrelate`)**: Top-down Neumann–Kemper LCA subquery unnesting into
//!    `DelimJoin` + `DelimGet` with Lemma 4.2 `Deliminator` and empty-group `COUNT` null guards.
//! 2. **Stage 2 ([`aegraph`])**: Cranelift-style scoped acyclic e-graph (`aegraph`) for O(n)
//!    GVN/CSE, DCE, constant folding, path fusion, and dialect-guarded algebraic rewrites.
//! 3. **Stage 3 (`passes`)**: Relational nanopasses (predicate pushdown, Union-Find predicate
//!    transfer, column pruning, `PIVOT` lowering, top-N window elimination, DPhyp / AdaptiveLinDP
//!    join ordering, and cost-based `DynamicFilterPushdown` selection).

#![forbid(unsafe_code)]

pub mod aegraph;
pub(crate) mod decorrelate;
pub(crate) mod passes;

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::ir::{
    AggOp, BinaryOp, ColId, EvalDialect, ExprArena, ExprId, ExprNode, ExprTypeError, JoinSpec,
    PlanArena, PlanId, PlanOp, ScanSourceId, SortKey, UnaryOp, WindowOp,
};
use crate::model::columnar::{LogicalType, PredicateOp, ScalarValue, ScanPredicate, TableStats};
use crate::model::write::format_scalar_json;

use super::EngineError;

#[allow(unused_imports)]
pub(crate) use aegraph::optimize_exprs_aegraph;
pub use decorrelate::decorrelate_plan;
#[allow(unused_imports)]
pub(crate) use passes::run_relational_passes;

/// Configuration knobs for the 3-stage optimizer.
#[derive(Debug, Clone)]
pub struct OptimizerConfig {
    /// Enable Stage 1 top-down subquery unnesting.
    pub enable_decorrelation: bool,
    /// Enable Stage 2 scoped acyclic e-graph expression optimization.
    pub enable_aegraph: bool,
    /// Enable Stage 3 relational nanopasses (pushdown, transfer, pruning, pivot, top-N window).
    pub enable_passes: bool,
    /// Enable DPhyp / AdaptiveLinDP join reordering inside Stage 3.
    pub enable_join_reorder: bool,
    /// Maximum static `PIVOT ... IN (...)` column count lowered into single-pass filtered
    /// aggregates before switching to dynamic 2-stage pivot.
    pub pivot_static_limit: usize,
    /// Optional estimated row counts keyed by source name for join ordering and cost-based
    /// dynamic-filter enabling.
    pub source_row_estimates: BTreeMap<String, usize>,
    /// Optional rich per-table statistics (`row_count`, column `ndv`/`min`/`max`/`null_count`,
    /// `sorted_prefix`, `indexes`) keyed by source name.
    pub table_stats: BTreeMap<String, TableStats>,
}

impl Default for OptimizerConfig {
    #[inline]
    fn default() -> Self {
        Self {
            enable_decorrelation: true,
            enable_aegraph: true,
            enable_passes: true,
            enable_join_reorder: true,
            pivot_static_limit: 20,
            source_row_estimates: BTreeMap::new(),
            table_stats: BTreeMap::new(),
        }
    }
}

/// Summary counters recorded during a 3-stage optimization pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OptStats {
    /// Number of correlated/uncorrelated subqueries unnested into `DelimJoin`/`HashJoin`.
    pub subqueries_unnested: usize,
    /// Number of expression rewrites / folds / CSE hits performed by the `aegraph`.
    pub aegraph_rewrites: usize,
    /// Number of predicates pushed down or transferred across equi-joins.
    pub predicates_pushed: usize,
    /// Number of `Scan` nodes whose projection was pruned to live columns.
    pub scans_pruned: usize,
    /// Number of joins reordered by DPhyp / AdaptiveLinDP.
    pub joins_reordered: usize,
    /// Number of hash joins where cost-based `DynamicFilterPushdown` was enabled.
    pub dynamic_filters_enabled: usize,
    /// Number of `ROW_NUMBER() <= k` window filters eliminated into `TopK`.
    pub top_n_windows_eliminated: usize,
}

/// Output of [`optimize_plan`] containing the optimized physical [`PlanArena`] and diagnostic
/// counters.
#[derive(Debug, Clone)]
pub struct OptimizedPlan {
    /// Optimized physical plan DAG.
    pub plan: PlanArena,
    /// Diagnostic counters from all 3 stages.
    pub stats: OptStats,
}

/// Populates resolved [`ExprTypeInfo`] entries on `plan`'s [`ExprArena`] (and join residual
/// arenas) for every reachable expression subtree in `O(N)` time.
pub(crate) fn typecheck_plan(plan: &mut PlanArena) {
    fn tc_roots(
        arena: &mut ExprArena,
        roots: &[ExprId],
        schema: &[LogicalType],
        dialect: EvalDialect,
        visited_gen: &mut Vec<u32>,
        epoch: u32,
        stack: &mut Vec<(ExprId, bool)>,
    ) {
        if roots.is_empty() {
            return;
        }
        arena.typecheck_exprs_with(
            roots,
            schema,
            dialect,
            visited_gen,
            epoch,
            stack,
            &mut |a, builtin, arg_types, args| {
                super::stdlib::infer_builtin_type(builtin, arg_types, a, args).map_err(
                    |e| match e {
                        EngineError::ColumnOutOfBounds { index, num_columns } => {
                            ExprTypeError::ColumnOutOfBounds(index, num_columns)
                        }
                        EngineError::TypeMismatch(m) => ExprTypeError::TypeMismatch(m),
                        EngineError::InvalidPlan(m) => ExprTypeError::InvalidPlan(m),
                        _ => ExprTypeError::InvalidPlan("builtin type inference failed"),
                    },
                )
            },
            &mut super::stdlib::common_type,
            &mut |op, lt, rt| {
                super::filter::decimal_binop_type(op, lt, rt).map(|(p, s, _, _)| (p, s))
            },
        );
    }
    fn sc(p: &PlanArena, pid: PlanId) -> &[LogicalType] {
        p.node(pid).map_or(&[][..], |x| x.output_schema.as_slice())
    }
    fn collect_reachable(plan: &PlanArena) -> Vec<PlanId> {
        let Some(root) = plan.root() else {
            return (0..plan.len()).map(|i| PlanId(i as u32)).collect();
        };
        let mut seen = alloc::vec![false; plan.len()];
        let mut stack = alloc::vec![root];
        let mut out = Vec::new();
        let mut expr_stack = Vec::new();
        while let Some(pid) = stack.pop() {
            let idx = pid.0 as usize;
            if idx >= seen.len() || seen[idx] {
                continue;
            }
            seen[idx] = true;
            out.push(pid);
            let Some(node) = plan.node(pid) else {
                continue;
            };
            node.op.for_each_child(|c| stack.push(c));
            let _ =
                node.op
                    .try_visit_exprs(plan.exprs(), &mut |arena, root_e, _| -> Result<(), ()> {
                        expr_stack.clear();
                        expr_stack.push(root_e);
                        while let Some(eid) = expr_stack.pop() {
                            if let Some(ExprNode::Subquery(si)) = arena.node(eid)
                                && let Some(sub) = arena.subquery(si)
                            {
                                stack.push(sub.plan_id);
                            }
                            arena.for_each_child(eid, |c| expr_stack.push(c));
                        }
                        Ok(())
                    });
        }
        out
    }

    let reachable = collect_reachable(plan);
    plan.exprs_mut().clear_expr_types();
    let mut visited_gen = alloc::vec![0u32; plan.exprs().len()];
    let mut epoch = 0u32;
    let mut stack = Vec::new();
    let mut res_visited = Vec::new();
    let mut res_stack = Vec::new();

    for id in reachable {
        let Some(node) = plan.node(id).cloned() else {
            continue;
        };
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            visited_gen.fill(0);
            epoch = 1;
        }
        match node.op {
            PlanOp::Filter { input, predicate } => {
                let s = sc(plan, input).to_vec();
                tc_roots(
                    plan.exprs_mut(),
                    &[predicate],
                    &s,
                    node.dialect,
                    &mut visited_gen,
                    epoch,
                    &mut stack,
                );
            }
            PlanOp::Project { input, exprs } => {
                let s = sc(plan, input).to_vec();
                tc_roots(
                    plan.exprs_mut(),
                    &exprs,
                    &s,
                    node.dialect,
                    &mut visited_gen,
                    epoch,
                    &mut stack,
                );
            }
            PlanOp::Values { rows } => {
                let flat: Vec<ExprId> = rows.into_iter().flatten().collect();
                tc_roots(
                    plan.exprs_mut(),
                    &flat,
                    &[],
                    node.dialect,
                    &mut visited_gen,
                    epoch,
                    &mut stack,
                );
            }
            PlanOp::DependentJoin {
                left,
                right,
                residual: Some(r),
                ..
            } => {
                let s = [sc(plan, left), sc(plan, right)].concat();
                tc_roots(
                    plan.exprs_mut(),
                    &[r],
                    &s,
                    node.dialect,
                    &mut visited_gen,
                    epoch,
                    &mut stack,
                );
            }
            PlanOp::HashJoin { left, right, .. } | PlanOp::DelimJoin { left, right, .. } => {
                let s = [sc(plan, left), sc(plan, right)].concat();
                if let Some(n) = plan.node_mut(id)
                    && let PlanOp::HashJoin { spec, .. } | PlanOp::DelimJoin { spec, .. } =
                        &mut n.op
                    && let Some((ra, rid)) = &mut spec.residual
                {
                    ra.clear_expr_types();
                    res_visited.clear();
                    tc_roots(
                        ra,
                        &[*rid],
                        &s,
                        spec.dialect,
                        &mut res_visited,
                        1,
                        &mut res_stack,
                    );
                }
            }
            _ => {}
        }
    }
}

/// Runs the 3-stage deterministic multi-dialect optimizer on `plan`.
pub fn optimize_plan(
    mut plan: PlanArena,
    config: &OptimizerConfig,
) -> Result<OptimizedPlan, EngineError> {
    let mut stats = OptStats::default();
    if config.enable_decorrelation {
        stats.subqueries_unnested = decorrelate::decorrelate_plan(&mut plan)?;
    }
    typecheck_plan(&mut plan);
    if config.enable_aegraph {
        stats.aegraph_rewrites = aegraph::optimize_exprs_aegraph(&mut plan);
    }
    if config.enable_passes {
        passes::run_relational_passes(&mut plan, config, &mut stats)?;
    }
    typecheck_plan(&mut plan);
    Ok(OptimizedPlan { plan, stats })
}

/// Formats the plan subtree rooted at `root` as an indented human-readable tree for `EXPLAIN`.
#[must_use]
pub(crate) fn format_plan_subtree(plan: &PlanArena, root: PlanId) -> String {
    let mut out = String::new();
    fmt_node(plan, root, 0, &mut out);
    out
}

/// Formats `plan` as an indented human-readable tree for `EXPLAIN`.
#[must_use]
pub fn format_plan_tree(plan: &PlanArena) -> String {
    plan.root()
        .map_or_else(String::new, |r| format_plan_subtree(plan, r))
}

/// Formats [`OptStats`] as a compact single-line summary (`key=val, ...` or `"none"`).
#[must_use]
pub fn format_opt_stats(s: &OptStats) -> String {
    let pairs = [
        ("subqueries_unnested", s.subqueries_unnested),
        ("aegraph_rewrites", s.aegraph_rewrites),
        ("predicates_pushed", s.predicates_pushed),
        ("scans_pruned", s.scans_pruned),
        ("joins_reordered", s.joins_reordered),
        ("dynamic_filters", s.dynamic_filters_enabled),
        ("top_n_windows", s.top_n_windows_eliminated),
    ];
    let st: Vec<_> = pairs.into_iter().filter(|x| x.1 > 0).collect();
    if st.is_empty() {
        "none".into()
    } else {
        jmap(&st, |(k, v)| format!("{k}={v}"))
    }
}

/// Formats an [`OptimizedPlan`] as an indented physical plan tree followed by a compact
/// optimizer statistics summary line.
#[must_use]
pub fn format_optimized_plan(opt: &OptimizedPlan) -> String {
    let mut out = format_plan_tree(&opt.plan);
    let _ = writeln!(out, "-- stats: {}", format_opt_stats(&opt.stats));
    out
}

fn col(ns: &[String], c: usize) -> String {
    ns.get(c)
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| format!("col{c}"))
}
fn jmap<T>(xs: &[T], f: impl FnMut(&T) -> String) -> String {
    xs.iter().map(f).collect::<Vec<_>>().join(", ")
}
fn cols(cs: &[usize], ns: &[String]) -> String {
    jmap(cs, |&c| col(ns, c))
}
fn named_or(ns: &[String], cs: &[usize]) -> String {
    if ns.len() == cs.len() && !ns.is_empty() {
        ns.join(", ")
    } else {
        jmap(cs, |c| format!("{c}"))
    }
}
fn scalar_s(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Null => "NULL".into(),
        ScalarValue::Absent => "ABSENT".into(),
        ScalarValue::Utf8(s) => format!("'{}'", s.replace('\'', "''")),
        _ => {
            let mut s = String::new();
            format_scalar_json(v, &mut s);
            s
        }
    }
}
fn pred_op_s(c: &str, op: &PredicateOp) -> String {
    match op {
        PredicateOp::Cmp(op, v) => {
            let s = ["=", "!=", "<", "<=", ">", ">="][*op as usize];
            format!("{c} {s} {}", scalar_s(v))
        }
        PredicateOp::Between { lo, hi, .. } => {
            format!("{c} BETWEEN {} AND {}", scalar_s(lo), scalar_s(hi))
        }
        PredicateOp::InList(vs) => format!("{c} IN ({})", jmap(vs, scalar_s)),
        PredicateOp::IsNull => format!("{c} IS NULL"),
        PredicateOp::IsNotNull => format!("{c} IS NOT NULL"),
        PredicateOp::Prefix(p) => format!("{c} LIKE '{}%'", p.replace('\'', "''")),
        PredicateOp::Or(ops) => format!(
            "({})",
            ops.iter()
                .map(|sub| pred_op_s(c, sub))
                .collect::<Vec<_>>()
                .join(" OR ")
        ),
    }
}
fn pred_s(p: &ScanPredicate, ns: &[String]) -> String {
    pred_op_s(&col(ns, p.col), &p.op)
}
const fn bin_info(op: BinaryOp) -> (u8, &'static str, bool) {
    use BinaryOp as B;
    match op {
        B::Or => (1, "OR", true),
        B::And => (2, "AND", true),
        B::Eq => (3, "=", false),
        B::Ne => (3, "!=", false),
        B::Lt => (3, "<", false),
        B::Le => (3, "<=", false),
        B::Gt => (3, ">", false),
        B::Ge => (3, ">=", false),
        B::Add => (4, "+", true),
        B::Sub => (4, "-", false),
        B::Mul => (5, "*", true),
        B::Div => (5, "/", false),
        B::Mod => (5, "%", false),
        B::RegexMatch => (3, "~", false),
    }
}
fn expr_s(a: &ExprArena, id: ExprId, ns: &[String], pp: u8, d: usize) -> String {
    use ExprNode as E;
    use UnaryOp as U;
    if d > 64 {
        return "...".into();
    }
    let Some(node) = a.node(id) else {
        return format!("?expr({})", id.0);
    };
    let e = |x, p| expr_s(a, x, ns, p, d + 1);
    let ty = |i| {
        a.logical_type(i)
            .map_or_else(|| "?".into(), |t| format!("{:?}", t.unwrap_dict()))
    };
    match node {
        E::Col(ColId(c)) => col(ns, c as usize),
        E::Lit(i) => a.lit(i).map_or_else(|| "?lit".into(), scalar_s),
        E::Binary(op, l, r) => {
            let (p, sym, assoc) = bin_info(op);
            let s = format!("{} {sym} {}", e(l, p), e(r, p + u8::from(!assoc)));
            if p < pp { format!("({s})") } else { s }
        }
        E::Unary(U::Neg, x) => format!("-{}", e(x, 6)),
        E::Unary(U::Not, x) => format!("NOT {}", e(x, 3)),
        E::Unary(U::IsNull, x) => format!("{} IS NULL", e(x, 4)),
        E::Unary(U::IsNotNull, x) => format!("{} IS NOT NULL", e(x, 4)),
        E::Unary(U::IsPresent, x) => format!("PRESENT({})", e(x, 0)),
        E::Between(x, l, h, _, _) => format!("{} BETWEEN {} AND {}", e(x, 4), e(l, 4), e(h, 4)),
        E::InList(x, s, n) => format!("{} IN ({})", e(x, 4), jmap(a.args(s, n), |&x| e(x, 0))),
        E::Cast(x, t) => format!("CAST({} AS {})", e(x, 0), ty(t)),
        E::TryCatch(b, fb) => {
            let is_null = matches!(a.node(fb), Some(E::Lit(i)) if matches!(a.lit(i), Some(ScalarValue::Null)));
            match (is_null, a.node(b)) {
                (true, Some(E::Cast(x, t))) => format!("TRY_CAST({} AS {})", e(x, 0), ty(t)),
                _ => format!("TRY({}, {})", e(b, 0), e(fb, 0)),
            }
        }
        E::Call(bi, s, n) => format!("{bi:?}({})", jmap(a.args(s, n), |&x| e(x, 0))),
        E::PathGet(b, s, n) => format!(
            "{}.{}",
            e(b, 7),
            jmap(a.path(s, n), |&i| a.sym(i).unwrap_or("?").into()).replace(", ", ".")
        ),
        E::Case(s, n, el) => {
            let mut o = String::from("CASE");
            for pr in a.args(s, n * 2).as_chunks::<2>().0 {
                let _ = write!(o, " WHEN {} THEN {}", e(pr[0], 0), e(pr[1], 0));
            }
            format!(
                "{o}{} END",
                el.map_or_else(String::new, |x| format!(" ELSE {}", e(x, 0)))
            )
        }
        E::IsDistinctFrom(l, r, neg) => format!(
            "{} IS {}DISTINCT FROM {}",
            e(l, 4),
            if neg { "NOT " } else { "" },
            e(r, 4)
        ),
        E::Interval(i) => a.interval(i).map_or_else(
            || "?iv".into(),
            |v| format!("INTERVAL({}m,{}d,{}ns)", v.months, v.days, v.nanos),
        ),
        E::Param(i) => format!("${}", a.param_name(i).unwrap_or("?")),
        E::OuterCol(dep, ColId(c)) => format!("outer({dep}).col{c}"),
        E::Subquery(i) => a
            .subquery(i)
            .map_or_else(|| "?sub".into(), |s| format!("SUBQUERY(#{})", s.plan_id.0)),
    }
}
fn agg_s(op: &AggOp, ns: &[String]) -> String {
    use AggOp as A;
    let (tag, c) = match *op {
        A::CountStar => return "COUNT(*)".into(),
        A::Grouping(m) => return format!("GROUPING({m})"),
        A::GroupingOrdered { len, .. } => return format!("GROUPING({len})"),
        A::ApproxQuantile { col: c, q } => return format!("APPROX_QUANTILE({}, {q})", col(ns, c)),
        A::ApproxQuantileRel { col: c, q, alpha } => {
            return format!("APPROX_QUANTILE_REL({}, {q}, {alpha})", col(ns, c));
        }
        A::Count(c) => ("COUNT(", c),
        A::Sum(c) => ("SUM(", c),
        A::Min(c) => ("MIN(", c),
        A::Max(c) => ("MAX(", c),
        A::Avg(c) => ("AVG(", c),
        A::CountDistinct(c) => ("COUNT(DISTINCT ", c),
        A::SumDistinct(c) => ("SUM(DISTINCT ", c),
        A::AvgDistinct(c) => ("AVG(DISTINCT ", c),
        A::ApproxCountDistinct(c) => ("APPROX_COUNT_DISTINCT(", c),
    };
    format!("{tag}{})", col(ns, c))
}
fn win_s(op: &WindowOp, ns: &[String]) -> String {
    use WindowOp as W;
    let (tag, c) = match *op {
        W::RowNumber => return "ROW_NUMBER()".into(),
        W::Rank => return "RANK()".into(),
        W::DenseRank => return "DENSE_RANK()".into(),
        W::PercentRank => return "PERCENT_RANK()".into(),
        W::CumeDist => return "CUME_DIST()".into(),
        W::CountStar => return "COUNT(*)".into(),
        W::Lag { col: c, offset, .. } => return format!("LAG({}, {offset})", col(ns, c)),
        W::Lead { col: c, offset, .. } => return format!("LEAD({}, {offset})", col(ns, c)),
        W::NthValue { col: c, n, .. } => return format!("NTH_VALUE({}, {n})", col(ns, c)),
        W::FirstValue { col: c, .. } => ("FIRST_VALUE(", c),
        W::LastValue { col: c, .. } => ("LAST_VALUE(", c),
        W::Sum(c) => ("SUM(", c),
        W::Avg(c) => ("AVG(", c),
        W::Count(c) => ("COUNT(", c),
        W::Min(c) => ("MIN(", c),
        W::Max(c) => ("MAX(", c),
    };
    format!("{tag}{})", col(ns, c))
}
fn keys_s(ks: &[SortKey], ns: &[String]) -> String {
    jmap(ks, |k| {
        let dir = if k.descending { "DESC" } else { "ASC" };
        let nf = if k.nulls_first { " NULLS FIRST" } else { "" };
        format!("{} {dir}{nf}", col(ns, k.col))
    })
}
fn join_on(p: &PlanArena, l: PlanId, r: PlanId, sp: &JoinSpec) -> String {
    let cn = |id| p.node(id).map_or(&[][..], |n| n.output_names.as_slice());
    let (ln, rn, mut ks) = (cn(l), cn(r), Vec::new());
    for (i, (&lk, &rk)) in sp.left_keys.iter().zip(&sp.right_keys).enumerate() {
        let eq = ["=", "IS NOT DISTINCT FROM"][usize::from(sp.key_null_eq(i))];
        ks.push(format!("{} {eq} {}", col(ln, lk), col(rn, rk)));
    }
    let mut s = format!("on=[{}]", ks.join(", "));
    if let Some((ra, id)) = &sp.residual {
        let _ = write!(s, ", filter={}", expr_s(ra, *id, &[ln, rn].concat(), 0, 0));
    }
    s
}
fn fmt_node(p: &PlanArena, id: PlanId, depth: usize, out: &mut String) {
    use PlanOp as O;
    let _ = write!(out, "{:w$}", "", w = depth * 2);
    let Some(n) = p.node(id) else {
        let _ = writeln!(out, "<missing PlanId({})>", id.0);
        return;
    };
    let ex = p.exprs();
    let cn = |i| p.node(i).map_or(&[][..], |x| x.output_names.as_slice());
    let e0 = |id, ns| expr_s(ex, id, ns, 0, 0);
    let line = match &n.op {
        O::Scan {
            source,
            projection: pr,
            pushed_predicates: pp,
            limit,
        } => {
            let ns = &n.output_names;
            let mut s = match source {
                ScanSourceId::Input(k) => format!("Scan[input({k})]"),
                ScanSourceId::Named(t) => format!("Scan[{t}]"),
            };
            if let Some(v) = pr {
                let _ = write!(s, " proj=[{}]", named_or(ns, v));
            }
            if !pp.is_empty() {
                let _ = write!(s, " pushed_preds=[{}]", jmap(pp, |x| pred_s(x, ns)));
            }
            if let Some(lim) = limit {
                let _ = write!(s, " limit={lim}");
            }
            s
        }
        O::Values { rows } => format!("Values[rows={}]", rows.len()),
        O::Filter { input, predicate } => format!("Filter[{}]", e0(*predicate, cn(*input))),
        O::Project { input, exprs } => {
            let (ins, mut xs) = (cn(*input), Vec::with_capacity(exprs.len()));
            for (k, &eid) in exprs.iter().enumerate() {
                let s = e0(eid, ins);
                match n.output_names.get(k) {
                    Some(a) if !a.is_empty() && a != &s => xs.push(format!("{s} AS {a}")),
                    _ => xs.push(s),
                }
            }
            format!("Project[{}]", xs.join(", "))
        }
        O::Distinct { on_cols, .. } if on_cols.is_empty() => "Distinct[all]".into(),
        O::Distinct { input, on_cols } => format!("Distinct[on=[{}]]", cols(on_cols, cn(*input))),
        O::HashAggregate { input, spec } => {
            let ins = cn(*input);
            let gb = cols(&spec.group_by, ins);
            let ag = jmap(&spec.aggs, |a| agg_s(a, ins));
            let mut s = format!("HashAggregate[group_by=[{gb}], aggs=[{ag}]");
            if !spec.grouping_sets.is_empty() {
                let _ = write!(s, ", sets={}", spec.grouping_sets.len());
            }
            s + "]"
        }
        O::Window { input, spec } => {
            let ins = cn(*input);
            let (pt, od) = (cols(&spec.partition_by, ins), keys_s(&spec.order_by, ins));
            let fs = jmap(&spec.funcs, |f| win_s(f, ins));
            format!("Window[part=[{pt}], order=[{od}], funcs=[{fs}]]")
        }
        O::Sort { input, keys } => format!("Sort[{}]", keys_s(keys, cn(*input))),
        O::TopK { input, keys, limit } => {
            format!("TopK[limit={limit}, keys=[{}]]", keys_s(keys, cn(*input)))
        }
        O::Limit { limit, offset, .. } => format!("Limit[limit={limit:?}, offset={offset}]"),
        O::HashJoin { left, right, spec } => {
            let on = join_on(p, *left, *right, spec);
            let df = spec.dynamic_filter.enabled;
            format!("HashJoin[{:?}, {on}, dyn_filter={df}]", spec.kind)
        }
        O::DependentJoin {
            left,
            kind,
            correlated_cols: c,
            ..
        } => {
            format!("DependentJoin[{kind:?}, corr=[{}]]", cols(c, cn(*left)))
        }
        O::DelimJoin {
            left,
            right,
            spec,
            delim_id: d,
            ..
        } => {
            let on = join_on(p, *left, *right, spec);
            format!("DelimJoin[id={d}, {:?}, {on}]", spec.kind)
        }
        O::DelimGet { delim_id, cols: cs } => {
            format!(
                "DelimGet[id={delim_id}, cols=[{}]]",
                named_or(&n.output_names, cs)
            )
        }
        O::SetOp { kind, all, .. } => format!("{kind:?}[all={all}]"),
        O::Unnest {
            input,
            col: c,
            with_ordinality: o,
            outer,
        } => {
            let c = col(cn(*input), *c);
            format!("Unnest[col={c}, ordinality={o}, outer={outer}]")
        }
        O::RecursiveCte {
            name,
            union_all: a,
            using_key: u,
            ..
        } => {
            let u = cols(u, &n.output_names);
            format!("RecursiveCte[{name}, all={a}, using_key=[{u}]]")
        }
        O::CteRef { name } => format!("CteRef[{name}]"),
        O::Pivot {
            input,
            on_col,
            in_values: iv,
            aggs,
            dynamic: d,
            ..
        } => {
            let ins = cn(*input);
            let (c, ag, k) = (
                col(ins, *on_col),
                jmap(aggs, |(op, _)| agg_s(op, ins)),
                iv.len(),
            );
            format!("Pivot[on={c}, aggs=[{ag}], vals={k}, dynamic={d}]")
        }
        O::Unpivot {
            value_col_names: vn,
            name_col: nc,
            value_col: v,
            ..
        } => {
            format!("Unpivot[cols=[{}] -> ({nc}, {v})]", vn.join(", "))
        }
        O::Describe { input } => format!("Describe[cols=[{}]]", cn(*input).join(", ")),
        O::Summarize { input } => format!("Summarize[cols=[{}]]", cn(*input).join(", ")),
        O::Explain { analyze, .. } => format!("Explain[analyze={analyze}]"),
        O::Embed { lang, body, .. } => {
            let b = body.trim().lines().next().unwrap_or("");
            format!("Embed[{lang}: {b}]")
        }
        O::JqVm {
            input, input_col, ..
        } => format!("JqVm[in={}]", col(cn(*input), *input_col)),
    };
    let _ = writeln!(out, "{line}");
    n.op.for_each_child(|c| fmt_node(p, c, depth + 1, out));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AggregateSpec, EvalDialect};
    use crate::model::columnar::{CmpOp, LogicalType};
    use alloc::vec;

    #[test]
    fn format_plan_tree_subtree_and_stats() {
        use PlanOp as O;
        let mut p = PlanArena::new();
        let add = |p: &mut PlanArena, op, ns: &[&str]| {
            let s = ns.iter().map(|&x| String::from(x)).collect();
            let ty = vec![LogicalType::Int64; ns.len()];
            p.add_named_node(EvalDialect::Sql3vl, op, ty, s)
        };
        let pred = PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(100));
        let (source, projection) = (ScanSourceId::Named("sales".into()), Some(vec![0, 2]));
        let pushed_predicates = vec![ScanPredicate { col: 1, op: pred }];
        let op = O::Scan {
            source,
            projection,
            pushed_predicates,
            limit: None,
        };
        let sc = add(&mut p, op, &["dept", "amt"]);
        let e = p.exprs_mut();
        let (c0, c1, pm) = (e.col(ColId(0)), e.col(ColId(1)), e.param_expr("min"));
        let lit = e.lit_expr(ScalarValue::Utf8("eng".into()));
        let eq = e.binary(BinaryOp::Eq, c0, lit);
        let ge = e.binary(BinaryOp::Ge, c1, pm);
        let predicate = e.binary(BinaryOp::And, eq, ge);
        let fl = add(
            &mut p,
            O::Filter {
                input: sc,
                predicate,
            },
            &["dept", "amt"],
        );
        let spec = AggregateSpec::new(vec![0], vec![AggOp::Sum(1), AggOp::CountStar]);
        let ag = add(
            &mut p,
            O::HashAggregate { input: fl, spec },
            &["dept", "tot", "n"],
        );
        let e = p.exprs_mut();
        let (a0, a1) = (e.col(ColId(0)), e.col(ColId(1)));
        let two = e.lit_expr(ScalarValue::Int64(2));
        let exprs = vec![a0, e.binary(BinaryOp::Mul, a1, two)];
        let pr = add(&mut p, O::Project { input: ag, exprs }, &["dept", "dbl"]);
        let keys = vec![SortKey::desc(1)];
        let tk = O::TopK {
            input: pr,
            keys,
            limit: 5,
        };
        let tk = add(&mut p, tk, &[]);
        let ex = O::Explain {
            input: tk,
            analyze: true,
        };
        add(&mut p, ex, &[]);
        let full = format_plan_tree(&p);
        assert!(full.starts_with("Explain[analyze=true]\n"));
        assert!(!format_plan_subtree(&p, tk).contains("Explain["));
        assert!(full.contains("TopK[limit=5, keys=[dbl DESC]]"));
        assert!(full.contains("Project[dept, tot * 2 AS dbl]"));
        assert!(full.contains("HashAggregate[group_by=[dept], aggs=[SUM(amt), COUNT(*)]]"));
        assert!(full.contains("Filter[dept = 'eng' AND amt >= $min]"));
        assert!(full.contains("Scan[sales] proj=[dept, amt] pushed_preds=[amt >= 100]"));
        let stats = OptStats {
            predicates_pushed: 2,
            ..Default::default()
        };
        let opt = format_optimized_plan(&OptimizedPlan { plan: p, stats });
        assert!(opt.contains("-- stats: predicates_pushed=2\n"));
    }

    #[test]
    fn typecheck_plan_populates_expr_types_and_enables_aegraph_bool_fold() {
        let mut p = PlanArena::new();
        let sc = p.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named("flags".into()),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Bool],
            vec!["flag".into()],
        );
        let c0 = p.exprs_mut().col(ColId(0));
        let n1 = p.exprs_mut().unary(UnaryOp::Not, c0);
        let n2 = p.exprs_mut().unary(UnaryOp::Not, n1);
        let flt = p.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Filter {
                input: sc,
                predicate: n2,
            },
            vec![LogicalType::Bool],
            vec!["flag".into()],
        );
        p.set_root(flt);
        let opt = optimize_plan(p, &OptimizerConfig::default()).unwrap();
        let PlanOp::Filter { predicate, .. } = opt.plan.node(opt.plan.root().unwrap()).unwrap().op
        else {
            panic!("expected Filter");
        };
        // `NOT (NOT bool_col)` folds to `bool_col` because `typecheck_plan` typed `Col(0)` as Bool.
        assert_eq!(
            opt.plan.exprs().node(predicate),
            Some(ExprNode::Col(ColId(0)))
        );
        assert_eq!(
            opt.plan.exprs().expr_type(predicate).map(|t| &t.ty),
            Some(&LogicalType::Bool)
        );
    }
}
