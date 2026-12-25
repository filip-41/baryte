//! Three-stage deterministic multi-dialect query optimizer (~1 ms compile time, zero Volcano/
//! Cascades search overhead):
//!
//! 1. **Stage 1 ([`decorrelate`])**: Top-down Neumann–Kemper LCA subquery unnesting into
//!    `DelimJoin` + `DelimGet` with Lemma 4.2 `Deliminator` and empty-group `COUNT` null guards.
//! 2. **Stage 2 ([`aegraph`])**: Cranelift-style scoped acyclic e-graph (`aegraph`) for O(n)
//!    GVN/CSE, DCE, constant folding, path fusion, and dialect-guarded algebraic rewrites.
//! 3. **Stage 3 ([`passes`])**: Relational nanopasses (predicate pushdown, Union-Find predicate
//!    transfer, column pruning, `PIVOT` lowering, top-N window elimination, DPhyp / AdaptiveLinDP
//!    join ordering, and cost-based `DynamicFilterPushdown` selection).

pub mod aegraph;
pub mod decorrelate;
pub mod passes;

use alloc::collections::BTreeMap;
use alloc::string::String;
use core::fmt::Write as _;

use crate::ir::{PlanArena, PlanId, PlanOp, ScanSourceId, SetOpKind};

use super::EngineError;

pub use aegraph::optimize_exprs_aegraph;
pub use decorrelate::decorrelate_plan;
pub use passes::run_relational_passes;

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

/// Runs the 3-stage deterministic multi-dialect optimizer on `plan`.
pub fn optimize_plan(
    mut plan: PlanArena,
    config: &OptimizerConfig,
) -> Result<OptimizedPlan, EngineError> {
    let mut stats = OptStats::default();
    if config.enable_decorrelation {
        stats.subqueries_unnested = decorrelate::decorrelate_plan(&mut plan)?;
    }
    if config.enable_aegraph {
        stats.aegraph_rewrites = aegraph::optimize_exprs_aegraph(&mut plan);
    }
    if config.enable_passes {
        passes::run_relational_passes(&mut plan, config, &mut stats)?;
    }
    Ok(OptimizedPlan { plan, stats })
}

/// Formats `plan` as an indented human-readable tree for `EXPLAIN`.
#[must_use]
pub fn format_plan_tree(plan: &PlanArena) -> String {
    let mut out = String::new();
    if let Some(root) = plan.root() {
        fmt_node(plan, root, 0, &mut out);
    }
    out
}

fn fmt_node(plan: &PlanArena, id: PlanId, depth: usize, out: &mut String) {
    for _ in 0..depth {
        out.push_str("  ");
    }
    let Some(node) = plan.node(id) else {
        let _ = writeln!(out, "<missing PlanId({})>", id.0);
        return;
    };
    match &node.op {
        PlanOp::Scan {
            source,
            projection,
            pushed_predicates,
        } => {
            match source {
                ScanSourceId::Input(n) => {
                    let _ = write!(out, "Scan[input({n})]");
                }
                ScanSourceId::Named(s) => {
                    let _ = write!(out, "Scan[{s}]");
                }
            }
            if let Some(proj) = projection {
                let _ = write!(out, " proj={proj:?}");
            }
            if !pushed_predicates.is_empty() {
                let _ = write!(out, " pushed_preds={}", pushed_predicates.len());
            }
            out.push('\n');
        }
        PlanOp::Values { rows } => {
            let _ = writeln!(out, "Values[rows={}]", rows.len());
        }
        PlanOp::Filter { predicate, .. } => {
            let _ = writeln!(out, "Filter[expr={}]", predicate.0);
        }
        PlanOp::Project { exprs, .. } => {
            let _ = writeln!(out, "Project[cols={}]", exprs.len());
        }
        PlanOp::Distinct { on_cols, .. } => {
            let _ = writeln!(out, "Distinct[on={on_cols:?}]");
        }
        PlanOp::HashAggregate { spec, .. } => {
            let _ = writeln!(
                out,
                "HashAggregate[group_by={:?}, aggs={}, sets={}]",
                spec.group_by,
                spec.aggs.len(),
                spec.grouping_sets.len()
            );
        }
        PlanOp::Window { spec, .. } => {
            let _ = writeln!(
                out,
                "Window[part={:?}, order={}, funcs={}]",
                spec.partition_by,
                spec.order_by.len(),
                spec.funcs.len()
            );
        }
        PlanOp::Sort { keys, .. } => {
            let _ = writeln!(out, "Sort[keys={}]", keys.len());
        }
        PlanOp::TopK { keys, limit, .. } => {
            let _ = writeln!(out, "TopK[keys={}, limit={limit}]", keys.len());
        }
        PlanOp::Limit { limit, offset, .. } => {
            let _ = writeln!(out, "Limit[limit={limit:?}, offset={offset}]");
        }
        PlanOp::HashJoin { spec, .. } => {
            let _ = writeln!(
                out,
                "HashJoin[{:?}, keys={:?}={:?}, dyn_filter={}]",
                spec.kind, spec.left_keys, spec.right_keys, spec.dynamic_filter.enabled
            );
        }
        PlanOp::DependentJoin {
            kind,
            correlated_cols,
            ..
        } => {
            let _ = writeln!(out, "DependentJoin[{kind:?}, corr={correlated_cols:?}]");
        }
        PlanOp::DelimJoin { spec, delim_id, .. } => {
            let _ = writeln!(
                out,
                "DelimJoin[id={delim_id}, {:?}, keys={:?}={:?}]",
                spec.kind, spec.left_keys, spec.right_keys
            );
        }
        PlanOp::DelimGet { delim_id, cols } => {
            let _ = writeln!(out, "DelimGet[id={delim_id}, cols={cols:?}]");
        }
        PlanOp::SetOp { kind, all, .. } => {
            let k = match kind {
                SetOpKind::Union => "Union",
                SetOpKind::Intersect => "Intersect",
                SetOpKind::Except => "Except",
            };
            let _ = writeln!(out, "{k}[all={all}]");
        }
        PlanOp::Unnest {
            col,
            with_ordinality,
            outer,
            ..
        } => {
            let _ = writeln!(
                out,
                "Unnest[col={col}, ordinality={with_ordinality}, outer={outer}]"
            );
        }
        PlanOp::RecursiveCte {
            name,
            union_all,
            using_key,
            ..
        } => {
            let _ = writeln!(
                out,
                "RecursiveCte[{name}, all={union_all}, using_key={using_key:?}]"
            );
        }
        PlanOp::CteRef { name } => {
            let _ = writeln!(out, "CteRef[{name}]");
        }
        PlanOp::Pivot {
            on_col,
            in_values,
            dynamic,
            ..
        } => {
            let _ = writeln!(
                out,
                "Pivot[on={on_col}, vals={}, dynamic={dynamic}]",
                in_values.len()
            );
        }
        PlanOp::Unpivot {
            value_cols,
            name_col,
            value_col,
            ..
        } => {
            let _ = writeln!(
                out,
                "Unpivot[cols={value_cols:?} -> ({name_col}, {value_col})]"
            );
        }
        PlanOp::Describe { .. } => {
            let _ = writeln!(out, "Describe");
        }
        PlanOp::Summarize { .. } => {
            let _ = writeln!(out, "Summarize");
        }
        PlanOp::Explain { analyze, .. } => {
            let _ = writeln!(out, "Explain[analyze={analyze}]");
        }
        PlanOp::Embed { lang, .. } => {
            let _ = writeln!(out, "Embed[{lang}]");
        }
        PlanOp::JqVm { .. } => {
            let _ = writeln!(out, "JqVm");
        }
    }
    node.op
        .for_each_child(|c| fmt_node(plan, c, depth + 1, out));
}
