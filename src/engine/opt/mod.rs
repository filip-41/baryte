//! Four-stage deterministic multi-dialect query optimizer (~1 ms compile time, zero Volcano/
//! Cascades search overhead):
//!
//! 1. **Stage 1 ([`decorrelate`])**: Top-down Neumann–Kemper LCA subquery unnesting into
//!    `DelimJoin` + `DelimGet` with Lemma 4.2 `Deliminator` and empty-group `COUNT` null guards.
//! 2. **Stage 2 ([`aegraph`])**: Cranelift-style scoped acyclic e-graph (`aegraph`) for O(n)
//!    GVN/CSE, DCE, constant folding, path fusion, and dialect-guarded algebraic rewrites.
//! 3. **Stage 3 ([`passes`])**: Relational nanopasses (predicate pushdown, Union-Find predicate
//!    transfer, column pruning, `PIVOT` lowering, top-N window elimination, DPhyp / AdaptiveLinDP
//!    join ordering, and cost-based `DynamicFilterPushdown` selection).
//! 4. **Stage 4 ([`tier`])**: Hybrid tier-splitter `(κ, ε, σ, π)` partitioning Tier 1 scan
//!    pushdown vs Tier 2 `VectorBatch` morsels vs Tier 3 `JqVm` islands, plus Selective Late
//!    Materialization (SLM) column ordering.

pub mod aegraph;
pub mod decorrelate;
pub mod passes;
pub mod tier;

use alloc::collections::BTreeMap;
use alloc::string::String;
use core::fmt::Write as _;

use crate::ir::{PlanArena, PlanId, PlanOp, ScanSourceId, SetOpKind};

use super::EngineError;

pub use aegraph::optimize_exprs_aegraph;
pub use decorrelate::decorrelate_plan;
pub use passes::run_relational_passes;
pub use tier::{
    ErrorEffect, PurityClass, SelectivityClass, TierAssignment, TierKind, TierLattice,
    classify_plan_tiers,
};

/// Configuration knobs for the 4-stage optimizer.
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
    /// Enable Stage 4 tier splitting and SLM column ordering.
    pub enable_tier_split: bool,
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
            enable_tier_split: true,
            pivot_static_limit: 20,
            source_row_estimates: BTreeMap::new(),
        }
    }
}

/// Summary counters recorded during a 4-stage optimization pass.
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

/// Output of [`optimize_plan`] containing the optimized physical [`PlanArena`], Stage 4 tier
/// classifications, and diagnostic counters.
#[derive(Debug, Clone)]
pub struct OptimizedPlan {
    /// Optimized physical plan DAG.
    pub plan: PlanArena,
    /// Stage 4 per-expression / per-operator tier classification and SLM scan column orders.
    pub tiers: TierAssignment,
    /// Diagnostic counters from all 4 stages.
    pub stats: OptStats,
}

/// Runs the 4-stage deterministic multi-dialect optimizer on `plan`.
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
    let tiers = if config.enable_tier_split {
        tier::classify_plan_tiers(&plan)
    } else {
        TierAssignment::default()
    };
    Ok(OptimizedPlan { plan, tiers, stats })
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
            let src_name = match source {
                ScanSourceId::Input(n) => alloc::format!("input({n})"),
                ScanSourceId::Named(s) => s.clone(),
            };
            let _ = write!(out, "Scan[{src_name}]");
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
        PlanOp::Filter { input, predicate } => {
            let _ = writeln!(out, "Filter[expr={}]", predicate.0);
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Project { input, exprs } => {
            let _ = writeln!(out, "Project[cols={}]", exprs.len());
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Distinct { input, on_cols } => {
            let _ = writeln!(out, "Distinct[on={on_cols:?}]");
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Coalesce {
            input,
            target_batch_size,
        } => {
            let _ = writeln!(out, "Coalesce[batch={target_batch_size}]");
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::HashAggregate { input, spec } => {
            let _ = writeln!(
                out,
                "HashAggregate[group_by={:?}, aggs={}, sets={}]",
                spec.group_by,
                spec.aggs.len(),
                spec.grouping_sets.len()
            );
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Window { input, spec } => {
            let _ = writeln!(
                out,
                "Window[part={:?}, order={}, funcs={}]",
                spec.partition_by,
                spec.order_by.len(),
                spec.funcs.len()
            );
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Sort { input, keys } => {
            let _ = writeln!(out, "Sort[keys={}]", keys.len());
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::TopK { input, keys, limit } => {
            let _ = writeln!(out, "TopK[keys={}, limit={limit}]", keys.len());
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Limit {
            input,
            limit,
            offset,
        } => {
            let _ = writeln!(out, "Limit[limit={limit:?}, offset={offset}]");
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::HashJoin { left, right, spec } => {
            let _ = writeln!(
                out,
                "HashJoin[{:?}, keys={:?}={:?}, dyn_filter={}]",
                spec.kind, spec.left_keys, spec.right_keys, spec.dynamic_filter.enabled
            );
            fmt_node(plan, *left, depth + 1, out);
            fmt_node(plan, *right, depth + 1, out);
        }
        PlanOp::SortMergeJoin { left, right, spec } => {
            let _ = writeln!(
                out,
                "SortMergeJoin[{:?}, keys={:?}={:?}]",
                spec.kind, spec.left_keys, spec.right_keys
            );
            fmt_node(plan, *left, depth + 1, out);
            fmt_node(plan, *right, depth + 1, out);
        }
        PlanOp::DependentJoin {
            left,
            right,
            kind,
            correlated_cols,
            ..
        } => {
            let _ = writeln!(out, "DependentJoin[{kind:?}, corr={correlated_cols:?}]");
            fmt_node(plan, *left, depth + 1, out);
            fmt_node(plan, *right, depth + 1, out);
        }
        PlanOp::DelimJoin {
            left,
            right,
            spec,
            delim_id,
            ..
        } => {
            let _ = writeln!(
                out,
                "DelimJoin[id={delim_id}, {:?}, keys={:?}={:?}]",
                spec.kind, spec.left_keys, spec.right_keys
            );
            fmt_node(plan, *left, depth + 1, out);
            fmt_node(plan, *right, depth + 1, out);
        }
        PlanOp::DelimGet { delim_id, cols } => {
            let _ = writeln!(out, "DelimGet[id={delim_id}, cols={cols:?}]");
        }
        PlanOp::SetOp {
            kind,
            left,
            right,
            all,
        } => {
            let k = match kind {
                SetOpKind::Union => "Union",
                SetOpKind::Intersect => "Intersect",
                SetOpKind::Except => "Except",
            };
            let _ = writeln!(out, "{k}[all={all}]");
            fmt_node(plan, *left, depth + 1, out);
            fmt_node(plan, *right, depth + 1, out);
        }
        PlanOp::Unnest {
            input,
            col,
            with_ordinality,
            outer,
        } => {
            let _ = writeln!(
                out,
                "Unnest[col={col}, ordinality={with_ordinality}, outer={outer}]"
            );
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::RecursiveCte {
            name,
            anchor,
            step,
            union_all,
            using_key,
        } => {
            let _ = writeln!(
                out,
                "RecursiveCte[{name}, all={union_all}, using_key={using_key:?}]"
            );
            fmt_node(plan, *anchor, depth + 1, out);
            fmt_node(plan, *step, depth + 1, out);
        }
        PlanOp::CteRef { name } => {
            let _ = writeln!(out, "CteRef[{name}]");
        }
        PlanOp::Pivot {
            input,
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
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Unpivot {
            input,
            value_cols,
            name_col,
            value_col,
            ..
        } => {
            let _ = writeln!(
                out,
                "Unpivot[cols={value_cols:?} -> ({name_col}, {value_col})]"
            );
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Describe { input } => {
            let _ = writeln!(out, "Describe");
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Summarize { input } => {
            let _ = writeln!(out, "Summarize");
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Explain { input, analyze } => {
            let _ = writeln!(out, "Explain[analyze={analyze}]");
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Embed { input, lang, .. } => {
            let _ = writeln!(out, "Embed[{lang}]");
            if let Some(inp) = input {
                fmt_node(plan, *inp, depth + 1, out);
            }
        }
        PlanOp::JqVm { input, .. } => {
            let _ = writeln!(out, "JqVm");
            fmt_node(plan, *input, depth + 1, out);
        }
        PlanOp::Sink {
            input,
            maintain_order,
        } => {
            let _ = writeln!(out, "Sink[ordered={maintain_order}]");
            fmt_node(plan, *input, depth + 1, out);
        }
    }
}
