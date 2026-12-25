//! Stage 4: Hybrid Tier-Splitter classifying every [`ExprId`] and [`PlanId`] under the 4-tuple
//! lattice `(κ, ε, σ, π)` and computing Selective Late Materialization (SLM) column orderings.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::ir::{
    EvalDialect, ExprArena, ExprId, ExprNode, PlanArena, PlanId, PlanOp,
    try_lower_arena_conjunct_with,
};
use crate::model::columnar::LogicalType;

/// Execution tier (`κ`) partitioning Tier 1 zero-DOM scan pushdown vs Tier 2 `VectorBatch`
/// morsels vs Tier 3 `JqVm` bytecode islands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TierKind {
    /// Tier 1: Direct zero-DOM scan pushdown (Parquet/CSV/NDJSON projected columns & predicates).
    Tier1ScanPushdown = 0,
    /// Tier 2: Vectorized `VectorBatch` columnar morsel execution.
    Tier2VectorBatch = 1,
    /// Tier 3: Resumable fork-stack `JqVm` bytecode island.
    Tier3JqVm = 2,
}

/// Runtime error effect (`ε`) of an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ErrorEffect {
    /// Cannot raise a runtime row error.
    Infallible = 0,
    /// Errors are explicitly captured by an enclosing `TryCatch` / `TRY_CAST`.
    Captured = 1,
    /// May raise a fail-fast runtime error (division by zero, overflow, invalid cast).
    Fallible = 2,
}

/// Estimated evaluation cost / selectivity class (`σ`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SelectivityClass {
    /// Cheap fixed-width equality/range/null test suitable for early filtering.
    High = 0,
    /// Medium-cost arithmetic or string transform.
    Medium = 1,
    /// Expensive pattern match, digest, or dynamic variant operation.
    Low = 2,
}

/// Referential purity (`π`) of an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PurityClass {
    /// Strictly pure and dialect-invariant.
    Pure = 0,
    /// Pure but semantics depend on the active [`EvalDialect`].
    DialectDependent = 1,
    /// Impure or opaque external embed.
    Impure = 2,
}

/// Four-component tier lattice `(κ, ε, σ, π)` assigned to an expression or operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TierLattice {
    /// Execution tier `κ`.
    pub kind: TierKind,
    /// Error effect `ε`.
    pub errors: ErrorEffect,
    /// Selectivity / cost class `σ`.
    pub selectivity: SelectivityClass,
    /// Purity class `π`.
    pub purity: PurityClass,
}

impl TierLattice {
    /// Component-wise join (least upper bound) of two lattice points.
    #[inline]
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        Self {
            kind: self.kind.max(other.kind),
            errors: self.errors.max(other.errors),
            selectivity: self.selectivity.max(other.selectivity),
            purity: self.purity.max(other.purity),
        }
    }
}

/// Complete Stage 4 classification output for an optimized [`PlanArena`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TierAssignment {
    /// Per-expression `(κ, ε, σ, π)` lattice point.
    pub expr_tiers: BTreeMap<ExprId, TierLattice>,
    /// Per-plan-node execution tier `κ`.
    pub plan_tiers: BTreeMap<PlanId, TierKind>,
    /// Selective Late Materialization (SLM) column evaluation order per `Scan` node:
    /// filtered fixed-width columns first, wide string/variant columns last.
    pub slm_column_order: BTreeMap<PlanId, Vec<usize>>,
}

/// Classifies every [`PlanId`] and referenced [`ExprId`] in `plan` under `(κ, ε, σ, π)` and
/// computes SLM column orderings for all `Scan` nodes.
#[must_use]
pub fn classify_plan_tiers(plan: &PlanArena) -> TierAssignment {
    let mut out = TierAssignment::default();
    for (idx, node) in plan.nodes().iter().enumerate() {
        let pid = PlanId(idx as u32);
        let tier = match &node.op {
            PlanOp::Scan {
                projection,
                pushed_predicates,
                ..
            } => {
                // Compute SLM column order: filtered columns first, then narrowest fixed-width
                // columns, with wide strings/lists/variants materialized last.
                let cols: Vec<(usize, usize)> = match projection {
                    Some(p) => p.iter().copied().enumerate().collect(),
                    None => (0..node.output_schema.len()).map(|i| (i, i)).collect(),
                };
                let mut ordered = cols;
                ordered.sort_by_key(|&(logical_i, phys_c)| {
                    let is_filtered = pushed_predicates.iter().any(|p| p.col == logical_i);
                    let width_rank = node
                        .output_schema
                        .get(logical_i)
                        .map_or(3u8, type_materialization_cost);
                    (!is_filtered, width_rank, phys_c)
                });
                out.slm_column_order
                    .insert(pid, ordered.into_iter().map(|(_, phys)| phys).collect());
                TierKind::Tier1ScanPushdown
            }
            PlanOp::Filter { input, predicate } => {
                let in_schema = plan
                    .node(*input)
                    .map_or(node.output_schema.as_slice(), |n| {
                        n.output_schema.as_slice()
                    });
                let mut local_cache = BTreeMap::new();
                let lat = classify_expr(
                    plan.exprs(),
                    *predicate,
                    in_schema,
                    node.dialect,
                    &mut local_cache,
                );
                out.expr_tiers.extend(local_cache);
                lat.kind
            }
            PlanOp::Project { input, exprs } => {
                let in_schema = plan
                    .node(*input)
                    .map_or(node.output_schema.as_slice(), |n| {
                        n.output_schema.as_slice()
                    });
                let mut local_cache = BTreeMap::new();
                let mut worst = TierKind::Tier2VectorBatch;
                for &e in exprs {
                    let lat =
                        classify_expr(plan.exprs(), e, in_schema, node.dialect, &mut local_cache);
                    worst = worst.max(lat.kind);
                }
                out.expr_tiers.extend(local_cache);
                worst
            }
            PlanOp::JqVm { .. } | PlanOp::Embed { .. } => TierKind::Tier3JqVm,
            _ => TierKind::Tier2VectorBatch,
        };
        out.plan_tiers.insert(pid, tier);
    }
    out
}

fn classify_expr(
    arena: &ExprArena,
    id: ExprId,
    schema: &[LogicalType],
    dialect: EvalDialect,
    cache: &mut BTreeMap<ExprId, TierLattice>,
) -> TierLattice {
    if let Some(&cached) = cache.get(&id) {
        return cached;
    }
    if try_lower_arena_conjunct_with(arena, id, |c| schema.get(c), dialect).is_some() {
        let lat = TierLattice {
            kind: TierKind::Tier1ScanPushdown,
            errors: ErrorEffect::Infallible,
            selectivity: SelectivityClass::High,
            purity: PurityClass::Pure,
        };
        cache.insert(id, lat);
        return lat;
    }
    let Some(node) = arena.node(id) else {
        return TierLattice {
            kind: TierKind::Tier2VectorBatch,
            errors: ErrorEffect::Infallible,
            selectivity: SelectivityClass::High,
            purity: PurityClass::Pure,
        };
    };
    let lat = match node {
        ExprNode::Col(_) | ExprNode::Lit(_) | ExprNode::Interval(_) | ExprNode::Param(_) => {
            TierLattice {
                kind: TierKind::Tier1ScanPushdown,
                errors: ErrorEffect::Infallible,
                selectivity: SelectivityClass::High,
                purity: PurityClass::Pure,
            }
        }
        ExprNode::Binary(op, l, r) => {
            let ll = classify_expr(arena, l, schema, dialect, cache);
            let rl = classify_expr(arena, r, schema, dialect, cache);
            let mut j = ll.join(rl);
            j.kind = j.kind.max(TierKind::Tier2VectorBatch);
            if matches!(
                op,
                crate::ir::BinaryOp::Add
                    | crate::ir::BinaryOp::Sub
                    | crate::ir::BinaryOp::Mul
                    | crate::ir::BinaryOp::Div
                    | crate::ir::BinaryOp::Mod
            ) {
                j.errors = j.errors.max(ErrorEffect::Fallible);
                j.purity = j.purity.max(PurityClass::DialectDependent);
            }
            j.selectivity = j.selectivity.max(SelectivityClass::Medium);
            j
        }
        ExprNode::Unary(op, a) => {
            let mut al = classify_expr(arena, a, schema, dialect, cache);
            al.kind = al.kind.max(TierKind::Tier2VectorBatch);
            if op == crate::ir::UnaryOp::Neg {
                al.errors = al.errors.max(ErrorEffect::Fallible);
            }
            al
        }
        ExprNode::Cast(a, _) => {
            let mut al = classify_expr(arena, a, schema, dialect, cache);
            al.kind = al.kind.max(TierKind::Tier2VectorBatch);
            al.errors = al.errors.max(ErrorEffect::Fallible);
            al.selectivity = al.selectivity.max(SelectivityClass::Medium);
            al
        }
        ExprNode::TryCatch(b, f) => {
            let bl = classify_expr(arena, b, schema, dialect, cache);
            let fl = classify_expr(arena, f, schema, dialect, cache);
            TierLattice {
                kind: bl.kind.max(fl.kind).max(TierKind::Tier2VectorBatch),
                errors: if fl.errors == ErrorEffect::Fallible {
                    ErrorEffect::Fallible
                } else {
                    ErrorEffect::Captured
                },
                selectivity: bl
                    .selectivity
                    .max(fl.selectivity)
                    .max(SelectivityClass::Medium),
                purity: bl.purity.max(fl.purity),
            }
        }
        ExprNode::Call(bi, s, n) => {
            use crate::ir::BuiltinId;
            let fallible = matches!(
                bi,
                BuiltinId::Abs
                    | BuiltinId::Mod
                    | BuiltinId::Repeat
                    | BuiltinId::ParseDate
                    | BuiltinId::ParseTimestamp
                    | BuiltinId::Strptime
                    | BuiltinId::ToTimestamp
                    | BuiltinId::MakeDate
                    | BuiltinId::MakeTimestamp
                    | BuiltinId::FromHex
                    | BuiltinId::Base64Decode
                    | BuiltinId::Base64UrlDecode
                    | BuiltinId::UrlDecode
            );
            let mut acc = TierLattice {
                kind: TierKind::Tier2VectorBatch,
                errors: if fallible {
                    ErrorEffect::Fallible
                } else {
                    ErrorEffect::Infallible
                },
                selectivity: match bi {
                    BuiltinId::SimilarTo | BuiltinId::Sha256 | BuiltinId::Md5 => {
                        SelectivityClass::Low
                    }
                    _ => SelectivityClass::Medium,
                },
                purity: if bi.is_deterministic() {
                    PurityClass::Pure
                } else {
                    PurityClass::Impure
                },
            };
            for &a in arena.args(s, n) {
                acc = acc.join(classify_expr(arena, a, schema, dialect, cache));
            }
            acc
        }
        ExprNode::PathGet(b, _, _) => {
            let mut bl = classify_expr(arena, b, schema, dialect, cache);
            bl.kind = bl.kind.max(TierKind::Tier2VectorBatch);
            bl.selectivity = bl.selectivity.max(SelectivityClass::Medium);
            bl
        }
        ExprNode::Between(a, l, h, _, _) => {
            let mut acc = classify_expr(arena, a, schema, dialect, cache)
                .join(classify_expr(arena, l, schema, dialect, cache))
                .join(classify_expr(arena, h, schema, dialect, cache));
            acc.kind = acc.kind.max(TierKind::Tier2VectorBatch);
            acc
        }
        ExprNode::InList(a, s, n) => {
            let mut acc = classify_expr(arena, a, schema, dialect, cache);
            for &item in arena.args(s, n) {
                acc = acc.join(classify_expr(arena, item, schema, dialect, cache));
            }
            acc.kind = acc.kind.max(TierKind::Tier2VectorBatch);
            acc
        }
        ExprNode::Case(s, n, el) => {
            let mut acc = TierLattice {
                kind: TierKind::Tier2VectorBatch,
                errors: ErrorEffect::Infallible,
                selectivity: SelectivityClass::Medium,
                purity: PurityClass::Pure,
            };
            for &a in arena.args(s, n * 2) {
                acc = acc.join(classify_expr(arena, a, schema, dialect, cache));
            }
            if let Some(e) = el {
                acc = acc.join(classify_expr(arena, e, schema, dialect, cache));
            }
            acc
        }
        ExprNode::IsDistinctFrom(l, r, _) => {
            let mut acc = classify_expr(arena, l, schema, dialect, cache)
                .join(classify_expr(arena, r, schema, dialect, cache));
            acc.kind = acc.kind.max(TierKind::Tier2VectorBatch);
            acc
        }
        ExprNode::OuterCol(..) | ExprNode::Subquery(_) => TierLattice {
            kind: TierKind::Tier3JqVm,
            errors: ErrorEffect::Fallible,
            selectivity: SelectivityClass::Low,
            purity: PurityClass::Impure,
        },
    };
    cache.insert(id, lat);
    lat
}

const fn type_materialization_cost(ty: &LogicalType) -> u8 {
    match ty {
        LogicalType::Null | LogicalType::Bool => 0,
        LogicalType::Int32 | LogicalType::Date32 => 1,
        LogicalType::Int64
        | LogicalType::UInt64
        | LogicalType::Float64
        | LogicalType::Timestamp64 { .. } => 2,
        LogicalType::Decimal { .. } => 3,
        LogicalType::Dict { .. } => 4,
        LogicalType::Utf8 | LogicalType::Binary => 5,
        LogicalType::Variant | LogicalType::Struct(_) | LogicalType::List(_) => 6,
    }
}
