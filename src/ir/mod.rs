//! Dialect-neutral intermediate representation for vectorized queries.
//!
//! Defines expressions ([`Expr`]), scan-predicate extraction ([`extract_scan_predicates`]),
//! evaluation dialects ([`EvalDialect`], [`CmpMode`]), and physical operator plans
//! ([`AggregateSpec`], [`SortKey`], [`WindowSpec`]).
//!
//! This layer depends exclusively on [`crate::model`] and contains no execution or format code.

mod expr;
mod plan;

pub use expr::{BinaryOp, Expr, UnaryOp, extract_scan_predicates};
pub use plan::{
    AggOp, AggregateSpec, FrameBound, FrameKind, SortKey, WindowFrame, WindowOp, WindowSpec,
};

/// Evaluation semantics governing boolean logic, null propagation, and division edge cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EvalDialect {
    /// Standard SQL three-valued logic (`NULL` propagates through comparisons and logic).
    #[default]
    Sql3vl,
    /// Two-valued jq logic (`null` and `false` are falsy; all other values are truthy).
    Jq2vl,
    /// BigQuery-compatible SQL three-valued logic with safe division-by-zero (`NULL`).
    Bq,
}

/// Ordering comparison mode used by sort, top-k, and window operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CmpMode {
    /// SQL three-valued ordering with explicit `nulls_first` placement and canonical float order.
    #[default]
    Sql3vl,
    /// Total ordering matching jq's cross-type rank (`null < false < true < number < string`).
    JqTotalOrder,
}
