//! Dialect-neutral intermediate representation for vectorized queries, arena-indexed plan DAGs,
//! and resumable `JqVm` bytecode.
//!
//! Defines expressions ([`Expr`]), scan-predicate extraction ([`extract_scan_predicates`]),
//! evaluation dialects ([`EvalDialect`], [`CmpMode`]), arena-indexed plan DAGs
//! ([`PlanGraph`], [`PlanOp`], [`PlanNodeId`]), operator specs ([`AggregateSpec`],
//! [`SortKey`], [`WindowSpec`]), and bytecode ([`JqProgram`]).
//!
//! This layer depends exclusively on [`crate::model`] and contains no execution or format code.

mod bytecode;
mod expr;
mod plan;

pub use bytecode::{Instr, JqProgram, Op, on_backtrack};
#[cfg(feature = "engine-vec")]
pub(crate) use expr::try_lower_compatible_conjunct_with;
pub use expr::{BinaryOp, Expr, UnaryOp, extract_scan_predicates, extract_scan_predicates_for};
pub use plan::{
    AggOp, AggregateSpec, FrameBound, FrameKind, PlanGraph, PlanNode, PlanNodeId, PlanOp,
    ScanSourceId, SortKey, WindowFrame, WindowOp, WindowSpec,
};

/// Evaluation semantics governing boolean logic, null propagation, and division edge cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum EvalDialect {
    /// Standard SQL three-valued logic (`NULL` propagates through comparisons and logic).
    #[default]
    Sql3vl,
    /// Two-valued jq logic (`null` and `false` are falsy; all other values are truthy; total
    /// cross-type ordering via [`CmpMode::JqTotalOrder`]).
    Jq2vl,
    /// Odin `sq` query dialect (`absent` != `null`): two-valued `==`/`!=` (`null == null` is
    /// `true`, `null != x` is `true`), `<`/`<=`/`>`/`>=` return `false` on `null` and require
    /// compatible types, `not null` is `true`, and safe division-by-zero returns `null`.
    Sq,
}

impl EvalDialect {
    /// Returns the ordering [`CmpMode`] paired with this evaluation dialect.
    #[inline]
    #[must_use]
    pub const fn cmp_mode(self) -> CmpMode {
        match self {
            Self::Sql3vl | Self::Sq => CmpMode::Sql3vl,
            Self::Jq2vl => CmpMode::JqTotalOrder,
        }
    }
}

/// Ordering comparison mode used by sort, top-k, and window operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum CmpMode {
    /// SQL three-valued ordering with explicit `nulls_first` placement and canonical float order.
    #[default]
    Sql3vl,
    /// Total ordering matching jq's cross-type rank (`null < false < true < number < string`).
    JqTotalOrder,
}
