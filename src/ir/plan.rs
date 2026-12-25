//! Dual-arena query plan DAG ([`PlanArena`], [`PlanOp`], [`PlanId`]) paired with [`ExprArena`]
//! and operator specifications.

use alloc::string::String;
use alloc::vec::Vec;

use super::{EvalDialect, ExprArena, ExprId, JqProgram};
use crate::model::columnar::{LogicalType, ScalarValue, ScanPredicate};

/// Aggregate reduction operation over a group or full relation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AggOp {
    /// Total row count including nulls (`COUNT(*)`).
    CountStar,
    /// Non-null row count of column `col` (`COUNT(col)`).
    Count(usize),
    /// Sum of non-null values in column `col` (`SUM(col)`).
    Sum(usize),
    /// Minimum non-null value in column `col` (`MIN(col)`).
    Min(usize),
    /// Maximum non-null value in column `col` (`MAX(col)`).
    Max(usize),
    /// Arithmetic mean of non-null values in column `col` (`AVG(col)`).
    Avg(usize),
}

/// Specification for grouped or ungrouped hash aggregation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AggregateSpec {
    /// Zero-based group key column indices (empty for ungrouped global aggregation).
    pub group_by: Vec<usize>,
    /// Ordered list of aggregate operations to compute.
    pub aggs: Vec<AggOp>,
}

/// Sort key specification for `ORDER BY`, `TopK`, and window ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SortKey {
    /// Zero-based column index to order by.
    pub col: usize,
    /// `true` for descending order, `false` for ascending order.
    pub descending: bool,
    /// `true` to place nulls before non-null values, `false` for nulls last.
    pub nulls_first: bool,
}

impl SortKey {
    /// Creates an ascending sort key with nulls placed last.
    #[inline]
    #[must_use]
    pub const fn asc(col: usize) -> Self {
        Self {
            col,
            descending: false,
            nulls_first: false,
        }
    }

    /// Creates a descending sort key with nulls placed last.
    #[inline]
    #[must_use]
    pub const fn desc(col: usize) -> Self {
        Self {
            col,
            descending: true,
            nulls_first: false,
        }
    }
}

/// Window function evaluated over a partitioned and ordered relation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum WindowOp {
    /// Sequential 1-based row number within each partition (`ROW_NUMBER()`).
    RowNumber,
    /// Peer rank with gaps (`RANK()`).
    Rank,
    /// Peer rank without gaps (`DENSE_RANK()`).
    DenseRank,
    /// Value from `offset` rows preceding the current row (`LAG(col, offset, default)`).
    Lag {
        /// Zero-based source column index.
        col: usize,
        /// Number of preceding rows to look back.
        offset: usize,
        /// Fallback value when out of partition bounds (`None` yields `NULL`).
        default: Option<ScalarValue>,
    },
    /// Value from `offset` rows following the current row (`LEAD(col, offset, default)`).
    Lead {
        /// Zero-based source column index.
        col: usize,
        /// Number of following rows to look ahead.
        offset: usize,
        /// Fallback value when out of partition bounds (`None` yields `NULL`).
        default: Option<ScalarValue>,
    },
    /// Framed sum over column `col` (`SUM(col) OVER (...)`).
    Sum(usize),
    /// Framed average over column `col` (`AVG(col) OVER (...)`).
    Avg(usize),
    /// Framed non-null count over column `col` (`COUNT(col) OVER (...)`).
    Count(usize),
    /// Framed row count (`COUNT(*) OVER (...)`).
    CountStar,
    /// Framed minimum over column `col` (`MIN(col) OVER (...)`).
    Min(usize),
    /// Framed maximum over column `col` (`MAX(col) OVER (...)`).
    Max(usize),
}

/// Unit governing how window frame offsets are interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FrameKind {
    /// Physical row-offset frame (`ROWS BETWEEN ...`).
    Rows,
    /// Logical value/peer-range frame (`RANGE BETWEEN ...`).
    Range,
}

/// Endpoint of a [`WindowFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FrameBound {
    /// Start of the partition (`UNBOUNDED PRECEDING`).
    UnboundedPreceding,
    /// Relative preceding offset (`n PRECEDING`).
    Preceding(i64),
    /// Current row or current peer group (`CURRENT ROW`).
    CurrentRow,
    /// Relative following offset (`n FOLLOWING`).
    Following(i64),
    /// End of the partition (`UNBOUNDED FOLLOWING`).
    UnboundedFollowing,
}

/// Window frame clause specifying which rows contribute to framed window aggregates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowFrame {
    /// Physical `ROWS` or value-based `RANGE` semantics.
    pub kind: FrameKind,
    /// Lower frame boundary.
    pub start: FrameBound,
    /// Upper frame boundary.
    pub end: FrameBound,
}

impl Default for WindowFrame {
    #[inline]
    fn default() -> Self {
        Self {
            kind: FrameKind::Range,
            start: FrameBound::UnboundedPreceding,
            end: FrameBound::CurrentRow,
        }
    }
}

/// Complete specification for a vectorized window operator.
///
/// Ordering and peer-equality comparison semantics are supplied by the enclosing [`PlanNode`]'s
/// [`EvalDialect::cmp_mode`].
#[derive(Debug, Clone, PartialEq)]
pub struct WindowSpec {
    /// Zero-based partition key columns (empty means a single partition).
    pub partition_by: Vec<usize>,
    /// Intra-partition sort keys.
    pub order_by: Vec<SortKey>,
    /// Window frame applied to framed aggregate functions.
    pub frame: WindowFrame,
    /// Window functions appended to the output schema in order.
    pub funcs: Vec<WindowOp>,
}

impl WindowSpec {
    /// Creates a new [`WindowSpec`].
    #[inline]
    #[must_use]
    pub fn new(
        partition_by: Vec<usize>,
        order_by: Vec<SortKey>,
        frame: WindowFrame,
        funcs: Vec<WindowOp>,
    ) -> Self {
        Self {
            partition_by,
            order_by,
            frame,
            funcs,
        }
    }
}

/// Compact arena index referencing a node inside a [`PlanArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlanId(pub u32);

/// Format-agnostic logical identifier for a scan source.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ScanSourceId {
    /// Positional input stream (`0` = primary input).
    Input(u32),
    /// Named relation, CTE, or `--with` binding.
    Named(String),
}

/// Relational and VM operator node kinds stored inside [`PlanArena`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PlanOp {
    /// Format-agnostic scan with optional projection and pushed predicates.
    Scan {
        /// Logical scan target.
        source: ScanSourceId,
        /// Optional projected column indices.
        projection: Option<Vec<usize>>,
        /// Pushed single-column scan predicates.
        pushed_predicates: Vec<ScanPredicate>,
    },
    /// Row-level filter predicate referencing [`PlanArena::exprs`].
    Filter {
        /// Upstream input node.
        input: PlanId,
        /// Boolean filter expression inside [`PlanArena::exprs`].
        predicate: ExprId,
    },
    /// Column projection / computed expressions referencing [`PlanArena::exprs`].
    Project {
        /// Upstream input node.
        input: PlanId,
        /// Output expressions in schema order inside [`PlanArena::exprs`].
        exprs: Vec<ExprId>,
    },
    /// Batch coalescing and lifetime-boundary dead-buffer compaction.
    Coalesce {
        /// Upstream input node.
        input: PlanId,
        /// Target row count per emitted batch.
        target_batch_size: usize,
    },
    /// Grouped or ungrouped hash aggregation.
    HashAggregate {
        /// Upstream input node.
        input: PlanId,
        /// Aggregation specification.
        spec: AggregateSpec,
    },
    /// Partitioned / ordered window evaluation.
    Window {
        /// Upstream input node.
        input: PlanId,
        /// Window specification.
        spec: WindowSpec,
    },
    /// Full relation sort (comparison mode governed by [`PlanNode::dialect`]).
    Sort {
        /// Upstream input node.
        input: PlanId,
        /// Sort keys.
        keys: Vec<SortKey>,
    },
    /// Bounded top-K sort (comparison mode governed by [`PlanNode::dialect`]).
    TopK {
        /// Upstream input node.
        input: PlanId,
        /// Sort keys.
        keys: Vec<SortKey>,
        /// Maximum output rows.
        limit: usize,
    },
    /// Resumable fork-stack `JqVm` evaluation with pass-through columns.
    JqVm {
        /// Upstream input node.
        input: PlanId,
        /// Compiled bytecode program.
        program: JqProgram,
        /// Zero-copy pass-through relational columns.
        passthrough_cols: Vec<usize>,
        /// Column index fed as `.` input.
        input_col: usize,
    },
    /// Terminal sink boundary specifying deterministic order preservation.
    Sink {
        /// Upstream input node.
        input: PlanId,
        /// `true` when deterministic input order must be preserved.
        maintain_order: bool,
    },
}

/// Node inside a [`PlanArena`], tagged with its [`EvalDialect`] and output schema.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanNode<Op = PlanOp> {
    /// Evaluation dialect governing this operator.
    pub dialect: EvalDialect,
    /// Operator payload.
    pub op: Op,
    /// Output logical column schema.
    pub output_schema: Vec<LogicalType>,
}

/// Dual-arena query plan DAG storing flat [`PlanNode`]s alongside a flat [`ExprArena`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlanArena<Op = PlanOp> {
    nodes: Vec<PlanNode<Op>>,
    exprs: ExprArena,
    root: Option<PlanId>,
}

impl<Op> Default for PlanArena<Op> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<Op> PlanArena<Op> {
    /// Creates an empty dual-arena plan DAG.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            exprs: ExprArena::new(),
            root: None,
        }
    }

    /// Returns a shared reference to the companion [`ExprArena`].
    #[inline]
    #[must_use]
    pub const fn exprs(&self) -> &ExprArena {
        &self.exprs
    }

    /// Returns a mutable reference to the companion [`ExprArena`].
    #[inline]
    #[must_use]
    pub const fn exprs_mut(&mut self) -> &mut ExprArena {
        &mut self.exprs
    }

    /// Inserts a node into the arena, updates the root, and returns its [`PlanId`].
    pub fn add_node(
        &mut self,
        dialect: EvalDialect,
        op: Op,
        output_schema: Vec<LogicalType>,
    ) -> PlanId {
        let id = PlanId(u32::try_from(self.nodes.len()).expect("PlanArena exceeded u32::MAX"));
        self.nodes.push(PlanNode {
            dialect,
            op,
            output_schema,
        });
        self.root = Some(id);
        id
    }

    /// Returns the root [`PlanId`], if any.
    #[inline]
    #[must_use]
    pub const fn root(&self) -> Option<PlanId> {
        self.root
    }

    /// Returns the [`PlanNode`] at `id`.
    #[inline]
    #[must_use]
    pub fn node(&self, id: PlanId) -> Option<&PlanNode<Op>> {
        self.nodes.get(id.0 as usize)
    }

    /// Returns the number of nodes in this plan.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if this plan contains zero nodes.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}
