//! Dual-arena query plan DAG ([`PlanArena`], [`PlanOp`], [`PlanId`]) paired with [`ExprArena`]
//! and operator specifications.

use alloc::string::String;
use alloc::vec::Vec;

use super::{EvalDialect, Expr, ExprArena, ExprId, JqProgram};
use crate::model::columnar::{LogicalType, ScalarValue, ScanPredicate};

/// Aggregate reduction operation over a group or full relation.
#[derive(Debug, Clone, Copy, PartialEq)]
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
    /// Distinct non-null row count of column `col` (`COUNT(DISTINCT col)`).
    CountDistinct(usize),
    /// Sum of distinct non-null values in column `col` (`SUM(DISTINCT col)`).
    SumDistinct(usize),
    /// Arithmetic mean of distinct non-null values in column `col` (`AVG(DISTINCT col)`).
    AvgDistinct(usize),
    /// Approximate distinct non-null count via UltraLogLog + FGRA estimator.
    ApproxCountDistinct(usize),
    /// Approximate quantile `q` in `[0.0, 1.0]` via deterministic KLL sketch (`K = 200`).
    ApproxQuantile {
        /// Zero-based source column index.
        col: usize,
        /// Target quantile fraction in `[0.0, 1.0]`.
        q: f64,
    },
    /// Approximate relative-error quantile `q` in `[0.0, 1.0]` with relative accuracy `alpha`
    /// via bounded DDSketch.
    ApproxQuantileRel {
        /// Zero-based source column index.
        col: usize,
        /// Target quantile fraction in `[0.0, 1.0]`.
        q: f64,
        /// Relative accuracy parameter (`alpha > 0`, e.g. `0.01`).
        alpha: f64,
    },
    /// SQL `GROUPING(...)` bitmask column for `ROLLUP` / `CUBE` / `GROUPING SETS`.
    ///
    /// Bit `i` in `mask` selects `group_by[i]`; output bits are `1` when the corresponding column
    /// is aggregated (NULL-padded) in the active grouping set and `0` when grouped.
    Grouping(u64),
}

/// Specification for grouped, ungrouped, or multi-set (`ROLLUP`/`CUBE`/`GROUPING SETS`) hash
/// aggregation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AggregateSpec {
    /// Zero-based group key column indices (empty for ungrouped global aggregation).
    pub group_by: Vec<usize>,
    /// Ordered list of aggregate operations to compute.
    pub aggs: Vec<AggOp>,
    /// Optional grouping sets (each entry lists active column indices from [`Self::group_by`]).
    ///
    /// Empty means a single standard `group_by` set with zero overhead on normal queries.
    pub grouping_sets: Vec<Vec<usize>>,
}

impl AggregateSpec {
    /// Creates a standard single-set [`AggregateSpec`] with empty `grouping_sets`.
    #[inline]
    #[must_use]
    pub const fn new(group_by: Vec<usize>, aggs: Vec<AggOp>) -> Self {
        Self {
            group_by,
            aggs,
            grouping_sets: Vec::new(),
        }
    }

    /// Creates a `GROUPING SETS` specification over `group_by`.
    #[inline]
    #[must_use]
    pub const fn with_grouping_sets(
        group_by: Vec<usize>,
        aggs: Vec<AggOp>,
        grouping_sets: Vec<Vec<usize>>,
    ) -> Self {
        Self {
            group_by,
            aggs,
            grouping_sets,
        }
    }

    /// Creates a `ROLLUP(group_by...)` specification emitting all `group_by.len() + 1` prefixes
    /// from full detail down to the grand total `()`.
    #[must_use]
    pub fn rollup(group_by: Vec<usize>, aggs: Vec<AggOp>) -> Self {
        let mut sets = Vec::with_capacity(group_by.len() + 1);
        for len in (0..=group_by.len()).rev() {
            sets.push(group_by[..len].to_vec());
        }
        Self {
            group_by,
            aggs,
            grouping_sets: sets,
        }
    }

    /// Creates a `CUBE(group_by...)` specification emitting all `2^k` subsets of `group_by`.
    ///
    /// # Panics
    /// Panics if `group_by.len() > 20`.
    #[must_use]
    pub fn cube(group_by: Vec<usize>, aggs: Vec<AggOp>) -> Self {
        assert!(group_by.len() <= 20, "CUBE supports at most 20 columns");
        let n = group_by.len();
        let total = 1usize << n;
        let mut sets = Vec::with_capacity(total);
        for mask in (0..total).rev() {
            let mut s = Vec::new();
            for (i, &col) in group_by.iter().enumerate() {
                if (mask & (1usize << (n - 1 - i))) != 0 {
                    s.push(col);
                }
            }
            sets.push(s);
        }
        Self {
            group_by,
            aggs,
            grouping_sets: sets,
        }
    }
}

/// Relational join semantics supported by hash join and sort-merge join operators.
///
/// Throughout the engine, the **left** input is the probe side and the **right** input is the
/// build side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum JoinKind {
    /// Standard inner join emitting matching `(left, right)` pairs.
    Inner,
    /// Left outer join preserving unmatched left rows with NULL-padded right columns.
    Left,
    /// Right outer join preserving unmatched right rows with NULL-padded left columns.
    Right,
    /// Full outer join preserving unmatched rows from both sides.
    Full,
    /// Left semi-join emitting each left row that has at least one matching right row.
    Semi,
    /// Left anti-join emitting each left row that has zero matching right rows.
    Anti,
    /// SQL 3VL mark join appending a nullable `Bool` mark column (`TRUE`/`FALSE`/`NULL`) to
    /// every left row.
    Mark,
    /// Scalar-subquery single join emitting `(left, right)` for 1 match, `(left, NULL)` for 0
    /// matches, and raising [`crate::engine::EngineError::CardinalityViolation`] on `> 1` matches.
    Single,
    /// Left duplicate-eliminating join (`delta(L) join_{IS NOT DISTINCT FROM} R`) for
    /// decorrelated subquery execution.
    LeftDelim,
    /// Right duplicate-eliminating join (`L join_{IS NOT DISTINCT FROM} delta(R)`) for
    /// decorrelated subquery execution.
    RightDelim,
}

/// Runtime dynamic-filter pushdown configuration for hash join build stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DynamicFilterPushdown {
    /// When `true`, the build stage constructs and publishes a 4-tier `DynamicFilter`.
    pub enabled: bool,
    /// When `true`, prefers higher-precision `BinaryFuse16` pushdown for Parquet/CSV scans.
    pub high_penalty_pushdown: bool,
}

/// Complete specification for a relational join (`HashJoin`, `SortMergeJoin`, or `DelimJoin`).
#[derive(Debug, Clone, PartialEq)]
pub struct JoinSpec {
    /// Join semantics (`Inner`, `Left`, `Right`, `Full`, `Semi`, `Anti`, `Mark`, `Single`,
    /// `LeftDelim`, `RightDelim`).
    pub kind: JoinKind,
    /// Zero-based equality key column indices on the left (probe) input.
    pub left_keys: Vec<usize>,
    /// Zero-based equality key column indices on the right (build) input.
    pub right_keys: Vec<usize>,
    /// Per-key `IS NOT DISTINCT FROM` flags (`true` matches `NULL == NULL`; empty defaults to
    /// all `false`, except `LeftDelim`/`RightDelim` which default to `IS NOT DISTINCT FROM`).
    pub null_eq: Vec<bool>,
    /// Optional arena-indexed residual predicate evaluated over concatenated
    /// `[left_cols..., right_cols...]`.
    pub residual: Option<(ExprArena, ExprId)>,
    /// Evaluation dialect governing residual predicate and 3VL mark semantics.
    pub dialect: EvalDialect,
    /// Runtime dynamic-filter pushdown configuration.
    pub dynamic_filter: DynamicFilterPushdown,
}

impl JoinSpec {
    /// Creates an equi-join [`JoinSpec`] with SQL 3VL semantics and standard `NULL != NULL`.
    #[inline]
    #[must_use]
    pub fn new(kind: JoinKind, left_keys: Vec<usize>, right_keys: Vec<usize>) -> Self {
        Self {
            kind,
            left_keys,
            right_keys,
            null_eq: Vec::new(),
            residual: None,
            dialect: EvalDialect::Sql3vl,
            dynamic_filter: DynamicFilterPushdown::default(),
        }
    }

    /// Configures per-key `IS NOT DISTINCT FROM` null equality flags.
    #[inline]
    #[must_use]
    pub fn with_null_eq(mut self, null_eq: Vec<bool>) -> Self {
        self.null_eq = null_eq;
        self
    }

    /// Attaches an arena-indexed residual predicate evaluated over `[left_cols..., right_cols...]`.
    #[inline]
    #[must_use]
    pub fn with_residual_arena(mut self, arena: ExprArena, expr: ExprId) -> Self {
        self.residual = Some((arena, expr));
        self
    }

    /// Convenience builder lowering a standalone [`Expr`] into the canonical [`ExprArena`]
    /// residual predicate over `[left_cols..., right_cols...]`.
    #[inline]
    #[must_use]
    pub fn with_residual_expr(mut self, expr: Expr) -> Self {
        let mut arena = ExprArena::new();
        let id = arena.lower_expr(&expr);
        self.residual = Some((arena, id));
        self
    }

    /// Returns `true` if a residual join predicate is attached.
    #[inline]
    #[must_use]
    pub const fn has_residual(&self) -> bool {
        self.residual.is_some()
    }

    /// Sets the evaluation dialect for residual and 3VL mark evaluation.
    #[inline]
    #[must_use]
    pub const fn with_dialect(mut self, dialect: EvalDialect) -> Self {
        self.dialect = dialect;
        self
    }

    /// Enables or configures dynamic-filter publishing from the build side.
    #[inline]
    #[must_use]
    pub const fn with_dynamic_filter(mut self, cfg: DynamicFilterPushdown) -> Self {
        self.dynamic_filter = cfg;
        self
    }

    /// Returns whether key position `i` treats `NULL` as equal (`IS NOT DISTINCT FROM`).
    #[inline]
    #[must_use]
    pub fn key_null_eq(&self, i: usize) -> bool {
        if let Some(&v) = self.null_eq.get(i) {
            v
        } else {
            matches!(self.kind, JoinKind::LeftDelim | JoinKind::RightDelim)
        }
    }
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

/// Null-handling mode for value/navigation window functions (`FIRST_VALUE`, `LAST_VALUE`,
/// `NTH_VALUE`, `LAG`, `LEAD`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum NullTreatment {
    /// Preserve null values in positional indexing (SQL default).
    #[default]
    RespectNulls,
    /// Skip null values when resolving positional values (`IGNORE NULLS`).
    IgnoreNulls,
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
        /// Null handling (`RESPECT NULLS` vs `IGNORE NULLS`).
        null_treatment: NullTreatment,
    },
    /// Value from `offset` rows following the current row (`LEAD(col, offset, default)`).
    Lead {
        /// Zero-based source column index.
        col: usize,
        /// Number of following rows to look ahead.
        offset: usize,
        /// Fallback value when out of partition bounds (`None` yields `NULL`).
        default: Option<ScalarValue>,
        /// Null handling (`RESPECT NULLS` vs `IGNORE NULLS`).
        null_treatment: NullTreatment,
    },
    /// First value in the active window frame (`FIRST_VALUE(col)`).
    FirstValue {
        /// Zero-based source column index.
        col: usize,
        /// Null handling (`RESPECT NULLS` vs `IGNORE NULLS`).
        null_treatment: NullTreatment,
    },
    /// Last value in the active window frame (`LAST_VALUE(col)`).
    LastValue {
        /// Zero-based source column index.
        col: usize,
        /// Null handling (`RESPECT NULLS` vs `IGNORE NULLS`).
        null_treatment: NullTreatment,
    },
    /// 1-based `n`-th value in the active window frame (`NTH_VALUE(col, n)`).
    NthValue {
        /// Zero-based source column index.
        col: usize,
        /// 1-based ordinal position inside the active frame (`0` yields `NULL`).
        n: usize,
        /// Null handling (`RESPECT NULLS` vs `IGNORE NULLS`).
        null_treatment: NullTreatment,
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
    /// Peer-group counting frame (`GROUPS BETWEEN ...`).
    Groups,
}

/// Frame exclusion clause removing rows relative to the current row / peer group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum FrameExclude {
    /// Include all rows in the frame (`EXCLUDE NO OTHERS`, SQL default).
    #[default]
    NoOthers,
    /// Exclude the current row (`EXCLUDE CURRENT ROW`).
    CurrentRow,
    /// Exclude the entire current peer group (`EXCLUDE GROUP`).
    Group,
    /// Exclude all peers of the current row except the current row itself (`EXCLUDE TIES`).
    Ties,
}

/// Calendar and fixed-duration interval offset for temporal `RANGE` window frames over
/// [`LogicalType::Date32`] and [`LogicalType::Timestamp64`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FrameInterval {
    /// Calendar months component (must be non-negative for frame bounds).
    pub months: i32,
    /// Whole calendar days component (must be non-negative for frame bounds).
    pub days: i32,
    /// Fixed nanosecond component (must be non-negative for frame bounds).
    pub nanos: i64,
}

impl FrameInterval {
    /// Creates a [`FrameInterval`] from `(months, days, nanos)`.
    #[inline]
    #[must_use]
    pub const fn new(months: i32, days: i32, nanos: i64) -> Self {
        Self {
            months,
            days,
            nanos,
        }
    }

    /// Creates a [`FrameInterval`] of `months` calendar months.
    #[inline]
    #[must_use]
    pub const fn from_months(months: i32) -> Self {
        Self::new(months, 0, 0)
    }

    /// Creates a [`FrameInterval`] of `days` whole days.
    #[inline]
    #[must_use]
    pub const fn from_days(days: i32) -> Self {
        Self::new(0, days, 0)
    }

    /// Creates a [`FrameInterval`] of `nanos` nanoseconds.
    #[inline]
    #[must_use]
    pub const fn from_nanos(nanos: i64) -> Self {
        Self::new(0, 0, nanos)
    }

    /// Returns `true` if all components are zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.months == 0 && self.days == 0 && self.nanos == 0
    }

    /// Returns `true` if any component is negative.
    #[inline]
    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.months < 0 || self.days < 0 || self.nanos < 0
    }
}

/// Endpoint of a [`WindowFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FrameBound {
    /// Start of the partition (`UNBOUNDED PRECEDING`).
    UnboundedPreceding,
    /// Relative preceding offset (`n PRECEDING`).
    Preceding(i64),
    /// Temporal interval preceding offset (`INTERVAL ... PRECEDING`).
    PrecedingInterval(FrameInterval),
    /// Current row or current peer group (`CURRENT ROW`).
    CurrentRow,
    /// Relative following offset (`n FOLLOWING`).
    Following(i64),
    /// Temporal interval following offset (`INTERVAL ... FOLLOWING`).
    FollowingInterval(FrameInterval),
    /// End of the partition (`UNBOUNDED FOLLOWING`).
    UnboundedFollowing,
}

/// Window frame clause specifying which rows contribute to framed window aggregates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WindowFrame {
    /// Physical `ROWS`, value-based `RANGE`, or peer-group `GROUPS` semantics.
    pub kind: FrameKind,
    /// Lower frame boundary.
    pub start: FrameBound,
    /// Upper frame boundary.
    pub end: FrameBound,
    /// Optional frame exclusion mode (`EXCLUDE NO OTHERS` by default).
    pub exclude: FrameExclude,
}

impl WindowFrame {
    /// Creates a [`WindowFrame`] with [`FrameExclude::NoOthers`].
    #[inline]
    #[must_use]
    pub const fn new(kind: FrameKind, start: FrameBound, end: FrameBound) -> Self {
        Self {
            kind,
            start,
            end,
            exclude: FrameExclude::NoOthers,
        }
    }

    /// Returns this frame with `exclude` applied.
    #[inline]
    #[must_use]
    pub const fn with_exclude(mut self, exclude: FrameExclude) -> Self {
        self.exclude = exclude;
        self
    }
}

impl Default for WindowFrame {
    #[inline]
    fn default() -> Self {
        Self {
            kind: FrameKind::Range,
            start: FrameBound::UnboundedPreceding,
            end: FrameBound::CurrentRow,
            exclude: FrameExclude::NoOthers,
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

/// Relational set operation kind (`UNION`, `INTERSECT`, `EXCEPT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SetOpKind {
    /// Set union (`UNION [ALL]`).
    Union,
    /// Set intersection (`INTERSECT [ALL]`).
    Intersect,
    /// Set difference (`EXCEPT [ALL]`).
    Except,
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
    /// Inline constant or expression row set (`VALUES (...), (...)`).
    Values {
        /// Row expressions referencing [`PlanArena::exprs`].
        rows: Vec<Vec<ExprId>>,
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
    /// Deduplication (`SELECT DISTINCT` or `SELECT DISTINCT ON (on_cols)`).
    Distinct {
        /// Upstream input node.
        input: PlanId,
        /// Key columns for `DISTINCT ON` (empty means all columns).
        on_cols: Vec<usize>,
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
    /// Row slice (`LIMIT` / `OFFSET`).
    Limit {
        /// Upstream input node.
        input: PlanId,
        /// Maximum rows to emit (`None` means unbounded).
        limit: Option<usize>,
        /// Leading rows to skip.
        offset: usize,
    },
    /// Physical hash join (`left` = probe, `right` = build).
    HashJoin {
        /// Left (probe) input.
        left: PlanId,
        /// Right (build) input.
        right: PlanId,
        /// Join specification.
        spec: JoinSpec,
    },
    /// Physical sort-merge join (`left` = probe, `right` = build).
    SortMergeJoin {
        /// Left input.
        left: PlanId,
        /// Right input.
        right: PlanId,
        /// Join specification.
        spec: JoinSpec,
    },
    /// Logical correlated dependent join (`LATERAL` / subquery link) eliminated during
    /// top-down Neumann–Kemper unnesting.
    DependentJoin {
        /// Outer (left) input providing correlated columns.
        left: PlanId,
        /// Inner (right) subquery input referencing `correlated_cols`.
        right: PlanId,
        /// Target join semantics (`Inner`, `Left`, `Semi`, `Anti`, `Mark`, `Single`).
        kind: JoinKind,
        /// Outer column indices referenced by `right`.
        correlated_cols: Vec<usize>,
        /// Optional residual predicate referencing concatenated `[left..., right...]` inside
        /// [`PlanArena::exprs`].
        residual: Option<ExprId>,
        /// Default non-null aggregate results for empty correlated groups (e.g. `COUNT(*) -> 0`),
        /// indexed relative to `right`'s output columns.
        agg_null_defaults: Vec<(usize, ScalarValue)>,
    },
    /// Physical duplicate-eliminating join produced by subquery decorrelation.
    DelimJoin {
        /// Outer input whose distinct correlation keys feed matching [`PlanOp::DelimGet`] nodes.
        left: PlanId,
        /// Decorrelated inner input containing one or more [`PlanOp::DelimGet`] scans.
        right: PlanId,
        /// Equi-join specification combining `left` and `right` on the delim keys.
        spec: JoinSpec,
        /// Unique identifier pairing this join with its [`PlanOp::DelimGet`] consumer(s).
        delim_id: u32,
        /// Outer column indices projected into `delim_tables[delim_id]` for [`PlanOp::DelimGet`].
        delim_cols: Vec<usize>,
        /// Post-join null-to-default replacements for unmatched outer rows (e.g. `COUNT(*) -> 0`),
        /// indexed relative to the joined output columns.
        agg_null_defaults: Vec<(usize, ScalarValue)>,
    },
    /// Distinct correlation-key scan fed by an enclosing [`PlanOp::DelimJoin`] with matching
    /// `delim_id`.
    DelimGet {
        /// Identifier of the enclosing [`PlanOp::DelimJoin`].
        delim_id: u32,
        /// Outer column indices projected by this duplicate-eliminated scan.
        cols: Vec<usize>,
    },
    /// Set operation (`UNION`, `INTERSECT`, `EXCEPT`).
    SetOp {
        /// Set operation kind.
        kind: SetOpKind,
        /// Left input relation.
        left: PlanId,
        /// Right input relation.
        right: PlanId,
        /// `true` for multiset (`ALL`), `false` for deduplicated set semantics.
        all: bool,
    },
    /// Unnest a list/variant array column into rows, optionally appending 1-based ordinality.
    Unnest {
        /// Upstream input relation.
        input: PlanId,
        /// Source column index containing list/array values.
        col: usize,
        /// `true` to append a 1-based `Int64` ordinality column (`WITH ORDINALITY`).
        with_ordinality: bool,
        /// `true` to emit a single NULL-padded row when the list is empty or NULL (`LEFT JOIN`).
        outer: bool,
    },
    /// Recursive CTE fixpoint (`WITH RECURSIVE [USING KEY (...)]`).
    RecursiveCte {
        /// CTE name referenced by [`PlanOp::CteRef`] inside `step`.
        name: String,
        /// Non-recursive anchor term.
        anchor: PlanId,
        /// Recursive step term referencing `CteRef(name)`.
        step: PlanId,
        /// `true` for `UNION ALL`, `false` for deduplicated `UNION`.
        union_all: bool,
        /// Optional retained-state key column indices (`USING KEY (...)`).
        using_key: Vec<usize>,
    },
    /// Reference to the working table of an enclosing [`PlanOp::RecursiveCte`].
    CteRef {
        /// Name of the referenced CTE.
        name: String,
    },
    /// Pivot rows into columns (`PIVOT ... ON ... USING ... [GROUP BY ...]`).
    Pivot {
        /// Upstream input relation.
        input: PlanId,
        /// Column index pivoted into output columns (`ON`).
        on_col: usize,
        /// Static `IN (...)` values (empty for dynamic discovery).
        in_values: Vec<ScalarValue>,
        /// Group-by column indices.
        group_by: Vec<usize>,
        /// Aggregate specifications `(op, alias)` evaluated per pivot value.
        aggs: Vec<(AggOp, String)>,
        /// `true` when executed via the 2-stage dynamic pivot path (`> 20` values or dynamic `ON`).
        dynamic: bool,
    },
    /// Unpivot multiple columns into `(name_col, value_col)` rows.
    Unpivot {
        /// Upstream input relation.
        input: PlanId,
        /// Source column indices to unpivot.
        value_cols: Vec<usize>,
        /// Source column names matching `value_cols`.
        value_col_names: Vec<String>,
        /// Output column name holding the source column label.
        name_col: String,
        /// Output column name holding the unpivoted value.
        value_col: String,
        /// `true` to retain rows whose unpivoted value is `NULL` (`INCLUDE NULLS`).
        include_nulls: bool,
    },
    /// Schema metadata inspection (`DESCRIBE <query>`).
    Describe {
        /// Input relation whose schema is described.
        input: PlanId,
    },
    /// Statistical summary inspection (`SUMMARIZE <query>`).
    Summarize {
        /// Input relation whose per-column statistics are summarized.
        input: PlanId,
    },
    /// Plan inspection (`EXPLAIN [ANALYZE] <query>`).
    Explain {
        /// Input query plan to explain (and execute when `analyze` is `true`).
        input: PlanId,
        /// `true` for `EXPLAIN ANALYZE`.
        analyze: bool,
    },
    /// Cross-language embedded query expression (`~lang{body}`).
    Embed {
        /// Optional upstream input feeding the embedded language.
        input: Option<PlanId>,
        /// Target language identifier (e.g. `"jsonpath"`, `"xpath"`, `"css"`, `"jq"`).
        lang: String,
        /// Raw embedded query source text.
        body: String,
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

impl PlanOp {
    /// Applies `f` to every child [`PlanId`] inside this operator, returning a transformed copy.
    pub fn try_map_children<E>(
        mut self,
        f: &mut impl FnMut(PlanId) -> Result<PlanId, E>,
    ) -> Result<Self, E> {
        match &mut self {
            Self::Filter { input, .. }
            | Self::Project { input, .. }
            | Self::Distinct { input, .. }
            | Self::Coalesce { input, .. }
            | Self::HashAggregate { input, .. }
            | Self::Window { input, .. }
            | Self::Sort { input, .. }
            | Self::TopK { input, .. }
            | Self::Limit { input, .. }
            | Self::Unnest { input, .. }
            | Self::Pivot { input, .. }
            | Self::Unpivot { input, .. }
            | Self::Describe { input }
            | Self::Summarize { input }
            | Self::Explain { input, .. }
            | Self::JqVm { input, .. }
            | Self::Sink { input, .. } => *input = f(*input)?,
            Self::HashJoin { left, right, .. }
            | Self::SortMergeJoin { left, right, .. }
            | Self::DependentJoin { left, right, .. }
            | Self::DelimJoin { left, right, .. }
            | Self::SetOp { left, right, .. } => {
                *left = f(*left)?;
                *right = f(*right)?;
            }
            Self::RecursiveCte { anchor, step, .. } => {
                *anchor = f(*anchor)?;
                *step = f(*step)?;
            }
            Self::Embed {
                input: Some(inp), ..
            } => *inp = f(*inp)?,
            Self::Scan { .. }
            | Self::Values { .. }
            | Self::DelimGet { .. }
            | Self::CteRef { .. }
            | Self::Embed { input: None, .. } => {}
        }
        Ok(self)
    }

    /// Invokes `f` on every direct child [`PlanId`] of this operator.
    pub fn for_each_child(&self, mut f: impl FnMut(PlanId)) {
        match self {
            Self::Filter { input, .. }
            | Self::Project { input, .. }
            | Self::Distinct { input, .. }
            | Self::Coalesce { input, .. }
            | Self::HashAggregate { input, .. }
            | Self::Window { input, .. }
            | Self::Sort { input, .. }
            | Self::TopK { input, .. }
            | Self::Limit { input, .. }
            | Self::Unnest { input, .. }
            | Self::Pivot { input, .. }
            | Self::Unpivot { input, .. }
            | Self::Describe { input }
            | Self::Summarize { input }
            | Self::Explain { input, .. }
            | Self::JqVm { input, .. }
            | Self::Sink { input, .. } => f(*input),
            Self::HashJoin { left, right, .. }
            | Self::SortMergeJoin { left, right, .. }
            | Self::DependentJoin { left, right, .. }
            | Self::DelimJoin { left, right, .. }
            | Self::SetOp { left, right, .. } => {
                f(*left);
                f(*right);
            }
            Self::RecursiveCte { anchor, step, .. } => {
                f(*anchor);
                f(*step);
            }
            Self::Embed {
                input: Some(inp), ..
            } => f(*inp),
            Self::Scan { .. }
            | Self::Values { .. }
            | Self::DelimGet { .. }
            | Self::CteRef { .. }
            | Self::Embed { input: None, .. } => {}
        }
    }
}

/// Node inside a [`PlanArena`], tagged with its [`EvalDialect`], output schema, and optional
/// output column names.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanNode<Op = PlanOp> {
    /// Evaluation dialect governing this operator.
    pub dialect: EvalDialect,
    /// Operator payload.
    pub op: Op,
    /// Output logical column schema.
    pub output_schema: Vec<LogicalType>,
    /// Optional output column names parallel to [`Self::output_schema`].
    pub output_names: Vec<String>,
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
        self.add_named_node(dialect, op, output_schema, Vec::new())
    }

    /// Inserts a node with explicit output column names, updates the root, and returns its [`PlanId`].
    pub fn add_named_node(
        &mut self,
        dialect: EvalDialect,
        op: Op,
        output_schema: Vec<LogicalType>,
        output_names: Vec<String>,
    ) -> PlanId {
        let id = PlanId(u32::try_from(self.nodes.len()).expect("PlanArena exceeded u32::MAX"));
        self.nodes.push(PlanNode {
            dialect,
            op,
            output_schema,
            output_names,
        });
        self.root = Some(id);
        id
    }

    /// Explicitly sets the root [`PlanId`].
    #[inline]
    pub fn set_root(&mut self, root: PlanId) {
        self.root = Some(root);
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

    /// Returns a mutable reference to the [`PlanNode`] at `id`.
    #[inline]
    #[must_use]
    pub fn node_mut(&mut self, id: PlanId) -> Option<&mut PlanNode<Op>> {
        self.nodes.get_mut(id.0 as usize)
    }

    /// Returns all nodes stored in this arena.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[PlanNode<Op>] {
        &self.nodes
    }

    /// Returns a mutable slice of all nodes stored in this arena.
    #[inline]
    #[must_use]
    pub fn nodes_mut(&mut self) -> &mut [PlanNode<Op>] {
        &mut self.nodes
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
