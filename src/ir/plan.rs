//! Physical operator specifications for aggregation, sorting, and window functions.

use alloc::vec::Vec;

use super::CmpMode;
use crate::model::columnar::ScalarValue;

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
    /// Ordering comparison mode used for `order_by` sorting and peer grouping.
    pub cmp_mode: CmpMode,
}

impl WindowSpec {
    /// Creates a new [`WindowSpec`] with [`CmpMode::Sql3vl`].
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
            cmp_mode: CmpMode::Sql3vl,
        }
    }

    /// Sets the ordering [`CmpMode`] for intra-partition sorting and peer detection.
    #[inline]
    #[must_use]
    pub const fn with_cmp_mode(mut self, cmp_mode: CmpMode) -> Self {
        self.cmp_mode = cmp_mode;
        self
    }
}
