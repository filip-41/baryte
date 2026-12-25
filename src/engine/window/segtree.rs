//! Read-only bottom-up iterative Segment Tree for `O(log N)` associative range queries over
//! arbitrary `RANGE` window frames (zero floating-point subtraction drift).

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::CmpMode;
use crate::model::columnar::ColumnVector;

use super::agg::cmp_window_val;

/// Associative monoid for read-only [`SegmentTree`] window range queries.
pub(super) trait WindowMonoid {
    /// Element / aggregate state type.
    type Item: Clone;

    /// Identity element for an empty range.
    fn identity(&self) -> Self::Item;

    /// Associative binary combination (`combine(a, identity) == a`, `combine(identity, b) == b`).
    fn combine(&self, a: &Self::Item, b: &Self::Item) -> Self::Item;
}

/// Compact `2 * n` bottom-up iterative read-only Segment Tree built in `O(N)` and queried over any
/// inclusive range `[lo, hi]` in `O(log N)`.
pub(super) struct SegmentTree<M: WindowMonoid> {
    n: usize,
    nodes: Vec<M::Item>,
    monoid: M,
}

impl<M: WindowMonoid> SegmentTree<M> {
    /// Builds a read-only segment tree over `leaves` in `O(N)` time and `2 * N` slots.
    pub(super) fn build(monoid: M, leaves: impl ExactSizeIterator<Item = M::Item>) -> Self {
        let n = leaves.len();
        if n == 0 {
            return Self {
                n: 0,
                nodes: Vec::new(),
                monoid,
            };
        }
        let id = monoid.identity();
        let mut nodes = vec![id; 2 * n];
        for (i, item) in leaves.enumerate() {
            nodes[n + i] = item;
        }
        for i in (1..n).rev() {
            nodes[i] = monoid.combine(&nodes[i << 1], &nodes[(i << 1) | 1]);
        }
        Self { n, nodes, monoid }
    }

    /// Evaluates the associative fold over the inclusive interval `[lo, hi]` in `O(log N)`.
    ///
    /// Returns [`WindowMonoid::identity`] when `lo > hi` or `lo >= self.n`.
    #[inline]
    pub(super) fn query(&self, lo: usize, hi: usize) -> M::Item {
        if self.n == 0 || lo > hi || lo >= self.n {
            return self.monoid.identity();
        }
        let mut left = lo + self.n;
        let mut right = hi.min(self.n - 1) + self.n;
        let mut acc_left = self.monoid.identity();
        let mut acc_right = self.monoid.identity();
        while left <= right {
            if (left & 1) == 1 {
                acc_left = self.monoid.combine(&acc_left, &self.nodes[left]);
                left += 1;
            }
            if (right & 1) == 0 {
                acc_right = self.monoid.combine(&self.nodes[right], &acc_right);
                if right == 0 {
                    break;
                }
                right -= 1;
            }
            left >>= 1;
            right >>= 1;
        }
        self.monoid.combine(&acc_left, &acc_right)
    }
}

/// Exact row-count monoid for `COUNT(*)` and `COUNT(col)`.
pub(super) struct CountMonoid;

impl WindowMonoid for CountMonoid {
    type Item = i64;

    #[inline]
    fn identity(&self) -> Self::Item {
        0
    }

    #[inline]
    fn combine(&self, a: &Self::Item, b: &Self::Item) -> Self::Item {
        a + b
    }
}

/// Exact integer `(sum, non_null_count)` monoid for `SUM` and `AVG`.
pub(super) struct SumI128Monoid;

impl WindowMonoid for SumI128Monoid {
    type Item = (i128, u64);

    #[inline]
    fn identity(&self) -> Self::Item {
        (0, 0)
    }

    #[inline]
    fn combine(&self, a: &Self::Item, b: &Self::Item) -> Self::Item {
        (a.0.wrapping_add(b.0), a.1 + b.1)
    }
}

/// Floating-point `(sum, non_null_count)` monoid for `SUM` and `AVG` with zero subtraction drift.
pub(super) struct SumF64Monoid;

impl WindowMonoid for SumF64Monoid {
    type Item = (f64, u64);

    #[inline]
    fn identity(&self) -> Self::Item {
        (0.0, 0)
    }

    #[inline]
    fn combine(&self, a: &Self::Item, b: &Self::Item) -> Self::Item {
        (a.0 + b.0, a.1 + b.1)
    }
}

/// Generic row-index `MIN`/`MAX` monoid over any [`ColumnVector`] (including `Float64` with
/// DuckDB NaN order, `StringView`, `Dictionary`, and `Variant`) storing only `Option<u32>`.
pub(super) struct MinMaxRowMonoid<'a, 'src> {
    pub(super) col: &'a ColumnVector<'src>,
    pub(super) cmp_mode: CmpMode,
    pub(super) is_max: bool,
}

impl WindowMonoid for MinMaxRowMonoid<'_, '_> {
    type Item = Option<u32>;

    #[inline]
    fn identity(&self) -> Self::Item {
        None
    }

    #[inline]
    fn combine(&self, a: &Self::Item, b: &Self::Item) -> Self::Item {
        match (*a, *b) {
            (None, x) | (x, None) => x,
            (Some(ra), Some(rb)) => {
                let ord = cmp_window_val(self.col, ra as usize, rb as usize, self.cmp_mode);
                if (self.is_max && ord == Ordering::Less)
                    || (!self.is_max && ord == Ordering::Greater)
                {
                    Some(rb)
                } else {
                    Some(ra)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{ColumnData, LogicalType};

    #[test]
    fn segment_tree_matches_naive_scan_for_sum_and_minmax() {
        let vals = [1e16, 1.0, -5.0, 2.5, f64::NAN, 100.0, -20.0, 3.0, 4.0];
        let f_tree = SegmentTree::build(SumF64Monoid, vals.iter().map(|&v| (v, 1u64)));
        for lo in 0..vals.len() {
            for hi in lo..vals.len() {
                let (got_s, got_c) = f_tree.query(lo, hi);
                assert_eq!(got_c, (hi - lo + 1) as u64);
                let naive_s: f64 = vals[lo..=hi].iter().copied().sum();
                if naive_s.is_nan() {
                    assert!(got_s.is_nan());
                } else {
                    assert!(
                        (got_s - naive_s).abs() <= 1e-9,
                        "lo={lo} hi={hi}: {got_s} vs {naive_s}"
                    );
                }
            }
        }
        // Empty range returns identity.
        assert_eq!(f_tree.query(3, 1), (0.0, 0));

        // Exact integer monoid check.
        let ints = [10i128, -3, 7, 100, -50];
        let i_tree = SegmentTree::build(SumI128Monoid, ints.iter().map(|&v| (v, 1u64)));
        for lo in 0..ints.len() {
            for hi in lo..ints.len() {
                let expected: i128 = ints[lo..=hi].iter().copied().sum();
                assert_eq!(i_tree.query(lo, hi), (expected, (hi - lo + 1) as u64));
            }
        }

        // Min/Max with NaN and arbitrary ranges.
        let col = ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vals.to_vec()));
        let min_tree = SegmentTree::build(
            MinMaxRowMonoid {
                col: &col,
                cmp_mode: CmpMode::Sql3vl,
                is_max: false,
            },
            (0..vals.len() as u32).map(Some),
        );
        let max_tree = SegmentTree::build(
            MinMaxRowMonoid {
                col: &col,
                cmp_mode: CmpMode::Sql3vl,
                is_max: true,
            },
            (0..vals.len() as u32).map(Some),
        );
        for lo in 0..vals.len() {
            for hi in lo..vals.len() {
                let min_r = min_tree.query(lo, hi).unwrap() as usize;
                let max_r = max_tree.query(lo, hi).unwrap() as usize;
                let mut exp_min = lo;
                let mut exp_max = lo;
                for i in (lo + 1)..=hi {
                    if cmp_window_val(&col, i, exp_min, CmpMode::Sql3vl) == Ordering::Less {
                        exp_min = i;
                    }
                    if cmp_window_val(&col, i, exp_max, CmpMode::Sql3vl) == Ordering::Greater {
                        exp_max = i;
                    }
                }
                assert_eq!(
                    cmp_window_val(&col, min_r, exp_min, CmpMode::Sql3vl),
                    Ordering::Equal,
                    "min mismatch on [{lo}, {hi}]"
                );
                assert_eq!(
                    cmp_window_val(&col, max_r, exp_max, CmpMode::Sql3vl),
                    Ordering::Equal,
                    "max mismatch on [{lo}, {hi}]"
                );
            }
        }
    }
}
