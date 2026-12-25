//! Ungrouped 4-way unrolled SIMD aggregate accumulators backed by single-group [`GroupAggStates`].

use alloc::vec;
use alloc::vec::Vec;

use crate::ir::AggOp;
use crate::model::columnar::{BATCH_SIZE, ColumnData, LogicalType, OwnedBatch, VectorBatch};

use super::super::EngineError;
use super::state::{GroupAggCol, GroupAggStates, f64_max, f64_min};

static ZERO_GROUP_IDS: [u32; BATCH_SIZE] = [0; BATCH_SIZE];

/// Worker-local ungrouped aggregate accumulator.
pub(crate) struct UngroupedState {
    states: GroupAggStates,
}

impl UngroupedState {
    pub(crate) fn new(ops: &[AggOp], input_schema: &[LogicalType]) -> Result<Self, EngineError> {
        let mut states = GroupAggStates::new(ops, input_schema)?;
        states.push_empty_group();
        Ok(Self { states })
    }

    pub(crate) fn consume_batch(&mut self, batch: &VectorBatch<'_>) -> Result<(), EngineError> {
        let n = batch.len();
        if n == 0 {
            return Ok(());
        }
        let sel = batch.sel.as_deref();
        let raw_len = batch.raw_len;
        let overflow;
        let gids: &[u32] = if n <= BATCH_SIZE {
            &ZERO_GROUP_IDS[..n]
        } else {
            overflow = vec![0u32; n];
            &overflow
        };

        macro_rules! fast_sum {
            ($col:expr, $sum:expr, $mark:expr, $on_cnt:expr, $add:expr, $($flat_var:ident => $fast_fn:ident),+) => {
                if sel.is_none() && $col.is_fast_all_valid() {
                    match &$col.data {
                        $(ColumnData::$flat_var(v) => {
                            let (s, cnt) = $fast_fn(&v[..raw_len]);
                            if cnt > 0 {
                                $sum[0] = ($add)($sum[0], s)?;
                                ($on_cnt)(&mut $mark[0], cnt);
                            }
                            continue;
                        })+
                        _ => {}
                    }
                }
            };
        }

        macro_rules! fast_minmax {
            ($col:expr, $val:expr, $has:expr, $is_max:expr, $min_fn:expr, $max_fn:expr, $($var:ident => ($fmin:expr, $fmax:expr, $conv:expr)),+) => {
                if sel.is_none() && $col.is_fast_all_valid() {
                    let m_opt = match &$col.data {
                        $(ColumnData::$var(v) => minmax_4way(&v[..raw_len], if *$is_max { $fmax } else { $fmin }).map($conv),)+
                        _ => None,
                    };
                    if let Some(m) = m_opt {
                        $val[0] = if $has[0] == 0 {
                            $has[0] = 1;
                            m
                        } else if *$is_max {
                            ($max_fn)($val[0], m)
                        } else {
                            ($min_fn)($val[0], m)
                        };
                        continue;
                    }
                }
            };
        }

        for (&op, agg_col) in self.states.ops.iter().zip(self.states.cols.iter_mut()) {
            match (op, &mut *agg_col) {
                (AggOp::CountStar, GroupAggCol::Count(c)) => {
                    c[0] += n as i64;
                    continue;
                }
                (AggOp::Count(col_idx), GroupAggCol::Count(c)) if sel.is_none() => {
                    let col = &batch.columns[col_idx];
                    let simple = !matches!(
                        col.data,
                        ColumnData::Constant { .. }
                            | ColumnData::Dictionary { .. }
                            | ColumnData::Variant(_)
                    );
                    if simple && col.is_fast_all_valid() {
                        c[0] += raw_len as i64;
                        continue;
                    } else if simple && let Some(bm) = col.validity() {
                        c[0] += bm.count_valid() as i64;
                        continue;
                    }
                }
                (AggOp::Sum(c), GroupAggCol::SumI128(s, h)) => {
                    fast_sum!(&batch.columns[c], s, h, |m: &mut u8, _| *m = 1, |a: i128, b| a.checked_add(b).ok_or(EngineError::Overflow), FlatI64 => sum_i64_4way, FlatU64 => sum_u64_4way, FlatI32 => sum_i32_4way);
                }
                (AggOp::Avg(c), GroupAggCol::AvgI128(s, cnt, _)) => {
                    fast_sum!(&batch.columns[c], s, cnt, |m: &mut u64, n| *m += n, |a: i128, b| a.checked_add(b).ok_or(EngineError::Overflow), FlatI64 => sum_i64_4way, FlatU64 => sum_u64_4way, FlatI32 => sum_i32_4way);
                }
                (AggOp::Sum(c), GroupAggCol::SumF64(s, h)) => {
                    fast_sum!(&batch.columns[c], s, h, |m: &mut u8, _| *m = 1, |a, b| Ok::<_, EngineError>(a + b), FlatF64 => sum_f64_4way);
                }
                (AggOp::Avg(c), GroupAggCol::AvgF64(s, cnt)) => {
                    fast_sum!(&batch.columns[c], s, cnt, |m: &mut u64, n| *m += n, |a, b| Ok::<_, EngineError>(a + b), FlatF64 => sum_f64_4way);
                }
                (AggOp::Min(c) | AggOp::Max(c), GroupAggCol::MinMaxI64(val, has, is_max)) => {
                    fast_minmax!(
                        &batch.columns[c], val, has, is_max, i64::min, i64::max,
                        FlatI64 => (i64::min as fn(i64, i64) -> i64, i64::max as fn(i64, i64) -> i64, |x| x),
                        FlatI32 => (i32::min as fn(i32, i32) -> i32, i32::max as fn(i32, i32) -> i32, i64::from)
                    );
                }
                (AggOp::Min(c) | AggOp::Max(c), GroupAggCol::MinMaxI128(val, has, is_max)) => {
                    fast_minmax!(
                        &batch.columns[c], val, has, is_max, i128::min, i128::max,
                        FlatU64 => (u64::min as fn(u64, u64) -> u64, u64::max as fn(u64, u64) -> u64, i128::from)
                    );
                }
                (AggOp::Min(c) | AggOp::Max(c), GroupAggCol::MinMaxF64(val, has, is_max)) => {
                    fast_minmax!(
                        &batch.columns[c], val, has, is_max, f64_min, f64_max,
                        FlatF64 => (f64_min as fn(f64, f64) -> f64, f64_max as fn(f64, f64) -> f64, |x| x)
                    );
                }
                _ => {}
            }
            agg_col.update_op(op, batch, sel, gids)?;
        }
        Ok(())
    }

    pub(crate) fn merge(&mut self, other: &Self) -> Result<(), EngineError> {
        for (a, b) in self.states.cols.iter_mut().zip(&other.states.cols) {
            a.merge_slot0(b)?;
        }
        Ok(())
    }

    pub(crate) fn finish(self, out_schema: &[LogicalType]) -> OwnedBatch {
        let cols: Vec<_> = self
            .states
            .cols
            .into_iter()
            .zip(out_schema)
            .map(|(c, ty)| c.into_column(ty.clone()))
            .collect();
        VectorBatch::dense(cols, 1, 0)
    }
}

macro_rules! define_sum_4way {
    ($name:ident, $elem:ty, $acc:ty, $out:ty, $zero:expr, $add:expr, $conv:expr, $fin:expr) => {
        #[inline]
        fn $name(slice: &[$elem]) -> ($out, u64) {
            let (mut s0, mut s1, mut s2, mut s3): ($acc, $acc, $acc, $acc) =
                ($zero, $zero, $zero, $zero);
            let (chunks, rem) = slice.as_chunks::<4>();
            let add = $add;
            let conv = $conv;
            for c in chunks {
                s0 = add(s0, conv(c[0]));
                s1 = add(s1, conv(c[1]));
                s2 = add(s2, conv(c[2]));
                s3 = add(s3, conv(c[3]));
            }
            let mut total: $out = ($fin)(s0, s1, s2, s3);
            for &x in rem {
                total = ($add)(total, conv(x) as $out);
            }
            (total, slice.len() as u64)
        }
    };
}

define_sum_4way!(
    sum_i64_4way,
    i64,
    i128,
    i128,
    0i128,
    i128::wrapping_add,
    i128::from,
    |a: i128, b: i128, c: i128, d: i128| a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
);
define_sum_4way!(
    sum_u64_4way,
    u64,
    i128,
    i128,
    0i128,
    i128::wrapping_add,
    i128::from,
    |a: i128, b: i128, c: i128, d: i128| a.wrapping_add(b).wrapping_add(c).wrapping_add(d)
);
define_sum_4way!(
    sum_i32_4way,
    i32,
    i64,
    i128,
    0i64,
    |a, b| a + b,
    i64::from,
    |a: i64, b: i64, c: i64, d: i64| i128::from(a) + i128::from(b) + i128::from(c) + i128::from(d)
);
define_sum_4way!(
    sum_f64_4way,
    f64,
    f64,
    f64,
    0.0f64,
    |a, b| a + b,
    |x| x,
    |a: f64, b: f64, c: f64, d: f64| (a + b) + (c + d)
);

#[inline(always)]
fn minmax_4way<T: Copy>(slice: &[T], f: impl Fn(T, T) -> T + Copy) -> Option<T> {
    let first = *slice.first()?;
    let (mut m0, mut m1, mut m2, mut m3) = (first, first, first, first);
    let (chunks, rem) = slice.as_chunks::<4>();
    for c in chunks {
        m0 = f(m0, c[0]);
        m1 = f(m1, c[1]);
        m2 = f(m2, c[2]);
        m3 = f(m3, c[3]);
    }
    let mut m = f(f(m0, m1), f(m2, m3));
    for &x in rem {
        m = f(m, x);
    }
    Some(m)
}
