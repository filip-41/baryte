//! Bit-skipping compact radix sort, columnar gather/concat, external merge, and bounded-heap TopK.
//!
//! Fixed-width primary sort keys (`Int64`, `Int32`, `Date32`, `Timestamp64`, `Float64`, `Bool`)
//! are mapped to order-preserving `u64` keys and sorted via 8-bit LSD radix passes that skip any
//! byte position whose bits are invariant across the slice (`varying = fold(|k| k ^ first)`),
//! falling back to unstable comparison sort below 64 rows and tie-breaking multi-key runs.

mod gather;
mod merge;
mod radix;
#[cfg(test)]
mod tests;
mod topk;

use core::cmp::Ordering;

use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, ScalarValue, VariantRef, VectorBatch,
    cmp_decimal128_exact, decode_variant_framed, timestamp_to_nanos,
};

pub(crate) use super::eval_ops::{cmp_scalars, effective_nulls_first, f64_sort_key};
use super::{EngineError, check_col};

pub(crate) use gather::{
    append_indexed_col_rows, concat_to_owned_batch, concat_to_owned_batch_parallel,
    copy_non_null_row, flush_col_arena, gather_to_owned_batch_ex, gather_to_owned_batches_chunked,
    push_default_slot, push_scalar_into_col_data, record_null_absent, spill_chunk_rows_for_budget,
    split_dense_owned_batch,
};
pub use merge::{SortCollector, sort_batches};
pub(crate) use merge::{open_sorted_run_merge, reduce_spill_runs_multipass};
pub(crate) use radix::{is_dense_sorted_parallel, sort_dense_indices};
pub use topk::{TopKCollector, topk_batches};

#[inline(always)]
pub(crate) fn cmp_nulls(
    a_null: bool,
    b_null: bool,
    key: &SortKey,
    mode: CmpMode,
) -> Option<Ordering> {
    if !a_null && !b_null {
        return None;
    }
    Some(if a_null && b_null {
        Ordering::Equal
    } else if a_null == effective_nulls_first(key, mode) {
        Ordering::Less
    } else {
        Ordering::Greater
    })
}

#[inline]
pub(super) fn check_sort_keys(keys: &[SortKey], num_columns: usize) -> Result<(), EngineError> {
    for k in keys {
        check_col(k.col, num_columns)?;
    }
    Ok(())
}

#[inline]
pub(crate) fn col_row_is_null(col: &ColumnVector<'_>, row: usize) -> bool {
    if !col.is_valid(row) {
        return true;
    }
    match &col.data {
        ColumnData::Constant { value, .. } => value.is_null_or_absent(),
        ColumnData::Dictionary { keys, values } => col_row_is_null(values, keys.get(row)),
        ColumnData::Variant(vc) => {
            let sv = vc.values[row];
            sv.is_empty() || sv.inline_bytes() == Some(&[0x00])
        }
        _ => false,
    }
}

#[inline]
pub(crate) fn cmp_col_non_null(col: &ColumnVector<'_>, r_a: usize, r_b: usize) -> Ordering {
    cmp_col_non_null_across(col, r_a, col, r_b, CmpMode::Sql3vl)
}

#[inline]
pub(crate) fn cmp_col_non_null_with_mode(
    col: &ColumnVector<'_>,
    r_a: usize,
    r_b: usize,
    mode: CmpMode,
) -> Ordering {
    cmp_col_non_null_across(col, r_a, col, r_b, mode)
}

#[inline]
fn cmp_col_non_null_across(
    col_a: &ColumnVector<'_>,
    r_a: usize,
    col_b: &ColumnVector<'_>,
    r_b: usize,
    mode: CmpMode,
) -> Ordering {
    macro_rules! cmp_flat {
        ($($var:ident => |$x:ident, $y:ident| $ord:expr),+ $(,)?) => {
            match (&col_a.data, &col_b.data) {
                $((ColumnData::$var(a), ColumnData::$var(b)) => {
                    let ($x, $y) = (a[r_a], b[r_b]);
                    $ord
                })+
                (
                    ColumnData::StringView { views: va, buffers: ba },
                    ColumnData::StringView { views: vb, buffers: bb },
                ) => va[r_a].cmp_with_buffers(&vb[r_b], ba, bb),
                (ColumnData::Dictionary { keys: ka, values: va }, _) => {
                    cmp_col_non_null_across(va, ka.get(r_a), col_b, r_b, mode)
                }
                (_, ColumnData::Dictionary { keys: kb, values: vb }) => {
                    cmp_col_non_null_across(col_a, r_a, vb, kb.get(r_b), mode)
                }
                (ColumnData::Constant { value: va, .. }, ColumnData::Constant { value: vb, .. }) => {
                    cmp_scalars(va, vb, &SortKey::asc(0), mode)
                }
                (ColumnData::Variant(va), ColumnData::Variant(vb)) => {
                    let a = va.value_ref(r_a).unwrap_or(VariantRef::Null);
                    let b = vb.value_ref(r_b).unwrap_or(VariantRef::Null);
                    match mode {
                        CmpMode::Sql3vl => a.cmp_sql_minmax(&b),
                        CmpMode::JqTotalOrder => a.cmp_jq_total(&b),
                    }
                }
                _ => cmp_scalars(
                    &col_a.slice_row_typed_scalar(r_a),
                    &col_b.slice_row_typed_scalar(r_b),
                    &SortKey::asc(0),
                    mode,
                ),
            }
        };
    }
    cmp_flat!(
        FlatI32 => |x, y| x.cmp(&y),
        FlatI64 => |x, y| x.cmp(&y),
        FlatU64 => |x, y| x.cmp(&y),
        FlatI128 => |x, y| x.cmp(&y),
        FlatF64 => |x, y| f64_sort_key(x, mode).cmp(&f64_sort_key(y, mode)),
        FlatBool => |x, y| (x != 0).cmp(&(y != 0)),
    )
}

/// Compares a batch row against a materialized [`ScalarValue`] without allocating.
#[inline]
pub(super) fn cmp_col_row_vs_scalar(
    col: &ColumnVector<'_>,
    row: usize,
    rhs: &ScalarValue,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    if let Some(ord) = cmp_nulls(
        col_row_is_null(col, row),
        rhs.is_null_or_absent(),
        key,
        mode,
    ) {
        return ord;
    }
    let base = match (&col.logical_type, &col.data, rhs) {
        (LogicalType::Int32, ColumnData::FlatI32(v), ScalarValue::Int32(y))
        | (LogicalType::Date32, ColumnData::FlatI32(v), ScalarValue::Date32(y)) => v[row].cmp(y),
        (LogicalType::Int64, ColumnData::FlatI64(v), ScalarValue::Int64(y)) => v[row].cmp(y),
        (LogicalType::UInt64, ColumnData::FlatU64(v), ScalarValue::UInt64(y)) => v[row].cmp(y),
        (LogicalType::Float64, ColumnData::FlatF64(v), ScalarValue::Float64(y)) => {
            f64_sort_key(v[row], mode).cmp(&f64_sort_key(*y, mode))
        }
        (LogicalType::Bool, ColumnData::FlatBool(v), ScalarValue::Bool(y)) => (v[row] != 0).cmp(y),
        (LogicalType::Utf8, ColumnData::StringView { views, buffers }, ScalarValue::Utf8(y)) => {
            views[row].as_bytes(buffers).cmp(y.as_bytes())
        }
        (
            LogicalType::Binary,
            ColumnData::StringView { views, buffers },
            ScalarValue::Binary(y),
        ) => views[row].as_bytes(buffers).cmp(y.as_slice()),
        (
            LogicalType::Timestamp64 { unit: ux, .. },
            ColumnData::FlatI64(v),
            ScalarValue::Timestamp64 {
                ticks: y, unit: uy, ..
            },
        ) => timestamp_to_nanos(v[row], *ux).cmp(&timestamp_to_nanos(*y, *uy)),
        (
            LogicalType::Decimal { scale: sx, .. },
            ColumnData::FlatI32(_) | ColumnData::FlatI64(_) | ColumnData::FlatI128(_),
            ScalarValue::Decimal128 {
                value: vy,
                scale: sy,
                ..
            },
        ) => {
            let vx = match &col.data {
                ColumnData::FlatI32(v) => i128::from(v[row]),
                ColumnData::FlatI64(v) => i128::from(v[row]),
                ColumnData::FlatI128(v) => v[row],
                _ => unreachable!(),
            };
            cmp_decimal128_exact(vx, *sx, *vy, *sy)
        }
        (_, ColumnData::Dictionary { keys, values }, _) => {
            return cmp_col_row_vs_scalar(values, keys.get(row), rhs, key, mode);
        }
        (_, ColumnData::Constant { value, .. }, _) => return cmp_scalars(value, rhs, key, mode),
        (_, ColumnData::Variant(vc), _) => {
            let va = vc.value_ref(row).unwrap_or(VariantRef::Null);
            let ord_opt = if let ScalarValue::Variant(rhs_framed) = rhs {
                let vb = decode_variant_framed(rhs_framed)
                    .and_then(|(rm, rv)| VariantRef::decode(rm, rv))
                    .unwrap_or(VariantRef::Null);
                Some(match mode {
                    CmpMode::Sql3vl => va.cmp_sql_minmax(&vb),
                    CmpMode::JqTotalOrder => va.cmp_jq_total(&vb),
                })
            } else if mode == CmpMode::JqTotalOrder {
                va.cmp_vs_scalar(rhs)
            } else {
                None
            };
            match ord_opt {
                Some(ord) => ord,
                None => return cmp_scalars(&col.slice_row_typed_scalar(row), rhs, key, mode),
            }
        }
        _ => return cmp_scalars(&col.slice_row_typed_scalar(row), rhs, key, mode),
    };
    if key.descending { base.reverse() } else { base }
}

#[inline]
pub(crate) fn cmp_col_rows_across(
    col_a: &ColumnVector<'_>,
    r_a: usize,
    col_b: &ColumnVector<'_>,
    r_b: usize,
    key: &SortKey,
    mode: CmpMode,
) -> Ordering {
    if let Some(ord) = cmp_nulls(
        col_row_is_null(col_a, r_a),
        col_row_is_null(col_b, r_b),
        key,
        mode,
    ) {
        return ord;
    }
    let base = cmp_col_non_null_across(col_a, r_a, col_b, r_b, mode);
    if key.descending { base.reverse() } else { base }
}

/// Compares row `r_a` of `batch_a` against row `r_b` of `batch_b` across `keys` without encoding.
#[inline]
pub(crate) fn cmp_batch_rows(
    batch_a: &VectorBatch<'_>,
    r_a: usize,
    batch_b: &VectorBatch<'_>,
    r_b: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
) -> Ordering {
    for k in keys {
        let ord = cmp_col_rows_across(
            &batch_a.columns[k.col],
            r_a,
            &batch_b.columns[k.col],
            r_b,
            k,
            cmp_mode,
        );
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

#[inline]
pub(crate) fn cmp_multi_keys(
    batch: &VectorBatch<'_>,
    r_a: usize,
    r_b: usize,
    keys: &[SortKey],
    cmp_mode: CmpMode,
) -> Ordering {
    cmp_batch_rows(batch, r_a, batch, r_b, keys, cmp_mode)
}
