//! `O(N)` primary-key columnar diff over [`OwnedBatch`](crate::model::columnar::OwnedBatch)
//! slices (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::model::columnar::hash::{hash_col_row, mix64};
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, VariantRef, cmp_decimal_vs_f64,
    cmp_decimal128_exact, decode_variant_framed,
};
use crate::ops::diff::{DEFAULT_MAX_DEPTH, DiffError, IndexTable, eq_f64_canonical};

const DEFAULT_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Options controlling primary-key columnar diffing via [`diff_batches_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ColumnarDiffOptions {
    /// Reject duplicate primary keys in `left` with [`DiffError::DuplicateKey`].
    pub reject_duplicate_keys: bool,
    /// Optional hash seed (`0` uses a deterministic built-in seed).
    pub seed: u64,
}

/// Single matched row whose non-key column values changed between `left` and `right`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnarRowChange {
    /// Zero-based global active row index across `left` batches.
    pub left_row: usize,
    /// Zero-based global active row index across `right` batches.
    pub right_row: usize,
    /// Sorted column indices whose values differ between `left_row` and `right_row`.
    pub changed_columns: Vec<usize>,
}

/// Result of a primary-key diff across two [`OwnedBatch`] slices.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ColumnarDiffResult {
    /// Zero-based global active row indices present only in `right`.
    pub added: Vec<usize>,
    /// Zero-based global active row indices present only in `left`.
    pub removed: Vec<usize>,
    /// Matched rows where at least one non-key column changed.
    pub modified: Vec<ColumnarRowChange>,
    /// Number of matched rows where all columns are semantically equal.
    pub unchanged: usize,
}

#[derive(Debug, Clone, Copy)]
struct RowLoc {
    batch_idx: u32,
    phys_row: u32,
}

/// Computes an `O(N)` primary-key diff between two [`OwnedBatch`] slices using default options.
pub fn diff_batches(
    left: &[OwnedBatch],
    right: &[OwnedBatch],
    key_cols: &[usize],
) -> Result<ColumnarDiffResult, DiffError> {
    diff_batches_with_options(left, right, key_cols, &ColumnarDiffOptions::default())
}

/// Computes an `O(N)` primary-key diff between two [`OwnedBatch`] slices with explicit options.
pub fn diff_batches_with_options(
    left: &[OwnedBatch],
    right: &[OwnedBatch],
    key_cols: &[usize],
    opts: &ColumnarDiffOptions,
) -> Result<ColumnarDiffResult, DiffError> {
    let bad = |message: alloc::string::String| DiffError::InvalidColumn { message };
    if key_cols.is_empty() {
        return Err(bad(alloc::string::String::from(
            "key_cols must contain at least one column index",
        )));
    }
    let ncols = match (
        validate_batches(left, "left")?,
        validate_batches(right, "right")?,
    ) {
        (Some(l), Some(r)) if l != r => {
            return Err(bad(format!(
                "column count mismatch: left has {l}, right has {r}"
            )));
        }
        (Some(n), _) | (_, Some(n)) => n,
        (None, None) => return Ok(ColumnarDiffResult::default()),
    };
    let mut is_key = vec![false; ncols];
    for &kc in key_cols {
        if kc >= ncols {
            return Err(bad(format!(
                "key column {kc} out of bounds for {ncols} columns"
            )));
        }
        is_key[kc] = true;
    }
    let value_cols: Vec<usize> = (0..ncols).filter(|&c| !is_key[c]).collect();
    let (left_locs, right_locs) = (flatten_active_rows(left), flatten_active_rows(right));
    if left_locs.is_empty() {
        return Ok(ColumnarDiffResult {
            added: (0..right_locs.len()).collect(),
            ..Default::default()
        });
    }
    if right_locs.is_empty() && !opts.reject_duplicate_keys {
        return Ok(ColumnarDiffResult {
            removed: (0..left_locs.len()).collect(),
            ..Default::default()
        });
    }
    let seed = if opts.seed == 0 {
        DEFAULT_SEED
    } else {
        opts.seed
    };
    let mut table = IndexTable::new(left_locs.len(), left_locs.len());
    for (l_idx, &loc) in left_locs.iter().enumerate() {
        let h = hash_row_key(
            &left[loc.batch_idx as usize],
            loc.phys_row as usize,
            key_cols,
            seed,
        );
        if !table.insert_fifo(l_idx, h, |p| {
            keys_equal(left, left_locs[p], left, loc, key_cols)
        }) && opts.reject_duplicate_keys
        {
            return Err(DiffError::DuplicateKey { row: l_idx });
        }
    }
    if right_locs.is_empty() {
        return Ok(ColumnarDiffResult {
            removed: (0..left_locs.len()).collect(),
            ..Default::default()
        });
    }

    let (mut matched_left, mut added, mut modified, mut unchanged) =
        (vec![false; left_locs.len()], Vec::new(), Vec::new(), 0usize);
    for (r_idx, &r_loc) in right_locs.iter().enumerate() {
        let rb = &right[r_loc.batch_idx as usize];
        let h = hash_row_key(rb, r_loc.phys_row as usize, key_cols, seed);
        let Some(l_idx) = table.pop_fifo(h, |rep| {
            keys_equal(left, left_locs[rep], right, r_loc, key_cols)
        }) else {
            added.push(r_idx);
            continue;
        };
        matched_left[l_idx] = true;
        let l_loc = left_locs[l_idx];
        let lb = &left[l_loc.batch_idx as usize];
        let changed: Vec<usize> = value_cols
            .iter()
            .copied()
            .filter(|&c| {
                !cells_equal(
                    &lb.columns[c],
                    l_loc.phys_row as usize,
                    &rb.columns[c],
                    r_loc.phys_row as usize,
                )
            })
            .collect();
        if changed.is_empty() {
            unchanged += 1;
        } else {
            modified.push(ColumnarRowChange {
                left_row: l_idx,
                right_row: r_idx,
                changed_columns: changed,
            });
        }
    }
    let removed = matched_left
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| (!m).then_some(i))
        .collect();
    Ok(ColumnarDiffResult {
        added,
        removed,
        modified,
        unchanged,
    })
}

fn validate_batches(batches: &[OwnedBatch], side: &str) -> Result<Option<usize>, DiffError> {
    let mut ncols = None;
    for (bi, b) in batches.iter().enumerate() {
        if b.is_empty() && b.columns.is_empty() {
            continue;
        }
        let n = b.columns.len();
        if let Some(prev) = ncols
            && prev != n
        {
            return Err(DiffError::InvalidColumn {
                message: format!("{side} batch {bi} has {n} columns, expected {prev}"),
            });
        }
        ncols = Some(n);
    }
    Ok(ncols)
}

fn flatten_active_rows(batches: &[OwnedBatch]) -> Vec<RowLoc> {
    let mut locs = Vec::with_capacity(batches.iter().map(OwnedBatch::len).sum());
    for (bi, b) in batches.iter().enumerate() {
        let mk = |phys_row| RowLoc {
            batch_idx: bi as u32,
            phys_row,
        };
        match &b.sel {
            Some(sel) => locs.extend(sel.iter().copied().map(mk)),
            None => locs.extend((0..b.raw_len() as u32).map(mk)),
        }
    }
    locs
}

#[inline]
fn hash_row_key(batch: &OwnedBatch, phys_row: usize, key_cols: &[usize], seed: u64) -> u64 {
    if key_cols.len() == 1 {
        return hash_col_row(&batch.columns[key_cols[0]], phys_row, seed);
    }
    key_cols.iter().enumerate().fold(seed, |acc, (i, &c)| {
        mix64(
            acc ^ hash_col_row(&batch.columns[c], phys_row, seed)
                ^ ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        )
    })
}

#[inline]
fn keys_equal(
    left: &[OwnedBatch],
    l: RowLoc,
    right: &[OwnedBatch],
    r: RowLoc,
    key_cols: &[usize],
) -> bool {
    let (lb, rb) = (&left[l.batch_idx as usize], &right[r.batch_idx as usize]);
    key_cols.iter().all(|&c| {
        cells_equal(
            &lb.columns[c],
            l.phys_row as usize,
            &rb.columns[c],
            r.phys_row as usize,
        )
    })
}

fn cells_equal(a: &ColumnVector<'_>, ra: usize, b: &ColumnVector<'_>, rb: usize) -> bool {
    let (va, vb) = (a.is_valid(ra), b.is_valid(rb));
    if !va || !vb {
        return va == vb && a.is_absent(ra) == b.is_absent(rb);
    }
    if let ColumnData::Dictionary { keys, values } = &a.data {
        return cells_equal(values, keys.get(ra), b, rb);
    }
    if let ColumnData::Dictionary { keys, values } = &b.data {
        return cells_equal(a, ra, values, keys.get(rb));
    }
    let (ta, tb) = (&a.logical_type, &b.logical_type);
    match (&a.data, &b.data) {
        (ColumnData::FlatI64(xa), ColumnData::FlatI64(xb)) if ta == tb => xa[ra] == xb[rb],
        (ColumnData::FlatI32(xa), ColumnData::FlatI32(xb)) if ta == tb => xa[ra] == xb[rb],
        (ColumnData::FlatU64(xa), ColumnData::FlatU64(xb)) => xa[ra] == xb[rb],
        (ColumnData::FlatI128(xa), ColumnData::FlatI128(xb)) if ta == tb => xa[ra] == xb[rb],
        (ColumnData::FlatF64(xa), ColumnData::FlatF64(xb)) => eq_f64_canonical(xa[ra], xb[rb]),
        (ColumnData::FlatBool(xa), ColumnData::FlatBool(xb)) => (xa[ra] != 0) == (xb[rb] != 0),
        (
            ColumnData::StringView {
                views: xa,
                buffers: ba,
            },
            ColumnData::StringView {
                views: xb,
                buffers: bb,
            },
        ) if ta == tb && !matches!(ta, LogicalType::Variant) => {
            xa[ra].as_bytes(ba.as_slice()) == xb[rb].as_bytes(bb.as_slice())
        }
        _ => scalars_cell_equal(
            &a.slice_row_typed_scalar(ra),
            &b.slice_row_typed_scalar(rb),
            0,
        ),
    }
}

#[inline]
fn scalar_as_decimal(s: &ScalarValue) -> Option<(i128, i8)> {
    match *s {
        ScalarValue::Int32(x) => Some((i128::from(x), 0)),
        ScalarValue::Int64(x) => Some((i128::from(x), 0)),
        ScalarValue::UInt64(x) => Some((i128::from(x), 0)),
        ScalarValue::Int128(x) => Some((x, 0)),
        ScalarValue::Decimal128 { value, scale, .. } => Some((value, scale)),
        _ => None,
    }
}

#[inline]
fn decode_var(bytes: &[u8]) -> Option<VariantRef<'_>> {
    decode_variant_framed(bytes).and_then(|(m, v)| VariantRef::decode(m, v))
}

fn scalars_cell_equal(a: &ScalarValue, b: &ScalarValue, depth: usize) -> bool {
    if depth >= DEFAULT_MAX_DEPTH {
        return false;
    }
    match (a, b) {
        (ScalarValue::Null, ScalarValue::Null) | (ScalarValue::Absent, ScalarValue::Absent) => true,
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => x == y,
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => eq_f64_canonical(*x, *y),
        (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => x == y,
        (ScalarValue::Binary(x), ScalarValue::Binary(y)) => x == y,
        (ScalarValue::Variant(x), ScalarValue::Variant(y)) => {
            match (decode_var(x), decode_var(y)) {
                (Some(vx), Some(vy)) => vx.cmp_jq_total(&vy) == Ordering::Equal,
                _ => x == y,
            }
        }
        (ScalarValue::Variant(x), other) | (other, ScalarValue::Variant(x)) => {
            decode_var(x).is_some_and(|vx| vx.cmp_vs_scalar(other) == Some(Ordering::Equal))
        }
        (ScalarValue::List(xs), ScalarValue::List(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys)
                    .all(|(x, y)| scalars_cell_equal(x, y, depth + 1))
        }
        (ScalarValue::Struct(xs), ScalarValue::Struct(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys)
                    .all(|((kx, vx), (ky, vy))| kx == ky && scalars_cell_equal(vx, vy, depth + 1))
        }
        (ScalarValue::Float64(f), other) | (other, ScalarValue::Float64(f)) => {
            scalar_as_decimal(other)
                .is_some_and(|(v, s)| cmp_decimal_vs_f64(v, s, *f) == Some(Ordering::Equal))
        }
        _ => match (scalar_as_decimal(a), scalar_as_decimal(b)) {
            (Some((va, sa)), Some((vb, sb))) => {
                cmp_decimal128_exact(va, sa, vb, sb) == Ordering::Equal
            }
            _ => a == b,
        },
    }
}
