//! `O(N)` primary-key columnar diff over [`OwnedBatch`](crate::model::columnar::OwnedBatch)
//! slices (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Builds a flat open-addressing hash index over the active rows of `left` keyed by `key_cols`
//! using [`crate::model::columnar::hash::hash_col_row`], then probes every active row of `right`
//! in a single linear pass to classify added, removed, modified (with exact changed column
//! indices), and unchanged rows without per-row heap materialization on flat/string/dict columns.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::model::columnar::hash::{cmp_i64_f64, cmp_u64_f64, hash_col_row, mix64};
use crate::model::columnar::{ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue};
use crate::ops::diff::{DiffError, eq_f64_canonical};

const EMPTY_SLOT: u32 = u32::MAX;
const DEFAULT_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Options controlling primary-key columnar diffing via [`diff_batches_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ColumnarDiffOptions {
    /// Reject duplicate primary keys in `left` with [`DiffError::DuplicateKey`] instead of
    /// matching duplicate occurrences in FIFO order.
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
///
/// `key_cols` lists the 0-based column indices forming the composite primary key. Active selection
/// vectors (`batch.sel`) on either side are respected automatically; reported row indices are
/// 0-based logical active-row positions across the batch slice.
pub fn diff_batches(
    left: &[OwnedBatch],
    right: &[OwnedBatch],
    key_cols: &[usize],
) -> Result<ColumnarDiffResult, DiffError> {
    diff_batches_with_options(left, right, key_cols, &ColumnarDiffOptions::default())
}

/// Computes an `O(N)` primary-key diff between two [`OwnedBatch`] slices with explicit
/// [`ColumnarDiffOptions`].
pub fn diff_batches_with_options(
    left: &[OwnedBatch],
    right: &[OwnedBatch],
    key_cols: &[usize],
    opts: &ColumnarDiffOptions,
) -> Result<ColumnarDiffResult, DiffError> {
    if key_cols.is_empty() {
        return Err(DiffError::InvalidColumn {
            message: alloc::string::String::from("key_cols must contain at least one column index"),
        });
    }

    let left_ncols = validate_batches(left, "left")?;
    let right_ncols = validate_batches(right, "right")?;
    let ncols = match (left_ncols, right_ncols) {
        (Some(l), Some(r)) if l != r => {
            return Err(DiffError::InvalidColumn {
                message: format!("column count mismatch: left has {l}, right has {r}"),
            });
        }
        (Some(n), _) | (_, Some(n)) => n,
        (None, None) => return Ok(ColumnarDiffResult::default()),
    };

    let mut is_key_col = vec![false; ncols];
    for &kc in key_cols {
        if kc >= ncols {
            return Err(DiffError::InvalidColumn {
                message: format!("key column {kc} out of bounds for {ncols} columns"),
            });
        }
        is_key_col[kc] = true;
    }
    let value_cols: Vec<usize> = (0..ncols).filter(|&c| !is_key_col[c]).collect();

    let left_locs = flatten_active_rows(left);
    let right_locs = flatten_active_rows(right);
    if left_locs.is_empty() {
        return Ok(ColumnarDiffResult {
            added: (0..right_locs.len()).collect(),
            removed: Vec::new(),
            modified: Vec::new(),
            unchanged: 0,
        });
    }
    if right_locs.is_empty() {
        return Ok(ColumnarDiffResult {
            added: Vec::new(),
            removed: (0..left_locs.len()).collect(),
            modified: Vec::new(),
            unchanged: 0,
        });
    }

    let seed = if opts.seed == 0 {
        DEFAULT_SEED
    } else {
        opts.seed
    };

    // Build flat open-addressing hash table over `left` active rows (load factor <= 0.5).
    let cap = next_pow2(left_locs.len().saturating_mul(2).max(16));
    let mask = cap - 1;
    let mut slots = vec![EMPTY_SLOT; cap];
    let mut left_hashes = Vec::with_capacity(left_locs.len());

    for (l_idx, &loc) in left_locs.iter().enumerate() {
        let batch = &left[loc.batch_idx as usize];
        let h = hash_row_key(batch, loc.phys_row as usize, key_cols, seed);
        left_hashes.push(h);
        let mut s = (h as usize) & mask;
        loop {
            let cur = slots[s];
            if cur == EMPTY_SLOT {
                slots[s] = l_idx as u32;
                break;
            }
            if opts.reject_duplicate_keys
                && left_hashes[cur as usize] == h
                && keys_equal(left, left_locs[cur as usize], left, loc, key_cols)
            {
                return Err(DiffError::DuplicateKey { row: l_idx });
            }
            s = (s + 1) & mask;
        }
    }

    let mut matched_left = vec![false; left_locs.len()];
    let mut added = Vec::new();
    let mut modified = Vec::new();
    let mut unchanged = 0usize;

    for (r_idx, &r_loc) in right_locs.iter().enumerate() {
        let r_batch = &right[r_loc.batch_idx as usize];
        let h = hash_row_key(r_batch, r_loc.phys_row as usize, key_cols, seed);
        let mut s = (h as usize) & mask;
        let mut found: Option<usize> = None;
        loop {
            let cur = slots[s];
            if cur == EMPTY_SLOT {
                break;
            }
            let l_idx = cur as usize;
            if !matched_left[l_idx]
                && left_hashes[l_idx] == h
                && keys_equal(left, left_locs[l_idx], right, r_loc, key_cols)
            {
                found = Some(l_idx);
                break;
            }
            s = (s + 1) & mask;
        }

        let Some(l_idx) = found else {
            added.push(r_idx);
            continue;
        };
        matched_left[l_idx] = true;

        let l_loc = left_locs[l_idx];
        let l_batch = &left[l_loc.batch_idx as usize];
        let mut changed_columns = Vec::new();
        for &c in &value_cols {
            if !cells_equal(
                &l_batch.columns[c],
                l_loc.phys_row as usize,
                &r_batch.columns[c],
                r_loc.phys_row as usize,
            ) {
                changed_columns.push(c);
            }
        }
        if changed_columns.is_empty() {
            unchanged += 1;
        } else {
            modified.push(ColumnarRowChange {
                left_row: l_idx,
                right_row: r_idx,
                changed_columns,
            });
        }
    }

    let mut removed = Vec::new();
    for (l_idx, &was_matched) in matched_left.iter().enumerate() {
        if !was_matched {
            removed.push(l_idx);
        }
    }

    Ok(ColumnarDiffResult {
        added,
        removed,
        modified,
        unchanged,
    })
}

fn validate_batches(batches: &[OwnedBatch], side: &str) -> Result<Option<usize>, DiffError> {
    let mut ncols: Option<usize> = None;
    for (bi, b) in batches.iter().enumerate() {
        if b.is_empty() && b.columns.is_empty() {
            continue;
        }
        let n = b.columns.len();
        match ncols {
            None => ncols = Some(n),
            Some(prev) if prev != n => {
                return Err(DiffError::InvalidColumn {
                    message: format!("{side} batch {bi} has {n} columns, expected {prev}"),
                });
            }
            _ => {}
        }
    }
    Ok(ncols)
}

fn flatten_active_rows(batches: &[OwnedBatch]) -> Vec<RowLoc> {
    let total: usize = batches.iter().map(OwnedBatch::len).sum();
    let mut locs = Vec::with_capacity(total);
    for (bi, b) in batches.iter().enumerate() {
        let bi_u32 = bi as u32;
        if let Some(sel) = &b.sel {
            for &phys in sel {
                locs.push(RowLoc {
                    batch_idx: bi_u32,
                    phys_row: phys,
                });
            }
        } else {
            for phys in 0..b.raw_len() {
                locs.push(RowLoc {
                    batch_idx: bi_u32,
                    phys_row: phys as u32,
                });
            }
        }
    }
    locs
}

#[inline]
fn next_pow2(n: usize) -> usize {
    n.checked_next_power_of_two()
        .unwrap_or(1usize << (usize::BITS - 1))
}

#[inline]
fn hash_row_key(batch: &OwnedBatch, phys_row: usize, key_cols: &[usize], seed: u64) -> u64 {
    if key_cols.len() == 1 {
        return hash_col_row(&batch.columns[key_cols[0]], phys_row, seed);
    }
    let mut acc = seed;
    for (i, &c) in key_cols.iter().enumerate() {
        let h = hash_col_row(&batch.columns[c], phys_row, seed);
        acc = mix64(acc ^ h ^ ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
    }
    acc
}

#[inline]
fn keys_equal(
    left: &[OwnedBatch],
    l_loc: RowLoc,
    right: &[OwnedBatch],
    r_loc: RowLoc,
    key_cols: &[usize],
) -> bool {
    let lb = &left[l_loc.batch_idx as usize];
    let rb = &right[r_loc.batch_idx as usize];
    let (lr, rr) = (l_loc.phys_row as usize, r_loc.phys_row as usize);
    for &c in key_cols {
        if !cells_equal(&lb.columns[c], lr, &rb.columns[c], rr) {
            return false;
        }
    }
    true
}

/// Fast-path direct typed cell equality without `ScalarValue` heap allocation on hot column types.
fn cells_equal(a: &ColumnVector<'_>, ra: usize, b: &ColumnVector<'_>, rb: usize) -> bool {
    let va = a.is_valid(ra);
    let vb = b.is_valid(rb);
    if !va || !vb {
        return va == vb && a.is_absent(ra) == b.is_absent(rb);
    }

    // Unwrap dictionary layers directly to avoid materializing dictionary values.
    if let ColumnData::Dictionary { keys, values } = &a.data {
        return cells_equal(values, keys.get(ra), b, rb);
    }
    if let ColumnData::Dictionary { keys, values } = &b.data {
        return cells_equal(a, ra, values, keys.get(rb));
    }

    match (&a.data, &b.data) {
        (ColumnData::FlatI64(va), ColumnData::FlatI64(vb)) if a.logical_type == b.logical_type => {
            va[ra] == vb[rb]
        }
        (ColumnData::FlatI32(va), ColumnData::FlatI32(vb)) if a.logical_type == b.logical_type => {
            va[ra] == vb[rb]
        }
        (ColumnData::FlatU64(va), ColumnData::FlatU64(vb)) => va[ra] == vb[rb],
        (ColumnData::FlatI128(va), ColumnData::FlatI128(vb))
            if a.logical_type == b.logical_type =>
        {
            va[ra] == vb[rb]
        }
        (ColumnData::FlatF64(va), ColumnData::FlatF64(vb)) => eq_f64_canonical(va[ra], vb[rb]),
        (ColumnData::FlatBool(va), ColumnData::FlatBool(vb)) => (va[ra] != 0) == (vb[rb] != 0),
        (
            ColumnData::StringView {
                views: va,
                buffers: ba,
            },
            ColumnData::StringView {
                views: vb,
                buffers: bb,
            },
        ) if a.logical_type == b.logical_type => {
            va[ra].as_bytes(ba.as_slice()) == vb[rb].as_bytes(bb.as_slice())
        }
        (ColumnData::FlatI64(va), ColumnData::FlatF64(vb))
            if a.logical_type == LogicalType::Int64 =>
        {
            cmp_i64_f64(va[ra], vb[rb]) == Some(Ordering::Equal)
        }
        (ColumnData::FlatF64(va), ColumnData::FlatI64(vb))
            if b.logical_type == LogicalType::Int64 =>
        {
            cmp_i64_f64(vb[rb], va[ra]) == Some(Ordering::Equal)
        }
        (ColumnData::FlatU64(va), ColumnData::FlatF64(vb)) => {
            cmp_u64_f64(va[ra], vb[rb]) == Some(Ordering::Equal)
        }
        (ColumnData::FlatF64(va), ColumnData::FlatU64(vb)) => {
            cmp_u64_f64(vb[rb], va[ra]) == Some(Ordering::Equal)
        }
        _ => scalars_cell_equal(&a.slice_row_scalar(ra), &b.slice_row_scalar(rb)),
    }
}

fn scalars_cell_equal(a: &ScalarValue, b: &ScalarValue) -> bool {
    match (a, b) {
        (ScalarValue::Null, ScalarValue::Null) | (ScalarValue::Absent, ScalarValue::Absent) => true,
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => x == y,
        (ScalarValue::Int32(x), ScalarValue::Int32(y)) => x == y,
        (ScalarValue::Int64(x), ScalarValue::Int64(y)) => x == y,
        (ScalarValue::UInt64(x), ScalarValue::UInt64(y)) => x == y,
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => eq_f64_canonical(*x, *y),
        (ScalarValue::Int64(x), ScalarValue::Float64(y))
        | (ScalarValue::Float64(y), ScalarValue::Int64(x)) => {
            cmp_i64_f64(*x, *y) == Some(Ordering::Equal)
        }
        (ScalarValue::UInt64(x), ScalarValue::Float64(y))
        | (ScalarValue::Float64(y), ScalarValue::UInt64(x)) => {
            cmp_u64_f64(*x, *y) == Some(Ordering::Equal)
        }
        (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => x == y,
        (ScalarValue::Binary(x), ScalarValue::Binary(y)) => x == y,
        (ScalarValue::List(xs), ScalarValue::List(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| scalars_cell_equal(x, y))
        }
        (ScalarValue::Struct(xs), ScalarValue::Struct(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys)
                    .all(|((kx, vx), (ky, vy))| kx == ky && scalars_cell_equal(vx, vy))
        }
        _ => a == b,
    }
}
