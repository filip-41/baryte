//! Polymorphic Tier 2 dense union storage ([`DenseUnionData`]) and cross-batch schema-drift
//! promotion ([`merge_and_promote`]).

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::hash::{hash_bytes, hash_col_row, hash_null_key};
use super::planar::{PlanarState, State4};
use super::{BufferBacking, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView};

/// Maximum number of dense typed child vectors in [`DenseUnionData`].
pub const UNION_MAX_TYPED_CHILDREN: usize = 32;
/// Discriminator indicating a payload stored in [`DenseUnionData::overflow_bytes`].
pub const UNION_TAG_BINARY_OVERFLOW: u8 = 254;
/// Discriminator indicating a non-value (`Absent`, `Null`, or `Error` in `ColumnVector.state`).
pub const UNION_TAG_NON_VALUE: u8 = 255;

const F64_EXACT_INT_LIMIT: u64 = 1u64 << 53;

/// Dialect-neutral numeric schema-drift promotion policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NumericDriftMode {
    /// Widen `Int64 + Float64 -> Float64` only when no valid integer has `|v| > 2^53`; else union.
    #[default]
    Sql3vl,
    /// Preserve exact integer vs float identity (`Jq2vl` / `Sq`): always promote to [`DenseUnionData`].
    StrictExact,
}

/// Boxed Tier 2 dense polymorphic union stored inside [`ColumnData::Variant`].
/// Row-level [`PlanarState`] lives solely on the owning [`ColumnVector`].
#[derive(Debug, Clone, Default)]
pub struct DenseUnionData {
    /// Per-row child discriminator (`0..31` = child index, `254` = overflow, `255` = non-value).
    pub tags: Vec<u8>,
    /// Per-row dense offset into `children[tags[row]]` or `overflow_spans`.
    pub offsets: Vec<u32>,
    /// Up to 32 dense typed child vectors.
    pub children: Vec<ColumnVector>,
    /// Concatenated raw overflow payloads for rows tagged [`UNION_TAG_BINARY_OVERFLOW`].
    pub overflow_bytes: Vec<u8>,
    /// Per-overflow-entry `(offset, len)` spans into `overflow_bytes`.
    pub overflow_spans: Vec<(u32, u32)>,
}

impl DenseUnionData {
    /// Creates an empty [`DenseUnionData`] with reserved row capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            tags: Vec::with_capacity(capacity),
            offsets: Vec::with_capacity(capacity),
            ..Self::default()
        }
    }

    /// Returns the number of physical rows stored in this union.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.tags.len()
    }

    /// Returns `true` if this union contains zero physical rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }

    /// Appends a raw overflow payload and returns its span index.
    #[inline]
    pub fn push_overflow(&mut self, payload: &[u8]) -> u32 {
        let (idx, start) = (
            self.overflow_spans.len() as u32,
            self.overflow_bytes.len() as u32,
        );
        self.overflow_bytes.extend_from_slice(payload);
        self.overflow_spans.push((start, payload.len() as u32));
        idx
    }

    #[inline]
    pub(crate) fn overflow_slice(&self, idx: usize) -> &[u8] {
        match self.overflow_spans.get(idx) {
            Some(&(s, l)) if l > 0 => &self.overflow_bytes[s as usize..(s + l) as usize],
            _ => &[],
        }
    }

    /// Finds or appends a typed child vector matching `logical_type` and returns its `u8` tag.
    pub fn ensure_child(&mut self, logical_type: LogicalType) -> Option<u8> {
        if let Some(pos) = self
            .children
            .iter()
            .position(|c| c.logical_type == logical_type)
        {
            return Some(pos as u8);
        }
        if self.children.len() >= UNION_MAX_TYPED_CHILDREN {
            return None;
        }
        let idx = self.children.len() as u8;
        self.children.push(ColumnVector::new_empty(logical_type, 0));
        Some(idx)
    }

    pub(crate) fn compact_by_sel(&mut self, sel: &[u32]) {
        self.tags = sel.iter().map(|&s| self.tags[s as usize]).collect();
        self.offsets = sel.iter().map(|&s| self.offsets[s as usize]).collect();
    }

    pub(crate) fn clear_for_reuse(&mut self) {
        self.tags.clear();
        self.offsets.clear();
        for c in &mut self.children {
            c.clear_for_reuse();
        }
        self.overflow_bytes.clear();
        self.overflow_spans.clear();
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        let base = self.tags.len()
            + self.offsets.len() * 4
            + self.overflow_bytes.len()
            + self.overflow_spans.len() * 8;
        self.children
            .iter()
            .map(ColumnVector::estimated_bytes)
            .fold(base, usize::saturating_add)
    }

    fn row_scalar(&self, row: usize, buffers: &[BufferBacking<'_>], typed: bool) -> ScalarValue {
        match (self.tags[row], self.offsets[row] as usize) {
            (UNION_TAG_NON_VALUE, _) => ScalarValue::Null,
            (UNION_TAG_BINARY_OVERFLOW, off) => {
                ScalarValue::Variant(self.overflow_slice(off).to_vec())
            }
            (tag, off) if typed => self.children[tag as usize].slice_row_typed_scalar(off, buffers),
            (tag, off) => self.children[tag as usize].slice_row_scalar(off, buffers),
        }
    }

    /// Materializes a valid row `row` as a [`ScalarValue`].
    #[inline]
    #[must_use]
    pub fn slice_row_scalar(&self, row: usize, buffers: &[BufferBacking<'_>]) -> ScalarValue {
        self.row_scalar(row, buffers, false)
    }

    /// Materializes a valid row `row` preserving logical metadata (`Date32`/`Timestamp64`/`Decimal128`).
    #[inline]
    #[must_use]
    pub fn slice_row_typed_scalar(&self, row: usize, buffers: &[BufferBacking<'_>]) -> ScalarValue {
        self.row_scalar(row, buffers, true)
    }

    /// Hashes a valid row `row` in the unified cross-type hash space.
    #[must_use]
    pub fn hash_valid_row(&self, row: usize, buffers: &[BufferBacking<'_>], seed: u64) -> u64 {
        match (self.tags[row], self.offsets[row] as usize) {
            (UNION_TAG_NON_VALUE, _) => hash_null_key(seed),
            (UNION_TAG_BINARY_OVERFLOW, off) => hash_bytes(self.overflow_slice(off), seed),
            (tag, off) => hash_col_row(&self.children[tag as usize], buffers, off, seed),
        }
    }
}

fn has_i64_gt_2p53(vals: &[i64], state: &PlanarState) -> bool {
    if state.is_fast_all_valid() {
        vals.iter().any(|&v| v.unsigned_abs() > F64_EXACT_INT_LIMIT)
    } else {
        vals.iter()
            .enumerate()
            .any(|(i, &v)| state.get(i) == State4::Valid && v.unsigned_abs() > F64_EXACT_INT_LIMIT)
    }
}

fn append_planar_states(dst: &mut PlanarState, src: &PlanarState, src_len: usize) {
    if dst.is_fast_all_valid() && src.is_fast_all_valid() {
        dst.len += src_len;
        return;
    }
    for r in 0..src_len {
        match (src.get(r), src.error_at(r)) {
            (State4::Error, Some(code)) => dst.push_error(code),
            (st, _) => dst.push_state(st),
        }
    }
}

#[inline]
fn write_tag_off(u: &mut DenseUnionData, row: Option<usize>, tag: u8, off: u32) {
    if let Some(r) = row {
        (u.tags[r], u.offsets[r]) = (tag, off);
    } else {
        u.tags.push(tag);
        u.offsets.push(off);
    }
}

fn write_overflow(u: &mut DenseUnionData, row: Option<usize>, bytes: &[u8]) {
    let off = u.push_overflow(bytes);
    write_tag_off(u, row, UNION_TAG_BINARY_OVERFLOW, off);
}

fn write_tagged_overflow(u: &mut DenseUnionData, row: Option<usize>, tag: u8, payload: &[u8]) {
    let mut tmp = [0u8; 17];
    tmp[0] = tag;
    let n = payload.len().min(16);
    tmp[1..1 + n].copy_from_slice(&payload[..n]);
    write_overflow(u, row, &tmp[..1 + n]);
}

fn sv_bytes(sv: StringView) -> [u8; 16] {
    let (lo, hi) = sv.words_u64();
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&lo.to_le_bytes());
    b[8..].copy_from_slice(&hi.to_le_bytes());
    b
}

macro_rules! def_put {
    ($($f:ident($T:ty, $var:ident, $tag:expr, $enc:expr)),* $(,)?) => {$(
        fn $f(u: &mut DenseUnionData, row: Option<usize>, ty: LogicalType, val: $T) {
            if let Some(tag) = u.ensure_child(ty)
                && let ColumnData::$var(dst) = &mut u.children[tag as usize].data
            {
                let off = dst.len() as u32;
                dst.push(val);
                u.children[tag as usize].sync_state_len();
                write_tag_off(u, row, tag, off);
            } else {
                write_tagged_overflow(u, row, $tag, &($enc)(val));
            }
        }
    )*};
}

def_put!(
    put_bool(u8, FlatBool, b'B', |v: u8| [v]),
    put_i32(i32, FlatI32, b'4', i32::to_le_bytes),
    put_i64(i64, FlatI64, b'8', i64::to_le_bytes),
    put_i128(i128, FlatI128, b'D', i128::to_le_bytes),
    put_f64(f64, FlatF64, b'F', f64::to_le_bytes),
    put_sv(StringView, StringView, b'S', sv_bytes),
);

/// Zero-allocation scalar payload passed into [`write_union_child_at`].
#[cfg(feature = "fmt-json")]
#[derive(Clone, Copy)]
pub(crate) enum UnionScalar {
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(StringView),
}

/// Promotes a flat column to a [`ColumnData::Variant`] dense union, skipping `skip_row`.
#[cfg(feature = "fmt-json")]
pub(crate) fn promote_flat_to_union(col: &mut ColumnVector, skip_row: usize) {
    if matches!(col.data, ColumnData::Variant(_)) {
        return;
    }
    let (state, n) = (col.state().clone(), col.len());
    let mut union = DenseUnionData::with_capacity(n);
    for idx in 0..n {
        if idx == skip_row || state.get(idx) != State4::Valid {
            write_tag_off(&mut union, None, UNION_TAG_NON_VALUE, 0);
        } else {
            push_col_row(&mut union, col, idx);
        }
    }
    *col = ColumnVector::with_state(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(union)),
        state,
    );
}

/// Writes one typed flat scalar into an existing [`DenseUnionData`] slot `row`.
#[cfg(feature = "fmt-json")]
pub(crate) fn write_union_child_at(d: &mut DenseUnionData, row: usize, val: UnionScalar) {
    match val {
        UnionScalar::Bool(b) => put_bool(d, Some(row), LogicalType::Bool, u8::from(b)),
        UnionScalar::I64(n) => put_i64(d, Some(row), LogicalType::Int64, n),
        UnionScalar::F64(f) => put_f64(d, Some(row), LogicalType::Float64, f),
        UnionScalar::Str(sv) => put_sv(d, Some(row), LogicalType::Utf8, sv),
    }
}

fn push_scalar(u: &mut DenseUnionData, val: &ScalarValue) {
    match val {
        ScalarValue::Null | ScalarValue::Absent => write_tag_off(u, None, UNION_TAG_NON_VALUE, 0),
        &ScalarValue::Bool(b) => put_bool(u, None, LogicalType::Bool, u8::from(b)),
        &ScalarValue::Int32(n) => put_i32(u, None, LogicalType::Int32, n),
        &ScalarValue::Date32(n) => put_i32(u, None, LogicalType::Date32, n),
        &ScalarValue::Int64(n) => put_i64(u, None, LogicalType::Int64, n),
        &ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            put_i64(u, None, LogicalType::Timestamp64 { unit, tz_id }, ticks)
        }
        &ScalarValue::Int128(n) => put_i128(
            u,
            None,
            LogicalType::Decimal {
                precision: 38,
                scale: 0,
            },
            n,
        ),
        &ScalarValue::Decimal128 {
            value,
            precision,
            scale,
        } => {
            let ty = LogicalType::Decimal { precision, scale };
            if precision <= 9
                && let Ok(v) = i32::try_from(value)
            {
                put_i32(u, None, ty, v);
            } else if precision <= 18
                && let Ok(v) = i64::try_from(value)
            {
                put_i64(u, None, ty, v);
            } else {
                let p = precision.max(19);
                put_i128(
                    u,
                    None,
                    LogicalType::Decimal {
                        precision: p,
                        scale,
                    },
                    value,
                );
            }
        }
        &ScalarValue::Float64(f) => put_f64(u, None, LogicalType::Float64, f),
        ScalarValue::Utf8(s) => match StringView::try_new_inline(s.as_bytes()) {
            Some(sv) => put_sv(u, None, LogicalType::Utf8, sv),
            None => write_overflow(u, None, s.as_bytes()),
        },
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => write_overflow(u, None, b),
    }
}

fn norm_dec(ty: &LogicalType, min_p: u8) -> LogicalType {
    match *ty {
        LogicalType::Decimal { precision, scale } if precision < min_p => LogicalType::Decimal {
            precision: min_p,
            scale,
        },
        _ => ty.clone(),
    }
}

fn push_col_row(u: &mut DenseUnionData, col: &ColumnVector, r: usize) {
    let ty = &col.logical_type;
    match &col.data {
        ColumnData::FlatBool(v) => put_bool(u, None, LogicalType::Bool, v[r]),
        ColumnData::FlatI32(v) => put_i32(u, None, ty.clone(), v[r]),
        ColumnData::FlatI64(v) => put_i64(u, None, norm_dec(ty, 10), v[r]),
        ColumnData::FlatI128(v) => put_i128(u, None, norm_dec(ty, 19), v[r]),
        ColumnData::FlatF64(v) => put_f64(u, None, LogicalType::Float64, v[r]),
        ColumnData::StringView(v) => put_sv(u, None, ty.clone(), v[r]),
        ColumnData::Dictionary { keys, values } => {
            let k = keys[r] as usize;
            if values.is_valid(k) {
                push_col_row(u, values, k);
            } else {
                write_tag_off(u, None, UNION_TAG_NON_VALUE, 0);
            }
        }
        ColumnData::Constant { value, .. } => push_scalar(u, value),
        ColumnData::Variant(d) => match (d.tags[r], d.offsets[r] as usize) {
            (UNION_TAG_NON_VALUE, _) => write_tag_off(u, None, UNION_TAG_NON_VALUE, 0),
            (UNION_TAG_BINARY_OVERFLOW, off) => write_overflow(u, None, d.overflow_slice(off)),
            (tag, off) => push_col_row(u, &d.children[tag as usize], off),
        },
    }
}

fn try_append_same_type(dst: &mut ColumnVector, src: &ColumnVector) -> bool {
    if dst.logical_type != src.logical_type {
        return false;
    }
    macro_rules! ext {
        ($($v:ident),+) => {
            match (&mut dst.data, &src.data) {
                $((ColumnData::$v(d), ColumnData::$v(s)) => { d.extend_from_slice(s); true })+
                (ColumnData::Constant { value: dv, len: dl }, ColumnData::Constant { value: sv, len: sl })
                    if dv == sv => { *dl += *sl; true }
                _ => false,
            }
        };
    }
    let ok = ext!(FlatI32, FlatI64, FlatI128, FlatF64, FlatBool, StringView);
    if ok {
        append_planar_states(dst.state_mut(), src.state(), src.len());
    }
    ok
}

/// Appends `src` into `dst` in-place when types match, or promotes via [`merge_and_promote`].
#[cfg(feature = "engine-vec")]
pub(crate) fn append_or_promote(
    dst: &mut ColumnVector,
    src: &ColumnVector,
    mode: NumericDriftMode,
) {
    if !try_append_same_type(dst, src) {
        let left = core::mem::replace(dst, ColumnVector::new_empty(LogicalType::Null, 0));
        *dst = merge_and_promote(&left, src, mode);
    }
}

/// Merges two [`ColumnVector`]s across potential schema drift, preserving all 4 [`State4`] states
/// and [`super::ErrorVector`] codes across every [`ColumnData`] variant.
#[must_use]
pub fn merge_and_promote(
    a: &ColumnVector,
    b: &ColumnVector,
    mode: NumericDriftMode,
) -> ColumnVector {
    let mut fast = a.clone();
    if try_append_same_type(&mut fast, b) {
        return fast;
    }
    let total = a.len() + b.len();
    let mut merged = a.state().clone();
    append_planar_states(&mut merged, b.state(), b.len());
    if let (
        ColumnData::Dictionary {
            keys: ka,
            values: va,
        },
        ColumnData::Dictionary {
            keys: kb,
            values: vb,
        },
    ) = (&a.data, &b.data)
        && va.logical_type == vb.logical_type
    {
        let (vals, base) = (merge_and_promote(va, vb, mode), va.len() as u32);
        let keys = ka
            .iter()
            .copied()
            .chain(kb.iter().map(|&k| k + base))
            .collect();
        let lt = LogicalType::Dict {
            key_bits: 32,
            value_type: Box::new(vals.logical_type.clone()),
        };
        return ColumnVector::with_state(
            lt,
            ColumnData::Dictionary {
                keys,
                values: Box::new(vals),
            },
            merged,
        );
    }
    if mode == NumericDriftMode::Sql3vl {
        let widen = match (&a.data, &b.data) {
            (ColumnData::FlatI64(vi), ColumnData::FlatF64(vf))
                if a.logical_type == LogicalType::Int64 && !has_i64_gt_2p53(vi, a.state()) =>
            {
                Some(
                    vi.iter()
                        .map(|&x| x as f64)
                        .chain(vf.iter().copied())
                        .collect(),
                )
            }
            (ColumnData::FlatF64(vf), ColumnData::FlatI64(vi))
                if b.logical_type == LogicalType::Int64 && !has_i64_gt_2p53(vi, b.state()) =>
            {
                Some(
                    vf.iter()
                        .copied()
                        .chain(vi.iter().map(|&x| x as f64))
                        .collect(),
                )
            }
            _ => None,
        };
        if let Some(out) = widen {
            return ColumnVector::with_state(
                LogicalType::Float64,
                ColumnData::FlatF64(out),
                merged,
            );
        }
    }

    let mut union = DenseUnionData::with_capacity(total);
    for col in [a, b] {
        for r in 0..col.len() {
            if col.state_at(r) != State4::Valid {
                write_tag_off(&mut union, None, UNION_TAG_NON_VALUE, 0);
            } else {
                push_col_row(&mut union, col, r);
            }
        }
    }
    ColumnVector::with_state(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(union)),
        merged,
    )
}
