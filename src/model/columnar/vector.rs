//! Physical column storage (`ColumnData`) and typed column vectors (`ColumnVector`).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use super::planar::{ArrowValidity, PlanarState, State4};
use super::variant::DenseUnionData;
use super::{BufferBacking, LogicalType, ScalarValue, StringView, ValidityBitmap};

/// Decoupled physical storage backing a [`ColumnVector`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ColumnData {
    /// Contiguous `i32` array (backs `Int32`, `Date32`, `Decimal(p <= 9)`).
    FlatI32(Vec<i32>),
    /// Contiguous `i64` array (backs `Int64`, `Timestamp64`, `Decimal(p <= 18)`).
    FlatI64(Vec<i64>),
    /// Contiguous `i128` array (backs `Decimal(p <= 38)`).
    FlatI128(Vec<i128>),
    /// Contiguous IEEE-754 `f64` array (backs `Float64`).
    FlatF64(Vec<f64>),
    /// Contiguous 1-byte-per-row boolean array (`0` = false, `1` = true) for SIMD mask speed.
    FlatBool(Vec<u8>),
    /// Contiguous 16-byte Arrow `Utf8View`/`BinaryView` array (backs `Utf8` and `Binary`).
    StringView(Vec<StringView>),
    /// Dictionary-encoded column mapping per-row `u32` keys into a child `values` vector.
    Dictionary {
        /// Row-to-dictionary index table.
        keys: Vec<u32>,
        /// Distinct dictionary value table.
        values: Box<ColumnVector>,
    },
    /// Run-length-1 constant vector repeating `value` for `len` rows without materializing memory.
    Constant {
        /// Repeated scalar value.
        value: ScalarValue,
        /// Logical row count.
        len: usize,
    },
    /// Boxed Tier 2 dense polymorphic union storage (`ColumnVector.state` is the single state source).
    Variant(Box<DenseUnionData>),
}

impl ColumnData {
    /// Returns the number of physical rows stored in this column payload.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::FlatI32(v) => v.len(),
            Self::FlatI64(v) => v.len(),
            Self::FlatI128(v) => v.len(),
            Self::FlatF64(v) => v.len(),
            Self::FlatBool(v) => v.len(),
            Self::StringView(v) => v.len(),
            Self::Dictionary { keys, .. } => keys.len(),
            Self::Constant { len, .. } => *len,
            Self::Variant(d) => d.len(),
        }
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Typed columnar array pairing logical type, physical data, and a two-bit [`PlanarState`].
///
/// When `state.is_fast_all_valid()`, every row is valid with zero heap allocations and zero
/// bitmap checks.
#[derive(Debug, Clone)]
pub struct ColumnVector {
    /// Logical type metadata.
    pub logical_type: LogicalType,
    /// Physical storage representation.
    pub data: ColumnData,
    /// Two-bit planar row-state lattice (`Absent`, `Null`, `Error`, `Valid`).
    state: PlanarState,
}

#[inline]
fn compact_vec_by_sel<T: Copy>(vec: &mut Vec<T>, sel: &[u32]) {
    if sel.is_empty() {
        vec.clear();
        return;
    }
    let strictly_increasing = sel.windows(2).all(|w| w[0] < w[1]);
    if strictly_increasing {
        for (dst, &src) in sel.iter().enumerate() {
            vec[dst] = vec[src as usize];
        }
        vec.truncate(sel.len());
    } else {
        let mut out = Vec::with_capacity(sel.len());
        for &src in sel {
            out.push(vec[src as usize]);
        }
        *vec = out;
    }
}

impl ColumnVector {
    /// Creates an all-valid [`ColumnVector`] with `logical_type` and `data`.
    #[inline]
    #[must_use]
    pub fn new(logical_type: LogicalType, data: ColumnData) -> Self {
        let len = data.len();
        Self {
            logical_type,
            data,
            state: PlanarState::all_valid(len),
        }
    }

    /// Creates a [`ColumnVector`] backed by an Arrow-compatible optional [`ValidityBitmap`].
    #[inline]
    #[must_use]
    pub fn with_validity(
        logical_type: LogicalType,
        data: ColumnData,
        validity: Option<ValidityBitmap>,
    ) -> Self {
        let len = data.len();
        Self {
            logical_type,
            data,
            state: PlanarState::from_arrow_validity(validity, len),
        }
    }

    /// Creates a [`ColumnVector`] with an explicit two-bit [`PlanarState`].
    #[inline]
    #[must_use]
    pub const fn with_state(
        logical_type: LogicalType,
        data: ColumnData,
        state: PlanarState,
    ) -> Self {
        Self {
            logical_type,
            data,
            state,
        }
    }

    /// Allocates an empty [`ColumnVector`] matching `logical_type` with reserved capacity for
    /// `capacity` rows.
    #[must_use]
    pub fn new_empty(logical_type: LogicalType, capacity: usize) -> Self {
        let data = match &logical_type {
            LogicalType::Null => ColumnData::Constant {
                value: ScalarValue::Null,
                len: 0,
            },
            LogicalType::Bool => ColumnData::FlatBool(Vec::with_capacity(capacity)),
            LogicalType::Int32 | LogicalType::Date32 => {
                ColumnData::FlatI32(Vec::with_capacity(capacity))
            }
            LogicalType::Int64 | LogicalType::Timestamp64 { .. } => {
                ColumnData::FlatI64(Vec::with_capacity(capacity))
            }
            LogicalType::Float64 => ColumnData::FlatF64(Vec::with_capacity(capacity)),
            LogicalType::Decimal { precision, .. } => {
                if *precision <= 9 {
                    ColumnData::FlatI32(Vec::with_capacity(capacity))
                } else if *precision <= 18 {
                    ColumnData::FlatI64(Vec::with_capacity(capacity))
                } else {
                    ColumnData::FlatI128(Vec::with_capacity(capacity))
                }
            }
            LogicalType::Utf8 | LogicalType::Binary => {
                ColumnData::StringView(Vec::with_capacity(capacity))
            }
            LogicalType::Dict { value_type, .. } => ColumnData::Dictionary {
                keys: Vec::with_capacity(capacity),
                values: Box::new(Self::new_empty((**value_type).clone(), 0)),
            },
            LogicalType::Variant => {
                ColumnData::Variant(Box::new(DenseUnionData::with_capacity(capacity)))
            }
        };
        Self {
            logical_type,
            data,
            state: PlanarState::all_valid(0),
        }
    }

    crate::model::ref_getters! {
        /// Returns the number of physical rows currently stored in this column.
        fn len -> usize = |s| s.data.len();
        /// Returns `true` if `self.len() == 0`.
        fn is_empty -> bool = |s| s.len() == 0;
        /// Returns a reference to the underlying two-bit [`PlanarState`].
        fn state -> &PlanarState = |s| &s.state;
        /// Single-branch O(1) Arrow validity classification (`AllValid`, `Bitmap`, or `HasPlanar`).
        fn arrow_validity -> ArrowValidity<'_> = |s| s.state.arrow_validity();
        /// Zero-overhead O(1) check returning `true` iff every row is [`State4::Valid`] with no
        /// bitplanes allocated.
        fn is_fast_all_valid -> bool = |s| s.state.is_fast_all_valid();
    }

    /// Returns a mutable reference to the underlying two-bit [`PlanarState`].
    #[inline(always)]
    pub fn state_mut(&mut self) -> &mut PlanarState {
        &mut self.state
    }

    /// Synchronizes `state.len` with `self.len()` after direct appends to `self.data`.
    #[inline(always)]
    pub fn sync_state_len(&mut self) {
        self.state.len = self.data.len();
    }

    /// Splits simultaneous mutable borrows of `self.data` and the inline Arrow validity bitmap
    /// (`plane1`) for zero-allocation format decoders.
    #[inline(always)]
    pub fn data_and_arrow_validity_mut(
        &mut self,
    ) -> (&mut ColumnData, &mut Option<ValidityBitmap>) {
        if !self.state.is_arrow_compatible() {
            self.state.clear();
        }
        (&mut self.data, &mut self.state.plane1)
    }

    /// Replaces this column's row state with a pure Arrow optional [`ValidityBitmap`].
    #[inline]
    pub fn set_arrow_validity(&mut self, validity: Option<ValidityBitmap>) {
        let len = validity
            .as_ref()
            .map_or_else(|| self.data.len(), ValidityBitmap::len);
        self.state = PlanarState::from_arrow_validity(validity, len);
    }

    /// Returns the four-state [`State4`] of physical row `row`.
    #[inline(always)]
    #[must_use]
    pub fn state_at(&self, row: usize) -> State4 {
        self.state.get(row)
    }

    /// Returns `true` if row `row` has state [`State4::Valid`].
    #[inline(always)]
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        self.state.is_valid(row)
    }

    /// Clears all row data while preserving allocated `Vec` capacities for zero-allocation morsel
    /// reuse across batches.
    pub fn clear_for_reuse(&mut self) {
        match &mut self.data {
            ColumnData::FlatI32(v) => v.clear(),
            ColumnData::FlatI64(v) => v.clear(),
            ColumnData::FlatI128(v) => v.clear(),
            ColumnData::FlatF64(v) => v.clear(),
            ColumnData::FlatBool(v) => v.clear(),
            ColumnData::StringView(v) => v.clear(),
            ColumnData::Dictionary { keys, values } => {
                keys.clear();
                values.clear_for_reuse();
            }
            ColumnData::Constant { len, .. } => *len = 0,
            ColumnData::Variant(d) => d.clear_for_reuse(),
        }
        self.state.clear();
    }

    /// Compacts this column to retain only the row indices listed in `sel`.
    pub fn compact_by_sel(&mut self, sel: &[u32]) {
        match &mut self.data {
            ColumnData::FlatI32(v) => compact_vec_by_sel(v, sel),
            ColumnData::FlatI64(v) => compact_vec_by_sel(v, sel),
            ColumnData::FlatI128(v) => compact_vec_by_sel(v, sel),
            ColumnData::FlatF64(v) => compact_vec_by_sel(v, sel),
            ColumnData::FlatBool(v) => compact_vec_by_sel(v, sel),
            ColumnData::StringView(v) => compact_vec_by_sel(v, sel),
            ColumnData::Dictionary { keys, .. } => compact_vec_by_sel(keys, sel),
            ColumnData::Constant { len, .. } => *len = sel.len(),
            ColumnData::Variant(d) => d.compact_by_sel(sel),
        }
        if !self.state.is_fast_all_valid() {
            self.state = self.state.compact_by_sel(sel);
        } else {
            self.state.len = sel.len();
        }
    }

    /// Estimates untracked heap bytes held by this column's arrays and planar state.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let data_bytes = match &self.data {
            ColumnData::FlatI32(v) => v.len().saturating_mul(4),
            ColumnData::FlatI64(v) => v.len().saturating_mul(8),
            ColumnData::FlatI128(v) => v.len().saturating_mul(16),
            ColumnData::FlatF64(v) => v.len().saturating_mul(8),
            ColumnData::FlatBool(v) => v.len(),
            ColumnData::StringView(v) => v.len().saturating_mul(16),
            ColumnData::Dictionary { keys, values } => keys
                .len()
                .saturating_mul(4)
                .saturating_add(values.estimated_bytes()),
            ColumnData::Constant { .. } => 0,
            ColumnData::Variant(d) => d.estimated_bytes(),
        };
        data_bytes.saturating_add(self.state.estimated_bytes())
    }

    fn row_scalar(&self, row: usize, buffers: &[BufferBacking<'_>], typed: bool) -> ScalarValue {
        match self.state.get(row) {
            State4::Absent => return ScalarValue::Absent,
            State4::Null | State4::Error => return ScalarValue::Null,
            State4::Valid => {}
        }
        match &self.data {
            ColumnData::FlatI32(v) => match (typed, self.logical_type.clone()) {
                (true, LogicalType::Date32) => ScalarValue::Date32(v[row]),
                (true, LogicalType::Decimal { precision, scale }) => ScalarValue::Decimal128 {
                    value: i128::from(v[row]),
                    precision,
                    scale,
                },
                _ => ScalarValue::Int32(v[row]),
            },
            ColumnData::FlatI64(v) => match (typed, self.logical_type.clone()) {
                (true, LogicalType::Timestamp64 { unit, tz_id }) => ScalarValue::Timestamp64 {
                    ticks: v[row],
                    tz_id,
                    unit,
                },
                (true, LogicalType::Decimal { precision, scale }) => ScalarValue::Decimal128 {
                    value: i128::from(v[row]),
                    precision,
                    scale,
                },
                _ => ScalarValue::Int64(v[row]),
            },
            ColumnData::FlatI128(v) => match (typed, self.logical_type.clone()) {
                (true, LogicalType::Decimal { precision, scale }) => ScalarValue::Decimal128 {
                    value: v[row],
                    precision,
                    scale,
                },
                _ => ScalarValue::Int128(v[row]),
            },
            ColumnData::FlatF64(v) => ScalarValue::Float64(v[row]),
            ColumnData::FlatBool(v) => ScalarValue::Bool(v[row] != 0),
            ColumnData::StringView(v) => {
                let bytes = v[row].as_bytes(buffers);
                if matches!(self.logical_type, LogicalType::Binary) {
                    ScalarValue::Binary(bytes.to_vec())
                } else {
                    ScalarValue::Utf8(String::from_utf8_lossy(bytes).into_owned())
                }
            }
            ColumnData::Dictionary { keys, values } => {
                values.row_scalar(keys[row] as usize, buffers, typed)
            }
            ColumnData::Constant { value, .. } => value.clone(),
            ColumnData::Variant(d) if typed => d.slice_row_typed_scalar(row, buffers),
            ColumnData::Variant(d) => d.slice_row_scalar(row, buffers),
        }
    }

    /// Materializes physical row `row` as an owned [`ScalarValue`].
    #[inline]
    #[must_use]
    pub fn slice_row_scalar(&self, row: usize, buffers: &[BufferBacking<'_>]) -> ScalarValue {
        self.row_scalar(row, buffers, false)
    }

    /// Materializes physical row `row` as a lossless logical [`ScalarValue`] preserving `Date32`,
    /// `Timestamp64`, and `Decimal128` logical metadata.
    #[inline]
    #[must_use]
    pub fn slice_row_typed_scalar(&self, row: usize, buffers: &[BufferBacking<'_>]) -> ScalarValue {
        self.row_scalar(row, buffers, true)
    }
}
