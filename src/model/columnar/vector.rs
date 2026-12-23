//! Physical column storage (`ColumnData`) and typed column vectors (`ColumnVector`).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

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
}

/// Typed columnar array pairing logical type, physical data, and an optional validity bitmap.
///
/// When `validity` is `None`, every row is valid (`all-valid` fast path with zero null checks).
#[derive(Debug, Clone)]
pub struct ColumnVector {
    /// Logical type metadata.
    pub logical_type: LogicalType,
    /// Physical storage representation.
    pub data: ColumnData,
    /// Optional LSB-ordered validity bitmap (`None` = all rows valid).
    pub validity: Option<ValidityBitmap>,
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
        };
        Self {
            logical_type,
            data,
            validity: None,
        }
    }

    /// Returns the number of physical rows currently stored in this column.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.data {
            ColumnData::FlatI32(v) => v.len(),
            ColumnData::FlatI64(v) => v.len(),
            ColumnData::FlatI128(v) => v.len(),
            ColumnData::FlatF64(v) => v.len(),
            ColumnData::FlatBool(v) => v.len(),
            ColumnData::StringView(v) => v.len(),
            ColumnData::Dictionary { keys, .. } => keys.len(),
            ColumnData::Constant { len, .. } => *len,
        }
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if this column has no null rows.
    #[inline]
    #[must_use]
    pub fn is_all_valid(&self) -> bool {
        self.validity
            .as_ref()
            .is_none_or(ValidityBitmap::all_are_valid)
    }

    /// Returns `true` if row `row` is non-null.
    #[inline]
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        self.validity.as_ref().is_none_or(|bm| bm.is_valid(row))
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
        }
        self.validity = None;
    }

    /// Compacts this column to retain only the row indices listed in `sel`.
    ///
    /// Strictly increasing selections (standard filter outputs) compact in place with zero heap
    /// allocation. Drops `validity` back to `None` if all retained rows are valid.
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
        }
        if let Some(bm) = &self.validity {
            let compacted = bm.compact_by_sel(sel);
            self.validity = if compacted.all_are_valid() {
                None
            } else {
                Some(compacted)
            };
        }
    }

    /// Materializes physical row `row` as an owned [`ScalarValue`].
    #[must_use]
    pub fn slice_row_scalar(&self, row: usize, buffers: &[BufferBacking<'_>]) -> ScalarValue {
        if let Some(bm) = &self.validity
            && !bm.is_valid(row)
        {
            return ScalarValue::Null;
        }
        match &self.data {
            ColumnData::FlatI32(v) => ScalarValue::Int32(v[row]),
            ColumnData::FlatI64(v) => ScalarValue::Int64(v[row]),
            ColumnData::FlatI128(v) => ScalarValue::Int128(v[row]),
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
                values.slice_row_scalar(keys[row] as usize, buffers)
            }
            ColumnData::Constant { value, .. } => value.clone(),
        }
    }
}
