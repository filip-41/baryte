//! Vectorized columnar radix-partition staging buffers.
//!
//! Buffers scattered group keys and aggregate inputs in dense typed column arrays with a shared
//! string arena per partition for zero-copy handoff to parallel partition merge workers.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{AggOp, AggregateSpec};
use crate::model::columnar::hash::{
    f64_to_sortable_u64, hash_i64, hash_string_view, sortable_u64_to_f64,
};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView,
    VectorBatch,
};

use super::super::sort::col_row_is_null;
use super::super::unwrap_dict_type;
use super::NUM_PARTITIONS;
use super::spill::PartialRecord;
use super::state::{
    AggStateKind, AggValueState, extract_bool, extract_bytes, extract_f64, extract_i32,
    extract_i64, extract_i128,
};
use super::table::hash_batch_keys;

/// Columnar staging storage for one grouping key column within a radix partition.
pub(super) enum StagedKeyCol {
    I32 {
        vals: Vec<i32>,
        is_null: Option<Vec<u8>>,
    },
    I64 {
        vals: Vec<i64>,
        is_null: Option<Vec<u8>>,
    },
    I128 {
        vals: Vec<i128>,
        is_null: Option<Vec<u8>>,
    },
    F64 {
        bits: Vec<u64>,
        is_null: Option<Vec<u8>>,
    },
    Bool {
        vals: Vec<u8>,
        is_null: Option<Vec<u8>>,
    },
    Bytes {
        views: Vec<StringView>,
        is_null: Option<Vec<u8>>,
    },
    Null(usize),
}

impl StagedKeyCol {
    pub(super) fn new(ty: &LogicalType) -> Self {
        match unwrap_dict_type(ty) {
            LogicalType::Int32 | LogicalType::Date32 => Self::I32 {
                vals: Vec::new(),
                is_null: None,
            },
            LogicalType::Int64 | LogicalType::Timestamp64 { .. } => Self::I64 {
                vals: Vec::new(),
                is_null: None,
            },
            LogicalType::Decimal { precision, .. } => {
                if precision <= 9 {
                    Self::I32 {
                        vals: Vec::new(),
                        is_null: None,
                    }
                } else if precision <= 18 {
                    Self::I64 {
                        vals: Vec::new(),
                        is_null: None,
                    }
                } else {
                    Self::I128 {
                        vals: Vec::new(),
                        is_null: None,
                    }
                }
            }
            LogicalType::Float64 => Self::F64 {
                bits: Vec::new(),
                is_null: None,
            },
            LogicalType::Bool => Self::Bool {
                vals: Vec::new(),
                is_null: None,
            },
            LogicalType::Utf8 | LogicalType::Binary | LogicalType::Variant => Self::Bytes {
                views: Vec::new(),
                is_null: None,
            },
            LogicalType::Null | LogicalType::Dict { .. } => Self::Null(0),
        }
    }

    #[inline]
    fn mark_null(is_null: &mut Option<Vec<u8>>, prev_len: usize) {
        let v = is_null.get_or_insert_with(|| vec![0u8; prev_len]);
        v.push(1);
    }

    #[inline]
    fn mark_valid(is_null: &mut Option<Vec<u8>>) {
        if let Some(v) = is_null.as_mut() {
            v.push(0);
        }
    }

    #[inline]
    pub(super) fn push_i64_valid(&mut self, val: i64) {
        if let Self::I64 { vals, is_null } = self {
            vals.push(val);
            Self::mark_valid(is_null);
        }
    }

    #[inline]
    pub(super) fn push_str_view_valid(
        &mut self,
        sv: StringView,
        src_bufs: &[BufferBacking<'_>],
        str_arena: &mut Vec<u8>,
    ) -> usize {
        if let Self::Bytes { views, is_null } = self {
            Self::mark_valid(is_null);
            if sv.is_inline() {
                views.push(sv);
                0
            } else {
                let bytes = sv.as_bytes(src_bufs);
                let off = str_arena.len() as u32;
                str_arena.extend_from_slice(bytes);
                views.push(StringView::new_outline(bytes, 0, off));
                bytes.len()
            }
        } else {
            0
        }
    }

    pub(super) fn push_from_batch(
        &mut self,
        col: &ColumnVector,
        batch_bufs: &[BufferBacking<'_>],
        row: usize,
        str_arena: &mut Vec<u8>,
    ) -> usize {
        let row_null = col_row_is_null(col, row);
        match self {
            Self::I32 { vals, is_null } => {
                if row_null {
                    Self::mark_null(is_null, vals.len());
                    vals.push(0);
                } else {
                    Self::mark_valid(is_null);
                    vals.push(extract_i32(col, row).unwrap_or(0));
                }
                4
            }
            Self::I64 { vals, is_null } => {
                if row_null {
                    Self::mark_null(is_null, vals.len());
                    vals.push(0);
                } else {
                    Self::mark_valid(is_null);
                    vals.push(extract_i64(col, row).unwrap_or(0));
                }
                8
            }
            Self::I128 { vals, is_null } => {
                if row_null {
                    Self::mark_null(is_null, vals.len());
                    vals.push(0);
                } else {
                    Self::mark_valid(is_null);
                    vals.push(extract_i128(col, row).unwrap_or(0));
                }
                16
            }
            Self::F64 { bits, is_null } => {
                if row_null {
                    Self::mark_null(is_null, bits.len());
                    bits.push(0);
                } else {
                    Self::mark_valid(is_null);
                    bits.push(f64_to_sortable_u64(extract_f64(col, row).unwrap_or(0.0)));
                }
                8
            }
            Self::Bool { vals, is_null } => {
                if row_null {
                    Self::mark_null(is_null, vals.len());
                    vals.push(0);
                } else {
                    Self::mark_valid(is_null);
                    vals.push(u8::from(extract_bool(col, row).unwrap_or(false)));
                }
                1
            }
            Self::Bytes { views, is_null } => {
                if row_null {
                    Self::mark_null(is_null, views.len());
                    views.push(StringView::EMPTY);
                    16
                } else {
                    Self::mark_valid(is_null);
                    if let ColumnData::StringView(src_views) = &col.data {
                        let sv = src_views[row];
                        if sv.is_inline() {
                            views.push(sv);
                            return 16;
                        }
                        let b = sv.as_bytes(batch_bufs);
                        let off = str_arena.len() as u32;
                        str_arena.extend_from_slice(b);
                        views.push(StringView::new_outline(b, 0, off));
                        return 16 + b.len();
                    }
                    let b = extract_bytes(col, batch_bufs, row).unwrap_or(&[]);
                    if let Some(inline) = StringView::try_new_inline(b) {
                        views.push(inline);
                        16
                    } else {
                        let off = str_arena.len() as u32;
                        str_arena.extend_from_slice(b);
                        views.push(StringView::new_outline(b, 0, off));
                        16 + b.len()
                    }
                }
            }
            Self::Null(cnt) => {
                *cnt += 1;
                0
            }
        }
    }

    pub(super) fn extract_scalar(
        &self,
        row: usize,
        ty: &LogicalType,
        str_arena: &[u8],
    ) -> ScalarValue {
        match self {
            Self::I32 { vals, is_null } => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    ScalarValue::Null
                } else {
                    ScalarValue::Int32(vals[row])
                }
            }
            Self::I64 { vals, is_null } => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    ScalarValue::Null
                } else {
                    ScalarValue::Int64(vals[row])
                }
            }
            Self::I128 { vals, is_null } => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    ScalarValue::Null
                } else {
                    ScalarValue::Int128(vals[row])
                }
            }
            Self::F64 { bits, is_null } => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    ScalarValue::Null
                } else {
                    ScalarValue::Float64(sortable_u64_to_f64(bits[row]))
                }
            }
            Self::Bool { vals, is_null } => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    ScalarValue::Null
                } else {
                    ScalarValue::Bool(vals[row] != 0)
                }
            }
            Self::Bytes { views, is_null } => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    ScalarValue::Null
                } else {
                    let sv = views[row];
                    let b = if let Some(inline) = sv.inline_bytes() {
                        inline
                    } else {
                        let off = sv.offset().unwrap_or(0) as usize;
                        &str_arena[off..off + sv.len()]
                    };
                    if matches!(ty, LogicalType::Binary) {
                        ScalarValue::Binary(b.to_vec())
                    } else {
                        ScalarValue::Utf8(String::from_utf8_lossy(b).into_owned())
                    }
                }
            }
            Self::Null(_) => ScalarValue::Null,
        }
    }
}

/// Columnar staging storage for one aggregate's raw input values within a radix partition.
pub(super) enum StagedAggInput {
    /// `COUNT(*)` carries implicit weight 1 per raw staged row (0 bytes stored).
    CountStar,
    /// `COUNT(col)` stores `1` if valid else `0`.
    CountValid(Vec<u8>),
    I32 {
        vals: Vec<i32>,
        is_null: Option<Vec<u8>>,
    },
    I64 {
        vals: Vec<i64>,
        is_null: Option<Vec<u8>>,
    },
    I128 {
        vals: Vec<i128>,
        is_null: Option<Vec<u8>>,
    },
    F64 {
        vals: Vec<f64>,
        is_null: Option<Vec<u8>>,
    },
    Bool {
        vals: Vec<u8>,
        is_null: Option<Vec<u8>>,
    },
    Bytes {
        views: Vec<StringView>,
        arena: Vec<u8>,
        is_null: Option<Vec<u8>>,
    },
}

impl StagedAggInput {
    pub(super) fn new(op: AggOp, kind: AggStateKind) -> Self {
        match (op, kind) {
            (AggOp::CountStar, _) => Self::CountStar,
            (AggOp::Count(_), _) => Self::CountValid(Vec::new()),
            (_, AggStateKind::MinI32 | AggStateKind::MaxI32) => Self::I32 {
                vals: Vec::new(),
                is_null: None,
            },
            (_, AggStateKind::MinI64 | AggStateKind::MaxI64) => Self::I64 {
                vals: Vec::new(),
                is_null: None,
            },
            (
                _,
                AggStateKind::SumI128
                | AggStateKind::AvgI128
                | AggStateKind::MinI128
                | AggStateKind::MaxI128,
            ) => Self::I128 {
                vals: Vec::new(),
                is_null: None,
            },
            (
                _,
                AggStateKind::SumF64
                | AggStateKind::AvgF64
                | AggStateKind::MinF64
                | AggStateKind::MaxF64,
            ) => Self::F64 {
                vals: Vec::new(),
                is_null: None,
            },
            (_, AggStateKind::MinBool | AggStateKind::MaxBool) => Self::Bool {
                vals: Vec::new(),
                is_null: None,
            },
            (_, AggStateKind::MinBytes | AggStateKind::MaxBytes) => Self::Bytes {
                views: Vec::new(),
                arena: Vec::new(),
                is_null: None,
            },
            (_, AggStateKind::Count) => Self::CountValid(Vec::new()),
        }
    }

    #[inline]
    fn mark_null(is_null: &mut Option<Vec<u8>>, prev_len: usize) {
        let v = is_null.get_or_insert_with(|| vec![0u8; prev_len]);
        v.push(1);
    }

    #[inline]
    fn mark_valid(is_null: &mut Option<Vec<u8>>) {
        if let Some(v) = is_null.as_mut() {
            v.push(0);
        }
    }

    #[inline]
    pub(super) fn push_f64_valid(&mut self, v: f64) {
        if let Self::F64 { vals, is_null } = self {
            vals.push(v);
            Self::mark_valid(is_null);
        }
    }

    #[inline]
    pub(super) fn push_i128_valid(&mut self, v: i128) {
        if let Self::I128 { vals, is_null } = self {
            vals.push(v);
            Self::mark_valid(is_null);
        }
    }

    pub(super) fn push_from_batch(
        &mut self,
        op: AggOp,
        batch: &VectorBatch<'_>,
        row: usize,
    ) -> usize {
        let col_idx = match op {
            AggOp::CountStar => return 0,
            AggOp::Count(c) | AggOp::Sum(c) | AggOp::Avg(c) | AggOp::Min(c) | AggOp::Max(c) => c,
        };
        let col = &batch.columns[col_idx];
        let row_null = col_row_is_null(col, row);
        match self {
            Self::CountStar => 0,
            Self::CountValid(v) => {
                v.push(u8::from(!row_null));
                1
            }
            Self::I32 { vals, is_null } => {
                if row_null {
                    Self::mark_null(is_null, vals.len());
                    vals.push(0);
                } else {
                    Self::mark_valid(is_null);
                    vals.push(extract_i32(col, row).unwrap_or(0));
                }
                4
            }
            Self::I64 { vals, is_null } => {
                if row_null {
                    Self::mark_null(is_null, vals.len());
                    vals.push(0);
                } else {
                    Self::mark_valid(is_null);
                    vals.push(extract_i64(col, row).unwrap_or(0));
                }
                8
            }
            Self::I128 { vals, is_null } => {
                if row_null {
                    Self::mark_null(is_null, vals.len());
                    vals.push(0);
                } else {
                    Self::mark_valid(is_null);
                    vals.push(extract_i128(col, row).unwrap_or(0));
                }
                16
            }
            Self::F64 { vals, is_null } => {
                if row_null {
                    Self::mark_null(is_null, vals.len());
                    vals.push(0.0);
                } else {
                    Self::mark_valid(is_null);
                    vals.push(extract_f64(col, row).unwrap_or(0.0));
                }
                8
            }
            Self::Bool { vals, is_null } => {
                if row_null {
                    Self::mark_null(is_null, vals.len());
                    vals.push(0);
                } else {
                    Self::mark_valid(is_null);
                    vals.push(u8::from(extract_bool(col, row).unwrap_or(false)));
                }
                1
            }
            Self::Bytes {
                views,
                arena,
                is_null,
            } => {
                if row_null {
                    Self::mark_null(is_null, views.len());
                    views.push(StringView::EMPTY);
                    16
                } else {
                    Self::mark_valid(is_null);
                    let b = extract_bytes(col, &batch.buffers, row).unwrap_or(&[]);
                    if let Some(inline) = StringView::try_new_inline(b) {
                        views.push(inline);
                        16
                    } else {
                        let off = arena.len() as u32;
                        arena.extend_from_slice(b);
                        views.push(StringView::new_outline(b, 0, off));
                        16 + b.len()
                    }
                }
            }
        }
    }

    pub(super) fn extract_state(&self, row: usize, kind: AggStateKind) -> AggValueState {
        match (self, kind) {
            (Self::CountStar, AggStateKind::Count) => AggValueState::Count(1),
            (Self::CountValid(v), AggStateKind::Count) => AggValueState::Count(i64::from(v[row])),
            (Self::I128 { vals, is_null }, AggStateKind::SumI128) => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    AggValueState::SumI128 {
                        sum: 0,
                        has_val: false,
                    }
                } else {
                    AggValueState::SumI128 {
                        sum: vals[row],
                        has_val: true,
                    }
                }
            }
            (Self::I128 { vals, is_null }, AggStateKind::AvgI128) => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    AggValueState::AvgI128 { sum: 0, count: 0 }
                } else {
                    AggValueState::AvgI128 {
                        sum: vals[row],
                        count: 1,
                    }
                }
            }
            (Self::I128 { vals, is_null }, AggStateKind::MinI128) => AggValueState::MinI128(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row]),
            ),
            (Self::I128 { vals, is_null }, AggStateKind::MaxI128) => AggValueState::MaxI128(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row]),
            ),
            (Self::F64 { vals, is_null }, AggStateKind::SumF64) => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    AggValueState::SumF64 {
                        sum: 0.0,
                        has_val: false,
                    }
                } else {
                    AggValueState::SumF64 {
                        sum: vals[row],
                        has_val: true,
                    }
                }
            }
            (Self::F64 { vals, is_null }, AggStateKind::AvgF64) => {
                if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                    AggValueState::AvgF64 { sum: 0.0, count: 0 }
                } else {
                    AggValueState::AvgF64 {
                        sum: vals[row],
                        count: 1,
                    }
                }
            }
            (Self::F64 { vals, is_null }, AggStateKind::MinF64) => AggValueState::MinF64(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row]),
            ),
            (Self::F64 { vals, is_null }, AggStateKind::MaxF64) => AggValueState::MaxF64(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row]),
            ),
            (Self::I32 { vals, is_null }, AggStateKind::MinI32) => AggValueState::MinI32(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row]),
            ),
            (Self::I32 { vals, is_null }, AggStateKind::MaxI32) => AggValueState::MaxI32(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row]),
            ),
            (Self::I64 { vals, is_null }, AggStateKind::MinI64) => AggValueState::MinI64(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row]),
            ),
            (Self::I64 { vals, is_null }, AggStateKind::MaxI64) => AggValueState::MaxI64(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row]),
            ),
            (Self::Bool { vals, is_null }, AggStateKind::MinBool) => AggValueState::MinBool(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row] != 0),
            ),
            (Self::Bool { vals, is_null }, AggStateKind::MaxBool) => AggValueState::MaxBool(
                is_null
                    .as_ref()
                    .is_none_or(|n| n[row] == 0)
                    .then(|| vals[row] != 0),
            ),
            (
                Self::Bytes {
                    views,
                    arena,
                    is_null,
                },
                AggStateKind::MinBytes,
            ) => AggValueState::MinBytes(if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                None
            } else {
                let sv = views[row];
                let b = if let Some(inline) = sv.inline_bytes() {
                    inline
                } else {
                    let off = sv.offset().unwrap_or(0) as usize;
                    &arena[off..off + sv.len()]
                };
                Some(b.to_vec())
            }),
            (
                Self::Bytes {
                    views,
                    arena,
                    is_null,
                },
                AggStateKind::MaxBytes,
            ) => AggValueState::MaxBytes(if is_null.as_ref().is_some_and(|n| n[row] != 0) {
                None
            } else {
                let sv = views[row];
                let b = if let Some(inline) = sv.inline_bytes() {
                    inline
                } else {
                    let off = sv.offset().unwrap_or(0) as usize;
                    &arena[off..off + sv.len()]
                };
                Some(b.to_vec())
            }),
            _ => AggValueState::empty(kind),
        }
    }
}

/// Columnar staging buffer for one radix partition (`p in 0..NUM_PARTITIONS`).
pub(super) struct StagedPartition {
    pub(super) hashes: Vec<u64>,
    pub(super) keys: Vec<StagedKeyCol>,
    pub(super) str_arena: Vec<u8>,
    pub(super) raw_aggs: Vec<StagedAggInput>,
    pub(super) partials: Vec<PartialRecord>,
}

impl StagedPartition {
    pub(super) fn new(
        key_types: &[LogicalType],
        ops: &[AggOp],
        agg_kinds: &[AggStateKind],
    ) -> Self {
        Self {
            hashes: Vec::new(),
            keys: key_types.iter().map(StagedKeyCol::new).collect(),
            str_arena: Vec::new(),
            raw_aggs: ops
                .iter()
                .zip(agg_kinds.iter())
                .map(|(&op, &kind)| StagedAggInput::new(op, kind))
                .collect(),
            partials: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.hashes.is_empty() && self.partials.is_empty()
    }

    #[inline]
    pub(super) fn raw_len(&self) -> usize {
        self.hashes.len()
    }

    pub(super) fn push_partial(&mut self, rec: PartialRecord) {
        self.partials.push(rec);
    }

    /// Drains all staged rows and partial records into [`PartialRecord`]s (used only on spill).
    pub(super) fn drain_to_records(
        &mut self,
        key_types: &[LogicalType],
        agg_kinds: &[AggStateKind],
    ) -> Vec<PartialRecord> {
        let n = self.hashes.len();
        let mut out = Vec::with_capacity(self.partials.len() + n);
        out.append(&mut self.partials);
        for row in 0..n {
            let keys = self
                .keys
                .iter()
                .zip(key_types.iter())
                .map(|(kc, ty)| kc.extract_scalar(row, ty, &self.str_arena))
                .collect();
            let states = self
                .raw_aggs
                .iter()
                .zip(agg_kinds.iter())
                .map(|(ac, &kind)| ac.extract_state(row, kind))
                .collect();
            out.push(PartialRecord {
                hash: self.hashes[row],
                keys,
                states,
            });
        }
        self.hashes.clear();
        self.str_arena.clear();
        for kc in &mut self.keys {
            *kc = match kc {
                StagedKeyCol::I32 { .. } => StagedKeyCol::I32 {
                    vals: Vec::new(),
                    is_null: None,
                },
                StagedKeyCol::I64 { .. } => StagedKeyCol::I64 {
                    vals: Vec::new(),
                    is_null: None,
                },
                StagedKeyCol::I128 { .. } => StagedKeyCol::I128 {
                    vals: Vec::new(),
                    is_null: None,
                },
                StagedKeyCol::F64 { .. } => StagedKeyCol::F64 {
                    bits: Vec::new(),
                    is_null: None,
                },
                StagedKeyCol::Bool { .. } => StagedKeyCol::Bool {
                    vals: Vec::new(),
                    is_null: None,
                },
                StagedKeyCol::Bytes { .. } => StagedKeyCol::Bytes {
                    views: Vec::new(),
                    is_null: None,
                },
                StagedKeyCol::Null(_) => StagedKeyCol::Null(0),
            };
        }
        for ac in &mut self.raw_aggs {
            *ac = match ac {
                StagedAggInput::CountStar => StagedAggInput::CountStar,
                StagedAggInput::CountValid(_) => StagedAggInput::CountValid(Vec::new()),
                StagedAggInput::I32 { .. } => StagedAggInput::I32 {
                    vals: Vec::new(),
                    is_null: None,
                },
                StagedAggInput::I64 { .. } => StagedAggInput::I64 {
                    vals: Vec::new(),
                    is_null: None,
                },
                StagedAggInput::I128 { .. } => StagedAggInput::I128 {
                    vals: Vec::new(),
                    is_null: None,
                },
                StagedAggInput::F64 { .. } => StagedAggInput::F64 {
                    vals: Vec::new(),
                    is_null: None,
                },
                StagedAggInput::Bool { .. } => StagedAggInput::Bool {
                    vals: Vec::new(),
                    is_null: None,
                },
                StagedAggInput::Bytes { .. } => StagedAggInput::Bytes {
                    views: Vec::new(),
                    arena: Vec::new(),
                    is_null: None,
                },
            };
        }
        out
    }
}

/// Scatters one [`VectorBatch`] column-by-column into `NUM_PARTITIONS` columnar staging buffers
/// with hoisted type dispatch and zero per-row heap allocations.
pub(super) fn scatter_batch_to_partitions(
    batch: &VectorBatch<'_>,
    spec: &AggregateSpec,
    seed: u64,
    partitions: &mut [StagedPartition],
    hashes_scratch: &mut Vec<u64>,
) -> usize {
    let n = batch.len();
    if n == 0 {
        return 0;
    }
    debug_assert_eq!(partitions.len(), NUM_PARTITIONS);

    let sel = batch.sel.as_deref();
    hashes_scratch.clear();
    hashes_scratch.reserve(n);

    // 1. Compute 64-bit hashes for the batch in a tight hoisted loop.
    if spec.group_by.len() == 1 && sel.is_none() {
        let col = &batch.columns[spec.group_by[0]];
        if col.is_fast_all_valid() {
            match &col.data {
                ColumnData::FlatI64(vals) => {
                    for &k in &vals[..n] {
                        hashes_scratch.push(hash_i64(k, seed));
                    }
                }
                ColumnData::FlatI32(vals) => {
                    for &k in &vals[..n] {
                        hashes_scratch.push(hash_i64(i64::from(k), seed));
                    }
                }
                ColumnData::StringView(views) => {
                    for &sv in &views[..n] {
                        hashes_scratch.push(hash_string_view(sv, &batch.buffers, seed));
                    }
                }
                _ => {
                    for i in 0..n {
                        hashes_scratch.push(hash_batch_keys(batch, i, &spec.group_by, seed));
                    }
                }
            }
        } else {
            for i in 0..n {
                hashes_scratch.push(hash_batch_keys(batch, i, &spec.group_by, seed));
            }
        }
    } else {
        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            hashes_scratch.push(hash_batch_keys(batch, phys, &spec.group_by, seed));
        }
    }

    // 2. Extract partition indices (`hash >> 58`) into a tiny stack/L1 buffer (`<= 2 KiB`) and
    //    scatter hashes.
    let mut part_ids = [0u8; BATCH_SIZE];
    let mut overflow_parts: Vec<u8> = Vec::new();
    let p_slice: &[u8] = if n <= BATCH_SIZE {
        for i in 0..n {
            let h = hashes_scratch[i];
            let p = (h >> 58) as usize;
            part_ids[i] = p as u8;
            partitions[p].hashes.push(h);
        }
        &part_ids[..n]
    } else {
        overflow_parts.reserve(n);
        for &h in hashes_scratch.iter() {
            let p = (h >> 58) as usize;
            overflow_parts.push(p as u8);
            partitions[p].hashes.push(h);
        }
        &overflow_parts
    };

    let mut added_bytes = n * 8;

    // 3. Scatter grouping key columns (hoisted match outside the row loop!).
    for (k_i, &c_idx) in spec.group_by.iter().enumerate() {
        let col = &batch.columns[c_idx];
        if sel.is_none() && col.is_fast_all_valid() {
            match &col.data {
                ColumnData::FlatI64(vals) => {
                    for i in 0..n {
                        partitions[p_slice[i] as usize].keys[k_i].push_i64_valid(vals[i]);
                    }
                    added_bytes += n * 8;
                    continue;
                }
                ColumnData::StringView(views) => {
                    let mut str_bytes = 0usize;
                    for i in 0..n {
                        let part = &mut partitions[p_slice[i] as usize];
                        let b = part.keys[k_i].push_str_view_valid(
                            views[i],
                            &batch.buffers,
                            &mut part.str_arena,
                        );
                        str_bytes += b;
                    }
                    added_bytes += n * 16 + str_bytes;
                    continue;
                }
                _ => {}
            }
        }
        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let part = &mut partitions[p_slice[i] as usize];
            let b = part.keys[k_i].push_from_batch(col, &batch.buffers, phys, &mut part.str_arena);
            added_bytes += b;
        }
    }

    // 4. Scatter aggregate input columns (hoisted match outside the row loop!).
    for (a_i, &op) in spec.aggs.iter().enumerate() {
        if matches!(op, AggOp::CountStar) {
            continue;
        }
        let col_idx = match op {
            AggOp::CountStar => unreachable!(),
            AggOp::Count(c) | AggOp::Sum(c) | AggOp::Avg(c) | AggOp::Min(c) | AggOp::Max(c) => c,
        };
        let col = &batch.columns[col_idx];
        if sel.is_none() && col.is_fast_all_valid() {
            match (&col.data, &partitions[0].raw_aggs[a_i]) {
                (ColumnData::FlatF64(vals), StagedAggInput::F64 { .. }) => {
                    for i in 0..n {
                        partitions[p_slice[i] as usize].raw_aggs[a_i].push_f64_valid(vals[i]);
                    }
                    added_bytes += n * 8;
                    continue;
                }
                (ColumnData::FlatI64(vals), StagedAggInput::I128 { .. }) => {
                    for i in 0..n {
                        partitions[p_slice[i] as usize].raw_aggs[a_i]
                            .push_i128_valid(i128::from(vals[i]));
                    }
                    added_bytes += n * 16;
                    continue;
                }
                _ => {}
            }
        }
        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            let part = &mut partitions[p_slice[i] as usize];
            let b = part.raw_aggs[a_i].push_from_batch(op, batch, phys);
            added_bytes += b;
        }
    }

    added_bytes
}
