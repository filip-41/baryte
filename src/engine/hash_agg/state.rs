//! Aggregate accumulator state types, vectorized per-group updates, and scalar extractors.

use alloc::vec::Vec;

use crate::ir::AggOp;
use crate::model::columnar::{
    BufferBacking, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView, ValidityBitmap,
    VectorBatch,
};

use super::super::EngineError;
use super::super::sort::col_row_is_null;
use super::super::unwrap_dict_type;
use super::staging::StagedAggInput;

// ============================================================================
// Single-slot aggregate state (used for ungrouped, partial-state transfer, & spill)
// ============================================================================

#[derive(Debug, Clone)]
pub(super) enum AggValueState {
    Count(i64),
    SumI128 { sum: i128, has_val: bool },
    SumF64 { sum: f64, has_val: bool },
    AvgI128 { sum: i128, count: u64 },
    AvgF64 { sum: f64, count: u64 },
    MinI32(Option<i32>),
    MaxI32(Option<i32>),
    MinI64(Option<i64>),
    MaxI64(Option<i64>),
    MinI128(Option<i128>),
    MaxI128(Option<i128>),
    MinF64(Option<f64>),
    MaxF64(Option<f64>),
    MinBool(Option<bool>),
    MaxBool(Option<bool>),
    MinBytes(Option<Vec<u8>>),
    MaxBytes(Option<Vec<u8>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AggStateKind {
    Count,
    SumI128,
    SumF64,
    AvgI128,
    AvgF64,
    MinI32,
    MaxI32,
    MinI64,
    MaxI64,
    MinI128,
    MaxI128,
    MinF64,
    MaxF64,
    MinBool,
    MaxBool,
    MinBytes,
    MaxBytes,
}

pub(super) fn agg_state_kind(
    op: AggOp,
    input_schema: &[LogicalType],
) -> Result<AggStateKind, EngineError> {
    match op {
        AggOp::CountStar | AggOp::Count(_) => Ok(AggStateKind::Count),
        AggOp::Sum(c) => match unwrap_dict_type(&input_schema[c]) {
            LogicalType::Float64 => Ok(AggStateKind::SumF64),
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::Decimal { .. } => {
                Ok(AggStateKind::SumI128)
            }
            _ => Err(EngineError::TypeMismatch("SUM requires a numeric column")),
        },
        AggOp::Avg(c) => match unwrap_dict_type(&input_schema[c]) {
            LogicalType::Float64 => Ok(AggStateKind::AvgF64),
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::Decimal { .. } => {
                Ok(AggStateKind::AvgI128)
            }
            _ => Err(EngineError::TypeMismatch("AVG requires a numeric column")),
        },
        AggOp::Min(c) => match unwrap_dict_type(&input_schema[c]) {
            LogicalType::Int32 | LogicalType::Date32 => Ok(AggStateKind::MinI32),
            LogicalType::Int64 | LogicalType::Timestamp64 { .. } => Ok(AggStateKind::MinI64),
            LogicalType::Decimal { precision, .. } => {
                if precision <= 9 {
                    Ok(AggStateKind::MinI32)
                } else if precision <= 18 {
                    Ok(AggStateKind::MinI64)
                } else {
                    Ok(AggStateKind::MinI128)
                }
            }
            LogicalType::Float64 => Ok(AggStateKind::MinF64),
            LogicalType::Bool => Ok(AggStateKind::MinBool),
            LogicalType::Utf8 | LogicalType::Binary => Ok(AggStateKind::MinBytes),
            _ => Err(EngineError::TypeMismatch("unsupported type for MIN")),
        },
        AggOp::Max(c) => match unwrap_dict_type(&input_schema[c]) {
            LogicalType::Int32 | LogicalType::Date32 => Ok(AggStateKind::MaxI32),
            LogicalType::Int64 | LogicalType::Timestamp64 { .. } => Ok(AggStateKind::MaxI64),
            LogicalType::Decimal { precision, .. } => {
                if precision <= 9 {
                    Ok(AggStateKind::MaxI32)
                } else if precision <= 18 {
                    Ok(AggStateKind::MaxI64)
                } else {
                    Ok(AggStateKind::MaxI128)
                }
            }
            LogicalType::Float64 => Ok(AggStateKind::MaxF64),
            LogicalType::Bool => Ok(AggStateKind::MaxBool),
            LogicalType::Utf8 | LogicalType::Binary => Ok(AggStateKind::MaxBytes),
            _ => Err(EngineError::TypeMismatch("unsupported type for MAX")),
        },
    }
}

impl AggValueState {
    pub(super) fn empty(kind: AggStateKind) -> Self {
        match kind {
            AggStateKind::Count => Self::Count(0),
            AggStateKind::SumI128 => Self::SumI128 {
                sum: 0,
                has_val: false,
            },
            AggStateKind::SumF64 => Self::SumF64 {
                sum: 0.0,
                has_val: false,
            },
            AggStateKind::AvgI128 => Self::AvgI128 { sum: 0, count: 0 },
            AggStateKind::AvgF64 => Self::AvgF64 { sum: 0.0, count: 0 },
            AggStateKind::MinI32 => Self::MinI32(None),
            AggStateKind::MaxI32 => Self::MaxI32(None),
            AggStateKind::MinI64 => Self::MinI64(None),
            AggStateKind::MaxI64 => Self::MaxI64(None),
            AggStateKind::MinI128 => Self::MinI128(None),
            AggStateKind::MaxI128 => Self::MaxI128(None),
            AggStateKind::MinF64 => Self::MinF64(None),
            AggStateKind::MaxF64 => Self::MaxF64(None),
            AggStateKind::MinBool => Self::MinBool(None),
            AggStateKind::MaxBool => Self::MaxBool(None),
            AggStateKind::MinBytes => Self::MinBytes(None),
            AggStateKind::MaxBytes => Self::MaxBytes(None),
        }
    }

    pub(super) fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Self::Count(a), Self::Count(b)) => *a += *b,
            (
                Self::SumI128 {
                    sum: sa,
                    has_val: ha,
                },
                Self::SumI128 {
                    sum: sb,
                    has_val: hb,
                },
            ) => {
                if *hb {
                    *sa = sa.wrapping_add(*sb);
                    *ha = true;
                }
            }
            (
                Self::SumF64 {
                    sum: sa,
                    has_val: ha,
                },
                Self::SumF64 {
                    sum: sb,
                    has_val: hb,
                },
            ) => {
                if *hb {
                    *sa += *sb;
                    *ha = true;
                }
            }
            (Self::AvgI128 { sum: sa, count: ca }, Self::AvgI128 { sum: sb, count: cb }) => {
                *sa = sa.wrapping_add(*sb);
                *ca += *cb;
            }
            (Self::AvgF64 { sum: sa, count: ca }, Self::AvgF64 { sum: sb, count: cb }) => {
                *sa += *sb;
                *ca += *cb;
            }
            (Self::MinI32(a), Self::MinI32(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => x.min(*b),
                    None => *b,
                });
            }
            (Self::MaxI32(a), Self::MaxI32(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => x.max(*b),
                    None => *b,
                });
            }
            (Self::MinI64(a), Self::MinI64(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => x.min(*b),
                    None => *b,
                });
            }
            (Self::MaxI64(a), Self::MaxI64(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => x.max(*b),
                    None => *b,
                });
            }
            (Self::MinI128(a), Self::MinI128(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => x.min(*b),
                    None => *b,
                });
            }
            (Self::MaxI128(a), Self::MaxI128(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => x.max(*b),
                    None => *b,
                });
            }
            (Self::MinF64(a), Self::MinF64(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => f64_min(x, *b),
                    None => *b,
                });
            }
            (Self::MaxF64(a), Self::MaxF64(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => f64_max(x, *b),
                    None => *b,
                });
            }
            (Self::MinBool(a), Self::MinBool(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => x & *b,
                    None => *b,
                });
            }
            (Self::MaxBool(a), Self::MaxBool(Some(b))) => {
                *a = Some(match *a {
                    Some(x) => x | *b,
                    None => *b,
                });
            }
            (Self::MinBytes(a), Self::MinBytes(Some(b))) => {
                if a.as_ref().is_none_or(|cur| b.as_slice() < cur.as_slice()) {
                    *a = Some(b.clone());
                }
            }
            (Self::MaxBytes(a), Self::MaxBytes(Some(b)))
                if a.as_ref().is_none_or(|cur| b.as_slice() > cur.as_slice()) =>
            {
                *a = Some(b.clone());
            }
            _ => {}
        }
    }

    pub(super) fn to_scalar(&self, out_ty: &LogicalType) -> ScalarValue {
        match self {
            Self::Count(c) => ScalarValue::Int64(*c),
            Self::SumI128 { sum, has_val } => {
                if *has_val {
                    ScalarValue::Int128(*sum)
                } else {
                    ScalarValue::Null
                }
            }
            Self::SumF64 { sum, has_val } => {
                if *has_val {
                    ScalarValue::Float64(*sum)
                } else {
                    ScalarValue::Null
                }
            }
            Self::AvgI128 { sum, count } => {
                if *count == 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Float64(*sum as f64 / *count as f64)
                }
            }
            Self::AvgF64 { sum, count } => {
                if *count == 0 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Float64(*sum / *count as f64)
                }
            }
            Self::MinI32(v) | Self::MaxI32(v) => v.map_or(ScalarValue::Null, ScalarValue::Int32),
            Self::MinI64(v) | Self::MaxI64(v) => v.map_or(ScalarValue::Null, ScalarValue::Int64),
            Self::MinI128(v) | Self::MaxI128(v) => v.map_or(ScalarValue::Null, ScalarValue::Int128),
            Self::MinF64(v) | Self::MaxF64(v) => v.map_or(ScalarValue::Null, ScalarValue::Float64),
            Self::MinBool(v) | Self::MaxBool(v) => v.map_or(ScalarValue::Null, ScalarValue::Bool),
            Self::MinBytes(v) | Self::MaxBytes(v) => match v {
                None => ScalarValue::Null,
                Some(b) => {
                    if matches!(out_ty, LogicalType::Binary) {
                        ScalarValue::Binary(b.clone())
                    } else {
                        ScalarValue::Utf8(alloc::string::String::from_utf8_lossy(b).into_owned())
                    }
                }
            },
        }
    }
}

/// DuckDB-compatible `MIN` float order (`-inf < finite < +inf < NaN`): returns `NaN` only when
/// both operands are `NaN`, otherwise the smaller finite/infinite value.
#[inline(always)]
pub(super) fn f64_min(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a <= b {
        a
    } else {
        b
    }
}

/// DuckDB-compatible `MAX` float order (`-inf < finite < +inf < NaN`): `NaN` sorts greater than
/// `+inf`, matching DuckDB `v2.0.1` across both `hash_agg` and `window`.
#[inline(always)]
pub(super) fn f64_max(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        a
    } else if b.is_nan() || b > a {
        b
    } else {
        a
    }
}

#[inline]
pub(super) fn extract_i32(col: &ColumnVector, row: usize) -> Option<i32> {
    match &col.data {
        ColumnData::FlatI32(v) => Some(v[row]),
        ColumnData::Dictionary { keys, values } => extract_i32(values, keys[row] as usize),
        ColumnData::Constant {
            value: ScalarValue::Int32(v),
            ..
        } => Some(*v),
        _ => None,
    }
}

#[inline]
pub(super) fn extract_i64(col: &ColumnVector, row: usize) -> Option<i64> {
    match &col.data {
        ColumnData::FlatI64(v) => Some(v[row]),
        ColumnData::FlatI32(v) => Some(i64::from(v[row])),
        ColumnData::Dictionary { keys, values } => extract_i64(values, keys[row] as usize),
        ColumnData::Constant { value, .. } => match *value {
            ScalarValue::Int64(v) => Some(v),
            ScalarValue::Int32(v) => Some(i64::from(v)),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
pub(super) fn extract_i128(col: &ColumnVector, row: usize) -> Option<i128> {
    match &col.data {
        ColumnData::FlatI128(v) => Some(v[row]),
        ColumnData::FlatI64(v) => Some(i128::from(v[row])),
        ColumnData::FlatI32(v) => Some(i128::from(v[row])),
        ColumnData::Dictionary { keys, values } => extract_i128(values, keys[row] as usize),
        ColumnData::Constant { value, .. } => match *value {
            ScalarValue::Int128(v) => Some(v),
            ScalarValue::Int64(v) => Some(i128::from(v)),
            ScalarValue::Int32(v) => Some(i128::from(v)),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
pub(super) fn extract_f64(col: &ColumnVector, row: usize) -> Option<f64> {
    match &col.data {
        ColumnData::FlatF64(v) => Some(v[row]),
        ColumnData::FlatI64(v) => Some(v[row] as f64),
        ColumnData::FlatI32(v) => Some(f64::from(v[row])),
        ColumnData::Dictionary { keys, values } => extract_f64(values, keys[row] as usize),
        ColumnData::Constant {
            value: ScalarValue::Float64(v),
            ..
        } => Some(*v),
        _ => None,
    }
}

#[inline]
pub(super) fn extract_bool(col: &ColumnVector, row: usize) -> Option<bool> {
    match &col.data {
        ColumnData::FlatBool(v) => Some(v[row] != 0),
        ColumnData::Dictionary { keys, values } => extract_bool(values, keys[row] as usize),
        ColumnData::Constant {
            value: ScalarValue::Bool(v),
            ..
        } => Some(*v),
        _ => None,
    }
}

#[inline]
pub(super) fn extract_bytes<'a>(
    col: &'a ColumnVector,
    bufs: &'a [BufferBacking<'_>],
    row: usize,
) -> Option<&'a [u8]> {
    match &col.data {
        ColumnData::StringView(v) => Some(v[row].as_bytes(bufs)),
        ColumnData::Dictionary { keys, values } => extract_bytes(values, bufs, keys[row] as usize),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Utf8(s) => Some(s.as_bytes()),
            ScalarValue::Binary(b) => Some(b.as_slice()),
            _ => None,
        },
        _ => None,
    }
}

// ============================================================================
// Columnar per-group aggregate states (vectorized batch update + zero-copy emit)
// ============================================================================

pub(super) enum GroupAggCol {
    Count(Vec<i64>),
    SumI128 { sum: Vec<i128>, has: Vec<u8> },
    SumF64 { sum: Vec<f64>, has: Vec<u8> },
    AvgI128 { sum: Vec<i128>, cnt: Vec<u64> },
    AvgF64 { sum: Vec<f64>, cnt: Vec<u64> },
    MinI32 { val: Vec<i32>, has: Vec<u8> },
    MaxI32 { val: Vec<i32>, has: Vec<u8> },
    MinI64 { val: Vec<i64>, has: Vec<u8> },
    MaxI64 { val: Vec<i64>, has: Vec<u8> },
    MinI128 { val: Vec<i128>, has: Vec<u8> },
    MaxI128 { val: Vec<i128>, has: Vec<u8> },
    MinF64 { val: Vec<f64>, has: Vec<u8> },
    MaxF64 { val: Vec<f64>, has: Vec<u8> },
    MinBool { val: Vec<u8>, has: Vec<u8> },
    MaxBool { val: Vec<u8>, has: Vec<u8> },
    MinBytes(Vec<Option<Vec<u8>>>),
    MaxBytes(Vec<Option<Vec<u8>>>),
}

impl GroupAggCol {
    pub(super) fn new(kind: AggStateKind) -> Self {
        match kind {
            AggStateKind::Count => Self::Count(Vec::new()),
            AggStateKind::SumI128 => Self::SumI128 {
                sum: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::SumF64 => Self::SumF64 {
                sum: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::AvgI128 => Self::AvgI128 {
                sum: Vec::new(),
                cnt: Vec::new(),
            },
            AggStateKind::AvgF64 => Self::AvgF64 {
                sum: Vec::new(),
                cnt: Vec::new(),
            },
            AggStateKind::MinI32 => Self::MinI32 {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MaxI32 => Self::MaxI32 {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MinI64 => Self::MinI64 {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MaxI64 => Self::MaxI64 {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MinI128 => Self::MinI128 {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MaxI128 => Self::MaxI128 {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MinF64 => Self::MinF64 {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MaxF64 => Self::MaxF64 {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MinBool => Self::MinBool {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MaxBool => Self::MaxBool {
                val: Vec::new(),
                has: Vec::new(),
            },
            AggStateKind::MinBytes => Self::MinBytes(Vec::new()),
            AggStateKind::MaxBytes => Self::MaxBytes(Vec::new()),
        }
    }

    #[inline]
    fn push_empty(&mut self) {
        match self {
            Self::Count(v) => v.push(0),
            Self::SumI128 { sum, has } => {
                sum.push(0);
                has.push(0);
            }
            Self::SumF64 { sum, has } => {
                sum.push(0.0);
                has.push(0);
            }
            Self::AvgI128 { sum, cnt } => {
                sum.push(0);
                cnt.push(0);
            }
            Self::AvgF64 { sum, cnt } => {
                sum.push(0.0);
                cnt.push(0);
            }
            Self::MinI32 { val, has } | Self::MaxI32 { val, has } => {
                val.push(0);
                has.push(0);
            }
            Self::MinI64 { val, has } | Self::MaxI64 { val, has } => {
                val.push(0);
                has.push(0);
            }
            Self::MinI128 { val, has } | Self::MaxI128 { val, has } => {
                val.push(0);
                has.push(0);
            }
            Self::MinF64 { val, has } | Self::MaxF64 { val, has } => {
                val.push(0.0);
                has.push(0);
            }
            Self::MinBool { val, has } | Self::MaxBool { val, has } => {
                val.push(0);
                has.push(0);
            }
            Self::MinBytes(v) | Self::MaxBytes(v) => v.push(None),
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        match self {
            Self::Count(v) => v.capacity() * 8,
            Self::SumI128 { sum, has } => sum.capacity() * 16 + has.capacity(),
            Self::SumF64 { sum, has } => sum.capacity() * 8 + has.capacity(),
            Self::AvgI128 { sum, cnt } => sum.capacity() * 16 + cnt.capacity() * 8,
            Self::AvgF64 { sum, cnt } => sum.capacity() * 8 + cnt.capacity() * 8,
            Self::MinI32 { val, has } | Self::MaxI32 { val, has } => {
                val.capacity() * 4 + has.capacity()
            }
            Self::MinI64 { val, has } | Self::MaxI64 { val, has } => {
                val.capacity() * 8 + has.capacity()
            }
            Self::MinI128 { val, has } | Self::MaxI128 { val, has } => {
                val.capacity() * 16 + has.capacity()
            }
            Self::MinF64 { val, has } | Self::MaxF64 { val, has } => {
                val.capacity() * 8 + has.capacity()
            }
            Self::MinBool { val, has } | Self::MaxBool { val, has } => {
                val.capacity() + has.capacity()
            }
            Self::MinBytes(v) | Self::MaxBytes(v) => {
                v.capacity() * 24
                    + v.iter()
                        .map(|o| o.as_ref().map_or(0, Vec::capacity))
                        .sum::<usize>()
            }
        }
    }

    fn extract_state(&self, gid: usize) -> AggValueState {
        match self {
            Self::Count(v) => AggValueState::Count(v[gid]),
            Self::SumI128 { sum, has } => AggValueState::SumI128 {
                sum: sum[gid],
                has_val: has[gid] != 0,
            },
            Self::SumF64 { sum, has } => AggValueState::SumF64 {
                sum: sum[gid],
                has_val: has[gid] != 0,
            },
            Self::AvgI128 { sum, cnt } => AggValueState::AvgI128 {
                sum: sum[gid],
                count: cnt[gid],
            },
            Self::AvgF64 { sum, cnt } => AggValueState::AvgF64 {
                sum: sum[gid],
                count: cnt[gid],
            },
            Self::MinI32 { val, has } => AggValueState::MinI32((has[gid] != 0).then(|| val[gid])),
            Self::MaxI32 { val, has } => AggValueState::MaxI32((has[gid] != 0).then(|| val[gid])),
            Self::MinI64 { val, has } => AggValueState::MinI64((has[gid] != 0).then(|| val[gid])),
            Self::MaxI64 { val, has } => AggValueState::MaxI64((has[gid] != 0).then(|| val[gid])),
            Self::MinI128 { val, has } => AggValueState::MinI128((has[gid] != 0).then(|| val[gid])),
            Self::MaxI128 { val, has } => AggValueState::MaxI128((has[gid] != 0).then(|| val[gid])),
            Self::MinF64 { val, has } => AggValueState::MinF64((has[gid] != 0).then(|| val[gid])),
            Self::MaxF64 { val, has } => AggValueState::MaxF64((has[gid] != 0).then(|| val[gid])),
            Self::MinBool { val, has } => {
                AggValueState::MinBool((has[gid] != 0).then(|| val[gid] != 0))
            }
            Self::MaxBool { val, has } => {
                AggValueState::MaxBool((has[gid] != 0).then(|| val[gid] != 0))
            }
            Self::MinBytes(v) => AggValueState::MinBytes(v[gid].clone()),
            Self::MaxBytes(v) => AggValueState::MaxBytes(v[gid].clone()),
        }
    }

    fn merge_one(&mut self, gid: usize, st: &AggValueState) {
        match (self, st) {
            (Self::Count(v), AggValueState::Count(b)) => v[gid] += *b,
            (
                Self::SumI128 { sum, has },
                AggValueState::SumI128 {
                    sum: sb,
                    has_val: hb,
                },
            ) => {
                if *hb {
                    sum[gid] = sum[gid].wrapping_add(*sb);
                    has[gid] = 1;
                }
            }
            (
                Self::SumF64 { sum, has },
                AggValueState::SumF64 {
                    sum: sb,
                    has_val: hb,
                },
            ) => {
                if *hb {
                    sum[gid] += *sb;
                    has[gid] = 1;
                }
            }
            (Self::AvgI128 { sum, cnt }, AggValueState::AvgI128 { sum: sb, count: cb }) => {
                sum[gid] = sum[gid].wrapping_add(*sb);
                cnt[gid] += *cb;
            }
            (Self::AvgF64 { sum, cnt }, AggValueState::AvgF64 { sum: sb, count: cb }) => {
                sum[gid] += *sb;
                cnt[gid] += *cb;
            }
            (Self::MinI32 { val, has }, AggValueState::MinI32(Some(b))) => {
                if has[gid] == 0 || *b < val[gid] {
                    val[gid] = *b;
                    has[gid] = 1;
                }
            }
            (Self::MaxI32 { val, has }, AggValueState::MaxI32(Some(b))) => {
                if has[gid] == 0 || *b > val[gid] {
                    val[gid] = *b;
                    has[gid] = 1;
                }
            }
            (Self::MinI64 { val, has }, AggValueState::MinI64(Some(b))) => {
                if has[gid] == 0 || *b < val[gid] {
                    val[gid] = *b;
                    has[gid] = 1;
                }
            }
            (Self::MaxI64 { val, has }, AggValueState::MaxI64(Some(b))) => {
                if has[gid] == 0 || *b > val[gid] {
                    val[gid] = *b;
                    has[gid] = 1;
                }
            }
            (Self::MinI128 { val, has }, AggValueState::MinI128(Some(b))) => {
                if has[gid] == 0 || *b < val[gid] {
                    val[gid] = *b;
                    has[gid] = 1;
                }
            }
            (Self::MaxI128 { val, has }, AggValueState::MaxI128(Some(b))) => {
                if has[gid] == 0 || *b > val[gid] {
                    val[gid] = *b;
                    has[gid] = 1;
                }
            }
            (Self::MinF64 { val, has }, AggValueState::MinF64(Some(b))) => {
                if has[gid] == 0 {
                    val[gid] = *b;
                    has[gid] = 1;
                } else {
                    val[gid] = f64_min(val[gid], *b);
                }
            }
            (Self::MaxF64 { val, has }, AggValueState::MaxF64(Some(b))) => {
                if has[gid] == 0 {
                    val[gid] = *b;
                    has[gid] = 1;
                } else {
                    val[gid] = f64_max(val[gid], *b);
                }
            }
            (Self::MinBool { val, has }, AggValueState::MinBool(Some(b))) => {
                let bv = u8::from(*b);
                if has[gid] == 0 || bv < val[gid] {
                    val[gid] = bv;
                    has[gid] = 1;
                }
            }
            (Self::MaxBool { val, has }, AggValueState::MaxBool(Some(b))) => {
                let bv = u8::from(*b);
                if has[gid] == 0 || bv > val[gid] {
                    val[gid] = bv;
                    has[gid] = 1;
                }
            }
            (Self::MinBytes(v), AggValueState::MinBytes(Some(b))) => {
                if v[gid]
                    .as_ref()
                    .is_none_or(|cur| b.as_slice() < cur.as_slice())
                {
                    v[gid] = Some(b.clone());
                }
            }
            (Self::MaxBytes(v), AggValueState::MaxBytes(Some(b)))
                if v[gid]
                    .as_ref()
                    .is_none_or(|cur| b.as_slice() > cur.as_slice()) =>
            {
                v[gid] = Some(b.clone());
            }
            _ => {}
        }
    }

    pub(super) fn into_column(
        self,
        out_ty: LogicalType,
        out_bufs: &mut Vec<BufferBacking<'static>>,
    ) -> ColumnVector {
        match self {
            Self::Count(v) => ColumnVector {
                logical_type: LogicalType::Int64,
                data: ColumnData::FlatI64(v),
                validity: None,
            },
            Self::SumI128 { sum, has } => ColumnVector {
                logical_type: out_ty,
                data: ColumnData::FlatI128(sum),
                validity: has_vec_to_bitmap(&has),
            },
            Self::SumF64 { sum, has } => ColumnVector {
                logical_type: LogicalType::Float64,
                data: ColumnData::FlatF64(sum),
                validity: has_vec_to_bitmap(&has),
            },
            Self::AvgI128 { sum, cnt } => {
                let mut out = Vec::with_capacity(sum.len());
                let mut bm = ValidityBitmap::all_valid(sum.len());
                let mut any_null = false;
                for (i, (&s, &c)) in sum.iter().zip(cnt.iter()).enumerate() {
                    if c == 0 {
                        bm.set_null(i);
                        any_null = true;
                        out.push(0.0);
                    } else {
                        out.push(s as f64 / c as f64);
                    }
                }
                ColumnVector {
                    logical_type: LogicalType::Float64,
                    data: ColumnData::FlatF64(out),
                    validity: any_null.then_some(bm),
                }
            }
            Self::AvgF64 { sum, cnt } => {
                let mut out = Vec::with_capacity(sum.len());
                let mut bm = ValidityBitmap::all_valid(sum.len());
                let mut any_null = false;
                for (i, (&s, &c)) in sum.iter().zip(cnt.iter()).enumerate() {
                    if c == 0 {
                        bm.set_null(i);
                        any_null = true;
                        out.push(0.0);
                    } else {
                        out.push(s / c as f64);
                    }
                }
                ColumnVector {
                    logical_type: LogicalType::Float64,
                    data: ColumnData::FlatF64(out),
                    validity: any_null.then_some(bm),
                }
            }
            Self::MinI32 { val, has } | Self::MaxI32 { val, has } => ColumnVector {
                logical_type: out_ty,
                data: ColumnData::FlatI32(val),
                validity: has_vec_to_bitmap(&has),
            },
            Self::MinI64 { val, has } | Self::MaxI64 { val, has } => ColumnVector {
                logical_type: out_ty,
                data: ColumnData::FlatI64(val),
                validity: has_vec_to_bitmap(&has),
            },
            Self::MinI128 { val, has } | Self::MaxI128 { val, has } => ColumnVector {
                logical_type: out_ty,
                data: ColumnData::FlatI128(val),
                validity: has_vec_to_bitmap(&has),
            },
            Self::MinF64 { val, has } | Self::MaxF64 { val, has } => ColumnVector {
                logical_type: out_ty,
                data: ColumnData::FlatF64(val),
                validity: has_vec_to_bitmap(&has),
            },
            Self::MinBool { val, has } | Self::MaxBool { val, has } => ColumnVector {
                logical_type: out_ty,
                data: ColumnData::FlatBool(val),
                validity: has_vec_to_bitmap(&has),
            },
            Self::MinBytes(v) | Self::MaxBytes(v) => {
                let n = v.len();
                let mut views = Vec::with_capacity(n);
                let mut bm = ValidityBitmap::all_valid(n);
                let mut any_null = false;
                let mut arena = Vec::new();
                let buf_idx = out_bufs.len() as u32;
                for (i, item) in v.into_iter().enumerate() {
                    match item {
                        None => {
                            bm.set_null(i);
                            any_null = true;
                            views.push(StringView::EMPTY);
                        }
                        Some(b) => {
                            if let Some(inline) = StringView::try_new_inline(&b) {
                                views.push(inline);
                            } else {
                                let off = arena.len() as u32;
                                arena.extend_from_slice(&b);
                                views.push(StringView::new_outline(&b, buf_idx, off));
                            }
                        }
                    }
                }
                if !arena.is_empty() {
                    out_bufs.push(BufferBacking::from_vec(arena));
                }
                ColumnVector {
                    logical_type: out_ty,
                    data: ColumnData::StringView(views),
                    validity: any_null.then_some(bm),
                }
            }
        }
    }
}

fn has_vec_to_bitmap(has: &[u8]) -> Option<ValidityBitmap> {
    if has.iter().all(|&h| h != 0) {
        return None;
    }
    let mut bm = ValidityBitmap::with_capacity(has.len());
    for &h in has {
        bm.push(h != 0);
    }
    Some(bm)
}

pub(super) struct GroupAggStates {
    ops: Vec<AggOp>,
    pub(super) cols: Vec<GroupAggCol>,
}

impl GroupAggStates {
    pub(super) fn new(ops: &[AggOp], input_schema: &[LogicalType]) -> Result<Self, EngineError> {
        let mut cols = Vec::with_capacity(ops.len());
        for &op in ops {
            cols.push(GroupAggCol::new(agg_state_kind(op, input_schema)?));
        }
        Ok(Self {
            ops: ops.to_vec(),
            cols,
        })
    }

    #[inline]
    pub(super) fn push_empty_group(&mut self) {
        for c in &mut self.cols {
            c.push_empty();
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.cols.iter().map(GroupAggCol::estimated_bytes).sum()
    }

    pub(super) fn extract_group(&self, gid: usize) -> Vec<AggValueState> {
        self.cols.iter().map(|c| c.extract_state(gid)).collect()
    }

    pub(super) fn merge_group(&mut self, gid: usize, states: &[AggValueState]) {
        for (col, st) in self.cols.iter_mut().zip(states.iter()) {
            col.merge_one(gid, st);
        }
    }

    /// Vectorized update of all aggregates for a batch given pre-resolved `group_ids`.
    pub(super) fn update_batch(&mut self, batch: &VectorBatch<'_>, group_ids: &[u32]) {
        let sel = batch.sel.as_deref();
        let n = group_ids.len();

        // Fused fast path for the ubiquitous `[CountStar, Sum(Float64)]` pair (single pass over
        // `group_ids`, cutting group-id loads and cache pressure in half).
        if sel.is_none()
            && self.ops.len() == 2
            && matches!(self.ops[0], AggOp::CountStar)
            && let AggOp::Sum(c_idx) = self.ops[1]
            && batch.columns[c_idx].validity.is_none()
            && let ColumnData::FlatF64(vals) = &batch.columns[c_idx].data
        {
            let (first, rest) = self.cols.split_at_mut(1);
            if let (GroupAggCol::Count(counts), GroupAggCol::SumF64 { sum, has }) =
                (&mut first[0], &mut rest[0])
            {
                for i in 0..n {
                    let g = group_ids[i] as usize;
                    counts[g] += 1;
                    sum[g] += vals[i];
                    has[g] = 1;
                }
                return;
            }
        }

        for (op, agg_col) in self.ops.iter().zip(self.cols.iter_mut()) {
            match (*op, agg_col) {
                (AggOp::CountStar, GroupAggCol::Count(counts)) => {
                    for &gid in group_ids {
                        counts[gid as usize] += 1;
                    }
                }
                (AggOp::Count(c_idx), GroupAggCol::Count(counts)) => {
                    let col = &batch.columns[c_idx];
                    if col.validity.is_none()
                        && !matches!(
                            col.data,
                            ColumnData::Constant { .. } | ColumnData::Dictionary { .. }
                        )
                    {
                        for &gid in group_ids {
                            counts[gid as usize] += 1;
                        }
                    } else {
                        for i in 0..n {
                            let phys = sel.map_or(i, |s| s[i] as usize);
                            if !col_row_is_null(col, phys) {
                                counts[group_ids[i] as usize] += 1;
                            }
                        }
                    }
                }
                (AggOp::Sum(c_idx), GroupAggCol::SumI128 { sum, has }) => {
                    let col = &batch.columns[c_idx];
                    if sel.is_none() && col.validity.is_none() {
                        match &col.data {
                            ColumnData::FlatI64(vals) => {
                                for i in 0..n {
                                    let g = group_ids[i] as usize;
                                    sum[g] = sum[g].wrapping_add(i128::from(vals[i]));
                                    has[g] = 1;
                                }
                                continue;
                            }
                            ColumnData::FlatI32(vals) => {
                                for i in 0..n {
                                    let g = group_ids[i] as usize;
                                    sum[g] = sum[g].wrapping_add(i128::from(vals[i]));
                                    has[g] = 1;
                                }
                                continue;
                            }
                            _ => {}
                        }
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i128(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            sum[g] = sum[g].wrapping_add(v);
                            has[g] = 1;
                        }
                    }
                }
                (AggOp::Sum(c_idx), GroupAggCol::SumF64 { sum, has }) => {
                    let col = &batch.columns[c_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatF64(vals) = &col.data
                    {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            sum[g] += vals[i];
                            has[g] = 1;
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_f64(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            sum[g] += v;
                            has[g] = 1;
                        }
                    }
                }
                (AggOp::Avg(c_idx), GroupAggCol::AvgI128 { sum, cnt }) => {
                    let col = &batch.columns[c_idx];
                    if sel.is_none() && col.validity.is_none() {
                        match &col.data {
                            ColumnData::FlatI64(vals) => {
                                for i in 0..n {
                                    let g = group_ids[i] as usize;
                                    sum[g] = sum[g].wrapping_add(i128::from(vals[i]));
                                    cnt[g] += 1;
                                }
                                continue;
                            }
                            ColumnData::FlatI32(vals) => {
                                for i in 0..n {
                                    let g = group_ids[i] as usize;
                                    sum[g] = sum[g].wrapping_add(i128::from(vals[i]));
                                    cnt[g] += 1;
                                }
                                continue;
                            }
                            _ => {}
                        }
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i128(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            sum[g] = sum[g].wrapping_add(v);
                            cnt[g] += 1;
                        }
                    }
                }
                (AggOp::Avg(c_idx), GroupAggCol::AvgF64 { sum, cnt }) => {
                    let col = &batch.columns[c_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatF64(vals) = &col.data
                    {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            sum[g] += vals[i];
                            cnt[g] += 1;
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_f64(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            sum[g] += v;
                            cnt[g] += 1;
                        }
                    }
                }
                (AggOp::Min(c_idx), GroupAggCol::MinI64 { val, has }) => {
                    let col = &batch.columns[c_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatI64(vals) = &col.data
                    {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] < val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i64(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || v < val[g] {
                                val[g] = v;
                                has[g] = 1;
                            }
                        }
                    }
                }
                (AggOp::Max(c_idx), GroupAggCol::MaxI64 { val, has }) => {
                    let col = &batch.columns[c_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatI64(vals) = &col.data
                    {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] > val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i64(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || v > val[g] {
                                val[g] = v;
                                has[g] = 1;
                            }
                        }
                    }
                }
                (AggOp::Min(c_idx), GroupAggCol::MinI32 { val, has }) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i32(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || v < val[g] {
                                val[g] = v;
                                has[g] = 1;
                            }
                        }
                    }
                }
                (AggOp::Max(c_idx), GroupAggCol::MaxI32 { val, has }) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i32(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || v > val[g] {
                                val[g] = v;
                                has[g] = 1;
                            }
                        }
                    }
                }
                (AggOp::Min(c_idx), GroupAggCol::MinI128 { val, has }) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i128(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || v < val[g] {
                                val[g] = v;
                                has[g] = 1;
                            }
                        }
                    }
                }
                (AggOp::Max(c_idx), GroupAggCol::MaxI128 { val, has }) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i128(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || v > val[g] {
                                val[g] = v;
                                has[g] = 1;
                            }
                        }
                    }
                }
                (AggOp::Min(c_idx), GroupAggCol::MinF64 { val, has }) => {
                    let col = &batch.columns[c_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatF64(vals) = &col.data
                    {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 {
                                val[g] = vals[i];
                                has[g] = 1;
                            } else {
                                val[g] = f64_min(val[g], vals[i]);
                            }
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_f64(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 {
                                val[g] = v;
                                has[g] = 1;
                            } else {
                                val[g] = f64_min(val[g], v);
                            }
                        }
                    }
                }
                (AggOp::Max(c_idx), GroupAggCol::MaxF64 { val, has }) => {
                    let col = &batch.columns[c_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatF64(vals) = &col.data
                    {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 {
                                val[g] = vals[i];
                                has[g] = 1;
                            } else {
                                val[g] = f64_max(val[g], vals[i]);
                            }
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_f64(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 {
                                val[g] = v;
                                has[g] = 1;
                            } else {
                                val[g] = f64_max(val[g], v);
                            }
                        }
                    }
                }
                (AggOp::Min(c_idx), GroupAggCol::MinBool { val, has }) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_bool(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            let bv = u8::from(v);
                            if has[g] == 0 || bv < val[g] {
                                val[g] = bv;
                                has[g] = 1;
                            }
                        }
                    }
                }
                (AggOp::Max(c_idx), GroupAggCol::MaxBool { val, has }) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_bool(col, phys)
                        {
                            let g = group_ids[i] as usize;
                            let bv = u8::from(v);
                            if has[g] == 0 || bv > val[g] {
                                val[g] = bv;
                                has[g] = 1;
                            }
                        }
                    }
                }
                (AggOp::Min(c_idx), GroupAggCol::MinBytes(vals)) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(b) = extract_bytes(col, &batch.buffers, phys)
                        {
                            let g = group_ids[i] as usize;
                            if vals[g].as_ref().is_none_or(|cur| b < cur.as_slice()) {
                                vals[g] = Some(b.to_vec());
                            }
                        }
                    }
                }
                (AggOp::Max(c_idx), GroupAggCol::MaxBytes(vals)) => {
                    let col = &batch.columns[c_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(b) = extract_bytes(col, &batch.buffers, phys)
                        {
                            let g = group_ids[i] as usize;
                            if vals[g].as_ref().is_none_or(|cur| b > cur.as_slice()) {
                                vals[g] = Some(b.to_vec());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Vectorized update of all aggregates directly from columnar radix-partitioned
    /// [`StagedAggInput`]s.
    pub(super) fn update_staged(&mut self, raw_aggs: &[StagedAggInput], group_ids: &[u32]) {
        let n = group_ids.len();

        // Fused fast path for `[CountStar, Sum(Float64)]` non-null staged inputs.
        if raw_aggs.len() == 2
            && matches!(raw_aggs[0], StagedAggInput::CountStar)
            && let StagedAggInput::F64 {
                vals,
                is_null: None,
            } = &raw_aggs[1]
        {
            let (first, rest) = self.cols.split_at_mut(1);
            if let (GroupAggCol::Count(counts), GroupAggCol::SumF64 { sum, has }) =
                (&mut first[0], &mut rest[0])
            {
                for i in 0..n {
                    let g = group_ids[i] as usize;
                    counts[g] += 1;
                    sum[g] += vals[i];
                    has[g] = 1;
                }
                return;
            }
        }
        for (raw, agg_col) in raw_aggs.iter().zip(self.cols.iter_mut()) {
            match (raw, agg_col) {
                (StagedAggInput::CountStar, GroupAggCol::Count(counts)) => {
                    for &gid in group_ids {
                        counts[gid as usize] += 1;
                    }
                }
                (StagedAggInput::CountValid(valid), GroupAggCol::Count(counts)) => {
                    for i in 0..n {
                        counts[group_ids[i] as usize] += i64::from(valid[i]);
                    }
                }
                (StagedAggInput::I128 { vals, is_null }, GroupAggCol::SumI128 { sum, has }) => {
                    if let Some(nulls) = is_null {
                        for i in 0..n {
                            if nulls[i] == 0 {
                                let g = group_ids[i] as usize;
                                sum[g] = sum[g].wrapping_add(vals[i]);
                                has[g] = 1;
                            }
                        }
                    } else {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            sum[g] = sum[g].wrapping_add(vals[i]);
                            has[g] = 1;
                        }
                    }
                }
                (StagedAggInput::F64 { vals, is_null }, GroupAggCol::SumF64 { sum, has }) => {
                    if let Some(nulls) = is_null {
                        for i in 0..n {
                            if nulls[i] == 0 {
                                let g = group_ids[i] as usize;
                                sum[g] += vals[i];
                                has[g] = 1;
                            }
                        }
                    } else {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            sum[g] += vals[i];
                            has[g] = 1;
                        }
                    }
                }
                (StagedAggInput::I128 { vals, is_null }, GroupAggCol::AvgI128 { sum, cnt }) => {
                    if let Some(nulls) = is_null {
                        for i in 0..n {
                            if nulls[i] == 0 {
                                let g = group_ids[i] as usize;
                                sum[g] = sum[g].wrapping_add(vals[i]);
                                cnt[g] += 1;
                            }
                        }
                    } else {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            sum[g] = sum[g].wrapping_add(vals[i]);
                            cnt[g] += 1;
                        }
                    }
                }
                (StagedAggInput::F64 { vals, is_null }, GroupAggCol::AvgF64 { sum, cnt }) => {
                    if let Some(nulls) = is_null {
                        for i in 0..n {
                            if nulls[i] == 0 {
                                let g = group_ids[i] as usize;
                                sum[g] += vals[i];
                                cnt[g] += 1;
                            }
                        }
                    } else {
                        for i in 0..n {
                            let g = group_ids[i] as usize;
                            sum[g] += vals[i];
                            cnt[g] += 1;
                        }
                    }
                }
                (StagedAggInput::I32 { vals, is_null }, GroupAggCol::MinI32 { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] < val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                    }
                }
                (StagedAggInput::I32 { vals, is_null }, GroupAggCol::MaxI32 { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] > val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                    }
                }
                (StagedAggInput::I64 { vals, is_null }, GroupAggCol::MinI64 { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] < val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                    }
                }
                (StagedAggInput::I64 { vals, is_null }, GroupAggCol::MaxI64 { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] > val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                    }
                }
                (StagedAggInput::I128 { vals, is_null }, GroupAggCol::MinI128 { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] < val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                    }
                }
                (StagedAggInput::I128 { vals, is_null }, GroupAggCol::MaxI128 { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] > val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                    }
                }
                (StagedAggInput::F64 { vals, is_null }, GroupAggCol::MinF64 { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 {
                                val[g] = vals[i];
                                has[g] = 1;
                            } else {
                                val[g] = f64_min(val[g], vals[i]);
                            }
                        }
                    }
                }
                (StagedAggInput::F64 { vals, is_null }, GroupAggCol::MaxF64 { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 {
                                val[g] = vals[i];
                                has[g] = 1;
                            } else {
                                val[g] = f64_max(val[g], vals[i]);
                            }
                        }
                    }
                }
                (StagedAggInput::Bool { vals, is_null }, GroupAggCol::MinBool { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] < val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                    }
                }
                (StagedAggInput::Bool { vals, is_null }, GroupAggCol::MaxBool { val, has }) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let g = group_ids[i] as usize;
                            if has[g] == 0 || vals[i] > val[g] {
                                val[g] = vals[i];
                                has[g] = 1;
                            }
                        }
                    }
                }
                (
                    StagedAggInput::Bytes {
                        views,
                        arena,
                        is_null,
                    },
                    GroupAggCol::MinBytes(dst),
                ) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let sv = views[i];
                            let b = if let Some(inline) = sv.inline_bytes() {
                                inline
                            } else {
                                let off = sv.offset().unwrap_or(0) as usize;
                                &arena[off..off + sv.len()]
                            };
                            let g = group_ids[i] as usize;
                            if dst[g].as_ref().is_none_or(|cur| b < cur.as_slice()) {
                                dst[g] = Some(b.to_vec());
                            }
                        }
                    }
                }
                (
                    StagedAggInput::Bytes {
                        views,
                        arena,
                        is_null,
                    },
                    GroupAggCol::MaxBytes(dst),
                ) => {
                    for i in 0..n {
                        if is_null.as_ref().is_none_or(|nl| nl[i] == 0) {
                            let sv = views[i];
                            let b = if let Some(inline) = sv.inline_bytes() {
                                inline
                            } else {
                                let off = sv.offset().unwrap_or(0) as usize;
                                &arena[off..off + sv.len()]
                            };
                            let g = group_ids[i] as usize;
                            if dst[g].as_ref().is_none_or(|cur| b > cur.as_slice()) {
                                dst[g] = Some(b.to_vec());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}
