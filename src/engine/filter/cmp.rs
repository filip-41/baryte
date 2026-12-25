//! Vectorized comparison evaluation (fast flat col-col path, numeric/temporal/bytes/variant).

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, EvalDialect, SortKey};
use crate::model::columnar::decoded::{eval_ord_cmp_pair, push_where};
use crate::model::columnar::hash::f64_to_sortable_u64;
use crate::model::columnar::{
    CmpOp, ColumnData, ColumnVector, LogicalType, ScalarValue, ValidityBitmap, VariantRef,
    VectorBatch, cmp_decimal_vs_f64, timestamp_to_nanos,
};

use super::super::EngineError;
use super::super::sort::{cmp_scalars, cmp_value_views};
use super::super::stdlib::mark_null;
use super::{
    ErrorMask, ErrorPolicy, EvalErrorCode, NumKind, RowKind, base_logical_type,
    col_row_as_variant_ref, col_row_kind, combine_binary_validity, num_kind, promote_num,
    row_bytes,
};

#[inline(always)]
fn eval_f64_cmp(a: f64, b: f64, cmp: CmpOp, dialect: EvalDialect) -> bool {
    match a.partial_cmp(&b) {
        Some(o) => cmp.matches(o),
        None if dialect == EvalDialect::Jq2vl => match cmp {
            CmpOp::Eq => false,
            CmpOp::Ne => true,
            _ => cmp.matches(f64_to_sortable_u64(a).cmp(&f64_to_sortable_u64(b))),
        },
        None => cmp == CmpOp::Ne,
    }
}

#[inline(always)]
fn cmp_sv(
    a: &crate::model::columnar::StringView,
    b: &crate::model::columnar::StringView,
    ba: &crate::model::columnar::BufferBackingList<'_>,
    bb: &crate::model::columnar::BufferBackingList<'_>,
    cmp: CmpOp,
) -> bool {
    match cmp {
        CmpOp::Eq => a.eq_with_buffers(b, ba, bb),
        CmpOp::Ne => !a.eq_with_buffers(b, ba, bb),
        _ => cmp.matches(a.cmp_with_buffers(b, ba, bb)),
    }
}

#[inline]
fn bool_col<'src>(out: Vec<u8>, val_bm: Option<ValidityBitmap>) -> ColumnVector<'src> {
    ColumnVector::with_validity(LogicalType::Bool, ColumnData::FlatBool(out), val_bm)
}

#[inline(never)]
fn cmp_ord_slices<T: Copy + Ord>(a: &[T], b: &[T], cmp: CmpOp, out: &mut [u8]) {
    for (dst, (&x, &y)) in out.iter_mut().zip(a.iter().zip(b)) {
        *dst = u8::from(cmp.matches(x.cmp(&y)));
    }
}

#[inline]
pub(super) fn try_fast_col_col_cmp(
    batch: &VectorBatch<'_>,
    lhs_idx: usize,
    rhs_idx: usize,
    cmp: CmpOp,
    dialect: EvalDialect,
    sel_out: &mut Vec<u32>,
) -> bool {
    let (Some(lc), Some(rc)) = (batch.columns.get(lhs_idx), batch.columns.get(rhs_idx)) else {
        return false;
    };
    if lc.logical_type != rc.logical_type || !lc.is_fast_all_valid() || !rc.is_fast_all_valid() {
        return false;
    }
    let (raw_len, sel_in) = (batch.raw_len, batch.sel.as_deref());
    sel_out.clear();

    match (&lc.data, &rc.data) {
        (ColumnData::FlatI64(a), ColumnData::FlatI64(b)) => {
            eval_ord_cmp_pair(a, b, cmp, sel_in, raw_len, sel_out);
            true
        }
        (ColumnData::FlatU64(a), ColumnData::FlatU64(b)) => {
            eval_ord_cmp_pair(a, b, cmp, sel_in, raw_len, sel_out);
            true
        }
        (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) => {
            eval_ord_cmp_pair(a, b, cmp, sel_in, raw_len, sel_out);
            true
        }
        (ColumnData::FlatF64(a), ColumnData::FlatF64(b)) => {
            if dialect == EvalDialect::Jq2vl {
                push_where(sel_in, raw_len, sel_out, |i| {
                    eval_f64_cmp(a[i], b[i], cmp, dialect)
                });
            } else {
                eval_ord_cmp_pair(a, b, cmp, sel_in, raw_len, sel_out);
            }
            true
        }
        (ColumnData::FlatBool(a), ColumnData::FlatBool(b)) => {
            push_where(sel_in, raw_len, sel_out, |i| {
                cmp.matches((a[i] != 0).cmp(&(b[i] != 0)))
            });
            true
        }
        (
            ColumnData::StringView {
                views: a,
                buffers: ba,
            },
            ColumnData::StringView {
                views: b,
                buffers: bb,
            },
        ) => {
            push_where(sel_in, raw_len, sel_out, |i| {
                cmp_sv(&a[i], &b[i], ba, bb, cmp)
            });
            true
        }
        _ => false,
    }
}

struct CmpCtx<'a, 'b> {
    len: usize,
    cmp: CmpOp,
    dialect: EvalDialect,
    val_bm: Option<ValidityBitmap>,
    policy: &'a mut ErrorPolicy<'b>,
}

impl CmpCtx<'_, '_> {
    #[inline(never)]
    fn eval_non_valid(
        &mut self,
        slot: &mut u8,
        i: usize,
        ls: RowKind,
        rs: RowKind,
    ) -> Result<(), EngineError> {
        match self.dialect {
            EvalDialect::Sql3vl => mark_null(&mut self.val_bm, self.len, i),
            EvalDialect::Jq2vl => {
                *slot = u8::from(
                    self.cmp.matches(
                        (ls != RowKind::Valid)
                            .cmp(&(rs != RowKind::Valid))
                            .reverse(),
                    ),
                );
            }
            EvalDialect::Sq => match self.cmp {
                CmpOp::Eq | CmpOp::Ne => *slot = u8::from((ls == rs) == (self.cmp == CmpOp::Eq)),
                _ => {
                    *slot = 0;
                    if ls == RowKind::Absent || rs == RowKind::Absent {
                        self.policy.record(i, EvalErrorCode::AbsentInStrictOp)?;
                        mark_null(&mut self.val_bm, self.len, i);
                    }
                }
            },
        }
        Ok(())
    }

    #[inline(never)]
    fn eval_variant<'src>(
        &mut self,
        l: &ColumnVector<'src>,
        l_err: &ErrorMask,
        r: &ColumnVector<'src>,
        r_err: &ErrorMask,
    ) -> Result<ColumnVector<'src>, EngineError> {
        let mut out = vec![0u8; self.len];
        for (i, slot) in out.iter_mut().enumerate() {
            if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
                self.policy.record(i, code)?;
                mark_null(&mut self.val_bm, self.len, i);
                continue;
            }
            let (ls, rs) = (col_row_kind(l, i), col_row_kind(r, i));
            if ls != RowKind::Valid || rs != RowKind::Valid {
                self.eval_non_valid(slot, i, ls, rs)?;
                continue;
            }
            let (va, vb) = (col_row_as_variant_ref(l, i), col_row_as_variant_ref(r, i));
            let res = if self.dialect == EvalDialect::Jq2vl {
                Ok(if matches!(self.cmp, CmpOp::Eq | CmpOp::Ne) {
                    va.eq_jq(&vb) == (self.cmp == CmpOp::Eq)
                } else {
                    self.cmp.matches(va.cmp_jq_total(&vb))
                })
            } else {
                match va.cmp_strict(&vb) {
                    Ok(Some(ord)) => Ok(self.cmp.matches(ord)),
                    Ok(None) => Ok(self.cmp == CmpOp::Ne),
                    Err(()) => {
                        let same = matches!(
                            (&va, &vb),
                            (VariantRef::Array(_), VariantRef::Array(_))
                                | (VariantRef::Object(_), VariantRef::Object(_))
                        );
                        if matches!(self.cmp, CmpOp::Eq | CmpOp::Ne)
                            && (self.dialect == EvalDialect::Sq || same)
                        {
                            Ok((same && va.eq_jq(&vb)) == (self.cmp == CmpOp::Eq))
                        } else {
                            Err(EvalErrorCode::TypeMismatch)
                        }
                    }
                }
            };
            match res {
                Ok(b) => *slot = u8::from(b),
                Err(code) => {
                    self.policy.record(i, code)?;
                    mark_null(&mut self.val_bm, self.len, i);
                }
            }
        }
        Ok(bool_col(out, self.val_bm.take()))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_cmp_vectors<'src>(
    cmp: CmpOp,
    l: &ColumnVector<'src>,
    l_err: &ErrorMask,
    r: &ColumnVector<'src>,
    r_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let is_var = |c: &ColumnVector<'_>| {
        matches!(
            c.data,
            ColumnData::Variant(_)
                | ColumnData::Constant {
                    value: ScalarValue::Variant(_),
                    ..
                }
        )
    };
    let (lt, rt) = (
        base_logical_type(&l.logical_type),
        base_logical_type(&r.logical_type),
    );
    let num_pair = num_kind(l).zip(num_kind(r));
    if is_var(l) || is_var(r) || (num_pair.is_none() && lt.is_numeric() && rt.is_numeric()) {
        return CmpCtx {
            len,
            cmp,
            dialect,
            val_bm: None,
            policy: &mut policy,
        }
        .eval_variant(l, l_err, r, r_err);
    }

    let val_bm = if dialect == EvalDialect::Sql3vl {
        combine_binary_validity(l, l_err, r, r_err, len, dialect, &mut policy)?.0
    } else {
        None
    };
    let mut ctx = CmpCtx {
        len,
        cmp,
        dialect,
        val_bm,
        policy: &mut policy,
    };
    let mut out = vec![0u8; len];

    let (ld, rd) = (l.decode(), r.decode());
    macro_rules! fill {
        (|$i:ident| $e:expr) => {
            for $i in 0..len {
                out[$i] = u8::from($e);
            }
        };
    }

    if let Some((lk, rk)) = num_pair {
        if (lk == NumKind::F64) != (rk == NumKind::F64) {
            let flip = lk == NumKind::F64;
            let (int_dec, flt_dec) = if flip { (rd, ld) } else { (ld, rd) };
            let sc = match int_dec.logical_type {
                LogicalType::Decimal { scale, .. } => *scale,
                _ => 0,
            };
            let (iv, fv) = (int_dec.as_i128_cow(len), flt_dec.as_f64_cow(len));
            fill!(|i| match cmp_decimal_vs_f64(iv[i], sc, fv[i]) {
                Some(o) => cmp.matches(if flip { o.reverse() } else { o }),
                None if dialect == EvalDialect::Jq2vl => match cmp {
                    CmpOp::Eq => false,
                    CmpOp::Ne => true,
                    _ => cmp.matches(if flip {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }),
                },
                None => cmp == CmpOp::Ne,
            });
        } else {
            match promote_num(lk, rk) {
                NumKind::F64 => {
                    let (a, b) = (ld.as_f64_cow(len), rd.as_f64_cow(len));
                    fill!(|i| eval_f64_cmp(a[i], b[i], cmp, dialect));
                }
                NumKind::I64 => {
                    cmp_ord_slices(&ld.as_i64_cow(len), &rd.as_i64_cow(len), cmp, &mut out)
                }
                NumKind::U64 => {
                    cmp_ord_slices(&ld.as_u64_cow(len), &rd.as_u64_cow(len), cmp, &mut out)
                }
                NumKind::I32 => {
                    cmp_ord_slices(&ld.as_i32_cow(len), &rd.as_i32_cow(len), cmp, &mut out)
                }
                NumKind::I128 => {
                    cmp_ord_slices(&ld.as_i128_cow(len), &rd.as_i128_cow(len), cmp, &mut out)
                }
            }
        }
    } else if matches!((lt, rt), (LogicalType::Date32, LogicalType::Date32)) {
        cmp_ord_slices(&ld.as_i32_cow(len), &rd.as_i32_cow(len), cmp, &mut out);
    } else if let (
        LogicalType::Timestamp64 { unit: ua, .. },
        LogicalType::Timestamp64 { unit: ub, .. },
    ) = (lt, rt)
    {
        let (a, b) = (ld.as_i64_cow(len), rd.as_i64_cow(len));
        if ua == ub {
            cmp_ord_slices(&a, &b, cmp, &mut out);
        } else {
            fill!(
                |i| cmp.matches(timestamp_to_nanos(a[i], *ua).cmp(&timestamp_to_nanos(b[i], *ub)))
            );
        }
    } else if lt == rt && matches!(lt, LogicalType::Utf8 | LogicalType::Binary) {
        match (&l.data, &r.data) {
            (
                ColumnData::StringView {
                    views: a,
                    buffers: ba,
                },
                ColumnData::StringView {
                    views: b,
                    buffers: bb,
                },
            ) => fill!(|i| cmp_sv(&a[i], &b[i], ba, bb, cmp)),
            _ => fill!(|i| {
                let (Some(a), Some(b)) = (row_bytes(l, i), row_bytes(r, i)) else {
                    continue;
                };
                match cmp {
                    CmpOp::Eq => a == b,
                    CmpOp::Ne => a != b,
                    _ => cmp.matches(a.cmp(b)),
                }
            }),
        }
    } else if let (ColumnData::FlatBool(a), ColumnData::FlatBool(b)) = (&l.data, &r.data) {
        fill!(|i| cmp.matches((a[i] != 0).cmp(&(b[i] != 0))));
    } else {
        match dialect {
            EvalDialect::Jq2vl => {
                let key = SortKey::asc(0);
                for (i, slot) in out.iter_mut().enumerate() {
                    if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
                        ctx.policy.record(i, code)?;
                        mark_null(&mut ctx.val_bm, len, i);
                        continue;
                    }
                    let ord = if let (Some(lv), Some(rv)) = (ld.row_view(i), rd.row_view(i)) {
                        cmp_value_views(lv, rv, &key, CmpMode::JqTotalOrder)
                    } else {
                        let (la, rb) = (l.slice_row_typed_scalar(i), r.slice_row_typed_scalar(i));
                        cmp_scalars(&la, &rb, &key, CmpMode::JqTotalOrder)
                    };
                    *slot = u8::from(cmp.matches(ord));
                }
                return Ok(bool_col(out, ctx.val_bm));
            }
            EvalDialect::Sq
                if matches!(cmp, CmpOp::Eq | CmpOp::Ne)
                    || matches!(l.logical_type, LogicalType::Null)
                    || matches!(r.logical_type, LogicalType::Null) =>
            {
                if cmp == CmpOp::Ne {
                    out.fill(1);
                }
            }
            _ => {
                ctx.policy.record_all(len, EvalErrorCode::TypeMismatch)?;
                return Ok(bool_col(
                    out,
                    (len > 0).then(|| ValidityBitmap::all_null(len)),
                ));
            }
        }
    }

    if dialect != EvalDialect::Sql3vl {
        for (i, slot) in out.iter_mut().enumerate() {
            if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
                ctx.policy.record(i, code)?;
                *slot = 0;
                mark_null(&mut ctx.val_bm, len, i);
                continue;
            }
            let (ls, rs) = (col_row_kind(l, i), col_row_kind(r, i));
            if ls != RowKind::Valid || rs != RowKind::Valid {
                ctx.eval_non_valid(slot, i, ls, rs)?;
            }
        }
    }
    Ok(bool_col(out, ctx.val_bm))
}
