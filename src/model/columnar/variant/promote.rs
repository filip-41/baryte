//! Typed-to-VARIANT encoding and cross-batch schema-drift promotion ([`merge_and_promote`]).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use super::super::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys,
    LogicalType, ScalarValue, StringView, ValidityBitmap,
};
use super::column::flush_pack_buf;
use super::{
    F64_EXACT_INT_LIMIT, MAX_VARIANT_DEPTH, NumericDriftMode, VARIANT_EMPTY_METADATA,
    VariantColumn, VariantMeta, VariantMetadata, VariantRef, VariantSubtreeEncoder,
    decode_variant_framed, pack_variant_view, variant_enc,
};

/// Zero-allocation scalar payload passed into [`write_variant_scalar_inline`].
#[derive(Clone, Copy)]
pub(crate) enum VariantScalar {
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(StringView),
}

fn encode_col_row_bytes(col: &ColumnVector<'_>, row: usize, out: &mut Vec<u8>) {
    out.clear();
    append_col_row_bytes(col, row, out);
}

fn append_col_row_bytes(col: &ColumnVector<'_>, row: usize, out: &mut Vec<u8>) {
    if !col.is_valid(row) {
        variant_enc::encode_null(out);
        return;
    }
    match &col.data {
        ColumnData::FlatBool(v) => variant_enc::encode_bool(out, v[row] != 0),
        ColumnData::FlatI32(v) => match col.logical_type {
            LogicalType::Date32 => variant_enc::encode_date32(out, v[row]),
            LogicalType::Decimal { precision, scale } => {
                variant_enc::encode_decimal(out, i128::from(v[row]), precision, scale);
            }
            _ => variant_enc::encode_i32(out, v[row]),
        },
        ColumnData::FlatI64(v) => match col.logical_type {
            LogicalType::Timestamp64 { unit, tz_id } => {
                if !variant_enc::encode_timestamp64(out, v[row], tz_id, unit) {
                    variant_enc::encode_null(out);
                }
            }
            LogicalType::Decimal { precision, scale } => {
                variant_enc::encode_decimal(out, i128::from(v[row]), precision, scale);
            }
            _ => variant_enc::encode_i64(out, v[row]),
        },
        ColumnData::FlatU64(v) => match i64::try_from(v[row]) {
            Ok(n) => variant_enc::encode_i64(out, n),
            Err(_) => variant_enc::encode_decimal16(out, i128::from(v[row]), 0),
        },
        ColumnData::FlatI128(v) => match col.logical_type {
            LogicalType::Decimal { precision, scale } => {
                variant_enc::encode_decimal(out, v[row], precision, scale);
            }
            _ => variant_enc::encode_decimal16(out, v[row], 0),
        },
        ColumnData::FlatF64(v) => variant_enc::encode_f64(out, v[row]),
        ColumnData::StringView { views, buffers } => {
            let bytes = views[row].as_bytes(buffers.as_slice());
            if matches!(col.logical_type, LogicalType::Binary) {
                variant_enc::encode_binary(out, bytes);
            } else {
                variant_enc::encode_str(out, bytes);
            }
        }
        ColumnData::Dictionary { keys, values } => {
            append_col_row_bytes(values, keys.get(row), out);
        }
        ColumnData::Constant { value, .. } => variant_enc::encode_scalar(out, value),
        ColumnData::Variant(v) => match v.raw_value(row) {
            [] => variant_enc::encode_null(out),
            raw => out.extend_from_slice(raw),
        },
        ColumnData::List { .. } | ColumnData::Struct { .. } => {
            variant_enc::encode_scalar(out, &col.slice_row_typed_scalar(row));
        }
    }
}

fn encode_variant_raw_into(enc: &mut VariantSubtreeEncoder, meta: &[u8], raw: &[u8], depth: usize) {
    if depth >= MAX_VARIANT_DEPTH {
        enc.mark_failed();
        return;
    }
    match VariantRef::decode(meta, raw) {
        Some(VariantRef::Array(arr)) => {
            if !enc.open_container(false) {
                return;
            }
            for i in 0..arr.len() {
                match arr.get_raw(i) {
                    Some(elem) => encode_variant_raw_into(enc, meta, elem, depth + 1),
                    None => enc.push_scalar_with(variant_enc::encode_null),
                }
            }
            enc.close_container();
        }
        Some(VariantRef::Object(obj)) => {
            if !enc.open_container(true) {
                return;
            }
            let parsed_meta = VariantMetadata::parse(meta);
            for i in 0..obj.len() {
                if let (Some(pm), Some((fid, vraw))) = (parsed_meta, obj.get_raw_at(i))
                    && let Some(k) = pm.get_key(fid)
                {
                    enc.push_key(k);
                    encode_variant_raw_into(enc, meta, vraw, depth + 1);
                }
            }
            enc.close_container();
        }
        Some(_) => enc.push_scalar_with(|o| o.extend_from_slice(raw)),
        None => enc.push_scalar_with(variant_enc::encode_null),
    }
}

fn encode_scalar_into(enc: &mut VariantSubtreeEncoder, val: &ScalarValue, depth: usize) {
    if depth >= MAX_VARIANT_DEPTH {
        enc.mark_failed();
        return;
    }
    match val {
        ScalarValue::Variant(b) => match decode_variant_framed(b) {
            Some((meta, raw)) => encode_variant_raw_into(enc, meta, raw, depth),
            None => enc.push_scalar_with(variant_enc::encode_null),
        },
        ScalarValue::List(items) => {
            if !enc.open_container(false) {
                return;
            }
            for it in items {
                encode_scalar_into(enc, it, depth + 1);
            }
            enc.close_container();
        }
        ScalarValue::Struct(fields) => {
            if !enc.open_container(true) {
                return;
            }
            for (name, v) in fields {
                enc.push_key(name.as_bytes());
                encode_scalar_into(enc, v, depth + 1);
            }
            enc.close_container();
        }
        _ => enc.push_scalar_with(|o| variant_enc::encode_scalar(o, val)),
    }
}

fn encode_col_row_into(
    enc: &mut VariantSubtreeEncoder,
    col: &ColumnVector<'_>,
    row: usize,
    depth: usize,
) {
    if depth >= MAX_VARIANT_DEPTH {
        enc.mark_failed();
        return;
    }
    if !col.is_valid(row) {
        enc.push_scalar_with(variant_enc::encode_null);
        return;
    }
    match &col.data {
        ColumnData::Struct { fields, .. } => {
            if !enc.open_container(true) {
                return;
            }
            for (name, fcol) in fields {
                enc.push_key(name.as_bytes());
                encode_col_row_into(enc, fcol, row, depth + 1);
            }
            enc.close_container();
        }
        ColumnData::List { offsets, values } => {
            if !enc.open_container(false) {
                return;
            }
            for idx in offsets[row] as usize..offsets[row + 1] as usize {
                encode_col_row_into(enc, values, idx, depth + 1);
            }
            enc.close_container();
        }
        ColumnData::Variant(v) => {
            encode_variant_raw_into(enc, v.metadata.meta_for_row(row), v.raw_value(row), depth);
        }
        ColumnData::Dictionary { keys, values } => {
            encode_col_row_into(enc, values, keys.get(row), depth);
        }
        ColumnData::Constant { value, .. } => encode_scalar_into(enc, value, depth),
        _ => enc.push_scalar_with(|o| append_col_row_bytes(col, row, o)),
    }
}

fn scalar_uses_subtree_encoder(val: &ScalarValue) -> bool {
    match val {
        ScalarValue::Struct(_) | ScalarValue::Variant(_) => true,
        ScalarValue::List(items) => items.iter().any(scalar_uses_subtree_encoder),
        _ => false,
    }
}

fn col_uses_subtree_encoder(col: &ColumnVector<'_>) -> bool {
    match &col.data {
        ColumnData::Struct { .. } | ColumnData::List { .. } => true,
        ColumnData::Dictionary { values, .. } => col_uses_subtree_encoder(values),
        ColumnData::Constant { value, .. } => scalar_uses_subtree_encoder(value),
        _ => false,
    }
}

#[inline]
fn push_packed_variant<'src>(
    vc: &mut VariantColumn<'src>,
    row: usize,
    meta: Option<&[u8]>,
    raw: &[u8],
    pack: &mut Vec<u8>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) {
    if let Some(m) = meta {
        vc.metadata.push_row_meta(row, m);
    }
    let sv = pack_variant_view(raw, pack, &mut vc.buffers, budget)
        .or_else(|| {
            budget
                .is_some()
                .then(|| pack_variant_view(raw, pack, &mut vc.buffers, None))
                .flatten()
        })
        .unwrap_or_else(VariantColumn::null_view);
    vc.values.push(sv);
}

fn encode_col_to_variant<'src>(
    col: &ColumnVector<'src>,
    skip_row: Option<usize>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> VariantColumn<'src> {
    let n = col.len();
    let mut vc = VariantColumn::with_capacity(n);
    let (mut pack, mut scratch) = (Vec::new(), Vec::with_capacity(32));
    if col_uses_subtree_encoder(col) {
        let (mut enc, mut meta_scratch) = (VariantSubtreeEncoder::new(), Vec::new());
        for r in 0..n {
            if skip_row == Some(r) || !col.is_valid(r) {
                vc.push_null_row();
                continue;
            }
            enc.reset(false);
            encode_col_row_into(&mut enc, col, r, 0);
            if enc.finish_into(&mut meta_scratch, &mut scratch) {
                push_packed_variant(&mut vc, r, Some(&meta_scratch), &scratch, &mut pack, budget);
            } else {
                vc.push_null_row();
            }
        }
    } else {
        for r in 0..n {
            if skip_row == Some(r) || !col.is_valid(r) {
                vc.push_null_row();
                continue;
            }
            encode_col_row_bytes(col, r, &mut scratch);
            push_packed_variant(&mut vc, r, None, &scratch, &mut pack, budget);
        }
    }
    if !flush_pack_buf(&mut pack, &mut vc.buffers, budget) {
        flush_pack_buf(&mut pack, &mut vc.buffers, None);
    }
    vc
}

/// Encodes a slice of owned [`ScalarValue`]s into an owned [`VariantColumn<'static>`],
/// preserving raw `ScalarValue::Variant` metadata+payload bytes and nested `List`/`Struct`/
/// `Date32`/`Timestamp64`/`Decimal128` values.
#[allow(dead_code)]
pub(crate) fn variant_column_from_scalars(scalars: &[ScalarValue]) -> VariantColumn<'static> {
    let mut vc = VariantColumn::with_capacity(scalars.len());
    let (mut pack, mut scratch, mut meta_scratch) =
        (Vec::new(), Vec::with_capacity(32), Vec::new());
    let mut enc: Option<VariantSubtreeEncoder> = None;
    for (r, s) in scalars.iter().enumerate() {
        match s {
            ScalarValue::Null | ScalarValue::Absent => vc.push_null_row(),
            ScalarValue::Variant(framed) => match decode_variant_framed(framed) {
                Some((meta, raw)) => {
                    push_packed_variant(&mut vc, r, Some(meta), raw, &mut pack, None)
                }
                None => vc.push_null_row(),
            },
            other if scalar_uses_subtree_encoder(other) => {
                let e = enc.get_or_insert_with(VariantSubtreeEncoder::new);
                e.reset(false);
                encode_scalar_into(e, other, 0);
                if e.finish_into(&mut meta_scratch, &mut scratch) {
                    push_packed_variant(&mut vc, r, Some(&meta_scratch), &scratch, &mut pack, None);
                } else {
                    vc.push_null_row();
                }
            }
            other => {
                scratch.clear();
                variant_enc::encode_scalar(&mut scratch, other);
                push_packed_variant(
                    &mut vc,
                    r,
                    Some(&VARIANT_EMPTY_METADATA),
                    &scratch,
                    &mut pack,
                    None,
                );
            }
        }
    }
    flush_pack_buf(&mut pack, &mut vc.buffers, None);
    vc
}

/// Promotes a flat column to a Parquet VARIANT v1 [`ColumnData::Variant`] column owning its own
/// backing buffers, skipping `skip_row`.
pub(crate) fn promote_flat_to_variant(col: &mut ColumnVector<'_>, skip_row: usize) {
    if matches!(col.data, ColumnData::Variant(_)) {
        return;
    }
    let (validity, absent) = (col.validity().cloned(), col.absent().cloned().map(Box::new));
    let vc = encode_col_to_variant(col, Some(skip_row), None);
    *col = ColumnVector::with_validity_and_absent(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(vc)),
        validity,
        absent,
    );
}

/// Attempts to encode `val` directly into an inline `<= 12 B` [`StringView`] for `vc.values[row]`.
#[inline]
pub(crate) fn write_variant_scalar_inline(
    vc: &mut VariantColumn<'_>,
    row: usize,
    val: VariantScalar,
) -> bool {
    let mut tmp = Vec::with_capacity(16);
    match val {
        VariantScalar::Bool(b) => variant_enc::encode_bool(&mut tmp, b),
        VariantScalar::I64(n) => variant_enc::encode_i64(&mut tmp, n),
        VariantScalar::F64(f) => variant_enc::encode_f64(&mut tmp, f),
        VariantScalar::Str(sv) => {
            let Some(bytes) = sv.inline_bytes() else {
                return false;
            };
            if bytes.len() > 11 {
                return false;
            }
            variant_enc::encode_str(&mut tmp, bytes);
        }
    }
    if let Some(inline) = StringView::try_new_inline(&tmp) {
        vc.values[row] = inline;
        true
    } else {
        false
    }
}

fn has_i64_gt_2p53(vals: &[i64], col: &ColumnVector<'_>) -> bool {
    if col.is_fast_all_valid() {
        vals.iter().any(|&v| v.unsigned_abs() > F64_EXACT_INT_LIMIT)
    } else {
        vals.iter()
            .enumerate()
            .any(|(i, &v)| col.is_valid(i) && v.unsigned_abs() > F64_EXACT_INT_LIMIT)
    }
}

fn concat_bitmap(
    a: Option<&ValidityBitmap>,
    a_len: usize,
    b: Option<&ValidityBitmap>,
    b_len: usize,
    default_bit: bool,
) -> Option<ValidityBitmap> {
    if a.is_none() && b.is_none() {
        return None;
    }
    let mut bm = ValidityBitmap::with_capacity(a_len + b_len);
    for (side, len) in [(a, a_len), (b, b_len)] {
        match side {
            None => {
                for _ in 0..len {
                    bm.push(default_bit);
                }
            }
            Some(v) => {
                for i in 0..len {
                    bm.push(if default_bit {
                        v.is_valid(i)
                    } else {
                        i < v.len() && v.is_valid(i)
                    });
                }
            }
        }
    }
    let keep = if default_bit {
        !bm.all_are_valid()
    } else {
        bm.count_valid() > 0
    };
    keep.then_some(bm)
}

fn can_append_same_type(dst: &ColumnVector<'_>, src: &ColumnVector<'_>) -> bool {
    let compatible = dst.logical_type == src.logical_type
        || matches!(
            (&dst.logical_type, &src.logical_type),
            (
                LogicalType::Dict { value_type: a, .. },
                LogicalType::Dict { value_type: b, .. }
            ) if a == b
        );
    if !compatible {
        return false;
    }
    match (&dst.data, &src.data) {
        (ColumnData::FlatI32(_), ColumnData::FlatI32(_))
        | (ColumnData::FlatI64(_), ColumnData::FlatI64(_))
        | (ColumnData::FlatU64(_), ColumnData::FlatU64(_))
        | (ColumnData::FlatI128(_), ColumnData::FlatI128(_))
        | (ColumnData::FlatF64(_), ColumnData::FlatF64(_))
        | (ColumnData::FlatBool(_), ColumnData::FlatBool(_))
        | (ColumnData::StringView { .. }, ColumnData::StringView { .. })
        | (ColumnData::Variant(_), ColumnData::Variant(_)) => true,
        (ColumnData::Dictionary { values: dv, .. }, ColumnData::Dictionary { values: sv, .. }) => {
            Arc::ptr_eq(dv, sv)
        }
        (ColumnData::Constant { value: dv, .. }, ColumnData::Constant { value: sv, .. }) => {
            dv == sv
        }
        (ColumnData::Struct { fields: df, .. }, ColumnData::Struct { fields: sf, .. }) => {
            df.len() == sf.len()
                && df
                    .iter()
                    .zip(sf)
                    .all(|((a, d), (b, s))| a == b && can_append_same_type(d, s))
        }
        (
            ColumnData::List {
                offsets: doff,
                values: dv,
            },
            ColumnData::List {
                offsets: soff,
                values: sv,
            },
        ) => {
            doff.last()
                .copied()
                .unwrap_or(0)
                .checked_add(soff.last().copied().unwrap_or(0))
                .is_some()
                && can_append_same_type(dv, sv)
        }
        _ => false,
    }
}

fn append_same_type_unchecked<'src>(dst: &mut ColumnVector<'src>, src: &ColumnVector<'src>) {
    let (dst_len, src_len) = (dst.len(), src.len());
    macro_rules! ext {
        ($($v:ident),+) => {
            match (&mut dst.data, &src.data) {
                $((ColumnData::$v(d), ColumnData::$v(s)) => d.extend_from_slice(s),)+
                (
                    ColumnData::StringView { views: dv, buffers: db },
                    ColumnData::StringView { views: sv, buffers: sb },
                ) => StringView::append_shifted_views(dv, db, sv, sb),
                (
                    ColumnData::Dictionary { keys: dk, .. },
                    ColumnData::Dictionary { keys: sk, .. },
                ) => {
                    dk.extend_from(sk);
                    if let LogicalType::Dict { key_bits, .. } = &mut dst.logical_type {
                        *key_bits = dk.key_bits();
                    }
                }
                (ColumnData::Constant { len: dl, .. }, ColumnData::Constant { len: sl, .. }) => {
                    *dl += *sl;
                }
                (ColumnData::Variant(dv), ColumnData::Variant(sv)) => dv.append(sv),
                (
                    ColumnData::Struct { fields: df, len: dl },
                    ColumnData::Struct { fields: sf, len: sl },
                ) => {
                    for ((_, d), (_, s)) in df.iter_mut().zip(sf) {
                        append_same_type_unchecked(d, s);
                    }
                    *dl += *sl;
                }
                (
                    ColumnData::List { offsets: doff, values: dv },
                    ColumnData::List { offsets: soff, values: sv },
                ) => {
                    append_same_type_unchecked(dv, sv);
                    let base = *doff.last().unwrap_or(&0);
                    doff.extend(soff.iter().skip(1).map(|&o| base + o));
                }
                _ => unreachable!("verified by can_append_same_type"),
            }
        };
    }
    ext!(FlatI32, FlatI64, FlatU64, FlatI128, FlatF64, FlatBool);
    let val = concat_bitmap(dst.validity(), dst_len, src.validity(), src_len, true);
    let abs = concat_bitmap(dst.absent(), dst_len, src.absent(), src_len, false).map(Box::new);
    dst.set_validity_and_absent(val, abs);
}

pub(super) fn try_append_same_type<'src>(
    dst: &mut ColumnVector<'src>,
    src: &ColumnVector<'src>,
) -> bool {
    if !can_append_same_type(dst, src) {
        return false;
    }
    append_same_type_unchecked(dst, src);
    true
}

/// Appends `src` into `dst` in-place when types match, or promotes via [`merge_and_promote`].
#[allow(dead_code)]
pub(crate) fn append_or_promote<'src>(
    dst: &mut ColumnVector<'src>,
    src: &ColumnVector<'src>,
    mode: NumericDriftMode,
    budget: Option<&Arc<dyn BudgetAccount>>,
) {
    if !try_append_same_type(dst, src) {
        let left = core::mem::replace(dst, ColumnVector::new_empty(LogicalType::Null, 0));
        *dst = merge_and_promote_into(&left, src, mode, budget);
    }
}

/// Merges two [`ColumnVector`]s across potential schema drift, preserving per-column buffer
/// ownership and zero-rewrite [`VariantMeta`] transitions.
#[must_use]
pub fn merge_and_promote<'src>(
    a: &ColumnVector<'src>,
    b: &ColumnVector<'src>,
    mode: NumericDriftMode,
) -> ColumnVector<'src> {
    merge_and_promote_into(a, b, mode, None)
}

fn effective_validity(col: &ColumnVector<'_>) -> Option<ValidityBitmap> {
    if matches!(
        col.data,
        ColumnData::Constant {
            value: ScalarValue::Null | ScalarValue::Absent,
            ..
        }
    ) {
        return (!col.is_empty()).then(|| ValidityBitmap::all_null(col.len()));
    }
    col.validity().cloned()
}

fn effective_absent(col: &ColumnVector<'_>) -> Option<ValidityBitmap> {
    if matches!(
        col.data,
        ColumnData::Constant {
            value: ScalarValue::Absent,
            ..
        }
    ) {
        return (!col.is_empty()).then(|| ValidityBitmap::all_valid(col.len()));
    }
    col.absent().cloned()
}

#[inline]
fn pack_repeated_view<'src>(
    bytes: &[u8],
    len: usize,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> (Vec<StringView>, BufferBackingList<'src>) {
    let mut buffers = BufferBackingList::Empty;
    let sv = StringView::try_new_inline(bytes).unwrap_or_else(|| {
        let bk = BufferBacking::from_vec_with_budget(bytes.to_vec(), budget)
            .unwrap_or_else(|| BufferBacking::from_vec(bytes.to_vec()));
        let idx = buffers.push(bk);
        StringView::new_outline(bytes, idx, 0)
    });
    (vec![sv; len], buffers)
}

fn materialize_const_into_flat<'src>(
    ty: &LogicalType,
    val: &ScalarValue,
    len: usize,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Option<ColumnData<'src>> {
    let pack_bytes = |b: &[u8]| {
        let (views, buffers) = pack_repeated_view(b, len, budget);
        ColumnData::StringView { views, buffers }
    };
    match (ty, val) {
        (LogicalType::Bool, ScalarValue::Bool(b)) => {
            Some(ColumnData::FlatBool(vec![u8::from(*b); len]))
        }
        (LogicalType::Int32, ScalarValue::Int32(v))
        | (LogicalType::Date32, ScalarValue::Date32(v)) => Some(ColumnData::FlatI32(vec![*v; len])),
        (LogicalType::Int64, ScalarValue::Int64(v)) => Some(ColumnData::FlatI64(vec![*v; len])),
        (LogicalType::UInt64, ScalarValue::UInt64(v)) => Some(ColumnData::FlatU64(vec![*v; len])),
        (
            LogicalType::Timestamp64 {
                unit: tu,
                tz_id: tz,
            },
            ScalarValue::Timestamp64 { ticks, tz_id, unit },
        ) if tu == unit && tz == tz_id => Some(ColumnData::FlatI64(vec![*ticks; len])),
        (LogicalType::Float64, ScalarValue::Float64(v)) => Some(ColumnData::FlatF64(vec![*v; len])),
        (
            LogicalType::Decimal { precision, scale },
            ScalarValue::Decimal128 {
                value, scale: s, ..
            },
        ) if scale == s => {
            if *precision <= 9 {
                i32::try_from(*value)
                    .ok()
                    .map(|v| ColumnData::FlatI32(vec![v; len]))
            } else if *precision <= 18 {
                i64::try_from(*value)
                    .ok()
                    .map(|v| ColumnData::FlatI64(vec![v; len]))
            } else {
                Some(ColumnData::FlatI128(vec![*value; len]))
            }
        }
        (LogicalType::Utf8, ScalarValue::Utf8(s)) => Some(pack_bytes(s.as_bytes())),
        (LogicalType::Binary, ScalarValue::Binary(b)) => Some(pack_bytes(b)),
        _ => None,
    }
}

pub(super) fn pad_slice<T: Copy>(src: &[T], zero: T, pad_len: usize, pad_first: bool) -> Vec<T> {
    let mut out = Vec::with_capacity(pad_len + src.len());
    if pad_first {
        out.resize(pad_len, zero);
        out.extend_from_slice(src);
    } else {
        out.extend_from_slice(src);
        out.resize(src.len() + pad_len, zero);
    }
    out
}

fn prepend_or_append_null_side<'src>(
    typed: &ColumnVector<'src>,
    null_len: usize,
    null_first: bool,
    merged_val: Option<ValidityBitmap>,
    merged_abs: Option<Box<ValidityBitmap>>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Option<ColumnVector<'src>> {
    macro_rules! pad_flat {
        ($($var:ident => $zero:expr),+ $(,)?) => {
            match &typed.data {
                $(ColumnData::$var(v) => ColumnData::$var(pad_slice(v, $zero, null_len, null_first)),)+
                ColumnData::StringView { views, buffers } => ColumnData::StringView {
                    views: pad_slice(views, StringView::EMPTY, null_len, null_first),
                    buffers: buffers.clone(),
                },
                ColumnData::Variant(vc) => {
                    let mut meta = vc.metadata.clone();
                    meta.pad_null_rows(null_len, null_first);
                    ColumnData::Variant(Box::new(VariantColumn::from_meta_parts(
                        meta,
                        pad_slice(&vc.values, VariantColumn::null_view(), null_len, null_first),
                        vc.buffers.clone(),
                    )))
                }
                ColumnData::Dictionary { keys, values } => {
                    if values.is_empty() && null_len > 0 {
                        return None;
                    }
                    ColumnData::Dictionary {
                        keys: match keys {
                            DictKeys::U16(k) => DictKeys::U16(pad_slice(k, 0, null_len, null_first)),
                            DictKeys::U32(k) => DictKeys::U32(pad_slice(k, 0, null_len, null_first)),
                        },
                        values: Arc::clone(values),
                    }
                }
                ColumnData::Constant { value, len } => {
                    let flat = materialize_const_into_flat(
                        &typed.logical_type,
                        value,
                        *len,
                        budget,
                    )?;
                    let tmp = ColumnVector::new(typed.logical_type.clone(), flat);
                    return prepend_or_append_null_side(
                        &tmp,
                        null_len,
                        null_first,
                        merged_val,
                        merged_abs,
                        budget,
                    );
                }
                ColumnData::Struct { fields, len } => {
                    let null_bm = (null_len > 0).then(|| ValidityBitmap::all_null(null_len));
                    let mut out_fields = Vec::with_capacity(fields.len());
                    for (name, fcol) in fields {
                        let (ev, ea, fl) =
                            (effective_validity(fcol), effective_absent(fcol), fcol.len());
                        let (cval, cabs) = if null_first {
                            (
                                concat_bitmap(null_bm.as_ref(), null_len, ev.as_ref(), fl, true),
                                concat_bitmap(None, null_len, ea.as_ref(), fl, false).map(Box::new),
                            )
                        } else {
                            (
                                concat_bitmap(ev.as_ref(), fl, null_bm.as_ref(), null_len, true),
                                concat_bitmap(ea.as_ref(), fl, None, null_len, false).map(Box::new),
                            )
                        };
                        let padded = if fcol.logical_type == LogicalType::Null {
                            ColumnVector::with_validity_and_absent(
                                LogicalType::Null,
                                ColumnData::Constant { value: ScalarValue::Null, len: fl + null_len },
                                cval,
                                cabs,
                            )
                        } else {
                            prepend_or_append_null_side(fcol, null_len, null_first, cval, cabs, budget)?
                        };
                        out_fields.push((name.clone(), padded));
                    }
                    ColumnData::Struct { fields: out_fields, len: *len + null_len }
                }
                ColumnData::List { offsets, values } => {
                    let mut new_offsets = Vec::with_capacity(
                        offsets.len() + null_len + usize::from(offsets.is_empty()),
                    );
                    if offsets.is_empty() {
                        new_offsets.resize(null_len + 1, 0);
                    } else if null_first {
                        new_offsets.resize(null_len, 0);
                        new_offsets.extend_from_slice(offsets);
                    } else {
                        let end = *offsets.last().unwrap_or(&0);
                        new_offsets.extend_from_slice(offsets);
                        new_offsets.resize(offsets.len() + null_len, end);
                    }
                    ColumnData::List {
                        offsets: new_offsets,
                        values: values.clone(),
                    }
                }
            }
        };
    }
    let data = pad_flat!(
        FlatI32 => 0,
        FlatI64 => 0,
        FlatU64 => 0,
        FlatI128 => 0,
        FlatF64 => 0.0,
        FlatBool => 0,
    );
    Some(ColumnVector::with_validity_and_absent(
        typed.logical_type.clone(),
        data,
        merged_val,
        merged_abs,
    ))
}

fn col_to_variant_column<'src>(
    col: &ColumnVector<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> VariantColumn<'src> {
    if let ColumnData::Variant(vc) = &col.data {
        return (**vc).clone();
    }
    let n = col.len();
    if let ColumnData::Dictionary { keys, values } = &col.data
        && let ColumnData::Variant(inner_vc) = &values.data
    {
        let mut out_vals = Vec::with_capacity(n);
        let meta = match &inner_vc.metadata {
            VariantMeta::Shared(arc) => VariantMeta::Shared(Arc::clone(arc)),
            VariantMeta::PerRow { views, buffers } => {
                let mapped = (0..n)
                    .map(|r| {
                        if col.is_valid(r) {
                            views[keys.get(r)]
                        } else {
                            StringView::new_inline(&VARIANT_EMPTY_METADATA)
                        }
                    })
                    .collect();
                VariantMeta::PerRow {
                    views: mapped,
                    buffers: buffers.clone(),
                }
            }
        };
        for r in 0..n {
            out_vals.push(if col.is_valid(r) {
                inner_vc.values[keys.get(r)]
            } else {
                VariantColumn::null_view()
            });
        }
        return VariantColumn::from_meta_parts(meta, out_vals, inner_vc.buffers.clone());
    }
    let pack_const = |meta: Vec<u8>, raw: &[u8], len: usize| {
        let (views, buffers) = pack_repeated_view(raw, len, budget);
        VariantColumn::from_parts(meta, views, buffers)
    };
    if let ColumnData::Constant {
        value: ScalarValue::Variant(framed),
        len,
    } = &col.data
        && let Some((meta, raw)) = decode_variant_framed(framed)
    {
        return pack_const(meta.to_vec(), raw, *len);
    }
    if let ColumnData::Constant { value, len } = &col.data
        && scalar_uses_subtree_encoder(value)
    {
        let mut enc = VariantSubtreeEncoder::new();
        let (mut meta, mut raw) = (Vec::new(), Vec::new());
        encode_scalar_into(&mut enc, value, 0);
        if enc.finish_into(&mut meta, &mut raw) {
            return pack_const(meta, &raw, *len);
        }
        return VariantColumn::from_parts(
            VARIANT_EMPTY_METADATA.to_vec(),
            vec![VariantColumn::null_view(); *len],
            BufferBackingList::Empty,
        );
    }
    encode_col_to_variant(col, None, budget)
}

fn merge_and_promote_into<'src>(
    a: &ColumnVector<'src>,
    b: &ColumnVector<'src>,
    mode: NumericDriftMode,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> ColumnVector<'src> {
    let mut fast = a.clone();
    if try_append_same_type(&mut fast, b) {
        return fast;
    }
    let total = a.len() + b.len();
    let (eff_a_val, eff_b_val) = (effective_validity(a), effective_validity(b));
    let (eff_a_abs, eff_b_abs) = (effective_absent(a), effective_absent(b));
    let merged_val = concat_bitmap(
        eff_a_val.as_ref(),
        a.len(),
        eff_b_val.as_ref(),
        b.len(),
        true,
    );
    let merged_abs = concat_bitmap(
        eff_a_abs.as_ref(),
        a.len(),
        eff_b_abs.as_ref(),
        b.len(),
        false,
    )
    .map(Box::new);

    if a.logical_type == LogicalType::Null && b.logical_type == LogicalType::Null {
        return ColumnVector::with_validity_and_absent(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: total,
            },
            merged_val,
            merged_abs,
        );
    }

    for (null_side, typed_side, null_first) in [(a, b, true), (b, a, false)] {
        if null_side.logical_type == LogicalType::Null
            && let Some(res) = prepend_or_append_null_side(
                typed_side,
                null_side.len(),
                null_first,
                merged_val.clone(),
                merged_abs.clone(),
                budget,
            )
        {
            return res;
        }
    }

    if a.logical_type == b.logical_type
        && (matches!(a.data, ColumnData::Constant { .. })
            || matches!(b.data, ColumnData::Constant { .. }))
    {
        let mat_side = |col: &ColumnVector<'src>,
                        val: &Option<ValidityBitmap>,
                        abs: &Option<ValidityBitmap>| match &col.data {
            ColumnData::Constant { value, len } => {
                materialize_const_into_flat(&col.logical_type, value, *len, budget).map(|d| {
                    ColumnVector::with_validity_and_absent(
                        col.logical_type.clone(),
                        d,
                        val.clone(),
                        abs.clone().map(Box::new),
                    )
                })
            }
            _ => Some(col.clone()),
        };
        if let (Some(mut fa), Some(fb)) = (
            mat_side(a, &eff_a_val, &eff_a_abs),
            mat_side(b, &eff_b_val, &eff_b_abs),
        ) && try_append_same_type(&mut fa, &fb)
        {
            return fa;
        }
    }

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
        let vals = merge_and_promote_into(va, vb, mode, budget);
        let base = va.len() as u32;
        let combined_u32: Vec<u32> = (0..ka.len())
            .map(|i| ka.get(i) as u32)
            .chain((0..kb.len()).map(|i| kb.get(i) as u32 + base))
            .collect();
        let dkeys = DictKeys::from_u32_vec(combined_u32, vals.len());
        let lt = LogicalType::Dict {
            key_bits: dkeys.key_bits(),
            value_type: Box::new(vals.logical_type.clone()),
        };
        return ColumnVector::with_validity_and_absent(
            lt,
            ColumnData::Dictionary {
                keys: dkeys,
                values: Arc::new(vals),
            },
            merged_val,
            merged_abs,
        );
    }

    if mode == NumericDriftMode::Sql3vl {
        let widen = match (&a.data, &b.data) {
            (ColumnData::FlatI64(vi), ColumnData::FlatF64(vf))
                if a.logical_type == LogicalType::Int64 && !has_i64_gt_2p53(vi, a) =>
            {
                Some(
                    vi.iter()
                        .map(|&x| x as f64)
                        .chain(vf.iter().copied())
                        .collect(),
                )
            }
            (ColumnData::FlatF64(vf), ColumnData::FlatI64(vi))
                if b.logical_type == LogicalType::Int64 && !has_i64_gt_2p53(vi, b) =>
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
            return ColumnVector::with_validity_and_absent(
                LogicalType::Float64,
                ColumnData::FlatF64(out),
                merged_val,
                merged_abs,
            );
        }
    }

    let (mut vc_a, vc_b) = (
        col_to_variant_column(a, budget),
        col_to_variant_column(b, budget),
    );
    vc_a.append(&vc_b);
    ColumnVector::with_validity_and_absent(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(vc_a)),
        merged_val,
        merged_abs,
    )
}
