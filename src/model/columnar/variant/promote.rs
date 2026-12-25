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

macro_rules! for_flat_data {
    (pair $a:expr, $b:expr, |$d:ident, $s:ident| $body:expr, { $($rest:tt)* }) => {
        match ($a, $b) {
            (ColumnData::FlatI32($d), ColumnData::FlatI32($s)) => $body,
            (ColumnData::FlatI64($d), ColumnData::FlatI64($s)) => $body,
            (ColumnData::FlatU64($d), ColumnData::FlatU64($s)) => $body,
            (ColumnData::FlatI128($d), ColumnData::FlatI128($s)) => $body,
            (ColumnData::FlatF64($d), ColumnData::FlatF64($s)) => $body,
            (ColumnData::FlatBool($d), ColumnData::FlatBool($s)) => $body,
            $($rest)*
        }
    };
    (pad $data:expr, $pad_len:expr, $pad_first:expr, { $($rest:tt)* }) => {
        match $data {
            ColumnData::FlatI32(v) => ColumnData::FlatI32(pad_slice(v, 0, $pad_len, $pad_first)),
            ColumnData::FlatI64(v) => ColumnData::FlatI64(pad_slice(v, 0, $pad_len, $pad_first)),
            ColumnData::FlatU64(v) => ColumnData::FlatU64(pad_slice(v, 0, $pad_len, $pad_first)),
            ColumnData::FlatI128(v) => ColumnData::FlatI128(pad_slice(v, 0, $pad_len, $pad_first)),
            ColumnData::FlatF64(v) => ColumnData::FlatF64(pad_slice(v, 0.0, $pad_len, $pad_first)),
            ColumnData::FlatBool(v) => ColumnData::FlatBool(pad_slice(v, 0, $pad_len, $pad_first)),
            $($rest)*
        }
    };
}

macro_rules! enc_container {
    ($enc:expr, $is_obj:expr, $body:block) => {
        if $enc.open_container($is_obj) {
            $body
            $enc.close_container();
        }
    };
}

fn append_col_row_bytes(col: &ColumnVector<'_>, row: usize, out: &mut Vec<u8>) {
    if !col.is_valid(row) {
        variant_enc::encode_null(out);
        return;
    }
    if let LogicalType::Decimal { precision, scale } = col.logical_type {
        let dec = match &col.data {
            ColumnData::FlatI32(v) => Some(i128::from(v[row])),
            ColumnData::FlatI64(v) => Some(i128::from(v[row])),
            ColumnData::FlatI128(v) => Some(v[row]),
            _ => None,
        };
        if let Some(d) = dec {
            variant_enc::encode_decimal(out, d, precision, scale);
            return;
        }
    }
    match &col.data {
        ColumnData::FlatBool(v) => variant_enc::encode_bool(out, v[row] != 0),
        ColumnData::FlatI32(v) => match col.logical_type {
            LogicalType::Date32 => variant_enc::encode_date32(out, v[row]),
            _ => variant_enc::encode_i32(out, v[row]),
        },
        ColumnData::FlatI64(v) => match col.logical_type {
            LogicalType::Timestamp64 { unit, tz_id } => {
                if !variant_enc::encode_timestamp64(out, v[row], tz_id, unit) {
                    variant_enc::encode_null(out);
                }
            }
            _ => variant_enc::encode_i64(out, v[row]),
        },
        ColumnData::FlatU64(v) => match i64::try_from(v[row]) {
            Ok(n) => variant_enc::encode_i64(out, n),
            Err(_) => variant_enc::encode_decimal16(out, i128::from(v[row]), 0),
        },
        ColumnData::FlatI128(v) => variant_enc::encode_decimal16(out, v[row], 0),
        ColumnData::FlatF64(v) => variant_enc::encode_f64(out, v[row]),
        ColumnData::StringView { views, buffers } => {
            let bytes = views[row].as_bytes(buffers.as_slice());
            if matches!(col.logical_type, LogicalType::Binary) {
                variant_enc::encode_binary(out, bytes);
            } else {
                variant_enc::encode_str(out, bytes);
            }
        }
        ColumnData::Dictionary { keys, values } => append_col_row_bytes(values, keys.get(row), out),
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
        Some(VariantRef::Array(arr)) => enc_container!(enc, false, {
            for i in 0..arr.len() {
                match arr.get_raw(i) {
                    Some(elem) => encode_variant_raw_into(enc, meta, elem, depth + 1),
                    None => enc.push_scalar_with(variant_enc::encode_null),
                }
            }
        }),
        Some(VariantRef::Object(obj)) => enc_container!(enc, true, {
            let parsed_meta = VariantMetadata::parse(meta);
            for i in 0..obj.len() {
                if let (Some(pm), Some((fid, vraw))) = (parsed_meta, obj.get_raw_at(i))
                    && let Some(k) = pm.get_key(fid)
                {
                    enc.push_key(k);
                    encode_variant_raw_into(enc, meta, vraw, depth + 1);
                }
            }
        }),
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
        ScalarValue::List(items) => enc_container!(enc, false, {
            for it in items {
                encode_scalar_into(enc, it, depth + 1);
            }
        }),
        ScalarValue::Struct(fields) => enc_container!(enc, true, {
            for (name, v) in fields {
                enc.push_key(name.as_bytes());
                encode_scalar_into(enc, v, depth + 1);
            }
        }),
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
        ColumnData::Struct { fields, .. } => enc_container!(enc, true, {
            for (name, fcol) in fields {
                enc.push_key(name.as_bytes());
                encode_col_row_into(enc, fcol, row, depth + 1);
            }
        }),
        ColumnData::List { offsets, values } => enc_container!(enc, false, {
            for idx in offsets[row] as usize..offsets[row + 1] as usize {
                encode_col_row_into(enc, values, idx, depth + 1);
            }
        }),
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

struct VariantPacker<'a, 'src> {
    vc: VariantColumn<'src>,
    pack: Vec<u8>,
    scratch: Vec<u8>,
    meta_scratch: Vec<u8>,
    enc: Option<VariantSubtreeEncoder>,
    budget: Option<&'a Arc<dyn BudgetAccount>>,
}

impl<'a, 'src> VariantPacker<'a, 'src> {
    fn new(cap: usize, budget: Option<&'a Arc<dyn BudgetAccount>>) -> Self {
        Self {
            vc: VariantColumn::with_capacity(cap),
            pack: Vec::new(),
            scratch: Vec::with_capacity(32),
            meta_scratch: Vec::new(),
            enc: None,
            budget,
        }
    }

    #[inline]
    fn push_raw(&mut self, row: usize, meta: Option<&[u8]>, raw: &[u8]) {
        if let Some(m) = meta {
            self.vc.metadata.push_row_meta(row, m);
        }
        let sv = pack_variant_view(raw, &mut self.pack, &mut self.vc.buffers, self.budget)
            .or_else(|| {
                self.budget
                    .is_some()
                    .then(|| pack_variant_view(raw, &mut self.pack, &mut self.vc.buffers, None))
                    .flatten()
            })
            .unwrap_or_else(VariantColumn::null_view);
        self.vc.values.push(sv);
    }

    #[inline]
    fn push_subtree(&mut self, row: usize, fill: impl FnOnce(&mut VariantSubtreeEncoder)) {
        let e = self.enc.get_or_insert_with(VariantSubtreeEncoder::new);
        e.reset(false);
        fill(e);
        if e.finish_into(&mut self.meta_scratch, &mut self.scratch) {
            let meta = core::mem::take(&mut self.meta_scratch);
            let raw = core::mem::take(&mut self.scratch);
            self.push_raw(row, Some(&meta), &raw);
            (self.meta_scratch, self.scratch) = (meta, raw);
        } else {
            self.vc.push_null_row();
        }
    }

    fn finish(mut self) -> VariantColumn<'src> {
        if !flush_pack_buf(&mut self.pack, &mut self.vc.buffers, self.budget) {
            flush_pack_buf(&mut self.pack, &mut self.vc.buffers, None);
        }
        self.vc
    }
}

fn encode_col_to_variant<'src>(
    col: &ColumnVector<'src>,
    skip_row: Option<usize>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> VariantColumn<'src> {
    let (n, use_subtree) = (col.len(), col_uses_subtree_encoder(col));
    let mut p = VariantPacker::new(n, budget);
    for r in 0..n {
        if skip_row == Some(r) || !col.is_valid(r) {
            p.vc.push_null_row();
        } else if use_subtree {
            p.push_subtree(r, |e| encode_col_row_into(e, col, r, 0));
        } else {
            let mut raw = core::mem::take(&mut p.scratch);
            raw.clear();
            append_col_row_bytes(col, r, &mut raw);
            p.push_raw(r, None, &raw);
            p.scratch = raw;
        }
    }
    p.finish()
}

/// Encodes a slice of owned [`ScalarValue`]s into an owned [`VariantColumn<'static>`],
/// preserving raw `ScalarValue::Variant` metadata+payload bytes and nested `List`/`Struct`/
/// `Date32`/`Timestamp64`/`Decimal128` values.
#[allow(dead_code)]
pub(crate) fn variant_column_from_scalars(scalars: &[ScalarValue]) -> VariantColumn<'static> {
    let mut p = VariantPacker::new(scalars.len(), None);
    for (r, s) in scalars.iter().enumerate() {
        match s {
            ScalarValue::Null | ScalarValue::Absent => p.vc.push_null_row(),
            ScalarValue::Variant(framed) => match decode_variant_framed(framed) {
                Some((meta, raw)) => p.push_raw(r, Some(meta), raw),
                None => p.vc.push_null_row(),
            },
            other if scalar_uses_subtree_encoder(other) => {
                p.push_subtree(r, |e| encode_scalar_into(e, other, 0));
            }
            other => {
                let mut raw = core::mem::take(&mut p.scratch);
                raw.clear();
                variant_enc::encode_scalar(&mut raw, other);
                p.push_raw(r, Some(&VARIANT_EMPTY_METADATA), &raw);
                p.scratch = raw;
            }
        }
    }
    p.finish()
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
            let Some(bytes) = sv.inline_bytes().filter(|b| b.len() <= 11) else {
                return false;
            };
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
    let all_valid = col.is_fast_all_valid();
    vals.iter()
        .enumerate()
        .any(|(i, &v)| (all_valid || col.is_valid(i)) && v.unsigned_abs() > F64_EXACT_INT_LIMIT)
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
        for i in 0..len {
            bm.push(match side {
                None => default_bit,
                Some(v) => (default_bit || i < v.len()) && v.is_valid(i),
            });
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
    for_flat_data!(pair &dst.data, &src.data, |_d, _s| true, {
        (ColumnData::StringView { .. }, ColumnData::StringView { .. })
        | (ColumnData::Variant(_), ColumnData::Variant(_)) => true,
        (ColumnData::Dictionary { values: dv, .. }, ColumnData::Dictionary { values: sv, .. }) => {
            Arc::ptr_eq(dv, sv)
        }
        (ColumnData::Constant { value: dv, .. }, ColumnData::Constant { value: sv, .. }) => dv == sv,
        (ColumnData::Struct { fields: df, .. }, ColumnData::Struct { fields: sf, .. }) => {
            df.len() == sf.len()
                && df
                    .iter()
                    .zip(sf)
                    .all(|((a, d), (b, s))| a == b && can_append_same_type(d, s))
        }
        (
            ColumnData::List { offsets: doff, values: dv },
            ColumnData::List { offsets: soff, values: sv },
        ) => {
            doff.last()
                .copied()
                .unwrap_or(0)
                .checked_add(soff.last().copied().unwrap_or(0))
                .is_some()
                && can_append_same_type(dv, sv)
        }
        _ => false,
    })
}

fn append_same_type_unchecked<'src>(dst: &mut ColumnVector<'src>, src: &ColumnVector<'src>) {
    let (dst_len, src_len) = (dst.len(), src.len());
    for_flat_data!(pair &mut dst.data, &src.data, |d, s| d.extend_from_slice(s), {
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
        (ColumnData::Constant { len: dl, .. }, ColumnData::Constant { len: sl, .. }) => *dl += *sl,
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
    });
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

fn effective_bitmaps(col: &ColumnVector<'_>) -> (Option<ValidityBitmap>, Option<ValidityBitmap>) {
    match &col.data {
        ColumnData::Constant {
            value: ScalarValue::Null,
            ..
        } => (
            (!col.is_empty()).then(|| ValidityBitmap::all_null(col.len())),
            col.absent().cloned(),
        ),
        ColumnData::Constant {
            value: ScalarValue::Absent,
            ..
        } => (
            (!col.is_empty()).then(|| ValidityBitmap::all_null(col.len())),
            (!col.is_empty()).then(|| ValidityBitmap::all_valid(col.len())),
        ),
        _ => (col.validity().cloned(), col.absent().cloned()),
    }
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
    let pack = |b: &[u8]| {
        let (views, buffers) = pack_repeated_view(b, len, budget);
        ColumnData::StringView { views, buffers }
    };
    Some(match (ty, val) {
        (LogicalType::Bool, ScalarValue::Bool(b)) => ColumnData::FlatBool(vec![u8::from(*b); len]),
        (LogicalType::Int32, ScalarValue::Int32(v))
        | (LogicalType::Date32, ScalarValue::Date32(v)) => ColumnData::FlatI32(vec![*v; len]),
        (LogicalType::Int64, ScalarValue::Int64(v)) => ColumnData::FlatI64(vec![*v; len]),
        (LogicalType::UInt64, ScalarValue::UInt64(v)) => ColumnData::FlatU64(vec![*v; len]),
        (
            LogicalType::Timestamp64 {
                unit: tu,
                tz_id: tz,
            },
            ScalarValue::Timestamp64 { ticks, tz_id, unit },
        ) if tu == unit && tz == tz_id => ColumnData::FlatI64(vec![*ticks; len]),
        (LogicalType::Float64, ScalarValue::Float64(v)) => ColumnData::FlatF64(vec![*v; len]),
        (
            LogicalType::Decimal { precision, scale },
            ScalarValue::Decimal128 {
                value, scale: s, ..
            },
        ) if scale == s => {
            if *precision <= 9 {
                ColumnData::FlatI32(vec![i32::try_from(*value).ok()?; len])
            } else if *precision <= 18 {
                ColumnData::FlatI64(vec![i64::try_from(*value).ok()?; len])
            } else {
                ColumnData::FlatI128(vec![*value; len])
            }
        }
        (LogicalType::Utf8, ScalarValue::Utf8(s)) => pack(s.as_bytes()),
        (LogicalType::Binary, ScalarValue::Binary(b)) => pack(b),
        _ => return None,
    })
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
    let data = for_flat_data!(pad &typed.data, null_len, null_first, {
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
            let flat = materialize_const_into_flat(&typed.logical_type, value, *len, budget)?;
            let tmp = ColumnVector::new(typed.logical_type.clone(), flat);
            return prepend_or_append_null_side(
                &tmp, null_len, null_first, merged_val, merged_abs, budget,
            );
        }
        ColumnData::Struct { fields, len } => {
            let null_bm = (null_len > 0).then(|| ValidityBitmap::all_null(null_len));
            let mut out_fields = Vec::with_capacity(fields.len());
            for (name, fcol) in fields {
                let ((ev, ea), fl) = (effective_bitmaps(fcol), fcol.len());
                let ((va, la, vb, lb), (aa, ab)) = if null_first {
                    ((null_bm.as_ref(), null_len, ev.as_ref(), fl), (None, ea.as_ref()))
                } else {
                    ((ev.as_ref(), fl, null_bm.as_ref(), null_len), (ea.as_ref(), None))
                };
                let cval = concat_bitmap(va, la, vb, lb, true);
                let cabs = concat_bitmap(aa, la, ab, lb, false).map(Box::new);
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
        ColumnData::List { offsets, values } => ColumnData::List {
            offsets: if offsets.is_empty() {
                vec![0; null_len + 1]
            } else {
                let pad = if null_first { 0 } else { *offsets.last().unwrap_or(&0) };
                pad_slice(offsets, pad, null_len, null_first)
            },
            values: values.clone(),
        },
    });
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
        let gather = |src: &[StringView], null_sv: StringView| -> Vec<StringView> {
            (0..n)
                .map(|r| {
                    if col.is_valid(r) {
                        src[keys.get(r)]
                    } else {
                        null_sv
                    }
                })
                .collect()
        };
        let meta = match &inner_vc.metadata {
            VariantMeta::Shared(arc) => VariantMeta::Shared(Arc::clone(arc)),
            VariantMeta::PerRow { views, buffers } => VariantMeta::PerRow {
                views: gather(views, StringView::new_inline(&VARIANT_EMPTY_METADATA)),
                buffers: buffers.clone(),
            },
        };
        return VariantColumn::from_meta_parts(
            meta,
            gather(&inner_vc.values, VariantColumn::null_view()),
            inner_vc.buffers.clone(),
        );
    }
    let pack_const = |meta: Vec<u8>, raw: &[u8], len: usize| {
        let (views, buffers) = pack_repeated_view(raw, len, budget);
        VariantColumn::from_parts(meta, views, buffers)
    };
    if let ColumnData::Constant { value, len } = &col.data {
        if let ScalarValue::Variant(framed) = value
            && let Some((meta, raw)) = decode_variant_framed(framed)
        {
            return pack_const(meta.to_vec(), raw, *len);
        }
        if scalar_uses_subtree_encoder(value) {
            let (mut enc, mut meta, mut raw) =
                (VariantSubtreeEncoder::new(), Vec::new(), Vec::new());
            encode_scalar_into(&mut enc, value, 0);
            return if enc.finish_into(&mut meta, &mut raw) {
                pack_const(meta, &raw, *len)
            } else {
                VariantColumn::from_parts(
                    VARIANT_EMPTY_METADATA.to_vec(),
                    vec![VariantColumn::null_view(); *len],
                    BufferBackingList::Empty,
                )
            };
        }
    }
    encode_col_to_variant(col, None, budget)
}

fn widen_i64_f64(
    vi: &[i64],
    icol: &ColumnVector<'_>,
    vf: &[f64],
    i_first: bool,
) -> Option<Vec<f64>> {
    (icol.logical_type == LogicalType::Int64 && !has_i64_gt_2p53(vi, icol)).then(|| {
        let mut out = Vec::with_capacity(vi.len() + vf.len());
        if i_first {
            out.extend(vi.iter().map(|&x| x as f64));
            out.extend_from_slice(vf);
        } else {
            out.extend_from_slice(vf);
            out.extend(vi.iter().map(|&x| x as f64));
        }
        out
    })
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
    let ((eff_a_val, eff_a_abs), (eff_b_val, eff_b_abs)) =
        (effective_bitmaps(a), effective_bitmaps(b));
    let cat = |x: &Option<ValidityBitmap>, y: &Option<ValidityBitmap>, def| {
        concat_bitmap(x.as_ref(), a.len(), y.as_ref(), b.len(), def)
    };
    let (merged_val, merged_abs) = (
        cat(&eff_a_val, &eff_b_val, true),
        cat(&eff_a_abs, &eff_b_abs, false).map(Box::new),
    );

    if a.logical_type == LogicalType::Null && b.logical_type == LogicalType::Null {
        return ColumnVector::with_validity_and_absent(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: a.len() + b.len(),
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
        return ColumnVector::with_validity_and_absent(
            LogicalType::Dict {
                key_bits: dkeys.key_bits(),
                value_type: Box::new(vals.logical_type.clone()),
            },
            ColumnData::Dictionary {
                keys: dkeys,
                values: Arc::new(vals),
            },
            merged_val,
            merged_abs,
        );
    }

    if mode == NumericDriftMode::Sql3vl {
        let widened = match (&a.data, &b.data) {
            (ColumnData::FlatI64(vi), ColumnData::FlatF64(vf)) => widen_i64_f64(vi, a, vf, true),
            (ColumnData::FlatF64(vf), ColumnData::FlatI64(vi)) => widen_i64_f64(vi, b, vf, false),
            _ => None,
        };
        if let Some(out) = widened {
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
