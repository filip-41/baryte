//! Physical column storage (`ColumnData`), compact dictionary key arrays (`DictKeys`), and pure
//! Arrow typed column vectors (`ColumnVector`) owning their own per-column backing buffers.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use super::variant::VariantColumn;
use super::{
    BudgetAccount, BufferBacking, BufferBackingList, LogicalType, ScalarValue, StringView,
    TrackedBuf, ValidityBitmap,
};

const MAX_PACK_BUF_BYTES: usize = 1 << 30;

/// Physical dictionary index storage using `u16` whenever cardinality `<= u16::MAX` (halving key
/// RAM and cache bandwidth) and widening to `u32` for larger dictionaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DictKeys {
    /// 16-bit dictionary codes (used whenever dictionary cardinality `<= u16::MAX`).
    U16(Vec<u16>),
    /// 32-bit dictionary codes for high-cardinality dictionaries.
    U32(Vec<u32>),
}

impl DictKeys {
    /// Builds [`DictKeys`] from owned `u32` codes, choosing `U16` when `dict_len <= u16::MAX`.
    #[inline]
    #[must_use]
    pub fn from_u32_vec(keys: Vec<u32>, dict_len: usize) -> Self {
        if dict_len <= u16::MAX as usize && keys.iter().all(|&k| k <= u16::MAX as u32) {
            Self::U16(keys.into_iter().map(|k| k as u16).collect())
        } else {
            Self::U32(keys)
        }
    }

    /// Returns the number of rows indexed by these keys.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the physical key bit width (`16` or `32`).
    #[inline]
    #[must_use]
    pub const fn key_bits(&self) -> u8 {
        match self {
            Self::U16(_) => 16,
            Self::U32(_) => 32,
        }
    }

    /// Returns the dictionary entry index for row `row`.
    #[inline(always)]
    #[must_use]
    pub fn get(&self, row: usize) -> usize {
        match self {
            Self::U16(v) => v[row] as usize,
            Self::U32(v) => v[row] as usize,
        }
    }

    /// Appends one dictionary code, widening `U16` to `U32` if `code > u16::MAX`.
    #[inline]
    pub fn push(&mut self, code: u32) {
        match self {
            Self::U16(v) => {
                if let Ok(c) = u16::try_from(code) {
                    v.push(c);
                } else {
                    let mut wide: Vec<u32> = v.iter().map(|&x| u32::from(x)).collect();
                    wide.push(code);
                    *self = Self::U32(wide);
                }
            }
            Self::U32(v) => v.push(code),
        }
    }

    /// Clears all keys while preserving allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::U16(v) => v.clear(),
            Self::U32(v) => v.clear(),
        }
    }

    /// Compacts keys to retain only the row indices listed in `sel`.
    #[inline]
    pub fn compact_by_sel(&mut self, sel: &[u32]) {
        match self {
            Self::U16(v) => compact_vec_by_sel(v, sel),
            Self::U32(v) => compact_vec_by_sel(v, sel),
        }
    }

    /// Estimates heap bytes occupied by this key vector.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::U16(v) => v.len().saturating_mul(2),
            Self::U32(v) => v.len().saturating_mul(4),
        }
    }

    /// Appends `other` keys into `self`, widening `U16` to `U32` if `other` is `U32`.
    pub fn extend_from(&mut self, other: &Self) {
        match (self, other) {
            (Self::U16(d), Self::U16(s)) => d.extend_from_slice(s),
            (Self::U32(d), Self::U32(s)) => d.extend_from_slice(s),
            (Self::U32(d), Self::U16(s)) => d.extend(s.iter().map(|&k| u32::from(k))),
            (dst @ Self::U16(_), Self::U32(s)) => {
                let Self::U16(old) = core::mem::replace(dst, Self::U32(Vec::new())) else {
                    unreachable!()
                };
                let mut widened = Vec::with_capacity(old.len() + s.len());
                widened.extend(old.into_iter().map(u32::from));
                widened.extend_from_slice(s);
                *dst = Self::U32(widened);
            }
        }
    }
}

/// Decoupled physical storage backing a [`ColumnVector`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ColumnData<'src> {
    /// Contiguous `i32` array (backs `Int32`, `Date32`, `Decimal(p <= 9)`).
    FlatI32(Vec<i32>),
    /// Contiguous `i64` array (backs `Int64`, `Timestamp64`, `Decimal(p <= 18)`).
    FlatI64(Vec<i64>),
    /// Contiguous `u64` array (backs `UInt64`).
    FlatU64(Vec<u64>),
    /// Contiguous `i128` array (backs `Decimal(p <= 38)`).
    FlatI128(Vec<i128>),
    /// Contiguous IEEE-754 `f64` array (backs `Float64`).
    FlatF64(Vec<f64>),
    /// Contiguous 1-byte-per-row boolean array (`0` = false, `1` = true).
    FlatBool(Vec<u8>),
    /// Contiguous 16-byte Arrow `Utf8View`/`BinaryView` array owning its backing buffers.
    StringView {
        /// Per-row relocatable 16-byte views.
        views: Vec<StringView>,
        /// Per-column backing buffers referenced by out-of-line views.
        buffers: BufferBackingList<'src>,
    },
    /// Dictionary-encoded column mapping per-row `u16`/`u32` keys into a shared `Arc` value table.
    Dictionary {
        /// Row-to-dictionary index table (`U16` when cardinality `<= u16::MAX`, else `U32`).
        keys: DictKeys,
        /// Distinct shared dictionary value table (never nested `Dict<Dict<T>>`).
        values: Arc<ColumnVector<'src>>,
    },
    /// Run-length-1 constant vector repeating `value` for `len` rows.
    Constant {
        /// Repeated scalar value.
        value: ScalarValue,
        /// Logical row count.
        len: usize,
    },
    /// Boxed Parquet VARIANT v1 column owning its own backing buffers and metadata.
    Variant(Box<VariantColumn<'src>>),
    /// Fixed-schema nested struct column storing named child column vectors of length `len`.
    Struct {
        /// Named child column vectors, each having `field.len() == len`.
        fields: Vec<(Box<str>, ColumnVector<'src>)>,
        /// Physical row count (preserved even for 0-field structs).
        len: usize,
    },
    /// Arrow-compatible variable-length list column (`offsets.len() == rows + 1`).
    List {
        /// Monotonic element offsets into `values` (`offsets[0] == 0`, `offsets.len() == rows + 1`).
        offsets: Vec<u32>,
        /// Flattened child element column vector.
        values: Box<ColumnVector<'src>>,
    },
}

macro_rules! for_flat_data {
    ($data:expr, $v:ident => $body:expr, $rest:tt) => {
        match $data {
            ColumnData::FlatI32($v) => $body,
            ColumnData::FlatI64($v) => $body,
            ColumnData::FlatU64($v) => $body,
            ColumnData::FlatI128($v) => $body,
            ColumnData::FlatF64($v) => $body,
            ColumnData::FlatBool($v) => $body,
            _ => $rest,
        }
    };
}

impl<'src> ColumnData<'src> {
    /// Returns the number of physical rows stored in this column payload.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        for_flat_data!(self, v => v.len(), {
            match self {
                Self::StringView { views, .. } => views.len(),
                Self::Dictionary { keys, .. } => keys.len(),
                Self::Constant { len, .. } | Self::Struct { len, .. } => *len,
                Self::Variant(v) => v.len(),
                Self::List { offsets, .. } => offsets.len().saturating_sub(1),
                _ => unreachable!(),
            }
        })
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Pure Arrow typed columnar array pairing logical type, physical data (with per-column backing
/// buffers), an inline Arrow [`ValidityBitmap`], and an optional 8-byte boxed `absent` bitmap.
///
/// **Invariant:** Whenever `absent` has bit `row == 1`, `validity` has bit `row == 0`.
#[derive(Debug, Clone)]
pub struct ColumnVector<'src> {
    /// Logical type metadata.
    pub logical_type: LogicalType,
    /// Physical storage representation.
    pub data: ColumnData<'src>,
    validity: Option<ValidityBitmap>,
    absent: Option<Box<ValidityBitmap>>,
}

const _: () = {
    assert!(core::mem::size_of::<Option<Box<ValidityBitmap>>>() == core::mem::size_of::<usize>());
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ColumnVector<'static>>();
};

#[inline]
pub(crate) fn compact_vec_by_sel<T: Copy>(vec: &mut Vec<T>, sel: &[u32]) {
    if sel.is_empty() {
        vec.clear();
        return;
    }
    if sel.windows(2).all(|w| w[0] < w[1]) {
        for (dst, &src) in sel.iter().enumerate() {
            vec[dst] = vec[src as usize];
        }
        vec.truncate(sel.len());
    } else {
        *vec = sel.iter().map(|&src| vec[src as usize]).collect();
    }
}

#[inline]
fn pad_bitmap(bm: &mut ValidityBitmap, target: usize, fill: bool) {
    while bm.len() < target {
        bm.push(fill);
    }
}

#[inline]
fn normalize_validity_and_absent(
    len: usize,
    validity: Option<ValidityBitmap>,
    absent: Option<Box<ValidityBitmap>>,
) -> (Option<ValidityBitmap>, Option<Box<ValidityBitmap>>) {
    if validity.is_none() && absent.is_none() {
        return (None, None);
    }
    let target = len
        .max(validity.as_ref().map_or(0, ValidityBitmap::len))
        .max(absent.as_deref().map_or(0, ValidityBitmap::len));
    let absent = absent.and_then(|mut a| {
        pad_bitmap(&mut a, target, false);
        (a.count_valid() > 0).then_some(a)
    });
    let mut val = match (validity, absent.is_some()) {
        (Some(mut v), _) => {
            pad_bitmap(&mut v, target, true);
            Some(v)
        }
        (None, true) => Some(ValidityBitmap::all_valid(target)),
        (None, false) => None,
    };
    if let (Some(v), Some(a)) = (&mut val, &absent) {
        for i in 0..target {
            if a.is_valid(i) {
                v.set_null(i);
            }
        }
    }
    (val.filter(|v| !v.all_are_valid()), absent)
}

#[inline]
fn lift_dict_validity_and_absent(
    keys: &DictKeys,
    values: &ColumnVector<'_>,
    mut validity: Option<ValidityBitmap>,
    mut absent: Option<Box<ValidityBitmap>>,
) -> (Option<ValidityBitmap>, Option<Box<ValidityBitmap>>) {
    let val_is_const_null = matches!(
        &values.data,
        ColumnData::Constant {
            value: ScalarValue::Null,
            ..
        }
    );
    let val_is_const_absent = matches!(
        &values.data,
        ColumnData::Constant {
            value: ScalarValue::Absent,
            ..
        }
    );
    let inner_has_val = values.validity.is_some() || val_is_const_null || val_is_const_absent;
    let inner_has_abs = values.absent.is_some() || val_is_const_absent;
    if !inner_has_val && !inner_has_abs {
        return (validity, absent);
    }
    let len = keys.len();
    if inner_has_abs {
        let ab = absent.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(len)));
        pad_bitmap(ab, len, false);
        for dst in 0..len {
            if validity
                .as_ref()
                .is_some_and(|bm| dst < bm.len() && !bm.is_valid(dst))
            {
                continue;
            }
            let k = keys.get(dst);
            if val_is_const_absent || values.is_absent(k) {
                ab.set_valid(dst);
            }
        }
    }
    if inner_has_val {
        let bm = validity.get_or_insert_with(|| ValidityBitmap::all_valid(len));
        pad_bitmap(bm, len, true);
        for dst in 0..len {
            if !bm.is_valid(dst) {
                continue;
            }
            let k = keys.get(dst);
            if val_is_const_null || val_is_const_absent || !values.is_valid(k) {
                bm.set_null(dst);
            }
        }
    }
    (validity, absent)
}

#[inline]
fn normalize_data_bitmaps(
    data: &ColumnData<'_>,
    mut validity: Option<ValidityBitmap>,
    mut absent: Option<Box<ValidityBitmap>>,
) -> (Option<ValidityBitmap>, Option<Box<ValidityBitmap>>) {
    match data {
        ColumnData::Dictionary { keys, values } => {
            (validity, absent) = lift_dict_validity_and_absent(keys, values, validity, absent);
        }
        ColumnData::Variant(vc) => {
            let len = vc.values.len();
            for (i, sv) in vc.values.iter().enumerate() {
                if sv.is_empty() || sv.inline_bytes() == Some(&[0u8]) {
                    let bm = validity.get_or_insert_with(|| ValidityBitmap::all_valid(len));
                    pad_bitmap(bm, len, true);
                    bm.set_null(i);
                }
            }
        }
        ColumnData::Constant { value, len } if *len > 0 => {
            if value.is_absent() {
                validity = Some(ValidityBitmap::all_null(*len));
                absent = Some(Box::new(ValidityBitmap::all_valid(*len)));
            } else if value.is_null() {
                validity = Some(ValidityBitmap::all_null(*len));
            }
        }
        _ => {}
    }
    normalize_validity_and_absent(data.len(), validity, absent)
}

pub(crate) fn compact_views_and_buffers<'src>(
    views: &mut [StringView],
    buffers: &mut BufferBackingList<'src>,
    validity: Option<&ValidityBitmap>,
    sel: Option<&[u32]>,
    raw_len: usize,
    default_view: StringView,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> bool {
    let backing_bytes: usize = buffers.as_slice().iter().map(BufferBacking::len).sum();
    if backing_bytes == 0 {
        return false;
    }
    let active = sel.map(|indices| {
        let mut m = vec![false; views.len()];
        for &r in indices {
            if let Some(slot) = m.get_mut(r as usize) {
                *slot = true;
            }
        }
        m
    });
    let mut live_bytes = 0usize;
    for (idx, sv) in views.iter().enumerate() {
        let is_active = active.as_ref().map_or(idx < raw_len, |m| m[idx]);
        if is_active && validity.is_none_or(|bm| bm.is_valid(idx)) && !sv.is_inline() {
            live_bytes = live_bytes.saturating_add(sv.len());
        }
    }
    if live_bytes.saturating_mul(4) >= backing_bytes {
        return false;
    }
    if live_bytes == 0 {
        for sv in views.iter_mut() {
            if !sv.is_inline() {
                *sv = default_view;
            }
        }
        buffers.clear();
        return true;
    }
    let inherited = budget.is_none().then(|| {
        buffers
            .as_slice()
            .iter()
            .find_map(BufferBacking::budget_account)
            .cloned()
    });
    let eff_budget = budget.or(inherited.as_ref().and_then(|o| o.as_ref()));
    let mut remaining_reserved = 0usize;
    if let Some(acct) = eff_budget {
        if !acct.try_reserve(live_bytes) {
            return false;
        }
        remaining_reserved = live_bytes;
    }
    let old_slice = buffers.as_slice();
    let mut new_bufs = BufferBackingList::Empty;
    let mut cur_buf = Vec::with_capacity(live_bytes.min(MAX_PACK_BUF_BYTES));
    let flush = |cur_buf: &mut Vec<u8>,
                 new_bufs: &mut BufferBackingList<'src>,
                 remaining_reserved: &mut usize| {
        if cur_buf.is_empty() {
            return;
        }
        let flushed = core::mem::take(cur_buf);
        if let Some(acct) = eff_budget {
            let len = flushed.len();
            *remaining_reserved = remaining_reserved.saturating_sub(len);
            let _ = new_bufs.push(BufferBacking::from_tracked(Arc::new(
                TrackedBuf::with_budget(flushed, len, Arc::clone(acct)),
            )));
        } else {
            let _ = new_bufs.push(BufferBacking::from_vec(flushed));
        }
    };
    for (idx, sv) in views.iter_mut().enumerate() {
        let is_active = active.as_ref().map_or(idx < raw_len, |m| m[idx]);
        if !(is_active && validity.is_none_or(|bm| bm.is_valid(idx))) {
            *sv = default_view;
            continue;
        }
        if sv.is_inline() {
            continue;
        }
        let bytes = sv.as_bytes(old_slice);
        if !cur_buf.is_empty() && cur_buf.len().saturating_add(bytes.len()) > MAX_PACK_BUF_BYTES {
            flush(&mut cur_buf, &mut new_bufs, &mut remaining_reserved);
        }
        let buf_idx = u32::try_from(new_bufs.len()).expect("packed buffer count exceeds u32::MAX");
        let offset = u32::try_from(cur_buf.len()).expect("packed buffer offset exceeds u32::MAX");
        cur_buf.extend_from_slice(bytes);
        *sv = sv.with_loc(buf_idx, offset);
    }
    flush(&mut cur_buf, &mut new_bufs, &mut remaining_reserved);
    if let Some(acct) = eff_budget
        && remaining_reserved > 0
    {
        acct.release(remaining_reserved);
    }
    *buffers = new_bufs;
    true
}

impl<'src> ColumnVector<'src> {
    /// Creates an all-valid [`ColumnVector`] with `logical_type` and `data`.
    #[inline]
    #[must_use]
    pub fn new(logical_type: LogicalType, data: ColumnData<'src>) -> Self {
        Self::with_validity_and_absent(logical_type, data, None, None)
    }

    /// Creates a [`ColumnVector`] backed by an Arrow-compatible optional [`ValidityBitmap`].
    #[inline]
    #[must_use]
    pub fn with_validity(
        logical_type: LogicalType,
        data: ColumnData<'src>,
        validity: Option<ValidityBitmap>,
    ) -> Self {
        Self::with_validity_and_absent(logical_type, data, validity, None)
    }

    /// Creates a [`ColumnVector`] with explicit `validity` and optional `absent` bitmaps.
    #[must_use]
    pub fn with_validity_and_absent(
        logical_type: LogicalType,
        data: ColumnData<'src>,
        validity: Option<ValidityBitmap>,
        absent: Option<Box<ValidityBitmap>>,
    ) -> Self {
        let (validity, absent) = normalize_data_bitmaps(&data, validity, absent);
        Self {
            logical_type,
            data,
            validity,
            absent,
        }
    }

    /// Wraps `base` in a [`ColumnData::Dictionary`] indexed by `keys`, flattening nested dicts
    /// and choosing `DictKeys::U16` whenever dictionary cardinality `<= u16::MAX`.
    #[must_use]
    pub fn wrap_dictionary(keys: Vec<u32>, base: &ColumnVector<'src>) -> Self {
        match &base.data {
            ColumnData::Dictionary {
                keys: inner_keys,
                values: inner_values,
            } => Self::compose_dictionary(&keys, inner_keys, Arc::clone(inner_values), base),
            _ => Self::wrap_dictionary_arc(keys, Arc::new(base.clone())),
        }
    }

    /// Zero-clone variant of [`Self::wrap_dictionary`] taking an already-shared `Arc<ColumnVector>`.
    #[must_use]
    pub fn wrap_dictionary_arc(keys: Vec<u32>, base: Arc<ColumnVector<'src>>) -> Self {
        match &base.data {
            ColumnData::Dictionary {
                keys: inner_keys,
                values: inner_values,
            } => Self::compose_dictionary(&keys, inner_keys, Arc::clone(inner_values), &base),
            _ => {
                let dkeys = DictKeys::from_u32_vec(keys, base.len());
                let lt = LogicalType::Dict {
                    key_bits: dkeys.key_bits(),
                    value_type: Box::new(base.logical_type.clone()),
                };
                Self::new(
                    lt,
                    ColumnData::Dictionary {
                        keys: dkeys,
                        values: base,
                    },
                )
            }
        }
    }

    fn compose_dictionary(
        outer_keys: &[u32],
        inner_keys: &DictKeys,
        inner_values: Arc<ColumnVector<'src>>,
        outer_base: &ColumnVector<'src>,
    ) -> Self {
        let len = outer_keys.len();
        let mut composed = Vec::with_capacity(len);
        let mut val_bm = outer_base
            .validity
            .is_some()
            .then(|| ValidityBitmap::all_valid(len));
        let mut abs_bm = outer_base
            .absent
            .is_some()
            .then(|| ValidityBitmap::all_null(len));
        for (dst, &k) in outer_keys.iter().enumerate() {
            let idx = k as usize;
            composed.push(inner_keys.get(idx) as u32);
            if let Some(bm) = &mut val_bm
                && !outer_base.is_valid(idx)
            {
                bm.set_null(dst);
            }
            if let Some(bm) = &mut abs_bm
                && outer_base.is_absent(idx)
            {
                bm.set_valid(dst);
            }
        }
        let dkeys = DictKeys::from_u32_vec(composed, inner_values.len());
        let val_ty = match &inner_values.logical_type {
            LogicalType::Dict { value_type, .. } => (**value_type).clone(),
            other => other.clone(),
        };
        Self::with_validity_and_absent(
            LogicalType::Dict {
                key_bits: dkeys.key_bits(),
                value_type: Box::new(val_ty),
            },
            ColumnData::Dictionary {
                keys: dkeys,
                values: inner_values,
            },
            val_bm,
            abs_bm.map(Box::new),
        )
    }

    /// Allocates an empty [`ColumnVector`] matching `logical_type` with reserved `capacity`.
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
            LogicalType::UInt64 => ColumnData::FlatU64(Vec::with_capacity(capacity)),
            LogicalType::Float64 => ColumnData::FlatF64(Vec::with_capacity(capacity)),
            LogicalType::Decimal { precision, .. } if *precision <= 9 => {
                ColumnData::FlatI32(Vec::with_capacity(capacity))
            }
            LogicalType::Decimal { precision, .. } if *precision <= 18 => {
                ColumnData::FlatI64(Vec::with_capacity(capacity))
            }
            LogicalType::Decimal { .. } => ColumnData::FlatI128(Vec::with_capacity(capacity)),
            LogicalType::Utf8 | LogicalType::Binary => ColumnData::StringView {
                views: Vec::with_capacity(capacity),
                buffers: BufferBackingList::Empty,
            },
            LogicalType::Dict {
                key_bits,
                value_type,
            } => ColumnData::Dictionary {
                keys: if *key_bits <= 16 {
                    DictKeys::U16(Vec::with_capacity(capacity))
                } else {
                    DictKeys::U32(Vec::with_capacity(capacity))
                },
                values: Arc::new(Self::new_empty((**value_type).clone(), 0)),
            },
            LogicalType::Variant => {
                ColumnData::Variant(Box::new(VariantColumn::with_capacity(capacity)))
            }
            LogicalType::Struct(fields) => ColumnData::Struct {
                fields: fields
                    .iter()
                    .map(|(n, t)| (n.clone(), Self::new_empty(t.clone(), capacity)))
                    .collect(),
                len: 0,
            },
            LogicalType::List(elem_ty) => {
                let mut offsets = Vec::with_capacity(capacity.saturating_add(1));
                offsets.push(0);
                ColumnData::List {
                    offsets,
                    values: Box::new(Self::new_empty((**elem_ty).clone(), capacity)),
                }
            }
        };
        Self {
            logical_type,
            data,
            validity: None,
            absent: None,
        }
    }

    crate::model::ref_getters! {
        /// Returns the number of physical rows currently stored in this column.
        fn len -> usize = |s| s.data.len();
        /// Returns `true` if `self.len() == 0`.
        fn is_empty -> bool = |s| s.len() == 0;
        /// Returns the inline Arrow validity bitmap (`None` means every row is valid).
        fn validity -> Option<&ValidityBitmap> = |s| s.validity.as_ref();
        /// Returns the optional absence bitmap (`None` means no row is absent).
        fn absent -> Option<&ValidityBitmap> = |s| s.absent.as_deref();
        /// Returns `true` iff this column has an allocated absence bitmap.
        fn has_absent -> bool = |s| s.absent.is_some();
        /// Zero-overhead O(1) check returning `true` iff every row is valid with no validity
        /// bitmap allocated.
        fn is_fast_all_valid -> bool = |s| {
            s.validity.is_none()
                && !matches!(
                    &s.data,
                    ColumnData::Constant { value, .. } if value.is_null_or_absent()
                )
        };
    }

    /// Returns `true` if physical row `row` is valid (neither `null` nor `absent`).
    #[inline(always)]
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        if let ColumnData::Constant { value, .. } = &self.data
            && value.is_null_or_absent()
        {
            return false;
        }
        self.validity.as_ref().is_none_or(|bm| bm.is_valid(row))
    }

    /// Returns `true` if physical row `row` is explicitly `absent` (distinct from `null`).
    #[inline(always)]
    #[must_use]
    pub fn is_absent(&self, row: usize) -> bool {
        if let ColumnData::Constant {
            value: ScalarValue::Absent,
            ..
        } = &self.data
        {
            return true;
        }
        self.absent
            .as_deref()
            .is_some_and(|bm| row < bm.len() && bm.is_valid(row))
    }

    /// Returns `true` if physical row `row` is explicitly `null` (invalid and not `absent`).
    #[inline(always)]
    #[must_use]
    pub fn is_null(&self, row: usize) -> bool {
        !self.is_valid(row) && !self.is_absent(row)
    }

    /// Splits simultaneous mutable borrows of `self.data` and the inline Arrow validity bitmap.
    #[inline(always)]
    pub fn data_and_arrow_validity_mut(
        &mut self,
    ) -> (&mut ColumnData<'src>, &mut Option<ValidityBitmap>) {
        self.absent = None;
        (&mut self.data, &mut self.validity)
    }

    /// Replaces this column's row validity with a pure Arrow optional [`ValidityBitmap`].
    #[inline]
    pub fn set_arrow_validity(&mut self, validity: Option<ValidityBitmap>) {
        self.set_validity_and_absent(validity, None);
    }

    /// Replaces both `validity` and `absent` bitmaps, normalizing lengths and invariants.
    #[inline]
    pub fn set_validity_and_absent(
        &mut self,
        validity: Option<ValidityBitmap>,
        absent: Option<Box<ValidityBitmap>>,
    ) {
        (self.validity, self.absent) = normalize_data_bitmaps(&self.data, validity, absent);
    }

    /// Normalizes all `absent` rows to `null` in O(1) by dropping the optional `absent` bitmap.
    #[inline]
    pub fn normalize_absent_to_null(&mut self) {
        self.absent = None;
    }

    /// Marks physical row `row` as valid, clearing any null or absent bit.
    #[inline]
    pub fn set_valid(&mut self, row: usize) {
        let target = self.data.len().max(row + 1);
        if let Some(bm) = &mut self.validity {
            pad_bitmap(bm, target, true);
            bm.set_valid(row);
        }
        if let Some(ab) = &mut self.absent {
            pad_bitmap(ab, target, false);
            ab.set_null(row);
        }
    }

    /// Marks physical row `row` as explicit `null` (invalid and not absent).
    #[inline]
    pub fn set_null(&mut self, row: usize) {
        let target = self.data.len().max(row + 1);
        let bm = self
            .validity
            .get_or_insert_with(|| ValidityBitmap::all_valid(target));
        pad_bitmap(bm, target, true);
        bm.set_null(row);
        if let Some(ab) = &mut self.absent {
            pad_bitmap(ab, target, false);
            ab.set_null(row);
        }
    }

    /// Marks physical row `row` as `absent` (invalid in `validity` and `1` in `absent`).
    #[inline]
    pub fn set_absent(&mut self, row: usize) {
        let target = self.data.len().max(row + 1);
        let bm = self
            .validity
            .get_or_insert_with(|| ValidityBitmap::all_valid(target));
        pad_bitmap(bm, target, true);
        bm.set_null(row);
        let ab = self
            .absent
            .get_or_insert_with(|| Box::new(ValidityBitmap::all_null(target)));
        pad_bitmap(ab, target, false);
        ab.set_valid(row);
    }

    /// Extends bitmaps (if allocated) by one valid row; zero-cost when both bitmaps are `None`.
    #[inline(always)]
    pub fn push_valid_row(&mut self) {
        if let Some(bm) = &mut self.validity {
            bm.push(true);
        }
        if let Some(ab) = &mut self.absent {
            ab.push(false);
        }
    }

    /// Clears all row data while preserving allocated `Vec` capacities for morsel reuse.
    pub fn clear_for_reuse(&mut self) {
        for_flat_data!(&mut self.data, v => v.clear(), {
            match &mut self.data {
                ColumnData::StringView { views, buffers } => {
                    views.clear();
                    buffers.clear();
                }
                ColumnData::Dictionary { keys, values } => {
                    keys.clear();
                    if let Some(v) = Arc::get_mut(values) {
                        v.clear_for_reuse();
                    } else {
                        *values = Arc::new(Self::new_empty(values.logical_type.clone(), 0));
                    }
                }
                ColumnData::Constant { len, .. } => *len = 0,
                ColumnData::Variant(v) => v.clear_for_reuse(),
                ColumnData::Struct { fields, len } => {
                    for (_, f) in fields.iter_mut() {
                        f.clear_for_reuse();
                    }
                    *len = 0;
                }
                ColumnData::List { offsets, values } => {
                    offsets.clear();
                    offsets.push(0);
                    values.clear_for_reuse();
                }
                _ => unreachable!(),
            }
        });
        self.validity = None;
        self.absent = None;
    }

    /// Compacts this column to retain only the row indices listed in `sel`.
    pub fn compact_by_sel(&mut self, sel: &[u32]) {
        for_flat_data!(&mut self.data, v => compact_vec_by_sel(v, sel), {
            match &mut self.data {
                ColumnData::StringView { views, .. } => compact_vec_by_sel(views, sel),
                ColumnData::Dictionary { keys, .. } => keys.compact_by_sel(sel),
                ColumnData::Constant { len, .. } => *len = sel.len(),
                ColumnData::Variant(v) => v.compact_by_sel(sel),
                ColumnData::Struct { fields, len } => {
                    for (_, f) in fields.iter_mut() {
                        f.compact_by_sel(sel);
                    }
                    *len = sel.len();
                }
                ColumnData::List { offsets, values } => {
                    let mut new_offsets = Vec::with_capacity(sel.len().saturating_add(1));
                    let mut elem_sel = Vec::new();
                    new_offsets.push(0u32);
                    for &r in sel {
                        let ri = r as usize;
                        let (s, e) = (offsets[ri], offsets[ri + 1]);
                        elem_sel.extend(s..e);
                        new_offsets.push(elem_sel.len() as u32);
                    }
                    values.compact_by_sel(&elem_sel);
                    *offsets = new_offsets;
                }
                _ => unreachable!(),
            }
        });
        if let Some(bm) = &self.validity {
            let c = bm.compact_by_sel(sel);
            self.validity = (!c.all_are_valid()).then_some(c);
        }
        if let Some(ab) = &self.absent {
            let c = ab.compact_by_sel(sel);
            self.absent = (c.count_valid() > 0).then(|| Box::new(c));
        }
    }

    /// Rewrites live out-of-line payloads into fresh owned buffer(s) when `< 25%` of this column's
    /// backing buffers are referenced by live rows.
    pub fn compact_dead_buffers_with_budget(
        &mut self,
        sel: Option<&[u32]>,
        raw_len: usize,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> bool {
        let validity = self.validity.clone();
        match &mut self.data {
            ColumnData::StringView { views, buffers } => compact_views_and_buffers(
                views,
                buffers,
                validity.as_ref(),
                sel,
                raw_len,
                StringView::EMPTY,
                budget,
            ),
            ColumnData::Variant(vc) => compact_views_and_buffers(
                &mut vc.values,
                &mut vc.buffers,
                validity.as_ref(),
                sel,
                raw_len,
                VariantColumn::null_view(),
                budget,
            ),
            ColumnData::Dictionary { values, .. } => {
                // Only compact a dictionary's own buffers when uniquely owned; shared Arc tables
                // stay zero-copy across batches.
                if let Some(v) = Arc::get_mut(values) {
                    let vlen = v.len();
                    v.compact_dead_buffers_with_budget(None, vlen, budget)
                } else {
                    false
                }
            }
            ColumnData::Struct { fields, .. } => {
                let mut any = false;
                for (_, f) in fields.iter_mut() {
                    any |= f.compact_dead_buffers_with_budget(sel, raw_len, budget);
                }
                any
            }
            ColumnData::List { values, .. } => {
                let vlen = values.len();
                values.compact_dead_buffers_with_budget(None, vlen, budget)
            }
            _ => false,
        }
    }

    /// Converts all borrowed per-column backing buffers into owned `'static` buffers, reserving
    /// against `budget` when provided.
    #[must_use]
    pub fn into_owned_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<ColumnVector<'static>> {
        let data = match self.data {
            ColumnData::FlatI32(v) => ColumnData::FlatI32(v),
            ColumnData::FlatI64(v) => ColumnData::FlatI64(v),
            ColumnData::FlatU64(v) => ColumnData::FlatU64(v),
            ColumnData::FlatI128(v) => ColumnData::FlatI128(v),
            ColumnData::FlatF64(v) => ColumnData::FlatF64(v),
            ColumnData::FlatBool(v) => ColumnData::FlatBool(v),
            ColumnData::StringView { views, buffers } => ColumnData::StringView {
                views,
                buffers: buffers.into_owned_with_budget(budget)?,
            },
            ColumnData::Dictionary { keys, values } => {
                let owned_vals = match Arc::try_unwrap(values) {
                    Ok(v) => Arc::new(v.into_owned_with_budget(budget)?),
                    Err(arc) => Arc::new((*arc).clone().into_owned_with_budget(budget)?),
                };
                ColumnData::Dictionary {
                    keys,
                    values: owned_vals,
                }
            }
            ColumnData::Constant { value, len } => ColumnData::Constant { value, len },
            ColumnData::Variant(vc) => {
                ColumnData::Variant(Box::new((*vc).into_owned_with_budget(budget)?))
            }
            ColumnData::Struct { fields, len } => {
                let mut out_fields = Vec::with_capacity(fields.len());
                for (name, fcol) in fields {
                    out_fields.push((name, fcol.into_owned_with_budget(budget)?));
                }
                ColumnData::Struct {
                    fields: out_fields,
                    len,
                }
            }
            ColumnData::List { offsets, values } => ColumnData::List {
                offsets,
                values: Box::new((*values).into_owned_with_budget(budget)?),
            },
        };
        Some(ColumnVector {
            logical_type: self.logical_type,
            data,
            validity: self.validity,
            absent: self.absent,
        })
    }

    /// Converts all borrowed per-column backing buffers into owned `'static` buffers.
    #[must_use]
    pub fn into_owned(self) -> ColumnVector<'static> {
        self.into_owned_with_budget(None)
            .expect("unbounded into_owned cannot fail")
    }

    /// Estimates untracked heap bytes held by this column's arrays, bitmaps, and untracked buffers.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let data_bytes = for_flat_data!(
            &self.data,
            v => v.len().saturating_mul(core::mem::size_of_val(v.as_slice().first().unwrap_or(&Default::default()))),
            {
                match &self.data {
                    ColumnData::StringView { views, buffers } => views
                        .len()
                        .saturating_mul(16)
                        .saturating_add(buffers.untracked_bytes()),
                    ColumnData::Dictionary { keys, values } => keys
                        .estimated_bytes()
                        .saturating_add(values.estimated_bytes()),
                    ColumnData::Constant { .. } => 0,
                    ColumnData::Variant(v) => v.estimated_bytes(),
                    ColumnData::Struct { fields, .. } => fields
                        .iter()
                        .map(|(_, f)| f.estimated_bytes())
                        .fold(0usize, usize::saturating_add),
                    ColumnData::List { offsets, values } => offsets
                        .len()
                        .saturating_mul(4)
                        .saturating_add(values.estimated_bytes()),
                    _ => unreachable!(),
                }
            }
        );
        let val_bytes = self.validity.as_ref().map_or(0, |bm| bm.words().len() * 8);
        let abs_bytes = self.absent.as_deref().map_or(0, |bm| bm.words().len() * 8);
        data_bytes
            .saturating_add(val_bytes)
            .saturating_add(abs_bytes)
    }

    /// Returns total bytes held in budget-tracked owned buffers attached to this column.
    #[cfg(feature = "engine-vec")]
    #[must_use]
    pub(crate) fn tracked_buffer_bytes(&self) -> usize {
        match &self.data {
            ColumnData::StringView { buffers, .. } => buffers.tracked_bytes(),
            ColumnData::Variant(vc) => vc.buffers.tracked_bytes(),
            ColumnData::Dictionary { values, .. } => values.tracked_buffer_bytes(),
            ColumnData::Struct { fields, .. } => fields
                .iter()
                .map(|(_, f)| f.tracked_buffer_bytes())
                .fold(0usize, usize::saturating_add),
            ColumnData::List { values, .. } => values.tracked_buffer_bytes(),
            _ => 0,
        }
    }

    fn row_scalar(&self, row: usize, typed: bool) -> ScalarValue {
        if !self.is_valid(row) {
            return if self.is_absent(row) {
                ScalarValue::Absent
            } else {
                ScalarValue::Null
            };
        }
        match &self.data {
            ColumnData::FlatI32(v) => match (typed, &self.logical_type) {
                (true, LogicalType::Date32) => ScalarValue::Date32(v[row]),
                (true, &LogicalType::Decimal { precision, scale }) => ScalarValue::Decimal128 {
                    value: i128::from(v[row]),
                    precision,
                    scale,
                },
                _ => ScalarValue::Int32(v[row]),
            },
            ColumnData::FlatI64(v) => match (typed, &self.logical_type) {
                (true, &LogicalType::Timestamp64 { unit, tz_id }) => ScalarValue::Timestamp64 {
                    ticks: v[row],
                    tz_id,
                    unit,
                },
                (true, &LogicalType::Decimal { precision, scale }) => ScalarValue::Decimal128 {
                    value: i128::from(v[row]),
                    precision,
                    scale,
                },
                _ => ScalarValue::Int64(v[row]),
            },
            ColumnData::FlatU64(v) => ScalarValue::UInt64(v[row]),
            ColumnData::FlatI128(v) => match (typed, &self.logical_type) {
                (true, &LogicalType::Decimal { precision, scale }) => ScalarValue::Decimal128 {
                    value: v[row],
                    precision,
                    scale,
                },
                _ => ScalarValue::Int128(v[row]),
            },
            ColumnData::FlatF64(v) => ScalarValue::Float64(v[row]),
            ColumnData::FlatBool(v) => ScalarValue::Bool(v[row] != 0),
            ColumnData::StringView { views, buffers } => {
                let bytes = views[row].as_bytes(buffers.as_slice());
                if matches!(self.logical_type, LogicalType::Binary) {
                    ScalarValue::Binary(bytes.to_vec())
                } else {
                    ScalarValue::Utf8(String::from_utf8_lossy(bytes).into_owned())
                }
            }
            ColumnData::Dictionary { keys, values } => values.row_scalar(keys.get(row), typed),
            ColumnData::Constant { value, .. } => value.clone(),
            ColumnData::Variant(v) if typed => v.slice_row_typed_scalar(row),
            ColumnData::Variant(v) => v.slice_row_scalar(row),
            ColumnData::Struct { fields, .. } => ScalarValue::Struct(
                fields
                    .iter()
                    .map(|(n, f)| (n.clone(), f.row_scalar(row, typed)))
                    .collect(),
            ),
            ColumnData::List { offsets, values } => {
                let (s, e) = (offsets[row] as usize, offsets[row + 1] as usize);
                ScalarValue::List((s..e).map(|i| values.row_scalar(i, typed)).collect())
            }
        }
    }

    /// Materializes physical row `row` as an owned [`ScalarValue`].
    #[inline]
    #[must_use]
    pub fn slice_row_scalar(&self, row: usize) -> ScalarValue {
        self.row_scalar(row, false)
    }

    /// Materializes physical row `row` as a lossless logical [`ScalarValue`].
    #[inline]
    #[must_use]
    pub fn slice_row_typed_scalar(&self, row: usize) -> ScalarValue {
        self.row_scalar(row, true)
    }
}
