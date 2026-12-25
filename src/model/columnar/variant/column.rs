//! Columnar Parquet VARIANT storage ([`VariantColumn`]) and shared/per-row metadata ([`VariantMeta`]).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use super::super::hash::hash_null_key;
use super::super::vector;
use super::super::{
    BudgetAccount, BufferBacking, BufferBackingList, MAX_BUFFER_CHUNK_BYTES, ScalarValue,
    StringView,
};
use super::promote::pad_slice;
use super::{VARIANT_EMPTY_METADATA, VARIANT_NULL_BYTE, VariantRef};

/// Parquet VARIANT v1 metadata storage for [`VariantColumn`]: either one shared dictionary
/// across all rows (`O(1)` `Arc::ptr_eq` uniform fast path) or per-row views enabling `O(rows)`
/// zero-rewrite heterogeneous merges without recursive `field_id` remapping.
#[derive(Debug, Clone)]
pub enum VariantMeta {
    /// Uniform Parquet VARIANT v1 metadata dictionary shared by every row in the column.
    Shared(Arc<[u8]>),
    /// Per-row Parquet VARIANT v1 metadata slices backed by shared metadata buffers.
    PerRow {
        /// One [`StringView`] per row resolving to that row's Parquet VARIANT v1 metadata.
        views: Vec<StringView>,
        /// Shared owned buffers storing distinct out-of-line (`> 12 B`) metadata dictionaries.
        buffers: BufferBackingList<'static>,
    },
}

impl Default for VariantMeta {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

#[inline]
fn intern_meta_view(meta: &[u8], buffers: &mut BufferBackingList<'static>) -> StringView {
    let m = if meta.is_empty() {
        &VARIANT_EMPTY_METADATA[..]
    } else {
        meta
    };
    StringView::try_new_inline(m).unwrap_or_else(|| {
        if let Some(pos) = buffers
            .as_slice()
            .iter()
            .enumerate()
            .rev()
            .take(8)
            .find_map(|(i, b)| (b.as_slice() == m).then_some(i as u32))
        {
            return StringView::new_outline(m, pos, 0);
        }
        let idx = buffers.push(BufferBacking::from_vec(m.to_vec()));
        StringView::new_outline(m, idx, 0)
    })
}

impl VariantMeta {
    /// Creates uniform empty Parquet VARIANT v1 metadata (`[0x01, 0x00, 0x00]`).
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self::Shared(Arc::from(&VARIANT_EMPTY_METADATA[..]))
    }

    /// Wraps a uniform Parquet VARIANT v1 metadata blob (substituting empty metadata if empty).
    #[inline]
    #[must_use]
    pub fn from_shared(meta: impl Into<Arc<[u8]>>) -> Self {
        let arc: Arc<[u8]> = meta.into();
        if arc.is_empty() {
            Self::empty()
        } else {
            Self::Shared(arc)
        }
    }

    /// Returns the Parquet VARIANT v1 metadata bytes governing physical `row`.
    #[inline]
    #[must_use]
    pub fn meta_for_row(&self, row: usize) -> &[u8] {
        match self {
            Self::Shared(arc) => arc.as_ref(),
            Self::PerRow { views, buffers } => {
                views.get(row).map_or(&VARIANT_EMPTY_METADATA[..], |sv| {
                    sv.as_bytes(buffers.as_slice())
                })
            }
        }
    }

    /// Returns `true` when all rows share a single uniform metadata dictionary.
    #[inline]
    #[must_use]
    pub const fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }

    fn push_per_row_view(
        views: &mut Vec<StringView>,
        buffers: &mut BufferBackingList<'static>,
        other: &VariantMeta,
        other_rows: usize,
    ) {
        match other {
            Self::Shared(b) => {
                let sv = intern_meta_view(b, buffers);
                views.resize(views.len() + other_rows, sv);
            }
            Self::PerRow {
                views: ov,
                buffers: ob,
            } => StringView::append_shifted_views(
                views,
                buffers,
                &ov[..other_rows.min(ov.len())],
                ob,
            ),
        }
    }

    /// Appends one row's metadata `meta` onto `self` (currently covering `self_rows`).
    #[inline(never)]
    pub fn push_row_meta(&mut self, self_rows: usize, meta: &[u8]) {
        let m = if meta.is_empty() {
            &VARIANT_EMPTY_METADATA[..]
        } else {
            meta
        };
        if let Self::Shared(a) = &*self {
            if a.as_ref() == m || m == VARIANT_EMPTY_METADATA {
                return;
            }
            if self_rows == 0 || a.as_ref() == VARIANT_EMPTY_METADATA {
                *self = Self::from_shared(m);
                return;
            }
        }
        if self_rows == 0 {
            *self = Self::from_shared(m);
            return;
        }
        let (views, buffers) = self.ensure_per_row(self_rows);
        views.push(intern_meta_view(m, buffers));
    }

    fn ensure_per_row(
        &mut self,
        self_rows: usize,
    ) -> (&mut Vec<StringView>, &mut BufferBackingList<'static>) {
        if let Self::Shared(a) = self {
            let mut buffers = BufferBackingList::Empty;
            let sv_a = intern_meta_view(a, &mut buffers);
            *self = Self::PerRow {
                views: vec![sv_a; self_rows],
                buffers,
            };
        }
        match self {
            Self::PerRow { views, buffers } => (views, buffers),
            Self::Shared(_) => unreachable!(),
        }
    }

    /// Appends metadata for `other_rows` onto `self` (currently covering `self_rows`).
    ///
    /// Takes an O(1) `Arc::ptr_eq` / equality fast path when uniform and transitions in O(rows)
    /// to [`VariantMeta::PerRow`] on heterogeneous merges without rewriting object field IDs.
    pub fn append(&mut self, self_rows: usize, other: &Self, other_rows: usize) {
        if other_rows == 0 {
            return;
        }
        if let (Self::Shared(a), Self::Shared(b)) = (&*self, other) {
            if Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref() || b.as_ref() == VARIANT_EMPTY_METADATA
            {
                return;
            }
            if self_rows == 0 || a.as_ref() == VARIANT_EMPTY_METADATA {
                *self = Self::Shared(Arc::clone(b));
                return;
            }
        }
        if self_rows == 0 {
            *self = other.clone();
            return;
        }
        let (views, buffers) = self.ensure_per_row(self_rows);
        Self::push_per_row_view(views, buffers, other, other_rows);
    }

    /// Compacts per-row metadata against `sel` (O(1) no-op for `Shared`).
    pub(crate) fn compact_by_sel(&mut self, sel: &[u32]) {
        if let Self::PerRow { views, .. } = self {
            vector::compact_vec_by_sel(views, sel);
        }
    }

    pub(crate) fn pad_null_rows(&mut self, null_len: usize, null_first: bool) {
        if let Self::PerRow { views, .. } = self {
            let empty_sv = StringView::new_inline(&VARIANT_EMPTY_METADATA);
            *views = pad_slice(views, empty_sv, null_len, null_first);
        }
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        match self {
            Self::Shared(a) => a.len(),
            Self::PerRow { views, buffers } => views
                .len()
                .saturating_mul(16)
                .saturating_add(buffers.untracked_bytes()),
        }
    }
}

/// Parquet VARIANT v1 columnar array stored inside [`ColumnData::Variant`], owning its own
/// metadata ([`VariantMeta`]) and backing buffers ([`BufferBackingList`]).
#[derive(Debug, Clone)]
pub struct VariantColumn<'src> {
    /// Parquet VARIANT v1 metadata dictionary (`Shared` uniform fast path or `PerRow`).
    pub metadata: VariantMeta,
    /// Per-row Parquet VARIANT v1 binary values backed by [`Self::buffers`].
    pub values: Vec<StringView>,
    /// Per-column backing buffers referenced by out-of-line [`StringView`] values.
    pub buffers: BufferBackingList<'src>,
}

impl Default for VariantColumn<'_> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<'src> VariantColumn<'src> {
    /// Returns the inline 1-byte Parquet VARIANT v1 `null` [`StringView`].
    #[inline]
    #[must_use]
    pub fn null_view() -> StringView {
        StringView::new_inline(&[VARIANT_NULL_BYTE])
    }

    /// Creates an empty [`VariantColumn`] with minimal empty metadata `[0x01, 0x00, 0x00]`.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Creates an empty [`VariantColumn`] with reserved row capacity and minimal metadata.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            metadata: VariantMeta::empty(),
            values: Vec::with_capacity(capacity),
            buffers: BufferBackingList::Empty,
        }
    }

    /// Creates a [`VariantColumn`] from uniform `metadata`, `values`, and per-column `buffers`.
    #[inline]
    #[must_use]
    pub fn from_parts(
        metadata: impl Into<Arc<[u8]>>,
        values: Vec<StringView>,
        buffers: BufferBackingList<'src>,
    ) -> Self {
        Self {
            metadata: VariantMeta::from_shared(metadata),
            values,
            buffers,
        }
    }

    /// Creates a [`VariantColumn`] from explicit [`VariantMeta`], `values`, and `buffers`.
    #[inline]
    #[must_use]
    pub fn from_meta_parts(
        metadata: VariantMeta,
        values: Vec<StringView>,
        buffers: BufferBackingList<'src>,
    ) -> Self {
        Self {
            metadata,
            values,
            buffers,
        }
    }

    crate::model::ref_getters! {
        /// Returns the number of physical rows stored in this column.
        fn len -> usize = |s| s.values.len();
        /// Returns `true` if this column contains zero physical rows.
        fn is_empty -> bool = |s| s.values.is_empty();
    }

    /// Returns the Parquet VARIANT v1 metadata slice governing physical `row`.
    #[inline]
    #[must_use]
    pub fn meta_for_row(&self, row: usize) -> &[u8] {
        self.metadata.meta_for_row(row)
    }

    /// Appends a NULL variant row with empty metadata.
    #[inline]
    pub(crate) fn push_null_row(&mut self) {
        self.metadata
            .push_row_meta(self.values.len(), &VARIANT_EMPTY_METADATA);
        self.values.push(Self::null_view());
    }

    /// Returns a zero-allocation [`VariantRef`] cursor for physical row `row`.
    #[inline]
    #[must_use]
    pub fn value_ref(&self, row: usize) -> Option<VariantRef<'_>> {
        VariantRef::decode(
            self.metadata.meta_for_row(row),
            self.values.get(row)?.as_bytes(self.buffers.as_slice()),
        )
    }

    /// Returns the raw VARIANT value byte slice for physical row `row`.
    #[inline]
    #[must_use]
    pub fn raw_value(&self, row: usize) -> &[u8] {
        self.values
            .get(row)
            .map_or(&[], |sv| sv.as_bytes(self.buffers.as_slice()))
    }

    #[inline]
    fn row_scalar_inner(&self, row: usize, typed: bool) -> ScalarValue {
        let raw = self.raw_value(row);
        VariantRef::decode(self.metadata.meta_for_row(row), raw)
            .map_or(ScalarValue::Null, |v| v.to_scalar(raw, typed))
    }

    /// Materializes a valid row `row` as a [`ScalarValue`].
    #[inline]
    #[must_use]
    pub fn slice_row_scalar(&self, row: usize) -> ScalarValue {
        self.row_scalar_inner(row, false)
    }

    /// Materializes a valid row `row` preserving logical metadata (`Date32`/`Timestamp64`/`Decimal128`).
    #[inline]
    #[must_use]
    pub fn slice_row_typed_scalar(&self, row: usize) -> ScalarValue {
        self.row_scalar_inner(row, true)
    }

    /// Hashes a valid row `row` in the unified cross-type hash space without allocating.
    #[inline]
    #[must_use]
    pub fn hash_valid_row(&self, row: usize, seed: u64) -> u64 {
        self.value_ref(row)
            .map_or_else(|| hash_null_key(seed), |v| v.hash(seed))
    }

    /// Appends all rows from `other` into `self` with zero recursive `field_id` remapping.
    pub fn append(&mut self, other: &VariantColumn<'src>) {
        self.metadata
            .append(self.values.len(), &other.metadata, other.values.len());
        StringView::append_shifted_views(
            &mut self.values,
            &mut self.buffers,
            &other.values,
            &other.buffers,
        );
    }

    /// Converts all borrowed backing buffers into owned `'static` buffers.
    #[must_use]
    pub fn into_owned_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<VariantColumn<'static>> {
        Some(VariantColumn {
            metadata: self.metadata,
            values: self.values,
            buffers: self.buffers.into_owned_with_budget(budget)?,
        })
    }

    pub(crate) fn compact_by_sel(&mut self, sel: &[u32]) {
        vector::compact_vec_by_sel(&mut self.values, sel);
        self.metadata.compact_by_sel(sel);
    }

    pub(crate) fn clear_for_reuse(&mut self) {
        self.values.clear();
        self.buffers.clear();
        self.metadata = VariantMeta::empty();
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        self.metadata
            .estimated_bytes()
            .saturating_add(self.values.len().saturating_mul(16))
            .saturating_add(self.buffers.untracked_bytes())
    }
}

pub(super) fn flush_pack_buf<'src>(
    pack_buf: &mut Vec<u8>,
    dst_bufs: &mut BufferBackingList<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> bool {
    if pack_buf.is_empty() {
        return true;
    }
    let Some(bk) = BufferBacking::from_vec_with_budget(core::mem::take(pack_buf), budget) else {
        return false;
    };
    let _ = dst_bufs.push(bk);
    true
}

/// Interns one encoded VARIANT value slice into an inline [`StringView`] (`<= 12 B`) or appends it
/// into `pack_buf`, flushing `pack_buf` onto `dst_bufs` whenever it would exceed
/// [`MAX_BUFFER_CHUNK_BYTES`].
#[inline]
pub(crate) fn pack_variant_view<'src>(
    encoded: &[u8],
    pack_buf: &mut Vec<u8>,
    dst_bufs: &mut BufferBackingList<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Option<StringView> {
    if let Some(inline) = StringView::try_new_inline(encoded) {
        return Some(inline);
    }
    if encoded.len() > MAX_BUFFER_CHUNK_BYTES {
        return None;
    }
    if !pack_buf.is_empty()
        && pack_buf.len().saturating_add(encoded.len()) > MAX_BUFFER_CHUNK_BYTES
        && !flush_pack_buf(pack_buf, dst_bufs, budget)
    {
        return None;
    }
    let buf_idx = u32::try_from(dst_bufs.len()).ok()?;
    let off = u32::try_from(pack_buf.len()).ok()?;
    pack_buf.extend_from_slice(encoded);
    Some(StringView::new_outline(encoded, buf_idx, off))
}
