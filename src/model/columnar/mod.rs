//! Arrow-compatible columnar data model (`no_std + alloc`, Miri-verified).
//!
//! Provides fixed-size 2,048-row [`VectorBatch`] chunks, zero-copy [`BufferBacking`] slices backed
//! by budget-tracked [`TrackedBuf`] allocations, relocatable 16-byte [`StringView`] values,
//! LSB-ordered [`ValidityBitmap`]s, format-agnostic [`ScanPredicate`] evaluation and statistics
//! pruning, and seeded hashing/sortable encodings.

#[cfg(feature = "__columnar")]
mod batch;
#[cfg(feature = "__columnar")]
mod bitmap;
#[cfg(feature = "__columnar")]
pub(crate) mod decoded;
#[cfg(feature = "__columnar")]
mod dynamic_filter;
pub(crate) mod encoding;
#[doc(hidden)]
pub mod hash;
#[cfg(feature = "__columnar")]
mod morsel;
#[cfg(feature = "__columnar")]
pub(crate) mod parse_num;
#[cfg(feature = "__columnar")]
mod predicate;
#[cfg(feature = "__columnar")]
mod project_sink;
#[cfg(feature = "__columnar")]
mod string_view;
#[cfg(feature = "__columnar")]
#[allow(rustdoc::broken_intra_doc_links)]
mod variant;
#[cfg(feature = "__columnar")]
mod vector;

#[cfg(feature = "__columnar")]
use alloc::boxed::Box;
#[cfg(feature = "__columnar")]
use alloc::string::String;
#[cfg(feature = "__columnar")]
use alloc::sync::Arc;
#[cfg(feature = "__columnar")]
use alloc::vec::Vec;
#[cfg(feature = "__columnar")]
use core::fmt;
#[cfg(feature = "__columnar")]
use core::ops::Range;

#[cfg(feature = "__columnar")]
pub use batch::{BatchSeq, OutlierRows, OwnedBatch, VectorBatch};
#[cfg(feature = "__columnar")]
pub use bitmap::ValidityBitmap;
#[cfg(feature = "__columnar")]
#[allow(unused_imports)]
pub(crate) use decoded::{DecodedSlice, EncodingMap, PhysData};
#[cfg(feature = "__columnar")]
pub use dynamic_filter::{
    DynamicFilter, DynamicFilterConfig, DynamicFilterTier, SelectivityGate,
    apply_dynamic_filters_to_batch,
};
#[cfg(feature = "__columnar")]
#[allow(unused_imports)]
pub(crate) use dynamic_filter::{
    SELECTIVITY_WINDOW, Sbbf256, TIER1_MAX_DENSE_SPAN, TIER1_MAX_KEYS, TIER2_MAX_KEYS,
    TIER3_MAX_KEYS, eval_between_is_tautology, intersect_dict_bitset, ln_f64, prefetch_read,
};
#[allow(unused_imports)]
pub(crate) use hash::{DEFAULT_HASH_SEED, mersenne_residue_u64};
#[doc(hidden)]
pub use hash::{
    MERSENNE_P, cmp_i64_f64, cmp_u64_f64, mersenne_residue_decimal128, mersenne_residue_f64,
    mersenne_residue_i64,
};
#[cfg(feature = "__columnar")]
#[doc(hidden)]
pub use hash::{hash_numeric_decimal128, hash_numeric_f64, hash_numeric_i64, hash_numeric_u64};
#[cfg(feature = "__columnar")]
#[allow(unused_imports)]
pub(crate) use morsel::impl_format_morsel_source;
#[cfg(feature = "__columnar")]
pub use morsel::{BatchSliceSource, DynMorselCursor, DynMorselSource, MorselSource};
#[cfg(feature = "__columnar")]
pub use predicate::{
    CmpOp, ColumnPredicate, ColumnStats, DynamicFilterSlot, IndexStats, PredicateOp, PruningStats,
    ScanPredicate, TableStats, eval_column_predicate,
};
#[cfg(feature = "__columnar")]
#[allow(unused_imports)]
pub(crate) use predicate::{cmp_decimal_vs_f64, cmp_decimal128_exact, eval_stats_may_match};
#[cfg(feature = "__columnar")]
pub use project_sink::{
    ColSpec, ColumnarProjectSink, ColumnarProjectState, Duplicates, ProjectRegs, ProjectionPlan,
};
#[cfg(feature = "__columnar")]
#[allow(unused_imports)]
pub(crate) use string_view::MAX_BUFFER_CHUNK_BYTES;
#[cfg(feature = "__columnar")]
pub use string_view::{BufIdxRemap, StringView};
#[cfg(feature = "__columnar")]
#[doc(hidden)]
pub use variant::encode_variant_metadata;
#[cfg(feature = "__columnar")]
#[allow(unused_imports)]
pub(crate) use variant::*;
#[cfg(feature = "__columnar")]
pub use variant::{
    NumericDriftMode, VARIANT_EMPTY_METADATA, VariantArrayRef, VariantColumn, VariantMeta,
    VariantMetadataBuilder, VariantObjectRef, VariantRef, VariantSubtreeEncoder, merge_and_promote,
    variant_enc,
};
#[cfg(feature = "__columnar")]
pub use vector::{ColumnData, ColumnVector, DictKeys};

/// Default row capacity for vectorized morsel batches.
pub const BATCH_SIZE: usize = 2048;

/// Memory-budget accounting hook for [`TrackedBuf`] reservations.
///
/// Defined in `crate::model::columnar` so higher modules (such as `crate::engine::BudgetPool`) can
/// attach memory reservations to owned buffers without creating an upward module dependency.
pub trait BudgetAccount: Send + Sync {
    /// Atomically reserves `bytes`, returning `true` on success or `false` if the budget would be
    /// exceeded.
    fn try_reserve(&self, bytes: usize) -> bool;

    /// Releases `bytes` previously reserved for a [`TrackedBuf`].
    fn release(&self, bytes: usize);
}

#[cfg(feature = "__columnar")]
enum TrackedData {
    Owned(Vec<u8>),
    Shared(Arc<[u8]>),
    Static(&'static [u8]),
    Foreign(Arc<dyn AsRef<[u8]> + Send + Sync>),
}

#[cfg(feature = "__columnar")]
impl TrackedData {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Shared(s) => s,
            Self::Static(s) => s,
            Self::Foreign(f) => f.as_ref().as_ref(),
        }
    }
}

/// Owned, shared, or static byte buffer with optional exact 1:1 memory-budget release on final
/// [`Arc`] drop.
///
/// Stores a `Vec<u8>`, shared `Arc<[u8]>`, or `'static` slice directly (enabling zero-copy Arrow
/// IPC / mmap slicing without extra copies) and invokes [`BudgetAccount::release`] with the exact
/// `reserved` byte count when dropped.
#[cfg(feature = "__columnar")]
pub struct TrackedBuf {
    data: TrackedData,
    reserved: usize,
    acct: Option<Arc<dyn BudgetAccount>>,
}

#[cfg(feature = "__columnar")]
impl fmt::Debug for TrackedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrackedBuf")
            .field("len", &self.data.as_slice().len())
            .field("reserved", &self.reserved)
            .field("tracked", &self.acct.is_some())
            .finish()
    }
}

#[cfg(feature = "__columnar")]
impl TrackedBuf {
    /// Wraps `data` in an untracked [`TrackedBuf`] (`reserved == 0`).
    #[inline]
    #[must_use]
    pub const fn new(data: Vec<u8>) -> Self {
        Self {
            data: TrackedData::Owned(data),
            reserved: 0,
            acct: None,
        }
    }

    /// Wraps a shared `Arc<[u8]>` slice in an untracked [`TrackedBuf`] for zero-copy slicing.
    #[inline]
    #[must_use]
    pub const fn from_shared(data: Arc<[u8]>) -> Self {
        Self {
            data: TrackedData::Shared(data),
            reserved: 0,
            acct: None,
        }
    }

    /// Wraps a `'static` byte slice in an untracked [`TrackedBuf`] with zero heap allocation.
    #[inline]
    #[must_use]
    pub const fn from_static(data: &'static [u8]) -> Self {
        Self {
            data: TrackedData::Static(data),
            reserved: 0,
            acct: None,
        }
    }

    /// Wraps a foreign byte-buffer owner (e.g. an Arrow C-Data FFI release guard) in an
    /// untracked [`TrackedBuf`] without copying its bytes.
    #[inline]
    #[must_use]
    pub fn from_foreign(owner: Arc<dyn AsRef<[u8]> + Send + Sync>) -> Self {
        Self {
            data: TrackedData::Foreign(owner),
            reserved: 0,
            acct: None,
        }
    }

    /// Wraps a foreign byte-buffer owner together with an exact `reserved` byte count released to
    /// `acct` on final [`Arc`] drop.
    #[inline]
    #[must_use]
    pub fn from_foreign_with_budget(
        owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
        reserved: usize,
        acct: Arc<dyn BudgetAccount>,
    ) -> Self {
        Self {
            data: TrackedData::Foreign(owner),
            reserved,
            acct: Some(acct),
        }
    }

    /// Wraps `data` together with an exact `reserved` byte count to be released to `acct` on drop.
    ///
    /// Shrinks excess vector capacity only when `data.capacity() > data.len() + data.len() / 4`
    /// so small over-allocations avoid unnecessary reallocation copies.
    #[inline]
    #[must_use]
    pub fn with_budget(mut data: Vec<u8>, reserved: usize, acct: Arc<dyn BudgetAccount>) -> Self {
        if data.capacity() > data.len().saturating_add(data.len() / 4) {
            data.shrink_to_fit();
        }
        Self {
            data: TrackedData::Owned(data),
            reserved,
            acct: Some(acct),
        }
    }

    crate::model::ref_getters! {
        /// Returns the underlying byte slice.
        fn as_slice -> &[u8] = |s| s.data.as_slice();
        /// Returns the byte length of the buffer.
        fn len -> usize = |s| s.data.as_slice().len();
        /// Returns `true` if the buffer has length `0`.
        fn is_empty -> bool = |s| s.data.as_slice().is_empty();
        /// Returns the byte count released to the attached [`BudgetAccount`] on drop.
        fn reserved_bytes -> usize = |s| s.reserved;
        /// Returns the attached [`BudgetAccount`], if any.
        fn budget_account -> Option<&Arc<dyn BudgetAccount>> = |s| s.acct.as_ref();
    }
}

#[cfg(feature = "__columnar")]
impl Drop for TrackedBuf {
    fn drop(&mut self) {
        if let Some(acct) = &self.acct {
            acct.release(self.reserved);
        }
    }
}

/// Zero-copy borrowed or shared budget-tracked backing buffer for [`StringView`] columns.
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone)]
pub enum BufferBacking<'src> {
    /// Borrowed slice pointing directly into an immutable input buffer.
    Borrowed(&'src [u8]),
    /// Shared sub-slice of a budget-tracked owned [`TrackedBuf`].
    Owned {
        /// Shared owner keeping the underlying bytes alive.
        buf: Arc<TrackedBuf>,
        /// Byte start offset within `buf`.
        offset: usize,
        /// Byte length of this view within `buf`.
        len: usize,
    },
}

#[cfg(feature = "__columnar")]
const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<TrackedBuf>();
    assert_send_sync::<TimezoneTable>();
    assert_send_sync::<BufferBacking<'static>>();
    assert_send_sync::<BufferBackingList<'static>>();
};

#[cfg(feature = "__columnar")]
impl<'src> BufferBacking<'src> {
    /// Creates an owned backing buffer from a `Vec<u8>`.
    #[inline]
    #[must_use]
    pub fn from_vec(data: Vec<u8>) -> Self {
        let len = data.len();
        Self::Owned {
            buf: Arc::new(TrackedBuf::new(data)),
            offset: 0,
            len,
        }
    }

    /// Creates an owned backing buffer covering all of `buf`.
    #[inline]
    #[must_use]
    pub fn from_tracked(buf: Arc<TrackedBuf>) -> Self {
        let len = buf.len();
        Self::Owned {
            buf,
            offset: 0,
            len,
        }
    }

    /// Wraps a foreign byte-buffer `owner` (such as an Arrow C-Data release handle) zero-copy,
    /// reserving its byte length against `budget` when provided and non-empty.
    ///
    /// Returns `None` if `budget` denies the reservation.
    #[inline]
    #[must_use]
    pub fn from_foreign(
        owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<Self> {
        let len = owner.as_ref().as_ref().len();
        if let Some(acct) = budget
            && len > 0
        {
            if !acct.try_reserve(len) {
                return None;
            }
            Some(Self::from_tracked(Arc::new(
                TrackedBuf::from_foreign_with_budget(owner, len, Arc::clone(acct)),
            )))
        } else {
            Some(Self::from_tracked(Arc::new(TrackedBuf::from_foreign(
                owner,
            ))))
        }
    }

    crate::model::ref_getters! {
        /// Returns the visible byte slice for this buffer.
        fn as_slice -> &[u8] = |s| match s {
            Self::Borrowed(b) => b,
            Self::Owned { buf, offset, len } => &buf.as_slice()[*offset..*offset + *len],
        };
        /// Returns the attached [`BudgetAccount`] for an owned tracked buffer, or `None` for
        /// borrowed or untracked buffers.
        fn budget_account -> Option<&Arc<dyn BudgetAccount>> = |s| match s {
            Self::Borrowed(_) => None,
            Self::Owned { buf, .. } => buf.budget_account(),
        };
    }

    /// Returns the byte length of this buffer view.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Borrowed(s) => s.len(),
            Self::Owned { len, .. } => *len,
        }
    }

    /// Returns `true` if this buffer view has length `0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns an `O(1)` zero-copy sub-slice covering `range`.
    ///
    /// # Panics
    /// Panics if `range.start > range.end` or `range.end > self.len()`.
    #[inline]
    #[must_use]
    pub fn slice(&self, range: Range<usize>) -> BufferBacking<'src> {
        assert!(
            range.start <= range.end && range.end <= self.len(),
            "BufferBacking::slice range {}..{} out of bounds for len {}",
            range.start,
            range.end,
            self.len()
        );
        match self {
            Self::Borrowed(s) => Self::Borrowed(&s[range]),
            Self::Owned { buf, offset, .. } => Self::Owned {
                buf: Arc::clone(buf),
                offset: *offset + range.start,
                len: range.end - range.start,
            },
        }
    }

    /// Creates an owned backing buffer from `data`, reserving its byte length against `budget`
    /// when provided and non-empty. Returns `None` if `budget` denies the reservation.
    #[inline]
    #[must_use]
    pub fn from_vec_with_budget(
        data: Vec<u8>,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<Self> {
        let len = data.len();
        if let Some(acct) = budget
            && len > 0
        {
            if !acct.try_reserve(len) {
                return None;
            }
            Some(Self::from_tracked(Arc::new(TrackedBuf::with_budget(
                data,
                len,
                Arc::clone(acct),
            ))))
        } else {
            Some(Self::from_vec(data))
        }
    }

    /// Converts a borrowed backing buffer into an owned `'static` buffer, reserving its byte length
    /// against `budget` when provided; already-owned buffers transfer with zero copies and keep
    /// their existing tracking.
    ///
    /// Returns `None` if `budget` denies the reservation.
    #[must_use]
    pub fn into_owned_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<BufferBacking<'static>> {
        match self {
            Self::Borrowed(s) => BufferBacking::from_vec_with_budget(s.to_vec(), budget),
            Self::Owned { buf, offset, len } => Some(BufferBacking::Owned { buf, offset, len }),
        }
    }

    /// Converts a borrowed backing buffer into an owned `'static` buffer; already-owned buffers
    /// transfer with zero copies.
    #[must_use]
    pub fn into_owned(self) -> BufferBacking<'static> {
        self.into_owned_with_budget(None).unwrap()
    }
}

/// Compact per-column backing-buffer list avoiding heap allocation for the 0- and 1-buffer cases.
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone, Default)]
pub enum BufferBackingList<'src> {
    /// Zero backing buffers (all values inline or empty).
    #[default]
    Empty,
    /// Single backing buffer stored inline without heap allocation.
    One(BufferBacking<'src>),
    /// Multiple backing buffers.
    Many(Vec<BufferBacking<'src>>),
}

#[cfg(feature = "__columnar")]
impl<'src> BufferBackingList<'src> {
    /// Creates an empty backing-buffer list.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::Empty
    }

    crate::model::ref_getters! {
        /// Returns the stored backing buffers as a contiguous slice.
        fn as_slice -> &[BufferBacking<'src>] = |s| match s {
            Self::Empty => &[],
            Self::One(b) => core::slice::from_ref(b),
            Self::Many(v) => v.as_slice(),
        };
        /// Returns the number of backing buffers.
        fn len -> usize = |s| s.as_slice().len();
        /// Returns `true` when zero backing buffers are held.
        fn is_empty -> bool = |s| s.len() == 0;
    }

    /// Appends `buf` and returns its Arrow-compatible `u32` buffer index.
    #[inline]
    pub fn push(&mut self, buf: BufferBacking<'src>) -> u32 {
        match self {
            Self::Empty => {
                *self = Self::One(buf);
                0
            }
            Self::One(_) => {
                let Self::One(first) = core::mem::take(self) else {
                    unreachable!()
                };
                *self = Self::Many(alloc::vec![first, buf]);
                1
            }
            Self::Many(v) => {
                let idx = u32::try_from(v.len()).expect("buffer index exceeds u32::MAX");
                assert!(idx <= i32::MAX as u32, "buffer index exceeds i32::MAX");
                v.push(buf);
                idx
            }
        }
    }

    /// Appends every buffer from `iter`.
    #[inline]
    pub fn extend<I: IntoIterator<Item = BufferBacking<'src>>>(&mut self, iter: I) {
        for buf in iter {
            let _ = self.push(buf);
        }
    }

    /// Clears all buffers while preserving any existing `Many` vector capacity for reuse.
    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::Many(v) => v.clear(),
            _ => *self = Self::Empty,
        }
    }

    /// Returns the buffer index of `arc` if already registered (by `Arc::ptr_eq`), or pushes it.
    #[inline]
    pub fn ensure_tracked(&mut self, arc: &Arc<TrackedBuf>) -> u32 {
        if let Some(i) = self.as_slice().iter().position(|b| {
            matches!(b, BufferBacking::Owned { buf, offset: 0, len } if Arc::ptr_eq(buf, arc) && *len == arc.len())
        }) {
            return i as u32;
        }
        self.push(BufferBacking::from_tracked(Arc::clone(arc)))
    }

    /// Converts all borrowed buffers into owned `'static` buffers, reserving against `budget`.
    #[must_use]
    pub fn into_owned_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<BufferBackingList<'static>> {
        match self {
            Self::Empty => Some(BufferBackingList::Empty),
            Self::One(b) => Some(BufferBackingList::One(b.into_owned_with_budget(budget)?)),
            Self::Many(v) => Some(BufferBackingList::Many(
                v.into_iter()
                    .map(|b| b.into_owned_with_budget(budget))
                    .collect::<Option<Vec<_>>>()?,
            )),
        }
    }

    /// Converts all borrowed buffers into owned `'static` buffers.
    #[must_use]
    pub fn into_owned(self) -> BufferBackingList<'static> {
        self.into_owned_with_budget(None)
            .expect("unbounded into_owned cannot fail")
    }

    #[inline]
    fn owned_bytes(&self, tracked: bool) -> usize {
        self.as_slice()
            .iter()
            .filter_map(|b| match b {
                BufferBacking::Owned { buf, len, .. }
                    if buf.budget_account().is_some() == tracked =>
                {
                    Some(*len)
                }
                _ => None,
            })
            .fold(0usize, usize::saturating_add)
    }

    #[inline]
    #[must_use]
    pub(crate) fn untracked_bytes(&self) -> usize {
        self.owned_bytes(false)
    }

    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn tracked_bytes(&self) -> usize {
        self.owned_bytes(true)
    }
}

#[cfg(feature = "__columnar")]
impl<'src> core::ops::Deref for BufferBackingList<'src> {
    type Target = [BufferBacking<'src>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

#[cfg(feature = "__columnar")]
impl<'src> From<Vec<BufferBacking<'src>>> for BufferBackingList<'src> {
    #[inline]
    fn from(mut v: Vec<BufferBacking<'src>>) -> Self {
        match v.len() {
            0 => Self::Empty,
            1 => Self::One(v.pop().unwrap()),
            _ => Self::Many(v),
        }
    }
}

/// Resolution unit for [`LogicalType::Timestamp64`].
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TimeUnit {
    /// Whole seconds since Unix epoch.
    Second = 0,
    /// Milliseconds since Unix epoch.
    Millisecond = 1,
    /// Microseconds since Unix epoch.
    Microsecond = 2,
    /// Nanoseconds since Unix epoch.
    Nanosecond = 3,
}

#[cfg(feature = "__columnar")]
impl TimeUnit {
    /// Number of ticks per second for this resolution unit.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn ticks_per_sec(self) -> i128 {
        match self {
            Self::Second => 1,
            Self::Millisecond => 1_000,
            Self::Microsecond => 1_000_000,
            Self::Nanosecond => 1_000_000_000,
        }
    }

    /// Converts `ticks` from `self` resolution to `dst` resolution with checked overflow.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn convert_ticks(self, ticks: i64, dst: Self) -> Option<i64> {
        if self == dst {
            return Some(ticks);
        }
        let (st, dt) = (self.ticks_per_sec(), dst.ticks_per_sec());
        let t = i128::from(ticks);
        let scaled = if dt > st {
            t.checked_mul(dt / st)?
        } else {
            t.div_euclid(st / dt)
        };
        i64::try_from(scaled).ok()
    }
}

/// Converts `(ticks, unit)` into exact signed 128-bit nanoseconds since the Unix epoch without
/// overflow for any `i64` tick count.
#[cfg(feature = "__columnar")]
#[inline(always)]
#[must_use]
pub(crate) const fn timestamp_to_nanos(ticks: i64, unit: TimeUnit) -> i128 {
    (ticks as i128) * (1_000_000_000 / unit.ticks_per_sec())
}

/// Schema-level interned timezone name table for [`LogicalType::Timestamp64::tz_id`].
///
/// Preserves the `.sty`/Parquet/TOML convention:
/// - `0` ([`Self::NAIVE`]): naive / no timezone (`None`),
/// - `1` ([`Self::UTC`]): `"UTC"`,
/// - `>= 2`: index `(tz_id - 2)` into the table's custom zone names (e.g. `"America/New_York"`,
///   `"Europe/Zurich"`, `"+05:30"`).
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct TimezoneTable {
    timezones: Vec<Box<str>>,
    index: alloc::collections::BTreeMap<Box<str>, u16>,
}

#[cfg(feature = "__columnar")]
impl TimezoneTable {
    /// Reserved `tz_id` for naive timestamps (no timezone).
    pub const NAIVE: u16 = 0;
    /// Reserved `tz_id` for `"UTC"`.
    pub const UTC: u16 = 1;

    /// Creates an empty [`TimezoneTable`] (containing only the implicit `0 = naive` and `1 = UTC`
    /// entries).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            timezones: Vec::new(),
            index: alloc::collections::BTreeMap::new(),
        }
    }

    crate::model::ref_getters! {
        /// Returns custom timezone names indexed by `tz_id - 2`.
        fn as_slice -> &[Box<str>] = |s| s.timezones.as_slice();
        /// Returns the number of custom (`tz_id >= 2`) timezones stored in this table.
        fn len -> usize = |s| s.timezones.len();
        /// Returns `true` if no custom (`tz_id >= 2`) timezones are registered.
        fn is_empty -> bool = |s| s.timezones.is_empty();
    }

    /// Looks up the `tz_id` for `tz` without mutating the table.
    #[must_use]
    pub fn lookup(&self, tz: Option<&str>) -> Option<u16> {
        match tz {
            None | Some("") => Some(Self::NAIVE),
            Some("UTC") => Some(Self::UTC),
            Some(name) => self.index.get(name).copied(),
        }
    }

    /// Interns `tz`, returning its `tz_id`, or an error if all `65_534` custom slots are full.
    pub fn try_intern(&mut self, tz: Option<&str>) -> Result<u16, crate::model::SourceError> {
        if let Some(id) = self.lookup(tz) {
            return Ok(id);
        }
        let name = tz.unwrap_or("");
        let id = self
            .timezones
            .len()
            .checked_add(2)
            .and_then(|n| u16::try_from(n).ok())
            .ok_or_else(|| {
                crate::model::SourceError::new(
                    "timezone",
                    crate::model::SourceErrorKind::InvalidArgument,
                    "timezone table exceeded 65,534 custom entries",
                )
            })?;
        let boxed: Box<str> = Box::from(name);
        self.index.insert(boxed.clone(), id);
        self.timezones.push(boxed);
        Ok(id)
    }

    /// Interns `tz`, returning its `tz_id` (`0` for `None`/`""`, `1` for `"UTC"`, `>= 2` for named
    /// zones; falls back to [`Self::UTC`] if the 16-bit table is exhausted).
    pub fn intern(&mut self, tz: Option<&str>) -> u16 {
        self.try_intern(tz).unwrap_or(Self::UTC)
    }

    /// Resolves `tz_id` to its exact timezone string (`None` for `0` or an unregistered ID `>= 2`).
    #[must_use]
    pub fn resolve(&self, tz_id: u16) -> Option<&str> {
        match tz_id {
            Self::NAIVE => None,
            Self::UTC => Some("UTC"),
            id => self.timezones.get((id - 2) as usize).map(Box::as_ref),
        }
    }

    /// Resolves `tz_id` to its timezone string, falling back to `"UTC"` for any non-zero `tz_id`
    /// absent from this table (preserving legacy `tz_id != 0 => UTC` compatibility).
    #[must_use]
    pub fn resolve_or_utc(&self, tz_id: u16) -> Option<&str> {
        match tz_id {
            Self::NAIVE => None,
            Self::UTC => Some("UTC"),
            id => Some(
                self.timezones
                    .get((id - 2) as usize)
                    .map_or("UTC", Box::as_ref),
            ),
        }
    }
}

/// Logical type metadata attached to every [`ColumnVector`].
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LogicalType {
    /// Always-null column.
    Null,
    /// Boolean value (`false`/`true`).
    Bool,
    /// 32-bit signed integer.
    Int32,
    /// 64-bit signed integer.
    Int64,
    /// 64-bit unsigned integer.
    UInt64,
    /// IEEE-754 64-bit floating-point number.
    Float64,
    /// Fixed-point decimal backed by `i32` (`precision <= 9`), `i64` (`<= 18`), or `i128` (`<= 38`).
    Decimal {
        /// Total decimal digits (`1..=38`).
        precision: u8,
        /// Fractional scale (may be negative).
        scale: i8,
    },
    /// Days since the Unix epoch (`1970-01-01`).
    Date32,
    /// 64-bit timestamp ticks with unit and interned timezone identifier.
    Timestamp64 {
        /// Tick resolution.
        unit: TimeUnit,
        /// Interned timezone identifier (`0` = naive / no timezone).
        tz_id: u16,
    },
    /// UTF-8 string stored via [`StringView`].
    Utf8,
    /// Arbitrary binary byte string stored via [`StringView`].
    Binary,
    /// Dictionary-encoded column with `key_bits`-wide integer keys and `value_type` values.
    Dict {
        /// Key bit width (for example, `16` or `32`).
        key_bits: u8,
        /// Logical type of dictionary values.
        value_type: Box<LogicalType>,
    },
    /// Parquet VARIANT v1 semi-structured column owning its backing buffers.
    Variant,
    /// Fixed-schema nested struct column with named child fields.
    Struct(Arc<[(Box<str>, LogicalType)]>),
    /// Variable-length list column with Arrow-style `u32` offsets over child elements.
    List(Box<LogicalType>),
}

#[cfg(feature = "__columnar")]
impl LogicalType {
    /// Strips any wrapping [`LogicalType::Dict`] layers, returning the underlying value type.
    #[inline]
    #[must_use]
    pub fn unwrap_dict(&self) -> &Self {
        let mut cur = self;
        while let Self::Dict { value_type, .. } = cur {
            cur = value_type;
        }
        cur
    }

    /// Returns `true` for numeric types (`Int32`, `Int64`, `UInt64`, `Float64`, `Decimal`),
    /// unwrapping any dictionary encoding.
    #[inline]
    #[must_use]
    pub fn is_numeric(&self) -> bool {
        matches!(
            self.unwrap_dict(),
            Self::Int32 | Self::Int64 | Self::UInt64 | Self::Float64 | Self::Decimal { .. }
        )
    }
}

/// Owned compact scalar value for constants, predicates, statistics, and row materialization.
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ScalarValue {
    /// SQL/JSON `null`.
    Null,
    /// Missing / absent field value (distinct from `Null` in `Sq` and semi-structured projection).
    Absent,
    /// Boolean scalar.
    Bool(bool),
    /// 32-bit signed integer (also represents narrow `Decimal`).
    Int32(i32),
    /// 64-bit signed integer (also represents medium `Decimal`).
    Int64(i64),
    /// 64-bit unsigned integer.
    UInt64(u64),
    /// 128-bit signed integer.
    Int128(i128),
    /// Exact lossless 128-bit scaled decimal.
    Decimal128 {
        /// Unscaled 128-bit integer mantissa.
        value: i128,
        /// Total decimal precision (`1..=38`).
        precision: u8,
        /// Fractional decimal scale.
        scale: i8,
    },
    /// Days since Unix epoch (`1970-01-01`).
    Date32(i32),
    /// Lossless 64-bit timestamp with unit and interned timezone identifier.
    Timestamp64 {
        /// Ticks since Unix epoch in `unit`.
        ticks: i64,
        /// Interned timezone identifier (`0` = naive / no timezone).
        tz_id: u16,
        /// Tick resolution unit.
        unit: TimeUnit,
    },
    /// 64-bit IEEE-754 float.
    Float64(f64),
    /// Owned UTF-8 string.
    Utf8(String),
    /// Owned raw byte sequence.
    Binary(Vec<u8>),
    /// Owned length-prefixed Parquet VARIANT v1 payload (`[meta_len: u32 LE][metadata][value]`).
    /// Construct with [`ScalarValue::variant`] and inspect with [`ScalarValue::variant_parts`].
    Variant(Vec<u8>),
    /// Owned nested struct value preserving field names and values.
    Struct(Vec<(Box<str>, ScalarValue)>),
    /// Owned nested list of scalar elements.
    List(Vec<ScalarValue>),
}

#[cfg(feature = "__columnar")]
impl ScalarValue {
    /// Constructs a self-contained [`ScalarValue::Variant`] carrying Parquet VARIANT v1
    /// `metadata` and `value` bytes in length-prefixed framing (`[meta_len: u32 LE][meta][val]`).
    #[must_use]
    pub fn variant(metadata: &[u8], value: &[u8]) -> Self {
        let mut out = Vec::new();
        frame_variant_into(metadata, value, &mut out);
        Self::Variant(out)
    }

    crate::model::ref_getters! {
        /// Returns `(metadata, value)` slices if this scalar is a validly framed `Variant`.
        fn variant_parts -> Option<(&[u8], &[u8])> = |s| match s { Self::Variant(b) => decode_variant_framed(b), _ => None };
        /// Returns `true` if this scalar is [`ScalarValue::Null`].
        fn is_null -> bool = |s| matches!(s, Self::Null);
        /// Returns `true` if this scalar is [`ScalarValue::Absent`].
        fn is_absent -> bool = |s| matches!(s, Self::Absent);
        /// Returns `true` if this scalar is [`ScalarValue::Null`] or [`ScalarValue::Absent`].
        fn is_null_or_absent -> bool = |s| matches!(s, Self::Null | Self::Absent);
    }

    /// Borrows this scalar as a zero-allocation 24-byte `Copy` [`crate::model::value_view::ValueView`].
    #[must_use]
    pub(crate) fn as_view(&self) -> crate::model::value_view::ValueView<'_> {
        use crate::model::value_view::ValueView;
        match self {
            Self::Null => ValueView::Null,
            Self::Absent => ValueView::Absent,
            &Self::Bool(b) => ValueView::Bool(b),
            &Self::Int32(v) => ValueView::Int32(v),
            &Self::Int64(v) => ValueView::Int64(v),
            &Self::UInt64(v) => ValueView::UInt64(v),
            &Self::Int128(v) => ValueView::int128(v),
            &Self::Decimal128 {
                value,
                precision,
                scale,
            } => ValueView::decimal128(value, precision, scale),
            &Self::Date32(d) => ValueView::Date32(d),
            &Self::Timestamp64 { ticks, tz_id, unit } => {
                ValueView::Timestamp64 { ticks, unit, tz_id }
            }
            &Self::Float64(f) => ValueView::Float64(f),
            Self::Utf8(s) => ValueView::Utf8(s.as_bytes()),
            Self::Binary(b) => ValueView::Binary(b.as_slice()),
            Self::Variant(b) => ValueView::Variant(b.as_slice()),
            Self::List(items) => ValueView::List(items.as_slice()),
            Self::Struct(fields) => ValueView::Struct(fields.as_slice()),
        }
    }

    /// Maps this scalar value to its corresponding [`LogicalType`].
    #[inline]
    #[must_use]
    pub fn logical_type(&self) -> LogicalType {
        self.as_view().logical_type()
    }
}

/// Writes length-prefixed Parquet VARIANT v1 framing (`[meta_len: u32 LE][meta][val]`) into `out`.
#[cfg(feature = "__columnar")]
#[inline]
pub(crate) fn frame_variant_into(metadata: &[u8], value: &[u8], out: &mut Vec<u8>) {
    let meta = if metadata.is_empty() {
        &VARIANT_EMPTY_METADATA[..]
    } else {
        metadata
    };
    out.clear();
    out.reserve(4 + meta.len() + value.len());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(meta);
    out.extend_from_slice(value);
}

/// Widens two [`LogicalType`]s into their common supertype across heterogeneous rows/files.
#[cfg(feature = "__columnar")]
#[doc(hidden)]
pub fn widen_logical_type(cur: &LogicalType, next: &LogicalType) -> LogicalType {
    use LogicalType as L;
    const D20: L = L::Decimal {
        precision: 20,
        scale: 0,
    };
    const D38: L = L::Decimal {
        precision: 38,
        scale: 0,
    };
    let (a, b) = (cur.unwrap_dict(), next.unwrap_dict());
    if *a == L::Null {
        return b.clone();
    }
    if *b == L::Null || a == b {
        return a.clone();
    }
    let is_int = |t: &L| matches!(t, L::Int32 | L::Int64 | L::UInt64);
    let is_num = |t: &L| is_int(t) || matches!(t, L::Decimal { .. });
    match (a, b) {
        (L::Int32, L::Int64) | (L::Int64, L::Int32) => L::Int64,
        _ if (*a == L::Float64 && is_num(b)) || (*b == L::Float64 && is_num(a)) => L::Float64,
        _ if (is_int(a) || *a == D20) && (is_int(b) || *b == D20) => D20,
        _ if (is_int(a) || matches!(a, L::Decimal { scale: 0, .. }))
            && (is_int(b) || matches!(b, L::Decimal { scale: 0, .. })) =>
        {
            D38
        }
        _ => L::Variant,
    }
}

/// Coerces `val` to match a widened target [`LogicalType`] produced by [`widen_logical_type`].
#[cfg(feature = "__columnar")]
#[doc(hidden)]
pub fn coerce_scalar_to_type(ty: &LogicalType, val: ScalarValue) -> ScalarValue {
    use LogicalType as L;
    use ScalarValue as S;
    let iv = match val {
        S::Int32(n) => Some(i128::from(n)),
        S::Int64(n) => Some(i128::from(n)),
        S::UInt64(n) => Some(i128::from(n)),
        S::Decimal128 {
            value, scale: 0, ..
        } => Some(value),
        _ => None,
    };
    match (ty, iv) {
        (L::Int64, Some(n)) if matches!(val, S::Int32(_)) => S::Int64(n as i64),
        (L::Float64, Some(n)) if !matches!(val, S::Decimal128 { .. }) => S::Float64(n as f64),
        (
            &L::Decimal {
                precision,
                scale: 0,
            },
            Some(value),
        ) => S::Decimal128 {
            value,
            precision,
            scale: 0,
        },
        _ => val,
    }
}

/// Policy governing how fixed-schema stream exporters (e.g. Arrow C-Data `ArrowArrayStream` and
/// Python PyCapsule streams) reconcile upstream batch schema drift against a fixed output schema.
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum StreamSchemaPolicy {
    /// Pin the output schema from the query plan / source metadata upfront and coerce compatible
    /// later batches to match it (failing on incompatible drift).
    #[default]
    PinFromPlan,
    /// Pin the output schema from the first non-empty batch (falling back to the plan schema if
    /// the stream is empty) and coerce compatible subsequent batches to match it.
    PinFromFirstBatch,
    /// Promote drifting or incompatible columns to [`LogicalType::Variant`] so heterogeneous
    /// streams preserve every value losslessly under a single fixed schema.
    PromoteToVariant,
    /// Reject any batch whose column count or logical types differ from the target schema.
    StrictError,
}

#[cfg(feature = "__columnar")]
fn can_coerce_logical_type(src: &LogicalType, dst: &LogicalType) -> bool {
    if src == dst {
        return true;
    }
    let s = src.unwrap_dict();
    let d = dst.unwrap_dict();
    if *s == LogicalType::Null || *d == LogicalType::Variant {
        return true;
    }
    if s == d {
        return true;
    }
    if let (
        LogicalType::Timestamp64 { tz_id: sz, .. },
        LogicalType::Timestamp64 { tz_id: dz, .. },
    ) = (s, d)
    {
        return sz == dz;
    }
    widen_logical_type(d, s) == *d
}

#[cfg(feature = "__columnar")]
fn coerce_column_for_stream(
    col: ColumnVector<'_>,
    target: &LogicalType,
    raw_len: usize,
) -> Result<ColumnVector<'static>, crate::model::SourceError> {
    use crate::model::{SourceError, SourceErrorKind};
    if col.logical_type == *target {
        return Ok(col.into_owned());
    }
    let abs = col.absent().cloned().map(Box::new);
    if let LogicalType::Dict {
        key_bits,
        value_type,
    } = target
    {
        let val = col.validity().cloned();
        if col.logical_type.unwrap_dict() == &LogicalType::Null {
            let empty_vals = ColumnVector::try_from_scalars((**value_type).clone(), &[])
                .ok_or_else(|| SourceError::new("stream", SourceErrorKind::OutOfMemory, "OOM"))?;
            let keys = if *key_bits <= 16 {
                DictKeys::U16(alloc::vec![0u16; raw_len])
            } else {
                DictKeys::U32(alloc::vec![0u32; raw_len])
            };
            return Ok(ColumnVector::with_validity_and_absent(
                target.clone(),
                ColumnData::Dictionary {
                    keys,
                    values: Arc::new(empty_vals),
                },
                (raw_len > 0).then(|| ValidityBitmap::all_null(raw_len)),
                abs,
            ));
        }
        if let ColumnData::Dictionary { keys, values } = &col.data {
            let coerced_vals = if values.logical_type == **value_type {
                (**values).clone().into_owned()
            } else {
                coerce_column_for_stream((**values).clone(), value_type, values.len())?
            };
            let new_keys = match (*key_bits <= 16, keys) {
                (true, DictKeys::U16(v)) => DictKeys::U16(v.clone()),
                (false, DictKeys::U32(v)) => DictKeys::U32(v.clone()),
                (false, DictKeys::U16(v)) => {
                    DictKeys::U32(v.iter().map(|&k| u32::from(k)).collect())
                }
                (true, DictKeys::U32(v)) => {
                    let mut out = Vec::with_capacity(v.len());
                    for (r, &k) in v.iter().enumerate() {
                        if val.as_ref().is_some_and(|bm| !bm.is_valid(r)) {
                            out.push(0);
                        } else {
                            out.push(u16::try_from(k).map_err(|_| {
                                SourceError::new(
                                    "stream",
                                    SourceErrorKind::TypeMismatch,
                                    "dictionary key overflows pinned 16-bit dictionary schema",
                                )
                            })?);
                        }
                    }
                    DictKeys::U16(out)
                }
            };
            return Ok(ColumnVector::with_validity_and_absent(
                target.clone(),
                ColumnData::Dictionary {
                    keys: new_keys,
                    values: Arc::new(coerced_vals),
                },
                val,
                abs,
            ));
        }
        let coerced_flat = coerce_column_for_stream(col, value_type, raw_len)?;
        let flat_val = coerced_flat.validity().cloned();
        let flat_abs = coerced_flat.absent().cloned().map(Box::new);
        let keys = if *key_bits <= 16 {
            if raw_len > usize::from(u16::MAX) + 1 {
                return Err(SourceError::new(
                    "stream",
                    SourceErrorKind::TypeMismatch,
                    "batch too large to encode into pinned 16-bit dictionary schema",
                ));
            }
            DictKeys::U16((0..raw_len as u16).collect())
        } else {
            DictKeys::U32((0..raw_len as u32).collect())
        };
        return Ok(ColumnVector::with_validity_and_absent(
            target.clone(),
            ColumnData::Dictionary {
                keys,
                values: Arc::new(coerced_flat),
            },
            flat_val,
            flat_abs,
        ));
    }
    if col.logical_type.unwrap_dict() == &LogicalType::Null {
        return Ok(ColumnVector::with_validity_and_absent(
            target.clone(),
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: raw_len,
            },
            (raw_len > 0).then(|| ValidityBitmap::all_null(raw_len)),
            abs,
        ));
    }
    let val = col.validity().cloned();
    macro_rules! widen_flat {
        ($lt:expr, $var:ident, $v:expr, $cast:expr) => {
            return Ok(ColumnVector::with_validity_and_absent(
                $lt,
                ColumnData::$var($v.iter().map($cast).collect()),
                val,
                abs,
            ))
        };
    }
    match (target, &col.data) {
        (LogicalType::Int64, ColumnData::FlatI32(v)) => {
            widen_flat!(LogicalType::Int64, FlatI64, v, |&x| i64::from(x));
        }
        (LogicalType::Float64, ColumnData::FlatI32(v)) => {
            widen_flat!(LogicalType::Float64, FlatF64, v, |&x| f64::from(x));
        }
        (LogicalType::Float64, ColumnData::FlatI64(v)) => {
            widen_flat!(LogicalType::Float64, FlatF64, v, |&x| x as f64);
        }
        (LogicalType::Float64, ColumnData::FlatU64(v)) => {
            widen_flat!(LogicalType::Float64, FlatF64, v, |&x| x as f64);
        }
        _ => {}
    }
    let vals: Vec<ScalarValue> = (0..raw_len)
        .map(|r| coerce_scalar_to_type(target, col.slice_row_typed_scalar(r)))
        .collect();
    ColumnVector::try_from_scalars(target.clone(), &vals).ok_or_else(|| {
        SourceError::new(
            "stream",
            SourceErrorKind::OutOfMemory,
            "out of memory coercing column to fixed stream schema",
        )
    })
}

/// Resolves the fixed output schema for a stream given the compiled `plan_schema`, an optional
/// peeked `first_batch`, whether the upstream source `may_drift` mid-stream, and `policy`.
#[cfg(feature = "__columnar")]
pub fn resolve_stream_schema(
    plan_schema: &[LogicalType],
    first_batch: Option<&VectorBatch<'_>>,
    may_drift: bool,
    policy: StreamSchemaPolicy,
) -> Result<Vec<LogicalType>, crate::model::SourceError> {
    use crate::model::{SourceError, SourceErrorKind};
    if let Some(b) = first_batch
        && !plan_schema.is_empty()
        && b.columns.len() != plan_schema.len()
    {
        return Err(SourceError::new(
            "stream",
            SourceErrorKind::TypeMismatch,
            alloc::format!(
                "stream column count mismatch: plan has {}, first batch has {}",
                plan_schema.len(),
                b.columns.len()
            ),
        ));
    }
    match policy {
        StreamSchemaPolicy::PinFromPlan => Ok(plan_schema.to_vec()),
        StreamSchemaPolicy::PinFromFirstBatch => match first_batch {
            Some(b) => Ok(b
                .columns
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if c.logical_type == LogicalType::Null
                        && let Some(p) = plan_schema.get(i)
                        && *p != LogicalType::Null
                    {
                        p.clone()
                    } else {
                        c.logical_type.clone()
                    }
                })
                .collect()),
            None => Ok(plan_schema.to_vec()),
        },
        StreamSchemaPolicy::PromoteToVariant => {
            if may_drift {
                let len = first_batch
                    .map(|b| b.columns.len())
                    .filter(|&n| n > 0)
                    .unwrap_or(plan_schema.len());
                Ok(alloc::vec![LogicalType::Variant; len])
            } else if let Some(b) = first_batch {
                if plan_schema.is_empty() {
                    return Ok(b.columns.iter().map(|c| c.logical_type.clone()).collect());
                }
                Ok(plan_schema
                    .iter()
                    .zip(&b.columns)
                    .map(|(p, c)| {
                        if can_coerce_logical_type(&c.logical_type, p) {
                            p.clone()
                        } else {
                            LogicalType::Variant
                        }
                    })
                    .collect())
            } else {
                Ok(plan_schema.to_vec())
            }
        }
        StreamSchemaPolicy::StrictError => {
            if let Some(b) = first_batch
                && !plan_schema.is_empty()
            {
                for (ci, (p, c)) in plan_schema.iter().zip(&b.columns).enumerate() {
                    if *p != c.logical_type {
                        return Err(SourceError::new(
                            "stream",
                            SourceErrorKind::TypeMismatch,
                            alloc::format!(
                                "strict stream schema mismatch at column {ci}: expected {p:?}, got {:?}",
                                c.logical_type
                            ),
                        ));
                    }
                }
            }
            Ok(plan_schema.to_vec())
        }
    }
}

/// Aligns `batch` to `target_schema` under `policy`, returning an owned [`OwnedBatch`] matching
/// the fixed stream schema (or promoting/failing according to `policy`).
#[cfg(feature = "__columnar")]
pub fn align_batch_to_schema(
    batch: VectorBatch<'_>,
    target_schema: &[LogicalType],
    policy: StreamSchemaPolicy,
) -> Result<OwnedBatch, crate::model::SourceError> {
    use crate::model::{SourceError, SourceErrorKind};
    if batch.columns.len() != target_schema.len() {
        return Err(SourceError::new(
            "stream",
            SourceErrorKind::TypeMismatch,
            alloc::format!(
                "stream batch column count mismatch: expected {}, got {}",
                target_schema.len(),
                batch.columns.len()
            ),
        ));
    }
    if batch
        .columns
        .iter()
        .zip(target_schema)
        .all(|(c, t)| c.logical_type == *t)
    {
        return Ok(batch.into_owned());
    }
    let raw_len = batch.raw_len;
    let mut columns = Vec::with_capacity(target_schema.len());
    for (ci, (col, target)) in batch.columns.into_iter().zip(target_schema).enumerate() {
        if col.logical_type == *target {
            columns.push(col.into_owned());
            continue;
        }
        match policy {
            StreamSchemaPolicy::StrictError => {
                return Err(SourceError::new(
                    "stream",
                    SourceErrorKind::TypeMismatch,
                    alloc::format!(
                        "strict stream schema mismatch at column {ci}: expected {target:?}, got {:?}",
                        col.logical_type
                    ),
                ));
            }
            StreamSchemaPolicy::PinFromPlan
            | StreamSchemaPolicy::PinFromFirstBatch
            | StreamSchemaPolicy::PromoteToVariant => {
                // Once `target_schema[ci]` is pinned (e.g. sent to an Arrow C-Stream consumer),
                // emitting a `Variant` column for a non-Variant target would violate the fixed
                // stream schema contract; only emit `Variant` when `target == LogicalType::Variant`.
                if !can_coerce_logical_type(&col.logical_type, target) {
                    return Err(SourceError::new(
                        "stream",
                        SourceErrorKind::TypeMismatch,
                        alloc::format!(
                            "cannot coerce column {ci} from {:?} to pinned schema type {target:?}",
                            col.logical_type
                        ),
                    ));
                }
                columns.push(coerce_column_for_stream(col, target, raw_len)?);
            }
        }
    }
    let outlier_rows = batch
        .outlier_rows
        .and_then(|o| o.into_owned_with_budget(None));
    Ok(VectorBatch {
        columns,
        sel: batch.sel,
        raw_len,
        batch_seq: batch.batch_seq,
        batch_sub_seq: batch.batch_sub_seq,
        outlier_mask: batch.outlier_mask,
        outlier_rows,
    })
}

/// Maps a [`LogicalType`] to a [`ColSpec`] for JSON/NDJSON columnar projection.
#[cfg(all(feature = "__columnar", feature = "fmt-json"))]
pub(crate) fn col_spec_for_logical_type(ty: &LogicalType, adaptive_ints: bool) -> ColSpec {
    use LogicalType as L;
    match ty.unwrap_dict() {
        L::Bool => ColSpec::Bool,
        L::Int32 | L::Int64 => {
            if adaptive_ints {
                ColSpec::AdaptiveNumeric
            } else {
                ColSpec::Int64
            }
        }
        L::UInt64 if !adaptive_ints => ColSpec::Decimal128 {
            precision: 20,
            scale: 0,
        },
        &L::Decimal { precision, scale } if !adaptive_ints => {
            ColSpec::Decimal128 { precision, scale }
        }
        L::Float64 => ColSpec::Float64,
        L::Utf8 => ColSpec::Utf8,
        _ => ColSpec::Dynamic,
    }
}

#[cfg(all(test, feature = "__columnar"))]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct TestBudget {
        released: AtomicUsize,
        drops: AtomicUsize,
    }

    impl BudgetAccount for TestBudget {
        fn try_reserve(&self, _bytes: usize) -> bool {
            true
        }

        fn release(&self, bytes: usize) {
            self.released.fetch_add(bytes, Ordering::Relaxed);
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn tracked_buf_releases_exact_reserved_once_on_final_arc_drop() {
        let acct = Arc::new(TestBudget {
            released: AtomicUsize::new(0),
            drops: AtomicUsize::new(0),
        });
        let tracked = Arc::new(TrackedBuf::with_budget(
            alloc::vec![1u8, 2, 3, 4, 5, 6],
            4096,
            Arc::clone(&acct) as Arc<dyn BudgetAccount>,
        ));
        assert_eq!(tracked.len(), 6);
        assert_eq!(tracked.reserved_bytes(), 4096);

        let b1 = BufferBacking::from_tracked(Arc::clone(&tracked));
        let b2 = b1.slice(1..5);
        let b3 = b2.slice(1..3);
        assert_eq!(b1.as_slice(), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(b2.as_slice(), &[2, 3, 4, 5]);
        assert_eq!(b3.as_slice(), &[3, 4]);

        drop(tracked);
        drop(b1);
        drop(b2);
        assert_eq!(acct.released.load(Ordering::Relaxed), 0);
        assert_eq!(acct.drops.load(Ordering::Relaxed), 0);

        drop(b3);
        assert_eq!(acct.released.load(Ordering::Relaxed), 4096);
        assert_eq!(acct.drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn buffer_backing_borrowed_slice_and_into_owned() {
        let src = b"abcdefghij";
        let borrowed = BufferBacking::Borrowed(src);
        let sub = borrowed.slice(2..7);
        assert_eq!(sub.as_slice(), b"cdefg");
        let owned = sub.into_owned();
        assert_eq!(owned.as_slice(), b"cdefg");
    }

    #[test]
    fn foreign_buffer_zero_copy_drop_and_budget_accounting() {
        struct ForeignOwner {
            bytes: Vec<u8>,
            dropped: Arc<AtomicUsize>,
        }
        impl AsRef<[u8]> for ForeignOwner {
            fn as_ref(&self) -> &[u8] {
                &self.bytes
            }
        }
        impl Drop for ForeignOwner {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::AcqRel);
            }
        }

        struct CappedBudget {
            limit: usize,
            used: AtomicUsize,
            releases: AtomicUsize,
        }
        impl BudgetAccount for CappedBudget {
            fn try_reserve(&self, bytes: usize) -> bool {
                let mut cur = self.used.load(Ordering::Relaxed);
                loop {
                    let Some(next) = cur.checked_add(bytes) else {
                        return false;
                    };
                    if next > self.limit {
                        return false;
                    }
                    match self.used.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => return true,
                        Err(actual) => cur = actual,
                    }
                }
            }
            fn release(&self, bytes: usize) {
                self.used.fetch_sub(bytes, Ordering::AcqRel);
                self.releases.fetch_add(1, Ordering::AcqRel);
            }
        }

        let dropped = Arc::new(AtomicUsize::new(0));
        let owner = Arc::new(ForeignOwner {
            bytes: b"foreign_zero_copy_payload".to_vec(),
            dropped: Arc::clone(&dropped),
        });
        let raw_ptr = owner.bytes.as_ptr();
        let budget = Arc::new(CappedBudget {
            limit: 32,
            used: AtomicUsize::new(0),
            releases: AtomicUsize::new(0),
        });
        let acct: Arc<dyn BudgetAccount> = Arc::clone(&budget) as Arc<dyn BudgetAccount>;

        let backing = BufferBacking::from_foreign(owner, Some(&acct)).unwrap();
        assert_eq!(backing.as_slice().as_ptr(), raw_ptr);
        assert_eq!(backing.as_slice(), b"foreign_zero_copy_payload");
        assert_eq!(budget.used.load(Ordering::Acquire), 25);

        let sub = backing.slice(8..17);
        assert_eq!(sub.as_slice(), b"zero_copy");
        assert_eq!(sub.as_slice().as_ptr(), raw_ptr.wrapping_add(8));
        let owned = sub.into_owned();
        assert_eq!(owned.as_slice().as_ptr(), raw_ptr.wrapping_add(8));

        drop(backing);
        assert_eq!(dropped.load(Ordering::Acquire), 0);
        assert_eq!(budget.used.load(Ordering::Acquire), 25);

        drop(owned);
        assert_eq!(dropped.load(Ordering::Acquire), 1);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
        assert_eq!(budget.releases.load(Ordering::Acquire), 1);

        // Budget denial drops owner cleanly without reserving.
        let dropped2 = Arc::new(AtomicUsize::new(0));
        let too_big = Arc::new(ForeignOwner {
            bytes: alloc::vec![0u8; 64],
            dropped: Arc::clone(&dropped2),
        });
        assert!(BufferBacking::from_foreign(too_big, Some(&acct)).is_none());
        assert_eq!(dropped2.load(Ordering::Acquire), 1);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
    }

    #[test]
    fn timezone_table_preserves_naive_utc_and_named_zones() {
        let mut tzs = TimezoneTable::new();
        assert!(tzs.is_empty());
        assert_eq!(tzs.intern(None), TimezoneTable::NAIVE);
        assert_eq!(tzs.intern(Some("")), TimezoneTable::NAIVE);
        assert_eq!(tzs.intern(Some("UTC")), TimezoneTable::UTC);
        assert_eq!(tzs.intern(Some("America/New_York")), 2);
        assert_eq!(tzs.intern(Some("Europe/Zurich")), 3);
        assert_eq!(tzs.intern(Some("+05:30")), 4);
        assert_eq!(tzs.intern(Some("America/New_York")), 2);
        assert_eq!(tzs.len(), 3);

        assert_eq!(tzs.resolve(0), None);
        assert_eq!(tzs.resolve(1), Some("UTC"));
        assert_eq!(tzs.resolve(2), Some("America/New_York"));
        assert_eq!(tzs.resolve(3), Some("Europe/Zurich"));
        assert_eq!(tzs.resolve(4), Some("+05:30"));
        assert_eq!(tzs.resolve(99), None);
        assert_eq!(tzs.resolve_or_utc(99), Some("UTC"));
        assert_eq!(tzs.resolve_or_utc(0), None);
    }

    #[test]
    fn stream_schema_policies_align_and_reject_as_specified() {
        let mk_i32 = |xs: &[i32]| {
            VectorBatch::dense(
                alloc::vec![ColumnVector::new(
                    LogicalType::Int32,
                    ColumnData::FlatI32(xs.to_vec()),
                )],
                xs.len(),
                1,
            )
        };
        let mk_utf8 = |xs: &[&str]| {
            let vals: Vec<ScalarValue> =
                xs.iter().map(|s| ScalarValue::Utf8((*s).into())).collect();
            VectorBatch::dense(
                alloc::vec![ColumnVector::try_from_scalars(LogicalType::Utf8, &vals).unwrap()],
                xs.len(),
                2,
            )
        };
        let mk_null = |n: usize| {
            VectorBatch::dense(
                alloc::vec![ColumnVector::with_validity(
                    LogicalType::Null,
                    ColumnData::Constant {
                        value: ScalarValue::Null,
                        len: n,
                    },
                    Some(ValidityBitmap::all_null(n)),
                )],
                n,
                3,
            )
        };

        let plan = [LogicalType::Int64];

        // 1. PinFromPlan: compatible widening (Int32 -> Int64, Null -> Int64) succeeds; Utf8 fails.
        let pinned =
            resolve_stream_schema(&plan, None, false, StreamSchemaPolicy::PinFromPlan).unwrap();
        assert_eq!(pinned, alloc::vec![LogicalType::Int64]);
        let widened =
            align_batch_to_schema(mk_i32(&[10, -20]), &pinned, StreamSchemaPolicy::PinFromPlan)
                .unwrap();
        assert_eq!(widened.columns[0].logical_type, LogicalType::Int64);
        assert_eq!(
            widened.columns[0].slice_row_typed_scalar(1),
            ScalarValue::Int64(-20)
        );
        let null_aligned =
            align_batch_to_schema(mk_null(2), &pinned, StreamSchemaPolicy::PinFromPlan).unwrap();
        assert_eq!(null_aligned.columns[0].logical_type, LogicalType::Int64);
        assert!(!null_aligned.columns[0].is_valid(0));
        assert!(
            align_batch_to_schema(mk_utf8(&["oops"]), &pinned, StreamSchemaPolicy::PinFromPlan)
                .is_err()
        );

        // 2. PinFromFirstBatch: pins from first batch (even overriding plan's narrower Int32).
        let first_f64 = VectorBatch::dense(
            alloc::vec![ColumnVector::new(
                LogicalType::Float64,
                ColumnData::FlatF64(alloc::vec![1.5, 2.5]),
            )],
            2,
            0,
        );
        let from_first = resolve_stream_schema(
            &[LogicalType::Int32],
            Some(&first_f64),
            true,
            StreamSchemaPolicy::PinFromFirstBatch,
        )
        .unwrap();
        assert_eq!(from_first, alloc::vec![LogicalType::Float64]);
        let coerced = align_batch_to_schema(
            mk_i32(&[3, 4]),
            &from_first,
            StreamSchemaPolicy::PinFromFirstBatch,
        )
        .unwrap();
        assert_eq!(coerced.columns[0].logical_type, LogicalType::Float64);
        assert_eq!(
            coerced.columns[0].slice_row_typed_scalar(0),
            ScalarValue::Float64(3.0)
        );
        assert!(
            align_batch_to_schema(
                mk_utf8(&["drift"]),
                &from_first,
                StreamSchemaPolicy::PinFromFirstBatch
            )
            .is_err()
        );

        // 3. PromoteToVariant: drifting source pins Variant upfront; non-drifting keeps compatible
        // types and promotes incompatible first-batch columns; aligning an incompatible batch to a
        // non-Variant pinned schema MUST error rather than violating the fixed stream schema.
        let var_schema = resolve_stream_schema(
            &plan,
            Some(&mk_i32(&[1])),
            true,
            StreamSchemaPolicy::PromoteToVariant,
        )
        .unwrap();
        assert_eq!(var_schema, alloc::vec![LogicalType::Variant]);
        let v_batch = align_batch_to_schema(
            mk_utf8(&["hello"]),
            &var_schema,
            StreamSchemaPolicy::PromoteToVariant,
        )
        .unwrap();
        assert_eq!(v_batch.columns[0].logical_type, LogicalType::Variant);
        let non_drift_compat = resolve_stream_schema(
            &plan,
            Some(&mk_i32(&[1])),
            false,
            StreamSchemaPolicy::PromoteToVariant,
        )
        .unwrap();
        assert_eq!(non_drift_compat, alloc::vec![LogicalType::Int64]);
        let non_drift_incompat = resolve_stream_schema(
            &plan,
            Some(&mk_utf8(&["hello"])),
            false,
            StreamSchemaPolicy::PromoteToVariant,
        )
        .unwrap();
        assert_eq!(non_drift_incompat, alloc::vec![LogicalType::Variant]);
        assert!(
            align_batch_to_schema(
                mk_utf8(&["drift"]),
                &plan,
                StreamSchemaPolicy::PromoteToVariant,
            )
            .is_err()
        );

        // 3b. Pinned Dict<16, Utf8> accepts Dict<32, Utf8> and plain Utf8 batches.
        let dict16_target = [LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        }];
        let dict32_batch = VectorBatch::dense(
            alloc::vec![ColumnVector::new(
                LogicalType::Dict {
                    key_bits: 32,
                    value_type: Box::new(LogicalType::Utf8),
                },
                ColumnData::Dictionary {
                    keys: DictKeys::U32(alloc::vec![0, 1]),
                    values: Arc::new(
                        ColumnVector::try_from_scalars(
                            LogicalType::Utf8,
                            &[ScalarValue::Utf8("a".into()), ScalarValue::Utf8("b".into()),],
                        )
                        .unwrap()
                    ),
                },
            )],
            2,
            4,
        );
        let d16_from_d32 = align_batch_to_schema(
            dict32_batch,
            &dict16_target,
            StreamSchemaPolicy::PinFromPlan,
        )
        .unwrap();
        assert_eq!(d16_from_d32.columns[0].logical_type, dict16_target[0]);
        assert_eq!(
            d16_from_d32.columns[0].slice_row_typed_scalar(1),
            ScalarValue::Utf8("b".into())
        );
        let d16_from_utf8 = align_batch_to_schema(
            mk_utf8(&["x", "y"]),
            &dict16_target,
            StreamSchemaPolicy::PinFromPlan,
        )
        .unwrap();
        assert_eq!(d16_from_utf8.columns[0].logical_type, dict16_target[0]);
        assert_eq!(
            d16_from_utf8.columns[0].slice_row_typed_scalar(0),
            ScalarValue::Utf8("x".into())
        );

        // 4. StrictError: exact match passes; any type or column-count difference fails.
        assert!(
            resolve_stream_schema(
                &plan,
                Some(&mk_i32(&[1])),
                false,
                StreamSchemaPolicy::StrictError
            )
            .is_err()
        );
        assert!(
            align_batch_to_schema(mk_i32(&[1]), &plan, StreamSchemaPolicy::StrictError).is_err()
        );
        let exact = VectorBatch::dense(
            alloc::vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(alloc::vec![7]),
            )],
            1,
            0,
        );
        let strict_ok =
            align_batch_to_schema(exact, &plan, StreamSchemaPolicy::StrictError).unwrap();
        assert_eq!(strict_ok.columns[0].logical_type, LogicalType::Int64);
    }
}
