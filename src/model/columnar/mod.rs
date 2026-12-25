//! Arrow-compatible columnar data model (`no_std + alloc`, Miri-verified).
//!
//! Provides fixed-size 2,048-row [`VectorBatch`] chunks, zero-copy [`BufferBacking`] slices backed
//! by budget-tracked [`TrackedBuf`] allocations, relocatable 16-byte [`StringView`] values,
//! LSB-ordered [`ValidityBitmap`]s, format-agnostic [`ScanPredicate`] evaluation and statistics
//! pruning, and seeded hashing/sortable encodings.

mod batch;
mod bitmap;
mod dynamic_filter;
pub mod hash;
pub(crate) mod parse_num;
mod predicate;
mod project_sink;
mod string_view;
mod variant;
mod vector;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

pub use batch::{BatchSeq, OutlierRows, OwnedBatch, VectorBatch};
pub use bitmap::ValidityBitmap;
#[cfg(feature = "engine-vec")]
pub(crate) use dynamic_filter::ln_f64;
pub use dynamic_filter::{
    DynamicFilter, DynamicFilterConfig, DynamicFilterTier, SELECTIVITY_WINDOW, Sbbf256,
    SelectivityGate, TIER1_MAX_DENSE_SPAN, TIER1_MAX_KEYS, TIER2_MAX_KEYS, TIER3_MAX_KEYS,
    apply_dynamic_filters_to_batch, eval_between_is_tautology, intersect_dict_bitset,
};
pub use hash::{
    MERSENNE_P, cmp_i64_f64, cmp_u64_f64, hash_numeric_decimal128, hash_numeric_f64,
    hash_numeric_i64, hash_numeric_u64, mersenne_residue_decimal128, mersenne_residue_f64,
    mersenne_residue_i64, mersenne_residue_u64,
};
pub use predicate::{
    CmpOp, ColumnPredicate, DynamicFilterSlot, PredicateOp, ScanPredicate, eval_column_predicate,
    eval_stats_may_match,
};
#[cfg(feature = "engine-vec")]
pub(crate) use predicate::{cmp_decimal_vs_f64, cmp_decimal128_exact};
pub use project_sink::{
    ColSpec, ColumnarProjectSink, ColumnarProjectState, Duplicates, ProjectRegs, ProjectionPlan,
};
pub use string_view::{BufIdxRemap, MAX_BUFFER_CHUNK_BYTES, StringView};
pub(crate) use variant::decode_variant_framed;
#[cfg(feature = "engine-vec")]
pub(crate) use variant::{
    MAX_VARIANT_DEPTH, append_or_promote, pack_variant_view, variant_column_from_scalars,
};
pub use variant::{
    NumericDriftMode, VARIANT_EMPTY_METADATA, VariantArrayRef, VariantColumn, VariantMeta,
    VariantMetadata, VariantMetadataBuilder, VariantObjectRef, VariantRef, VariantSubtreeEncoder,
    encode_variant_metadata, merge_and_promote, variant_enc,
};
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

/// Owned byte buffer with optional exact 1:1 memory-budget release on final [`Arc`] drop.
///
/// Stores a `Vec<u8>` directly (avoiding hidden `into_boxed_slice` reallocation copies) and
/// invokes [`BudgetAccount::release`] with the exact `reserved` byte count when dropped.
pub struct TrackedBuf {
    data: Vec<u8>,
    reserved: usize,
    acct: Option<Arc<dyn BudgetAccount>>,
}

impl fmt::Debug for TrackedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrackedBuf")
            .field("len", &self.data.len())
            .field("reserved", &self.reserved)
            .field("tracked", &self.acct.is_some())
            .finish()
    }
}

impl TrackedBuf {
    /// Wraps `data` in an untracked [`TrackedBuf`] (`reserved == 0`).
    #[inline]
    #[must_use]
    pub const fn new(data: Vec<u8>) -> Self {
        Self {
            data,
            reserved: 0,
            acct: None,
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
            data,
            reserved,
            acct: Some(acct),
        }
    }

    /// Returns the underlying byte slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Returns the byte length of the buffer.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the buffer has length `0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns the byte count that will be released to the attached [`BudgetAccount`] on drop.
    #[inline]
    #[must_use]
    pub const fn reserved_bytes(&self) -> usize {
        self.reserved
    }

    /// Returns the attached [`BudgetAccount`], if any.
    #[inline]
    #[must_use]
    pub fn budget_account(&self) -> Option<&Arc<dyn BudgetAccount>> {
        self.acct.as_ref()
    }
}

impl Drop for TrackedBuf {
    fn drop(&mut self) {
        if let Some(acct) = &self.acct {
            acct.release(self.reserved);
        }
    }
}

/// Zero-copy borrowed or shared budget-tracked backing buffer for [`StringView`] columns.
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

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BufferBacking<'static>>();
};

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

    /// Returns the visible byte slice for this buffer.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned { buf, offset, len } => &buf.as_slice()[*offset..*offset + *len],
        }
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

    /// Returns the attached [`BudgetAccount`] for an owned tracked buffer, or `None` for borrowed
    /// or untracked buffers.
    #[inline]
    #[must_use]
    pub fn budget_account(&self) -> Option<&Arc<dyn BudgetAccount>> {
        match self {
            Self::Borrowed(_) => None,
            Self::Owned { buf, .. } => buf.budget_account(),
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
        match self {
            Self::Borrowed(s) => BufferBacking::from_vec(s.to_vec()),
            Self::Owned { buf, offset, len } => BufferBacking::Owned { buf, offset, len },
        }
    }
}

/// Compact per-column backing-buffer list avoiding heap allocation for the 0- and 1-buffer cases.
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

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BufferBackingList<'static>>();
};

impl<'src> BufferBackingList<'src> {
    /// Creates an empty backing-buffer list.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::Empty
    }

    /// Returns the stored backing buffers as a contiguous slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[BufferBacking<'src>] {
        match self {
            Self::Empty => &[],
            Self::One(b) => core::slice::from_ref(b),
            Self::Many(v) => v.as_slice(),
        }
    }

    /// Returns the number of backing buffers.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` when zero backing buffers are held.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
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

    #[cfg(feature = "engine-vec")]
    #[inline]
    #[must_use]
    pub(crate) fn tracked_bytes(&self) -> usize {
        self.owned_bytes(true)
    }
}

impl<'src> core::ops::Deref for BufferBackingList<'src> {
    type Target = [BufferBacking<'src>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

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

/// Converts `(ticks, unit)` into exact signed 128-bit nanoseconds since the Unix epoch without
/// overflow for any `i64` tick count.
#[inline(always)]
#[must_use]
pub(crate) const fn timestamp_to_nanos(ticks: i64, unit: TimeUnit) -> i128 {
    let t = ticks as i128;
    match unit {
        TimeUnit::Second => t * 1_000_000_000,
        TimeUnit::Millisecond => t * 1_000_000,
        TimeUnit::Microsecond => t * 1_000,
        TimeUnit::Nanosecond => t,
    }
}

/// Logical type metadata attached to every [`ColumnVector`].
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

/// Owned compact scalar value for constants, predicates, statistics, and row materialization.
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

impl ScalarValue {
    /// Constructs a self-contained [`ScalarValue::Variant`] carrying Parquet VARIANT v1
    /// `metadata` and `value` bytes in length-prefixed framing (`[meta_len: u32 LE][meta][val]`).
    #[must_use]
    pub fn variant(metadata: &[u8], value: &[u8]) -> Self {
        let meta = if metadata.is_empty() {
            &VARIANT_EMPTY_METADATA[..]
        } else {
            metadata
        };
        let mut out = Vec::with_capacity(4 + meta.len() + value.len());
        out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        out.extend_from_slice(meta);
        out.extend_from_slice(value);
        Self::Variant(out)
    }

    /// Returns `(metadata, value)` slices if this scalar is a validly framed
    /// [`ScalarValue::Variant`], or `None` otherwise.
    #[inline]
    #[must_use]
    pub fn variant_parts(&self) -> Option<(&[u8], &[u8])> {
        match self {
            Self::Variant(bytes) => decode_variant_framed(bytes),
            _ => None,
        }
    }

    /// Returns `true` if this scalar is [`ScalarValue::Null`].
    #[inline]
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns `true` if this scalar is [`ScalarValue::Absent`].
    #[inline]
    #[must_use]
    pub const fn is_absent(&self) -> bool {
        matches!(self, Self::Absent)
    }

    /// Returns `true` if this scalar is [`ScalarValue::Null`] or [`ScalarValue::Absent`].
    #[inline]
    #[must_use]
    pub const fn is_null_or_absent(&self) -> bool {
        matches!(self, Self::Null | Self::Absent)
    }
}

#[cfg(test)]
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
}
