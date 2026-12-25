//! Format-agnostic pushdown predicates, row-group/page statistics pruning, and tight column
//! predicate evaluation.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use crate::host::SyncLock;

use super::dynamic_filter::DynamicFilter;
use super::hash::cmp_i64_f64;
use super::{
    BufferBacking, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView, VectorBatch,
    timestamp_to_nanos,
};

/// Binary comparison operator for [`PredicateOp::Cmp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CmpOp {
    /// Equal (`=`).
    Eq,
    /// Not equal (`!=`).
    Ne,
    /// Strictly less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Strictly greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
}

impl CmpOp {
    /// Evaluates this comparison operator against an [`Ordering`].
    #[inline(always)]
    #[must_use]
    pub(crate) const fn matches(self, ord: Ordering) -> bool {
        match self {
            Self::Eq => matches!(ord, Ordering::Equal),
            Self::Ne => !matches!(ord, Ordering::Equal),
            Self::Lt => matches!(ord, Ordering::Less),
            Self::Le => !matches!(ord, Ordering::Greater),
            Self::Gt => matches!(ord, Ordering::Greater),
            Self::Ge => !matches!(ord, Ordering::Less),
        }
    }
}

/// Format-agnostic single-column filter predicate.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PredicateOp {
    /// Comparison against a constant scalar.
    Cmp(CmpOp, ScalarValue),
    /// Range test `lo <=/< x <=/< hi`.
    Between {
        /// Lower range bound.
        lo: ScalarValue,
        /// Upper range bound.
        hi: ScalarValue,
        /// `true` for `>= lo`, `false` for `> lo`.
        lo_inclusive: bool,
        /// `true` for `<= hi`, `false` for `< hi`.
        hi_inclusive: bool,
    },
    /// Membership test against a finite list of candidate scalars.
    InList(Vec<ScalarValue>),
    /// Matches rows whose column value is null.
    IsNull,
    /// Matches rows whose column value is non-null.
    IsNotNull,
    /// UTF-8 / byte prefix match (`LIKE 'foo%'` / `starts_with(col, prefix)`).
    Prefix(String),
    /// Disjunction of single-column predicates evaluated on the same column.
    Or(Vec<PredicateOp>),
}

/// Column index paired with a [`PredicateOp`] for scan pushdown.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanPredicate {
    /// Zero-based projected column index.
    pub col: usize,
    /// Predicate operation evaluated on `col`.
    pub op: PredicateOp,
}

/// Per-column statistical summary for cardinality estimation and pruning.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ColumnStats {
    /// Estimated number of distinct non-null values (`None` when unknown).
    pub ndv: Option<u64>,
    /// Number of null values (`None` when unknown).
    pub null_count: Option<u64>,
    /// Observed minimum non-null value.
    pub min: Option<ScalarValue>,
    /// Observed maximum non-null value.
    pub max: Option<ScalarValue>,
}

/// Logical index descriptor attached to [`TableStats`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexStats {
    /// Index name.
    pub name: String,
    /// Ordered zero-based column indices covered by this index.
    pub cols: Vec<usize>,
    /// `true` when the index enforces uniqueness over `cols`.
    pub unique: bool,
}

/// Table-level statistical and physical-layout metadata supplied to the query optimizer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TableStats {
    /// Estimated or exact total row count.
    pub row_count: u64,
    /// Per-column statistics indexed by zero-based column ordinal.
    pub columns: Vec<ColumnStats>,
    /// Leading column ordinals by which the table is physically sorted.
    pub sorted_prefix: Vec<usize>,
    /// Secondary or primary indexes available on the table.
    pub indexes: Vec<IndexStats>,
}

/// Conjunctive set of [`ScanPredicate`]s published dynamically across pipeline stages.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ColumnPredicate {
    /// Conjunctive column predicates evaluated together.
    pub predicates: Vec<ScanPredicate>,
}

impl ColumnPredicate {
    /// Creates a [`ColumnPredicate`] from a conjunctive list of [`ScanPredicate`]s.
    #[inline]
    #[must_use]
    pub const fn new(predicates: Vec<ScanPredicate>) -> Self {
        Self { predicates }
    }
    /// Creates a [`ColumnPredicate`] wrapping a single [`ScanPredicate`].
    #[inline]
    #[must_use]
    pub fn single(pred: ScanPredicate) -> Self {
        Self {
            predicates: vec![pred],
        }
    }
    /// Returns the slice of conjunctive [`ScanPredicate`]s.
    #[inline]
    #[must_use]
    pub fn predicates(&self) -> &[ScanPredicate] {
        &self.predicates
    }

    /// Applies all predicates conjunctively to `batch`, narrowing its selection vector in place.
    pub fn apply_to_batch(&self, batch: &mut VectorBatch<'_>, sel_scratch: &mut Vec<u32>) {
        if self.predicates.is_empty() || batch.is_empty() {
            return;
        }
        let raw_len = batch.raw_len;
        for pred in &self.predicates {
            let Some(col) = batch.columns.get(pred.col) else {
                continue;
            };
            eval_column_predicate(col, &pred.op, batch.sel.as_deref(), raw_len, sel_scratch);
            if sel_scratch.is_empty() {
                batch.sel = Some(Vec::new());
                return;
            }
            match &mut batch.sel {
                Some(dst) => core::mem::swap(dst, sel_scratch),
                None => batch.sel = Some(core::mem::take(sel_scratch)),
            }
        }
    }
}

struct DynamicFilterSlotInner {
    predicate: Option<Arc<ColumnPredicate>>,
    filters: Option<Arc<[Arc<DynamicFilter>]>>,
    always_false: bool,
    pred_from_filters: bool,
}

/// Lock-free generation-versioned slot publishing runtime [`ColumnPredicate`]s and 4-tier
/// [`DynamicFilter`]s across pipeline stages.
pub struct DynamicFilterSlot {
    generation: AtomicU64,
    inner: SyncLock<DynamicFilterSlotInner>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DynamicFilterSlot>();
};

impl Default for DynamicFilterSlot {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for DynamicFilterSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicFilterSlot")
            .field("generation", &self.generation())
            .finish()
    }
}

impl DynamicFilterSlot {
    /// Creates an empty [`DynamicFilterSlot`] at generation `0`.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            inner: SyncLock::new(DynamicFilterSlotInner {
                predicate: None,
                filters: None,
                always_false: false,
                pred_from_filters: false,
            }),
        }
    }

    /// Publishes `predicate` into this slot, bumping and returning the new generation (`>= 1`).
    #[inline]
    pub fn publish(&self, predicate: Arc<ColumnPredicate>) -> u64 {
        self.inner.with(|slot| {
            slot.predicate = Some(predicate);
            slot.pred_from_filters = false;
        });
        self.generation.fetch_add(1, AtomicOrdering::Release) + 1
    }

    /// Publishes 4-tier [`DynamicFilter`]s into this slot and synthesizes their `[min, max]` /
    /// exact [`ColumnPredicate`]s for RowGroup and PageIndex pruning.
    pub fn publish_filters(&self, filters: Vec<Arc<DynamicFilter>>) -> u64 {
        let always_false = filters.iter().any(|f| f.is_always_false());
        let mut preds = Vec::new();
        for f in &filters {
            preds.extend(f.to_scan_predicates());
        }
        let pred_arc = (!preds.is_empty()).then(|| Arc::new(ColumnPredicate::new(preds)));
        let filters_arc: Option<Arc<[Arc<DynamicFilter>]>> =
            (!filters.is_empty()).then(|| Arc::from(filters));
        self.inner.with(|slot| {
            slot.always_false = always_false;
            slot.filters = filters_arc;
            if let Some(p) = pred_arc {
                slot.predicate = Some(p);
                slot.pred_from_filters = true;
            }
        });
        self.generation.fetch_add(1, AtomicOrdering::Release) + 1
    }

    crate::model::ref_getters! {
        /// Returns `true` if any published [`DynamicFilter`] is Tier 0 (`AlwaysFalse`).
        fn is_always_false -> bool = |s| s.generation() != 0 && s.inner.with(|i| i.always_false);
        /// Returns the current publication generation (`0` before the first [`Self::publish`]).
        fn generation -> u64 = |s| s.generation.load(AtomicOrdering::Acquire);
        /// Returns a cloned snapshot of the currently published [`ColumnPredicate`], if any.
        fn snapshot -> Option<Arc<ColumnPredicate>> = |s| (s.generation() != 0).then(|| s.inner.with(|i| i.predicate.clone())).flatten();
        /// Returns a cloned snapshot of the currently published 4-tier [`DynamicFilter`]s, if any.
        fn filters_snapshot -> Option<Arc<[Arc<DynamicFilter>]>> = |s| (s.generation() != 0).then(|| s.inner.with(|i| i.filters.clone())).flatten();
    }

    /// Refreshes both cached [`ColumnPredicate`] and 4-tier [`DynamicFilter`]s when generation
    /// advances, returning `true` if updated.
    #[inline]
    pub fn refresh_all(
        &self,
        seen_gen: &mut u64,
        cached_pred: &mut Option<Arc<ColumnPredicate>>,
        cached_filters: &mut Option<Arc<[Arc<DynamicFilter>]>>,
        cached_always_false: &mut bool,
    ) -> bool {
        let mut _ignored = false;
        self.refresh_all_with_origin(
            seen_gen,
            cached_pred,
            cached_filters,
            cached_always_false,
            &mut _ignored,
        )
    }

    /// Like [`Self::refresh_all`], also reporting whether `cached_pred` was synthesized directly
    /// from `cached_filters` via [`Self::publish_filters`].
    #[inline]
    pub(crate) fn refresh_all_with_origin(
        &self,
        seen_gen: &mut u64,
        cached_pred: &mut Option<Arc<ColumnPredicate>>,
        cached_filters: &mut Option<Arc<[Arc<DynamicFilter>]>>,
        cached_always_false: &mut bool,
        cached_pred_from_filters: &mut bool,
    ) -> bool {
        let cur = self.generation();
        if cur != *seen_gen {
            self.inner.with(|s| {
                *cached_pred = s.predicate.clone();
                *cached_filters = s.filters.clone();
                *cached_always_false = s.always_false;
                *cached_pred_from_filters = s.pred_from_filters;
            });
            *seen_gen = cur;
            true
        } else {
            false
        }
    }
}

fn scalar_as_i128(s: &ScalarValue) -> Option<i128> {
    match *s {
        ScalarValue::Int32(v) => Some(i128::from(v)),
        ScalarValue::Int64(v) => Some(i128::from(v)),
        ScalarValue::UInt64(v) => Some(i128::from(v)),
        ScalarValue::Int128(v)
        | ScalarValue::Decimal128 {
            value: v, scale: 0, ..
        } => Some(v),
        _ => None,
    }
}

pub(crate) fn scalar_as_decimal(s: &ScalarValue) -> Option<(i128, i8)> {
    match *s {
        ScalarValue::Decimal128 { value, scale, .. } => Some((value, scale)),
        _ => scalar_as_i128(s).map(|v| (v, 0)),
    }
}

fn scalar_as_f64(s: &ScalarValue) -> Option<f64> {
    match *s {
        ScalarValue::Float64(v) => Some(v),
        ScalarValue::Int32(v) => Some(f64::from(v)),
        _ => None,
    }
}

fn scalar_as_bytes(s: &ScalarValue) -> Option<&[u8]> {
    match s {
        ScalarValue::Utf8(v) => Some(v.as_bytes()),
        ScalarValue::Binary(v) => Some(v.as_slice()),
        _ => None,
    }
}

#[inline(always)]
fn eval_f64_cmp(lhs: f64, rhs: f64, op: CmpOp) -> bool {
    lhs.partial_cmp(&rhs)
        .map_or(op == CmpOp::Ne, |o| op.matches(o))
}

#[inline(always)]
pub(super) const fn bound_ops(lo_inc: bool, hi_inc: bool) -> (CmpOp, CmpOp) {
    (
        if lo_inc { CmpOp::Ge } else { CmpOp::Gt },
        if hi_inc { CmpOp::Le } else { CmpOp::Lt },
    )
}

pub(crate) fn cmp_decimal128_exact(a: i128, sa: i8, b: i128, sb: i8) -> Ordering {
    let sign = a.signum().cmp(&b.signum());
    if sign != Ordering::Equal {
        return sign;
    }
    if sa == sb {
        return a.cmp(&b);
    }
    let scale_cmp = |sv: i128, bv: i128, d: u32| {
        10i128
            .checked_pow(d)
            .and_then(|p| sv.checked_mul(p))
            .map_or(
                if sv >= 0 {
                    Ordering::Greater
                } else {
                    Ordering::Less
                },
                |s| s.cmp(&bv),
            )
    };
    if sa < sb {
        scale_cmp(a, b, (i32::from(sb) - i32::from(sa)) as u32)
    } else {
        scale_cmp(b, a, (i32::from(sa) - i32::from(sb)) as u32).reverse()
    }
}

pub(super) fn cmp_stats_scalars_pub(a: &ScalarValue, b: &ScalarValue) -> Option<Ordering> {
    cmp_stats_scalars(a, b)
}

fn cmp_stats_scalars(a: &ScalarValue, b: &ScalarValue) -> Option<Ordering> {
    match (a, b) {
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => Some(x.cmp(y)),
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => x.partial_cmp(y),
        (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => Some(x.as_bytes().cmp(y.as_bytes())),
        (ScalarValue::Binary(x), ScalarValue::Binary(y)) => Some(x.as_slice().cmp(y.as_slice())),
        (ScalarValue::Date32(x), ScalarValue::Date32(y)) => Some(x.cmp(y)),
        (
            ScalarValue::Timestamp64 {
                ticks: tx,
                unit: ux,
                ..
            },
            ScalarValue::Timestamp64 {
                ticks: ty,
                unit: uy,
                ..
            },
        ) => Some(timestamp_to_nanos(*tx, *ux).cmp(&timestamp_to_nanos(*ty, *uy))),
        _ => scalar_as_decimal(a)
            .zip(scalar_as_decimal(b))
            .map(|((x, sx), (y, sy))| cmp_decimal128_exact(x, sx, y, sy)),
    }
}

fn temporal_family_mismatch(a: &ScalarValue, b: &ScalarValue) -> bool {
    let is_d = |s: &ScalarValue| matches!(s, ScalarValue::Date32(_));
    let is_ts = |s: &ScalarValue| matches!(s, ScalarValue::Timestamp64 { .. });
    (is_d(a) != is_d(b)) || (is_ts(a) != is_ts(b))
}

/// Computes the smallest byte slice strictly greater than every slice starting with `prefix`
/// (`None` when `prefix` is empty or consists solely of `0xFF` bytes).
fn prefix_exclusive_upper(prefix: &[u8]) -> Option<Vec<u8>> {
    let pos = prefix.iter().rposition(|&b| b < u8::MAX)?;
    let mut hi = prefix[..=pos].to_vec();
    hi[pos] += 1;
    Some(hi)
}

/// Sound SQL three-valued logic (3VL) row-group / page-index statistics pruning test.
#[must_use]
pub fn eval_stats_may_match(
    pred: &ScanPredicate,
    min: &ScalarValue,
    max: &ScalarValue,
    null_count: u64,
    row_count: u64,
) -> bool {
    eval_stats_op_may_match(&pred.op, min, max, null_count, row_count)
}

fn eval_stats_op_may_match(
    op: &PredicateOp,
    min: &ScalarValue,
    max: &ScalarValue,
    null_count: u64,
    row_count: u64,
) -> bool {
    if row_count == 0 {
        return false;
    }
    let min_max_ok = !min.is_null_or_absent() && !max.is_null_or_absent();
    let in_range = |item: &ScalarValue| {
        if temporal_family_mismatch(min, item) || temporal_family_mismatch(max, item) {
            return false;
        }
        match (cmp_stats_scalars(min, item), cmp_stats_scalars(max, item)) {
            (Some(min_c), Some(max_c)) => min_c != Ordering::Greater && max_c != Ordering::Less,
            _ => true,
        }
    };
    match op {
        PredicateOp::IsNull => null_count > 0,
        PredicateOp::IsNotNull => null_count < row_count,
        PredicateOp::Cmp(op, target) => {
            if null_count >= row_count || target.is_null_or_absent() {
                return false;
            }
            if !min_max_ok {
                return true;
            }
            if temporal_family_mismatch(min, target) || temporal_family_mismatch(max, target) {
                return false;
            }
            let (Some(min_c), Some(max_c)) = (
                cmp_stats_scalars(min, target),
                cmp_stats_scalars(max, target),
            ) else {
                return true;
            };
            match op {
                CmpOp::Eq => min_c != Ordering::Greater && max_c != Ordering::Less,
                CmpOp::Ne => {
                    matches!(min, ScalarValue::Float64(_))
                        || matches!(max, ScalarValue::Float64(_))
                        || matches!(target, ScalarValue::Float64(_))
                        || !(min_c == Ordering::Equal && max_c == Ordering::Equal)
                }
                CmpOp::Lt => min_c == Ordering::Less,
                CmpOp::Le => min_c != Ordering::Greater,
                CmpOp::Gt => max_c == Ordering::Greater,
                CmpOp::Ge => max_c != Ordering::Less,
            }
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            if null_count >= row_count || lo.is_null_or_absent() || hi.is_null_or_absent() {
                return false;
            }
            if let Some(o) = cmp_stats_scalars(lo, hi)
                && (o == Ordering::Greater
                    || (o == Ordering::Equal && !(*lo_inclusive && *hi_inclusive)))
            {
                return false;
            }
            if !min_max_ok {
                return true;
            }
            if temporal_family_mismatch(min, lo) || temporal_family_mismatch(max, hi) {
                return false;
            }
            let (Some(max_lo), Some(min_hi)) =
                (cmp_stats_scalars(max, lo), cmp_stats_scalars(min, hi))
            else {
                return true;
            };
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            lo_op.matches(max_lo) && hi_op.matches(min_hi)
        }
        PredicateOp::InList(list) => {
            if null_count >= row_count || list.is_empty() {
                return false;
            }
            list.iter()
                .filter(|v| !v.is_null_or_absent())
                .any(|item| !min_max_ok || in_range(item))
        }
        PredicateOp::Prefix(prefix) => {
            if null_count >= row_count {
                return false;
            }
            if !min_max_ok {
                return true;
            }
            let (Some(min_b), Some(max_b)) = (scalar_as_bytes(min), scalar_as_bytes(max)) else {
                return true;
            };
            let p = prefix.as_bytes();
            max_b >= p && prefix_exclusive_upper(p).is_none_or(|hi| min_b < hi.as_slice())
        }
        PredicateOp::Or(ops) => ops
            .iter()
            .any(|sub| eval_stats_op_may_match(sub, min, max, null_count, row_count)),
    }
}

/// Fixed-capacity stack unsigned big integer (up to 1,792 bits) for exact decimal-vs-f64 compares.
struct StackUint {
    limbs: [u64; 28],
    len: usize,
}

impl StackUint {
    fn from_u128(v: u128) -> Self {
        let mut limbs = [0u64; 28];
        let (lo, hi) = (v as u64, (v >> 64) as u64);
        limbs[0] = lo;
        limbs[1] = hi;
        let len = if hi != 0 { 2 } else { usize::from(lo != 0) };
        Self { limbs, len }
    }

    fn mul_small(&mut self, factor: u64) {
        if self.len == 0 || factor == 1 {
            return;
        }
        let mut carry = 0u128;
        for limb in &mut self.limbs[..self.len] {
            let prod = u128::from(*limb) * u128::from(factor) + carry;
            *limb = prod as u64;
            carry = prod >> 64;
        }
        if carry != 0 {
            self.limbs[self.len] = carry as u64;
            self.len += 1;
        }
    }

    fn mul_pow10(&mut self, mut exp: u32) {
        while exp >= 9 {
            self.mul_small(1_000_000_000);
            exp -= 9;
        }
        if exp > 0 {
            self.mul_small(10u64.pow(exp));
        }
    }

    fn shl_bits(&mut self, shift: u32) {
        if self.len == 0 || shift == 0 {
            return;
        }
        let (word_shift, bit_shift) = ((shift / 64) as usize, shift % 64);
        let mut tmp = [0u64; 28];
        let mut carry = 0u64;
        for i in 0..self.len {
            let cur = self.limbs[i];
            tmp[i + word_shift] = (cur << bit_shift) | carry;
            carry = if bit_shift == 0 {
                0
            } else {
                cur >> (64 - bit_shift)
            };
        }
        self.len += word_shift + usize::from(carry != 0);
        if carry != 0 {
            tmp[self.len - 1] = carry;
        }
        self.limbs = tmp;
    }

    fn cmp_exact(&self, other: &Self) -> Ordering {
        self.len.cmp(&other.len).then_with(|| {
            (0..self.len)
                .rev()
                .find_map(|i| match self.limbs[i].cmp(&other.limbs[i]) {
                    Ordering::Equal => None,
                    ord => Some(ord),
                })
                .unwrap_or(Ordering::Equal)
        })
    }
}

pub(crate) fn cmp_decimal_vs_f64(v: i128, scale: i8, f: f64) -> Option<Ordering> {
    if scale == 0
        && let Ok(i64v) = i64::try_from(v)
    {
        return cmp_i64_f64(i64v, f);
    }
    if f.is_nan() {
        return None;
    }
    if f.is_infinite() {
        return Some(if f.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    if f == 0.0 {
        return Some(v.cmp(&0));
    }
    if v == 0 {
        return Some(if f.is_sign_negative() {
            Ordering::Greater
        } else {
            Ordering::Less
        });
    }
    let v_neg = v < 0;
    if v_neg != f.is_sign_negative() {
        return Some(if v_neg {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let bits = f.to_bits();
    let (exp_raw, frac) = (((bits >> 52) & 0x7FF) as i32, bits & ((1u64 << 52) - 1));
    let (mant, exp2) = if exp_raw == 0 {
        (frac, -1074i32)
    } else {
        ((1u64 << 52) | frac, exp_raw - 1075)
    };
    let abs_v = v.unsigned_abs();
    let v_bits = (128 - abs_v.leading_zeros()) as i64;
    let m_bits = (64 - mant.leading_zeros()) as i64;
    let f_log2_lo = (i64::from(exp2) + m_bits - 1) * 1_000_000;
    let f_log2_hi = (i64::from(exp2) + m_bits) * 1_000_000;
    let s = i64::from(scale);
    let (v_log2_lo, v_log2_hi) = if s >= 0 {
        (
            (v_bits - 1) * 1_000_000 - s * 3_321_929,
            v_bits * 1_000_000 - s * 3_321_928,
        )
    } else {
        (
            (v_bits - 1) * 1_000_000 + (-s) * 3_321_928,
            v_bits * 1_000_000 + (-s) * 3_321_929,
        )
    };
    let mag_ord = if v_log2_hi <= f_log2_lo {
        Ordering::Less
    } else if v_log2_lo >= f_log2_hi {
        Ordering::Greater
    } else {
        let (mut lhs, mut rhs) = (
            StackUint::from_u128(abs_v),
            StackUint::from_u128(u128::from(mant)),
        );
        if scale < 0 {
            lhs.mul_pow10((-i32::from(scale)) as u32);
        } else if scale > 0 {
            rhs.mul_pow10(scale as u32);
        }
        if exp2 < 0 {
            lhs.shl_bits((-exp2) as u32);
        } else if exp2 > 0 {
            rhs.shl_bits(exp2 as u32);
        }
        lhs.cmp_exact(&rhs)
    };
    Some(if v_neg { mag_ord.reverse() } else { mag_ord })
}

#[inline]
fn eval_opt_ord(ord: Option<Ordering>, op: CmpOp) -> bool {
    ord.map_or(op == CmpOp::Ne, |o| op.matches(o))
}

fn cmp_f64_vs_scalar(v: f64, target: &ScalarValue, op: CmpOp) -> Option<bool> {
    if let Some(rhs) = scalar_as_f64(target) {
        return Some(eval_f64_cmp(v, rhs, op));
    }
    let (val, scale) = scalar_as_decimal(target)?;
    Some(eval_opt_ord(
        cmp_decimal_vs_f64(val, scale, v).map(Ordering::reverse),
        op,
    ))
}

fn cmp_i128_vs_scalar(v: i128, target: &ScalarValue, op: CmpOp) -> Option<bool> {
    if let Some((rhs, scale)) = scalar_as_decimal(target) {
        Some(op.matches(cmp_decimal128_exact(v, 0, rhs, scale)))
    } else if let ScalarValue::Float64(rhs) = *target {
        Some(eval_opt_ord(cmp_decimal_vs_f64(v, 0, rhs), op))
    } else {
        None
    }
}

#[inline(always)]
fn push_where(
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
    mut pred: impl FnMut(usize) -> bool,
) {
    let max_out = sel_in.map_or(raw_len, <[u32]>::len);
    if max_out == 0 {
        return;
    }
    let base = sel_out.len();
    sel_out.reserve(max_out);
    let dst = sel_out.as_mut_ptr();
    let mut n = 0usize;
    match sel_in {
        None => {
            for r in 0..raw_len {
                let keep = pred(r);
                // SAFETY: `n <= r < raw_len == max_out`, so `base + n < sel_out.capacity()`.
                unsafe {
                    dst.add(base + n).write(r as u32);
                }
                n += usize::from(keep);
            }
        }
        Some(sel) => {
            for &r in sel {
                let keep = pred(r as usize);
                // SAFETY: `n < sel.len() == max_out`, so `base + n < sel_out.capacity()`.
                unsafe {
                    dst.add(base + n).write(r);
                }
                n += usize::from(keep);
            }
        }
    }
    // SAFETY: Every element in `base..base + n` was written above and `n <= max_out`.
    unsafe {
        sel_out.set_len(base + n);
    }
}

#[inline(always)]
fn eval_flat_where<T: Copy>(
    vals: &[T],
    col: &ColumnVector<'_>,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
    mut pred: impl FnMut(T) -> bool,
) {
    let max_out = sel_in.map_or(raw_len, <[u32]>::len);
    if max_out == 0 {
        return;
    }
    let base = sel_out.len();
    sel_out.reserve(max_out);
    let dst = sel_out.as_mut_ptr();
    let mut n = 0usize;
    macro_rules! emit {
        ($row:expr, $keep:expr) => {{
            // SAFETY: Every caller loop executes at most `max_out` times with `n <= iter`, so
            // `base + n < base + max_out <= sel_out.capacity()`.
            unsafe { dst.add(base + n).write($row) };
            n += usize::from($keep);
        }};
    }
    match (sel_in, col.validity()) {
        (None, None) => {
            let full = raw_len / 64;
            for blk in 0..full {
                let row_base = blk * 64;
                let mut mask = [0u8; 64];
                for (m, &v) in mask.iter_mut().zip(&vals[row_base..row_base + 64]) {
                    *m = u8::from(pred(v));
                }
                for (j, &m) in mask.iter().enumerate() {
                    emit!((row_base + j) as u32, m);
                }
            }
            for (j, &v) in vals[full * 64..raw_len].iter().enumerate() {
                emit!((full * 64 + j) as u32, pred(v));
            }
        }
        (None, Some(bm)) => {
            let words = bm.words();
            let full = raw_len / 64;
            for (blk, &w) in words[..full].iter().enumerate() {
                if w == 0 {
                    continue;
                }
                let row_base = blk * 64;
                let mut mask = [0u8; 64];
                for (m, &v) in mask.iter_mut().zip(&vals[row_base..row_base + 64]) {
                    *m = u8::from(pred(v));
                }
                if w == u64::MAX {
                    for (j, &m) in mask.iter().enumerate() {
                        emit!((row_base + j) as u32, m);
                    }
                } else {
                    for (j, &m) in mask.iter().enumerate() {
                        emit!((row_base + j) as u32, (m != 0) & (((w >> j) & 1) != 0));
                    }
                }
            }
            let tail = full * 64;
            if tail < raw_len && words[full] != 0 {
                let w = words[full];
                for (j, &v) in vals[tail..raw_len].iter().enumerate() {
                    emit!((tail + j) as u32, (((w >> j) & 1) != 0) & pred(v));
                }
            }
        }
        (Some(sel), None) => {
            for &r in sel {
                emit!(r, pred(vals[r as usize]));
            }
        }
        (Some(sel), Some(bm)) => {
            let words = bm.words();
            for &r in sel {
                let idx = r as usize;
                emit!(
                    r,
                    (((words[idx >> 6] >> (idx & 63)) & 1) != 0) & pred(vals[idx])
                );
            }
        }
    }
    // SAFETY: Every element in `base..base + n` was written above and `n <= max_out`.
    unsafe { sel_out.set_len(base + n) };
}

#[inline]
fn push_all_valid_rows(
    col: &ColumnVector<'_>,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match col.validity() {
        None => push_all_rows(sel_in, raw_len, sel_out),
        Some(bm) => {
            let words = bm.words();
            push_where(sel_in, raw_len, sel_out, |r| {
                ((words[r >> 6] >> (r & 63)) & 1) != 0
            });
        }
    }
}

#[inline(always)]
fn eval_ord_cmp<T: Copy + PartialOrd>(
    vals: &[T],
    col: &ColumnVector<'_>,
    cmp: CmpOp,
    rhs: T,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match cmp {
        CmpOp::Eq => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| v == rhs),
        CmpOp::Ne => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| v != rhs),
        CmpOp::Lt => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| v < rhs),
        CmpOp::Le => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| v <= rhs),
        CmpOp::Gt => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| v > rhs),
        CmpOp::Ge => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| v >= rhs),
    }
}

#[inline]
fn eval_in_targets<T: Copy + PartialOrd>(
    vals: &[T],
    col: &ColumnVector<'_>,
    targets: &[T],
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match targets {
        [] => {}
        &[single] => eval_ord_cmp(vals, col, CmpOp::Eq, single, sel_in, raw_len, sel_out),
        slice => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| slice.contains(&v)),
    }
}

trait NativeInt: Copy + Ord + Into<i128> + TryFrom<i128> {
    const MIN_I128: i128;
    const MAX_I128: i128;
    const MIN_VAL: Self;
    const MAX_VAL: Self;
}

macro_rules! impl_native_int {
    ($($t:ty),+) => {$(
        impl NativeInt for $t {
            const MIN_I128: i128 = Self::MIN as i128;
            const MAX_I128: i128 = Self::MAX as i128;
            const MIN_VAL: Self = Self::MIN;
            const MAX_VAL: Self = Self::MAX;
        }
    )+};
}
impl_native_int!(i32, i64, u64, i128);

#[inline]
fn eval_native_int_cmp_i128<T: NativeInt>(
    vals: &[T],
    col: &ColumnVector<'_>,
    cmp: CmpOp,
    rhs: i128,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    if let Ok(rhs_t) = T::try_from(rhs) {
        eval_ord_cmp(vals, col, cmp, rhs_t, sel_in, raw_len, sel_out);
    } else if cmp.matches(if rhs < T::MIN_I128 {
        Ordering::Greater
    } else {
        Ordering::Less
    }) {
        push_all_valid_rows(col, sel_in, raw_len, sel_out);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_native_int_between_i128<T: NativeInt>(
    vals: &[T],
    col: &ColumnVector<'_>,
    lo: i128,
    hi: i128,
    lo_inc: bool,
    hi_inc: bool,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    let (Some(lo_eff), Some(hi_eff)) = (
        if lo_inc { Some(lo) } else { lo.checked_add(1) },
        if hi_inc { Some(hi) } else { hi.checked_sub(1) },
    ) else {
        return;
    };
    if lo_eff > T::MAX_I128 || hi_eff < T::MIN_I128 || lo_eff > hi_eff {
        return;
    }
    let lo_t = T::try_from(lo_eff.max(T::MIN_I128)).unwrap_or(T::MIN_VAL);
    let hi_t = T::try_from(hi_eff.min(T::MAX_I128)).unwrap_or(T::MAX_VAL);
    if lo_t == T::MIN_VAL && hi_t == T::MAX_VAL {
        push_all_valid_rows(col, sel_in, raw_len, sel_out);
    } else {
        eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| {
            (v >= lo_t) & (v <= hi_t)
        });
    }
}

#[inline(always)]
fn eval_rows(
    col: &ColumnVector,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
    mut pred: impl FnMut(usize) -> bool,
) {
    match col.validity() {
        None => push_where(sel_in, raw_len, sel_out, pred),
        Some(bm) => {
            let words = bm.words();
            push_where(sel_in, raw_len, sel_out, |r| {
                ((words[r >> 6] >> (r & 63)) & 1) != 0 && pred(r)
            });
        }
    }
}

fn eval_int_slice<T: NativeInt>(
    vals: &[T],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match op {
        PredicateOp::Cmp(cmp, target) => {
            if let Some(rhs) = scalar_as_i128(target) {
                eval_native_int_cmp_i128(vals, col, *cmp, rhs, sel_in, raw_len, sel_out);
            } else if cmp_i128_vs_scalar(vals[0].into(), target, *cmp).is_some() {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    cmp_i128_vs_scalar(vals[i].into(), target, *cmp).unwrap_or(false)
                });
            }
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            if let (Some(lo_v), Some(hi_v)) = (scalar_as_i128(lo), scalar_as_i128(hi)) {
                eval_native_int_between_i128(
                    vals,
                    col,
                    lo_v,
                    hi_v,
                    *lo_inclusive,
                    *hi_inclusive,
                    sel_in,
                    raw_len,
                    sel_out,
                );
            } else {
                let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
                if cmp_i128_vs_scalar(vals[0].into(), lo, lo_op).is_some()
                    && cmp_i128_vs_scalar(vals[0].into(), hi, hi_op).is_some()
                {
                    eval_rows(col, sel_in, raw_len, sel_out, |i| {
                        cmp_i128_vs_scalar(vals[i].into(), lo, lo_op).unwrap_or(false)
                            && cmp_i128_vs_scalar(vals[i].into(), hi, hi_op).unwrap_or(false)
                    });
                }
            }
        }
        PredicateOp::InList(list) if !list.is_empty() => {
            if !list
                .iter()
                .any(|s| matches!(s, ScalarValue::Float64(_) | ScalarValue::Decimal128 { .. }))
            {
                let targets: Vec<T> = list
                    .iter()
                    .filter_map(scalar_as_i128)
                    .filter_map(|x| T::try_from(x).ok())
                    .collect();
                eval_in_targets(vals, col, &targets, sel_in, raw_len, sel_out);
            } else {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    list.iter()
                        .any(|s| cmp_i128_vs_scalar(vals[i].into(), s, CmpOp::Eq).unwrap_or(false))
                });
            }
        }
        _ => {}
    }
}

fn eval_f64_slice(
    vals: &[f64],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match op {
        PredicateOp::Cmp(cmp, target) => {
            if let Some(rhs) = scalar_as_f64(target) {
                eval_ord_cmp(vals, col, *cmp, rhs, sel_in, raw_len, sel_out);
            } else if cmp_f64_vs_scalar(vals[0], target, *cmp).is_some() {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    cmp_f64_vs_scalar(vals[i], target, *cmp).unwrap_or(false)
                });
            }
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            if let (Some(lo_v), Some(hi_v)) = (scalar_as_f64(lo), scalar_as_f64(hi)) {
                match (*lo_inclusive, *hi_inclusive) {
                    (true, true) => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| {
                        (v >= lo_v) & (v <= hi_v)
                    }),
                    (true, false) => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| {
                        (v >= lo_v) & (v < hi_v)
                    }),
                    (false, true) => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| {
                        (v > lo_v) & (v <= hi_v)
                    }),
                    (false, false) => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| {
                        (v > lo_v) & (v < hi_v)
                    }),
                }
            } else {
                let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
                if cmp_f64_vs_scalar(vals[0], lo, lo_op).is_some()
                    && cmp_f64_vs_scalar(vals[0], hi, hi_op).is_some()
                {
                    eval_rows(col, sel_in, raw_len, sel_out, |i| {
                        cmp_f64_vs_scalar(vals[i], lo, lo_op).unwrap_or(false)
                            && cmp_f64_vs_scalar(vals[i], hi, hi_op).unwrap_or(false)
                    });
                }
            }
        }
        PredicateOp::InList(list) if !list.is_empty() => {
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                list.iter()
                    .any(|s| cmp_f64_vs_scalar(vals[i], s, CmpOp::Eq).unwrap_or(false))
            });
        }
        _ => {}
    }
}

fn eval_bool_slice(
    vals: &[u8],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    let (mut keep_false, mut keep_true) = (false, false);
    match op {
        PredicateOp::Cmp(cmp, ScalarValue::Bool(rhs)) => {
            keep_false = cmp.matches(false.cmp(rhs));
            keep_true = cmp.matches(true.cmp(rhs));
        }
        PredicateOp::Between {
            lo: ScalarValue::Bool(lo_b),
            hi: ScalarValue::Bool(hi_b),
            lo_inclusive,
            hi_inclusive,
        } => {
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            keep_false = lo_op.matches(false.cmp(lo_b)) && hi_op.matches(false.cmp(hi_b));
            keep_true = lo_op.matches(true.cmp(lo_b)) && hi_op.matches(true.cmp(hi_b));
        }
        PredicateOp::InList(list) => {
            for item in list {
                if let ScalarValue::Bool(b) = *item {
                    keep_true |= b;
                    keep_false |= !b;
                }
            }
        }
        _ => {}
    }
    match (keep_false, keep_true) {
        (false, false) => {}
        (true, true) => push_all_valid_rows(col, sel_in, raw_len, sel_out),
        (false, true) => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| v != 0),
        (true, false) => eval_flat_where(vals, col, sel_in, raw_len, sel_out, |v| v == 0),
    }
}

fn eval_date32_slice(
    vals: &[i32],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match op {
        PredicateOp::Cmp(cmp, ScalarValue::Date32(rhs)) => {
            eval_ord_cmp(vals, col, *cmp, *rhs, sel_in, raw_len, sel_out);
        }
        PredicateOp::Between {
            lo: ScalarValue::Date32(lo),
            hi: ScalarValue::Date32(hi),
            lo_inclusive,
            hi_inclusive,
        } => eval_native_int_between_i128(
            vals,
            col,
            i128::from(*lo),
            i128::from(*hi),
            *lo_inclusive,
            *hi_inclusive,
            sel_in,
            raw_len,
            sel_out,
        ),
        PredicateOp::InList(list) if !list.is_empty() => {
            let targets: Vec<i32> = list
                .iter()
                .filter_map(|s| match *s {
                    ScalarValue::Date32(d) => Some(d),
                    _ => None,
                })
                .collect();
            eval_in_targets(vals, col, &targets, sel_in, raw_len, sel_out);
        }
        _ => {}
    }
}

#[inline]
const fn ts_scalar_to_col_ticks(
    s: &ScalarValue,
    col_unit: super::TimeUnit,
) -> Option<(i128, bool)> {
    let ScalarValue::Timestamp64 { ticks, unit, .. } = *s else {
        return None;
    };
    if unit as u8 == col_unit as u8 {
        return Some((ticks as i128, false));
    }
    let col_scale = 1_000_000_000 / col_unit.ticks_per_sec();
    let rhs_ns = timestamp_to_nanos(ticks, unit);
    Some((
        rhs_ns.div_euclid(col_scale),
        rhs_ns.rem_euclid(col_scale) != 0,
    ))
}

fn eval_timestamp64_slice(
    vals: &[i64],
    col: &ColumnVector,
    col_unit: super::TimeUnit,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match op {
        PredicateOp::Cmp(cmp, target) => {
            let Some((q, has_rem)) = ts_scalar_to_col_ticks(target, col_unit) else {
                return;
            };
            if !has_rem {
                eval_native_int_cmp_i128(vals, col, *cmp, q, sel_in, raw_len, sel_out);
            } else {
                match cmp {
                    CmpOp::Eq => {}
                    CmpOp::Ne => push_all_valid_rows(col, sel_in, raw_len, sel_out),
                    CmpOp::Lt | CmpOp::Le => {
                        eval_native_int_cmp_i128(vals, col, CmpOp::Le, q, sel_in, raw_len, sel_out);
                    }
                    CmpOp::Gt | CmpOp::Ge => {
                        eval_native_int_cmp_i128(vals, col, CmpOp::Gt, q, sel_in, raw_len, sel_out);
                    }
                }
            }
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let (Some((lo_q, lo_rem)), Some((hi_q, hi_rem))) = (
                ts_scalar_to_col_ticks(lo, col_unit),
                ts_scalar_to_col_ticks(hi, col_unit),
            ) else {
                return;
            };
            eval_native_int_between_i128(
                vals,
                col,
                lo_q,
                hi_q,
                !lo_rem && *lo_inclusive,
                hi_rem || *hi_inclusive,
                sel_in,
                raw_len,
                sel_out,
            );
        }
        PredicateOp::InList(list) if !list.is_empty() => {
            let targets: Vec<i64> = list
                .iter()
                .filter_map(|s| ts_scalar_to_col_ticks(s, col_unit))
                .filter(|&(_, rem)| !rem)
                .filter_map(|(q, _)| i64::try_from(q).ok())
                .collect();
            eval_in_targets(vals, col, &targets, sel_in, raw_len, sel_out);
        }
        _ => {}
    }
}

fn eval_string_view_slice(
    views: &[StringView],
    buffers: &[BufferBacking<'_>],
    col: &ColumnVector,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    match op {
        PredicateOp::Cmp(cmp @ (CmpOp::Eq | CmpOp::Ne), target) => {
            let Some(rhs) = scalar_as_bytes(target) else {
                return;
            };
            let want_eq = matches!(cmp, CmpOp::Eq);
            if let Some(inline_target) = StringView::try_new_inline(rhs) {
                let (head, tail) = (inline_target.head_u64(), inline_target.raw_tail());
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    let sv = views[i];
                    (sv.head_u64() == head && sv.raw_tail() == tail) == want_eq
                });
            } else {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    views[i].eq_bytes(rhs, buffers) == want_eq
                });
            }
        }
        PredicateOp::Cmp(cmp, target) => {
            let Some(rhs) = scalar_as_bytes(target) else {
                return;
            };
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                cmp.matches(views[i].as_bytes(buffers).cmp(rhs))
            });
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let (Some(lo_b), Some(hi_b)) = (scalar_as_bytes(lo), scalar_as_bytes(hi)) else {
                return;
            };
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                let b = views[i].as_bytes(buffers);
                lo_op.matches(b.cmp(lo_b)) && hi_op.matches(b.cmp(hi_b))
            });
        }
        PredicateOp::InList(list) => {
            let targets: Vec<&[u8]> = list.iter().filter_map(scalar_as_bytes).collect();
            if !targets.is_empty() {
                eval_rows(col, sel_in, raw_len, sel_out, |i| {
                    targets.iter().any(|rhs| views[i].eq_bytes(rhs, buffers))
                });
            }
        }
        PredicateOp::Prefix(prefix) => {
            let p = prefix.as_bytes();
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                views[i].as_bytes(buffers).starts_with(p)
            });
        }
        _ => {}
    }
}

pub(super) fn cmp_scalar_exact(a: &ScalarValue, b: &ScalarValue) -> Option<Ordering> {
    cmp_stats_scalars(a, b).or_else(|| match (a, b) {
        (ScalarValue::Float64(fa), _) => scalar_as_decimal(b)
            .and_then(|(v, s)| cmp_decimal_vs_f64(v, s, *fa).map(Ordering::reverse)),
        (_, ScalarValue::Float64(fb)) => {
            scalar_as_decimal(a).and_then(|(v, s)| cmp_decimal_vs_f64(v, s, *fb))
        }
        _ => None,
    })
}

fn eval_constant_scalar(value: &ScalarValue, op: &PredicateOp) -> bool {
    if let PredicateOp::Or(ops) = op {
        return ops.iter().any(|sub| eval_constant_scalar(value, sub));
    }
    if value.is_null() {
        return matches!(op, PredicateOp::IsNull);
    }
    if value.is_absent() {
        return false;
    }
    let is_num =
        |s: &ScalarValue| matches!(s, ScalarValue::Float64(_)) || scalar_as_decimal(s).is_some();
    match op {
        PredicateOp::IsNull => false,
        PredicateOp::IsNotNull => true,
        PredicateOp::Cmp(cmp, target) => {
            if is_num(value)
                && is_num(target)
                && (matches!(value, ScalarValue::Float64(f) if f.is_nan())
                    || matches!(target, ScalarValue::Float64(f) if f.is_nan()))
            {
                return matches!(cmp, CmpOp::Ne);
            }
            cmp_scalar_exact(value, target).is_some_and(|ord| cmp.matches(ord))
        }
        PredicateOp::Between {
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let (lo_op, hi_op) = bound_ops(*lo_inclusive, *hi_inclusive);
            cmp_scalar_exact(value, lo).is_some_and(|o| lo_op.matches(o))
                && cmp_scalar_exact(value, hi).is_some_and(|o| hi_op.matches(o))
        }
        PredicateOp::InList(list) => list
            .iter()
            .any(|item| cmp_scalar_exact(value, item) == Some(Ordering::Equal)),
        PredicateOp::Prefix(prefix) => {
            scalar_as_bytes(value).is_some_and(|b| b.starts_with(prefix.as_bytes()))
        }
        PredicateOp::Or(_) => unreachable!(),
    }
}

fn dict_match_mask(values: &ColumnVector<'_>, op: &PredicateOp) -> Vec<bool> {
    let mut dict_sel = Vec::new();
    eval_column_predicate(values, op, None, values.len(), &mut dict_sel);
    let mut dm = vec![false; values.len()];
    for idx in dict_sel {
        dm[idx as usize] = true;
    }
    dm
}

/// Evaluates `op` against `col`, appending every matching physical row index into `sel_out`.
pub fn eval_column_predicate(
    col: &ColumnVector<'_>,
    op: &PredicateOp,
    sel_in: Option<&[u32]>,
    raw_len: usize,
    sel_out: &mut Vec<u32>,
) {
    sel_out.clear();
    if raw_len == 0 {
        return;
    }

    if let PredicateOp::Or(ops) = op {
        match ops.as_slice() {
            [] => {}
            [only] => eval_column_predicate(col, only, sel_in, raw_len, sel_out),
            many => {
                let mut bits = vec![0u64; raw_len.div_ceil(64)];
                let mut tmp = Vec::new();
                for sub in many {
                    eval_column_predicate(col, sub, sel_in, raw_len, &mut tmp);
                    for &r in &tmp {
                        let idx = r as usize;
                        bits[idx >> 6] |= 1u64 << (idx & 63);
                    }
                }
                push_where(sel_in, raw_len, sel_out, |r| {
                    ((bits[r >> 6] >> (r & 63)) & 1) != 0
                });
            }
        }
        return;
    }

    if matches!(op, PredicateOp::IsNull | PredicateOp::IsNotNull) {
        let want_null = matches!(op, PredicateOp::IsNull);
        match &col.data {
            ColumnData::Constant { value, .. } if value.is_null_or_absent() => {
                if want_null && value.is_null() {
                    push_all_rows(sel_in, raw_len, sel_out);
                }
            }
            ColumnData::Dictionary { keys, values } => {
                let dm = dict_match_mask(values, op);
                push_where(sel_in, raw_len, sel_out, |r| {
                    if col.is_valid(r) {
                        dm[keys.get(r)]
                    } else {
                        want_null && col.is_null(r)
                    }
                });
            }
            ColumnData::Variant(vc) => push_where(sel_in, raw_len, sel_out, |r| {
                if col.is_valid(r) {
                    vc.value_ref(r).is_none_or(|v| v.is_null()) == want_null
                } else {
                    want_null && col.is_null(r)
                }
            }),
            _ => match (col.validity(), col.has_absent()) {
                (None, _) if !want_null => push_all_rows(sel_in, raw_len, sel_out),
                (None, _) => {}
                (Some(bm), false) => {
                    push_where(sel_in, raw_len, sel_out, |r| bm.is_valid(r) != want_null)
                }
                (Some(_), true) => push_where(sel_in, raw_len, sel_out, |r| {
                    if want_null {
                        col.is_null(r)
                    } else {
                        col.is_valid(r)
                    }
                }),
            },
        }
        return;
    }

    match (&col.logical_type, &col.data) {
        (LogicalType::Date32, ColumnData::FlatI32(v)) => {
            eval_date32_slice(v, col, op, sel_in, raw_len, sel_out);
            return;
        }
        (LogicalType::Timestamp64 { unit, .. }, ColumnData::FlatI64(v)) => {
            eval_timestamp64_slice(v, col, *unit, op, sel_in, raw_len, sel_out);
            return;
        }
        (
            LogicalType::Decimal { scale, .. },
            ColumnData::FlatI32(_) | ColumnData::FlatI64(_) | ColumnData::FlatI128(_),
        ) if *scale != 0 => {
            eval_rows(col, sel_in, raw_len, sel_out, |i| {
                eval_constant_scalar(&col.slice_row_typed_scalar(i), op)
            });
            return;
        }
        _ => {}
    }

    match &col.data {
        ColumnData::FlatI32(v) => eval_int_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatI64(v) => eval_int_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatU64(v) => eval_int_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatI128(v) => eval_int_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatF64(v) => eval_f64_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::FlatBool(v) => eval_bool_slice(v, col, op, sel_in, raw_len, sel_out),
        ColumnData::StringView { views, buffers } => {
            eval_string_view_slice(views, buffers.as_slice(), col, op, sel_in, raw_len, sel_out)
        }
        ColumnData::Dictionary { keys, values } => {
            let dm = dict_match_mask(values, op);
            if dm.iter().any(|&m| m) {
                eval_rows(col, sel_in, raw_len, sel_out, |i| dm[keys.get(i)]);
            }
        }
        ColumnData::Constant { value, .. } => {
            if eval_constant_scalar(value, op) {
                eval_rows(col, sel_in, raw_len, sel_out, |_| true);
            }
        }
        ColumnData::Variant(vc) => eval_rows(col, sel_in, raw_len, sel_out, |i| {
            vc.value_ref(i).is_some_and(|v| v.eval_predicate(op))
        }),
        ColumnData::Struct { .. } | ColumnData::List { .. } => {}
    }
}

#[inline]
fn push_all_rows(sel_in: Option<&[u32]>, raw_len: usize, sel_out: &mut Vec<u32>) {
    match sel_in {
        Some(sel) => sel_out.extend_from_slice(sel),
        None => sel_out.extend(0..raw_len as u32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{LogicalType, ValidityBitmap};
    use alloc::boxed::Box;
    use alloc::sync::Arc;

    #[test]
    fn stats_pruning_soundness() {
        let (min, max) = (ScalarValue::Int64(10), ScalarValue::Int64(20));
        let may = |op, lo: &ScalarValue, hi: &ScalarValue, nulls, rows| {
            eval_stats_may_match(&ScanPredicate { col: 0, op }, lo, hi, nulls, rows)
        };
        assert!(may(
            PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(15)),
            &min,
            &max,
            0,
            100
        ));
        assert!(!may(
            PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(25)),
            &min,
            &max,
            0,
            100
        ));
        assert!(!may(
            PredicateOp::Cmp(CmpOp::Lt, ScalarValue::Int64(10)),
            &min,
            &max,
            0,
            100
        ));
        assert!(may(
            PredicateOp::Cmp(CmpOp::Le, ScalarValue::Int64(10)),
            &min,
            &max,
            0,
            100
        ));
        assert!(!may(
            PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Int64(10)),
            &ScalarValue::Int64(10),
            &ScalarValue::Int64(10),
            0,
            100
        ));
        assert!(!may(
            PredicateOp::Between {
                lo: ScalarValue::Int64(21),
                hi: ScalarValue::Int64(30),
                lo_inclusive: true,
                hi_inclusive: true
            },
            &min,
            &max,
            0,
            100
        ));
        assert!(!may(PredicateOp::IsNull, &min, &max, 0, 100));
        assert!(!may(
            PredicateOp::IsNotNull,
            &ScalarValue::Null,
            &ScalarValue::Null,
            100,
            100
        ));
        assert!(!may(
            PredicateOp::InList(vec![ScalarValue::Int64(1), ScalarValue::Int64(99)]),
            &min,
            &max,
            0,
            100
        ));
        assert!(may(
            PredicateOp::InList(vec![ScalarValue::Int64(1), ScalarValue::Int64(20)]),
            &min,
            &max,
            0,
            100
        ));
        assert!(may(
            PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Float64(5.0)),
            &ScalarValue::Float64(5.0),
            &ScalarValue::Float64(5.0),
            0,
            100
        ));
        let (smin, smax) = (
            ScalarValue::Utf8(String::from("aaa")),
            ScalarValue::Utf8(String::from("fon")),
        );
        assert!(!may(
            PredicateOp::Prefix(String::from("foo")),
            &smin,
            &smax,
            0,
            10
        ));
        assert!(!may(
            PredicateOp::Prefix(String::from("foo")),
            &ScalarValue::Utf8(String::from("fop")),
            &ScalarValue::Utf8(String::from("zzz")),
            0,
            10
        ));
        assert!(may(
            PredicateOp::Prefix(String::from("foo")),
            &ScalarValue::Utf8(String::from("aaa")),
            &ScalarValue::Utf8(String::from("zzz")),
            0,
            10
        ));
        assert!(may(PredicateOp::Prefix(String::new()), &smin, &smax, 0, 10));
        assert!(!may(PredicateOp::Or(vec![]), &min, &max, 0, 10));
        assert!(may(
            PredicateOp::Or(vec![
                PredicateOp::IsNull,
                PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(15)),
            ]),
            &ScalarValue::Null,
            &ScalarValue::Null,
            10,
            10
        ));
        assert!(!may(
            PredicateOp::Or(vec![
                PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(1)),
                PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(99)),
            ]),
            &min,
            &max,
            0,
            10
        ));
    }

    #[test]
    fn prefix_and_or_column_predicate_eval() {
        use super::super::BufferBackingList;
        let strs = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    StringView::new_inline(b"foo"),
                    StringView::new_inline(b"foobar"),
                    StringView::new_inline(b"fop"),
                    StringView::new_inline(b"bar"),
                ],
                buffers: BufferBackingList::Empty,
            },
        );
        let mut out = Vec::new();
        eval_column_predicate(
            &strs,
            &PredicateOp::Prefix(String::from("foo")),
            None,
            4,
            &mut out,
        );
        assert_eq!(out, vec![0, 1]);
        eval_column_predicate(
            &strs,
            &PredicateOp::Or(vec![
                PredicateOp::Prefix(String::from("foo")),
                PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("foobar"))),
                PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("bar"))),
            ]),
            Some(&[3, 1, 0]),
            4,
            &mut out,
        );
        assert_eq!(out, vec![3, 1, 0]);
        let mut bm = ValidityBitmap::all_valid(3);
        bm.set_null(1);
        let ints = ColumnVector::with_validity(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![10, 0, 30]),
            Some(bm),
        );
        eval_column_predicate(
            &ints,
            &PredicateOp::Or(vec![
                PredicateOp::IsNull,
                PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(30)),
            ]),
            None,
            3,
            &mut out,
        );
        assert_eq!(out, vec![1, 2]);
    }

    #[test]
    fn column_predicate_eval_across_types() {
        use super::super::{BufferBacking, BufferBackingList, DictKeys};
        let mut out = Vec::new();
        let mut bm = ValidityBitmap::all_valid(5);
        bm.set_null(2);
        let col_i64 = ColumnVector::with_validity(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![5, 15, 25, 35, 45]),
            Some(bm),
        );
        eval_column_predicate(
            &col_i64,
            &PredicateOp::Between {
                lo: ScalarValue::Int64(15),
                hi: ScalarValue::Int64(45),
                lo_inclusive: true,
                hi_inclusive: false,
            },
            None,
            5,
            &mut out,
        );
        assert_eq!(out, vec![1, 3]);
        eval_column_predicate(&col_i64, &PredicateOp::IsNull, None, 5, &mut out);
        assert_eq!(out, vec![2]);
        eval_column_predicate(
            &col_i64,
            &PredicateOp::IsNotNull,
            Some(&[1, 2, 4]),
            5,
            &mut out,
        );
        assert_eq!(out, vec![1, 4]);

        let backing = b"long_string_value_alpha_long_string_value_beta";
        let col_str = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    StringView::new_inline(b"hi"),
                    StringView::new_outline(&backing[0..23], 0, 0),
                    StringView::new_inline(b"bye"),
                    StringView::new_outline(&backing[24..46], 0, 24),
                ],
                buffers: BufferBackingList::One(BufferBacking::Borrowed(backing)),
            },
        );
        eval_column_predicate(
            &col_str,
            &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("hi"))),
            None,
            4,
            &mut out,
        );
        assert_eq!(out, vec![0]);
        eval_column_predicate(
            &col_str,
            &PredicateOp::InList(vec![
                ScalarValue::Utf8(String::from("bye")),
                ScalarValue::Utf8(String::from("long_string_value_beta")),
            ]),
            None,
            4,
            &mut out,
        );
        assert_eq!(out, vec![2, 3]);

        let dict_col = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Utf8),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(vec![0, 1, 0, 2, 1]),
                values: Arc::new(ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: vec![
                            StringView::new_inline(b"red"),
                            StringView::new_inline(b"green"),
                            StringView::new_inline(b"blue"),
                        ],
                        buffers: BufferBackingList::Empty,
                    },
                )),
            },
        );
        eval_column_predicate(
            &dict_col,
            &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("green"))),
            None,
            5,
            &mut out,
        );
        assert_eq!(out, vec![1, 4]);
    }

    #[test]
    fn temporal_predicates_require_matching_temporal_scalars() {
        use crate::model::columnar::TimeUnit;

        let dcol = ColumnVector::new(LogicalType::Date32, ColumnData::FlatI32(vec![10, 20, 30]));
        let tcol = ColumnVector::new(
            LogicalType::Timestamp64 {
                unit: TimeUnit::Millisecond,
                tz_id: 0,
            },
            ColumnData::FlatI64(vec![1_000, 2_000, 3_000]),
        );
        let mut out = Vec::new();

        // Untyped integer scalars must never match Date32 or Timestamp64 columns.
        for bad in [
            ScalarValue::Int32(20),
            ScalarValue::Int64(20),
            ScalarValue::UInt64(20),
        ] {
            eval_column_predicate(&dcol, &PredicateOp::Cmp(CmpOp::Eq, bad), None, 3, &mut out);
            assert!(out.is_empty());
        }
        for bad in [ScalarValue::Int64(2_000), ScalarValue::UInt64(2_000)] {
            eval_column_predicate(&tcol, &PredicateOp::Cmp(CmpOp::Eq, bad), None, 3, &mut out);
            assert!(out.is_empty());
        }

        // Matching temporal scalars evaluate accurately (including cross-unit Timestamp64).
        eval_column_predicate(
            &dcol,
            &PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Date32(20)),
            None,
            3,
            &mut out,
        );
        assert_eq!(out, vec![1, 2]);
        eval_column_predicate(
            &tcol,
            &PredicateOp::Cmp(
                CmpOp::Eq,
                ScalarValue::Timestamp64 {
                    ticks: 2,
                    tz_id: 0,
                    unit: TimeUnit::Second,
                },
            ),
            None,
            3,
            &mut out,
        );
        assert_eq!(out, vec![1]);

        // Statistics pruning matches the same temporal type discipline.
        assert!(!eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(20)),
            },
            &ScalarValue::Date32(10),
            &ScalarValue::Date32(30),
            0,
            3,
        ));
        assert!(eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Date32(20)),
            },
            &ScalarValue::Date32(10),
            &ScalarValue::Date32(30),
            0,
            3,
        ));
        assert!(!eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(2_000)),
            },
            &ScalarValue::Timestamp64 {
                ticks: 1_000,
                tz_id: 0,
                unit: TimeUnit::Millisecond,
            },
            &ScalarValue::Timestamp64 {
                ticks: 3_000,
                tz_id: 0,
                unit: TimeUnit::Millisecond,
            },
            0,
            3,
        ));
        assert!(eval_stats_may_match(
            &ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(
                    CmpOp::Eq,
                    ScalarValue::Timestamp64 {
                        ticks: 2,
                        tz_id: 0,
                        unit: TimeUnit::Second,
                    },
                ),
            },
            &ScalarValue::Timestamp64 {
                ticks: 1_000,
                tz_id: 0,
                unit: TimeUnit::Millisecond,
            },
            &ScalarValue::Timestamp64 {
                ticks: 3_000,
                tz_id: 0,
                unit: TimeUnit::Millisecond,
            },
            0,
            3,
        ));
    }

    #[test]
    fn native_width_bounds_nan_nulls_and_cross_unit_ts_exact() {
        use crate::model::columnar::TimeUnit;

        let eval = |col: &ColumnVector<'_>, op: PredicateOp| {
            let mut out = Vec::new();
            eval_column_predicate(col, &op, None, col.len(), &mut out);
            out
        };
        let n = 135usize;
        let mut bm = ValidityBitmap::with_capacity(n);
        let (mut v_i64, mut v_u64) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            bm.push((i % 5) != 0);
            v_i64.push(match i {
                1 => i64::MIN,
                2 => i64::MAX,
                _ => i as i64 - 50,
            });
            v_u64.push(match i {
                1 => 0,
                2 => u64::MAX,
                _ => i as u64,
            });
        }
        let valid: Vec<u32> = (0..n as u32).filter(|&i| (i % 5) != 0).collect();
        let col_i64 = ColumnVector::with_validity(
            LogicalType::Int64,
            ColumnData::FlatI64(v_i64),
            Some(bm.clone()),
        );
        let col_u64 =
            ColumnVector::with_validity(LogicalType::UInt64, ColumnData::FlatU64(v_u64), Some(bm));

        assert_eq!(
            eval(
                &col_i64,
                PredicateOp::Cmp(CmpOp::Lt, ScalarValue::Int128(i128::MAX))
            ),
            valid
        );
        assert!(
            eval(
                &col_i64,
                PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int128(i128::MAX))
            )
            .is_empty()
        );
        assert_eq!(
            eval(
                &col_i64,
                PredicateOp::Cmp(CmpOp::Ne, ScalarValue::UInt64(u64::MAX))
            ),
            valid
        );
        assert_eq!(
            eval(
                &col_u64,
                PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(-1))
            ),
            valid
        );
        assert!(eval(&col_u64, PredicateOp::Cmp(CmpOp::Lt, ScalarValue::Int64(0))).is_empty());
        assert_eq!(
            eval(
                &col_u64,
                PredicateOp::Between {
                    lo: ScalarValue::Int64(-5),
                    hi: ScalarValue::UInt64(u64::MAX),
                    lo_inclusive: true,
                    hi_inclusive: true,
                }
            ),
            valid
        );
        assert!(
            eval(
                &col_i64,
                PredicateOp::Between {
                    lo: ScalarValue::Int128(i128::MAX),
                    hi: ScalarValue::Int128(i128::MAX),
                    lo_inclusive: false,
                    hi_inclusive: true,
                }
            )
            .is_empty()
        );

        // f64 NaN semantics: Ne matches NaN, all ordered ops & Between reject NaN.
        let col_f64 = ColumnVector::new(
            LogicalType::Float64,
            ColumnData::FlatF64(vec![f64::NAN, -0.0, 0.0, 1.5, f64::INFINITY]),
        );
        assert_eq!(
            eval(
                &col_f64,
                PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Float64(0.0))
            ),
            vec![0, 3, 4]
        );
        assert_eq!(
            eval(
                &col_f64,
                PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Float64(0.0))
            ),
            vec![1, 2]
        );
        assert_eq!(
            eval(
                &col_f64,
                PredicateOp::Between {
                    lo: ScalarValue::Float64(-1.0),
                    hi: ScalarValue::Float64(2.0),
                    lo_inclusive: true,
                    hi_inclusive: true,
                }
            ),
            vec![1, 2, 3]
        );

        // Cross-unit Timestamp64 with fractional non-divisible ticks (positive & negative).
        let ts_ms = |ticks| ScalarValue::Timestamp64 {
            ticks,
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        };
        let ts_sec = ColumnVector::new(
            LogicalType::Timestamp64 {
                unit: TimeUnit::Second,
                tz_id: 0,
            },
            ColumnData::FlatI64(vec![-3, -2, 0, 2, 3, 4, 5]),
        );
        assert_eq!(
            eval(&ts_sec, PredicateOp::Cmp(CmpOp::Lt, ts_ms(-2_500))),
            vec![0]
        );
        assert!(eval(&ts_sec, PredicateOp::Cmp(CmpOp::Eq, ts_ms(2_500))).is_empty());
        assert_eq!(
            eval(
                &ts_sec,
                PredicateOp::Between {
                    lo: ts_ms(-2_500),
                    hi: ts_ms(3_500),
                    lo_inclusive: true,
                    hi_inclusive: true,
                }
            ),
            vec![1, 2, 3, 4]
        );
    }
}
