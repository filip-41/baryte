//! Four-tier runtime dynamic filter (`AlwaysFalse`, exact `InList`/dense bitset, 256-bit
//! register-blocked `Sbbf256`, and radix-sharded `BinaryFuse8`/`BinaryFuse16`) with `[min, max]`
//! zone-map bounds and adaptive `SelectivityGate` bypass.

mod fuse;
mod sbbf;

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::host::{Executor, SyncLock};

use super::hash::{
    hash_bytes, hash_col_row, hash_numeric_decimal128, hash_numeric_i64, hash_numeric_u64,
    hash_scalar, hash_string_view,
};
use super::parse_num::parse_i64_fast;
use super::predicate::{CmpOp, PredicateOp, ScanPredicate};
use super::{ColumnData, ColumnVector, LogicalType, ScalarValue, VariantRef, timestamp_to_nanos};

use fuse::ShardedBinaryFuse;
pub(crate) use sbbf::{Sbbf256, prefetch_read};

/// Maximum distinct build keys using exact `InList` representation (Tier 1).
pub(crate) const TIER1_MAX_KEYS: usize = 150;
/// Maximum dense integer span (`max - min < 1,024`) using an exact bitset (Tier 1).
pub(crate) const TIER1_MAX_DENSE_SPAN: u64 = 1_024;
/// Upper bound of Tier 2 (`SBBF-256`) before Tier 3 sharded fuse eligibility.
pub(crate) const TIER2_MAX_KEYS: usize = 30_000;
/// Upper bound of Tier 3 sharded fuse filters before Tier 4 (`SBBF-256`).
pub(crate) const TIER3_MAX_KEYS: usize = 12_000_000;
/// Observation window (rows) for [`SelectivityGate`] adaptive bypass.
pub(crate) const SELECTIVITY_WINDOW: u32 = 4_096;

/// Pure `no_std` natural logarithm for positive finite `f64` values.
#[inline]
pub(crate) fn ln_f64(x: f64) -> f64 {
    if x <= 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let (m, exp) = if m > core::f64::consts::SQRT_2 {
        (m * 0.5, exp + 1)
    } else {
        (m, exp)
    };
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let (mut term, mut sum) = (y, y);
    for k in [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0] {
        term *= y2;
        sum += term / k;
    }
    2.0 * sum + (exp as f64) * core::f64::consts::LN_2
}

#[inline]
fn ceil_usize(x: f64) -> usize {
    if x <= 0.0 {
        return 0;
    }
    let t = x as usize;
    t + usize::from((t as f64) < x)
}

/// Runtime tier chosen by [`DynamicFilter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynamicFilterTier {
    /// Tier 0: empty build side (`0` keys) -> always false.
    Tier0AlwaysFalse,
    /// Tier 1: exact `InList` or exact dense integer bitset (`0%` false-positive rate).
    Tier1Exact,
    /// Tier 2: 256-bit register-blocked split-block Bloom filter (`150 < N <= 30,000`).
    Tier2Sbbf256,
    /// Tier 3: radix-sharded `BinaryFuse8` (`~0.39%` FPR).
    Tier3BinaryFuse8,
    /// Tier 3: radix-sharded `BinaryFuse16` (`~0.00153%` FPR).
    Tier3BinaryFuse16,
    /// Tier 4: `SBBF-256` fallback for very large (`> 12M`), un-deduplicated, or tight-RAM builds.
    Tier4Sbbf256,
}

/// Policy knobs guiding 4-tier [`DynamicFilter`] selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicFilterConfig {
    /// `true` when pushing into high-penalty scans (Parquet/CSV raw-slice pre-parse).
    pub high_penalty_pushdown: bool,
    /// Estimated `probe_rows / build_rows` selectivity leverage ratio.
    pub probe_build_ratio: f64,
    /// `true` when input keys are deduplicated (enables sharded BinaryFuse).
    pub deduplicated: bool,
    /// `true` under tight memory budget (forces zero-scratch `SBBF-256`).
    pub tight_ram: bool,
}

impl Default for DynamicFilterConfig {
    #[inline]
    fn default() -> Self {
        Self {
            high_penalty_pushdown: false,
            probe_build_ratio: 1.0,
            deduplicated: true,
            tight_ram: false,
        }
    }
}

/// Per-worker adaptive bypass gate monitoring `rows_kept / rows_probed` over 4,096-row windows.
///
/// Automatically bypasses AMQ probing when the pass rate strictly exceeds `60%`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SelectivityGate {
    probed: u32,
    kept: u32,
    bypassed: bool,
    bypass_trips: u32,
}

impl SelectivityGate {
    /// Creates an active [`SelectivityGate`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            probed: 0,
            kept: 0,
            bypassed: false,
            bypass_trips: 0,
        }
    }
    /// Returns `true` while AMQ probing remains active.
    #[inline(always)]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        !self.bypassed
    }
    /// Returns `true` once adaptive bypass has tripped (`pass_rate > 60%`).
    #[inline(always)]
    #[must_use]
    pub const fn is_bypassed(&self) -> bool {
        self.bypassed
    }
    /// Records `probed` tested rows and `kept` surviving rows; bypasses if pass rate `> 60%`.
    #[inline]
    pub fn record_batch(&mut self, probed: u32, kept: u32) {
        if self.bypassed {
            return;
        }
        self.probed = self.probed.saturating_add(probed);
        self.kept = self.kept.saturating_add(kept);
        if self.probed >= SELECTIVITY_WINDOW {
            if u64::from(self.kept) * 100 > u64::from(self.probed) * 60 {
                self.bypassed = true;
                self.bypass_trips = self.bypass_trips.saturating_add(1);
            } else {
                self.probed = 0;
                self.kept = 0;
            }
        }
    }
    /// Resets the gate to active state.
    #[inline]
    pub fn reset(&mut self) {
        (self.probed, self.kept, self.bypassed) = (0, 0, false);
    }
    /// Returns how many times this gate has tripped into bypass mode.
    #[inline]
    #[must_use]
    pub const fn bypass_trips(&self) -> u32 {
        self.bypass_trips
    }
}

#[derive(Debug, Clone, PartialEq)]
enum FilterRepr {
    AlwaysFalse,
    ExactDenseBitset {
        min: i64,
        span: u64,
        bits: Vec<u64>,
    },
    ExactInList {
        i64_sorted: Option<Vec<i64>>,
        scalars: Vec<ScalarValue>,
        sorted_hashes: Vec<u64>,
    },
    Sbbf256 {
        filter: Sbbf256,
        tier4: bool,
    },
    ShardedFuse8(ShardedBinaryFuse<u8>),
    ShardedFuse16(ShardedBinaryFuse<u16>),
}

/// Four-tier dynamic join/pushdown filter carrying `[min, max]` zone-map bounds and an exact or
/// approximate membership structure in `crate::model::columnar::hash`'s unified hash space.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicFilter {
    col: usize,
    seed: u64,
    build_rows: usize,
    bounds: Option<(ScalarValue, ScalarValue)>,
    repr: FilterRepr,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DynamicFilter>();
};

macro_rules! for_sel_rows {
    ($sel_in:expr, $raw_len:expr, |$r:ident| $body:block) => {
        match $sel_in {
            None => {
                for $r in 0..$raw_len $body
            }
            Some(s) => {
                for &r_u32 in s {
                    let $r = r_u32 as usize;
                    $body
                }
            }
        }
    };
}

macro_rules! dispatch_i64_repr {
    ($self:expr, $empty:expr, $scan:ident) => {{
        let seed = $self.seed;
        let int_bounds = $self.int_bounds();
        macro_rules! bounded_hash {
            ($pred:expr) => {
                if let Some((lo, hi)) = int_bounds {
                    $scan!(k => k >= lo && k <= hi && $pred(hash_numeric_i64(k, seed)))
                } else {
                    $scan!(k => $pred(hash_numeric_i64(k, seed)))
                }
            };
        }
        match &$self.repr {
            FilterRepr::AlwaysFalse => $empty,
            FilterRepr::ExactDenseBitset { min, span, bits } => {
                let (min_u, span_u) = (*min as u64, *span);
                $scan!(k => {
                    let off = (k as u64).wrapping_sub(min_u);
                    off < span_u && (bits[(off as usize) >> 6] & (1u64 << (off & 63))) != 0
                })
            }
            FilterRepr::ExactInList {
                i64_sorted: Some(sorted),
                ..
            } => {
                if sorted.len() <= 16 {
                    $scan!(k => sorted.iter().fold(false, |acc, &v| acc | (v == k)))
                } else {
                    $scan!(k => sorted.binary_search(&k).is_ok())
                }
            }
            FilterRepr::ExactInList { sorted_hashes, .. } => {
                bounded_hash!(|h: u64| sorted_hashes.binary_search(&h).is_ok())
            }
            FilterRepr::Sbbf256 { filter, .. } => bounded_hash!(|h| filter.contains_hash(h)),
            FilterRepr::ShardedFuse8(f) => bounded_hash!(|h| f.contains_hash(h)),
            FilterRepr::ShardedFuse16(f) => bounded_hash!(|h| f.contains_hash(h)),
        }
    }};
}

impl DynamicFilter {
    /// Constructs a Tier 0 `AlwaysFalse` filter for `col` (empty build side).
    #[inline]
    #[must_use]
    pub const fn always_false(col: usize, seed: u64) -> Self {
        Self {
            col,
            seed,
            build_rows: 0,
            bounds: None,
            repr: FilterRepr::AlwaysFalse,
        }
    }

    /// Builds a 4-tier [`DynamicFilter`] from signed 64-bit integer build keys.
    #[must_use]
    pub fn build_from_i64(
        col: usize,
        mut keys: Vec<i64>,
        seed: u64,
        config: DynamicFilterConfig,
        exec: Option<&dyn Executor>,
    ) -> Self {
        if keys.is_empty() {
            return Self::always_false(col, seed);
        }
        let n = keys.len();
        let (min_k, max_k) = if let Some(ex) = exec
            && ex.parallelism() > 1
            && n >= 65_536
        {
            let workers = ex.parallelism().min(n / 16_384).max(1);
            let bounds_lock: SyncLock<(i64, i64)> = SyncLock::new((i64::MAX, i64::MIN));
            ex.run_parallel(workers, &|wid, active| {
                let active = active.clamp(1, workers);
                if wid >= active {
                    return;
                }
                let chunk_len = n.div_ceil(active);
                let start = wid.saturating_mul(chunk_len);
                if start >= n {
                    return;
                }
                let end = start.saturating_add(chunk_len).min(n);
                let (mn, mx) = keys[start + 1..end]
                    .iter()
                    .fold((keys[start], keys[start]), |(a, b), &k| {
                        (a.min(k), b.max(k))
                    });
                bounds_lock.with(|(gmn, gmx)| {
                    *gmn = (*gmn).min(mn);
                    *gmx = (*gmx).max(mx);
                });
            });
            bounds_lock.into_inner()
        } else {
            keys.iter()
                .fold((keys[0], keys[0]), |(mn, mx), &k| (mn.min(k), mx.max(k)))
        };
        let bounds = Some((ScalarValue::Int64(min_k), ScalarValue::Int64(max_k)));
        let span = ((max_k as i128) - (min_k as i128)) as u64;

        let (build_rows, repr) = if span < TIER1_MAX_DENSE_SPAN {
            let mut bits = vec![0u64; ((span as usize) + 1).div_ceil(64)];
            for &k in &keys {
                let off = (k as u64).wrapping_sub(min_k as u64) as usize;
                bits[off >> 6] |= 1u64 << (off & 63);
            }
            (
                n,
                FilterRepr::ExactDenseBitset {
                    min: min_k,
                    span: span + 1,
                    bits,
                },
            )
        } else if config.deduplicated && n <= 2_048 {
            keys.sort_unstable();
            keys.dedup();
            let distinct = keys.len();
            if distinct <= TIER1_MAX_KEYS {
                let mut sorted_hashes: Vec<u64> =
                    keys.iter().map(|&k| hash_numeric_i64(k, seed)).collect();
                sorted_hashes.sort_unstable();
                let scalars = keys.iter().map(|&k| ScalarValue::Int64(k)).collect();
                (
                    distinct,
                    FilterRepr::ExactInList {
                        i64_sorted: Some(keys),
                        scalars,
                        sorted_hashes,
                    },
                )
            } else {
                (
                    distinct,
                    FilterRepr::Sbbf256 {
                        filter: Sbbf256::from_i64_parallel(&keys, seed, exec),
                        tier4: false,
                    },
                )
            }
        } else {
            (
                n,
                select_amq_repr(
                    n,
                    config,
                    || Sbbf256::from_i64_parallel(&keys, seed, exec),
                    || ShardedBinaryFuse::<u16>::try_build_from_i64_slice(&keys, seed, 8, exec),
                    || ShardedBinaryFuse::<u8>::try_build_from_i64_slice(&keys, seed, 8, exec),
                ),
            )
        };
        Self {
            col,
            seed,
            build_rows,
            bounds,
            repr,
        }
    }

    /// Builds a 4-tier [`DynamicFilter`] from already-hashed, 64-way radix-sharded `i64` build
    /// keys (`worker_hashes[w][s]` where `s = (h >> 58) as usize`).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn build_from_i64_radix_shards(
        col: usize,
        worker_hashes: &[Vec<Vec<u64>>],
        total_rows: usize,
        bounds_i64: (i64, i64),
        seed: u64,
        config: DynamicFilterConfig,
        exec: Option<&dyn Executor>,
    ) -> Self {
        if total_rows == 0 {
            return Self::always_false(col, seed);
        }
        let num_shards = worker_hashes.first().map_or(0, Vec::len);
        let ok_s = num_shards.is_power_of_two() && num_shards >= 1;
        let repr = select_amq_repr(
            total_rows,
            config,
            || Sbbf256::from_radix_shards_parallel(worker_hashes, total_rows, exec),
            || {
                ok_s.then(|| {
                    ShardedBinaryFuse::<u16>::try_build_from_worker_shards(
                        worker_hashes,
                        num_shards,
                        8,
                        exec,
                    )
                })
                .flatten()
            },
            || {
                ok_s.then(|| {
                    ShardedBinaryFuse::<u8>::try_build_from_worker_shards(
                        worker_hashes,
                        num_shards,
                        8,
                        exec,
                    )
                })
                .flatten()
            },
        );
        Self {
            col,
            seed,
            build_rows: total_rows,
            bounds: Some((
                ScalarValue::Int64(bounds_i64.0),
                ScalarValue::Int64(bounds_i64.1),
            )),
            repr,
        }
    }

    /// Returns `true` when `n` and `config` select [`Sbbf256`] rather than a sharded BinaryFuse.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn prefers_sbbf256(n: usize, config: DynamicFilterConfig) -> bool {
        if n <= TIER2_MAX_KEYS || n > TIER3_MAX_KEYS || !config.deduplicated || config.tight_ram {
            return true;
        }
        let (want_f16, want_f8) = want_fuse_tiers(n, config);
        !want_f16 && !want_f8
    }

    /// Wraps a pre-built [`Sbbf256`] and `i64` bounds into a [`DynamicFilter`].
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn from_sbbf256_i64(
        col: usize,
        filter: Sbbf256,
        build_rows: usize,
        bounds_i64: (i64, i64),
        seed: u64,
        tier4: bool,
    ) -> Self {
        Self {
            col,
            seed,
            build_rows,
            bounds: Some((
                ScalarValue::Int64(bounds_i64.0),
                ScalarValue::Int64(bounds_i64.1),
            )),
            repr: FilterRepr::Sbbf256 { filter, tier4 },
        }
    }

    /// Builds a 4-tier [`DynamicFilter`] from hashes, `[min, max]` bounds, and optional small
    /// exact scalar set (`<= 150`).
    #[must_use]
    pub fn build_from_hashes(
        col: usize,
        mut hashes: Vec<u64>,
        bounds: Option<(ScalarValue, ScalarValue)>,
        exact_scalars: Option<Vec<ScalarValue>>,
        seed: u64,
        config: DynamicFilterConfig,
        exec: Option<&dyn Executor>,
    ) -> Self {
        let n = hashes.len();
        if n == 0 {
            return Self::always_false(col, seed);
        }
        let bounds = bounds.filter(|(lo, hi)| {
            !matches!(lo, ScalarValue::Float64(v) if v.is_nan())
                && !matches!(hi, ScalarValue::Float64(v) if v.is_nan())
        });
        let (build_rows, repr) = match exact_scalars {
            Some(scalars) if !scalars.is_empty() && scalars.len() <= TIER1_MAX_KEYS => {
                hashes.sort_unstable();
                hashes.dedup();
                let i64_sorted = if scalars.iter().all(|s| matches!(s, ScalarValue::Date32(_)))
                    || scalars
                        .iter()
                        .all(|s| matches!(s, ScalarValue::Int32(_) | ScalarValue::Int64(_)))
                {
                    let mut vals: Vec<i64> = scalars
                        .iter()
                        .filter_map(|s| match *s {
                            ScalarValue::Int32(v) | ScalarValue::Date32(v) => Some(i64::from(v)),
                            ScalarValue::Int64(v) => Some(v),
                            _ => None,
                        })
                        .collect();
                    vals.sort_unstable();
                    vals.dedup();
                    Some(vals)
                } else {
                    None
                };
                (
                    scalars.len(),
                    FilterRepr::ExactInList {
                        i64_sorted,
                        scalars,
                        sorted_hashes: hashes,
                    },
                )
            }
            _ => (
                n,
                select_amq_repr(
                    n,
                    config,
                    || Sbbf256::from_hashes_parallel(&hashes, exec),
                    || ShardedBinaryFuse::<u16>::try_build_from_hashes(&hashes, 8, exec),
                    || ShardedBinaryFuse::<u8>::try_build_from_hashes(&hashes, 8, exec),
                ),
            ),
        };
        Self {
            col,
            seed,
            build_rows,
            bounds,
            repr,
        }
    }

    crate::model::ref_getters! {
        /// Returns the projected probe column index targeted by this filter.
        fn col -> usize = |s| s.col;
        /// Returns the 64-bit hash seed used by this filter.
        fn seed -> u64 = |s| s.seed;
        /// Returns the build key count recorded for this filter.
        fn build_rows -> usize = |s| s.build_rows;
        /// Returns the carried `[min, max]` scalar bounds, if available.
        fn bounds -> Option<&(ScalarValue, ScalarValue)> = |s| s.bounds.as_ref();
        /// Returns `true` for Tier 0 (`AlwaysFalse`).
        fn is_always_false -> bool = |s| matches!(s.repr, FilterRepr::AlwaysFalse);
        /// Returns `true` when membership is exact (0% FPR: Tier 0 or Tier 1).
        fn is_exact -> bool = |s| matches!(
            s.repr,
            FilterRepr::AlwaysFalse | FilterRepr::ExactDenseBitset { .. } | FilterRepr::ExactInList { .. }
        );
    }

    /// Returns `true` when [`Self::eval_column`] is exact (0% FPR and 0% FNR) for probing a
    /// column of `probe_ty` against a build column of `build_ty`.
    #[inline]
    #[must_use]
    pub fn is_exact_for_types(&self, probe_ty: &LogicalType, build_ty: &LogicalType) -> bool {
        let same_int_or_date = (matches!(probe_ty, LogicalType::Int32 | LogicalType::Int64)
            && matches!(build_ty, LogicalType::Int32 | LogicalType::Int64))
            || (*probe_ty == LogicalType::Date32 && *build_ty == LogicalType::Date32);
        match &self.repr {
            FilterRepr::AlwaysFalse => true,
            FilterRepr::ExactDenseBitset { .. } => same_int_or_date,
            FilterRepr::ExactInList { i64_sorted, .. } => {
                if same_int_or_date {
                    i64_sorted.is_some()
                } else {
                    probe_ty == build_ty
                        && matches!(
                            probe_ty,
                            LogicalType::Utf8 | LogicalType::Binary | LogicalType::Bool
                        )
                }
            }
            _ => false,
        }
    }

    /// Returns the runtime [`DynamicFilterTier`] selected for this filter.
    #[inline]
    #[must_use]
    pub const fn tier(&self) -> DynamicFilterTier {
        match self.repr {
            FilterRepr::AlwaysFalse => DynamicFilterTier::Tier0AlwaysFalse,
            FilterRepr::ExactDenseBitset { .. } | FilterRepr::ExactInList { .. } => {
                DynamicFilterTier::Tier1Exact
            }
            FilterRepr::Sbbf256 { tier4: false, .. } => DynamicFilterTier::Tier2Sbbf256,
            FilterRepr::Sbbf256 { tier4: true, .. } => DynamicFilterTier::Tier4Sbbf256,
            FilterRepr::ShardedFuse8(_) => DynamicFilterTier::Tier3BinaryFuse8,
            FilterRepr::ShardedFuse16(_) => DynamicFilterTier::Tier3BinaryFuse16,
        }
    }

    /// Returns approximate storage footprint in bytes.
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match &self.repr {
            FilterRepr::AlwaysFalse => 0,
            FilterRepr::ExactDenseBitset { bits, .. } => bits.len() * 8,
            FilterRepr::ExactInList {
                i64_sorted,
                sorted_hashes,
                ..
            } => i64_sorted.as_ref().map_or(0, |v| v.len() * 8) + sorted_hashes.len() * 8,
            FilterRepr::Sbbf256 { filter, .. } => filter.byte_len(),
            FilterRepr::ShardedFuse8(f) => f.byte_len(),
            FilterRepr::ShardedFuse16(f) => f.byte_len(),
        }
    }

    /// Synthesizes zone-map [`ScanPredicate`]s (`Between`/`InList`/`Eq`) for RowGroup/PageIndex
    /// pruning before decompression.
    #[must_use]
    pub fn to_scan_predicates(&self) -> Vec<ScanPredicate> {
        let is_nan = |s: &ScalarValue| matches!(s, ScalarValue::Float64(v) if v.is_nan());
        if let FilterRepr::ExactInList { scalars, .. } = &self.repr {
            if scalars.iter().any(is_nan) {
                return Vec::new();
            }
            if scalars.len() == 1 {
                return vec![ScanPredicate {
                    col: self.col,
                    op: PredicateOp::Cmp(CmpOp::Eq, scalars[0].clone()),
                }];
            }
            if scalars.len() <= 32 {
                return vec![ScanPredicate {
                    col: self.col,
                    op: PredicateOp::InList(scalars.clone()),
                }];
            }
        }
        let Some((lo, hi)) = &self.bounds else {
            return Vec::new();
        };
        if is_nan(lo) || is_nan(hi) {
            return Vec::new();
        }
        let op = if lo == hi {
            PredicateOp::Cmp(CmpOp::Eq, lo.clone())
        } else {
            PredicateOp::Between {
                lo: lo.clone(),
                hi: hi.clone(),
                lo_inclusive: true,
                hi_inclusive: true,
            }
        };
        vec![ScanPredicate { col: self.col, op }]
    }

    /// Tests whether a precomputed 64-bit hash (with `self.seed`) may match.
    #[inline(always)]
    #[must_use]
    pub fn may_match_hash(&self, h: u64) -> bool {
        match &self.repr {
            FilterRepr::AlwaysFalse => false,
            FilterRepr::ExactDenseBitset { .. } => true,
            FilterRepr::ExactInList { sorted_hashes, .. } => {
                sorted_hashes.binary_search(&h).is_ok()
            }
            FilterRepr::Sbbf256 { filter, .. } => filter.contains_hash(h),
            FilterRepr::ShardedFuse8(f) => f.contains_hash(h),
            FilterRepr::ShardedFuse16(f) => f.contains_hash(h),
        }
    }

    /// Tests whether signed 64-bit integer `key` may match (zero false negatives).
    #[must_use]
    pub fn may_match_i64(&self, key: i64) -> bool {
        macro_rules! one {
            ($k:ident => $cond:expr) => {{
                let $k = key;
                $cond
            }};
        }
        dispatch_i64_repr!(self, false, one)
    }

    /// Tests whether a byte/UTF-8 slice may match (zero false negatives).
    #[must_use]
    pub fn may_match_bytes(&self, bytes: &[u8]) -> bool {
        match &self.repr {
            FilterRepr::AlwaysFalse => false,
            FilterRepr::ExactInList {
                scalars,
                sorted_hashes,
                ..
            } => scalars.iter().any(|s| match s {
                ScalarValue::Utf8(v) => v.as_bytes() == bytes,
                ScalarValue::Binary(v) => v.as_slice() == bytes,
                ScalarValue::Variant(_) => match s
                    .variant_parts()
                    .and_then(|(m, v)| VariantRef::decode(m, v))
                {
                    Some(VariantRef::Str(v) | VariantRef::Binary(v)) => v == bytes,
                    Some(_) => false,
                    None => sorted_hashes
                        .binary_search(&hash_bytes(bytes, self.seed))
                        .is_ok(),
                },
                _ => false,
            }),
            _ => self.may_match_hash(hash_bytes(bytes, self.seed)),
        }
    }

    /// Tests whether a [`ScalarValue`] may match (zero false negatives).
    #[inline]
    #[must_use]
    pub fn may_match_scalar(&self, val: &ScalarValue) -> bool {
        if val.is_null_or_absent() {
            return false;
        }
        match val {
            ScalarValue::Int32(v) | ScalarValue::Date32(v) => self.may_match_i64(i64::from(*v)),
            ScalarValue::Int64(v) => self.may_match_i64(*v),
            ScalarValue::Utf8(s) => self.may_match_bytes(s.as_bytes()),
            ScalarValue::Binary(b) => self.may_match_bytes(b.as_slice()),
            other => match &self.repr {
                FilterRepr::AlwaysFalse => false,
                FilterRepr::ExactInList {
                    scalars,
                    sorted_hashes,
                    ..
                } => {
                    let h = hash_scalar(other, self.seed);
                    sorted_hashes.binary_search(&h).is_ok()
                        && scalars.iter().any(|s| scalars_semantically_equal(s, other))
                }
                _ => self.may_match_hash(hash_scalar(other, self.seed)),
            },
        }
    }

    /// Raw-slice pre-parse probe for CSV scans before parsing payload columns.
    #[inline]
    #[must_use]
    pub fn try_may_match_raw_csv_field(&self, field: &[u8], col_ty: &LogicalType) -> Option<bool> {
        if self.is_always_false() {
            return Some(false);
        }
        match col_ty {
            LogicalType::Int32 | LogicalType::Int64 => {
                if field.is_empty() {
                    return Some(false);
                }
                let v = parse_i64_fast(field)?;
                if matches!(col_ty, LogicalType::Int32) && i32::try_from(v).is_err() {
                    return None;
                }
                Some(self.may_match_i64(v))
            }
            LogicalType::UInt64 => {
                if field.is_empty() {
                    return Some(false);
                }
                let acc = field.iter().try_fold(0u64, |acc, &b| {
                    b.is_ascii_digit()
                        .then(|| acc.checked_mul(10)?.checked_add(u64::from(b - b'0')))
                        .flatten()
                })?;
                Some(i64::try_from(acc).map_or_else(
                    |_| self.may_match_hash(hash_numeric_u64(acc, self.seed)),
                    |v| self.may_match_i64(v),
                ))
            }
            LogicalType::Utf8 | LogicalType::Binary => Some(self.may_match_bytes(field)),
            _ => None,
        }
    }

    /// Evaluates this filter ONCE over a Parquet dictionary column's values into a `Vec<u64>` bitset.
    #[must_use]
    pub fn eval_dict_bitset(&self, dict_values: &ColumnVector<'_>) -> Vec<u64> {
        let len = dict_values.len();
        let mut bits = vec![0u64; len.div_ceil(64)];
        if self.is_always_false() || len == 0 {
            return bits;
        }
        let mut sel = Vec::with_capacity(len);
        self.eval_column(dict_values, None, len, &mut sel, None);
        for &id in &sel {
            bits[(id as usize) >> 6] |= 1u64 << (id & 63);
        }
        bits
    }

    #[inline]
    fn int_bounds(&self) -> Option<(i64, i64)> {
        match &self.bounds {
            Some((ScalarValue::Int64(lo), ScalarValue::Int64(hi))) => Some((*lo, *hi)),
            Some((ScalarValue::Int32(lo), ScalarValue::Int32(hi)))
            | Some((ScalarValue::Date32(lo), ScalarValue::Date32(hi))) => {
                Some((i64::from(*lo), i64::from(*hi)))
            }
            _ => None,
        }
    }

    fn eval_i64_values<T: Copy>(
        &self,
        vals: &[T],
        bm: Option<&super::ValidityBitmap>,
        sel_in: Option<&[u32]>,
        raw_len: usize,
        sel_out: &mut Vec<u32>,
        to_i64: impl Fn(T) -> i64 + Copy,
    ) {
        match &self.repr {
            FilterRepr::Sbbf256 { filter, .. } => {
                filter.eval_i64_batch(
                    vals,
                    bm,
                    sel_in,
                    raw_len,
                    self.seed,
                    self.int_bounds(),
                    sel_out,
                    to_i64,
                );
                return;
            }
            FilterRepr::ShardedFuse8(f) => {
                f.eval_i64_batch(
                    vals,
                    bm,
                    sel_in,
                    raw_len,
                    self.seed,
                    self.int_bounds(),
                    sel_out,
                    to_i64,
                );
                return;
            }
            FilterRepr::ShardedFuse16(f) => {
                f.eval_i64_batch(
                    vals,
                    bm,
                    sel_in,
                    raw_len,
                    self.seed,
                    self.int_bounds(),
                    sel_out,
                    to_i64,
                );
                return;
            }
            _ => {}
        }
        macro_rules! run_pred {
            ($k:ident => $cond:expr) => {{
                for_sel_rows!(sel_in, raw_len, |r| {
                    if bm.is_none_or(|v| v.is_valid(r)) {
                        let $k = to_i64(vals[r]);
                        if $cond {
                            sel_out.push(r as u32);
                        }
                    }
                });
            }};
        }
        dispatch_i64_repr!(self, (), run_pred);
    }

    /// Hoisted raw-CSV batch evaluation for integer columns, avoiding per-row `FilterRepr`
    /// dispatch. `parse_at(row)` returns `Some(Some(val))` for a parsed integer, `Some(None)` for
    /// a NULL/empty cell, or `None` when parsing fails (caller defers to post-parse evaluation).
    #[cfg(feature = "fmt-csv")]
    pub(crate) fn eval_raw_csv_int(
        &self,
        row_count: usize,
        sel_in: Option<&[u32]>,
        sel_out: &mut Vec<u32>,
        mut parse_at: impl FnMut(usize) -> Option<Option<i64>>,
    ) -> bool {
        sel_out.clear();
        if self.is_always_false() {
            return true;
        }
        macro_rules! scan_raw {
            ($k:ident => $cond:expr) => {{
                for_sel_rows!(sel_in, row_count, |r| {
                    let Some(opt_v) = parse_at(r) else {
                        return false;
                    };
                    if let Some($k) = opt_v
                        && ($cond)
                    {
                        sel_out.push(r as u32);
                    }
                });
                true
            }};
        }
        dispatch_i64_repr!(self, true, scan_raw)
    }

    /// Evaluates this filter on `col`, writing surviving physical row indices into `sel_out`.
    pub fn eval_column(
        &self,
        col: &ColumnVector<'_>,
        sel_in: Option<&[u32]>,
        raw_len: usize,
        sel_out: &mut Vec<u32>,
        gate: Option<&mut SelectivityGate>,
    ) {
        sel_out.clear();
        let in_len = sel_in.map_or(raw_len, <[u32]>::len);
        if in_len == 0 || self.is_always_false() {
            return;
        }
        if !self.is_exact() && gate.as_ref().is_some_and(|g| g.is_bypassed()) {
            match sel_in {
                Some(s) => sel_out.extend_from_slice(s),
                None => sel_out.extend(0..raw_len as u32),
            }
            return;
        }
        let (bm, seed) = (col.validity(), self.seed);
        let mut scan_dyn = |pred: &mut dyn FnMut(usize) -> bool| {
            for_sel_rows!(sel_in, raw_len, |r| {
                if bm.is_none_or(|v| v.is_valid(r)) && pred(r) {
                    sel_out.push(r as u32);
                }
            });
        };
        match (&col.logical_type, &col.data) {
            (
                LogicalType::Int64 | LogicalType::Decimal { scale: 0, .. },
                ColumnData::FlatI64(v),
            ) => self.eval_i64_values(v, bm, sel_in, raw_len, sel_out, |x| x),
            (
                LogicalType::Int32 | LogicalType::Date32 | LogicalType::Decimal { scale: 0, .. },
                ColumnData::FlatI32(v),
            ) => self.eval_i64_values(v, bm, sel_in, raw_len, sel_out, i64::from),
            (LogicalType::UInt64, ColumnData::FlatU64(v)) => scan_dyn(&mut |r| {
                i64::try_from(v[r]).map_or_else(
                    |_| self.may_match_hash(hash_numeric_u64(v[r], seed)),
                    |x| self.may_match_i64(x),
                )
            }),
            (LogicalType::Timestamp64 { unit, .. }, ColumnData::FlatI64(v)) => {
                let u = *unit;
                scan_dyn(&mut |r| {
                    self.may_match_hash(hash_numeric_decimal128(
                        timestamp_to_nanos(v[r], u),
                        0,
                        seed,
                    ))
                });
            }
            (
                LogicalType::Utf8 | LogicalType::Binary,
                ColumnData::StringView { views, buffers },
            ) => {
                let bufs = buffers.as_slice();
                if matches!(self.repr, FilterRepr::ExactInList { .. }) {
                    scan_dyn(&mut |r| self.may_match_bytes(views[r].as_bytes(bufs)));
                } else {
                    scan_dyn(&mut |r| self.may_match_hash(hash_string_view(views[r], bufs, seed)));
                }
            }
            (_, ColumnData::Dictionary { keys, values }) => {
                let db = self.eval_dict_bitset(values);
                scan_dyn(&mut |r| {
                    let c = keys.get(r);
                    (db[c >> 6] & (1u64 << (c & 63))) != 0
                });
            }
            _ if matches!(self.repr, FilterRepr::ExactInList { .. }) => {
                scan_dyn(&mut |r| self.may_match_scalar(&col.slice_row_typed_scalar(r)));
            }
            _ => scan_dyn(&mut |r| self.may_match_hash(hash_col_row(col, r, seed))),
        }
        if let Some(g) = gate
            && !self.is_exact()
        {
            g.record_batch(in_len as u32, sel_out.len() as u32);
        }
    }
}

fn scalars_semantically_equal(a: &ScalarValue, b: &ScalarValue) -> bool {
    match (a, b) {
        (ScalarValue::Variant(_), ScalarValue::Variant(_)) => {
            match (
                a.variant_parts()
                    .and_then(|(m, v)| VariantRef::decode(m, v)),
                b.variant_parts()
                    .and_then(|(m, v)| VariantRef::decode(m, v)),
            ) {
                (Some(va), Some(vb)) => va.cmp_jq_total(&vb) == Ordering::Equal,
                _ => a == b,
            }
        }
        (v @ ScalarValue::Variant(_), other) | (other, v @ ScalarValue::Variant(_)) => v
            .variant_parts()
            .and_then(|(m, raw)| VariantRef::decode(m, raw))
            .is_some_and(|vr| {
                matches!((vr, other), (VariantRef::Float64(x), ScalarValue::Float64(y)) if x.is_nan() && y.is_nan())
                    || vr.cmp_vs_scalar(other) == Some(Ordering::Equal)
            }),
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => {
            super::hash::f64_to_sortable_u64(*x) == super::hash::f64_to_sortable_u64(*y)
        }
        _ => a
            .as_view()
            .cmp_exact(b.as_view())
            .map_or_else(|| a == b, |o| o == Ordering::Equal),
    }
}

#[inline]
fn want_fuse_tiers(n: usize, config: DynamicFilterConfig) -> (bool, bool) {
    let want_f16 = config.high_penalty_pushdown && config.probe_build_ratio >= 25.0;
    let want_f8 = !want_f16 && config.probe_build_ratio >= 10.0 && n <= TIER3_MAX_KEYS;
    (want_f16, want_f8)
}

fn select_amq_repr(
    n: usize,
    config: DynamicFilterConfig,
    mk_sbbf: impl FnOnce() -> Sbbf256,
    mk_f16: impl FnOnce() -> Option<ShardedBinaryFuse<u16>>,
    mk_f8: impl FnOnce() -> Option<ShardedBinaryFuse<u8>>,
) -> FilterRepr {
    if n <= TIER2_MAX_KEYS {
        return FilterRepr::Sbbf256 {
            filter: mk_sbbf(),
            tier4: false,
        };
    }
    if n > TIER3_MAX_KEYS || !config.deduplicated || config.tight_ram {
        return FilterRepr::Sbbf256 {
            filter: mk_sbbf(),
            tier4: true,
        };
    }
    let (want_f16, want_f8) = want_fuse_tiers(n, config);
    if want_f16 && let Some(f) = mk_f16() {
        return FilterRepr::ShardedFuse16(f);
    }
    if want_f8 && let Some(f) = mk_f8() {
        return FilterRepr::ShardedFuse8(f);
    }
    FilterRepr::Sbbf256 {
        filter: mk_sbbf(),
        tier4: false,
    }
}

/// Evaluates whether a `Between` predicate is tautologically TRUE for every row in a statistics
/// block (`null_count == 0`, `min >= lo`, `max <= hi`).
///
/// Always returns `false` for floating-point bounds/statistics because Parquet min/max statistics
/// exclude `NaN` values, which fail `Between`.
#[must_use]
#[allow(dead_code)]
pub(crate) fn eval_between_is_tautology(
    pred: &ScanPredicate,
    min: &ScalarValue,
    max: &ScalarValue,
    null_count: u64,
    row_count: u64,
) -> bool {
    if row_count == 0 || null_count > 0 || min.is_null_or_absent() || max.is_null_or_absent() {
        return false;
    }
    let PredicateOp::Between {
        lo,
        hi,
        lo_inclusive,
        hi_inclusive,
    } = &pred.op
    else {
        return false;
    };
    if lo.is_null_or_absent()
        || hi.is_null_or_absent()
        || [min, max, lo, hi]
            .iter()
            .any(|s| matches!(s, ScalarValue::Float64(_)))
    {
        return false;
    }
    let (Some(min_lo), Some(max_hi)) = (
        super::predicate::cmp_stats_scalars_pub(min, lo),
        super::predicate::cmp_stats_scalars_pub(max, hi),
    ) else {
        return false;
    };
    let (lo_op, hi_op) = super::predicate::bound_ops(*lo_inclusive, *hi_inclusive);
    lo_op.matches(min_lo) && hi_op.matches(max_hi)
}

/// Applies a slice of [`DynamicFilter`]s to `batch` using per-filter [`SelectivityGate`]s.
pub fn apply_dynamic_filters_to_batch(
    filters: &[Arc<DynamicFilter>],
    batch: &mut super::VectorBatch<'_>,
    sel_scratch: &mut Vec<u32>,
    gates: &mut Vec<SelectivityGate>,
) {
    if filters.is_empty() || batch.is_empty() {
        return;
    }
    gates.resize(filters.len(), SelectivityGate::new());
    let raw_len = batch.raw_len;
    for (df, gate) in filters.iter().zip(gates.iter_mut()) {
        if df.is_always_false() {
            batch.sel = Some(Vec::new());
            return;
        }
        if let Some(col) = batch.columns.get(df.col()) {
            df.eval_column(col, batch.sel.as_deref(), raw_len, sel_scratch, Some(gate));
            let empty = sel_scratch.is_empty();
            match &mut batch.sel {
                Some(dst) => core::mem::swap(dst, sel_scratch),
                None => batch.sel = Some(core::mem::take(sel_scratch)),
            }
            if empty {
                return;
            }
        }
    }
}

/// Intersects `df` into an existing dictionary validity bitset `dst_bits`.
#[inline]
#[allow(dead_code)]
pub(crate) fn intersect_dict_bitset(
    dst_bits: &mut [u64],
    df: &DynamicFilter,
    dict_vec: &ColumnVector<'_>,
) {
    for (d, s) in dst_bits.iter_mut().zip(df.eval_dict_bitset(dict_vec)) {
        *d &= s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_tier_selector_picks_expected_tiers_with_zero_false_negatives() {
        let seed = 0x1234_5678_9abc_def0;
        let t0 =
            DynamicFilter::build_from_i64(0, vec![], seed, DynamicFilterConfig::default(), None);
        assert_eq!(t0.tier(), DynamicFilterTier::Tier0AlwaysFalse);
        assert!(t0.is_always_false() && t0.is_exact() && !t0.may_match_i64(0));

        let dense: Vec<i64> = (100..500).step_by(2).collect();
        let t1d = DynamicFilter::build_from_i64(
            0,
            dense.clone(),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert_eq!(t1d.tier(), DynamicFilterTier::Tier1Exact);
        for &k in &dense {
            assert!(t1d.may_match_i64(k) && !t1d.may_match_i64(k + 1));
        }

        let sparse: Vec<i64> = (0..100).map(|i| i * 1000).collect();
        let t1i = DynamicFilter::build_from_i64(
            0,
            sparse.clone(),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert_eq!(t1i.tier(), DynamicFilterTier::Tier1Exact);
        for &k in &sparse {
            assert!(t1i.may_match_i64(k) && !t1i.may_match_i64(k + 1));
        }

        let mid: Vec<i64> = (0..2_000).map(|i| i * 17 - 5_000).collect();
        let t2 = DynamicFilter::build_from_i64(
            0,
            mid.clone(),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert_eq!(t2.tier(), DynamicFilterTier::Tier2Sbbf256);
        for &k in &mid {
            assert!(t2.may_match_i64(k));
        }

        if !cfg!(miri) {
            let big: Vec<i64> = (0..35_000).map(|i| i * 13 + 7).collect();
            let t3_16 = DynamicFilter::build_from_i64(
                0,
                big.clone(),
                seed,
                DynamicFilterConfig {
                    high_penalty_pushdown: true,
                    probe_build_ratio: 25.0,
                    deduplicated: true,
                    tight_ram: false,
                },
                None,
            );
            assert_eq!(t3_16.tier(), DynamicFilterTier::Tier3BinaryFuse16);
            for &k in &big {
                assert!(t3_16.may_match_i64(k));
            }
            let fps16 = (0..20_000i64)
                .filter(|&i| t3_16.may_match_i64(i * 13 + 8))
                .count();
            assert!(fps16 <= 5, "BinaryFuse16 FPR too high: {fps16}/20000");

            let t2_low_ratio_hp = DynamicFilter::build_from_i64(
                0,
                big.clone(),
                seed,
                DynamicFilterConfig {
                    high_penalty_pushdown: true,
                    probe_build_ratio: 4.0,
                    deduplicated: true,
                    tight_ram: false,
                },
                None,
            );
            assert_eq!(t2_low_ratio_hp.tier(), DynamicFilterTier::Tier2Sbbf256);

            let t2_sbbf = DynamicFilter::build_from_i64(
                0,
                big.clone(),
                seed,
                DynamicFilterConfig {
                    high_penalty_pushdown: false,
                    probe_build_ratio: 4.0,
                    deduplicated: true,
                    tight_ram: false,
                },
                None,
            );
            assert_eq!(t2_sbbf.tier(), DynamicFilterTier::Tier2Sbbf256);
            for &k in &big {
                assert!(t2_sbbf.may_match_i64(k));
            }

            let t3_8 = DynamicFilter::build_from_i64(
                0,
                big.clone(),
                seed,
                DynamicFilterConfig {
                    high_penalty_pushdown: false,
                    probe_build_ratio: 10.0,
                    deduplicated: true,
                    tight_ram: false,
                },
                None,
            );
            assert_eq!(t3_8.tier(), DynamicFilterTier::Tier3BinaryFuse8);
            for &k in &big {
                assert!(t3_8.may_match_i64(k));
            }
        }
    }

    #[test]
    fn sbbf256_merge_and_parallel_build_preserve_zero_false_negatives() {
        let (mut a, mut b) = (Sbbf256::with_ndv(1000), Sbbf256::with_ndv(1000));
        let ha: Vec<u64> = (0..500).map(|i| hash_numeric_i64(i, 7)).collect();
        let hb: Vec<u64> = (500..1000).map(|i| hash_numeric_i64(i, 7)).collect();
        for &h in &ha {
            a.insert_hash(h);
        }
        for &h in &hb {
            b.insert_hash(h);
        }
        a.merge_or(&b);
        for &h in ha.iter().chain(&hb) {
            assert!(a.contains_hash(h));
        }

        let big: Vec<u64> = (0..25_000).map(|i| hash_numeric_i64(i, 19)).collect();
        let seq = Sbbf256::from_hashes(&big);
        #[cfg(feature = "std")]
        {
            let exec = crate::host::ThreadPoolExecutor::new(4);
            let par = Sbbf256::from_hashes_parallel(&big, Some(&exec));
            assert_eq!(seq, par);
        }
        for &h in &big {
            assert!(seq.contains_hash(h));
        }
    }

    #[test]
    fn exact_in_list_matches_cross_type_numerics_and_timestamps() {
        use super::super::TimeUnit;
        let seed = 42;
        let df_i64 = DynamicFilter::build_from_i64(
            0,
            vec![1000, 5000],
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df_i64.may_match_scalar(&ScalarValue::Float64(1000.0)));
        assert!(df_i64.may_match_scalar(&ScalarValue::Decimal128 {
            value: 100_000,
            precision: 18,
            scale: 2,
        }));
        assert!(!df_i64.may_match_scalar(&ScalarValue::Float64(1000.5)));

        let dec_val = ScalarValue::Decimal128 {
            value: 1_000,
            precision: 10,
            scale: 1,
        };
        let df_dec = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&dec_val, seed)],
            Some((dec_val.clone(), dec_val.clone())),
            Some(vec![dec_val]),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df_dec.may_match_scalar(&ScalarValue::Decimal128 {
            value: 10_000,
            precision: 10,
            scale: 2,
        }));
        assert!(df_dec.may_match_scalar(&ScalarValue::Int64(100)));

        let ts_s = ScalarValue::Timestamp64 {
            ticks: 5,
            unit: TimeUnit::Second,
            tz_id: 0,
        };
        let df_ts = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&ts_s, seed)],
            Some((ts_s.clone(), ts_s.clone())),
            Some(vec![ts_s]),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df_ts.may_match_scalar(&ScalarValue::Timestamp64 {
            ticks: 5_000,
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        }));
        assert!(!df_ts.may_match_scalar(&ScalarValue::Timestamp64 {
            ticks: 5_001,
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        }));
    }

    #[test]
    fn nan_bounds_omitted_and_float_between_not_tautological() {
        let df = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&ScalarValue::Float64(f64::NAN), 1)],
            Some((ScalarValue::Float64(f64::NAN), ScalarValue::Float64(10.0))),
            Some(vec![ScalarValue::Float64(f64::NAN)]),
            1,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df.bounds().is_none());
        assert!(df.to_scan_predicates().is_empty());

        let pred = ScanPredicate {
            col: 0,
            op: PredicateOp::Between {
                lo: ScalarValue::Float64(0.0),
                hi: ScalarValue::Float64(100.0),
                lo_inclusive: true,
                hi_inclusive: true,
            },
        };
        assert!(!eval_between_is_tautology(
            &pred,
            &ScalarValue::Float64(1.0),
            &ScalarValue::Float64(50.0),
            0,
            100,
        ));
    }

    #[test]
    fn raw_csv_int32_overflow_defers_to_parser() {
        let df = DynamicFilter::build_from_i64(
            0,
            vec![1, 2, 3],
            7,
            DynamicFilterConfig::default(),
            None,
        );
        assert_eq!(
            df.try_may_match_raw_csv_field(b"99999999999", &LogicalType::Int32),
            None
        );
        assert_eq!(
            df.try_may_match_raw_csv_field(b"2", &LogicalType::Int32),
            Some(true)
        );
    }

    #[test]
    fn selectivity_gate_bypasses_above_60_percent_over_4096_window() {
        let mut gate = SelectivityGate::new();
        gate.record_batch(2048, 1250);
        assert!(gate.is_active());
        gate.record_batch(2048, 1250);
        assert!(gate.is_bypassed() && gate.bypass_trips() == 1);

        // 50% selectivity stays active (does not trip).
        let mut active_gate = SelectivityGate::new();
        active_gate.record_batch(4096, 2048);
        assert!(active_gate.is_active());
    }

    #[test]
    fn date32_exact_in_list_requires_exact_values_not_hashes() {
        let seed = 11;
        let d1 = ScalarValue::Date32(19_000);
        let d2 = ScalarValue::Date32(25_000);
        let df_date = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&d1, seed), hash_scalar(&d2, seed)],
            Some((d1.clone(), d2.clone())),
            Some(vec![d1, d2]),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(df_date.is_exact_for_types(&LogicalType::Date32, &LogicalType::Date32));
        assert!(!df_date.is_exact_for_types(&LogicalType::Int32, &LogicalType::Date32));
        assert!(df_date.may_match_i64(19_000) && !df_date.may_match_i64(19_001));

        // Mixed/non-Date32 exact scalars leave `i64_sorted: None`, so `is_exact_for_types` must
        // NOT claim Date32 or Int64 exactness (hash-only fallback is not 0% FPR).
        let f1 = ScalarValue::Float64(19_000.0);
        let df_f64 = DynamicFilter::build_from_hashes(
            0,
            vec![hash_scalar(&f1, seed)],
            Some((f1.clone(), f1.clone())),
            Some(vec![f1]),
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert!(!df_f64.is_exact_for_types(&LogicalType::Date32, &LogicalType::Date32));
        assert!(!df_f64.is_exact_for_types(&LogicalType::Int64, &LogicalType::Int64));
    }

    #[test]
    fn sbbf256_batch_eval_matches_scalar_across_bounds_nulls_and_sel() {
        let seed = 0x9e37_79b9_7f4a_7c15;
        let build_keys: Vec<i64> = (0..2_000)
            .map(|i| i * 19 - 10_000)
            .chain([i64::MIN, i64::MAX])
            .collect();
        let df = DynamicFilter::build_from_i64(
            0,
            build_keys,
            seed,
            DynamicFilterConfig::default(),
            None,
        );
        assert_eq!(df.tier(), DynamicFilterTier::Tier2Sbbf256);

        let probe: Vec<i64> = (-12_000..12_000)
            .step_by(7)
            .chain([i64::MIN, i64::MAX])
            .collect();
        let n = probe.len();
        let mut bm = super::super::ValidityBitmap::all_valid(n);
        for i in (0..n).step_by(11) {
            bm.set_null(i);
        }
        let col_non_null =
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(probe.clone()));
        let col_nullable = ColumnVector::with_validity(
            LogicalType::Int64,
            ColumnData::FlatI64(probe.clone()),
            Some(bm.clone()),
        );
        let sel_in: Vec<u32> = (0..n as u32).filter(|&r| r % 3 != 0).collect();

        let expected = |nullable: bool, sel: Option<&[u32]>| -> Vec<u32> {
            let mut out = Vec::new();
            let it: Vec<usize> = match sel {
                None => (0..n).collect(),
                Some(s) => s.iter().map(|&r| r as usize).collect(),
            };
            for r in it {
                if (!nullable || bm.is_valid(r)) && df.may_match_i64(probe[r]) {
                    out.push(r as u32);
                }
            }
            out
        };

        let mut got = Vec::new();
        df.eval_column(&col_non_null, None, n, &mut got, None);
        assert_eq!(got, expected(false, None));
        df.eval_column(&col_non_null, Some(&sel_in), n, &mut got, None);
        assert_eq!(got, expected(false, Some(&sel_in)));
        df.eval_column(&col_nullable, None, n, &mut got, None);
        assert_eq!(got, expected(true, None));
        df.eval_column(&col_nullable, Some(&sel_in), n, &mut got, None);
        assert_eq!(got, expected(true, Some(&sel_in)));

        // Single-block SBBF (`mask == 0`, `shift == 64`) must not shift-overflow.
        let one_blk = Sbbf256::with_ndv(1);
        assert_eq!(one_blk.num_blocks(), 1);
        let df_one = DynamicFilter::from_sbbf256_i64(0, one_blk, 1, (0, 100), seed, false);
        df_one.eval_column(&col_non_null, None, n, &mut got, None);
        assert!(got.is_empty());

        // ShardedFuse8 and ShardedFuse16 `eval_i64_batch` match scalar `may_match_i64`.
        // Use a compact key count under Miri so `make miri` stays fast while still exercising
        // every branch and unchecked load inside `ShardedBinaryFuse::eval_i64_batch`.
        let fuse_filters: Vec<DynamicFilter> = if cfg!(miri) {
            let small_keys: Vec<i64> = (0..256i64).map(|i| i * 19 - 2_000).collect();
            let f8 = ShardedBinaryFuse::<u8>::try_build_from_i64_slice(&small_keys, seed, 8, None)
                .expect("fuse8");
            let f16 =
                ShardedBinaryFuse::<u16>::try_build_from_i64_slice(&small_keys, seed, 8, None)
                    .expect("fuse16");
            let bnds = Some((
                ScalarValue::Int64(-2_000),
                ScalarValue::Int64(255 * 19 - 2_000),
            ));
            vec![
                DynamicFilter {
                    col: 0,
                    seed,
                    build_rows: small_keys.len(),
                    bounds: bnds.clone(),
                    repr: FilterRepr::ShardedFuse8(f8),
                },
                DynamicFilter {
                    col: 0,
                    seed,
                    build_rows: small_keys.len(),
                    bounds: bnds,
                    repr: FilterRepr::ShardedFuse16(f16),
                },
            ]
        } else {
            let big_keys: Vec<i64> = (0..35_000i64).map(|i| i * 13 - 200_000).collect();
            [
                (false, 15.0, DynamicFilterTier::Tier3BinaryFuse8),
                (true, 30.0, DynamicFilterTier::Tier3BinaryFuse16),
            ]
            .into_iter()
            .map(|(hp, ratio, want_tier)| {
                let df_f = DynamicFilter::build_from_i64(
                    0,
                    big_keys.clone(),
                    seed,
                    DynamicFilterConfig {
                        high_penalty_pushdown: hp,
                        probe_build_ratio: ratio,
                        deduplicated: true,
                        tight_ram: false,
                    },
                    None,
                );
                assert_eq!(df_f.tier(), want_tier);
                df_f
            })
            .collect()
        };
        for df_f in &fuse_filters {
            let exp_f = |nullable: bool, sel: Option<&[u32]>| -> Vec<u32> {
                let mut out = Vec::new();
                let it: Vec<usize> = match sel {
                    None => (0..n).collect(),
                    Some(s) => s.iter().map(|&r| r as usize).collect(),
                };
                for r in it {
                    if (!nullable || bm.is_valid(r)) && df_f.may_match_i64(probe[r]) {
                        out.push(r as u32);
                    }
                }
                out
            };
            df_f.eval_column(&col_non_null, None, n, &mut got, None);
            assert_eq!(got, exp_f(false, None));
            df_f.eval_column(&col_non_null, Some(&sel_in), n, &mut got, None);
            assert_eq!(got, exp_f(false, Some(&sel_in)));
            df_f.eval_column(&col_nullable, None, n, &mut got, None);
            assert_eq!(got, exp_f(true, None));
            df_f.eval_column(&col_nullable, Some(&sel_in), n, &mut got, None);
            assert_eq!(got, exp_f(true, Some(&sel_in)));
        }
    }

    struct FallbackExec {
        reported: usize,
        active: usize,
    }

    impl Executor for FallbackExec {
        fn parallelism(&self) -> usize {
            self.reported
        }
        fn run_parallel(&self, workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
            let a = self.active.min(workers).max(1);
            for wid in 0..a {
                task(wid, a);
            }
        }
    }

    #[test]
    fn sbbf_parallel_handles_fallback_and_partial_active_workers() {
        let hashes: Vec<u64> = (0u64..16_384)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x243f_6a88_85a3_08d3)
            .collect();
        let keys: Vec<i64> = (0i64..16_384).map(|i| i * 17 - 100_000).collect();
        let seed = 0x517c_c1b7_2722_0a95;
        let expected_h = Sbbf256::from_hashes(&hashes);
        let expected_i = Sbbf256::from_i64_parallel(&keys, seed, None);

        let actives: &[usize] = if cfg!(miri) { &[1] } else { &[1, 2] };
        for &active in actives {
            let exec = FallbackExec {
                reported: 4,
                active,
            };
            let built_h = Sbbf256::from_hashes_parallel(&hashes, Some(&exec));
            assert_eq!(built_h, expected_h);
            let built_i = Sbbf256::from_i64_parallel(&keys, seed, Some(&exec));
            assert_eq!(built_i, expected_i);
            if !cfg!(miri) {
                for &h in &hashes {
                    assert!(built_h.contains_hash(h));
                }
                for &k in &keys {
                    assert!(built_i.contains_hash(hash_numeric_i64(k, seed)));
                }
            }
        }

        #[cfg(all(feature = "std", not(miri)))]
        {
            let pool = crate::host::ThreadPoolExecutor::new(4);
            let nested_ok = core::sync::atomic::AtomicBool::new(true);
            pool.run_parallel(4, &|wid, _| {
                if wid == 0 {
                    let built = Sbbf256::from_hashes_parallel(&hashes, Some(&pool));
                    if built != expected_h {
                        nested_ok.store(false, core::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
            assert!(nested_ok.load(core::sync::atomic::Ordering::Relaxed));
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn fuse_and_dynamic_filter_parallel_handle_fallback_active_workers() {
        let seed = 0x9e37_79b9_7f4a_7c15;
        let exec1 = FallbackExec {
            reported: 4,
            active: 1,
        };
        let exec2 = FallbackExec {
            reported: 4,
            active: 2,
        };

        // ShardedBinaryFuse parallel path (`n >= 32_768`, `parallelism > 1`).
        let fuse_keys: Vec<i64> = (0i64..40_000).map(|i| i * 13 - 250_000).collect();
        for exec in [&exec1, &exec2] {
            let fuse =
                ShardedBinaryFuse::<u8>::try_build_from_i64_slice(&fuse_keys, seed, 8, Some(exec))
                    .expect("fallback fuse8 build");
            for &k in &fuse_keys {
                assert!(fuse.contains_hash(hash_numeric_i64(k, seed)));
            }
        }

        // DynamicFilter::build_from_i64 parallel bounds (`n >= 65_536`, `parallelism > 1`).
        let df_keys: Vec<i64> = (0i64..70_000).map(|i| i * 10).collect();
        let cfg = DynamicFilterConfig {
            high_penalty_pushdown: false,
            probe_build_ratio: 15.0,
            deduplicated: true,
            tight_ram: false,
        };
        for exec in [&exec1, &exec2] {
            let df = DynamicFilter::build_from_i64(0, df_keys.clone(), seed, cfg, Some(exec));
            assert_eq!(
                df.bounds(),
                Some(&(ScalarValue::Int64(0), ScalarValue::Int64(699_990)))
            );
            for &k in [0i64, 174_990, 350_000, 699_990].iter() {
                assert!(df.may_match_i64(k), "missing key {k}");
            }
        }

        #[cfg(feature = "std")]
        {
            let pool = crate::host::ThreadPoolExecutor::new(4);
            let nested_ok = core::sync::atomic::AtomicBool::new(true);
            pool.run_parallel(4, &|wid, _| {
                if wid == 0 {
                    let df =
                        DynamicFilter::build_from_i64(0, df_keys.clone(), seed, cfg, Some(&pool));
                    if df.bounds() != Some(&(ScalarValue::Int64(0), ScalarValue::Int64(699_990)))
                        || !df.may_match_i64(699_990)
                    {
                        nested_ok.store(false, core::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
            assert!(nested_ok.load(core::sync::atomic::Ordering::Relaxed));
        }
    }
}
