//! Mergeable streaming sketches (`no_std + alloc`, zero `unsafe`, deterministic finalize,
//! compact binary serialization for external spill):
//!
//! - [`UltraLogLog`]: Ertl (VLDB 2024) 8-bit register cardinality sketch with sorted `Vec<u32>`
//!   sparse token mode, branchless register-wise merge, and closed-form FGRA estimator.
//! - [`KllSketch`]: Deterministic seeded `splitmix64` KLL quantile sketch (`K = 200`,
//!   `±1.33%` rank error) operating over any ordered [`ScalarValue`].
//! - [`DdSketch`]: Relative-error quantile sketch (`alpha = 0.01`, bounded `2,048` bins per sign,
//!   exact additive merge) for floating-point telemetry distributions.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::ScalarValue;
use crate::model::columnar::hash::mix64;

use super::eval_ops::cmp_scalars;
use super::spill::{decode_scalar_slice, encode_scalar_into};

macro_rules! push_le {
    ($out:expr, $($v:expr),+ $(,)?) => { $($out.extend_from_slice(&($v).to_le_bytes());)+ };
}

fn push_scalar(out: &mut Vec<u8>, v: &ScalarValue, tmp: &mut Vec<u8>) {
    tmp.clear();
    let _ = encode_scalar_into(tmp, v);
    push_le!(out, tmp.len() as u32);
    out.extend_from_slice(tmp);
}

struct LeReader<'a>(&'a [u8]);

impl<'a> LeReader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn scalar(&mut self) -> Option<ScalarValue> {
        let len = self.u32()? as usize;
        decode_scalar_slice(self.take(len)?).ok()
    }
}

// ============================================================================
// UltraLogLog (Ertl, VLDB 2024) + Closed-Form FGRA Estimator
// ============================================================================

const ULL_P: u32 = 12;
const ULL_M: usize = 1 << ULL_P;
const ULL_MAX_NLZ: u8 = (64 - ULL_P + 1) as u8;
const ULL_SPARSE_LIMIT: usize = 384;
const ULL_FGRA_C: f64 = 0.977_078_942_554_854_6;
const POW2_NEG_QUARTER: [f64; 4] = [
    1.0,
    0.840_896_415_253_714_5,
    core::f64::consts::FRAC_1_SQRT_2,
    0.594_603_557_501_360_5,
];
const AREA_MULT_QUARTER: [f64; 4] = [
    1.626_576_561_697_785_6,
    1.316_074_012_952_492_4,
    1.495_348_781_221_220_5,
    1.0,
];
const K1_WEIGHT: f64 = 0.840_896_415_253_714_5;
const K2_D0_WEIGHT: f64 = 0.930_604_859_102_099_6;
const K2_D2_WEIGHT: f64 = core::f64::consts::FRAC_1_SQRT_2;

#[inline(always)]
const fn pow2_neg(shift: u32) -> f64 {
    f64::from_bits((1023u64 - shift as u64) << 52)
}

const fn build_ull_phi_lut() -> [f64; 256] {
    let mut lut = [0.0f64; 256];
    lut[0] = 1.0;
    let mut r = 1usize;
    while r < 256 {
        let k = r >> 2;
        let d = r & 0b11;
        lut[r] = if k == 1 {
            K1_WEIGHT
        } else if k == 2 {
            if (d & 0b10) != 0 {
                K2_D2_WEIGHT
            } else {
                K2_D0_WEIGHT
            }
        } else {
            POW2_NEG_QUARTER[k & 3] * pow2_neg((k >> 2) as u32) * AREA_MULT_QUARTER[d]
        };
        r += 1;
    }
    lut
}

const fn build_ull_scale_lut() -> [f64; 45] {
    let mut lut = [0.0f64; 45];
    let mut k = 0usize;
    while k < 45 {
        lut[k] = POW2_NEG_QUARTER[k & 3] * pow2_neg((k >> 2) as u32);
        k += 1;
    }
    lut
}

/// Precomputed `phi(r)` lookup table for all 256 possible 8-bit UltraLogLog register states.
const ULL_PHI_LUT: [f64; 256] = build_ull_phi_lut();
/// Precomputed `2^(-k/4)` scale table for `ull_expected_phi` bisection iterations (`k in 0..45`).
const ULL_SCALE_LUT: [f64; 45] = build_ull_scale_lut();

#[inline(always)]
const fn ull_update_reg(r: u8, nlz: u8) -> u8 {
    let k = r >> 2;
    if nlz > k {
        let diff = nlz - k;
        let low = if k == 0 || diff >= 3 {
            0
        } else {
            ((0b100 | (r & 0b11)) >> diff) & 0b11
        };
        (nlz << 2) | low
    } else if nlz < k {
        match k - nlz {
            1 => r | 0b10,
            2 => r | 0b01,
            _ => r,
        }
    } else {
        r
    }
}

/// Branchless, auto-vectorizable byte-wise merge of two 8-bit UltraLogLog registers.
#[inline(always)]
const fn ull_merge_reg(a: u8, b: u8) -> u8 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let kh = hi >> 2;
    let kl = lo >> 2;
    let diff = kh - kl;
    let nz_mask = ((kl != 0) as u8).wrapping_neg();
    let m0 = ((diff == 0) as u8).wrapping_neg();
    let m1 = ((diff == 1) as u8).wrapping_neg();
    let m2 = ((diff == 2) as u8).wrapping_neg();
    let c0 = lo & 0b11;
    let c1 = 0b10 | ((lo >> 1) & 0b01);
    let c2 = 0b01;
    hi | (nz_mask & ((m0 & c0) | (m1 & c1) | (m2 & c2)))
}

fn ull_expected_phi(lam: f64) -> f64 {
    if lam <= 0.0 {
        return 1.0;
    }
    if lam > 60.0 {
        return ULL_FGRA_C * libm::exp(-0.25 * libm::log(lam));
    }
    let p1 = libm::exp(-lam * 0.5);
    let p2 = libm::exp(-lam * 0.25);
    let base2 = p2 * (1.0 - p2);
    let mut s = libm::exp(-lam)
        + p1 * (1.0 - p1) * K1_WEIGHT
        + base2 * (p1 * K2_D0_WEIGHT + (1.0 - p1) * K2_D2_WEIGHT);
    let mut u = lam * 0.125;
    for &scale in &ULL_SCALE_LUT[3..] {
        if u < 1e-12 {
            break;
        }
        let eu = libm::exp(-u);
        let e2u = eu * eu;
        let e4u = e2u * e2u;
        let w = e2u * (e4u * AREA_MULT_QUARTER[0] + (1.0 - e4u) * AREA_MULT_QUARTER[1])
            + (1.0 - e2u) * (e4u * AREA_MULT_QUARTER[2] + (1.0 - e4u) * AREA_MULT_QUARTER[3]);
        s += eu * (1.0 - eu) * scale * w;
        u *= 0.5;
    }
    s
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum UllRepr {
    Sparse(Vec<u32>),
    Dense(Box<[u8; ULL_M]>),
}

/// Mergeable UltraLogLog (Ertl, VLDB 2024) cardinality sketch with sorted sparse token mode and
/// closed-form FGRA estimator (zero empirical correction tables).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UltraLogLog {
    repr: UllRepr,
}

impl Default for UltraLogLog {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl UltraLogLog {
    /// Creates an empty [`UltraLogLog`] sketch in sparse mode (0 heap bytes allocated).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            repr: UllRepr::Sparse(Vec::new()),
        }
    }

    #[inline(always)]
    fn hash_to_idx_nlz(hash: u64) -> (usize, u8) {
        let h = mix64(hash);
        (
            (h >> (64 - ULL_P)) as usize,
            ((h << ULL_P).leading_zeros() as u8 + 1).min(ULL_MAX_NLZ),
        )
    }

    /// Inserts a 64-bit hash into the sketch.
    #[inline]
    pub fn insert_hash(&mut self, hash: u64) {
        let (idx, nlz) = Self::hash_to_idx_nlz(hash);
        match &mut self.repr {
            UllRepr::Dense(regs) => regs[idx] = ull_update_reg(regs[idx], nlz),
            UllRepr::Sparse(tokens) => {
                let tok = ((idx as u32) << 8) | u32::from(nlz);
                if let Err(pos) = tokens.binary_search(&tok) {
                    tokens.insert(pos, tok);
                    if tokens.len() > ULL_SPARSE_LIMIT {
                        self.promote_to_dense();
                    }
                }
            }
        }
    }

    #[inline]
    fn apply_tokens(tokens: &[u32], regs: &mut [u8; ULL_M]) {
        for &tok in tokens {
            let idx = (tok >> 8) as usize;
            regs[idx] = ull_update_reg(regs[idx], (tok & 0xff) as u8);
        }
    }

    fn promote_to_dense(&mut self) {
        let UllRepr::Sparse(tokens) = &self.repr else {
            return;
        };
        let mut regs = Box::new([0u8; ULL_M]);
        Self::apply_tokens(tokens, &mut regs);
        self.repr = UllRepr::Dense(regs);
    }

    /// Merges `other` into `self` (commutative, associative, idempotent).
    pub fn merge(&mut self, other: &Self) {
        match (&mut self.repr, &other.repr) {
            (UllRepr::Dense(a), UllRepr::Dense(b)) => {
                for i in 0..ULL_M {
                    a[i] = ull_merge_reg(a[i], b[i]);
                }
            }
            (UllRepr::Dense(a), UllRepr::Sparse(tokens)) => Self::apply_tokens(tokens, a),
            (UllRepr::Sparse(_), UllRepr::Dense(_)) => {
                self.promote_to_dense();
                self.merge(other);
            }
            (UllRepr::Sparse(a), UllRepr::Sparse(b)) if !b.is_empty() => {
                if a.len() + b.len() > ULL_SPARSE_LIMIT {
                    self.promote_to_dense();
                    self.merge(other);
                    return;
                }
                a.extend_from_slice(b);
                a.sort_unstable();
                a.dedup();
            }
            (UllRepr::Sparse(_), UllRepr::Sparse(_)) => {}
        }
    }

    /// Returns the estimated distinct cardinality using the closed-form FGRA estimator.
    #[must_use]
    pub fn estimate(&self) -> f64 {
        match &self.repr {
            UllRepr::Sparse(tokens) if tokens.is_empty() => 0.0,
            UllRepr::Sparse(tokens) => {
                let mut regs = [0u8; ULL_M];
                Self::apply_tokens(tokens, &mut regs);
                Self::estimate_dense(&regs)
            }
            UllRepr::Dense(regs) => Self::estimate_dense(regs),
        }
    }

    fn estimate_dense(regs: &[u8; ULL_M]) -> f64 {
        let mut hist = [0u16; 256];
        for &r in regs {
            hist[r as usize] += 1;
        }
        let empty = usize::from(hist[0]);
        if empty == ULL_M {
            return 0.0;
        }
        if empty > (ULL_M * 7) / 8 {
            return -(ULL_M as f64) * libm::log((empty as f64) / (ULL_M as f64));
        }
        let mut z = empty as f64;
        for r in 1..256usize {
            let c = hist[r];
            if c != 0 {
                z += f64::from(c) * ULL_PHI_LUT[r];
            }
        }
        let mean_phi = z / (ULL_M as f64);
        let r2 = (ULL_FGRA_C / mean_phi) * (ULL_FGRA_C / mean_phi);
        if r2 * r2 > 60.0 {
            return (ULL_M as f64) * r2 * r2;
        }
        let (mut lo, mut hi) = (0.0f64, 65.0f64);
        for _ in 0..42 {
            let mid = 0.5 * (lo + hi);
            if ull_expected_phi(mid) > mean_phi {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (ULL_M as f64) * 0.5 * (lo + hi)
    }

    /// Returns rounded integer cardinality estimate.
    #[inline]
    #[must_use]
    pub fn estimate_i64(&self) -> i64 {
        let est = self.estimate();
        if est <= 0.0 { 0 } else { (est + 0.5) as i64 }
    }

    /// Returns estimated heap bytes occupied by this sketch.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        match &self.repr {
            UllRepr::Sparse(v) => v.capacity() * 4,
            UllRepr::Dense(_) => ULL_M,
        }
    }

    /// Serializes this sketch into compact binary bytes for partial batches / spill.
    pub fn encode(&self, out: &mut Vec<u8>) {
        match &self.repr {
            UllRepr::Sparse(tokens) => {
                out.push(0);
                push_le!(out, tokens.len() as u32);
                for &t in tokens {
                    push_le!(out, t);
                }
            }
            UllRepr::Dense(regs) => {
                out.push(1);
                out.extend_from_slice(regs.as_slice());
            }
        }
    }

    /// Deserializes a sketch previously written by [`Self::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = LeReader(bytes);
        let repr = match r.u8()? {
            0 => {
                let n_bytes = (r.u32()? as usize).checked_mul(4)?;
                let data = r.take(n_bytes)?;
                let tokens = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| {
                        let tok = u32::from_le_bytes(c);
                        (((tok >> 8) as usize) < ULL_M).then_some(tok)
                    })
                    .collect::<Option<Vec<u32>>>()?;
                UllRepr::Sparse(tokens)
            }
            1 => {
                let mut regs = Box::new([0u8; ULL_M]);
                regs.copy_from_slice(r.take(ULL_M)?);
                UllRepr::Dense(regs)
            }
            _ => return None,
        };
        Some(Self { repr })
    }
}

// ============================================================================
// KLL Quantile Sketch (K = 200, +-1.33% rank error, deterministic splitmix64)
// ============================================================================

/// Default KLL accuracy parameter (`K = 200` gives `±1.33%` normalized rank error at 99% confidence).
pub(crate) const KLL_DEFAULT_K: usize = 200;

#[inline]
fn kll_capacity_at(k: usize, num_levels: usize, level: usize) -> usize {
    let depth = num_levels.saturating_sub(1).saturating_sub(level);
    let mut cap = k as f64;
    for _ in 0..depth {
        cap *= 2.0 / 3.0;
        if cap <= 2.0 {
            return 2;
        }
    }
    let c = cap as usize;
    (if (c as f64) < cap { c + 1 } else { c }).max(2)
}

/// Contiguous single-buffer KLL compactor store (`items` laid out top-level-first so level 0
/// appends at the tail with `O(1)` push and zero-allocation in-place compaction).
#[derive(Debug, Clone)]
struct FlatKll<T: Copy> {
    items: Vec<T>,
    /// Start offset in `items` for each level `0..num_levels`; level `lvl` occupies
    /// `items[level_starts[lvl]..level_end(lvl)]`, with `level_end(0) = items.len()` and
    /// `level_end(lvl) = level_starts[lvl - 1]` for `lvl > 0`.
    level_starts: Vec<usize>,
    min_val: T,
    max_val: T,
}

impl<T: Copy> FlatKll<T> {
    #[inline]
    fn from_first(val: T) -> Self {
        let mut items = Vec::with_capacity(32);
        items.push(val);
        Self {
            items,
            level_starts: vec![0],
            min_val: val,
            max_val: val,
        }
    }

    #[inline]
    fn num_levels(&self) -> usize {
        self.level_starts.len()
    }

    #[inline]
    fn level_range(&self, lvl: usize) -> (usize, usize) {
        let start = self.level_starts[lvl];
        let end = if lvl == 0 {
            self.items.len()
        } else {
            self.level_starts[lvl - 1]
        };
        (start, end)
    }

    #[inline]
    fn level_slice(&self, lvl: usize) -> &[T] {
        let (s, e) = self.level_range(lvl);
        &self.items[s..e]
    }

    #[inline]
    fn level_len(&self, lvl: usize) -> usize {
        let (s, e) = self.level_range(lvl);
        e - s
    }

    #[inline]
    fn update(&mut self, val: T, k: usize, rng_state: &mut u64, key: fn(T) -> u64) {
        let vk = key(val);
        if vk < key(self.min_val) {
            self.min_val = val;
        }
        if vk > key(self.max_val) {
            self.max_val = val;
        }
        self.items.push(val);
        if self.level_len(0) >= kll_capacity_at(k, self.num_levels(), 0) {
            self.compact_from(0, k, rng_state, key);
        }
    }

    fn compact_from(&mut self, mut lvl: usize, k: usize, rng_state: &mut u64, key: fn(T) -> u64) {
        while lvl < self.num_levels()
            && self.level_len(lvl) >= kll_capacity_at(k, self.num_levels(), lvl)
        {
            if lvl + 1 == self.num_levels() {
                self.level_starts.push(0);
            }
            *rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let coin = (mix64(*rng_state) & 1) as usize;
            let (s, e) = self.level_range(lvl);
            let len = e - s;
            let half = len >> 1;
            let odd = len & 1;
            self.items[s..e].sort_unstable_by_key(|&x| key(x));
            let last = self.items[e - 1];
            for i in 0..half {
                self.items[s + i] = self.items[s + (i << 1) + coin];
            }
            if odd != 0 {
                self.items[s + half] = last;
            }
            let new_e = s + half + odd;
            let old_len = self.items.len();
            if e < old_len {
                self.items.copy_within(e..old_len, new_e);
            }
            let removed = e - new_e;
            self.level_starts[lvl] = s + half;
            for lower in &mut self.level_starts[..lvl] {
                *lower -= removed;
            }
            self.items.truncate(old_len - removed);
            lvl += 1;
        }
    }

    fn merge(&mut self, other: &Self, k: usize, rng_state: &mut u64, key: fn(T) -> u64) {
        if key(other.min_val) < key(self.min_val) {
            self.min_val = other.min_val;
        }
        if key(other.max_val) > key(self.max_val) {
            self.max_val = other.max_val;
        }
        let max_lvls = self.num_levels().max(other.num_levels());
        let mut new_items = Vec::with_capacity(self.items.len() + other.items.len());
        let mut new_starts = vec![0usize; max_lvls];
        for lvl in (0..max_lvls).rev() {
            new_starts[lvl] = new_items.len();
            if lvl < self.num_levels() {
                new_items.extend_from_slice(self.level_slice(lvl));
            }
            if lvl < other.num_levels() {
                new_items.extend_from_slice(other.level_slice(lvl));
            }
        }
        self.items = new_items;
        self.level_starts = new_starts;
        let mut lvl = 0usize;
        while lvl < self.num_levels() {
            if self.level_len(lvl) >= kll_capacity_at(k, self.num_levels(), lvl) {
                self.compact_from(lvl, k, rng_state, key);
            }
            lvl += 1;
        }
    }

    fn quantile(&self, q: f64, key: fn(T) -> u64) -> T {
        if q <= 0.0 {
            return self.min_val;
        }
        if q >= 1.0 {
            return self.max_val;
        }
        let mut weighted = Vec::with_capacity(self.items.len());
        let mut total_w = 0u64;
        for lvl in 0..self.num_levels() {
            let w = 1u64 << lvl.min(62);
            for &item in self.level_slice(lvl) {
                weighted.push((key(item), item, w));
                total_w = total_w.saturating_add(w);
            }
        }
        if weighted.is_empty() {
            return self.min_val;
        }
        weighted.sort_unstable_by_key(|&(k_ord, _, _)| k_ord);
        let target = ((q * (total_w as f64)) as u64).clamp(1, total_w);
        let mut acc = 0u64;
        for (_, val, w) in weighted {
            acc = acc.saturating_add(w);
            if acc >= target {
                return val;
            }
        }
        self.max_val
    }

    fn to_generic_levels(&self, wrap: fn(T) -> ScalarValue) -> Vec<Vec<ScalarValue>> {
        (0..self.num_levels())
            .map(|lvl| self.level_slice(lvl).iter().map(|&v| wrap(v)).collect())
            .collect()
    }

    fn from_levels(levels: &[Vec<T>], min_val: T, max_val: T) -> Self {
        let num_levels = levels.len().max(1);
        let total: usize = levels.iter().map(Vec::len).sum();
        let mut items = Vec::with_capacity(total);
        let mut level_starts = vec![0usize; num_levels];
        for lvl in (0..num_levels).rev() {
            level_starts[lvl] = items.len();
            if let Some(src) = levels.get(lvl) {
                items.extend_from_slice(src);
            }
        }
        Self {
            items,
            level_starts,
            min_val,
            max_val,
        }
    }

    fn estimated_bytes(&self) -> usize {
        self.items.capacity() * core::mem::size_of::<T>()
            + self.level_starts.capacity() * core::mem::size_of::<usize>()
    }
}

#[inline(always)]
fn f64_kll_key(v: f64) -> u64 {
    crate::model::columnar::hash::f64_to_minmax_u64(v)
}

#[inline(always)]
fn i64_kll_key(v: i64) -> u64 {
    crate::model::columnar::hash::i64_to_sortable_u64(v)
}

#[derive(Debug, Clone)]
enum KllStore {
    Empty,
    F64(FlatKll<f64>),
    I64(FlatKll<i64>),
    Generic {
        compactors: Vec<Vec<ScalarValue>>,
        min_val: Option<ScalarValue>,
        max_val: Option<ScalarValue>,
    },
}

/// Deterministic mergeable KLL quantile sketch over arbitrary ordered [`ScalarValue`]s, with a
/// contiguous zero-allocation flat buffer fast path for numeric `Float64` / `Int64` streams.
#[derive(Debug, Clone)]
pub(crate) struct KllSketch {
    k: usize,
    n: u64,
    rng_state: u64,
    store: KllStore,
}

impl PartialEq for KllSketch {
    fn eq(&self, other: &Self) -> bool {
        if self.k != other.k || self.n != other.n || self.rng_state != other.rng_state {
            return false;
        }
        let mut a = Vec::new();
        let mut b = Vec::new();
        self.encode(&mut a);
        other.encode(&mut b);
        a == b
    }
}

impl Default for KllSketch {
    #[inline]
    fn default() -> Self {
        Self::new(KLL_DEFAULT_K, 0x9e37_79b9_7f4a_7c15)
    }
}

#[inline]
fn cmp_kll(a: &ScalarValue, b: &ScalarValue) -> Ordering {
    match (a, b) {
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => f64_kll_key(*x).cmp(&f64_kll_key(*y)),
        (ScalarValue::Float64(x), _) if x.is_nan() => Ordering::Greater,
        (_, ScalarValue::Float64(y)) if y.is_nan() => Ordering::Less,
        _ => cmp_scalars(a, b, &SortKey::asc(0), CmpMode::Sql3vl),
    }
}

fn generic_update_bounds(
    min_val: &mut Option<ScalarValue>,
    max_val: &mut Option<ScalarValue>,
    val: &ScalarValue,
) {
    if min_val
        .as_ref()
        .is_none_or(|m| cmp_kll(val, m) == Ordering::Less)
    {
        *min_val = Some(val.clone());
    }
    if max_val
        .as_ref()
        .is_none_or(|m| cmp_kll(val, m) == Ordering::Greater)
    {
        *max_val = Some(val.clone());
    }
}

fn generic_compact_from(
    compactors: &mut Vec<Vec<ScalarValue>>,
    mut lvl: usize,
    k: usize,
    rng_state: &mut u64,
) {
    while lvl < compactors.len()
        && compactors[lvl].len() >= kll_capacity_at(k, compactors.len(), lvl)
    {
        if lvl + 1 == compactors.len() {
            compactors.push(Vec::new());
        }
        *rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let coin = (mix64(*rng_state) & 1) as usize;
        let mut sorted = core::mem::take(&mut compactors[lvl]);
        sorted.sort_unstable_by(cmp_kll);
        let pair_end = sorted.len() & !1;
        let (mut promoted, mut kept) = (Vec::with_capacity(sorted.len() / 2), Vec::new());
        for (idx, item) in sorted.into_iter().enumerate() {
            if idx >= pair_end {
                kept.push(item);
            } else if (idx & 1) == coin {
                promoted.push(item);
            }
        }
        compactors[lvl] = kept;
        compactors[lvl + 1].extend(promoted);
        lvl += 1;
    }
}

impl KllSketch {
    /// Creates an empty [`KllSketch`] with parameter `k` (`>= 8`) and deterministic `seed`.
    #[inline]
    #[must_use]
    pub fn new(k: usize, seed: u64) -> Self {
        Self {
            k: k.max(8),
            n: 0,
            rng_state: mix64(seed ^ 0x243f_6a88_85a3_08d3),
            store: KllStore::Empty,
        }
    }

    fn upgrade_to_generic(&mut self) {
        let prev = core::mem::replace(&mut self.store, KllStore::Empty);
        self.store = match prev {
            KllStore::Empty => KllStore::Generic {
                compactors: vec![Vec::new()],
                min_val: None,
                max_val: None,
            },
            KllStore::F64(f) => KllStore::Generic {
                compactors: f.to_generic_levels(ScalarValue::Float64),
                min_val: Some(ScalarValue::Float64(f.min_val)),
                max_val: Some(ScalarValue::Float64(f.max_val)),
            },
            KllStore::I64(i) => KllStore::Generic {
                compactors: i.to_generic_levels(ScalarValue::Int64),
                min_val: Some(ScalarValue::Int64(i.min_val)),
                max_val: Some(ScalarValue::Int64(i.max_val)),
            },
            g @ KllStore::Generic { .. } => g,
        };
    }

    /// Inserts a non-null [`ScalarValue`] into the sketch.
    #[inline]
    pub fn update(&mut self, val: ScalarValue) {
        if val.is_null_or_absent() {
            return;
        }
        self.n += 1;
        match (&mut self.store, val) {
            (KllStore::F64(f), ScalarValue::Float64(x)) => {
                f.update(x, self.k, &mut self.rng_state, f64_kll_key);
            }
            (KllStore::I64(i), ScalarValue::Int64(x)) => {
                i.update(x, self.k, &mut self.rng_state, i64_kll_key);
            }
            (KllStore::Empty, ScalarValue::Float64(x)) => {
                self.store = KllStore::F64(FlatKll::from_first(x));
            }
            (KllStore::Empty, ScalarValue::Int64(x)) => {
                self.store = KllStore::I64(FlatKll::from_first(x));
            }
            (_, other) => {
                self.upgrade_to_generic();
                if let KllStore::Generic {
                    compactors,
                    min_val,
                    max_val,
                } = &mut self.store
                {
                    generic_update_bounds(min_val, max_val, &other);
                    if compactors.is_empty() {
                        compactors.push(Vec::new());
                    }
                    compactors[0].push(other);
                    if compactors[0].len() >= kll_capacity_at(self.k, compactors.len(), 0) {
                        generic_compact_from(compactors, 0, self.k, &mut self.rng_state);
                    }
                }
            }
        }
    }

    /// Merges `other` into `self` deterministically across parallel workers.
    pub fn merge(&mut self, other: &Self) {
        if other.n == 0 {
            return;
        }
        self.n += other.n;
        match (&mut self.store, &other.store) {
            (KllStore::Empty, _) => {
                self.store = other.store.clone();
            }
            (_, KllStore::Empty) => {}
            (KllStore::F64(a), KllStore::F64(b)) => {
                a.merge(b, self.k, &mut self.rng_state, f64_kll_key);
            }
            (KllStore::I64(a), KllStore::I64(b)) => {
                a.merge(b, self.k, &mut self.rng_state, i64_kll_key);
            }
            _ => {
                self.upgrade_to_generic();
                let (other_levels, other_min, other_max) = match &other.store {
                    KllStore::Empty => return,
                    KllStore::F64(f) => (
                        f.to_generic_levels(ScalarValue::Float64),
                        Some(ScalarValue::Float64(f.min_val)),
                        Some(ScalarValue::Float64(f.max_val)),
                    ),
                    KllStore::I64(i) => (
                        i.to_generic_levels(ScalarValue::Int64),
                        Some(ScalarValue::Int64(i.min_val)),
                        Some(ScalarValue::Int64(i.max_val)),
                    ),
                    KllStore::Generic {
                        compactors,
                        min_val,
                        max_val,
                    } => (compactors.clone(), min_val.clone(), max_val.clone()),
                };
                if let KllStore::Generic {
                    compactors,
                    min_val,
                    max_val,
                } = &mut self.store
                {
                    if let Some(om) = &other_min {
                        generic_update_bounds(min_val, max_val, om);
                    }
                    if let Some(om) = &other_max {
                        generic_update_bounds(min_val, max_val, om);
                    }
                    if compactors.len() < other_levels.len() {
                        compactors.resize_with(other_levels.len(), Vec::new);
                    }
                    for (lvl, src) in other_levels.into_iter().enumerate() {
                        compactors[lvl].extend(src);
                    }
                    let mut lvl = 0usize;
                    while lvl < compactors.len() {
                        if compactors[lvl].len() >= kll_capacity_at(self.k, compactors.len(), lvl) {
                            generic_compact_from(compactors, lvl, self.k, &mut self.rng_state);
                        }
                        lvl += 1;
                    }
                }
            }
        }
    }

    /// Returns the approximate quantile at rank fraction `q` in `[0.0, 1.0]`.
    #[must_use]
    pub fn quantile(&self, q: f64) -> Option<ScalarValue> {
        if self.n == 0 || q.is_nan() {
            return None;
        }
        match &self.store {
            KllStore::Empty => None,
            KllStore::F64(f) => Some(ScalarValue::Float64(f.quantile(q, f64_kll_key))),
            KllStore::I64(i) => Some(ScalarValue::Int64(i.quantile(q, i64_kll_key))),
            KllStore::Generic {
                compactors,
                min_val,
                max_val,
            } => {
                if q <= 0.0 {
                    return min_val.clone();
                }
                if q >= 1.0 {
                    return max_val.clone();
                }
                let mut weighted = Vec::new();
                let mut total_w = 0u64;
                for (lvl, items) in compactors.iter().enumerate() {
                    let w = 1u64 << lvl.min(62);
                    for item in items {
                        weighted.push((item, w));
                        total_w = total_w.saturating_add(w);
                    }
                }
                if weighted.is_empty() {
                    return min_val.clone();
                }
                weighted.sort_unstable_by(|a, b| cmp_kll(a.0, b.0));
                let target = ((q * (total_w as f64)) as u64).clamp(1, total_w);
                let mut acc = 0u64;
                for (val, w) in weighted {
                    acc = acc.saturating_add(w);
                    if acc >= target {
                        return Some(val.clone());
                    }
                }
                max_val.clone()
            }
        }
    }

    /// Returns estimated heap bytes occupied by this sketch.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        match &self.store {
            KllStore::Empty => 0,
            KllStore::F64(f) => f.estimated_bytes(),
            KllStore::I64(i) => i.estimated_bytes(),
            KllStore::Generic { compactors, .. } => compactors
                .iter()
                .map(|c| 24 + c.capacity() * core::mem::size_of::<ScalarValue>())
                .sum(),
        }
    }

    /// Serializes this sketch into compact binary bytes for partial batches / spill.
    pub fn encode(&self, out: &mut Vec<u8>) {
        push_le!(out, self.k as u32, self.n, self.rng_state);
        let mut tmp = Vec::new();
        match &self.store {
            KllStore::Empty => {
                out.push(0);
                out.push(0);
                push_le!(out, 1u32, 0u32);
            }
            KllStore::F64(f) => {
                for v in [f.min_val, f.max_val] {
                    out.push(1);
                    push_scalar(out, &ScalarValue::Float64(v), &mut tmp);
                }
                push_le!(out, f.num_levels() as u32);
                for lvl in 0..f.num_levels() {
                    let sl = f.level_slice(lvl);
                    push_le!(out, sl.len() as u32);
                    for &item in sl {
                        push_scalar(out, &ScalarValue::Float64(item), &mut tmp);
                    }
                }
            }
            KllStore::I64(i) => {
                for v in [i.min_val, i.max_val] {
                    out.push(1);
                    push_scalar(out, &ScalarValue::Int64(v), &mut tmp);
                }
                push_le!(out, i.num_levels() as u32);
                for lvl in 0..i.num_levels() {
                    let sl = i.level_slice(lvl);
                    push_le!(out, sl.len() as u32);
                    for &item in sl {
                        push_scalar(out, &ScalarValue::Int64(item), &mut tmp);
                    }
                }
            }
            KllStore::Generic {
                compactors,
                min_val,
                max_val,
            } => {
                for opt in [min_val, max_val] {
                    out.push(u8::from(opt.is_some()));
                    if let Some(v) = opt {
                        push_scalar(out, v, &mut tmp);
                    }
                }
                push_le!(out, compactors.len() as u32);
                for c in compactors {
                    push_le!(out, c.len() as u32);
                    for item in c {
                        push_scalar(out, item, &mut tmp);
                    }
                }
            }
        }
    }

    /// Deserializes a sketch previously written by [`Self::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = LeReader(bytes);
        let (k, n, rng_state) = (r.u32()? as usize, r.u64()?, r.u64()?);
        let read_opt = |r: &mut LeReader<'_>| match r.u8()? {
            0 => Some(None),
            1 => Some(Some(r.scalar()?)),
            _ => None,
        };
        let (min_val, max_val) = (read_opt(&mut r)?, read_opt(&mut r)?);
        let n_levels = r.u32()? as usize;
        if n_levels > 64 || n_levels > r.0.len() / 4 {
            return None;
        }
        let mut compactors = Vec::with_capacity(n_levels);
        for _ in 0..n_levels {
            let len = r.u32()? as usize;
            if len > r.0.len() / 4 {
                return None;
            }
            compactors.push((0..len).map(|_| r.scalar()).collect::<Option<Vec<_>>>()?);
        }
        let store = if n == 0
            && min_val.is_none()
            && max_val.is_none()
            && compactors.iter().all(Vec::is_empty)
        {
            KllStore::Empty
        } else if let (Some(ScalarValue::Float64(lo)), Some(ScalarValue::Float64(hi))) =
            (&min_val, &max_val)
            && compactors
                .iter()
                .all(|c| c.iter().all(|v| matches!(v, ScalarValue::Float64(_))))
        {
            let lvls: Vec<Vec<f64>> = compactors
                .iter()
                .map(|c| {
                    c.iter()
                        .map(|v| match *v {
                            ScalarValue::Float64(x) => x,
                            _ => unreachable!(),
                        })
                        .collect()
                })
                .collect();
            KllStore::F64(FlatKll::from_levels(&lvls, *lo, *hi))
        } else if let (Some(ScalarValue::Int64(lo)), Some(ScalarValue::Int64(hi))) =
            (&min_val, &max_val)
            && compactors
                .iter()
                .all(|c| c.iter().all(|v| matches!(v, ScalarValue::Int64(_))))
        {
            let lvls: Vec<Vec<i64>> = compactors
                .iter()
                .map(|c| {
                    c.iter()
                        .map(|v| match *v {
                            ScalarValue::Int64(x) => x,
                            _ => unreachable!(),
                        })
                        .collect()
                })
                .collect();
            KllStore::I64(FlatKll::from_levels(&lvls, *lo, *hi))
        } else {
            KllStore::Generic {
                compactors,
                min_val,
                max_val,
            }
        };
        Some(Self {
            k: k.max(8),
            n,
            rng_state,
            store,
        })
    }
}

// ============================================================================
// DDSketch (alpha = 0.01, bounded m = 2048 bins, exact additive merge)
// ============================================================================

/// Default bounded bin cap per sign store for [`DdSketch`].
pub(crate) const DDSKETCH_MAX_BINS: usize = 2_048;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct CollapsingStore {
    max_bins: usize,
    offset: i32,
    counts: Vec<u64>,
    total: u64,
}

impl CollapsingStore {
    fn new(max_bins: usize) -> Self {
        Self {
            max_bins: max_bins.max(8),
            offset: 0,
            counts: Vec::new(),
            total: 0,
        }
    }

    fn add(&mut self, index: i32, count: u64) {
        if count == 0 {
            return;
        }
        self.total = self.total.saturating_add(count);
        if self.counts.is_empty() {
            self.offset = index;
            self.counts.push(count);
            return;
        }
        if index < self.offset {
            let diff =
                usize::try_from(i64::from(self.offset) - i64::from(index)).unwrap_or(usize::MAX);
            let new_len = self.counts.len().saturating_add(diff);
            if new_len <= self.max_bins {
                let mut next = vec![0u64; new_len];
                next[diff..].copy_from_slice(&self.counts);
                next[0] = count;
                self.counts = next;
                self.offset = index;
            } else {
                self.counts[0] = self.counts[0].saturating_add(count);
            }
            return;
        }
        let rel = usize::try_from(i64::from(index) - i64::from(self.offset)).unwrap_or(usize::MAX);
        if rel < self.counts.len() {
            self.counts[rel] = self.counts[rel].saturating_add(count);
        } else if rel < self.max_bins {
            self.counts.resize(rel + 1, 0);
            self.counts[rel] = count;
        } else {
            let shift = rel.saturating_sub(self.max_bins - 1);
            let mut next = vec![0u64; self.max_bins];
            if shift >= self.counts.len() {
                next[0] = self.total.saturating_sub(count);
                self.offset = index.saturating_sub(self.max_bins as i32 - 1);
            } else {
                next[0] = self.counts[..=shift]
                    .iter()
                    .copied()
                    .fold(0u64, u64::saturating_add);
                let tail = self.counts.len() - (shift + 1);
                next[1..1 + tail].copy_from_slice(&self.counts[shift + 1..]);
                self.offset = self
                    .offset
                    .saturating_add(shift.min(i32::MAX as usize) as i32);
            }
            next[self.max_bins - 1] = count;
            self.counts = next;
        }
    }

    fn merge(&mut self, other: &Self) {
        for (i, &c) in other.counts.iter().enumerate() {
            if c > 0 {
                self.add(other.offset.saturating_add(i as i32), c);
            }
        }
    }

    fn key_at_rank(&self, target_rank: u64) -> i32 {
        let mut acc = 0u64;
        for (i, &c) in self.counts.iter().enumerate() {
            acc = acc.saturating_add(c);
            if acc >= target_rank {
                return self.offset.saturating_add(i as i32);
            }
        }
        self.offset
            .saturating_add(self.counts.len().saturating_sub(1) as i32)
    }

    fn encode(&self, out: &mut Vec<u8>) {
        push_le!(
            out,
            self.max_bins as u32,
            self.offset,
            self.counts.len() as u32
        );
        for &c in &self.counts {
            push_le!(out, c);
        }
    }

    fn decode(r: &mut LeReader<'_>) -> Option<Self> {
        let (max_bins, offset, len) = (r.u32()? as usize, r.u32()? as i32, r.u32()? as usize);
        if len > DDSKETCH_MAX_BINS || len > r.0.len() / 8 {
            return None;
        }
        let counts: Vec<u64> = (0..len).map(|_| r.u64()).collect::<Option<_>>()?;
        let total = counts.iter().copied().fold(0u64, u64::saturating_add);
        Some(Self {
            max_bins: max_bins.max(8),
            offset,
            counts,
            total,
        })
    }
}

/// Bounded relative-error quantile sketch (`DDSketch`) with exact additive merge.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DdSketch {
    alpha: f64,
    gamma: f64,
    inv_ln_gamma: f64,
    zero_count: u64,
    pos: CollapsingStore,
    neg: CollapsingStore,
}

impl Default for DdSketch {
    #[inline]
    fn default() -> Self {
        Self::new(0.01)
    }
}

impl DdSketch {
    /// Creates a [`DdSketch`] guaranteeing relative error `<= alpha` (`0 < alpha < 1`) with
    /// bounded `2,048` bins per sign.
    #[must_use]
    pub fn new(alpha: f64) -> Self {
        let a = if alpha.is_finite() && alpha > 1e-6 && alpha < 0.99 {
            alpha
        } else {
            0.01
        };
        let gamma = (1.0 + a) / (1.0 - a);
        Self {
            alpha: a,
            gamma,
            inv_ln_gamma: 1.0 / libm::log(gamma),
            zero_count: 0,
            pos: CollapsingStore::new(DDSKETCH_MAX_BINS),
            neg: CollapsingStore::new(DDSKETCH_MAX_BINS),
        }
    }

    #[inline]
    fn index_to_value(&self, idx: i32) -> f64 {
        libm::exp((idx as f64) * libm::log(self.gamma)) * (2.0 * self.gamma / (self.gamma + 1.0))
    }

    /// Inserts a finite numeric value into the sketch (ignores `NaN` / non-finite).
    #[inline]
    pub fn update(&mut self, val: f64) {
        if !val.is_finite() {
            return;
        }
        const MIN_MAG: f64 = 1e-12;
        if val > MIN_MAG {
            self.pos
                .add(libm::floor(libm::log(val) * self.inv_ln_gamma) as i32, 1);
        } else if val < -MIN_MAG {
            self.neg
                .add(libm::floor(libm::log(-val) * self.inv_ln_gamma) as i32, 1);
        } else {
            self.zero_count = self.zero_count.saturating_add(1);
        }
    }

    /// Merges `other` into `self` with exact bin-count addition.
    pub fn merge(&mut self, other: &Self) {
        self.zero_count = self.zero_count.saturating_add(other.zero_count);
        self.pos.merge(&other.pos);
        self.neg.merge(&other.neg);
    }

    /// Total finite values ingested.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.neg
            .total
            .saturating_add(self.zero_count)
            .saturating_add(self.pos.total)
    }

    /// Returns the approximate quantile at fraction `q` in `[0.0, 1.0]`.
    #[must_use]
    pub fn quantile(&self, q: f64) -> Option<f64> {
        let total = self.count();
        if total == 0 || q.is_nan() {
            return None;
        }
        let rank = ((q.clamp(0.0, 1.0) * (total as f64)) as u64).clamp(1, total);
        if rank <= self.neg.total {
            return Some(-self.index_to_value(self.neg.key_at_rank(self.neg.total - rank + 1)));
        }
        let after_neg = rank - self.neg.total;
        if after_neg <= self.zero_count {
            return Some(0.0);
        }
        Some(self.index_to_value(self.pos.key_at_rank(after_neg - self.zero_count)))
    }

    /// Returns estimated heap bytes occupied by this sketch.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        (self.pos.counts.capacity() + self.neg.counts.capacity()) * 8
    }

    /// Serializes this sketch into compact binary bytes for partial batches / spill.
    pub fn encode(&self, out: &mut Vec<u8>) {
        push_le!(out, self.alpha, self.zero_count);
        self.pos.encode(out);
        self.neg.encode(out);
    }

    /// Deserializes a sketch previously written by [`Self::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = LeReader(bytes);
        let mut out = Self::new(f64::from_bits(r.u64()?));
        out.zero_count = r.u64()?;
        out.pos = CollapsingStore::decode(&mut r)?;
        out.neg = CollapsingStore::decode(&mut r)?;
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::hash::hash_numeric_i64;
    use alloc::format;

    #[test]
    fn ultraloglog_accuracy_merge_invariance_and_roundtrip() {
        let seed = 0x517c_c1b7_2722_0a95;
        let sizes: &[usize] = if cfg!(miri) {
            &[0, 1, 25, 250]
        } else {
            &[0, 1, 25, 250, 2_000, 25_000, 100_000]
        };
        for &n in sizes {
            let (mut full, mut left, mut right) =
                (UltraLogLog::new(), UltraLogLog::new(), UltraLogLog::new());
            for i in 0..n as i64 {
                let h = hash_numeric_i64(i, seed);
                full.insert_hash(h);
                if i % 2 == 0 {
                    left.insert_hash(h);
                } else {
                    right.insert_hash(h);
                }
            }
            let (mut lr, mut rl) = (left.clone(), right.clone());
            lr.merge(&right);
            rl.merge(&left);
            assert_eq!(lr.estimate_i64(), rl.estimate_i64());
            assert_eq!(lr.estimate_i64(), full.estimate_i64());

            let mut buf = Vec::new();
            full.encode(&mut buf);
            assert_eq!(
                UltraLogLog::decode(&buf).unwrap().estimate_i64(),
                full.estimate_i64()
            );
            if n == 0 {
                assert_eq!(full.estimate_i64(), 0);
            } else if n >= 2_000 {
                let err = ((full.estimate() - n as f64) / (n as f64)).abs();
                assert!(err < 0.04, "ULL error too high for n={n}: {err:.4}");
            }
        }
    }

    #[test]
    fn kll_sketch_numeric_and_string_quantiles_and_merge() {
        let (mut a, mut b) = (
            KllSketch::new(KLL_DEFAULT_K, 7),
            KllSketch::new(KLL_DEFAULT_K, 7),
        );
        let n_items = if cfg!(miri) { 600i64 } else { 10_000i64 };
        for i in 0..n_items {
            if i % 2 == 0 {
                a.update(ScalarValue::Int64(i));
            } else {
                b.update(ScalarValue::Int64(i));
            }
        }
        a.merge(&b);
        let p50 = match a.quantile(0.50).unwrap() {
            ScalarValue::Int64(v) => v,
            other => panic!("unexpected {other:?}"),
        };
        let p95 = match a.quantile(0.95).unwrap() {
            ScalarValue::Int64(v) => v,
            other => panic!("unexpected {other:?}"),
        };
        let tol = if cfg!(miri) { 50 } else { 250 };
        assert!((p50 - n_items / 2).abs() <= tol, "p50={p50}");
        assert!((p95 - (n_items * 95) / 100).abs() <= tol, "p95={p95}");

        let mut sk = KllSketch::new(KLL_DEFAULT_K, 13);
        let n_strs = if cfg!(miri) { 100 } else { 1_000 };
        for i in 0..n_strs {
            sk.update(ScalarValue::Utf8(format!("k_{i:04}")));
        }
        let mut buf = Vec::new();
        sk.encode(&mut buf);
        assert_eq!(
            sk.quantile(0.5),
            KllSketch::decode(&buf).unwrap().quantile(0.5)
        );
    }

    #[test]
    fn ddsketch_relative_accuracy_merge_and_roundtrip() {
        let (mut a, mut b) = (DdSketch::new(0.01), DdSketch::new(0.01));
        let n_dd = if cfg!(miri) { 600 } else { 10_000 };
        for i in 1..=n_dd {
            let v = (i as f64) * 0.25;
            if i % 2 == 0 {
                a.update(v);
            } else {
                b.update(v);
            }
        }
        a.merge(&b);
        let p50 = a.quantile(0.50).unwrap();
        let p99 = a.quantile(0.99).unwrap();
        let exp50 = (n_dd as f64) * 0.50 * 0.25;
        let exp99 = (n_dd as f64) * 0.99 * 0.25;
        assert!(((p50 - exp50) / exp50).abs() < 0.03, "p50={p50}");
        assert!(((p99 - exp99) / exp99).abs() < 0.03, "p99={p99}");

        let mut buf = Vec::new();
        a.encode(&mut buf);
        assert_eq!(
            a.quantile(0.90),
            DdSketch::decode(&buf).unwrap().quantile(0.90)
        );
    }

    #[test]
    fn ultraloglog_decode_rejects_overflow_and_oob_registers() {
        // Sparse length causing `len * 4` overflow on 32/64-bit platforms or truncation.
        let mut overflow_buf = vec![0u8];
        overflow_buf.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(UltraLogLog::decode(&overflow_buf).is_none());

        // Sparse token with register index `>= ULL_M` must be rejected.
        let mut oob_buf = vec![0u8];
        oob_buf.extend_from_slice(&1u32.to_le_bytes());
        let bad_tok = ((ULL_M as u32) << 8) | 1;
        oob_buf.extend_from_slice(&bad_tok.to_le_bytes());
        assert!(UltraLogLog::decode(&oob_buf).is_none());
    }

    #[test]
    fn kll_sketch_nan_quantile_and_sql3vl_nan_ordering() {
        let mut sk = KllSketch::new(KLL_DEFAULT_K, 7);
        for v in [-1.0, 1.0, f64::INFINITY, f64::NAN] {
            sk.update(ScalarValue::Float64(v));
        }
        assert_eq!(sk.quantile(f64::NAN), None);
        assert_eq!(sk.quantile(0.0), Some(ScalarValue::Float64(-1.0)));
        assert!(matches!(
            sk.quantile(1.0),
            Some(ScalarValue::Float64(v)) if v.is_nan()
        ));
    }

    #[test]
    fn kll_and_ddsketch_decode_reject_corrupt_lengths() {
        // KLL with corrupt n_levels = u32::MAX.
        let mut kll_bad_levels = Vec::new();
        kll_bad_levels.extend_from_slice(&200u32.to_le_bytes());
        kll_bad_levels.extend_from_slice(&0u64.to_le_bytes());
        kll_bad_levels.extend_from_slice(&0u64.to_le_bytes());
        kll_bad_levels.extend_from_slice(&[0u8, 0u8]);
        kll_bad_levels.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(KllSketch::decode(&kll_bad_levels).is_none());

        // KLL with 1 level whose item length is u32::MAX.
        let mut kll_bad_items = Vec::new();
        kll_bad_items.extend_from_slice(&200u32.to_le_bytes());
        kll_bad_items.extend_from_slice(&0u64.to_le_bytes());
        kll_bad_items.extend_from_slice(&0u64.to_le_bytes());
        kll_bad_items.extend_from_slice(&[0u8, 0u8]);
        kll_bad_items.extend_from_slice(&1u32.to_le_bytes());
        kll_bad_items.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(KllSketch::decode(&kll_bad_items).is_none());

        // DdSketch with corrupt store len = u32::MAX.
        let mut dd_bad = Vec::new();
        dd_bad.extend_from_slice(&0.01f64.to_le_bytes());
        dd_bad.extend_from_slice(&0u64.to_le_bytes());
        dd_bad.extend_from_slice(&(DDSKETCH_MAX_BINS as u32).to_le_bytes());
        dd_bad.extend_from_slice(&0i32.to_le_bytes());
        dd_bad.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(DdSketch::decode(&dd_bad).is_none());
    }

    #[test]
    fn ddsketch_nan_quantile_saturating_count_and_extreme_indices() {
        let mut dd = DdSketch::new(0.01);
        dd.update(10.0);
        dd.update(20.0);
        assert_eq!(dd.quantile(f64::NAN), None);

        // Extreme i32 indices in CollapsingStore must not overflow.
        let mut store = CollapsingStore::new(16);
        store.add(i32::MIN, 1);
        store.add(i32::MAX, 1);
        assert_eq!(store.total, 2);

        let mut store_rev = CollapsingStore::new(16);
        store_rev.add(i32::MAX, 1);
        store_rev.add(i32::MIN, 1);
        assert_eq!(store_rev.total, 2);

        // Count saturates instead of overflowing u64.
        let mut sat = DdSketch::new(0.01);
        sat.zero_count = u64::MAX;
        sat.update(5.0);
        assert_eq!(sat.count(), u64::MAX);
    }

    #[test]
    fn ull_lut_and_branchless_merge_match_reference_exhaustively() {
        // 1. Verify all 256 ULL_PHI_LUT entries match libm::ldexp bit-for-bit.
        for r in 0u8..=255 {
            let want = if r == 0 {
                1.0
            } else {
                let (k, d) = ((r >> 2) as usize, (r & 0b11) as usize);
                if k == 1 {
                    K1_WEIGHT
                } else if k == 2 {
                    if (d & 0b10) != 0 {
                        K2_D2_WEIGHT
                    } else {
                        K2_D0_WEIGHT
                    }
                } else {
                    libm::ldexp(POW2_NEG_QUARTER[k & 3], -((k >> 2) as i32)) * AREA_MULT_QUARTER[d]
                }
            };
            assert_eq!(ULL_PHI_LUT[r as usize].to_bits(), want.to_bits(), "r={r}");
        }

        // 2. Verify all 65,536 (a, b) pairs for branchless `ull_merge_reg`.
        for a in 0u8..=255 {
            for b in 0u8..=255 {
                let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
                let (kh, kl) = (hi >> 2, lo >> 2);
                let diff = kh - kl;
                let contrib = if kl == 0 || diff > 2 {
                    0
                } else if diff == 0 {
                    lo & 0b11
                } else {
                    ((0b100 | (lo & 0b11)) >> diff) & 0b11
                };
                assert_eq!(ull_merge_reg(a, b), hi | contrib, "a={a} b={b}");
            }
        }
    }

    #[test]
    fn kll_flat_f64_and_mixed_upgrade_preserve_accuracy_and_wire_format() {
        let (mut a, mut b) = (
            KllSketch::new(KLL_DEFAULT_K, 42),
            KllSketch::new(KLL_DEFAULT_K, 42),
        );
        let n_f64 = if cfg!(miri) { 600 } else { 20_000 };
        for i in 0..n_f64 {
            let v = (i as f64) * 0.5;
            if i % 2 == 0 {
                a.update(ScalarValue::Float64(v));
            } else {
                b.update(ScalarValue::Float64(v));
            }
        }
        a.merge(&b);
        assert!(matches!(a.store, KllStore::F64(_)));
        let ScalarValue::Float64(p50) = a.quantile(0.50).unwrap() else {
            panic!("expected Float64");
        };
        let ScalarValue::Float64(p95) = a.quantile(0.95).unwrap() else {
            panic!("expected Float64");
        };
        let exp50 = (n_f64 as f64) * 0.25;
        let exp95 = (n_f64 as f64) * 0.475;
        let tol = if cfg!(miri) { 30.0 } else { 200.0 };
        assert!((p50 - exp50).abs() <= tol, "p50={p50}");
        assert!((p95 - exp95).abs() <= tol, "p95={p95}");

        // Wire roundtrip preserves FlatKll<f64> representation and exact quantiles.
        let mut buf = Vec::new();
        a.encode(&mut buf);
        let dec = KllSketch::decode(&buf).unwrap();
        assert!(matches!(dec.store, KllStore::F64(_)));
        assert_eq!(a, dec);
        assert_eq!(a.quantile(0.95), dec.quantile(0.95));

        // Mixed-type update seamlessly upgrades from flat f64 to Generic without losing data.
        let mut mixed = KllSketch::new(KLL_DEFAULT_K, 7);
        mixed.update(ScalarValue::Float64(1.0));
        mixed.update(ScalarValue::Float64(2.0));
        mixed.update(ScalarValue::Int64(3));
        assert!(matches!(mixed.store, KllStore::Generic { .. }));
        assert_eq!(mixed.n, 3);
    }
}
