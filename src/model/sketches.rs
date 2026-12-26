//! Pure Layer-3 mergeable streaming sketches (`#![forbid(unsafe_code)]`, `no_std + alloc`,
//! deterministic finalize, compact versioned binary codec):
//!
//! - [`UltraLogLog`]: Ertl (VLDB 2024) 8-bit register cardinality sketch parameterized by
//!   precision `p in 8..=16` (default `12`, `4,096` registers), with sorted `Vec<u32>` sparse
//!   token mode, branchless register-wise merge, and closed-form FGRA estimator.
//! - [`FlatKll`]: Contiguous single-buffer KLL quantile sketch (`f64` / `i64` fast paths,
//!   deterministic `splitmix64` compaction).
//! - [`DdSketch`]: Bounded relative-error quantile sketch (`alpha = 0.01`, `2,048` bins/sign,
//!   exact additive merge) for floating-point telemetry distributions.
//! - [`NumericSketch`]: Unified versioned binary wire envelope (`SKETCH_WIRE_VERSION = 1`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::columnar::hash::mix64;

/// Binary wire format version for [`NumericSketch`] envelopes.
pub const SKETCH_WIRE_VERSION: u8 = 1;

/// Minimum supported [`UltraLogLog`] precision exponent (`2^8 = 256` registers).
pub const ULL_MIN_P: u8 = 8;
/// Maximum supported [`UltraLogLog`] precision exponent (`2^16 = 65,536` registers).
pub const ULL_MAX_P: u8 = 16;
/// Default [`UltraLogLog`] precision exponent (`2^12 = 4,096` registers).
pub const ULL_DEFAULT_P: u8 = 12;

/// Default KLL accuracy parameter (`K = 200` gives `±1.33%` normalized rank error at 99% confidence).
pub const KLL_DEFAULT_K: usize = 200;

/// Default bounded bin cap per sign store for [`DdSketch`].
pub const DDSKETCH_MAX_BINS: usize = 2_048;

macro_rules! push_le {
    ($out:expr, $($v:expr),+ $(,)?) => { $($out.extend_from_slice(&($v).to_le_bytes());)+ };
}

struct LeReader<'a>(&'a [u8]);

impl<'a> LeReader<'a> {
    #[inline]
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }
    #[inline]
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    #[inline]
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    #[inline]
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

// ============================================================================
// UltraLogLog (Ertl, VLDB 2024) + Closed-Form FGRA Estimator
// ============================================================================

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

#[inline(always)]
const fn ull_sparse_limit(p: u8) -> usize {
    let m = 1usize << p;
    let lim = (m * 3) / 32;
    if lim < 24 {
        24
    } else if lim > 2048 {
        2048
    } else {
        lim
    }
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
    Dense(Box<[u8]>),
}

/// Mergeable UltraLogLog (Ertl, VLDB 2024) cardinality sketch parameterized by precision
/// `p in 8..=16` (default `12` => `4,096` registers) with sorted sparse token mode and
/// closed-form FGRA estimator (zero empirical correction tables).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UltraLogLog {
    p: u8,
    repr: UllRepr,
}

impl Default for UltraLogLog {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl UltraLogLog {
    /// Creates an empty [`UltraLogLog`] sketch at default precision `p = 12` in sparse mode
    /// (`0` heap bytes allocated).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::with_precision(ULL_DEFAULT_P)
    }

    /// Creates an empty [`UltraLogLog`] sketch with precision `p` clamped to `8..=16` in sparse
    /// mode (`0` heap bytes allocated).
    #[inline]
    #[must_use]
    pub const fn with_precision(p: u8) -> Self {
        let clamped = if p < ULL_MIN_P {
            ULL_MIN_P
        } else if p > ULL_MAX_P {
            ULL_MAX_P
        } else {
            p
        };
        Self {
            p: clamped,
            repr: UllRepr::Sparse(Vec::new()),
        }
    }

    /// Constructs a dense [`UltraLogLog`] directly from `1 << p` raw register bytes (`p in 8..=16`).
    #[must_use]
    pub fn from_registers(p: u8, regs: &[u8]) -> Option<Self> {
        if !(ULL_MIN_P..=ULL_MAX_P).contains(&p) || regs.len() != (1usize << p) {
            return None;
        }
        Some(Self {
            p,
            repr: UllRepr::Dense(regs.to_vec().into_boxed_slice()),
        })
    }

    /// Returns the precision exponent `p` (`8..=16`, giving `1 << p` registers).
    #[inline]
    #[must_use]
    pub const fn precision(&self) -> u8 {
        self.p
    }

    /// Returns the number of registers (`1 << p`).
    #[inline]
    #[must_use]
    pub const fn num_registers(&self) -> usize {
        1usize << self.p
    }

    /// Copies the materialized dense register state (`1 << p` bytes).
    #[must_use]
    pub fn to_registers(&self) -> Vec<u8> {
        match &self.repr {
            UllRepr::Dense(regs) => regs.to_vec(),
            UllRepr::Sparse(tokens) => {
                let mut regs = vec![0u8; self.num_registers()];
                Self::apply_tokens(tokens, &mut regs);
                regs
            }
        }
    }

    #[inline(always)]
    fn hash_to_idx_nlz(&self, hash: u64) -> (usize, u8) {
        let p = u32::from(self.p);
        let max_nlz = (64 - p + 1) as u8;
        let h = mix64(hash);
        (
            (h >> (64 - p)) as usize,
            ((h << p).leading_zeros() as u8 + 1).min(max_nlz),
        )
    }

    /// Inserts a 64-bit hash into the sketch.
    #[inline]
    pub fn insert_hash(&mut self, hash: u64) {
        let (idx, nlz) = self.hash_to_idx_nlz(hash);
        let limit = ull_sparse_limit(self.p);
        match &mut self.repr {
            UllRepr::Dense(regs) => regs[idx] = ull_update_reg(regs[idx], nlz),
            UllRepr::Sparse(tokens) => {
                let tok = ((idx as u32) << 8) | u32::from(nlz);
                if let Err(pos) = tokens.binary_search(&tok) {
                    tokens.insert(pos, tok);
                    if tokens.len() > limit {
                        self.promote_to_dense();
                    }
                }
            }
        }
    }

    #[inline]
    fn apply_tokens(tokens: &[u32], regs: &mut [u8]) {
        for &tok in tokens {
            let idx = (tok >> 8) as usize;
            regs[idx] = ull_update_reg(regs[idx], (tok & 0xff) as u8);
        }
    }

    fn promote_to_dense(&mut self) {
        let UllRepr::Sparse(tokens) = &self.repr else {
            return;
        };
        let mut regs = vec![0u8; self.num_registers()].into_boxed_slice();
        Self::apply_tokens(tokens, &mut regs);
        self.repr = UllRepr::Dense(regs);
    }

    fn downfold_regs(src: &[u8], p_src: u8, dst: &mut [u8], p_dst: u8) {
        let delta = u32::from(p_src - p_dst);
        let max_nlz_dst = (64 - u32::from(p_dst) + 1) as u8;
        let rem_mask = (1usize << delta) - 1;
        for (idx_hi, &r) in src.iter().enumerate() {
            if r == 0 {
                continue;
            }
            let idx_lo = idx_hi >> delta;
            let rem = idx_hi & rem_mask;
            if rem != 0 {
                let nlz = ((rem as u32) << (32 - delta)).leading_zeros() as u8 + 1;
                dst[idx_lo] = ull_update_reg(dst[idx_lo], nlz.min(max_nlz_dst));
            } else {
                let k = r >> 2;
                let k_shifted = k.saturating_add(delta as u8).min(max_nlz_dst);
                dst[idx_lo] = ull_update_reg(dst[idx_lo], k_shifted);
                if (r & 0b10) != 0 && k > 1 {
                    dst[idx_lo] = ull_update_reg(
                        dst[idx_lo],
                        (k - 1).saturating_add(delta as u8).min(max_nlz_dst),
                    );
                }
                if (r & 0b01) != 0 && k > 2 {
                    dst[idx_lo] = ull_update_reg(
                        dst[idx_lo],
                        (k - 2).saturating_add(delta as u8).min(max_nlz_dst),
                    );
                }
            }
        }
    }

    /// Merges `other` into `self` (commutative, associative, idempotent; folds down to
    /// `min(self.p, other.p)` if precisions differ).
    pub fn merge(&mut self, other: &Self) {
        if self.p != other.p {
            let target_p = self.p.min(other.p);
            let mut dst = vec![0u8; 1usize << target_p].into_boxed_slice();
            let a_regs = self.to_registers();
            let b_regs = other.to_registers();
            if self.p == target_p {
                dst.copy_from_slice(&a_regs);
            } else {
                Self::downfold_regs(&a_regs, self.p, &mut dst, target_p);
            }
            if other.p == target_p {
                for (d, &b) in dst.iter_mut().zip(&b_regs) {
                    *d = ull_merge_reg(*d, b);
                }
            } else {
                Self::downfold_regs(&b_regs, other.p, &mut dst, target_p);
            }
            self.p = target_p;
            self.repr = UllRepr::Dense(dst);
            return;
        }
        let limit = ull_sparse_limit(self.p);
        match (&mut self.repr, &other.repr) {
            (UllRepr::Dense(a), UllRepr::Dense(b)) => {
                for (da, &sb) in a.iter_mut().zip(b.iter()) {
                    *da = ull_merge_reg(*da, sb);
                }
            }
            (UllRepr::Dense(a), UllRepr::Sparse(tokens)) => Self::apply_tokens(tokens, a),
            (UllRepr::Sparse(_), UllRepr::Dense(_)) => {
                self.promote_to_dense();
                self.merge(other);
            }
            (UllRepr::Sparse(a), UllRepr::Sparse(b)) if !b.is_empty() => {
                if a.len() + b.len() > limit {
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
                let mut regs = vec![0u8; self.num_registers()];
                Self::apply_tokens(tokens, &mut regs);
                Self::estimate_dense(&regs)
            }
            UllRepr::Dense(regs) => Self::estimate_dense(regs),
        }
    }

    fn estimate_dense(regs: &[u8]) -> f64 {
        let m = regs.len();
        let mut hist = [0u32; 256];
        for &r in regs {
            hist[r as usize] += 1;
        }
        let empty = hist[0] as usize;
        if empty == m {
            return 0.0;
        }
        if empty > (m * 7) / 8 {
            return -(m as f64) * libm::log((empty as f64) / (m as f64));
        }
        let mut z = empty as f64;
        for r in 1..256usize {
            let c = hist[r];
            if c != 0 {
                z += f64::from(c) * ULL_PHI_LUT[r];
            }
        }
        let mean_phi = z / (m as f64);
        let r2 = (ULL_FGRA_C / mean_phi) * (ULL_FGRA_C / mean_phi);
        if r2 * r2 > 60.0 {
            return (m as f64) * r2 * r2;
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
        (m as f64) * 0.5 * (lo + hi)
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
            UllRepr::Dense(regs) => regs.len(),
        }
    }

    /// Serializes this sketch into compact binary bytes (backward compatible with legacy `p = 12`
    /// tags `0`/`1`, and tags `2`/`3` carrying explicit `p in 8..=16` for non-default precisions).
    pub fn encode(&self, out: &mut Vec<u8>) {
        match &self.repr {
            UllRepr::Sparse(tokens) => {
                if self.p == ULL_DEFAULT_P {
                    out.push(0);
                } else {
                    out.push(2);
                    out.push(self.p);
                }
                push_le!(out, tokens.len() as u32);
                for &t in tokens {
                    push_le!(out, t);
                }
            }
            UllRepr::Dense(regs) => {
                if self.p == ULL_DEFAULT_P {
                    out.push(1);
                } else {
                    out.push(3);
                    out.push(self.p);
                }
                out.extend_from_slice(regs);
            }
        }
    }

    fn decode_reader(r: &mut LeReader<'_>) -> Option<Self> {
        let tag = r.u8()?;
        let (p, is_dense) = match tag {
            0 => (ULL_DEFAULT_P, false),
            1 => (ULL_DEFAULT_P, true),
            2 => (r.u8()?, false),
            3 => (r.u8()?, true),
            _ => return None,
        };
        if !(ULL_MIN_P..=ULL_MAX_P).contains(&p) {
            return None;
        }
        let m = 1usize << p;
        let repr = if is_dense {
            let slice = r.take(m)?;
            UllRepr::Dense(slice.to_vec().into_boxed_slice())
        } else {
            let n_bytes = (r.u32()? as usize).checked_mul(4)?;
            let data = r.take(n_bytes)?;
            let tokens = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| {
                    let tok = u32::from_le_bytes(c);
                    (((tok >> 8) as usize) < m).then_some(tok)
                })
                .collect::<Option<Vec<u32>>>()?;
            UllRepr::Sparse(tokens)
        };
        Some(Self { p, repr })
    }

    /// Deserializes a sketch previously written by [`Self::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = LeReader(bytes);
        let sk = Self::decode_reader(&mut r)?;
        r.0.is_empty().then_some(sk)
    }
}

// ============================================================================
// FlatKll<T> (Contiguous KLL Quantile Sketch for f64 / i64)
// ============================================================================

/// Returns the KLL compactor capacity at `level` given `k` and total `num_levels`.
#[inline]
#[must_use]
pub fn kll_capacity_at(k: usize, num_levels: usize, level: usize) -> usize {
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

/// Maps an `f64` to an order-preserving `u64` key (`-inf < finite < +inf < NaN`, `-0.0 == +0.0`).
#[inline(always)]
#[must_use]
pub const fn f64_kll_key(v: f64) -> u64 {
    if v.is_nan() {
        u64::MAX
    } else if v == 0.0 {
        1u64 << 63
    } else {
        let b = v.to_bits();
        if (b >> 63) != 0 { !b } else { b ^ (1u64 << 63) }
    }
}

/// Maps a signed `i64` to an unsigned order-preserving `u64` key.
#[inline(always)]
#[must_use]
pub const fn i64_kll_key(v: i64) -> u64 {
    (v as u64) ^ (1u64 << 63)
}

/// Contiguous single-buffer KLL compactor store (`items` laid out top-level-first so level 0
/// appends at the tail with `O(1)` push and zero-allocation in-place compaction).
#[derive(Debug, Clone)]
pub struct FlatKll<T: Copy> {
    items: Vec<T>,
    /// Start offset in `items` for each level `0..num_levels`; level `lvl` occupies
    /// `items[level_starts[lvl]..level_end(lvl)]`, with `level_end(0) = items.len()` and
    /// `level_end(lvl) = level_starts[lvl - 1]` for `lvl > 0`.
    level_starts: Vec<usize>,
    min_val: T,
    max_val: T,
}

impl<T: Copy> FlatKll<T> {
    /// Initializes a non-empty [`FlatKll`] with its first observed element `val`.
    #[inline]
    #[must_use]
    pub fn from_first(val: T) -> Self {
        let mut items = Vec::with_capacity(32);
        items.push(val);
        Self {
            items,
            level_starts: vec![0],
            min_val: val,
            max_val: val,
        }
    }

    /// Reconstructs a [`FlatKll`] from per-level slices (`levels[0]` is the bottom level) and
    /// observed `(min_val, max_val)` bounds.
    #[must_use]
    pub fn from_levels(levels: &[Vec<T>], min_val: T, max_val: T) -> Self {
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

    /// Returns the observed minimum value.
    #[inline]
    #[must_use]
    pub const fn min_val(&self) -> T {
        self.min_val
    }

    /// Returns the observed maximum value.
    #[inline]
    #[must_use]
    pub const fn max_val(&self) -> T {
        self.max_val
    }

    /// Returns the number of compactor levels (`>= 1`).
    #[inline]
    #[must_use]
    pub fn num_levels(&self) -> usize {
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

    /// Returns the items stored at compactor level `lvl`.
    #[inline]
    #[must_use]
    pub fn level_slice(&self, lvl: usize) -> &[T] {
        let (s, e) = self.level_range(lvl);
        &self.items[s..e]
    }

    #[inline]
    fn level_len(&self, lvl: usize) -> usize {
        let (s, e) = self.level_range(lvl);
        e - s
    }

    /// Inserts `val` into level 0, compacting upward deterministically when level 0 fills.
    #[inline]
    pub fn update(&mut self, val: T, k: usize, rng_state: &mut u64, key: fn(T) -> u64) {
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

    /// Merges `other` into `self` deterministically.
    pub fn merge(&mut self, other: &Self, k: usize, rng_state: &mut u64, key: fn(T) -> u64) {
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

    /// Returns the approximate quantile at rank fraction `q` in `[0.0, 1.0]`.
    #[must_use]
    pub fn quantile(&self, q: f64, key: fn(T) -> u64) -> T {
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

    /// Maps every level through `wrap` into nested `Vec<Vec<U>>` levels.
    #[must_use]
    pub fn map_levels<U>(&self, wrap: fn(T) -> U) -> Vec<Vec<U>> {
        (0..self.num_levels())
            .map(|lvl| self.level_slice(lvl).iter().map(|&v| wrap(v)).collect())
            .collect()
    }

    /// Returns estimated heap bytes occupied by this store.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        self.items.capacity() * core::mem::size_of::<T>()
            + self.level_starts.capacity() * core::mem::size_of::<usize>()
    }

    fn encode_with(&self, out: &mut Vec<u8>, to_u64: fn(T) -> u64) {
        push_le!(
            out,
            to_u64(self.min_val),
            to_u64(self.max_val),
            self.num_levels() as u32
        );
        for lvl in 0..self.num_levels() {
            let sl = self.level_slice(lvl);
            push_le!(out, sl.len() as u32);
            for &v in sl {
                push_le!(out, to_u64(v));
            }
        }
    }

    fn decode_with(r: &mut LeReader<'_>, from_u64: fn(u64) -> T) -> Option<Self> {
        let min_val = from_u64(r.u64()?);
        let max_val = from_u64(r.u64()?);
        let n_levels = r.u32()? as usize;
        if n_levels == 0 || n_levels > 64 || n_levels > r.0.len() / 4 {
            return None;
        }
        let mut levels = Vec::with_capacity(n_levels);
        for _ in 0..n_levels {
            let len = r.u32()? as usize;
            if len > r.0.len() / 8 {
                return None;
            }
            let items = (0..len)
                .map(|_| Some(from_u64(r.u64()?)))
                .collect::<Option<Vec<T>>>()?;
            levels.push(items);
        }
        Some(Self::from_levels(&levels, min_val, max_val))
    }
}

impl FlatKll<i64> {
    /// Serializes this `i64` KLL store into compact little-endian bytes.
    pub fn encode(&self, out: &mut Vec<u8>) {
        self.encode_with(out, |v| v as u64);
    }

    /// Deserializes an `i64` KLL store previously written by [`Self::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = LeReader(bytes);
        let sk = Self::decode_with(&mut r, |v| v as i64)?;
        r.0.is_empty().then_some(sk)
    }
}

impl FlatKll<f64> {
    /// Serializes this `f64` KLL store into compact little-endian bytes.
    pub fn encode(&self, out: &mut Vec<u8>) {
        self.encode_with(out, f64::to_bits);
    }

    /// Deserializes an `f64` KLL store previously written by [`Self::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = LeReader(bytes);
        let sk = Self::decode_with(&mut r, f64::from_bits)?;
        r.0.is_empty().then_some(sk)
    }
}

// ============================================================================
// DDSketch (alpha = 0.01, bounded m = 2048 bins, exact additive merge)
// ============================================================================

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
pub struct DdSketch {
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

    fn decode_reader(r: &mut LeReader<'_>) -> Option<Self> {
        let mut out = Self::new(f64::from_bits(r.u64()?));
        out.zero_count = r.u64()?;
        out.pos = CollapsingStore::decode(r)?;
        out.neg = CollapsingStore::decode(r)?;
        Some(out)
    }

    /// Deserializes a sketch previously written by [`Self::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = LeReader(bytes);
        let sk = Self::decode_reader(&mut r)?;
        r.0.is_empty().then_some(sk)
    }
}

// ============================================================================
// Unified Compact Versioned Binary Sketch Codec
// ============================================================================

/// Tagged wire envelope unifying all Layer-3 numeric/hash sketches under one versioned codec
/// (`[version: u8 = SKETCH_WIRE_VERSION][kind: u8][payload...]`).
#[derive(Debug, Clone)]
pub enum NumericSketch {
    /// UltraLogLog cardinality sketch (`kind = 1`).
    UltraLogLog(UltraLogLog),
    /// Signed 64-bit KLL quantile sketch (`kind = 2`).
    KllI64(FlatKll<i64>),
    /// 64-bit IEEE-754 KLL quantile sketch (`kind = 3`).
    KllF64(FlatKll<f64>),
    /// Relative-error DDSketch (`kind = 4`).
    DdSketch(DdSketch),
}

impl NumericSketch {
    /// Encodes this sketch with the versioned `[version, kind, payload]` binary header.
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.push(SKETCH_WIRE_VERSION);
        match self {
            Self::UltraLogLog(sk) => {
                out.push(1);
                sk.encode(out);
            }
            Self::KllI64(sk) => {
                out.push(2);
                sk.encode(out);
            }
            Self::KllF64(sk) => {
                out.push(3);
                sk.encode(out);
            }
            Self::DdSketch(sk) => {
                out.push(4);
                sk.encode(out);
            }
        }
    }

    /// Decodes a sketch previously encoded with [`Self::encode`], rejecting unknown versions,
    /// unknown kinds, truncated payloads, or trailing garbage.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = LeReader(bytes);
        if r.u8()? != SKETCH_WIRE_VERSION {
            return None;
        }
        let sketch = match r.u8()? {
            1 => Self::UltraLogLog(UltraLogLog::decode_reader(&mut r)?),
            2 => Self::KllI64(FlatKll::decode_with(&mut r, |v| v as i64)?),
            3 => Self::KllF64(FlatKll::decode_with(&mut r, f64::from_bits)?),
            4 => Self::DdSketch(DdSketch::decode_reader(&mut r)?),
            _ => return None,
        };
        r.0.is_empty().then_some(sketch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ultraloglog_precisions_8_to_16_merge_and_codec() {
        let seed = 0x517c_c1b7_2722_0a95u64;
        let ps: &[u8] = if cfg!(miri) {
            &[8, 10, 12]
        } else {
            &[8, 9, 10, 12, 14, 16]
        };
        let n = if cfg!(miri) { 120usize } else { 4_000usize };
        for &p in ps {
            let mut full = UltraLogLog::with_precision(p);
            let mut a = UltraLogLog::with_precision(p);
            let mut b = UltraLogLog::with_precision(p);
            assert_eq!(full.precision(), p);
            assert_eq!(full.num_registers(), 1usize << p);
            for i in 0..n as u64 {
                let h = mix64(i ^ seed);
                full.insert_hash(h);
                if i % 2 == 0 {
                    a.insert_hash(h);
                } else {
                    b.insert_hash(h);
                }
            }
            a.merge(&b);
            assert_eq!(a.estimate_i64(), full.estimate_i64());

            let mut buf = Vec::new();
            full.encode(&mut buf);
            let dec = UltraLogLog::decode(&buf).unwrap();
            assert_eq!(dec.precision(), p);
            assert_eq!(dec.estimate_i64(), full.estimate_i64());

            let regs = full.to_registers();
            let from_regs = UltraLogLog::from_registers(p, &regs).unwrap();
            assert_eq!(from_regs.estimate_i64(), full.estimate_i64());
        }

        // Cross-precision merge folds down to the lower precision cleanly.
        let mut p10 = UltraLogLog::with_precision(10);
        let mut p12 = UltraLogLog::with_precision(12);
        for i in 0..n as u64 {
            let h = mix64(i ^ seed);
            if i % 2 == 0 {
                p10.insert_hash(h);
            } else {
                p12.insert_hash(h);
            }
        }
        p12.merge(&p10);
        assert_eq!(p12.precision(), 10);
        if !cfg!(miri) {
            let err = ((p12.estimate() - n as f64) / (n as f64)).abs();
            assert!(err < 0.08, "cross-p merge err too high: {err:.4}");
        }
    }

    #[test]
    fn ull_lut_and_branchless_merge_match_reference_exhaustively() {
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

        let step = if cfg!(miri) { 17usize } else { 1usize };
        for a in (0u8..=255).step_by(step) {
            for b in (0u8..=255).step_by(step) {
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
    fn numeric_sketch_versioned_wire_codec_roundtrips_and_rejects_corrupt() {
        let mut ull = UltraLogLog::with_precision(10);
        for i in 0..500u64 {
            ull.insert_hash(mix64(i));
        }

        let mut rng = 7u64;
        let mut kll_i64 = FlatKll::from_first(0i64);
        let mut kll_f64 = FlatKll::from_first(0.0f64);
        let mut dd = DdSketch::new(0.01);
        for i in 1..=300i64 {
            kll_i64.update(i, KLL_DEFAULT_K, &mut rng, i64_kll_key);
            kll_f64.update(i as f64 * 0.5, KLL_DEFAULT_K, &mut rng, f64_kll_key);
            dd.update(i as f64 * 0.5);
        }

        let cases = [
            NumericSketch::UltraLogLog(ull.clone()),
            NumericSketch::KllI64(kll_i64.clone()),
            NumericSketch::KllF64(kll_f64.clone()),
            NumericSketch::DdSketch(dd.clone()),
        ];
        for case in &cases {
            let mut buf = Vec::new();
            case.encode(&mut buf);
            assert_eq!(buf[0], SKETCH_WIRE_VERSION);
            let dec = NumericSketch::decode(&buf).unwrap();
            match (case, dec) {
                (NumericSketch::UltraLogLog(a), NumericSketch::UltraLogLog(b)) => {
                    assert_eq!(a, &b);
                }
                (NumericSketch::KllI64(a), NumericSketch::KllI64(b)) => {
                    assert_eq!(a.quantile(0.5, i64_kll_key), b.quantile(0.5, i64_kll_key));
                }
                (NumericSketch::KllF64(a), NumericSketch::KllF64(b)) => {
                    assert_eq!(
                        a.quantile(0.5, f64_kll_key).to_bits(),
                        b.quantile(0.5, f64_kll_key).to_bits()
                    );
                }
                (NumericSketch::DdSketch(a), NumericSketch::DdSketch(b)) => {
                    assert_eq!(a, &b);
                }
                _ => panic!("kind mismatch"),
            }
            // Reject wrong version, unknown kind, truncation, and trailing bytes.
            let mut bad_ver = buf.clone();
            bad_ver[0] = SKETCH_WIRE_VERSION + 1;
            assert!(NumericSketch::decode(&bad_ver).is_none());
            let mut bad_trail = buf.clone();
            bad_trail.push(0);
            assert!(NumericSketch::decode(&bad_trail).is_none());
            assert!(NumericSketch::decode(&buf[..buf.len() - 1]).is_none());
        }
        assert!(NumericSketch::decode(&[SKETCH_WIRE_VERSION, 99]).is_none());
        assert!(UltraLogLog::decode(&[2, 7, 0, 0, 0, 0]).is_none());
        assert!(UltraLogLog::decode(&[2, 17, 0, 0, 0, 0]).is_none());
    }

    #[test]
    fn ddsketch_nan_quantile_saturating_count_and_extreme_indices() {
        let mut dd = DdSketch::new(0.01);
        dd.update(10.0);
        dd.update(20.0);
        assert_eq!(dd.quantile(f64::NAN), None);

        let mut store = CollapsingStore::new(16);
        store.add(i32::MIN, 1);
        store.add(i32::MAX, 1);
        assert_eq!(store.total, 2);

        let mut store_rev = CollapsingStore::new(16);
        store_rev.add(i32::MAX, 1);
        store_rev.add(i32::MIN, 1);
        assert_eq!(store_rev.total, 2);

        let mut sat = DdSketch::new(0.01);
        sat.zero_count = u64::MAX;
        sat.update(5.0);
        assert_eq!(sat.count(), u64::MAX);
    }
}
