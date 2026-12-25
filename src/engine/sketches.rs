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

#[inline]
fn take_bytes<'a>(bytes: &'a [u8], pos: &mut usize, n: usize) -> Option<&'a [u8]> {
    let s = bytes.get(*pos..*pos + n)?;
    *pos += n;
    Some(s)
}

#[inline]
fn take_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        take_bytes(bytes, pos, 4)?.try_into().ok()?,
    ))
}

#[inline]
fn take_u64(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        take_bytes(bytes, pos, 8)?.try_into().ok()?,
    ))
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

#[inline(always)]
const fn ull_merge_reg(a: u8, b: u8) -> u8 {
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
    hi | contrib
}

#[inline(always)]
fn ull_reg_phi(r: u8) -> f64 {
    if r == 0 {
        return 1.0;
    }
    let (k, d) = ((r >> 2) as usize, (r & 0b11) as usize);
    if k == 1 {
        return K1_WEIGHT;
    }
    if k == 2 {
        return if (d & 0b10) != 0 {
            K2_D2_WEIGHT
        } else {
            K2_D0_WEIGHT
        };
    }
    libm::ldexp(POW2_NEG_QUARTER[k & 3], -((k >> 2) as i32)) * AREA_MULT_QUARTER[d]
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
    for k in 3..45usize {
        if u < 1e-12 {
            break;
        }
        let eu = libm::exp(-u);
        let e2u = eu * eu;
        let e4u = e2u * e2u;
        let scale = libm::ldexp(POW2_NEG_QUARTER[k & 3], -((k >> 2) as i32));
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

    fn promote_to_dense(&mut self) {
        let UllRepr::Sparse(tokens) = &mut self.repr else {
            return;
        };
        let mut regs = Box::new([0u8; ULL_M]);
        for &tok in tokens.iter() {
            let idx = (tok >> 8) as usize;
            regs[idx] = ull_update_reg(regs[idx], (tok & 0xff) as u8);
        }
        self.repr = UllRepr::Dense(regs);
    }

    /// Merges `other` into `self` (commutative, associative, idempotent).
    pub fn merge(&mut self, other: &Self) {
        match (&mut self.repr, &other.repr) {
            (UllRepr::Dense(a), UllRepr::Dense(b)) => {
                for (da, &sb) in a.iter_mut().zip(b.iter()) {
                    *da = ull_merge_reg(*da, sb);
                }
            }
            (UllRepr::Dense(a), UllRepr::Sparse(tokens)) => {
                for &tok in tokens {
                    let idx = (tok >> 8) as usize;
                    a[idx] = ull_update_reg(a[idx], (tok & 0xff) as u8);
                }
            }
            (UllRepr::Sparse(_), UllRepr::Dense(_)) => {
                self.promote_to_dense();
                self.merge(other);
            }
            (UllRepr::Sparse(a), UllRepr::Sparse(b)) => {
                if b.is_empty() {
                    return;
                }
                if a.len() + b.len() > ULL_SPARSE_LIMIT {
                    self.promote_to_dense();
                    self.merge(other);
                    return;
                }
                let mut merged = Vec::with_capacity(a.len() + b.len());
                let (mut i, mut j) = (0usize, 0usize);
                while i < a.len() && j < b.len() {
                    match a[i].cmp(&b[j]) {
                        Ordering::Less => {
                            merged.push(a[i]);
                            i += 1;
                        }
                        Ordering::Greater => {
                            merged.push(b[j]);
                            j += 1;
                        }
                        Ordering::Equal => {
                            merged.push(a[i]);
                            i += 1;
                            j += 1;
                        }
                    }
                }
                merged.extend_from_slice(&a[i..]);
                merged.extend_from_slice(&b[j..]);
                *a = merged;
                if a.len() > ULL_SPARSE_LIMIT {
                    self.promote_to_dense();
                }
            }
        }
    }

    /// Returns the estimated distinct cardinality using the closed-form FGRA estimator.
    #[must_use]
    pub fn estimate(&self) -> f64 {
        match &self.repr {
            UllRepr::Sparse(tokens) => {
                if tokens.is_empty() {
                    return 0.0;
                }
                let mut regs = [0u8; ULL_M];
                for &tok in tokens {
                    let idx = (tok >> 8) as usize;
                    regs[idx] = ull_update_reg(regs[idx], (tok & 0xff) as u8);
                }
                Self::estimate_dense(&regs)
            }
            UllRepr::Dense(regs) => Self::estimate_dense(regs),
        }
    }

    fn estimate_dense(regs: &[u8; ULL_M]) -> f64 {
        let (mut z, mut empty) = (0.0f64, 0usize);
        for &r in regs {
            if r == 0 {
                empty += 1;
                z += 1.0;
            } else {
                z += ull_reg_phi(r);
            }
        }
        if empty == ULL_M {
            return 0.0;
        }
        if empty > (ULL_M * 7) / 8 {
            return -(ULL_M as f64) * libm::log((empty as f64) / (ULL_M as f64));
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
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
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
        let mut pos = 1usize;
        match *bytes.first()? {
            0 => {
                let len = take_u32(bytes, &mut pos)? as usize;
                let byte_len = len.checked_mul(4)?;
                let data = take_bytes(bytes, &mut pos, byte_len)?;
                let mut tokens = Vec::with_capacity(len);
                for c in data.chunks_exact(4) {
                    let tok = u32::from_le_bytes(c.try_into().unwrap());
                    if ((tok >> 8) as usize) >= ULL_M {
                        return None;
                    }
                    tokens.push(tok);
                }
                Some(Self {
                    repr: UllRepr::Sparse(tokens),
                })
            }
            1 => {
                let mut regs = Box::new([0u8; ULL_M]);
                regs.copy_from_slice(take_bytes(bytes, &mut pos, ULL_M)?);
                Some(Self {
                    repr: UllRepr::Dense(regs),
                })
            }
            _ => None,
        }
    }
}

// ============================================================================
// KLL Quantile Sketch (K = 200, +-1.33% rank error, deterministic splitmix64)
// ============================================================================

/// Default KLL accuracy parameter (`K = 200` gives `±1.33%` normalized rank error at 99% confidence).
pub(crate) const KLL_DEFAULT_K: usize = 200;

/// Deterministic mergeable KLL quantile sketch over arbitrary ordered [`ScalarValue`]s.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct KllSketch {
    k: usize,
    n: u64,
    rng_state: u64,
    compactors: Vec<Vec<ScalarValue>>,
    min_val: Option<ScalarValue>,
    max_val: Option<ScalarValue>,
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
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => {
            crate::model::columnar::hash::f64_to_minmax_u64(*x)
                .cmp(&crate::model::columnar::hash::f64_to_minmax_u64(*y))
        }
        (ScalarValue::Float64(x), _) if x.is_nan() => Ordering::Greater,
        (_, ScalarValue::Float64(y)) if y.is_nan() => Ordering::Less,
        _ => cmp_scalars(a, b, &SortKey::asc(0), CmpMode::Sql3vl),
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
            compactors: vec![Vec::new()],
            min_val: None,
            max_val: None,
        }
    }

    #[inline]
    fn capacity_at(&self, level: usize) -> usize {
        let depth = self
            .compactors
            .len()
            .saturating_sub(1)
            .saturating_sub(level);
        let mut cap = self.k as f64;
        for _ in 0..depth {
            cap *= 2.0 / 3.0;
            if cap <= 2.0 {
                return 2;
            }
        }
        let c = cap as usize;
        (if (c as f64) < cap { c + 1 } else { c }).max(2)
    }

    #[inline]
    fn update_bounds(&mut self, val: &ScalarValue) {
        if self
            .min_val
            .as_ref()
            .is_none_or(|m| cmp_kll(val, m) == Ordering::Less)
        {
            self.min_val = Some(val.clone());
        }
        if self
            .max_val
            .as_ref()
            .is_none_or(|m| cmp_kll(val, m) == Ordering::Greater)
        {
            self.max_val = Some(val.clone());
        }
    }

    /// Inserts a non-null [`ScalarValue`] into the sketch.
    pub fn update(&mut self, val: ScalarValue) {
        if val.is_null_or_absent() {
            return;
        }
        self.update_bounds(&val);
        self.n += 1;
        if self.compactors.is_empty() {
            self.compactors.push(Vec::new());
        }
        self.compactors[0].push(val);
        if self.compactors[0].len() >= self.capacity_at(0) {
            self.compact_from(0);
        }
    }

    fn compact_from(&mut self, mut lvl: usize) {
        while lvl < self.compactors.len() && self.compactors[lvl].len() >= self.capacity_at(lvl) {
            if lvl + 1 == self.compactors.len() {
                self.compactors.push(Vec::new());
            }
            self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let coin = (mix64(self.rng_state) & 1) as usize;
            let mut sorted = core::mem::take(&mut self.compactors[lvl]);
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
            self.compactors[lvl] = kept;
            self.compactors[lvl + 1].extend(promoted);
            lvl += 1;
        }
    }

    /// Merges `other` into `self` deterministically across parallel workers.
    pub fn merge(&mut self, other: &Self) {
        if other.n == 0 {
            return;
        }
        self.n += other.n;
        if let Some(om) = &other.min_val {
            self.update_bounds(om);
        }
        if let Some(om) = &other.max_val {
            self.update_bounds(om);
        }
        if self.compactors.len() < other.compactors.len() {
            self.compactors
                .resize_with(other.compactors.len(), Vec::new);
        }
        for (lvl, src) in other.compactors.iter().enumerate() {
            self.compactors[lvl].extend(src.iter().cloned());
        }
        for lvl in 0..self.compactors.len() {
            if self.compactors[lvl].len() >= self.capacity_at(lvl) {
                self.compact_from(lvl);
            }
        }
    }

    /// Returns the approximate quantile at rank fraction `q` in `[0.0, 1.0]`.
    #[must_use]
    pub fn quantile(&self, q: f64) -> Option<ScalarValue> {
        if self.n == 0 || q.is_nan() {
            return None;
        }
        if q <= 0.0 {
            return self.min_val.clone();
        }
        if q >= 1.0 {
            return self.max_val.clone();
        }
        let mut weighted = Vec::new();
        let mut total_w = 0u64;
        for (lvl, items) in self.compactors.iter().enumerate() {
            let w = 1u64 << lvl.min(62);
            for item in items {
                weighted.push((item, w));
                total_w = total_w.saturating_add(w);
            }
        }
        if weighted.is_empty() {
            return self.min_val.clone();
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
        self.max_val.clone()
    }

    /// Returns estimated heap bytes occupied by this sketch.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        self.compactors
            .iter()
            .map(|c| 24 + c.capacity() * core::mem::size_of::<ScalarValue>())
            .sum()
    }

    /// Serializes this sketch into compact binary bytes for partial batches / spill.
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.k as u32).to_le_bytes());
        out.extend_from_slice(&self.n.to_le_bytes());
        out.extend_from_slice(&self.rng_state.to_le_bytes());
        let mut tmp = Vec::new();
        for opt in [&self.min_val, &self.max_val] {
            match opt {
                Some(v) => {
                    out.push(1);
                    tmp.clear();
                    let _ = encode_scalar_into(&mut tmp, v);
                    out.extend_from_slice(&(tmp.len() as u32).to_le_bytes());
                    out.extend_from_slice(&tmp);
                }
                None => out.push(0),
            }
        }
        out.extend_from_slice(&(self.compactors.len() as u32).to_le_bytes());
        for c in &self.compactors {
            out.extend_from_slice(&(c.len() as u32).to_le_bytes());
            for item in c {
                tmp.clear();
                let _ = encode_scalar_into(&mut tmp, item);
                out.extend_from_slice(&(tmp.len() as u32).to_le_bytes());
                out.extend_from_slice(&tmp);
            }
        }
    }

    /// Deserializes a sketch previously written by [`Self::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut pos = 0usize;
        let k = take_u32(bytes, &mut pos)? as usize;
        let n = take_u64(bytes, &mut pos)?;
        let rng_state = take_u64(bytes, &mut pos)?;
        let read_scalar = |p: &mut usize| -> Option<ScalarValue> {
            let len = take_u32(bytes, p)? as usize;
            decode_scalar_slice(take_bytes(bytes, p, len)?).ok()
        };
        let read_opt = |p: &mut usize| -> Option<Option<ScalarValue>> {
            match *take_bytes(bytes, p, 1)?.first()? {
                0 => Some(None),
                1 => Some(Some(read_scalar(p)?)),
                _ => None,
            }
        };
        let (min_val, max_val) = (read_opt(&mut pos)?, read_opt(&mut pos)?);
        let n_levels = take_u32(bytes, &mut pos)? as usize;
        if n_levels > 64 || n_levels > (bytes.len() - pos) / 4 {
            return None;
        }
        let mut compactors = Vec::with_capacity(n_levels);
        for _ in 0..n_levels {
            let len = take_u32(bytes, &mut pos)? as usize;
            if len > (bytes.len() - pos) / 4 {
                return None;
            }
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_scalar(&mut pos)?);
            }
            compactors.push(items);
        }
        Some(Self {
            k: k.max(8),
            n,
            rng_state,
            compactors,
            min_val,
            max_val,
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
            let shift = (rel + 1) - self.max_bins;
            if shift >= self.counts.len() {
                let collapsed = self.total.saturating_sub(count);
                self.counts.clear();
                self.counts.resize(self.max_bins, 0);
                self.counts[0] = collapsed;
                self.counts[self.max_bins - 1] = count;
                self.offset = index.saturating_sub(self.max_bins as i32 - 1);
            } else {
                let collapsed = self.counts[..=shift]
                    .iter()
                    .copied()
                    .fold(0u64, u64::saturating_add);
                let mut next = vec![0u64; self.max_bins];
                next[0] = collapsed;
                let tail = self.counts.len() - (shift + 1);
                next[1..1 + tail].copy_from_slice(&self.counts[shift + 1..]);
                next[self.max_bins - 1] = count;
                self.counts = next;
                self.offset = self
                    .offset
                    .saturating_add(shift.min(i32::MAX as usize) as i32);
            }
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
        out.extend_from_slice(&(self.max_bins as u32).to_le_bytes());
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&(self.counts.len() as u32).to_le_bytes());
        for &c in &self.counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }

    fn decode(bytes: &[u8], pos: &mut usize) -> Option<Self> {
        let max_bins = take_u32(bytes, pos)? as usize;
        let offset = take_u32(bytes, pos)? as i32;
        let len = take_u32(bytes, pos)? as usize;
        if len > DDSKETCH_MAX_BINS || len > (bytes.len() - *pos) / 8 {
            return None;
        }
        let (mut counts, mut total) = (Vec::with_capacity(len), 0u64);
        for _ in 0..len {
            let c = take_u64(bytes, pos)?;
            total = total.saturating_add(c);
            counts.push(c);
        }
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
        out.extend_from_slice(&self.alpha.to_le_bytes());
        out.extend_from_slice(&self.zero_count.to_le_bytes());
        self.pos.encode(out);
        self.neg.encode(out);
    }

    /// Deserializes a sketch previously written by [`Self::encode`].
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut pos = 0usize;
        let alpha = f64::from_bits(take_u64(bytes, &mut pos)?);
        let zero_count = take_u64(bytes, &mut pos)?;
        let pos_store = CollapsingStore::decode(bytes, &mut pos)?;
        let neg_store = CollapsingStore::decode(bytes, &mut pos)?;
        let mut out = Self::new(alpha);
        out.zero_count = zero_count;
        out.pos = pos_store;
        out.neg = neg_store;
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
        for &n in &[0usize, 1, 25, 250, 2_000, 25_000, 100_000] {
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
        for i in 0..10_000i64 {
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
        assert!((p50 - 5_000).abs() <= 250, "p50={p50}");
        assert!((p95 - 9_500).abs() <= 250, "p95={p95}");

        let mut sk = KllSketch::new(KLL_DEFAULT_K, 13);
        for i in 0..1_000 {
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
        for i in 1..=10_000 {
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
        assert!(((p50 - 1250.0) / 1250.0).abs() < 0.02, "p50={p50}");
        assert!(((p99 - 2475.0) / 2475.0).abs() < 0.02, "p99={p99}");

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
}
