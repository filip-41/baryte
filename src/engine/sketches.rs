//! Engine-layer streaming sketches re-exporting Layer-3 [`UltraLogLog`] / [`DdSketch`] from
//! [`crate::model::sketches`] and wrapping [`FlatKll`] with SQL3VL [`ScalarValue`] support.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::ScalarValue;
use crate::model::columnar::hash::mix64;
#[allow(unused_imports)]
pub(crate) use crate::model::sketches::{DDSKETCH_MAX_BINS, DdSketch, KLL_DEFAULT_K, UltraLogLog};
use crate::model::sketches::{FlatKll, f64_kll_key, i64_kll_key, kll_capacity_at};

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
    pub(crate) fn new(k: usize, seed: u64) -> Self {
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
                compactors: f.map_levels(ScalarValue::Float64),
                min_val: Some(ScalarValue::Float64(f.min_val())),
                max_val: Some(ScalarValue::Float64(f.max_val())),
            },
            KllStore::I64(i) => KllStore::Generic {
                compactors: i.map_levels(ScalarValue::Int64),
                min_val: Some(ScalarValue::Int64(i.min_val())),
                max_val: Some(ScalarValue::Int64(i.max_val())),
            },
            g @ KllStore::Generic { .. } => g,
        };
    }

    /// Inserts a non-null [`ScalarValue`] into the sketch.
    #[inline]
    pub(crate) fn update(&mut self, val: ScalarValue) {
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
    pub(crate) fn merge(&mut self, other: &Self) {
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
                        f.map_levels(ScalarValue::Float64),
                        Some(ScalarValue::Float64(f.min_val())),
                        Some(ScalarValue::Float64(f.max_val())),
                    ),
                    KllStore::I64(i) => (
                        i.map_levels(ScalarValue::Int64),
                        Some(ScalarValue::Int64(i.min_val())),
                        Some(ScalarValue::Int64(i.max_val())),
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
    pub(crate) fn quantile(&self, q: f64) -> Option<ScalarValue> {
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
    pub(crate) fn estimated_bytes(&self) -> usize {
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
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(out, self.k as u32, self.n, self.rng_state);
        let mut tmp = Vec::new();
        match &self.store {
            KllStore::Empty => {
                out.push(0);
                out.push(0);
                push_le!(out, 1u32, 0u32);
            }
            KllStore::F64(f) => {
                for v in [f.min_val(), f.max_val()] {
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
                for v in [i.min_val(), i.max_val()] {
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
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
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
        let mut overflow_buf = vec![0u8];
        overflow_buf.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(UltraLogLog::decode(&overflow_buf).is_none());

        let mut oob_buf = vec![0u8];
        oob_buf.extend_from_slice(&1u32.to_le_bytes());
        let bad_tok = ((1u32 << 12) << 8) | 1;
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
        let mut kll_bad_levels = Vec::new();
        kll_bad_levels.extend_from_slice(&200u32.to_le_bytes());
        kll_bad_levels.extend_from_slice(&0u64.to_le_bytes());
        kll_bad_levels.extend_from_slice(&0u64.to_le_bytes());
        kll_bad_levels.extend_from_slice(&[0u8, 0u8]);
        kll_bad_levels.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(KllSketch::decode(&kll_bad_levels).is_none());

        let mut kll_bad_items = Vec::new();
        kll_bad_items.extend_from_slice(&200u32.to_le_bytes());
        kll_bad_items.extend_from_slice(&0u64.to_le_bytes());
        kll_bad_items.extend_from_slice(&0u64.to_le_bytes());
        kll_bad_items.extend_from_slice(&[0u8, 0u8]);
        kll_bad_items.extend_from_slice(&1u32.to_le_bytes());
        kll_bad_items.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(KllSketch::decode(&kll_bad_items).is_none());

        let mut dd_bad = Vec::new();
        dd_bad.extend_from_slice(&0.01f64.to_le_bytes());
        dd_bad.extend_from_slice(&0u64.to_le_bytes());
        dd_bad.extend_from_slice(&(DDSKETCH_MAX_BINS as u32).to_le_bytes());
        dd_bad.extend_from_slice(&0i32.to_le_bytes());
        dd_bad.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(DdSketch::decode(&dd_bad).is_none());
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

        let mut buf = Vec::new();
        a.encode(&mut buf);
        let dec = KllSketch::decode(&buf).unwrap();
        assert_eq!(a.quantile(0.50), dec.quantile(0.50));
        assert_eq!(a.quantile(0.95), dec.quantile(0.95));

        let mut mixed = KllSketch::new(KLL_DEFAULT_K, 7);
        mixed.update(ScalarValue::Float64(1.5));
        mixed.update(ScalarValue::Int64(2));
        assert!(matches!(mixed.store, KllStore::Generic { .. }));
        assert_eq!(mixed.quantile(0.0), Some(ScalarValue::Float64(1.5)));
        assert_eq!(mixed.quantile(1.0), Some(ScalarValue::Int64(2)));
    }
}
