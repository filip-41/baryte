//! Radix-sharded 3-wise Binary Fuse filter (`BinaryFuse8` / `BinaryFuse16`).

use alloc::vec;
use alloc::vec::Vec;

use crate::host::{Executor, SyncLock};

use super::super::ValidityBitmap;
use super::super::hash::{hash_numeric_i64, mix64};
use super::{ceil_usize, ln_f64};

pub(super) trait FuseWord: Copy + Default + Send + Sync + Eq {
    fn from_hash(h: u64) -> Self;
    fn bit_xor(self, rhs: Self) -> Self;
}

impl FuseWord for u8 {
    #[inline(always)]
    fn from_hash(h: u64) -> Self {
        (h ^ (h >> 32)) as u8
    }
    #[inline(always)]
    fn bit_xor(self, rhs: Self) -> Self {
        self ^ rhs
    }
}

impl FuseWord for u16 {
    #[inline(always)]
    fn from_hash(h: u64) -> Self {
        (h ^ (h >> 32)) as u16
    }
    #[inline(always)]
    fn bit_xor(self, rhs: Self) -> Self {
        self ^ rhs
    }
}

/// Contiguous `P x L_shard` radix-sharded 3-wise Binary Fuse filter parameterized by `W`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ShardedBinaryFuse<W> {
    shard_shift: u32,
    shard_array_len: usize,
    seg_len: usize,
    seg_len_mask: usize,
    seg_count_len: usize,
    shard_seeds: Vec<u64>,
    fingerprints: Vec<W>,
}

#[inline(always)]
fn fuse_triple(
    mh: u64,
    seg_count_len: usize,
    seg_len: usize,
    mask: usize,
) -> (usize, usize, usize) {
    let h0 = (((mh as u128) * (seg_count_len as u128)) >> 64) as usize;
    let h1 = (h0 + seg_len) ^ (((mh >> 18) as usize) & mask);
    let h2 = (h0 + seg_len * 2) ^ ((mh as usize) & mask);
    (h0, h1, h2)
}

fn map_shards<T: Send>(
    num_shards: usize,
    exec: Option<&dyn Executor>,
    f: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    if let Some(ex) = exec
        && num_shards > 1
        && ex.parallelism() > 1
    {
        let slots: Vec<SyncLock<Option<T>>> =
            (0..num_shards).map(|_| SyncLock::new(None)).collect();
        ex.run_parallel(num_shards.min(ex.parallelism()).max(1), &|wid, active| {
            let mut s = wid;
            while s < num_shards {
                slots[s].with(|dst| *dst = Some(f(s)));
                s += active;
            }
        });
        slots
            .into_iter()
            .map(|s| s.into_inner().expect("shard populated"))
            .collect()
    } else {
        (0..num_shards).map(f).collect()
    }
}

impl<W: FuseWord> ShardedBinaryFuse<W> {
    fn choose_num_shards(n: usize, exec: Option<&dyn Executor>) -> usize {
        let target_shards = n.div_ceil(32_768).next_power_of_two().clamp(1, 256);
        let par_hint = exec.map_or(1, Executor::parallelism);
        if n >= 32_768 && par_hint > 1 {
            target_shards.max(par_hint.next_power_of_two().min(64))
        } else {
            target_shards
        }
    }

    fn try_build_from_slice<T: Copy + Sync>(
        items: &[T],
        hash_fn: impl Fn(T) -> u64 + Sync + Copy,
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        let n = items.len();
        if n == 0 {
            return Some(Self::empty());
        }
        let num_shards = Self::choose_num_shards(n, exec);
        let shard_bits = num_shards.trailing_zeros();
        let shard_shift = if shard_bits == 0 { 64 } else { 64 - shard_bits };
        if let Some(ex) = exec
            && num_shards > 1
            && ex.parallelism() > 1
            && n >= 32_768
        {
            let workers = ex.parallelism().min(n / 8_192).max(1);
            let worker_slots: Vec<SyncLock<Option<Vec<Vec<u64>>>>> =
                (0..workers).map(|_| SyncLock::new(None)).collect();
            ex.run_parallel(workers, &|wid, active| {
                let active = active.clamp(1, workers);
                if wid >= active {
                    return;
                }
                let chunk_len = n.div_ceil(active);
                let start = wid.saturating_mul(chunk_len).min(n);
                let end = start.saturating_add(chunk_len).min(n);
                if start >= end {
                    return;
                }
                let mut local: Vec<Vec<u64>> = (0..num_shards)
                    .map(|_| Vec::with_capacity((end - start) / num_shards + 16))
                    .collect();
                for &item in &items[start..end] {
                    let h = hash_fn(item);
                    local[(h >> shard_shift) as usize].push(h);
                }
                worker_slots[wid].with(|dst| *dst = Some(local));
            });
            let worker_shards: Vec<Vec<Vec<u64>>> = worker_slots
                .into_iter()
                .filter_map(SyncLock::into_inner)
                .collect();
            return Self::try_build_from_worker_shards(
                &worker_shards,
                num_shards,
                max_retries,
                exec,
            );
        }
        let mut shards: Vec<Vec<u64>> = (0..num_shards)
            .map(|_| Vec::with_capacity(n / num_shards + 16))
            .collect();
        for &item in items {
            let h = hash_fn(item);
            let s = if shard_bits == 0 {
                0
            } else {
                (h >> shard_shift) as usize
            };
            shards[s].push(h);
        }
        for s in &mut shards {
            s.sort_unstable();
            s.dedup();
        }
        Self::peel_deduped_shards(&shards, shard_shift, max_retries, exec)
    }

    pub(super) fn try_build_from_hashes(
        hashes: &[u64],
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        Self::try_build_from_slice(hashes, |h| h, max_retries, exec)
    }

    pub(super) fn try_build_from_i64_slice(
        keys: &[i64],
        seed: u64,
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        Self::try_build_from_slice(keys, |k| hash_numeric_i64(k, seed), max_retries, exec)
    }

    pub(super) fn try_build_from_worker_shards(
        worker_shards: &[Vec<Vec<u64>>],
        num_shards: usize,
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        debug_assert!(num_shards.is_power_of_two());
        let shard_bits = num_shards.trailing_zeros();
        let shard_shift = if shard_bits == 0 { 64 } else { 64 - shard_bits };
        let shards: Vec<Vec<u64>> = map_shards(num_shards, exec, |s| {
            let cap: usize = worker_shards.iter().map(|w| w[s].len()).sum();
            let mut v = Vec::with_capacity(cap);
            for w in worker_shards {
                v.extend_from_slice(&w[s]);
            }
            v.sort_unstable();
            v.dedup();
            v
        });
        Self::peel_deduped_shards(&shards, shard_shift, max_retries, exec)
    }

    fn empty() -> Self {
        Self {
            shard_shift: 64,
            shard_array_len: 12,
            seg_len: 4,
            seg_len_mask: 3,
            seg_count_len: 4,
            shard_seeds: vec![0],
            fingerprints: vec![W::default(); 12],
        }
    }

    fn peel_deduped_shards(
        shards: &[Vec<u64>],
        shard_shift: u32,
        max_retries: usize,
        exec: Option<&dyn Executor>,
    ) -> Option<Self> {
        let num_shards = shards.len();
        let max_n = shards.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let exp_f = ln_f64(max_n as f64) / ln_f64(3.33) + 2.25;
        let seg_len = (1usize << (if exp_f < 0.0 { 0 } else { exp_f as u32 }).min(18)).max(4);
        let seg_len_mask = seg_len - 1;
        let factor = (0.875 + 0.25 * ln_f64(1_000_000.0) / ln_f64(max_n.max(2) as f64)).max(1.125);
        let seg_count = ceil_usize((max_n as f64) * factor).div_ceil(seg_len).max(3);
        let (shard_array_len, seg_count_len) = (seg_count * seg_len, (seg_count - 2) * seg_len);

        let peel_one = |s_idx: usize, keys: &[u64]| -> Option<(u64, Vec<W>)> {
            let m = keys.len();
            if m == 0 {
                return Some((0, vec![W::default(); shard_array_len]));
            }
            let (mut t2c, mut t2h) = (vec![0u8; shard_array_len], vec![0u64; shard_array_len]);
            let (mut alone, mut rev_h, mut rev_i) = (
                Vec::with_capacity(shard_array_len),
                Vec::with_capacity(m),
                Vec::with_capacity(m),
            );
            let mut seed =
                0x243f_6a88_85a3_08d3_u64 ^ mix64((s_idx as u64).wrapping_add(0x517c_c1b7));
            for _ in 0..max_retries.max(1) {
                t2c.fill(0);
                t2h.fill(0);
                alone.clear();
                rev_h.clear();
                rev_i.clear();
                let mut overflow = false;
                for &k in keys {
                    let mh = mix64(k.wrapping_add(seed));
                    let (h0, h1, h2) = fuse_triple(mh, seg_count_len, seg_len, seg_len_mask);
                    if t2c[h0] == 255 || t2c[h1] == 255 || t2c[h2] == 255 {
                        overflow = true;
                        break;
                    }
                    for u in [h0, h1, h2] {
                        t2c[u] += 1;
                        t2h[u] ^= mh;
                    }
                }
                if !overflow {
                    for (v, &deg) in t2c.iter().enumerate() {
                        if deg == 1 {
                            alone.push(v as u32);
                        }
                    }
                    while let Some(v_u32) = alone.pop() {
                        let v = v_u32 as usize;
                        if t2c[v] != 1 {
                            continue;
                        }
                        let mh = t2h[v];
                        let (h0, h1, h2) = fuse_triple(mh, seg_count_len, seg_len, seg_len_mask);
                        rev_h.push(mh);
                        rev_i.push(if v == h0 {
                            0u8
                        } else if v == h1 {
                            1
                        } else {
                            2
                        });
                        for u in [h0, h1, h2] {
                            t2c[u] = t2c[u].wrapping_sub(1);
                            t2h[u] ^= mh;
                            if u != v && t2c[u] == 1 {
                                alone.push(u as u32);
                            }
                        }
                    }
                    if rev_h.len() == m {
                        let mut fps = vec![W::default(); shard_array_len];
                        for i in (0..m).rev() {
                            let mh = rev_h[i];
                            let (h0, h1, h2) =
                                fuse_triple(mh, seg_count_len, seg_len, seg_len_mask);
                            let fp = W::from_hash(mh);
                            match rev_i[i] {
                                0 => fps[h0] = fp.bit_xor(fps[h1]).bit_xor(fps[h2]),
                                1 => fps[h1] = fp.bit_xor(fps[h0]).bit_xor(fps[h2]),
                                _ => fps[h2] = fp.bit_xor(fps[h0]).bit_xor(fps[h1]),
                            }
                        }
                        return Some((seed, fps));
                    }
                }
                seed = mix64(seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
            }
            None
        };

        let results = map_shards(num_shards, exec, |s| peel_one(s, &shards[s]));
        let mut shard_seeds = vec![0u64; num_shards];
        let mut fingerprints = vec![W::default(); num_shards * shard_array_len];
        for (s, res) in results.into_iter().enumerate() {
            let (seed, fps) = res?;
            shard_seeds[s] = seed;
            fingerprints[s * shard_array_len..(s + 1) * shard_array_len].copy_from_slice(&fps);
        }
        Some(Self {
            shard_shift,
            shard_array_len,
            seg_len,
            seg_len_mask,
            seg_count_len,
            shard_seeds,
            fingerprints,
        })
    }

    #[inline(always)]
    pub(super) fn contains_hash(&self, h: u64) -> bool {
        let shard = if self.shard_shift == 64 {
            0
        } else {
            (h >> self.shard_shift) as usize
        };
        let mh = mix64(h.wrapping_add(self.shard_seeds[shard]));
        let (h0, h1, h2) = fuse_triple(mh, self.seg_count_len, self.seg_len, self.seg_len_mask);
        let base = shard * self.shard_array_len;
        let f = self.fingerprints[base + h0]
            .bit_xor(self.fingerprints[base + h1])
            .bit_xor(self.fingerprints[base + h2]);
        f == W::from_hash(mh)
    }

    /// Branchless-compacted batch scan over flat integer keys with hoisted fuse layout invariants
    /// and unchecked fingerprint loads (zero per-row bounds checks or `Vec::push` branches).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_i64_batch<T: Copy>(
        &self,
        vals: &[T],
        bm: Option<&ValidityBitmap>,
        sel_in: Option<&[u32]>,
        raw_len: usize,
        seed: u64,
        int_bounds: Option<(i64, i64)>,
        sel_out: &mut Vec<u32>,
        to_i64: impl Fn(T) -> i64 + Copy,
    ) {
        const OUT_CHUNK: usize = 64;
        let shard_shift = self.shard_shift;
        let shard_array_len = self.shard_array_len;
        let seg_len = self.seg_len;
        let seg_len_mask = self.seg_len_mask;
        let seg_count_len = self.seg_count_len;
        let seeds = self.shard_seeds.as_slice();
        let fps = self.fingerprints.as_slice();
        let num_shards = seeds.len();
        if shard_shift > 64 || seg_count_len == 0 {
            return;
        }
        let expected_shards = if shard_shift == 64 {
            1usize
        } else {
            let Some(s) = 1usize.checked_shl(64 - shard_shift) else {
                return;
            };
            s
        };
        if num_shards != expected_shards
            || !seg_len.is_power_of_two()
            || seg_len_mask != seg_len - 1
            || (seg_count_len & seg_len_mask) != 0
            || seg_len
                .checked_mul(2)
                .and_then(|two| seg_count_len.checked_add(two))
                != Some(shard_array_len)
            || num_shards.checked_mul(shard_array_len) != Some(fps.len())
        {
            return;
        }
        let bounds_u = match int_bounds {
            Some((lo, hi)) if lo > hi => return,
            Some((lo, hi)) => Some((lo as u64, (hi as u64).wrapping_sub(lo as u64))),
            None => None,
        };

        let mut out_buf = [0u32; OUT_CHUNK];
        let mut out_n = 0usize;

        macro_rules! probe_one {
            ($row:expr, $k:expr) => {{
                let h = hash_numeric_i64($k, seed);
                let shard = if shard_shift == 64 {
                    0
                } else {
                    (h >> shard_shift) as usize
                };
                // SAFETY: `shard < expected_shards == seeds.len()` checked up front.
                let s_seed = unsafe { *seeds.get_unchecked(shard) };
                let mh = mix64(h.wrapping_add(s_seed));
                let (h0, h1, h2) = fuse_triple(mh, seg_count_len, seg_len, seg_len_mask);
                let base = shard * shard_array_len;
                // SAFETY: `h0, h1, h2 < shard_array_len` and `num_shards * shard_array_len == fps.len()`.
                let f = unsafe {
                    (*fps.get_unchecked(base + h0))
                        .bit_xor(*fps.get_unchecked(base + h1))
                        .bit_xor(*fps.get_unchecked(base + h2))
                };
                out_buf[out_n] = $row;
                out_n += usize::from(f == W::from_hash(mh));
                if out_n == OUT_CHUNK {
                    sel_out.extend_from_slice(&out_buf);
                    out_n = 0;
                }
            }};
        }

        if sel_in.is_none() && bm.is_none() {
            if let Some((lo_u, span_u)) = bounds_u {
                for (r, &raw_k) in vals[..raw_len].iter().enumerate() {
                    let k = to_i64(raw_k);
                    if (k as u64).wrapping_sub(lo_u) <= span_u {
                        probe_one!(r as u32, k);
                    }
                }
            } else {
                for (r, &raw_k) in vals[..raw_len].iter().enumerate() {
                    probe_one!(r as u32, to_i64(raw_k));
                }
            }
        } else {
            macro_rules! check_row {
                ($r:expr, $raw_k:expr) => {{
                    if bm.is_none_or(|v| v.is_valid($r)) {
                        let k = to_i64($raw_k);
                        if bounds_u
                            .is_none_or(|(lo_u, span_u)| (k as u64).wrapping_sub(lo_u) <= span_u)
                        {
                            probe_one!($r as u32, k);
                        }
                    }
                }};
            }
            match sel_in {
                None => {
                    for (r, &raw_k) in vals[..raw_len].iter().enumerate() {
                        check_row!(r, raw_k);
                    }
                }
                Some(sel) => {
                    for &r_u32 in sel {
                        let r = r_u32 as usize;
                        check_row!(r, vals[r]);
                    }
                }
            }
        }
        if out_n > 0 {
            sel_out.extend_from_slice(&out_buf[..out_n]);
        }
    }

    #[inline]
    pub(super) fn byte_len(&self) -> usize {
        self.fingerprints.len() * core::mem::size_of::<W>() + self.shard_seeds.len() * 8
    }
}
