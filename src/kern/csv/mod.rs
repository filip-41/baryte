//! SIMD-accelerated CSV/TSV structural scanning kernels.
//!
//! Stateless, zero-dependency 64-byte structural classification and high-speed quote-counting
//! primitives across `Arm64Neon`, `X86V2` (SSE4.2), `X86V3` (AVX2), `WasmSimd128`, and `Portable`.
//! Tail blocks shorter than 64 bytes are always stack-copied into `[u8; 64]` so loads never cross
//! `src.len()` (guard-page and Miri safe).

use crate::kern::{ClampedTier, IsaTier};

/// Bitmasks locating CSV structural bytes within one 64-byte block (bit `i` = byte `offset + i`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CsvBlockMasks {
    /// Positions equal to the configured quote byte (typically `b'"'`).
    pub quote: u64,
    /// Positions equal to the configured delimiter byte (for example `b','` or `b'\t'`).
    pub delim: u64,
    /// Positions equal to `b'\n'`.
    pub nl: u64,
}

/// Bitmasks locating delimiter and newline bytes within one 64-byte quote-free block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CsvQuoteFreeMasks {
    /// Positions equal to the configured delimiter byte (for example `b','` or `b'\t'`).
    pub delim: u64,
    /// Positions equal to `b'\n'`.
    pub nl: u64,
}

#[inline(always)]
fn scan_block_quote_free_64_portable(blk: &[u8; 64], delim: u8) -> CsvQuoteFreeMasks {
    let mut m = CsvQuoteFreeMasks::default();
    let mut i = 0usize;
    while i < 64 {
        let b = blk[i];
        let bit = 1u64 << i;
        if b == delim {
            m.delim |= bit;
        }
        if b == b'\n' {
            m.nl |= bit;
        }
        i += 1;
    }
    m
}

#[inline(always)]
fn scan_block_64_portable(blk: &[u8; 64], delim: u8, quote: u8) -> CsvBlockMasks {
    let mut m = CsvBlockMasks::default();
    let mut i = 0usize;
    while i < 64 {
        let b = blk[i];
        let bit = 1u64 << i;
        if b == quote {
            m.quote |= bit;
        }
        if b == delim {
            m.delim |= bit;
        }
        if b == b'\n' {
            m.nl |= bit;
        }
        i += 1;
    }
    m
}

#[inline]
fn count_quotes_portable(src: &[u8], quote: u8) -> u64 {
    let splat = u64::from_ne_bytes([quote; 8]);
    let mut count = 0u64;
    let (chunks, rem) = src.as_chunks::<8>();
    for &chunk in chunks {
        let w = u64::from_ne_bytes(chunk);
        let x = w ^ splat;
        // Lane-isolated zero-byte test: zero carry across lanes so adjacent matches never corrupt.
        let z =
            !(((x & 0x7F7F_7F7F_7F7F_7F7F) + 0x7F7F_7F7F_7F7F_7F7F) | x | 0x7F7F_7F7F_7F7F_7F7F);
        count += u64::from(z.count_ones());
    }
    for &b in rem {
        count += u64::from(b == quote);
    }
    count
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use super::{CsvBlockMasks, CsvQuoteFreeMasks};

    static BIT_MASK: [u8; 16] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80,
    ];

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn fold_eq4(v: [uint8x16_t; 4], needle: u8, bits: uint8x16_t) -> uint8x16_t {
        let vn = vdupq_n_u8(needle);
        let s0 = vpaddq_u8(
            vandq_u8(vceqq_u8(v[0], vn), bits),
            vandq_u8(vceqq_u8(v[1], vn), bits),
        );
        let s1 = vpaddq_u8(
            vandq_u8(vceqq_u8(v[2], vn), bits),
            vandq_u8(vceqq_u8(v[3], vn), bits),
        );
        vpaddq_u8(s0, s1)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn pack2(a: uint8x16_t, b: uint8x16_t) -> (u64, u64) {
        let ab = vreinterpretq_u64_u8(vpaddq_u8(a, b));
        (vgetq_lane_u64::<0>(ab), vgetq_lane_u64::<1>(ab))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn pack1(a: uint8x16_t) -> u64 {
        let aa = vreinterpretq_u64_u8(vpaddq_u8(a, a));
        vgetq_lane_u64::<0>(aa)
    }

    /// # Safety
    /// Caller guarantees NEON support and at least 64 readable bytes at `ptr`.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scan_block_64(ptr: *const u8, delim: u8, quote: u8) -> CsvBlockMasks {
        // SAFETY: Caller guarantees 64 readable bytes at `ptr`; `BIT_MASK` is a 16-byte static.
        unsafe {
            let v = [
                vld1q_u8(ptr),
                vld1q_u8(ptr.add(16)),
                vld1q_u8(ptr.add(32)),
                vld1q_u8(ptr.add(48)),
            ];
            let bits = vld1q_u8(BIT_MASK.as_ptr());
            let (quote_mask, delim_mask) =
                pack2(fold_eq4(v, quote, bits), fold_eq4(v, delim, bits));
            let nl_mask = pack1(fold_eq4(v, b'\n', bits));
            CsvBlockMasks {
                quote: quote_mask,
                delim: delim_mask,
                nl: nl_mask,
            }
        }
    }

    /// # Safety
    /// Caller guarantees NEON support and at least 64 readable bytes at `ptr`.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scan_block_quote_free_64(ptr: *const u8, delim: u8) -> CsvQuoteFreeMasks {
        // SAFETY: Caller guarantees 64 readable bytes at `ptr`; `BIT_MASK` is a 16-byte static.
        unsafe {
            let v = [
                vld1q_u8(ptr),
                vld1q_u8(ptr.add(16)),
                vld1q_u8(ptr.add(32)),
                vld1q_u8(ptr.add(48)),
            ];
            let bits = vld1q_u8(BIT_MASK.as_ptr());
            let (delim_mask, nl_mask) = pack2(fold_eq4(v, delim, bits), fold_eq4(v, b'\n', bits));
            CsvQuoteFreeMasks {
                delim: delim_mask,
                nl: nl_mask,
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn sum_u8x16(v: uint8x16_t) -> u64 {
        let s64 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(v)));
        vgetq_lane_u64::<0>(s64) + vgetq_lane_u64::<1>(s64)
    }

    /// # Safety
    /// Caller guarantees NEON support.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn count_quotes(src: &[u8], quote: u8) -> u64 {
        let vq = vdupq_n_u8(quote);
        let zero = vdupq_n_u8(0);
        let (len, ptr) = (src.len(), src.as_ptr());
        let (mut total, mut i) = (0u64, 0usize);

        // SAFETY: Every `vld1q_u8` is strictly bounds-checked against `len`.
        unsafe {
            while i + 64 <= len {
                let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
                // <= 255 steps of +0/+1 per lane never overflows u8.
                let mut steps = ((len - i) / 64).min(255);
                while steps > 0 {
                    a0 = vsubq_u8(a0, vceqq_u8(vld1q_u8(ptr.add(i)), vq));
                    a1 = vsubq_u8(a1, vceqq_u8(vld1q_u8(ptr.add(i + 16)), vq));
                    a2 = vsubq_u8(a2, vceqq_u8(vld1q_u8(ptr.add(i + 32)), vq));
                    a3 = vsubq_u8(a3, vceqq_u8(vld1q_u8(ptr.add(i + 48)), vq));
                    i += 64;
                    steps -= 1;
                }
                total += sum_u8x16(a0) + sum_u8x16(a1) + sum_u8x16(a2) + sum_u8x16(a3);
            }
            if i + 16 <= len {
                let mut a = zero;
                while i + 16 <= len {
                    a = vsubq_u8(a, vceqq_u8(vld1q_u8(ptr.add(i)), vq));
                    i += 16;
                }
                total += sum_u8x16(a);
            }
        }
        while i < len {
            total += u64::from(src[i] == quote);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::*;

    use super::{CsvBlockMasks, CsvQuoteFreeMasks};

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn pack_eq4_sse(v: [__m128i; 4], needle: u8) -> u64 {
        let vn = _mm_set1_epi8(needle as i8);
        let b0 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v[0], vn)) as u32) as u64;
        let b1 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v[1], vn)) as u32) as u64;
        let b2 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v[2], vn)) as u32) as u64;
        let b3 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v[3], vn)) as u32) as u64;
        b0 | (b1 << 16) | (b2 << 32) | (b3 << 48)
    }

    /// # Safety
    /// Caller guarantees SSE4.2 support and at least 64 readable bytes at `ptr`.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    pub(super) unsafe fn scan_block_64_sse(ptr: *const u8, delim: u8, quote: u8) -> CsvBlockMasks {
        // SAFETY: Caller guarantees 64 readable bytes at `ptr`.
        unsafe {
            let v = [
                _mm_loadu_si128(ptr.cast()),
                _mm_loadu_si128(ptr.add(16).cast()),
                _mm_loadu_si128(ptr.add(32).cast()),
                _mm_loadu_si128(ptr.add(48).cast()),
            ];
            CsvBlockMasks {
                quote: pack_eq4_sse(v, quote),
                delim: pack_eq4_sse(v, delim),
                nl: pack_eq4_sse(v, b'\n'),
            }
        }
    }

    /// # Safety
    /// Caller guarantees SSE4.2 support and at least 64 readable bytes at `ptr`.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    pub(super) unsafe fn scan_block_quote_free_64_sse(
        ptr: *const u8,
        delim: u8,
    ) -> CsvQuoteFreeMasks {
        // SAFETY: Caller guarantees 64 readable bytes at `ptr`.
        unsafe {
            let v = [
                _mm_loadu_si128(ptr.cast()),
                _mm_loadu_si128(ptr.add(16).cast()),
                _mm_loadu_si128(ptr.add(32).cast()),
                _mm_loadu_si128(ptr.add(48).cast()),
            ];
            CsvQuoteFreeMasks {
                delim: pack_eq4_sse(v, delim),
                nl: pack_eq4_sse(v, b'\n'),
            }
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn sad_sum_sse(v: __m128i, zero: __m128i) -> u64 {
        let s = _mm_sad_epu8(v, zero);
        (_mm_cvtsi128_si64(s) as u64) + (_mm_extract_epi64::<1>(s) as u64)
    }

    /// # Safety
    /// Caller guarantees SSE4.2 support.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    pub(super) unsafe fn count_quotes_sse(src: &[u8], quote: u8) -> u64 {
        let (vq, zero) = (_mm_set1_epi8(quote as i8), _mm_setzero_si128());
        let (len, ptr) = (src.len(), src.as_ptr());
        let (mut total, mut i) = (0u64, 0usize);

        // SAFETY: Every load is bounds-checked against `len`.
        unsafe {
            while i + 64 <= len {
                let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
                let mut steps = ((len - i) / 64).min(255);
                while steps > 0 {
                    a0 = _mm_sub_epi8(a0, _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i).cast()), vq));
                    a1 = _mm_sub_epi8(
                        a1,
                        _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i + 16).cast()), vq),
                    );
                    a2 = _mm_sub_epi8(
                        a2,
                        _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i + 32).cast()), vq),
                    );
                    a3 = _mm_sub_epi8(
                        a3,
                        _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i + 48).cast()), vq),
                    );
                    i += 64;
                    steps -= 1;
                }
                total += sad_sum_sse(a0, zero)
                    + sad_sum_sse(a1, zero)
                    + sad_sum_sse(a2, zero)
                    + sad_sum_sse(a3, zero);
            }
            if i + 16 <= len {
                let mut a = zero;
                while i + 16 <= len {
                    a = _mm_sub_epi8(a, _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i).cast()), vq));
                    i += 16;
                }
                total += sad_sum_sse(a, zero);
            }
        }
        while i < len {
            total += u64::from(src[i] == quote);
            i += 1;
        }
        total
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn pack_eq2_avx2(v0: __m256i, v1: __m256i, needle: u8) -> u64 {
        let vn = _mm256_set1_epi8(needle as i8);
        let lo = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, vn)) as u32) as u64;
        let hi = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, vn)) as u32) as u64;
        lo | (hi << 32)
    }

    /// # Safety
    /// Caller guarantees AVX2 support and at least 64 readable bytes at `ptr`.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    pub(super) unsafe fn scan_block_64_avx2(ptr: *const u8, delim: u8, quote: u8) -> CsvBlockMasks {
        // SAFETY: Caller guarantees 64 readable bytes at `ptr`.
        unsafe {
            let v0 = _mm256_loadu_si256(ptr.cast());
            let v1 = _mm256_loadu_si256(ptr.add(32).cast());
            CsvBlockMasks {
                quote: pack_eq2_avx2(v0, v1, quote),
                delim: pack_eq2_avx2(v0, v1, delim),
                nl: pack_eq2_avx2(v0, v1, b'\n'),
            }
        }
    }

    /// # Safety
    /// Caller guarantees AVX2 support and at least 64 readable bytes at `ptr`.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    pub(super) unsafe fn scan_block_quote_free_64_avx2(
        ptr: *const u8,
        delim: u8,
    ) -> CsvQuoteFreeMasks {
        // SAFETY: Caller guarantees 64 readable bytes at `ptr`.
        unsafe {
            let v0 = _mm256_loadu_si256(ptr.cast());
            let v1 = _mm256_loadu_si256(ptr.add(32).cast());
            CsvQuoteFreeMasks {
                delim: pack_eq2_avx2(v0, v1, delim),
                nl: pack_eq2_avx2(v0, v1, b'\n'),
            }
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn sad_sum_avx2(v: __m256i, zero: __m256i) -> u64 {
        let s = _mm256_sad_epu8(v, zero);
        let sum128 = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
        (_mm_cvtsi128_si64(sum128) as u64) + (_mm_extract_epi64::<1>(sum128) as u64)
    }

    /// # Safety
    /// Caller guarantees AVX2 support.
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    pub(super) unsafe fn count_quotes_avx2(src: &[u8], quote: u8) -> u64 {
        let (vq, zero) = (_mm256_set1_epi8(quote as i8), _mm256_setzero_si256());
        let (len, ptr) = (src.len(), src.as_ptr());
        let (mut total, mut i) = (0u64, 0usize);

        // SAFETY: Every load is bounds-checked against `len`.
        unsafe {
            while i + 128 <= len {
                let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
                let mut steps = ((len - i) / 128).min(255);
                while steps > 0 {
                    a0 = _mm256_sub_epi8(
                        a0,
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i).cast()), vq),
                    );
                    a1 = _mm256_sub_epi8(
                        a1,
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 32).cast()), vq),
                    );
                    a2 = _mm256_sub_epi8(
                        a2,
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 64).cast()), vq),
                    );
                    a3 = _mm256_sub_epi8(
                        a3,
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 96).cast()), vq),
                    );
                    i += 128;
                    steps -= 1;
                }
                total += sad_sum_avx2(a0, zero)
                    + sad_sum_avx2(a1, zero)
                    + sad_sum_avx2(a2, zero)
                    + sad_sum_avx2(a3, zero);
            }
            if i + 32 <= len {
                let mut a = zero;
                while i + 32 <= len {
                    a = _mm256_sub_epi8(
                        a,
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i).cast()), vq),
                    );
                    i += 32;
                }
                total += sad_sum_avx2(a, zero);
            }
        }
        while i < len {
            total += u64::from(src[i] == quote);
            i += 1;
        }
        total
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use core::arch::wasm32::*;

    use super::{CsvBlockMasks, CsvQuoteFreeMasks};

    #[inline(always)]
    fn pack_eq4_wasm(v: [v128; 4], needle: u8) -> u64 {
        let vn = u8x16_splat(needle);
        let b0 = u64::from(u8x16_bitmask(u8x16_eq(v[0], vn)));
        let b1 = u64::from(u8x16_bitmask(u8x16_eq(v[1], vn)));
        let b2 = u64::from(u8x16_bitmask(u8x16_eq(v[2], vn)));
        let b3 = u64::from(u8x16_bitmask(u8x16_eq(v[3], vn)));
        b0 | (b1 << 16) | (b2 << 32) | (b3 << 48)
    }

    /// # Safety
    /// Caller guarantees at least 64 readable bytes at `ptr`.
    #[inline]
    pub(super) unsafe fn scan_block_64(ptr: *const u8, delim: u8, quote: u8) -> CsvBlockMasks {
        // SAFETY: Caller guarantees 64 readable bytes at `ptr`.
        unsafe {
            let v = [
                v128_load(ptr.cast()),
                v128_load(ptr.add(16).cast()),
                v128_load(ptr.add(32).cast()),
                v128_load(ptr.add(48).cast()),
            ];
            CsvBlockMasks {
                quote: pack_eq4_wasm(v, quote),
                delim: pack_eq4_wasm(v, delim),
                nl: pack_eq4_wasm(v, b'\n'),
            }
        }
    }

    /// # Safety
    /// Caller guarantees at least 64 readable bytes at `ptr`.
    #[inline]
    pub(super) unsafe fn scan_block_quote_free_64(ptr: *const u8, delim: u8) -> CsvQuoteFreeMasks {
        // SAFETY: Caller guarantees 64 readable bytes at `ptr`.
        unsafe {
            let v = [
                v128_load(ptr.cast()),
                v128_load(ptr.add(16).cast()),
                v128_load(ptr.add(32).cast()),
                v128_load(ptr.add(48).cast()),
            ];
            CsvQuoteFreeMasks {
                delim: pack_eq4_wasm(v, delim),
                nl: pack_eq4_wasm(v, b'\n'),
            }
        }
    }

    #[inline(always)]
    fn sum_u8x16_wasm(v: v128) -> u64 {
        let s32 = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(v));
        u64::from(u32x4_extract_lane::<0>(s32))
            + u64::from(u32x4_extract_lane::<1>(s32))
            + u64::from(u32x4_extract_lane::<2>(s32))
            + u64::from(u32x4_extract_lane::<3>(s32))
    }

    #[inline]
    pub(super) fn count_quotes(src: &[u8], quote: u8) -> u64 {
        let (vq, zero) = (u8x16_splat(quote), u8x16_splat(0));
        let (len, ptr) = (src.len(), src.as_ptr());
        let (mut total, mut i) = (0u64, 0usize);

        // SAFETY: Every load is bounds-checked against `len`.
        unsafe {
            while i + 64 <= len {
                let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
                let mut steps = ((len - i) / 64).min(255);
                while steps > 0 {
                    a0 = u8x16_sub(a0, u8x16_eq(v128_load(ptr.add(i).cast()), vq));
                    a1 = u8x16_sub(a1, u8x16_eq(v128_load(ptr.add(i + 16).cast()), vq));
                    a2 = u8x16_sub(a2, u8x16_eq(v128_load(ptr.add(i + 32).cast()), vq));
                    a3 = u8x16_sub(a3, u8x16_eq(v128_load(ptr.add(i + 48).cast()), vq));
                    i += 64;
                    steps -= 1;
                }
                total += sum_u8x16_wasm(a0)
                    + sum_u8x16_wasm(a1)
                    + sum_u8x16_wasm(a2)
                    + sum_u8x16_wasm(a3);
            }
            if i + 16 <= len {
                let mut a = zero;
                while i + 16 <= len {
                    a = u8x16_sub(a, u8x16_eq(v128_load(ptr.add(i).cast()), vq));
                    i += 16;
                }
                total += sum_u8x16_wasm(a);
            }
        }
        while i < len {
            total += u64::from(src[i] == quote);
            i += 1;
        }
        total
    }
}

#[inline(always)]
unsafe fn scan_block_64_dispatched(
    ptr: *const u8,
    delim: u8,
    quote: u8,
    tier: IsaTier,
) -> CsvBlockMasks {
    #[cfg(target_arch = "aarch64")]
    if tier == IsaTier::Arm64Neon {
        // SAFETY: Caller clamped `tier` to supported and guarantees 64 readable bytes at `ptr`.
        return unsafe { neon::scan_block_64(ptr, delim, quote) };
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        IsaTier::X86V3 | IsaTier::X86V4 => {
            // SAFETY: Caller clamped `tier` to supported AVX2+ and guarantees 64 readable bytes.
            return unsafe { x86::scan_block_64_avx2(ptr, delim, quote) };
        }
        IsaTier::X86V2 => {
            // SAFETY: Caller clamped `tier` to supported SSE4.2 and guarantees 64 readable bytes.
            return unsafe { x86::scan_block_64_sse(ptr, delim, quote) };
        }
        _ => {}
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if tier == IsaTier::WasmSimd128 {
        // SAFETY: Compiled with `+simd128` and caller guarantees 64 readable bytes at `ptr`.
        return unsafe { wasm::scan_block_64(ptr, delim, quote) };
    }
    let _ = tier;
    // SAFETY: Caller guarantees 64 readable bytes at `ptr`.
    scan_block_64_portable(unsafe { &*ptr.cast::<[u8; 64]>() }, delim, quote)
}

/// Classifies up to 64 bytes of `src` starting at `offset` into CSV structural bitmasks using
/// a pre-clamped [`ClampedTier`], avoiding per-block runtime CPU feature detection.
///
/// Partial tails (`src.len() - offset < 64`) are stack-copied into `[u8; 64]` and masked to valid
/// bits, never reading past `src.len()`.
#[inline(always)]
#[must_use]
pub(crate) fn scan_csv_block_clamped(
    src: &[u8],
    offset: usize,
    delim: u8,
    quote: u8,
    tier: ClampedTier,
) -> CsvBlockMasks {
    if offset >= src.len() {
        return CsvBlockMasks::default();
    }
    let tier = tier.get();
    let rem = src.len() - offset;
    if rem >= 64 {
        // SAFETY: `offset + 64 <= src.len()` guarantees 64 readable bytes.
        unsafe { scan_block_64_dispatched(src.as_ptr().add(offset), delim, quote, tier) }
    } else {
        let mut buf = [0u8; 64];
        buf[..rem].copy_from_slice(&src[offset..]);
        // SAFETY: `buf` is a 64-byte stack array.
        let mut m = unsafe { scan_block_64_dispatched(buf.as_ptr(), delim, quote, tier) };
        let valid_mask = (1u64 << rem) - 1;
        m.quote &= valid_mask;
        m.delim &= valid_mask;
        m.nl &= valid_mask;
        m
    }
}

#[inline(always)]
unsafe fn scan_block_quote_free_64_dispatched(
    ptr: *const u8,
    delim: u8,
    tier: IsaTier,
) -> CsvQuoteFreeMasks {
    #[cfg(target_arch = "aarch64")]
    if tier == IsaTier::Arm64Neon {
        // SAFETY: Caller clamped `tier` to supported and guarantees 64 readable bytes at `ptr`.
        return unsafe { neon::scan_block_quote_free_64(ptr, delim) };
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        IsaTier::X86V3 | IsaTier::X86V4 => {
            // SAFETY: Caller clamped `tier` to supported AVX2+ and guarantees 64 readable bytes.
            return unsafe { x86::scan_block_quote_free_64_avx2(ptr, delim) };
        }
        IsaTier::X86V2 => {
            // SAFETY: Caller clamped `tier` to supported SSE4.2 and guarantees 64 readable bytes.
            return unsafe { x86::scan_block_quote_free_64_sse(ptr, delim) };
        }
        _ => {}
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if tier == IsaTier::WasmSimd128 {
        // SAFETY: Compiled with `+simd128` and caller guarantees 64 readable bytes at `ptr`.
        return unsafe { wasm::scan_block_quote_free_64(ptr, delim) };
    }
    let _ = tier;
    // SAFETY: Caller guarantees 64 readable bytes at `ptr`.
    scan_block_quote_free_64_portable(unsafe { &*ptr.cast::<[u8; 64]>() }, delim)
}

/// Classifies up to 64 quote-free bytes of `src` starting at `offset` into delimiter and newline
/// bitmasks using a pre-clamped [`ClampedTier`] (2-way SIMD, skipping quote classification).
#[inline(always)]
#[must_use]
pub(crate) fn scan_csv_block_quote_free_clamped(
    src: &[u8],
    offset: usize,
    delim: u8,
    tier: ClampedTier,
) -> CsvQuoteFreeMasks {
    if offset >= src.len() {
        return CsvQuoteFreeMasks::default();
    }
    let tier = tier.get();
    let rem = src.len() - offset;
    if rem >= 64 {
        // SAFETY: `offset + 64 <= src.len()` guarantees 64 readable bytes.
        unsafe { scan_block_quote_free_64_dispatched(src.as_ptr().add(offset), delim, tier) }
    } else {
        let mut buf = [0u8; 64];
        buf[..rem].copy_from_slice(&src[offset..]);
        // SAFETY: `buf` is a 64-byte stack array.
        let mut m = unsafe { scan_block_quote_free_64_dispatched(buf.as_ptr(), delim, tier) };
        let valid_mask = (1u64 << rem) - 1;
        m.delim &= valid_mask;
        m.nl &= valid_mask;
        m
    }
}

/// Classifies up to 64 bytes of `src` starting at `offset` into CSV structural bitmasks using
/// `tier` (clamped safely to the current CPU's capabilities).
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn scan_csv_block_with_tier(
    src: &[u8],
    offset: usize,
    delim: u8,
    quote: u8,
    tier: IsaTier,
) -> CsvBlockMasks {
    scan_csv_block_clamped(src, offset, delim, quote, ClampedTier::new(tier))
}

/// Counts total occurrences of `quote` in `src` using a tight SIMD accumulation loop on a
/// pre-clamped [`ClampedTier`].
#[inline]
#[must_use]
pub(crate) fn scan_csv_quote_parity_clamped(src: &[u8], quote: u8, tier: ClampedTier) -> u64 {
    let tier = tier.get();
    #[cfg(target_arch = "aarch64")]
    if tier == IsaTier::Arm64Neon {
        // SAFETY: `tier` was clamped to supported NEON.
        return unsafe { neon::count_quotes(src, quote) };
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        IsaTier::X86V3 | IsaTier::X86V4 => {
            // SAFETY: `tier` was clamped to supported AVX2+.
            return unsafe { x86::count_quotes_avx2(src, quote) };
        }
        IsaTier::X86V2 => {
            // SAFETY: `tier` was clamped to supported SSE4.2.
            return unsafe { x86::count_quotes_sse(src, quote) };
        }
        _ => {}
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if tier == IsaTier::WasmSimd128 {
        return wasm::count_quotes(src, quote);
    }
    let _ = tier;
    count_quotes_portable(src, quote)
}

/// Counts total occurrences of `quote` in `src` using a tight SIMD accumulation loop on `tier`.
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn scan_csv_quote_parity_with_tier(src: &[u8], quote: u8, tier: IsaTier) -> u64 {
    scan_csv_quote_parity_clamped(src, quote, ClampedTier::new(tier))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kern::prefix_xor_u64;
    use alloc::vec::Vec;

    #[test]
    fn prefix_xor_matches_bit_by_bit() {
        for &x in &[
            0u64,
            1,
            u64::MAX,
            0x8000_0000_0000_0000,
            0x0010_0001_0000_0005,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0123_4567_89AB_CDEF,
        ] {
            let mut expected = 0u64;
            let mut parity = 0u64;
            for bit in 0..64 {
                parity ^= (x >> bit) & 1;
                expected |= parity << bit;
            }
            assert_eq!(
                prefix_xor_u64(x),
                expected,
                "prefix_xor mismatch for {x:#x}"
            );
        }
    }

    #[test]
    fn scan_csv_block_differential_all_tiers_and_lengths() {
        let supported: Vec<IsaTier> = IsaTier::ALL
            .into_iter()
            .filter(|t| t.is_supported())
            .collect();

        let mut buf = Vec::with_capacity(140);
        for i in 0..140usize {
            let b = match i % 11 {
                0 => b'"',
                1 => b',',
                2 => b'\n',
                3 => b'\r',
                4 => b'\t',
                5 => 0x00,
                6 => b'"' ^ 1,
                7 => 0xFF,
                _ => b'a' + (i % 26) as u8,
            };
            buf.push(b);
        }

        for len in 0..=130usize {
            let slice = &buf[..len];
            for &(delim, quote) in &[(b',', b'"'), (b'\t', b'"'), (0u8, b'\'')] {
                for off in [0usize, 1, 15, 31, 63, 64, len.saturating_sub(1), len] {
                    let want =
                        scan_csv_block_with_tier(slice, off, delim, quote, IsaTier::Portable);
                    for &tier in &supported {
                        let got = scan_csv_block_with_tier(slice, off, delim, quote, tier);
                        assert_eq!(
                            got, want,
                            "block mismatch tier={tier:?} len={len} off={off} delim={delim} quote={quote}"
                        );
                        let got_qf = scan_csv_block_quote_free_clamped(
                            slice,
                            off,
                            delim,
                            ClampedTier::new(tier),
                        );
                        assert_eq!(
                            (got_qf.delim, got_qf.nl),
                            (want.delim, want.nl),
                            "quote-free mismatch tier={tier:?} len={len} off={off} delim={delim}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scan_csv_quote_parity_differential_all_tiers_and_lengths() {
        let supported: Vec<IsaTier> = IsaTier::ALL
            .into_iter()
            .filter(|t| t.is_supported())
            .collect();

        let lengths: Vec<usize> = if cfg!(miri) {
            let mut l: Vec<usize> = (0..=260).collect();
            l.extend_from_slice(&[511, 512, 513, 1024]);
            l
        } else {
            let mut l: Vec<usize> = (0..=130).collect();
            l.extend_from_slice(&[255, 256, 257, 1024, 16_319, 16_320, 16_321, 33_000]);
            l
        };

        let max_len = *lengths.last().unwrap();
        let mut buf = Vec::with_capacity(max_len);
        for i in 0..max_len {
            let b = match i % 7 {
                0 => b'"',
                1 => b'"' ^ 1,
                2 => b',',
                3 => b'\n',
                _ => b'x',
            };
            buf.push(b);
        }

        for &len in &lengths {
            let slice = &buf[..len];
            let scalar_exact = slice.iter().filter(|&&b| b == b'"').count() as u64;
            for &tier in &supported {
                assert_eq!(
                    scan_csv_quote_parity_with_tier(slice, b'"', tier),
                    scalar_exact,
                    "quote count mismatch tier={tier:?} len={len}"
                );
            }
        }

        let all_quotes_len = if cfg!(miri) { 1024 } else { 35_000 };
        let all_quotes = alloc::vec![b'"'; all_quotes_len];
        for &tier in &supported {
            assert_eq!(
                scan_csv_quote_parity_with_tier(&all_quotes, b'"', tier),
                all_quotes_len as u64,
                "all-quote overflow on tier={tier:?}"
            );
        }
    }
}
