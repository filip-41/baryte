//! Hardware CRC-32C (Castagnoli) over the aarch64 `crc` and x86-64 SSE4.2 `crc32` instructions.
//!
//! Long inputs run three interleaved streams (the instruction has a 3-cycle latency and 1-cycle
//! throughput) joined by table-driven zero-shift operators, after Mark Adler's `crc32c_hw`.

#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), not(miri)))]
mod hw {
    /// Reflected Castagnoli polynomial.
    const POLY: u32 = 0x82F6_3B78;
    /// Per-stream block lengths of the long and short three-way rounds.
    const LONG: usize = 8192;
    const SHORT: usize = 256;

    /// Product of two reflected polynomials modulo [`POLY`] (bit 31 is `x^0`).
    const fn mult_mod_p(a: u32, mut b: u32) -> u32 {
        let (mut m, mut p) = (1u32 << 31, 0u32);
        while m != 0 {
            if a & m != 0 {
                p ^= b;
            }
            m >>= 1;
            b = if b & 1 != 0 { (b >> 1) ^ POLY } else { b >> 1 };
        }
        p
    }

    /// Operator appending `len` zero bytes to a raw (uninverted) CRC register, one table per byte.
    const fn zero_shift_table(len: usize) -> [[u32; 256]; 4] {
        let (mut op, mut base, mut n) = (1u32 << 31, 1u32 << 23, len);
        while n != 0 {
            if n & 1 != 0 {
                op = mult_mod_p(op, base);
            }
            base = mult_mod_p(base, base);
            n >>= 1;
        }
        let mut t = [[0u32; 256]; 4];
        let mut i = 0;
        while i < 4 {
            let mut b = 0;
            while b < 256 {
                t[i][b] = mult_mod_p(op, (b as u32) << (8 * i));
                b += 1;
            }
            i += 1;
        }
        t
    }

    static LONG_SHIFT: [[u32; 256]; 4] = zero_shift_table(LONG);
    static SHORT_SHIFT: [[u32; 256]; 4] = zero_shift_table(SHORT);

    #[inline(always)]
    fn shift(t: &[[u32; 256]; 4], c: u32) -> u32 {
        t[0][(c & 0xFF) as usize]
            ^ t[1][((c >> 8) & 0xFF) as usize]
            ^ t[2][((c >> 16) & 0xFF) as usize]
            ^ t[3][(c >> 24) as usize]
    }

    /// Runs the three-way rounds, then the single-stream tail, over a raw register.
    #[inline(always)]
    fn update_raw(
        mut c0: u32,
        mut data: &[u8],
        w64: impl Fn(u32, u64) -> u32,
        w8: impl Fn(u32, u8) -> u32,
    ) -> u32 {
        for (blk, t) in [(LONG, &LONG_SHIFT), (SHORT, &SHORT_SHIFT)] {
            while data.len() >= 3 * blk {
                let (a, rest) = data.split_at(blk);
                let (b, rest) = rest.split_at(blk);
                let (c, rest) = rest.split_at(blk);
                let (mut c1, mut c2) = (0u32, 0u32);
                let (a, b, c) = (
                    a.as_chunks::<8>().0,
                    b.as_chunks::<8>().0,
                    c.as_chunks::<8>().0,
                );
                for i in 0..blk / 8 {
                    c0 = w64(c0, u64::from_le_bytes(a[i]));
                    c1 = w64(c1, u64::from_le_bytes(b[i]));
                    c2 = w64(c2, u64::from_le_bytes(c[i]));
                }
                c0 = shift(t, shift(t, c0) ^ c1) ^ c2;
                data = rest;
            }
        }
        let (words, tail) = data.as_chunks::<8>();
        for w in words {
            c0 = w64(c0, u64::from_le_bytes(*w));
        }
        tail.iter().fold(c0, |c, &b| w8(c, b))
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "crc")]
    pub(super) fn update_arm(crc: u32, data: &[u8]) -> u32 {
        use core::arch::aarch64::{__crc32cb, __crc32cd};
        !update_raw(!crc, data, |c, w| __crc32cd(c, w), |c, b| __crc32cb(c, b))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.2")]
    pub(super) fn update_x86(crc: u32, data: &[u8]) -> u32 {
        use core::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
        // The instruction zero-extends its 32-bit state into a 64-bit register.
        !update_raw(
            !crc,
            data,
            |c, w| _mm_crc32_u64(u64::from(c), w) as u32,
            |c, b| _mm_crc32_u8(c, b),
        )
    }
}

/// Continues finalized CRC-32C `crc` over `data` in hardware, or `None` when this CPU lacks it.
#[inline]
pub(crate) fn update(crc: u32, data: &[u8]) -> Option<u32> {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        #[cfg(feature = "std")]
        let has = std::arch::is_aarch64_feature_detected!("crc");
        #[cfg(not(feature = "std"))]
        let has = cfg!(target_feature = "crc");
        if has {
            // SAFETY: the `crc` feature was detected on this CPU (or enabled for the build).
            return Some(unsafe { hw::update_arm(crc, data) });
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        #[cfg(feature = "std")]
        let has = std::arch::is_x86_feature_detected!("sse4.2");
        #[cfg(not(feature = "std"))]
        let has = cfg!(target_feature = "sse4.2");
        if has {
            // SAFETY: SSE4.2 was detected on this CPU (or enabled for the build).
            return Some(unsafe { hw::update_x86(crc, data) });
        }
    }
    let _ = (crc, data);
    None
}
