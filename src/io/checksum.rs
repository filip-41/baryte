//! IEEE 802.3 CRC-32, Castagnoli CRC-32C, xxHash32, xxHash64, and FIPS 180-4 SHA-256 checksums
//! (`no_std`, `#![forbid(unsafe_code)]`).
//!
//! IEEE CRC-32 uses `zlib-rs` hardware acceleration on native targets when `io-gzip` is enabled
//! and falls back to a pure-Rust slicing-by-8 lookup table on WebAssembly, Miri, or builds
//! without `io-gzip`. Castagnoli CRC-32C uses the aarch64 `crc` / x86-64 SSE4.2 instructions when
//! the CPU has them and otherwise a pure-Rust slicing-by-8 lookup table (`0x82F63B78` reflected
//! polynomial), and exposes RocksDB-style [`mask_crc32c`] / [`unmask_crc32c`] helpers.
//! [`Xxh32`] / [`xxh32`] / [`xxh32_seed0`] implement streaming and one-shot xxHash32 for LZ4
//! frame headers, block checksums, and content checksums; [`xxh64`] / [`xxh64_seed0`] implement
//! one-shot xxHash64 for Apache Parquet and `.sty` SBBF hashing and schema fingerprinting.

#![forbid(unsafe_code)]

/// Reflected IEEE 802.3 CRC-32 polynomial.
#[cfg(any(not(feature = "io-gzip"), target_family = "wasm", miri, test))]
const IEEE_POLY: u32 = 0xEDB8_8320;

/// Reflected Castagnoli CRC-32C (iSCSI / RFC 3720) polynomial.
const CASTAGNOLI_POLY: u32 = 0x82F6_3B78;

/// RocksDB / LevelDB / Snappy CRC-32C masking additive constant.
const CRC32C_MASK_DELTA: u32 = 0xA282_EAD8;

const fn make_slice8_table(poly: u32) -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = (c >> 1) ^ (poly & (c & 1).wrapping_neg());
            j += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1usize;
    while k < 8 {
        let mut i = 0usize;
        while i < 256 {
            let c = t[k - 1][i];
            t[k][i] = t[0][(c & 0xFF) as usize] ^ (c >> 8);
            i += 1;
        }
        k += 1;
    }
    t
}

#[cfg(any(not(feature = "io-gzip"), target_family = "wasm", miri, test))]
const CRC32_SLICE8: [[u32; 256]; 8] = make_slice8_table(IEEE_POLY);

const CRC32C_SLICE8: [[u32; 256]; 8] = make_slice8_table(CASTAGNOLI_POLY);

fn crc32_slice8_update(table: &[[u32; 256]; 8], init: u32, data: &[u8]) -> u32 {
    let mut crc = !init;
    let (chunks, rem) = data.as_chunks::<8>();
    for ch in chunks {
        let lo = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) ^ crc;
        let hi = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        crc = table[7][(lo & 0xFF) as usize]
            ^ table[6][((lo >> 8) & 0xFF) as usize]
            ^ table[5][((lo >> 16) & 0xFF) as usize]
            ^ table[4][((lo >> 24) & 0xFF) as usize]
            ^ table[3][(hi & 0xFF) as usize]
            ^ table[2][((hi >> 8) & 0xFF) as usize]
            ^ table[1][((hi >> 16) & 0xFF) as usize]
            ^ table[0][((hi >> 24) & 0xFF) as usize];
    }
    for &b in rem {
        crc = table[0][((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(any(not(feature = "io-gzip"), target_family = "wasm", miri, test))]
#[inline]
fn crc32_update_sw(init: u32, data: &[u8]) -> u32 {
    crc32_slice8_update(&CRC32_SLICE8, init, data)
}

/// Incremental IEEE 802.3 CRC-32 hasher.
#[derive(Debug, Clone, Copy, Default)]
pub struct Crc32(u32);

impl Crc32 {
    /// Creates a new zero-initialized [`Crc32`] hasher.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(0)
    }

    /// Feeds `data` into the running CRC-32 state.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        #[cfg(all(feature = "io-gzip", not(target_family = "wasm"), not(miri)))]
        {
            self.0 = zlib_rs::crc32::crc32(self.0, data);
        }
        #[cfg(any(not(feature = "io-gzip"), target_family = "wasm", miri))]
        {
            self.0 = crc32_update_sw(self.0, data);
        }
    }

    /// Returns the finalized IEEE 802.3 CRC-32 checksum.
    #[inline]
    #[must_use]
    pub const fn finalize(self) -> u32 {
        self.0
    }
}

/// Computes the IEEE 802.3 CRC-32 checksum of `data`.
#[inline]
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut h = Crc32::new();
    h.update(data);
    h.finalize()
}

/// Incremental Castagnoli CRC-32C (RFC 3720 / iSCSI) hasher.
#[derive(Debug, Clone, Copy, Default)]
pub struct Crc32c(u32);

impl Crc32c {
    /// Creates a new zero-initialized [`Crc32c`] hasher.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self(0)
    }

    /// Feeds `data` into the running CRC-32C state.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.0 = crate::kern::crc32c::update(self.0, data)
            .unwrap_or_else(|| crc32_slice8_update(&CRC32C_SLICE8, self.0, data));
    }

    /// Returns the finalized Castagnoli CRC-32C checksum.
    #[inline]
    #[must_use]
    pub const fn finalize(self) -> u32 {
        self.0
    }
}

/// Computes the Castagnoli CRC-32C (RFC 3720) checksum of `bytes`.
#[inline]
#[must_use]
pub fn crc32c(bytes: &[u8]) -> u32 {
    let mut h = Crc32c::new();
    h.update(bytes);
    h.finalize()
}

/// Masks a Castagnoli CRC-32C checksum using the RocksDB / LevelDB / Snappy framing formula so
/// nested checksummed frames cannot accidentally cancel out.
#[inline]
#[must_use]
pub const fn mask_crc32c(crc: u32) -> u32 {
    crc.rotate_right(15).wrapping_add(CRC32C_MASK_DELTA)
}

/// Reverses [`mask_crc32c`] to recover the raw Castagnoli CRC-32C checksum.
#[inline]
#[must_use]
pub const fn unmask_crc32c(masked: u32) -> u32 {
    masked.wrapping_sub(CRC32C_MASK_DELTA).rotate_left(15)
}

/// Computes the RocksDB-masked Castagnoli CRC-32C checksum of `data`.
#[inline]
#[must_use]
pub fn compute_masked_crc(data: &[u8]) -> u32 {
    mask_crc32c(crc32c(data))
}

/// Returns `true` iff `data`'s Castagnoli CRC-32C matches the masked checksum `expected`.
#[inline]
#[must_use]
pub fn verify_masked_crc(data: &[u8], expected: u32) -> bool {
    let raw = crc32c(data);
    raw == unmask_crc32c(expected) && mask_crc32c(raw) == expected
}

const XXH32_P1: u32 = 2_654_435_761;
const XXH32_P2: u32 = 2_246_822_519;
const XXH32_P3: u32 = 3_266_489_917;
const XXH32_P4: u32 = 668_265_263;
const XXH32_P5: u32 = 374_761_393;

#[inline(always)]
const fn xxh32_round(acc: u32, lane: u32) -> u32 {
    acc.wrapping_add(lane.wrapping_mul(XXH32_P2))
        .rotate_left(13)
        .wrapping_mul(XXH32_P1)
}

/// Incremental streaming xxHash32 hasher (`no_std`, zero `unsafe`).
#[derive(Debug, Clone, Copy)]
pub struct Xxh32 {
    seed: u32,
    total_len: u32,
    large: bool,
    v: [u32; 4],
    buf: [u8; 16],
    buf_len: usize,
}

impl Default for Xxh32 {
    #[inline]
    fn default() -> Self {
        Self::new(0)
    }
}

impl Xxh32 {
    /// Creates a new [`Xxh32`] hasher initialized with `seed`.
    #[inline]
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self {
            seed,
            total_len: 0,
            large: false,
            v: [
                seed.wrapping_add(XXH32_P1).wrapping_add(XXH32_P2),
                seed.wrapping_add(XXH32_P2),
                seed,
                seed.wrapping_sub(XXH32_P1),
            ],
            buf: [0u8; 16],
            buf_len: 0,
        }
    }

    #[inline(always)]
    fn absorb_stripe(&mut self, stripe: &[u8; 16]) {
        let (lanes, _) = stripe.as_chunks::<4>();
        for (a, lane) in self.v.iter_mut().zip(lanes) {
            *a = xxh32_round(*a, u32::from_le_bytes(*lane));
        }
    }

    /// Feeds `data` into the running xxHash32 state.
    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total_len = self.total_len.wrapping_add(data.len() as u32);
        if self.buf_len + data.len() < 16 {
            self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
            self.buf_len += data.len();
            return;
        }
        self.large = true;
        if self.buf_len > 0 {
            let need = 16 - self.buf_len;
            self.buf[self.buf_len..16].copy_from_slice(&data[..need]);
            let stripe = self.buf;
            self.absorb_stripe(&stripe);
            self.buf_len = 0;
            data = &data[need..];
        }
        let (stripes, rem) = data.as_chunks::<16>();
        for stripe in stripes {
            self.absorb_stripe(stripe);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    /// Finalizes and returns the 32-bit xxHash32 digest.
    #[must_use]
    pub fn finalize(self) -> u32 {
        let mut h = if self.large {
            self.v[0]
                .rotate_left(1)
                .wrapping_add(self.v[1].rotate_left(7))
                .wrapping_add(self.v[2].rotate_left(12))
                .wrapping_add(self.v[3].rotate_left(18))
        } else {
            self.seed.wrapping_add(XXH32_P5)
        };
        h = h.wrapping_add(self.total_len);
        let tail = &self.buf[..self.buf_len];
        let (words, rem) = tail.as_chunks::<4>();
        for w in words {
            h = h
                .wrapping_add(u32::from_le_bytes(*w).wrapping_mul(XXH32_P3))
                .rotate_left(17)
                .wrapping_mul(XXH32_P4);
        }
        for &b in rem {
            h = h
                .wrapping_add(u32::from(b).wrapping_mul(XXH32_P5))
                .rotate_left(11)
                .wrapping_mul(XXH32_P1);
        }
        h = (h ^ (h >> 15)).wrapping_mul(XXH32_P2);
        h = (h ^ (h >> 13)).wrapping_mul(XXH32_P3);
        h ^ (h >> 16)
    }
}

/// Computes the 32-bit xxHash32 digest of `data` with `seed`.
#[inline]
#[must_use]
pub fn xxh32(data: &[u8], seed: u32) -> u32 {
    let mut h = Xxh32::new(seed);
    h.update(data);
    h.finalize()
}

/// Computes the 32-bit xxHash32 digest of `data` with `seed = 0` (LZ4 frame standard).
#[inline]
#[must_use]
pub fn xxh32_seed0(data: &[u8]) -> u32 {
    xxh32(data, 0)
}

const XXH64_P1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH64_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH64_P3: u64 = 0x1656_67B1_9E37_79F9;
const XXH64_P4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH64_P5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline(always)]
const fn xxh64_round(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(lane.wrapping_mul(XXH64_P2))
        .rotate_left(31)
        .wrapping_mul(XXH64_P1)
}

#[inline(always)]
const fn xxh64_merge_round(acc: u64, val: u64) -> u64 {
    (acc ^ xxh64_round(0, val))
        .wrapping_mul(XXH64_P1)
        .wrapping_add(XXH64_P4)
}

#[inline(always)]
fn xxh64_finish(mut h: u64, rem: &[u8]) -> u64 {
    let (u64s, rem) = rem.as_chunks::<8>();
    for &c in u64s {
        h ^= xxh64_round(0, u64::from_le_bytes(c));
        h = h
            .rotate_left(27)
            .wrapping_mul(XXH64_P1)
            .wrapping_add(XXH64_P4);
    }
    let (u32s, rem) = rem.as_chunks::<4>();
    for &c in u32s {
        h ^= u64::from(u32::from_le_bytes(c)).wrapping_mul(XXH64_P1);
        h = h
            .rotate_left(23)
            .wrapping_mul(XXH64_P2)
            .wrapping_add(XXH64_P3);
    }
    for &b in rem {
        h ^= u64::from(b).wrapping_mul(XXH64_P5);
        h = h.rotate_left(11).wrapping_mul(XXH64_P1);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(XXH64_P2);
    h ^= h >> 29;
    h = h.wrapping_mul(XXH64_P3);
    h ^ (h >> 32)
}

#[cold]
fn xxh64_long(data: &[u8], seed: u64) -> u64 {
    let (stripes, rem) = data.as_chunks::<32>();
    let mut v1 = seed.wrapping_add(XXH64_P1).wrapping_add(XXH64_P2);
    let mut v2 = seed.wrapping_add(XXH64_P2);
    let mut v3 = seed;
    let mut v4 = seed.wrapping_sub(XXH64_P1);
    for stripe in stripes {
        let (lanes, _) = stripe.as_chunks::<8>();
        v1 = xxh64_round(v1, u64::from_le_bytes(lanes[0]));
        v2 = xxh64_round(v2, u64::from_le_bytes(lanes[1]));
        v3 = xxh64_round(v3, u64::from_le_bytes(lanes[2]));
        v4 = xxh64_round(v4, u64::from_le_bytes(lanes[3]));
    }
    let acc = v1
        .rotate_left(1)
        .wrapping_add(v2.rotate_left(7))
        .wrapping_add(v3.rotate_left(12))
        .wrapping_add(v4.rotate_left(18));
    let h = xxh64_merge_round(
        xxh64_merge_round(xxh64_merge_round(xxh64_merge_round(acc, v1), v2), v3),
        v4,
    )
    .wrapping_add(data.len() as u64);
    xxh64_finish(h, rem)
}

/// Computes the 64-bit xxHash64 digest of `data` with `seed` (pure safe `no_std` Rust).
#[inline(always)]
#[must_use]
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    if data.len() >= 32 {
        return xxh64_long(data, seed);
    }
    xxh64_finish(
        seed.wrapping_add(XXH64_P5).wrapping_add(data.len() as u64),
        data,
    )
}

/// Computes the 64-bit xxHash64 digest of `data` with `seed = 0` (Parquet / `.sty` standard).
#[inline(always)]
#[must_use]
pub fn xxh64_seed0(data: &[u8]) -> u64 {
    xxh64(data, 0)
}

#[rustfmt::skip]
const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// Incremental FIPS 180-4 SHA-256 hasher (`no_std`, zero `unsafe`).
#[derive(Debug, Clone, Copy)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Default for Sha256 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Creates a new [`Sha256`] hasher initialized to the FIPS 180-4 IV.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        #[rustfmt::skip]
        let h = [
            0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
            0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
        ];
        Self {
            h,
            buf: [0; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    /// Feeds `data` into the running SHA-256 state.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self
            .total_bits
            .wrapping_add((data.len() as u64).wrapping_mul(8));
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        let (chunks, rem) = data.as_chunks::<64>();
        for blk in chunks {
            self.compress(blk);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    /// Finalizes and returns the 32-byte FIPS 180-4 SHA-256 digest.
    #[must_use]
    pub fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = [0u8; 32];
        for (i, &w) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w[..16].iter_mut().zip(block.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = self.h;
        for i in 0..64 {
            let t1 = hh
                .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ ((!e) & g))
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (slot, delta) in self.h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
}

/// Computes the FIPS 180-4 SHA-256 digest of `data` in pure safe `no_std` Rust.
#[inline]
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn crc32_standard_vectors_and_incremental_parity() {
        assert_eq!(crc32_ieee(b""), 0);
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_update_sw(0, b"123456789"), 0xCBF4_3926);

        let data: [u8; 73] = core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        let whole = crc32_ieee(&data);
        assert_eq!(crc32_update_sw(0, &data), whole);
        for split in [0, 1, 7, 8, 9, 15, 31, 64, 73] {
            let mut inc = Crc32::new();
            inc.update(&data[..split]);
            inc.update(&data[split..]);
            assert_eq!(inc.finalize(), whole);
            let sw = crc32_update_sw(crc32_update_sw(0, &data[..split]), &data[split..]);
            assert_eq!(sw, whole);
        }
    }

    #[test]
    fn crc32c_rfc3720_vectors_incremental_and_mask_roundtrip() {
        assert_eq!(crc32c(b""), 0);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        // RFC 3720 Appendix B.4 test vectors (32 bytes of 0x00, 0xFF, 0..32, 31..=0).
        assert_eq!(crc32c(&[0x00u8; 32]), 0x8A91_36AA);
        assert_eq!(crc32c(&[0xFFu8; 32]), 0x62A8_AB43);
        let inc_seq: [u8; 32] = core::array::from_fn(|i| i as u8);
        assert_eq!(crc32c(&inc_seq), 0x46DD_794E);
        let dec_seq: [u8; 32] = core::array::from_fn(|i| (31 - i) as u8);
        assert_eq!(crc32c(&dec_seq), 0x113F_DB5C);

        let data: [u8; 73] = core::array::from_fn(|i| (i as u8).wrapping_mul(53).wrapping_add(7));
        let whole = crc32c(&data);
        for split in [0, 1, 7, 8, 9, 15, 31, 64, 73] {
            let mut h = Crc32c::new();
            h.update(&data[..split]);
            h.update(&data[split..]);
            assert_eq!(h.finalize(), whole);
        }

        for v in [0u32, 1, 0xE306_9283, 0xA282_EAD8, 0x7FFF_FFFF, u32::MAX] {
            let masked = mask_crc32c(v);
            assert_ne!(masked, v);
            assert_eq!(unmask_crc32c(masked), v);
        }
    }

    #[test]
    fn crc32c_hardware_matches_slice8_across_round_boundaries() {
        let data: Vec<u8> = (0..3 * 8192 * 2 + 3 * 256 + 77)
            .map(|i: u32| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        for len in [
            0,
            1,
            7,
            8,
            767,
            768,
            769,
            16_320,
            24_575,
            24_576,
            24_577,
            data.len(),
        ] {
            for init in [0u32, 0xDEAD_BEEF] {
                let sw = crc32_slice8_update(&CRC32C_SLICE8, init, &data[..len]);
                let hw = crate::kern::crc32c::update(init, &data[..len]).unwrap_or(sw);
                assert_eq!(hw, sw, "len={len} init={init:#x}");
            }
        }
    }

    #[test]
    fn xxh32_standard_vectors_and_streaming_parity() {
        // Official xxHash32 reference vectors (seed = 0).
        assert_eq!(xxh32_seed0(b""), 0x02CC_5D05);
        assert_eq!(xxh32_seed0(b"a"), 0x550D_7456);
        assert_eq!(xxh32_seed0(b"abc"), 0x32D1_53FF);
        assert_eq!(xxh32_seed0(b"123456789"), 0x937B_AD67);
        assert_eq!(xxh32(b"", 0x9E37_79B1), 0x36B7_8AE7);

        let data: [u8; 73] = core::array::from_fn(|i| (i as u8).wrapping_mul(41).wrapping_add(3));
        let whole = xxh32_seed0(&data);
        for split in [0, 1, 3, 4, 15, 16, 17, 31, 32, 48, 72, 73] {
            let mut inc = Xxh32::new(0);
            inc.update(&data[..split]);
            inc.update(&data[split..]);
            assert_eq!(inc.finalize(), whole, "split={split}");
        }
        // Byte-at-a-time streaming matches one-shot.
        let mut by1 = Xxh32::new(0);
        for &b in &data {
            by1.update(core::slice::from_ref(&b));
        }
        assert_eq!(by1.finalize(), whole);
    }

    #[test]
    fn xxh64_standard_vectors() {
        assert_eq!(xxh64_seed0(b""), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64_seed0(b"a"), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(xxh64_seed0(b"abc"), 0x44BC_2CF5_AD77_0999);
        assert_eq!(xxh64_seed0(b"hello world"), 0x45AB_6734_B21E_6968);
        let long = b"0123456789abcdef0123456789abcdef0123456789";
        assert_eq!(xxh64_seed0(long), 0xA761_90C3_ACF0_8A1C);
        let buf: [u8; 64] = core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(13));
        for len in 0..=buf.len() {
            assert_eq!(xxh64_seed0(&buf[..len]), xxh64(&buf[..len], 0));
        }
    }

    #[test]
    fn sha256_standard_vectors_and_streaming() {
        #[rustfmt::skip]
        assert_eq!(sha256(b""), [
            0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
            0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
        ]);
        #[rustfmt::skip]
        assert_eq!(sha256(b"abc"), [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
            0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
        ]);
        let data: [u8; 131] = core::array::from_fn(|i| (i as u8).wrapping_mul(29).wrapping_add(7));
        let whole = sha256(&data);
        for split in [0, 1, 55, 56, 63, 64, 65, 128, 131] {
            let mut h = Sha256::new();
            h.update(&data[..split]);
            h.update(&data[split..]);
            assert_eq!(h.finalize(), whole, "split={split}");
        }
    }
}
