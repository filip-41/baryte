//! IEEE 802.3 CRC-32 and Castagnoli CRC-32C checksums (`no_std`, `#![forbid(unsafe_code)]`).
//!
//! IEEE CRC-32 uses `zlib-rs` hardware acceleration on native targets when `io-gzip` is enabled
//! and falls back to a pure-Rust slicing-by-8 lookup table on WebAssembly, Miri, or builds
//! without `io-gzip`. Castagnoli CRC-32C uses a pure-Rust slicing-by-8 lookup table (`0x82F63B78`
//! reflected polynomial) and exposes RocksDB-style [`mask_crc32c`] / [`unmask_crc32c`] helpers.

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
        self.0 = crc32_slice8_update(&CRC32C_SLICE8, self.0, data);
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
