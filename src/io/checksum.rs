//! IEEE 802.3 CRC-32 checksum (`no_std`, `#![forbid(unsafe_code)]`).
//!
//! Uses `zlib-rs` hardware-accelerated CRC-32 on native targets when `io-gzip` is enabled, and
//! falls back to a pure-Rust slice-by-8 lookup table on WebAssembly, Miri, or builds without
//! `io-gzip`.

#![forbid(unsafe_code)]

#[cfg(any(not(feature = "io-gzip"), target_family = "wasm", miri, test))]
const CRC32_SLICE8: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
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
};

#[cfg(any(not(feature = "io-gzip"), target_family = "wasm", miri, test))]
fn crc32_update_sw(init: u32, data: &[u8]) -> u32 {
    let mut crc = !init;
    let mut chunks = data.chunks_exact(8);
    for ch in &mut chunks {
        let lo = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) ^ crc;
        let hi = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        crc = CRC32_SLICE8[7][(lo & 0xFF) as usize]
            ^ CRC32_SLICE8[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_SLICE8[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_SLICE8[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC32_SLICE8[3][(hi & 0xFF) as usize]
            ^ CRC32_SLICE8[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_SLICE8[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_SLICE8[0][((hi >> 24) & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = CRC32_SLICE8[0][((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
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
}
