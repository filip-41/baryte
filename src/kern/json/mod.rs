//! Stateless SIMD leaf kernels for strict RFC 8259 JSON scanning and NDJSON/RFC 7464 framing.
//!
//! Layer 1 (`kern`): zero internal dependencies. Every SIMD kernel has a portable scalar/SWAR
//! reference so Miri, Wasm, and multi-tier differential tests verify every supported ISA tier.

#[cfg(target_arch = "aarch64")]
mod neon;
mod par_scan;
mod portable;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(target_arch = "x86_64")]
mod x86;

use core::mem::MaybeUninit;

use crate::kern::IsaTier;

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Arm64Neon;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", not(all(target_feature = "aes", not(miri))))
))]
use par_scan::prefix_xor_portable;
use par_scan::scan_parallel_chunk_portable;
pub(crate) use par_scan::{BlockMasks, ChunkSummary};
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use par_scan::{
    PAR_CLS_HI_LUT, PAR_CLS_LO_LUT, ParChunkAcc, fill_prechunk_utf8_tail, load_par_block_ptr,
};
#[cfg(feature = "fmt-json")]
pub(crate) use par_scan::{
    SUM_ALL_DIGITS, SUM_ALL_SCALAR, SUM_ENDS_SCALAR_0, SUM_ENDS_SCALAR_1, SUM_HAS_BS_OR_CTRL,
    SUM_KL_UTF8_ERR, SUM_QUOTE_PARITY_0, SUM_STARTS_SCALAR_0,
};
pub(crate) use portable::Portable;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use wasm::WasmSimd128;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::{X86V2, X86V3, X86V4};

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(super) static LEAD_MASK: [u8; 64] = {
    let mut m = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        m[i] = 0xFF;
        i += 1;
    }
    m
};

/// 3-way outcome of UTF-8 string validation: distinguishes clean stops, valid prefixes cut by
/// EOF (for streaming refill -> `UnexpectedEof`), and ill-formed byte sequences (`InvalidUtf8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Utf8Scan {
    Stop { ptr: *const u8, saw_non_ascii: bool },
    Truncated,
    Invalid(*const u8),
}

/// Result of a 64-byte SIMD escaped-string scan.
#[derive(Clone, Copy)]
pub(crate) struct ScanEscaped64 {
    /// If `closed`, points at the unescaped closing `'"'`; otherwise points at an unescaped byte
    /// where scalar fallback should resume (`p <= ptr <= end`).
    pub ptr: *const u8,
    pub closed: bool,
    /// True iff any `\uXXXX` escape validated in `p..ptr` decodes to `>= 0x80`.
    pub has_non_ascii: bool,
}

// Reuse Keiser-Lemire SIMD UTF-8 validation LUTs from `crate::kern::utf8`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) use crate::kern::utf8::{KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH};

// Nibble-intersection LUTs (`ESC_LUT_LO[b & 0xF] & ESC_LUT_HI[b >> 4]`) classify each byte in
// one shuffle pair into RFC 8259 simple escapes (`\" \\ \/ \b \f \n \r \t`), `'u'`, hex digits,
// and surrogate lead nibbles `'d'`/`'D'`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) const ESC_LETTER: u8 = 0x0F;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) const ESC_U: u8 = 0x10;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) const ESC_HEX: u8 = 0x60;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) const ESC_D: u8 = 0x80;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) static ESC_LUT_LO: [u8; 16] = [
    0x20, 0x60, 0x6D, 0x60, 0xE8, 0x70, 0x64, 0x20, 0x20, 0x20, 0x00, 0x00, 0x02, 0x00, 0x04, 0x01,
];
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) static ESC_LUT_HI: [u8; 16] = [
    0x00, 0x00, 0x01, 0x20, 0xC0, 0x02, 0xC4, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Validates a `\uXXXX` or surrogate-pair `\uXXXX\uYYYY` straddling the end of a 64-byte escape
/// block. Returns `Some((len, non_ascii))` when valid, or `None` to fall back to the scalar path.
///
/// # Safety
/// Caller guarantees `p <= end` within one readable allocation and `*p == b'\\'`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline]
pub(super) unsafe fn validate_boundary_unicode_escape(
    p: *const u8,
    end: *const u8,
) -> Option<(usize, bool)> {
    #[inline(always)]
    fn hex(b: u8) -> Option<u16> {
        match b {
            b'0'..=b'9' => Some(u16::from(b - b'0')),
            b'a'..=b'f' => Some(u16::from(b - b'a' + 10)),
            b'A'..=b'F' => Some(u16::from(b - b'A' + 10)),
            _ => None,
        }
    }
    // SAFETY: Bounds checked against `end` before every read.
    unsafe {
        if end.offset_from(p) < 6 || *p != b'\\' || *p.add(1) != b'u' {
            return None;
        }
        let cp = (hex(*p.add(2))? << 12)
            | (hex(*p.add(3))? << 8)
            | (hex(*p.add(4))? << 4)
            | hex(*p.add(5))?;
        if (0xD800..=0xDBFF).contains(&cp) {
            if end.offset_from(p) < 12 || *p.add(6) != b'\\' || *p.add(7) != b'u' {
                return None;
            }
            let lo = (hex(*p.add(8))? << 12)
                | (hex(*p.add(9))? << 8)
                | (hex(*p.add(10))? << 4)
                | hex(*p.add(11))?;
            if (0xDC00..=0xDFFF).contains(&lo) {
                return Some((12, true));
            }
            return None;
        }
        if (0xDC00..=0xDFFF).contains(&cp) {
            return None;
        }
        Some((6, cp >= 0x80))
    }
}

/// Shared scalar state carried across 64-byte SIMD escaped-string blocks.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) struct EscapedState {
    pub p: *const u8,
    pub safe_p: *const u8,
    pub odd: u64,
    pub has_non_ascii: bool,
    pub safe_non_ascii: bool,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl EscapedState {
    #[inline(always)]
    pub(super) const fn new(p: *const u8) -> Self {
        Self {
            p,
            safe_p: p,
            odd: 0,
            has_non_ascii: false,
            safe_non_ascii: false,
        }
    }

    #[inline(always)]
    pub(super) const fn fallback(&self) -> ScanEscaped64 {
        ScanEscaped64 {
            ptr: self.safe_p,
            closed: false,
            has_non_ascii: self.safe_non_ascii,
        }
    }
}

/// Computes `(surrogate_bad, high_surrogate, non_ascii_u)` bitmasks for `\uXXXX` escapes in a
/// 64-byte block from ISA-produced `(u, d, lt8, ltc, zero_m)` masks.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
pub(super) const fn eval_u_escape_masks(
    u: u64,
    d: u64,
    lt8: u64,
    ltc: u64,
    zero_m: u64,
) -> (u64, u64, u64) {
    let half = u & (d >> 1);
    let surr_ge8 = !lt8;
    let surr_low = !ltc;
    let high = half & ((surr_ge8 & !surr_low) >> 2);
    let low = half & (surr_low >> 2);
    let surr_bad = (high & !(low >> 6)) | (low & !(high << 6));
    let ascii_u = u & (zero_m >> 1) & (zero_m >> 2) & (lt8 >> 3);
    (surr_bad, high, u & !ascii_u)
}

/// Finishes one 64-byte SIMD escaped-string block: returns `Some(res)` when the string closed or
/// needs scalar fallback, or `None` after advancing `st` to continue the 64-byte SIMD loop.
///
/// # Safety
/// Caller guarantees `st.p.add(64) <= end` within one readable allocation.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn finish_escaped_block(
    st: &mut EscapedState,
    end: *const u8,
    quotes: u64,
    escaped: u64,
    next_odd: u64,
    digits: u64,
    u: u64,
    high: u64,
    bad: u64,
    non_ascii_u: u64,
) -> Option<ScanEscaped64> {
    // SAFETY: Caller guarantees `st.p.add(64) <= end`.
    unsafe {
        let real = quotes & !escaped & !digits;
        if real != 0 {
            let k = real.trailing_zeros() as usize;
            let mask = (1u64 << k) - 1;
            if (bad & mask) == 0 {
                return Some(ScanEscaped64 {
                    ptr: st.p.add(k),
                    closed: true,
                    has_non_ascii: st.has_non_ascii || ((non_ascii_u & mask) != 0),
                });
            }
            return Some(st.fallback());
        }
        if bad != 0 {
            // Handle valid `\uXXXX` (lanes 59..62) or surrogate pair (lanes 53..58) straddling the
            // 64-byte boundary inline. Checking `check_mask = (1 << (cut + 1)) - 1` includes bit
            // `cut` itself so a truncated `\u` immediately before `cut` (whose `digits & !hex`
            // flags bit `cut`) is never skipped.
            let boundary = (u & (0xFu64 << 60)) | (high & (0x3Fu64 << 54));
            if boundary != 0 {
                let cut = boundary.trailing_zeros() as usize - 1;
                let check_mask = (1u64 << (cut + 1)) - 1;
                if (bad & check_mask) == 0
                    && let Some((esc_len, esc_non_ascii)) =
                        validate_boundary_unicode_escape(st.p.add(cut), end)
                {
                    let mask = (1u64 << cut) - 1;
                    st.has_non_ascii |= ((non_ascii_u & mask) != 0) || esc_non_ascii;
                    st.odd = 0;
                    st.p = st.p.add(cut + esc_len);
                    st.safe_p = st.p;
                    st.safe_non_ascii = st.has_non_ascii;
                    return None;
                }
            }
            return Some(st.fallback());
        }
        st.has_non_ascii |= non_ascii_u != 0;
        st.odd = next_odd;
        st.p = st.p.add(64);
        // `st.p - st.odd` is guaranteed to be an unescaped byte boundary (`u >> 60` is in `bad`).
        st.safe_p = st.p.sub(st.odd as usize);
        st.safe_non_ascii = st.has_non_ascii;
        None
    }
}

/// Scans `< 64 B` trailing bytes for the first UTF-8 string stop (`"`, `\`, `< 0x20`), updating
/// `saw_non_ascii` for any `>= 0x80` byte seen before the stop.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
pub(super) unsafe fn find_utf8_tail_stop(
    p: *const u8,
    end: *const u8,
    saw_non_ascii: &mut bool,
) -> usize {
    // SAFETY: Caller guarantees `p <= end` in one readable allocation.
    unsafe {
        let rem = end.offset_from(p) as usize;
        let mut stop = 0usize;
        while stop < rem {
            let b = *p.add(stop);
            if b == b'"' || b == b'\\' || b < 0x20 {
                break;
            }
            if b >= 0x80 {
                *saw_non_ascii = true;
            }
            stop += 1;
        }
        stop
    }
}

/// Branchless pure-GPR comparison for `3 <= n <= 16` bytes (little-endian).
#[inline(always)]
pub(super) unsafe fn eq_bytes_up_to_16_gpr(a: *const u8, b: *const u8, n: usize) -> bool {
    // SAFETY: Caller guarantees `3 <= n <= 16` and at least 16 readable bytes at `a` and `b`.
    unsafe {
        let off = n.saturating_sub(8);
        let shift = (8usize.saturating_sub(n)) << 3;
        let d0 = a.cast::<u64>().read_unaligned() ^ b.cast::<u64>().read_unaligned();
        let d1 =
            a.add(off).cast::<u64>().read_unaligned() ^ b.add(off).cast::<u64>().read_unaligned();
        ((d0 | d1) << shift) == 0
    }
}

/// Branchless odd-backslash escape mask over 64 bytes (`prev_odd` carries 0 or 1 across blocks).
#[inline(always)]
#[must_use]
pub(crate) const fn escaped_mask(mut slash: u64, prev_odd: &mut u64) -> u64 {
    let odd = *prev_odd;
    slash &= !odd;
    const EVEN_BITS: u64 = 0x5555_5555_5555_5555;
    const ODD_BITS: u64 = 0xAAAA_AAAA_AAAA_AAAA;
    let starts = slash & !(slash << 1);
    let even_starts = starts & EVEN_BITS;
    let odd_starts = starts & ODD_BITS;
    let even_runs = (even_starts.wrapping_add(slash) ^ slash) & ODD_BITS;
    let odd_runs = (odd_starts.wrapping_add(slash) ^ slash) & EVEN_BITS;
    let escaped = even_runs | odd_runs | odd;
    *prev_odd = (slash & !escaped) >> 63;
    escaped
}

/// Pure-GPR 8-byte SWAR string stop check (Lemire–Hüffner 2025 XOR-sub fusion).
/// Sets bit 7 of the lowest byte in `w` that is `< 0x20`, `>= 0x80`, `'"'`, or `'\\'`,
/// and returns `0` iff all 8 bytes are clean printable ASCII string bytes.
#[inline(always)]
#[must_use]
pub(crate) const fn string_stop_bytes_8(w: u64) -> u64 {
    // XORing 0x02 maps [0x00..=0x1F] -> [0x00..=0x1F], 0x22 ('"') -> 0x20, and all other
    // 7-bit ASCII bytes -> [0x21..=0x7F]. Clean bytes produce zero borrow into higher lanes.
    let lt32_or_q = (w ^ 0x0202_0202_0202_0202).wrapping_sub(0x2121_2121_2121_2121);
    let bs = (w ^ 0x5C5C_5C5C_5C5C_5C5C).wrapping_sub(0x0101_0101_0101_0101);
    (w | lt32_or_q | bs) & 0x8080_8080_8080_8080
}

#[inline(always)]
pub(super) unsafe fn eq_bytes_up_to_64_swar(a: *const u8, b: *const u8, n: usize) -> bool {
    // SAFETY: Caller guarantees `3 <= n <= 64` and 64 readable bytes at `a` and `b`.
    unsafe {
        if n <= 16 {
            return eq_bytes_up_to_16_gpr(a, b, n);
        }
        let mut i = 0usize;
        while i + 8 < n {
            if a.add(i).cast::<u64>().read_unaligned() != b.add(i).cast::<u64>().read_unaligned() {
                return false;
            }
            i += 8;
        }
        a.add(n - 8).cast::<u64>().read_unaligned() == b.add(n - 8).cast::<u64>().read_unaligned()
    }
}

/// Outcome of validating one multi-byte UTF-8 codepoint starting at `p` (`*p >= 0x80`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Utf8Char {
    /// Valid sequence of length `2..=4` bytes.
    Ok(usize),
    /// Valid prefix cut short by `end`.
    Truncated,
    /// Ill-formed lead or continuation byte.
    Invalid,
}

/// Validates a single non-ASCII UTF-8 codepoint at `p` (`p < end`, `*p >= 0x80`).
///
/// # Safety
/// Caller must ensure `p < end` point into one readable allocation.
#[inline(always)]
pub(crate) unsafe fn validate_utf8_char_scalar(p: *const u8, end: *const u8) -> Utf8Char {
    // SAFETY: Caller guarantees `p < end` in one readable allocation; every offset is guarded by `rem`.
    unsafe {
        let rem = end.offset_from(p) as usize;
        let b0 = *p;
        if b0 < 0xC2 {
            Utf8Char::Invalid
        } else if b0 < 0xE0 {
            if rem < 2 {
                return Utf8Char::Truncated;
            }
            if (*p.add(1) & 0xC0) != 0x80 {
                return Utf8Char::Invalid;
            }
            Utf8Char::Ok(2)
        } else if b0 < 0xF0 {
            if rem < 2 {
                return Utf8Char::Truncated;
            }
            let b1 = *p.add(1);
            if (b1 & 0xC0) != 0x80 || (b0 == 0xE0 && b1 < 0xA0) || (b0 == 0xED && b1 >= 0xA0) {
                return Utf8Char::Invalid;
            }
            if rem < 3 {
                return Utf8Char::Truncated;
            }
            if (*p.add(2) & 0xC0) != 0x80 {
                return Utf8Char::Invalid;
            }
            Utf8Char::Ok(3)
        } else if b0 < 0xF5 {
            if rem < 2 {
                return Utf8Char::Truncated;
            }
            let b1 = *p.add(1);
            if (b1 & 0xC0) != 0x80 || (b0 == 0xF0 && b1 < 0x90) || (b0 == 0xF4 && b1 >= 0x90) {
                return Utf8Char::Invalid;
            }
            if rem < 3 {
                return Utf8Char::Truncated;
            }
            if (*p.add(2) & 0xC0) != 0x80 {
                return Utf8Char::Invalid;
            }
            if rem < 4 {
                return Utf8Char::Truncated;
            }
            if (*p.add(3) & 0xC0) != 0x80 {
                return Utf8Char::Invalid;
            }
            Utf8Char::Ok(4)
        } else {
            Utf8Char::Invalid
        }
    }
}

/// Scalar byte-by-byte UTF-8 validator up to `"`, `\`, `< 0x20`, or `end`.
/// Distinguishes valid truncated prefixes at EOF (`Utf8Scan::Truncated`) from already ill-formed
/// prefixes (`Utf8Scan::Invalid(lead_ptr)`).
///
/// # Safety
/// Caller must ensure `p <= end` point into one readable allocation.
#[inline(always)]
pub(crate) unsafe fn scan_utf8_string_loop_scalar(p: *const u8, end: *const u8) -> Utf8Scan {
    // SAFETY: Caller guarantees `p <= end` in one readable allocation.
    unsafe {
        let len = end.offset_from(p) as usize;
        let mut i = 0usize;
        let mut saw_non_ascii = false;
        while i < len {
            let b0 = *p.add(i);
            if b0 < 0x80 {
                if b0 == b'"' || b0 == b'\\' || b0 < 0x20 {
                    return Utf8Scan::Stop {
                        ptr: p.add(i),
                        saw_non_ascii,
                    };
                }
                i += 1;
                continue;
            }
            saw_non_ascii = true;
            match validate_utf8_char_scalar(p.add(i), end) {
                Utf8Char::Ok(step) => i += step,
                Utf8Char::Truncated => return Utf8Scan::Truncated,
                Utf8Char::Invalid => return Utf8Scan::Invalid(p.add(i)),
            }
        }
        Utf8Scan::Stop {
            ptr: p.add(i),
            saw_non_ascii,
        }
    }
}

/// Crate-internal Layer 1 SIMD leaf kernel trait for JSON scanning and delimiter framing.
///
/// # Safety
/// Implementations may execute ISA-specific `#[target_feature]` instructions; callers MUST
/// only invoke methods on a `K` whose `IsaTier` is supported on the current CPU (`is_supported()`).
pub(crate) trait JsonKernel {
    /// Scans 16 readable bytes at `p` for `"`, `\`, `< 0x20`, or `>= 0x80` (`16` = all clean ASCII).
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported and at least 16 readable bytes exist at `p`.
    unsafe fn scan_string_16(p: *const u8) -> usize;

    /// Scans 16 readable bytes at `p` for the first non-JSON-whitespace byte (`16` = all ws).
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported and at least 16 readable bytes exist at `p`.
    unsafe fn scan_non_ws_16(p: *const u8) -> usize;

    /// Returns `true` iff `p[0..k]` are all equal to `b` (`k < 32`, 32 readable bytes at `p`).
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported, `k < 32`, and 32 readable bytes exist at `p`.
    unsafe fn all_eq_byte_prefix(p: *const u8, k: usize, b: u8) -> bool;

    /// Classifies 64 readable bytes at `p` into `[digit, '-', '.', ',', '[', ']', '0']`.
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported and 64 readable bytes exist at `p`.
    unsafe fn scan_number_block_masks(p: *const u8) -> [u64; 7];

    /// Advances `p` in 64-byte chunks while all bytes are printable ASCII (`0x20..=0x7F`, not `"` or `\`).
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported and `p <= end` lie in one readable allocation.
    unsafe fn scan_ascii_string_64_loop(p: *const u8, end: *const u8) -> *const u8;

    /// Validates UTF-8 string bytes up to `"`, `\`, `< 0x20`, or `end`.
    /// Distinguishes clean stops, valid EOF-truncated prefixes, and exact ill-formed lead bytes.
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported and `p <= end` lie in one readable allocation.
    #[inline(always)]
    unsafe fn scan_utf8_string_loop(p: *const u8, end: *const u8, _try_short: bool) -> Utf8Scan {
        // SAFETY: Fast-skip pure-ASCII prefix via the tier's ASCII loop before scalar UTF-8 validation.
        unsafe {
            let p = Self::scan_ascii_string_64_loop(p, end);
            scan_utf8_string_loop_scalar(p, end)
        }
    }

    /// Validates ASCII + RFC 8259 escape sequences in 64-byte blocks starting at an unescaped byte `p`.
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported and `p <= end` lie in one readable allocation.
    #[inline(always)]
    unsafe fn scan_escaped_string_64(p: *const u8, _end: *const u8) -> ScanEscaped64 {
        ScanEscaped64 {
            ptr: p,
            closed: false,
            has_non_ascii: false,
        }
    }

    /// Returns `true` iff `a[0..n] == b[0..n]` (`3 <= n <= 64`, at least 64 readable bytes at `a` and `b`).
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported, `3 <= n <= 64`, and at least 64 readable bytes
    /// exist at both `a` and `b`.
    #[inline(always)]
    unsafe fn eq_bytes_up_to_64(a: *const u8, b: *const u8, n: usize) -> bool {
        // SAFETY: Caller guarantees `3 <= n <= 64` and 64 readable bytes at `a` and `b`.
        unsafe { eq_bytes_up_to_64_swar(a, b, n) }
    }

    /// Finds the first index of `delim` in `src` (for NDJSON `\n` / RFC 7464 `0x1E` framing).
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported.
    #[inline(always)]
    unsafe fn memchr_delim(src: &[u8], delim: u8) -> Option<usize> {
        memchr::memchr(delim, src)
    }

    /// Phase 1A 64-byte structural classification, escape carry, quote parity, Keiser-Lemire
    /// UTF-8 check, and dual 1-slot `TreeTape` node counting for parallel single-document parsing.
    ///
    /// # Safety
    /// Caller must ensure `K`'s ISA tier is supported, `doc_start <= chunk_start <= chunk_end <= src.len()`,
    /// `out_masks.len() == (chunk_end - chunk_start).div_ceil(64)`, and
    /// `out_bs_ctrl_bits.len() >= out_masks.len().div_ceil(64)`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn scan_parallel_chunk<const BUILD: bool>(
        src: &[u8],
        chunk_start: usize,
        chunk_end: usize,
        doc_start: usize,
        is_last_chunk: bool,
        init_esc_in: u64,
        out_masks: &mut [MaybeUninit<BlockMasks>],
        out_bs_ctrl_bits: &mut [u64],
    ) -> ChunkSummary {
        scan_parallel_chunk_portable::<BUILD>(
            src,
            chunk_start,
            chunk_end,
            doc_start,
            is_last_chunk,
            init_esc_in,
            out_masks,
            out_bs_ctrl_bits,
        )
    }
}

macro_rules! call_tier_kernel {
    ($tier:expr, $method:ident $(::< $($g:tt),+ >)? ( $($arg:expr),* $(,)? )) => {{
        let tier = $tier;
        #[cfg(target_arch = "aarch64")]
        if tier == IsaTier::Arm64Neon {
            // SAFETY: Caller verified `tier.is_supported()` (or clamped) and satisfies preconditions.
            return unsafe { Arm64Neon::$method $(::< $($g),+ >)? ($($arg),*) };
        }
        #[cfg(target_arch = "x86_64")]
        match tier {
            IsaTier::X86V4 => {
                // SAFETY: Caller verified AVX-512 support.
                return unsafe { X86V4::$method $(::< $($g),+ >)? ($($arg),*) };
            }
            IsaTier::X86V3 => {
                // SAFETY: Caller verified AVX2 support.
                return unsafe { X86V3::$method $(::< $($g),+ >)? ($($arg),*) };
            }
            IsaTier::X86V2 => {
                // SAFETY: Caller verified SSE4.2 support.
                return unsafe { X86V2::$method $(::< $($g),+ >)? ($($arg),*) };
            }
            _ => {}
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if tier == IsaTier::WasmSimd128 {
            // SAFETY: Compiled with `+simd128`.
            return unsafe { WasmSimd128::$method $(::< $($g),+ >)? ($($arg),*) };
        }
        let _ = tier;
        // SAFETY: `Portable` requires no ISA extensions.
        unsafe { Portable::$method $(::< $($g),+ >)? ($($arg),*) }
    }};
}

/// Finds the first occurrence of `delim` in `src` using `memchr` (`tier` retained for API parity).
#[inline(always)]
#[must_use]
pub(crate) fn memchr_delim_with_tier(src: &[u8], delim: u8, _tier: IsaTier) -> Option<usize> {
    memchr::memchr(delim, src)
}

/// Runs Phase 1A structural chunk classification using an explicit [`IsaTier`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_parallel_chunk_with_tier<const BUILD: bool>(
    tier: IsaTier,
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    doc_start: usize,
    is_last_chunk: bool,
    init_esc_in: u64,
    out_masks: &mut [MaybeUninit<BlockMasks>],
    out_bs_ctrl_bits: &mut [u64],
) -> ChunkSummary {
    assert!(
        chunk_start <= chunk_end && chunk_end <= src.len(),
        "scan_parallel_chunk_with_tier: chunk bounds {chunk_start}..{chunk_end} out of range for len {}",
        src.len()
    );
    assert!(
        doc_start <= chunk_start,
        "scan_parallel_chunk_with_tier: doc_start ({doc_start}) exceeds chunk_start ({chunk_start})"
    );
    let num_blocks = (chunk_end - chunk_start).div_ceil(64);
    let num_bs_words = num_blocks.div_ceil(64);
    assert_eq!(
        out_masks.len(),
        num_blocks,
        "scan_parallel_chunk_with_tier: out_masks length mismatch"
    );
    assert_eq!(
        out_bs_ctrl_bits.len(),
        num_bs_words,
        "scan_parallel_chunk_with_tier: out_bs_ctrl_bits length mismatch"
    );
    call_tier_kernel!(
        tier.clamp_supported(),
        scan_parallel_chunk::<BUILD>(
            src,
            chunk_start,
            chunk_end,
            doc_start,
            is_last_chunk,
            init_esc_in,
            out_masks,
            out_bs_ctrl_bits,
        )
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn k_scan_string_16(tier: IsaTier, p: *const u8) -> usize {
        call_tier_kernel!(tier, scan_string_16(p))
    }
    unsafe fn k_scan_non_ws_16(tier: IsaTier, p: *const u8) -> usize {
        call_tier_kernel!(tier, scan_non_ws_16(p))
    }
    unsafe fn k_all_eq_byte_prefix(tier: IsaTier, p: *const u8, k: usize, b: u8) -> bool {
        call_tier_kernel!(tier, all_eq_byte_prefix(p, k, b))
    }
    unsafe fn k_scan_number_block_masks(tier: IsaTier, p: *const u8) -> [u64; 7] {
        call_tier_kernel!(tier, scan_number_block_masks(p))
    }
    unsafe fn k_scan_utf8_string_loop(tier: IsaTier, p: *const u8, end: *const u8) -> Utf8Scan {
        call_tier_kernel!(tier, scan_utf8_string_loop(p, end, true))
    }
    unsafe fn k_eq_bytes_up_to_64(tier: IsaTier, a: *const u8, b: *const u8, n: usize) -> bool {
        call_tier_kernel!(tier, eq_bytes_up_to_64(a, b, n))
    }
    unsafe fn k_scan_escaped_string_64(
        tier: IsaTier,
        p: *const u8,
        end: *const u8,
    ) -> ScanEscaped64 {
        call_tier_kernel!(tier, scan_escaped_string_64(p, end))
    }

    #[test]
    fn scan_string_16_and_non_ws_16_match_scalar() {
        for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
            for b in 0u8..=255 {
                let mut buf = [b'a'; 16];
                buf[7] = b;
                // SAFETY: `tier.is_supported()` and `buf` is 16 readable bytes.
                let (got, want) = unsafe {
                    (
                        k_scan_string_16(tier, buf.as_ptr()),
                        k_scan_string_16(IsaTier::Portable, buf.as_ptr()),
                    )
                };
                assert_eq!(got, want, "{tier:?} scan_string_16 mismatch for 0x{b:02x}");

                let mut wbuf = [b' '; 16];
                wbuf[9] = b;
                // SAFETY: `tier.is_supported()` and `wbuf` is 16 readable bytes.
                let (wgot, wwant) = unsafe {
                    (
                        k_scan_non_ws_16(tier, wbuf.as_ptr()),
                        k_scan_non_ws_16(IsaTier::Portable, wbuf.as_ptr()),
                    )
                };
                assert_eq!(
                    wgot, wwant,
                    "{tier:?} scan_non_ws_16 mismatch for 0x{b:02x}"
                );
            }
            for k in 0..32 {
                let mut buf = [b' '; 32];
                // SAFETY: `tier.is_supported()`, `buf` has 32 readable bytes, and `k < 32`.
                assert!(unsafe { k_all_eq_byte_prefix(tier, buf.as_ptr(), k, b' ') });
                for pos in 0..32 {
                    buf[pos] = b'x';
                    // SAFETY: `tier.is_supported()`, `buf` has 32 readable bytes, and `k < 32`.
                    let got = unsafe { k_all_eq_byte_prefix(tier, buf.as_ptr(), k, b' ') };
                    assert_eq!(got, pos >= k, "{tier:?} all_eq k={k} pos={pos}");
                    buf[pos] = b' ';
                }
            }
            let sample: [u8; 64] =
                *b"[0,-1.25],[30.4,-5.6789],[0.0,1023456789],[-99,88],[1,2],[3,4]  ";
            // SAFETY: `tier.is_supported()` and `sample` is 64 readable bytes.
            let (m_got, m_want) = unsafe {
                (
                    k_scan_number_block_masks(tier, sample.as_ptr()),
                    k_scan_number_block_masks(IsaTier::Portable, sample.as_ptr()),
                )
            };
            assert_eq!(m_got, m_want, "{tier:?} scan_number_block_masks mismatch");

            let hay = b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\nbbbb";
            assert_eq!(memchr_delim_with_tier(hay, b'\n', tier), Some(64));
            assert_eq!(memchr_delim_with_tier(hay, 0x1E, tier), None);
        }
        assert_eq!(
            memchr_delim_with_tier(b"", b'\n', crate::kern::detect_tier()),
            None
        );
    }

    #[test]
    fn eq_bytes_up_to_64_and_scan_escaped_64_match_oracle() {
        for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
            // Exhaustive `eq_bytes_up_to_64` over every length `3..=64` and mismatch index `0..64`.
            let a = [b'k'; 64];
            let mut b = [b'k'; 64];
            for n in 3..=64 {
                // SAFETY: `tier.is_supported()` and both buffers have 64 readable bytes.
                assert!(unsafe { k_eq_bytes_up_to_64(tier, a.as_ptr(), b.as_ptr(), n) });
                for pos in 0..64 {
                    b[pos] = b'z';
                    // SAFETY: `tier.is_supported()` and both buffers have 64 readable bytes.
                    let eq = unsafe { k_eq_bytes_up_to_64(tier, a.as_ptr(), b.as_ptr(), n) };
                    assert_eq!(eq, pos >= n, "{tier:?} eq_bytes n={n} pos={pos}");
                    b[pos] = b'k';
                }
            }

            // `scan_escaped_string_64` parity on ASCII escapes, \u007F vs \u0080, surrogates, bad escapes.
            let cases: &[(&[u8], bool, bool)] = &[
                (
                    b"\\n\\t\\\"\\\\\\/\\b\\f\\r\\u0000\\u007f\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    true,
                    false,
                ),
                (
                    b"\\u0080\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    true,
                    true,
                ),
                (
                    b"\\uD83D\\uDE00\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    true,
                    true,
                ),
                (
                    b"\\x\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    false,
                    false,
                ),
                (
                    b"\\uD800\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    false,
                    false,
                ),
            ];
            for &(buf, expect_closed, expect_non_ascii) in cases {
                // SAFETY: `tier.is_supported()` and `buf` slice bounds.
                let r = unsafe {
                    k_scan_escaped_string_64(tier, buf.as_ptr(), buf.as_ptr().add(buf.len()))
                };
                if r.closed {
                    assert!(expect_closed, "{tier:?} wrongly closed on {buf:?}");
                    assert_eq!(
                        r.has_non_ascii, expect_non_ascii,
                        "{tier:?} non_ascii mismatch on {buf:?}"
                    );
                    // SAFETY: `r.ptr` is within `buf`.
                    assert_eq!(unsafe { *r.ptr }, b'"');
                }
            }
        }
    }

    #[test]
    fn utf8_string_loop_matches_scalar_across_splits_and_errors() {
        let valid_cases: &[&[u8]] = &[
            "café naïve résumé 日本語 🦀".as_bytes(),
            "αβγδεζηθικλμνξοπρστυφχψω🎉🚀🔥✨".as_bytes(),
            "aé中😀b".as_bytes(),
        ];
        let bad_cases: &[&[u8]] = &[
            &[0x80],
            &[0xC0, 0xAF],
            &[0xC1, 0xBF],
            &[0xE0, 0x80, 0x80],
            &[0xE0, 0x9F, 0xBF],
            &[0xED, 0xA0, 0x80],
            &[0xED, 0xBF, 0xBF],
            &[0xF0, 0x80, 0x80, 0x80],
            &[0xF4, 0x90, 0x80, 0x80],
            &[0xF5, 0x80, 0x80, 0x80],
            &[0xC2, b'a'],
            &[0xE2, 0x82, b'a'],
            &[0xF0, 0x9F, 0x98, b'a'],
        ];

        for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
            for &sample in valid_cases {
                for shift in [0usize, 1, 13, 14, 15, 16, 47, 61, 62, 63, 64, 65] {
                    let mut buf = alloc::vec![b'a'; shift];
                    buf.extend_from_slice(sample);
                    buf.extend_from_slice(b"\"tail\xFF");
                    // SAFETY: `tier.is_supported()` and `buf` slice bounds.
                    let (got, want) = unsafe {
                        let end = buf.as_ptr().add(buf.len());
                        let Utf8Scan::Stop {
                            ptr: p1,
                            saw_non_ascii: hi1,
                        } = k_scan_utf8_string_loop(tier, buf.as_ptr(), end)
                        else {
                            panic!("{tier:?} expected Stop on valid UTF-8");
                        };
                        let Utf8Scan::Stop {
                            ptr: p2,
                            saw_non_ascii: hi2,
                        } = k_scan_utf8_string_loop(IsaTier::Portable, buf.as_ptr(), end)
                        else {
                            panic!("portable expected Stop on valid UTF-8");
                        };
                        (
                            (p1.offset_from(buf.as_ptr()) as usize, hi1),
                            (p2.offset_from(buf.as_ptr()) as usize, hi2),
                        )
                    };
                    assert_eq!(got, want, "{tier:?} valid UTF-8 mismatch at shift={shift}");
                    assert!(got.1);
                }
            }
            for &bad in bad_cases {
                for at in [0usize, 15, 61, 62, 63, 64, 100] {
                    let mut buf = alloc::vec![b'a'; 128];
                    buf[at..at + bad.len()].copy_from_slice(bad);
                    buf[127] = b'"';
                    // SAFETY: `tier.is_supported()` and `buf` slice bounds.
                    let (got, want) = unsafe {
                        let end = buf.as_ptr().add(buf.len());
                        let Utf8Scan::Invalid(e1) =
                            k_scan_utf8_string_loop(tier, buf.as_ptr(), end)
                        else {
                            panic!("{tier:?} expected Invalid for {bad:?} at {at}");
                        };
                        let Utf8Scan::Invalid(e2) =
                            k_scan_utf8_string_loop(IsaTier::Portable, buf.as_ptr(), end)
                        else {
                            panic!("portable expected Invalid for {bad:?} at {at}");
                        };
                        (
                            e1.offset_from(buf.as_ptr()) as usize,
                            e2.offset_from(buf.as_ptr()) as usize,
                        )
                    };
                    assert_eq!(
                        got, want,
                        "{tier:?} wrong bad-utf8 offset for {bad:?} at {at}"
                    );
                    assert_eq!(got, at);
                }
            }
            // Valid truncated prefixes at EOF -> `Utf8Scan::Truncated`; ill-formed prefixes -> `Invalid`.
            for &trunc in &[
                &[0xC3u8][..],
                &[0xE0, 0xA0][..],
                &[0xED, 0x9F][..],
                &[0xF0, 0x9F, 0x98][..],
            ] {
                for pad in [0usize, 63, 64] {
                    let mut buf = alloc::vec![b'a'; pad];
                    buf.extend_from_slice(trunc);
                    // SAFETY: `tier.is_supported()` and `buf` slice bounds.
                    let res = unsafe {
                        k_scan_utf8_string_loop(tier, buf.as_ptr(), buf.as_ptr().add(buf.len()))
                    };
                    assert_eq!(
                        res,
                        Utf8Scan::Truncated,
                        "{tier:?} trunc={trunc:?} pad={pad}"
                    );
                }
            }
            for &ill in &[
                &[0xE0u8, 0x80][..],
                &[0xED, 0xA0][..],
                &[0xF0, 0x80][..],
                &[0xF4, 0x90][..],
            ] {
                let mut buf = alloc::vec![b'a'; 64];
                buf.extend_from_slice(ill);
                // SAFETY: `tier.is_supported()` and `buf` slice bounds (`buf.len() >= 66`).
                let (res, expected_ptr) = unsafe {
                    (
                        k_scan_utf8_string_loop(tier, buf.as_ptr(), buf.as_ptr().add(buf.len())),
                        buf.as_ptr().add(64),
                    )
                };
                assert_eq!(res, Utf8Scan::Invalid(expected_ptr));
            }
        }
    }

    #[test]
    fn string_stop_bytes_8_exhaustive_pairs_all_lanes() {
        let is_stop = |b: u8| !(0x20..0x80).contains(&b) || b == b'"' || b == b'\\';
        // Single-byte check at every lane 0..8.
        for lane in 0..8usize {
            for b in 0u8..=255 {
                let mut bytes = [b'a'; 8];
                bytes[lane] = b;
                let m = string_stop_bytes_8(u64::from_le_bytes(bytes));
                let got = if m == 0 {
                    8
                } else {
                    (m.trailing_zeros() >> 3) as usize
                };
                let want = if is_stop(b) { lane } else { 8 };
                assert_eq!(got, want, "lane={lane} b=0x{b:02x} m={m:#018x}");
            }
        }
        // Exhaustive 65,536 adjacent `(prev, cur)` pairs across every lane pair `(lane, lane + 1)`
        // natively to verify zero cross-lane borrow glitches; boundary set under Miri for CI speed.
        #[cfg(miri)]
        let pair_bytes: &[u8] = &[
            0x00, 0x01, 0x1F, 0x20, b'"', b'\\', b'a', 0x7E, 0x7F, 0x80, 0xFF,
        ];
        #[cfg(not(miri))]
        let pair_bytes: [u8; 256] = core::array::from_fn(|i| i as u8);
        for lane in 0..7usize {
            for &prev in pair_bytes.iter() {
                let prev_stop = is_stop(prev);
                for &cur in pair_bytes.iter() {
                    let mut bytes = [b'a'; 8];
                    bytes[lane] = prev;
                    bytes[lane + 1] = cur;
                    let m = string_stop_bytes_8(u64::from_le_bytes(bytes));
                    let got = if m == 0 {
                        8
                    } else {
                        (m.trailing_zeros() >> 3) as usize
                    };
                    let want = if prev_stop {
                        lane
                    } else if is_stop(cur) {
                        lane + 1
                    } else {
                        8
                    };
                    assert_eq!(
                        got, want,
                        "lane={lane} prev=0x{prev:02x} cur=0x{cur:02x} m={m:#018x}"
                    );
                }
            }
        }
    }

    #[test]
    fn escaped_mask_matches_scalar_oracle() {
        let patterns: &[u64] = &[
            0,
            1,
            0b11,
            0b111,
            0b1111,
            0b0110_0001,
            1u64 << 63,
            0b11u64 << 62,
            0b111u64 << 61,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0xFFFF_FFFF_FFFF_FFFF,
            0xF0F0_0F0F_3333_CCCC,
            0x8000_0000_0000_0001,
        ];
        for &slash in patterns {
            for init_odd in [0u64, 1u64] {
                let mut odd = init_odd;
                let got = escaped_mask(slash, &mut odd);

                let mut want = 0u64;
                let mut cur = init_odd != 0;
                for i in 0..64 {
                    if cur {
                        want |= 1u64 << i;
                        cur = false;
                    } else if ((slash >> i) & 1) != 0 {
                        cur = true;
                    }
                }
                assert_eq!(got, want, "slash={slash:#x} init_odd={init_odd}");
                assert_eq!(
                    odd,
                    u64::from(cur),
                    "next_odd slash={slash:#x} init_odd={init_odd}"
                );
            }
        }
    }
}
