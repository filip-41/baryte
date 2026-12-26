//! Runtime CPU feature detection and SIMD-accelerated byte primitives.

pub(crate) mod crc32c;
#[cfg(feature = "fmt-csv")]
pub(crate) mod csv;
#[cfg(feature = "fmt-json")]
pub(crate) mod json;
pub mod utf8;
pub(crate) mod write;

#[cfg(feature = "fmt-json")]
pub(crate) use json::memchr_delim_with_tier;

/// Portable 6-shift SWAR prefix-XOR (`CLMUL(x, !0)` equivalent).
///
/// Maps a bitmask of delimiter/quote positions to an inside-region mask where each match toggles
/// subsequent bits. Runs in 6 integer ops with zero SIMD-to-GPR transfer latency.
#[cfg_attr(not(any(feature = "fmt-json", feature = "fmt-csv")), allow(dead_code))]
#[inline(always)]
#[must_use]
pub(crate) const fn prefix_xor_u64(mut x: u64) -> u64 {
    x ^= x << 1;
    x ^= x << 2;
    x ^= x << 4;
    x ^= x << 8;
    x ^= x << 16;
    x ^= x << 32;
    x
}

/// An [`IsaTier`] already clamped to the current CPU's supported capabilities.
///
/// Constructing this once outside hot block loops avoids repeated runtime feature detection.
#[cfg(feature = "fmt-csv")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClampedTier(IsaTier);

#[cfg(feature = "fmt-csv")]
impl ClampedTier {
    /// Clamps `tier` once against the current CPU's capabilities.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn new(tier: IsaTier) -> Self {
        Self(tier.clamp_supported())
    }

    /// Detects and returns the highest supported [`IsaTier`] for the current CPU.
    #[inline]
    #[must_use]
    pub(crate) fn detect() -> Self {
        Self(detect_tier())
    }

    /// Returns the underlying verified-supported [`IsaTier`].
    #[inline(always)]
    #[must_use]
    pub(crate) const fn get(self) -> IsaTier {
        self.0
    }
}

/// Supported CPU SIMD instruction-set tiers.
///
/// Use [`detect_tier`] to query the highest tier supported by the current CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IsaTier {
    /// Portable scalar / SWAR implementation available on every target.
    Portable,
    /// 64-bit ARM with NEON.
    Arm64Neon,
    /// x86-64-v2 baseline (SSSE3, SSE4.1, SSE4.2, POPCNT).
    X86V2,
    /// x86-64-v3 (AVX2, BMI1, BMI2, LZCNT, PCLMULQDQ).
    X86V3,
    /// x86-64-v4 (AVX-512 F/CD/BW/VL/DQ/VBMI, VPCLMULQDQ).
    X86V4,
    /// WebAssembly 128-bit SIMD (`+simd128`).
    WasmSimd128,
}

impl IsaTier {
    /// All defined ISA tiers, ordered from portable baseline to target-specific tiers.
    pub const ALL: [Self; 6] = [
        Self::Portable,
        Self::Arm64Neon,
        Self::X86V2,
        Self::X86V3,
        Self::X86V4,
        Self::WasmSimd128,
    ];

    /// Returns a short lowercase identifier for this tier (for diagnostics and logging).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Arm64Neon => "arm64-neon",
            Self::X86V2 => "x86_64-v2",
            Self::X86V3 => "x86_64-v3",
            Self::X86V4 => "x86_64-v4",
            Self::WasmSimd128 => "wasm-simd128",
        }
    }

    /// Returns `true` if this CPU and compilation target can execute kernels for `self`.
    #[must_use]
    pub fn is_supported(self) -> bool {
        if self == Self::Portable {
            return true;
        }
        let max = detect_tier();
        matches!(
            (self, max),
            (Self::Arm64Neon, Self::Arm64Neon)
                | (Self::X86V2, Self::X86V2 | Self::X86V3 | Self::X86V4)
                | (Self::X86V3, Self::X86V3 | Self::X86V4)
                | (Self::X86V4, Self::X86V4)
                | (Self::WasmSimd128, Self::WasmSimd128)
        )
    }

    /// Returns `self` if supported on this target, or [`IsaTier::Portable`] otherwise.
    #[must_use]
    pub fn clamp_supported(self) -> Self {
        if self.is_supported() {
            self
        } else {
            Self::Portable
        }
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! x86_has_all {
    ($($feat:tt),+ $(,)?) => {{
        #[cfg(feature = "std")]
        {
            $(std::arch::is_x86_feature_detected!($feat))&&+
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(all($(target_feature = $feat),+))
        }
    }};
}

/// Detects the highest [`IsaTier`] supported by the current CPU and build configuration.
#[must_use]
pub fn detect_tier() -> IsaTier {
    // Invariant: X86V4 > X86V3 > X86V2 (strict supersets).
    // X86V2 is the psABI Nehalem floor (no pclmulqdq).
    // X86V4 requires avx512vbmi + vpclmulqdq (Ice Lake / Zen 4+) to avoid Skylake-X downclocking and SIGILL.
    #[cfg(target_arch = "x86_64")]
    {
        if !x86_has_all!("ssse3", "sse4.1", "sse4.2", "popcnt") {
            return IsaTier::Portable;
        }
        if !x86_has_all!("avx2", "bmi1", "bmi2", "lzcnt", "pclmulqdq") {
            return IsaTier::X86V2;
        }
        if x86_has_all!(
            "avx512f",
            "avx512cd",
            "avx512bw",
            "avx512vl",
            "avx512dq",
            "avx512vbmi",
            "vpclmulqdq",
        ) {
            return IsaTier::X86V4;
        }
        IsaTier::X86V3
    }

    #[cfg(all(feature = "std", target_arch = "aarch64"))]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return IsaTier::Arm64Neon;
        }
        IsaTier::Portable
    }

    #[cfg(all(not(feature = "std"), target_arch = "aarch64"))]
    {
        if cfg!(target_feature = "neon") {
            return IsaTier::Arm64Neon;
        }
        IsaTier::Portable
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        IsaTier::WasmSimd128
    }

    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        IsaTier::Portable
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_tier_smoke() {
        assert!(!detect_tier().as_str().is_empty());
    }
}
