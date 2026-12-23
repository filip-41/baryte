//! Runtime CPU feature detection and SIMD-accelerated byte primitives.

#[cfg(feature = "fmt-csv")]
pub(crate) mod csv;
#[cfg_attr(not(feature = "fmt-json"), allow(dead_code))]
pub(crate) mod json;

#[cfg(feature = "fmt-json")]
pub(crate) use json::memchr_delim_with_tier;

/// Supported CPU SIMD instruction-set tiers.
///
/// Use [`detect_tier`] to query the highest tier supported by the current CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
