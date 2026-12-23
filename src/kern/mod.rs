#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IsaTier {
    Portable,
    Arm64Neon,
    Arm64NeonPmull,
    X86V2,
    X86V3,
    X86V4,
}

impl IsaTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Arm64Neon => "arm64-neon",
            Self::Arm64NeonPmull => "arm64-neon-pmull",
            Self::X86V2 => "x86_64-v2",
            Self::X86V3 => "x86_64-v3",
            Self::X86V4 => "x86_64-v4",
        }
    }
}

#[must_use]
pub fn detect_tier() -> IsaTier {
    // Invariant: X86V4 > X86V3 > X86V2 (strict supersets).
    // X86V2 is the psABI Nehalem floor (no pclmulqdq).
    // X86V4 requires avx512vbmi + vpclmulqdq (Ice Lake / Zen 4+) to avoid Skylake-X downclocking and SIGILL.
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        use std::arch::is_x86_feature_detected as has;
        let v2 = has!("ssse3") && has!("sse4.1") && has!("sse4.2") && has!("popcnt");
        if !v2 {
            return IsaTier::Portable;
        }
        let v3 = has!("avx2") && has!("bmi1") && has!("bmi2") && has!("lzcnt") && has!("pclmulqdq");
        if !v3 {
            return IsaTier::X86V2;
        }
        let v4 = has!("avx512f")
            && has!("avx512cd")
            && has!("avx512bw")
            && has!("avx512vl")
            && has!("avx512dq")
            && has!("avx512vbmi")
            && has!("vpclmulqdq");
        if v4 {
            return IsaTier::X86V4;
        }
        IsaTier::X86V3
    }

    #[cfg(all(not(feature = "std"), target_arch = "x86_64"))]
    {
        if cfg!(all(
            target_feature = "ssse3",
            target_feature = "sse4.1",
            target_feature = "sse4.2",
            target_feature = "popcnt",
            target_feature = "avx2",
            target_feature = "bmi1",
            target_feature = "bmi2",
            target_feature = "lzcnt",
            target_feature = "pclmulqdq",
            target_feature = "avx512f",
            target_feature = "avx512cd",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512dq",
            target_feature = "avx512vbmi",
            target_feature = "vpclmulqdq",
        )) {
            return IsaTier::X86V4;
        }
        if cfg!(all(
            target_feature = "ssse3",
            target_feature = "sse4.1",
            target_feature = "sse4.2",
            target_feature = "popcnt",
            target_feature = "avx2",
            target_feature = "bmi1",
            target_feature = "bmi2",
            target_feature = "lzcnt",
            target_feature = "pclmulqdq",
        )) {
            return IsaTier::X86V3;
        }
        if cfg!(all(
            target_feature = "ssse3",
            target_feature = "sse4.1",
            target_feature = "sse4.2",
            target_feature = "popcnt",
        )) {
            return IsaTier::X86V2;
        }
        IsaTier::Portable
    }

    // vmull_p64 requires #[target_feature(enable = "neon,aes")]; check all three explicitly.
    #[cfg(all(feature = "std", target_arch = "aarch64"))]
    {
        use std::arch::is_aarch64_feature_detected as has;
        if has!("neon") && has!("aes") && has!("pmull") {
            return IsaTier::Arm64NeonPmull;
        }
        if has!("neon") {
            return IsaTier::Arm64Neon;
        }
        IsaTier::Portable
    }

    #[cfg(all(not(feature = "std"), target_arch = "aarch64"))]
    {
        if cfg!(all(target_feature = "neon", target_feature = "aes")) {
            return IsaTier::Arm64NeonPmull;
        }
        if cfg!(target_feature = "neon") {
            return IsaTier::Arm64Neon;
        }
        IsaTier::Portable
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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
