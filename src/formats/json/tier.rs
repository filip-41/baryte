//! Per-ISA tier adapter monomorphizing out-of-line JSON parser helpers with matching target features.

use core::mem::MaybeUninit;

use crate::formats::json::common::ParseOptions;
use crate::formats::json::gaps::MemberGaps;
use crate::formats::json::numblocks::{NumBlockStop, run_number_blocks_impl};
use crate::formats::json::parser::{
    MemberRunExit, parse_core_with_gaps, run_member_run_impl, validate_ndjson_chunk_impl,
};
use crate::formats::json::scan::{
    IndentState, ScanRes, scan_string_escaped_impl, scan_string_long_impl, scan_string_utf8_impl,
    skip_ws_indent_learn_impl, skip_ws_slow_impl,
};
use crate::formats::json::skip::{skip_json_rest_of_container_impl, skip_json_value_impl};
use crate::host::CancelToken;
#[cfg(target_arch = "aarch64")]
use crate::kern::json::Arm64Neon;
use crate::kern::json::JsonKernel;
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(test), not(miri))))]
use crate::kern::json::Portable;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::kern::json::WasmSimd128;
#[cfg(target_arch = "x86_64")]
use crate::kern::json::{X86V2, X86V3, X86V4};
use crate::model::{DemandSink, ParseError};

/// Parser-private tier adapter binding a `JsonKernel` to per-tier `#[inline(never)] #[target_feature]`
/// out-of-line helpers and entry points so SIMD codegen never degrades across call boundaries.
pub(super) trait ParserTier: Sized {
    type Kernel: JsonKernel;

    unsafe fn skip_ws_slow(p: *const u8, end: *const u8) -> *const u8;

    unsafe fn skip_ws_indent_learn<const DELTA: i8>(
        p: *const u8,
        end: *const u8,
        ind: IndentState,
    ) -> (*const u8, IndentState);

    unsafe fn scan_string_long(start: *const u8, p: *const u8, end: *const u8) -> ScanRes;

    unsafe fn scan_string_escaped(p: *const u8, end: *const u8) -> ScanRes;

    unsafe fn scan_string_utf8(p: *const u8, end: *const u8) -> ScanRes;

    unsafe fn skip_json_value(
        p: *const u8,
        base: *const u8,
        end: *const u8,
        parent_dk: usize,
        max_depth: usize,
    ) -> Result<*const u8, ParseError>;

    unsafe fn skip_json_rest_of_container(
        p: *const u8,
        base: *const u8,
        end: *const u8,
        is_obj: bool,
        cur_depth: usize,
        max_depth: usize,
        need_comma: bool,
    ) -> Result<*const u8, ParseError>;

    unsafe fn run_number_blocks<S: DemandSink>(
        p: *const u8,
        base: *const u8,
        end: *const u8,
        dep: usize,
        stack: &mut [MaybeUninit<u8>],
        sink: &mut S,
        regs: S::Regs,
    ) -> (*const u8, S::Regs, *const u8, NumBlockStop, usize);

    unsafe fn run_member_run<S: DemandSink>(
        p: *const u8,
        base: *const u8,
        end: *const u8,
        m: usize,
        ind: IndentState,
        sink: &mut S,
        regs: S::Regs,
    ) -> (*const u8, usize, IndentState, S::Regs, MemberRunExit);

    unsafe fn parse_entry_with_gaps<S: DemandSink>(
        gap_slice: &[u8],
        rec_lo: usize,
        rec_hi: usize,
        gaps: &mut MemberGaps,
        sink: &mut S,
        opts: ParseOptions,
    ) -> Result<u64, ParseError>;

    unsafe fn validate_ndjson_chunk(
        src: &[u8],
        range: core::ops::Range<usize>,
        file_offset_base: usize,
        gaps: &mut MemberGaps,
        opts: ParseOptions,
        limit: Option<u64>,
        cancel: &dyn CancelToken,
    ) -> (u64, Option<ParseError>);
}

macro_rules! impl_parser_tier {
    ($tier:ident, $kernel:ty $(, $feat:literal)?) => {
        pub(super) struct $tier;

        impl ParserTier for $tier {
            type Kernel = $kernel;

            #[cold]
            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn skip_ws_slow(p: *const u8, end: *const u8) -> *const u8 {
                // SAFETY: Caller guarantees `p <= end` and this tier's ISA features are supported.
                unsafe { skip_ws_slow_impl::<Self>(p, end) }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn skip_ws_indent_learn<const DELTA: i8>(
                p: *const u8,
                end: *const u8,
                ind: IndentState,
            ) -> (*const u8, IndentState) {
                // SAFETY: Caller guarantees `p <= end` and this tier's ISA features are supported.
                unsafe { skip_ws_indent_learn_impl::<Self, DELTA>(p, end, ind) }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn scan_string_long(
                start: *const u8,
                p: *const u8,
                end: *const u8,
            ) -> ScanRes {
                // SAFETY: Caller guarantees `start <= p <= end`, `end - start >= 16`, and ISA support.
                unsafe { scan_string_long_impl::<Self>(start, p, end) }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn scan_string_escaped(p: *const u8, end: *const u8) -> ScanRes {
                // SAFETY: Caller guarantees `p <= end` and ISA support.
                unsafe { scan_string_escaped_impl::<Self>(p, end) }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn scan_string_utf8(p: *const u8, end: *const u8) -> ScanRes {
                // SAFETY: Caller guarantees `p <= end` and ISA support.
                unsafe { scan_string_utf8_impl::<Self>(p, end) }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn skip_json_value(
                p: *const u8,
                base: *const u8,
                end: *const u8,
                parent_dk: usize,
                max_depth: usize,
            ) -> Result<*const u8, ParseError> {
                // SAFETY: Caller guarantees `base <= p <= end` and ISA support.
                unsafe { skip_json_value_impl::<Self>(p, base, end, parent_dk, max_depth) }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn skip_json_rest_of_container(
                p: *const u8,
                base: *const u8,
                end: *const u8,
                is_obj: bool,
                cur_depth: usize,
                max_depth: usize,
                need_comma: bool,
            ) -> Result<*const u8, ParseError> {
                // SAFETY: Caller guarantees `base <= p <= end` and ISA support.
                unsafe {
                    skip_json_rest_of_container_impl::<Self>(
                        p, base, end, is_obj, cur_depth, max_depth, need_comma,
                    )
                }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn run_number_blocks<S: DemandSink>(
                p: *const u8,
                base: *const u8,
                end: *const u8,
                dep: usize,
                stack: &mut [MaybeUninit<u8>],
                sink: &mut S,
                regs: S::Regs,
            ) -> (*const u8, S::Regs, *const u8, NumBlockStop, usize) {
                // SAFETY: Caller guarantees `base <= p <= end`, `1 <= dep <= stack.len()`, and ISA support.
                unsafe { run_number_blocks_impl::<S, Self>(p, base, end, dep, stack, sink, regs) }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn run_member_run<S: DemandSink>(
                p: *const u8,
                base: *const u8,
                end: *const u8,
                m: usize,
                ind: IndentState,
                sink: &mut S,
                regs: S::Regs,
            ) -> (*const u8, usize, IndentState, S::Regs, MemberRunExit) {
                // SAFETY: Caller guarantees `base <= p < end`, `*p == b'"'`, and ISA support.
                unsafe { run_member_run_impl::<S, Self>(p, base, end, m, ind, sink, regs) }
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn parse_entry_with_gaps<S: DemandSink>(
                gap_slice: &[u8],
                rec_lo: usize,
                rec_hi: usize,
                gaps: &mut MemberGaps,
                sink: &mut S,
                opts: ParseOptions,
            ) -> Result<u64, ParseError> {
                parse_core_with_gaps::<S, Self>(gap_slice, rec_lo, rec_hi, gaps, sink, opts)
            }

            #[inline(never)]
            $(#[target_feature(enable = $feat)])?
            unsafe fn validate_ndjson_chunk(
                src: &[u8],
                range: core::ops::Range<usize>,
                file_offset_base: usize,
                gaps: &mut MemberGaps,
                opts: ParseOptions,
                limit: Option<u64>,
                cancel: &dyn CancelToken,
            ) -> (u64, Option<ParseError>) {
                // SAFETY: Caller verified this tier's ISA features are supported.
                unsafe {
                    validate_ndjson_chunk_impl::<Self>(
                        src,
                        range,
                        file_offset_base,
                        gaps,
                        opts,
                        limit,
                        cancel,
                    )
                }
            }
        }
    };
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(test), not(miri))))]
impl_parser_tier!(PortableTier, Portable);

#[cfg(target_arch = "aarch64")]
impl_parser_tier!(NeonTier, Arm64Neon, "neon");

#[cfg(target_arch = "x86_64")]
impl_parser_tier!(X86V2Tier, X86V2, "ssse3,sse4.1,sse4.2,popcnt");

#[cfg(target_arch = "x86_64")]
impl_parser_tier!(
    X86V3Tier,
    X86V3,
    "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq"
);

#[cfg(target_arch = "x86_64")]
impl_parser_tier!(
    X86V4Tier,
    X86V4,
    "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl_parser_tier!(Wasm128Tier, WasmSimd128);

macro_rules! dispatch_parser_tier {
    ($tier:expr, $method:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(test),
            not(miri)
        ))]
        {
            let _ = $tier;
            // SAFETY: `target_feature = "neon"` is enabled at compile time on this aarch64 build.
            unsafe { crate::formats::json::tier::NeonTier::$method($($arg),*) }
        }
        #[cfg(not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(test),
            not(miri)
        )))]
        {
            let tier = $tier.clamp_supported();
            #[cfg(target_arch = "aarch64")]
            if tier == crate::kern::IsaTier::Arm64Neon {
                // SAFETY: `clamp_supported()` verified NEON is supported on this CPU.
                return unsafe { crate::formats::json::tier::NeonTier::$method($($arg),*) };
            }
            #[cfg(target_arch = "x86_64")]
            match tier {
                crate::kern::IsaTier::X86V4 => {
                    // SAFETY: `clamp_supported()` verified AVX-512 support on this CPU.
                    return unsafe { crate::formats::json::tier::X86V4Tier::$method($($arg),*) };
                }
                crate::kern::IsaTier::X86V3 => {
                    // SAFETY: `clamp_supported()` verified AVX2 support on this CPU.
                    return unsafe { crate::formats::json::tier::X86V3Tier::$method($($arg),*) };
                }
                crate::kern::IsaTier::X86V2 => {
                    // SAFETY: `clamp_supported()` verified SSE4.2 + POPCNT support on this CPU.
                    return unsafe { crate::formats::json::tier::X86V2Tier::$method($($arg),*) };
                }
                _ => {}
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if tier == crate::kern::IsaTier::WasmSimd128 {
                // SAFETY: Compiled with `-C target-feature=+simd128`.
                return unsafe { crate::formats::json::tier::Wasm128Tier::$method($($arg),*) };
            }
            let _ = tier;
            // SAFETY: `PortableTier` requires no ISA extensions.
            unsafe { crate::formats::json::tier::PortableTier::$method($($arg),*) }
        }
    }};
}

/// Dispatches cold/allocating JSON sinks, capping x86-64 monomorphizations at `X86V2Tier`
/// (SSE4.2 + POPCNT) instead of instantiating separate AVX2/AVX-512 parser copies.
#[cfg(feature = "__columnar")]
macro_rules! dispatch_parser_tier_cold {
    ($tier:expr, $method:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(test),
            not(miri)
        ))]
        {
            let _ = $tier;
            // SAFETY: `target_feature = "neon"` is enabled at compile time on this aarch64 build.
            unsafe { crate::formats::json::tier::NeonTier::$method($($arg),*) }
        }
        #[cfg(not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(test),
            not(miri)
        )))]
        {
            let tier = $tier.clamp_supported();
            #[cfg(target_arch = "aarch64")]
            if tier == crate::kern::IsaTier::Arm64Neon {
                // SAFETY: `clamp_supported()` verified NEON is supported on this CPU.
                return unsafe { crate::formats::json::tier::NeonTier::$method($($arg),*) };
            }
            #[cfg(target_arch = "x86_64")]
            if matches!(
                tier,
                crate::kern::IsaTier::X86V4
                    | crate::kern::IsaTier::X86V3
                    | crate::kern::IsaTier::X86V2
            ) {
                // SAFETY: `clamp_supported()` verified at least SSE4.2 + POPCNT support on this CPU.
                return unsafe { crate::formats::json::tier::X86V2Tier::$method($($arg),*) };
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if tier == crate::kern::IsaTier::WasmSimd128 {
                // SAFETY: Compiled with `-C target-feature=+simd128`.
                return unsafe { crate::formats::json::tier::Wasm128Tier::$method($($arg),*) };
            }
            let _ = tier;
            // SAFETY: `PortableTier` requires no ISA extensions.
            unsafe { crate::formats::json::tier::PortableTier::$method($($arg),*) }
        }
    }};
}

pub(super) use dispatch_parser_tier;
#[cfg(feature = "__columnar")]
pub(super) use dispatch_parser_tier_cold;
