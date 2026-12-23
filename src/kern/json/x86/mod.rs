//! x86-64 SIMD JSON kernels split by ISA tier: SSE4.2 (`X86V2`), AVX2 (`X86V3`), AVX-512BW (`X86V4`).

mod avx2;
mod avx512;
mod sse;

pub(crate) struct X86V2;
pub(crate) struct X86V3;
pub(crate) struct X86V4;
