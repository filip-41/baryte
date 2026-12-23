use core::arch::wasm32::*;

use super::{JsonKernel, LEAD_MASK, memchr_tail};

pub(crate) struct WasmSimd128;

#[inline(always)]
fn pack64_wasm(m0: v128, m1: v128, m2: v128, m3: v128) -> u64 {
    let b0 = u64::from(u8x16_bitmask(m0));
    let b1 = u64::from(u8x16_bitmask(m1));
    let b2 = u64::from(u8x16_bitmask(m2));
    let b3 = u64::from(u8x16_bitmask(m3));
    b0 | (b1 << 16) | (b2 << 32) | (b3 << 48)
}

macro_rules! pack_eq4_wasm {
    ($v0:expr, $v1:expr, $v2:expr, $v3:expr, $needle:expr) => {{
        let vn = u8x16_splat($needle);
        pack64_wasm(
            u8x16_eq($v0, vn),
            u8x16_eq($v1, vn),
            u8x16_eq($v2, vn),
            u8x16_eq($v3, vn),
        )
    }};
}

impl JsonKernel for WasmSimd128 {
    #[inline(always)]
    unsafe fn scan_string_16(p: *const u8) -> usize {
        // SAFETY: Caller guarantees 16 readable bytes at `p`.
        let v = unsafe { v128_load(p.cast()) };
        let stop = v128_or(
            v128_or(
                u8x16_eq(v, u8x16_splat(b'"')),
                u8x16_eq(v, u8x16_splat(b'\\')),
            ),
            i8x16_lt(v, i8x16_splat(0x20)),
        );
        let m = u32::from(u8x16_bitmask(stop)) | 0x1_0000;
        m.trailing_zeros() as usize
    }

    #[inline(always)]
    unsafe fn scan_non_ws_16(p: *const u8) -> usize {
        // SAFETY: Caller guarantees 16 readable bytes at `p`.
        let v = unsafe { v128_load(p.cast()) };
        let w = v128_or(
            v128_or(
                u8x16_eq(v, u8x16_splat(b' ')),
                u8x16_eq(v, u8x16_splat(b'\n')),
            ),
            v128_or(
                u8x16_eq(v, u8x16_splat(b'\r')),
                u8x16_eq(v, u8x16_splat(b'\t')),
            ),
        );
        let m = ((!u32::from(u8x16_bitmask(w))) & 0xFFFF) | 0x1_0000;
        m.trailing_zeros() as usize
    }

    #[inline(always)]
    unsafe fn all_eq_byte_prefix(p: *const u8, k: usize, b: u8) -> bool {
        // SAFETY: Caller guarantees `k < 32` and 32 readable bytes at `p`.
        unsafe {
            let v0 = v128_load(p.cast());
            let v1 = v128_load(p.add(16).cast());
            let mp = LEAD_MASK.as_ptr().add(32 - k);
            let m0 = v128_load(mp.cast());
            let m1 = v128_load(mp.add(16).cast());
            let vb = u8x16_splat(b);
            let diff = v128_or(
                v128_and(v128_xor(v0, vb), m0),
                v128_and(v128_xor(v1, vb), m1),
            );
            !v128_any_true(diff)
        }
    }

    #[inline(always)]
    unsafe fn scan_number_block_masks(p: *const u8) -> [u64; 7] {
        // SAFETY: Caller guarantees 64 readable bytes at `p`.
        unsafe {
            let v0 = v128_load(p.cast());
            let v1 = v128_load(p.add(16).cast());
            let v2 = v128_load(p.add(32).cast());
            let v3 = v128_load(p.add(48).cast());
            let v0_c = u8x16_splat(b'0');
            let v10 = u8x16_splat(10);
            let dg = pack64_wasm(
                u8x16_lt(u8x16_sub(v0, v0_c), v10),
                u8x16_lt(u8x16_sub(v1, v0_c), v10),
                u8x16_lt(u8x16_sub(v2, v0_c), v10),
                u8x16_lt(u8x16_sub(v3, v0_c), v10),
            );
            [
                dg,
                pack_eq4_wasm!(v0, v1, v2, v3, b'-'),
                pack_eq4_wasm!(v0, v1, v2, v3, b'.'),
                pack_eq4_wasm!(v0, v1, v2, v3, b','),
                pack_eq4_wasm!(v0, v1, v2, v3, b'['),
                pack_eq4_wasm!(v0, v1, v2, v3, b']'),
                pack_eq4_wasm!(v0, v1, v2, v3, b'0'),
            ]
        }
    }

    #[inline(always)]
    unsafe fn scan_ascii_string_64_loop(mut p: *const u8, end: *const u8) -> *const u8 {
        let vq = u8x16_splat(b'"');
        let vbs = u8x16_splat(b'\\');
        let v20 = i8x16_splat(0x20);
        // SAFETY: Loop checks `end.offset_from(p) >= 64` before loading 64 bytes.
        unsafe {
            while end.offset_from(p) >= 64 {
                let v0 = v128_load(p.cast());
                let v1 = v128_load(p.add(16).cast());
                let v2 = v128_load(p.add(32).cast());
                let v3 = v128_load(p.add(48).cast());
                let s0 = v128_or(
                    v128_or(u8x16_eq(v0, vq), u8x16_eq(v0, vbs)),
                    i8x16_lt(v0, v20),
                );
                let s1 = v128_or(
                    v128_or(u8x16_eq(v1, vq), u8x16_eq(v1, vbs)),
                    i8x16_lt(v1, v20),
                );
                let s2 = v128_or(
                    v128_or(u8x16_eq(v2, vq), u8x16_eq(v2, vbs)),
                    i8x16_lt(v2, v20),
                );
                let s3 = v128_or(
                    v128_or(u8x16_eq(v3, vq), u8x16_eq(v3, vbs)),
                    i8x16_lt(v3, v20),
                );
                let any = v128_or(v128_or(s0, s1), v128_or(s2, s3));
                if v128_any_true(any) {
                    return p.add(pack64_wasm(s0, s1, s2, s3).trailing_zeros() as usize);
                }
                p = p.add(64);
            }
        }
        p
    }

    #[inline(always)]
    unsafe fn memchr_delim(src: &[u8], delim: u8) -> Option<usize> {
        let vd = u8x16_splat(delim);
        let len = src.len();
        let ptr = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: Loop checks `i + 64 <= len` / `i + 16 <= len` before loading.
        unsafe {
            while i + 64 <= len {
                let m0 = u8x16_eq(v128_load(ptr.add(i).cast()), vd);
                let m1 = u8x16_eq(v128_load(ptr.add(i + 16).cast()), vd);
                let m2 = u8x16_eq(v128_load(ptr.add(i + 32).cast()), vd);
                let m3 = u8x16_eq(v128_load(ptr.add(i + 48).cast()), vd);
                let any = v128_or(v128_or(m0, m1), v128_or(m2, m3));
                if v128_any_true(any) {
                    return Some(i + pack64_wasm(m0, m1, m2, m3).trailing_zeros() as usize);
                }
                i += 64;
            }
            while i + 16 <= len {
                let m = u8x16_bitmask(u8x16_eq(v128_load(ptr.add(i).cast()), vd));
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
                i += 16;
            }
        }
        memchr_tail(src, i, delim)
    }
}
