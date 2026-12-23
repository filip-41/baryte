use super::{JsonKernel, memchr_delim_swar, string_stop_bytes_8};

pub(crate) struct Portable;

impl JsonKernel for Portable {
    #[inline(always)]
    unsafe fn scan_string_16(p: *const u8) -> usize {
        // SAFETY: Caller guarantees 16 readable bytes at `p`.
        unsafe {
            let mut i = 0;
            while i < 16 {
                let b = *p.add(i);
                if b == b'"' || b == b'\\' || !(0x20..0x80).contains(&b) {
                    return i;
                }
                i += 1;
            }
            16
        }
    }

    #[inline(always)]
    unsafe fn scan_non_ws_16(p: *const u8) -> usize {
        // SAFETY: Caller guarantees 16 readable bytes at `p`.
        unsafe {
            let mut i = 0;
            while i < 16 {
                if !matches!(*p.add(i), b' ' | b'\t' | b'\n' | b'\r') {
                    return i;
                }
                i += 1;
            }
            16
        }
    }

    #[inline(always)]
    unsafe fn all_eq_byte_prefix(p: *const u8, k: usize, b: u8) -> bool {
        // SAFETY: Caller guarantees `k < 32` and 32 readable bytes at `p`.
        unsafe {
            let mut i = 0;
            while i < k {
                if *p.add(i) != b {
                    return false;
                }
                i += 1;
            }
            true
        }
    }

    #[inline(always)]
    unsafe fn scan_number_block_masks(p: *const u8) -> [u64; 7] {
        let (mut dg, mut mi, mut dot, mut comma, mut open, mut close, mut zero) =
            (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        // SAFETY: Caller guarantees 64 readable bytes at `p`.
        unsafe {
            let mut i = 0usize;
            while i < 64 {
                let b = *p.add(i);
                let bit = 1u64 << i;
                if b.wrapping_sub(b'0') < 10 {
                    dg |= bit;
                    if b == b'0' {
                        zero |= bit;
                    }
                } else {
                    match b {
                        b'-' => mi |= bit,
                        b'.' => dot |= bit,
                        b',' => comma |= bit,
                        b'[' => open |= bit,
                        b']' => close |= bit,
                        _ => {}
                    }
                }
                i += 1;
            }
        }
        [dg, mi, dot, comma, open, close, zero]
    }

    #[inline(always)]
    unsafe fn scan_ascii_string_64_loop(mut p: *const u8, end: *const u8) -> *const u8 {
        // SAFETY: Loop checks `end.offset_from(p) >= 8` before 8-byte unaligned loads.
        unsafe {
            while end.offset_from(p) >= 8 {
                let m = string_stop_bytes_8(p.cast::<u64>().read_unaligned());
                if m != 0 {
                    return p.add((m.trailing_zeros() >> 3) as usize);
                }
                p = p.add(8);
            }
        }
        p
    }

    #[inline(always)]
    unsafe fn memchr_delim(src: &[u8], delim: u8) -> Option<usize> {
        memchr_delim_swar(src, delim)
    }
}
