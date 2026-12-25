//! SIMD-accelerated byte scanning kernels for JSON string escaping and RFC 4180 CSV quoting.
//!
//! Scans 64-byte and 16-byte chunks via ARM64 NEON, x86-64 SSE2, or WebAssembly SIMD128, with an
//! 8-byte SWAR + scalar tail so no load ever reads past `bytes.len()`.

#[inline(always)]
const fn has_zero(x: u64) -> u64 {
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
}

#[inline(always)]
const fn splat64(b: u8) -> u64 {
    u64::from_ne_bytes([b; 8])
}

macro_rules! swar_scan {
    ($name:ident, $arg:ident, |$w:ident, $a:ident| $wm:expr, |$c:ident, $ca:ident| $bp:expr) => {
        #[inline]
        fn $name(bytes: &[u8], $arg: u8, mut i: usize) -> usize {
            let (len, $a) = (bytes.len(), $arg);
            while i + 8 <= len {
                let $w = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
                let m: u64 = $wm;
                if m != 0 {
                    return i + (m.trailing_zeros() >> 3) as usize;
                }
                i += 8;
            }
            let $ca = $arg;
            while i < len {
                let $c = bytes[i];
                if $bp {
                    return i;
                }
                i += 1;
            }
            len
        }
    };
}

/// 8-byte SWAR JSON ASCII stop check (`< 0x20`, `>= 0x7F`, `q`, `'\\'`) for `q in 0x20..=0x3F`
/// (covers both `'"'` and `'\''`). XORing `q ^ 0x20` (`< 0x20`) keeps `[0x00..=0x1F]` in
/// `[0x00..=0x1F]`, maps `q -> 0x20`, and keeps all other clean bytes in `[0x21..=0x7E]`.
#[inline(always)]
const fn json_ascii_stop_fused_8(w: u64, q: u8) -> u64 {
    let lt32_or_q = (w ^ splat64(q ^ 0x20)).wrapping_sub(0x2121_2121_2121_2121);
    let bs = (w ^ 0x5C5C_5C5C_5C5C_5C5C).wrapping_sub(0x0101_0101_0101_0101);
    let hi_or_del = w | w.wrapping_add(0x0101_0101_0101_0101);
    (hi_or_del | lt32_or_q | bs) & 0x8080_8080_8080_8080
}

/// 8-byte SWAR JSON UTF-8 stop check (`< 0x20`, `0x7F`, `q`, `'\\'`; `>= 0x80` are clean) for
/// `q in 0x20..=0x3F`. Every clean byte — including all `>= 0x80` high bytes — produces zero
/// borrow into higher lanes, and `& !w & 0x8080...` masks out bit 7 on `>= 0x80` lanes.
#[inline(always)]
const fn json_utf8_stop_fused_8(w: u64, q: u8) -> u64 {
    let is_ascii = !w & 0x8080_8080_8080_8080;
    let lt32_or_q = (w ^ splat64(q ^ 0x20)).wrapping_sub(0x2121_2121_2121_2121);
    let bs = (w ^ 0x5C5C_5C5C_5C5C_5C5C).wrapping_sub(0x0101_0101_0101_0101);
    let del = (w ^ 0x7F7F_7F7F_7F7F_7F7F).wrapping_sub(0x0101_0101_0101_0101);
    (lt32_or_q | bs | del) & is_ascii
}

// Clean bytes produce zero borrow/carry into higher lanes, so the lowest MSB is the exact match.
swar_scan!(
    json_ascii_swar,
    q,
    |w, q| if (q & 0xE0) == 0x20 {
        json_ascii_stop_fused_8(w, q)
    } else {
        ((w | w.wrapping_add(0x0101_0101_0101_0101)
            | w.wrapping_sub(0x2020_2020_2020_2020)
            | (w ^ 0x5C5C_5C5C_5C5C_5C5C).wrapping_sub(0x0101_0101_0101_0101))
            & 0x8080_8080_8080_8080)
            | has_zero(w ^ splat64(q))
    },
    |c, q| !(0x20..0x7F).contains(&c) || c == q || c == b'\\'
);
swar_scan!(
    json_utf8_swar,
    q,
    |w, q| if (q & 0xE0) == 0x20 {
        json_utf8_stop_fused_8(w, q)
    } else {
        let is_ascii = !w & 0x8080_8080_8080_8080;
        let lt32 = w.wrapping_sub(0x2020_2020_2020_2020);
        let bs = (w ^ 0x5C5C_5C5C_5C5C_5C5C).wrapping_sub(0x0101_0101_0101_0101);
        let del = (w ^ 0x7F7F_7F7F_7F7F_7F7F).wrapping_sub(0x0101_0101_0101_0101);
        ((lt32 | bs | del) & is_ascii) | has_zero(w ^ splat64(q))
    },
    |c, q| c < 0x20 || c == 0x7F || c == q || c == b'\\'
);
swar_scan!(
    csv_special_swar,
    d,
    |w, d| has_zero(w ^ splat64(d))
        | has_zero(w ^ splat64(b'"'))
        | has_zero(w ^ splat64(b'\n'))
        | has_zero(w ^ splat64(b'\r')),
    |c, d| c == d || c == b'"' || c == b'\n' || c == b'\r'
);

#[cfg(target_arch = "aarch64")]
mod simd {
    use core::arch::aarch64::*;

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn first(m: uint8x16_t) -> usize {
        // SAFETY: NEON verified by caller; `m` has 0xFF in matching lanes and 0x00 elsewhere.
        unsafe {
            let bits = vshrn_n_u16::<4>(vreinterpretq_u16_u8(m));
            (vget_lane_u64::<0>(vreinterpret_u64_u8(bits)).trailing_zeros() >> 2) as usize
        }
    }

    macro_rules! scan_fn {
        ($name:ident, $arg:ident, $swar:ident, |$v:ident| $mask:expr) => {
            #[cfg_attr(target_feature = "neon", inline)]
            #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
            pub(super) unsafe fn $name(bytes: &[u8], $arg: u8) -> usize {
                let (len, ptr, mut i) = (bytes.len(), bytes.as_ptr(), 0usize);
                // SAFETY: All `vld1q_u8` loads are bounded by `i + 64 <= len` / `i + 16 <= len`.
                unsafe {
                    while i + 64 <= len {
                        let m = [0usize, 16, 32, 48].map(|o| {
                            let $v = vld1q_u8(ptr.add(i + o));
                            $mask
                        });
                        if vmaxvq_u8(vorrq_u8(vorrq_u8(m[0], m[1]), vorrq_u8(m[2], m[3]))) != 0 {
                            for (k, mk) in m.into_iter().enumerate() {
                                if vmaxvq_u8(mk) != 0 {
                                    return i + k * 16 + first(mk);
                                }
                            }
                        }
                        i += 64;
                    }
                    while i + 16 <= len {
                        let $v = vld1q_u8(ptr.add(i));
                        let m = $mask;
                        if vmaxvq_u8(m) != 0 {
                            return i + first(m);
                        }
                        i += 16;
                    }
                }
                super::$swar(bytes, $arg, i)
            }
        };
    }

    scan_fn!(json_ascii, q, json_ascii_swar, |v| {
        // `(v + 1) as i8 < 0x21` iff `v < 0x20 || v >= 0x7F`.
        let lh = vcltq_s8(
            vreinterpretq_s8_u8(vaddq_u8(v, vdupq_n_u8(1))),
            vdupq_n_s8(0x21),
        );
        vorrq_u8(
            vorrq_u8(lh, vceqq_u8(v, vdupq_n_u8(q))),
            vceqq_u8(v, vdupq_n_u8(b'\\')),
        )
    });
    scan_fn!(json_utf8, q, json_utf8_swar, |v| {
        let a = vorrq_u8(vcltq_u8(v, vdupq_n_u8(0x20)), vceqq_u8(v, vdupq_n_u8(0x7F)));
        vorrq_u8(
            a,
            vorrq_u8(vceqq_u8(v, vdupq_n_u8(q)), vceqq_u8(v, vdupq_n_u8(b'\\'))),
        )
    });
    scan_fn!(csv_special, d, csv_special_swar, |v| {
        let a = vorrq_u8(vceqq_u8(v, vdupq_n_u8(d)), vceqq_u8(v, vdupq_n_u8(b'"')));
        vorrq_u8(
            a,
            vorrq_u8(
                vceqq_u8(v, vdupq_n_u8(b'\n')),
                vceqq_u8(v, vdupq_n_u8(b'\r')),
            ),
        )
    });
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use core::arch::x86_64::*;

    macro_rules! scan_fn {
        ($name:ident, $arg:ident, $swar:ident, |$v:ident| $mask:expr) => {
            #[inline]
            pub(super) unsafe fn $name(bytes: &[u8], $arg: u8) -> usize {
                let (len, ptr, mut i) = (bytes.len(), bytes.as_ptr(), 0usize);
                // SAFETY: SSE2 is baseline on x86_64; loads are bounded by `i + 64 <= len` / `i + 16 <= len`.
                unsafe {
                    while i + 64 <= len {
                        let m = [0usize, 16, 32, 48].map(|o| {
                            let $v = _mm_loadu_si128(ptr.add(i + o).cast());
                            $mask
                        });
                        if _mm_movemask_epi8(_mm_or_si128(
                            _mm_or_si128(m[0], m[1]),
                            _mm_or_si128(m[2], m[3]),
                        )) != 0
                        {
                            for (k, mk) in m.into_iter().enumerate() {
                                let b = _mm_movemask_epi8(mk) as u32;
                                if b != 0 {
                                    return i + k * 16 + b.trailing_zeros() as usize;
                                }
                            }
                        }
                        i += 64;
                    }
                    while i + 16 <= len {
                        let $v = _mm_loadu_si128(ptr.add(i).cast());
                        let b = _mm_movemask_epi8($mask) as u32;
                        if b != 0 {
                            return i + b.trailing_zeros() as usize;
                        }
                        i += 16;
                    }
                }
                super::$swar(bytes, $arg, i)
            }
        };
    }

    scan_fn!(json_ascii, q, json_ascii_swar, |v| {
        let lh = _mm_cmplt_epi8(_mm_add_epi8(v, _mm_set1_epi8(1)), _mm_set1_epi8(0x21));
        _mm_or_si128(
            _mm_or_si128(lh, _mm_cmpeq_epi8(v, _mm_set1_epi8(q as i8))),
            _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\' as i8)),
        )
    });
    scan_fn!(json_utf8, q, json_utf8_swar, |v| {
        let a = _mm_or_si128(
            _mm_cmpeq_epi8(_mm_subs_epu8(v, _mm_set1_epi8(0x1F)), _mm_setzero_si128()),
            _mm_cmpeq_epi8(v, _mm_set1_epi8(0x7F)),
        );
        _mm_or_si128(
            a,
            _mm_or_si128(
                _mm_cmpeq_epi8(v, _mm_set1_epi8(q as i8)),
                _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\' as i8)),
            ),
        )
    });
    scan_fn!(csv_special, d, csv_special_swar, |v| {
        let a = _mm_or_si128(
            _mm_cmpeq_epi8(v, _mm_set1_epi8(d as i8)),
            _mm_cmpeq_epi8(v, _mm_set1_epi8(b'"' as i8)),
        );
        _mm_or_si128(
            a,
            _mm_or_si128(
                _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\n' as i8)),
                _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\r' as i8)),
            ),
        )
    });
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd {
    use core::arch::wasm32::*;

    macro_rules! scan_fn {
        ($name:ident, $arg:ident, $swar:ident, |$v:ident| $mask:expr) => {
            #[inline]
            pub(super) unsafe fn $name(bytes: &[u8], $arg: u8) -> usize {
                let (len, ptr, mut i) = (bytes.len(), bytes.as_ptr(), 0usize);
                while i + 16 <= len {
                    // SAFETY: `i + 16 <= len` bounds the 16-byte unaligned load inside `bytes`.
                    let $v = unsafe { v128_load(ptr.add(i).cast()) };
                    let m = u8x16_bitmask($mask);
                    if m != 0 {
                        return i + m.trailing_zeros() as usize;
                    }
                    i += 16;
                }
                super::$swar(bytes, $arg, i)
            }
        };
    }

    scan_fn!(json_ascii, q, json_ascii_swar, |v| {
        let lh = i8x16_lt(i8x16_add(v, u8x16_splat(1)), u8x16_splat(0x21));
        v128_or(
            v128_or(lh, u8x16_eq(v, u8x16_splat(q))),
            u8x16_eq(v, u8x16_splat(b'\\')),
        )
    });
    scan_fn!(json_utf8, q, json_utf8_swar, |v| {
        let a = v128_or(
            u8x16_lt(v, u8x16_splat(0x20)),
            u8x16_eq(v, u8x16_splat(0x7F)),
        );
        v128_or(
            a,
            v128_or(u8x16_eq(v, u8x16_splat(q)), u8x16_eq(v, u8x16_splat(b'\\'))),
        )
    });
    scan_fn!(csv_special, d, csv_special_swar, |v| {
        let a = v128_or(u8x16_eq(v, u8x16_splat(d)), u8x16_eq(v, u8x16_splat(b'"')));
        v128_or(
            a,
            v128_or(
                u8x16_eq(v, u8x16_splat(b'\n')),
                u8x16_eq(v, u8x16_splat(b'\r')),
            ),
        )
    });
}

macro_rules! dispatch_scan {
    ($fn_name:ident, $swar:ident, $bytes:expr, $arg:expr) => {{
        let (bytes, arg) = ($bytes, $arg);
        #[cfg(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        if bytes.len() >= 16 {
            // SAFETY: SIMD tier is statically enabled on this target.
            return unsafe { simd::$fn_name(bytes, arg) };
        }
        #[cfg(all(target_arch = "aarch64", not(target_feature = "neon")))]
        if bytes.len() >= 16 && crate::kern::detect_tier() == crate::kern::IsaTier::Arm64Neon {
            // SAFETY: NEON verified by `detect_tier()`.
            return unsafe { simd::$fn_name(bytes, arg) };
        }
        $swar(bytes, arg, 0)
    }};
}

/// Returns the index of the first byte `< 0x20`, `>= 0x7F`, `quote`, or `b'\\'`, or `bytes.len()`.
#[inline]
#[must_use]
pub(crate) fn find_json_escape_ascii(bytes: &[u8], quote: u8) -> usize {
    dispatch_scan!(json_ascii, json_ascii_swar, bytes, quote)
}

/// Returns the index of the first byte `< 0x20`, `== 0x7F`, `quote`, or `b'\\'`, or `bytes.len()`.
#[inline]
#[must_use]
pub(crate) fn find_json_escape_utf8(bytes: &[u8], quote: u8) -> usize {
    dispatch_scan!(json_utf8, json_utf8_swar, bytes, quote)
}

/// Returns the index of the first byte matching `delim`, `b'"'`, `b'\n'`, or `b'\r'`, or `bytes.len()`.
#[cfg_attr(not(feature = "fmt-csv"), allow(dead_code))]
#[inline]
#[must_use]
pub(crate) fn find_csv_special(bytes: &[u8], delim: u8) -> usize {
    dispatch_scan!(csv_special, csv_special_swar, bytes, delim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_json_escape_exhaustive_pairs_all_lanes() {
        for q in *b"\"'`" {
            let is_ascii_stop = |b: u8| !(0x20..0x7F).contains(&b) || b == q || b == b'\\';
            let is_utf8_stop = |b: u8| b < 0x20 || b == 0x7F || b == q || b == b'\\';

            // Single-byte check at every lane 0..8.
            for lane in 0..8usize {
                for b in 0u8..=255 {
                    let mut buf = [b'a'; 8];
                    buf[lane] = b;
                    let wa = if is_ascii_stop(b) { lane } else { 8 };
                    let wu = if is_utf8_stop(b) { lane } else { 8 };
                    assert_eq!(
                        json_ascii_swar(&buf, q, 0),
                        wa,
                        "ascii q=0x{q:02x} lane={lane} b=0x{b:02x}"
                    );
                    assert_eq!(
                        json_utf8_swar(&buf, q, 0),
                        wu,
                        "utf8 q=0x{q:02x} lane={lane} b=0x{b:02x}"
                    );
                }
            }

            // Exhaustive 65,536 adjacent `(prev, cur)` pairs across every lane pair `(lane, lane + 1)`
            // natively; representative boundary set under Miri so CI stays under a minute.
            #[cfg(miri)]
            let pair_bytes: &[u8] = &[
                0x00, 0x01, 0x1F, 0x20, b'"', b'\'', b'\\', b'`', b'a', 0x7E, 0x7F, 0x80, 0xFF,
            ];
            #[cfg(not(miri))]
            let pair_bytes: [u8; 256] = core::array::from_fn(|i| i as u8);
            for lane in 0..7usize {
                for &prev in pair_bytes.iter() {
                    let prev_a = is_ascii_stop(prev);
                    let prev_u = is_utf8_stop(prev);
                    for &cur in pair_bytes.iter() {
                        let mut buf = [b'a'; 8];
                        buf[lane] = prev;
                        buf[lane + 1] = cur;
                        let wa = if prev_a {
                            lane
                        } else if is_ascii_stop(cur) {
                            lane + 1
                        } else {
                            8
                        };
                        let wu = if prev_u {
                            lane
                        } else if is_utf8_stop(cur) {
                            lane + 1
                        } else {
                            8
                        };
                        assert_eq!(
                            json_ascii_swar(&buf, q, 0),
                            wa,
                            "ascii q=0x{q:02x} lane={lane} prev=0x{prev:02x} cur=0x{cur:02x}"
                        );
                        assert_eq!(
                            json_utf8_swar(&buf, q, 0),
                            wu,
                            "utf8 q=0x{q:02x} lane={lane} prev=0x{prev:02x} cur=0x{cur:02x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exhaustive_byte_and_position_sweep() {
        #[cfg(miri)]
        let sweep_bytes: &[u8] = &[
            0x00, 0x01, b'\n', b'\r', 0x1F, 0x20, b'"', b',', b'\\', b'a', 0x7E, 0x7F, 0x80, 0xFF,
        ];
        #[cfg(not(miri))]
        let sweep_bytes: [u8; 256] = core::array::from_fn(|i| i as u8);
        for len in [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 130] {
            let mut buf = alloc::vec![b'a'; len];
            assert_eq!(find_json_escape_ascii(&buf, b'"'), len);
            assert_eq!(find_json_escape_utf8(&buf, b'"'), len);
            assert_eq!(find_csv_special(&buf, b','), len);
            for pos in [0, 7, 8, 15, 16, 31, 48, 63, 64, len.saturating_sub(1)] {
                if pos >= len {
                    continue;
                }
                for &b in sweep_bytes.iter() {
                    buf[pos] = b;
                    let wa = if !(0x20..0x7F).contains(&b) || b == b'"' || b == b'\\' {
                        pos
                    } else {
                        len
                    };
                    let wu = if b < 0x20 || b == 0x7F || b == b'"' || b == b'\\' {
                        pos
                    } else {
                        len
                    };
                    let wc = if b == b',' || b == b'"' || b == b'\n' || b == b'\r' {
                        pos
                    } else {
                        len
                    };
                    assert_eq!(
                        (
                            find_json_escape_ascii(&buf, b'"'),
                            json_ascii_swar(&buf, b'"', 0)
                        ),
                        (wa, wa)
                    );
                    assert_eq!(
                        (
                            find_json_escape_utf8(&buf, b'"'),
                            json_utf8_swar(&buf, b'"', 0)
                        ),
                        (wu, wu)
                    );
                    assert_eq!(
                        (
                            find_csv_special(&buf, b','),
                            csv_special_swar(&buf, b',', 0)
                        ),
                        (wc, wc)
                    );
                }
                buf[pos] = b'a';
            }
        }
    }
}
