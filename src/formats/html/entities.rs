//! WHATWG HTML5 named and numeric character reference decoding (`no_std + alloc`, zero `unsafe`).
//!
//! Uses a static sorted-child trie compiled from WHATWG `entities.json` covering all 2,231 named
//! character references (including the 106 legacy semicolon-less references and two-codepoint
//! expansions) alongside full numeric + Windows-1252 C1 replacement decoding per WHATWG §13.2.5.77–84.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

static ENTITY_NODES: &[u8] = include_bytes!("entities/nodes.bin");
static ENTITY_ROOT: &[u8] = include_bytes!("entities/root.bin");
static ENTITY_TERMINALS: &[u8] = include_bytes!("entities/terminals.bin");
static ENTITY_OFFSETS: &[u8] = include_bytes!("entities/offsets.bin");
static ENTITY_TEXT: &[u8] = include_bytes!("entities/text.bin");

/// WHATWG §13.2.5.80 numeric character reference replacement table for C1 controls `0x80..=0x9F`.
static WIN1252_C1: [u16; 32] = [
    0x20AC, 0x0000, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, // 0x80..0x87
    0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x0000, 0x017D, 0x0000, // 0x88..0x8F
    0x0000, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, // 0x90..0x97
    0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x0000, 0x017E, 0x0178, // 0x98..0x9F
];

#[inline(always)]
fn read_u32_le(slice: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

#[inline(always)]
fn read_u16_le(slice: &[u8], idx: usize) -> u16 {
    let off = idx * 2;
    u16::from_le_bytes([slice[off], slice[off + 1]])
}

#[inline(always)]
fn trie_step(w: u32, ch: u8) -> (usize, u32) {
    let count = ((w >> 7) & 63) as usize;
    if count == 0 {
        return (0, 0);
    }
    let mut lo = (w >> 13) as usize;
    if count == 1 {
        let cw = read_u32_le(ENTITY_NODES, lo);
        if (cw & 127) as u8 == ch {
            return (lo, cw);
        }
        return (0, 0);
    }
    let mut hi = lo + count;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        let cw = read_u32_le(ENTITY_NODES, mid);
        let c = (cw & 127) as u8;
        if c == ch {
            return (mid, cw);
        }
        if c < ch {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    (0, 0)
}

/// Finds the longest matching WHATWG HTML5 named character reference starting at `input[0]`
/// (immediately after `&`). Returns `(utf8_replacement, bytes_consumed)` or `None`.
#[inline]
pub(crate) fn match_named_entity(input: &[u8]) -> Option<(&'static [u8], usize)> {
    let &first = input.first()?;
    if first >= 0x80 {
        return None;
    }
    let mut node = ENTITY_ROOT[first as usize] as usize;
    if node == 0 {
        return None;
    }
    let mut w = read_u32_le(ENTITY_NODES, node);
    let mut best_val = 0usize;
    let mut best_len = 0usize;
    let mut i = 1usize;
    while i < input.len() {
        let (next_node, next_w) = trie_step(w, input[i]);
        if next_node == 0 {
            break;
        }
        node = next_node;
        w = next_w;
        i += 1;
        let term = read_u16_le(ENTITY_TERMINALS, node) as usize;
        if term != 0 {
            best_val = term;
            best_len = i;
        }
    }
    if best_val == 0 {
        return None;
    }
    let lo = read_u16_le(ENTITY_OFFSETS, best_val - 1) as usize;
    let hi = read_u16_le(ENTITY_OFFSETS, best_val) as usize;
    Some((&ENTITY_TEXT[lo..hi], best_len))
}

/// Result of decoding one character reference starting at `&`.
pub(crate) struct DecodedRef {
    /// Decoded UTF-8 bytes (`len` bytes valid; `0` means no replacement — emit raw bytes verbatim).
    pub(crate) buf: [u8; 8],
    /// Number of valid UTF-8 bytes in `buf` (`0` = literal raw span).
    pub(crate) len: usize,
    /// Total input bytes consumed starting from `&`.
    pub(crate) consumed: usize,
}

/// Decodes a character reference whose `&` sits at `input[0]`.
/// When `in_attr` is `true`, enforces the WHATWG §13.2.5.79 ambiguous-ampersand rule for legacy
/// semicolon-less references followed by `=` or an ASCII alphanumeric.
pub(crate) fn decode_char_ref(input: &[u8], in_attr: bool) -> DecodedRef {
    debug_assert_eq!(input.first(), Some(&b'&'));
    let rest = &input[1..];
    let Some(&first) = rest.first() else {
        return DecodedRef {
            buf: [0; 8],
            len: 0,
            consumed: 1,
        };
    };

    if first == b'#' {
        return decode_numeric_ref(rest);
    }
    if !first.is_ascii_alphanumeric() {
        return DecodedRef {
            buf: [0; 8],
            len: 0,
            consumed: 1,
        };
    }

    if let Some((text, n)) = match_named_entity(rest) {
        let ended_semi = rest[n - 1] == b';';
        if !ended_semi
            && in_attr
            && let Some(&next) = rest.get(n)
            && (next == b'=' || next.is_ascii_alphanumeric())
        {
            return DecodedRef {
                buf: [0; 8],
                len: 0,
                consumed: 1 + n,
            };
        }
        let mut buf = [0u8; 8];
        buf[..text.len()].copy_from_slice(text);
        return DecodedRef {
            buf,
            len: text.len(),
            consumed: 1 + n,
        };
    }

    DecodedRef {
        buf: [0; 8],
        len: 0,
        consumed: 1,
    }
}

fn decode_numeric_ref(rest_after_amp: &[u8]) -> DecodedRef {
    let mut i = 1usize; // skip '#'
    let hex = rest_after_amp
        .get(i)
        .is_some_and(|&b| b == b'x' || b == b'X');
    if hex {
        i += 1;
    }
    let digit_start = i;
    let mut code: u32 = 0;
    while i < rest_after_amp.len() {
        let b = rest_after_amp[i];
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' if hex => (b - b'a' + 10) as u32,
            b'A'..=b'F' if hex => (b - b'A' + 10) as u32,
            _ => break,
        };
        code = code
            .saturating_mul(if hex { 16 } else { 10 })
            .saturating_add(d)
            .min(0x11_0000);
        i += 1;
    }
    if i == digit_start {
        return DecodedRef {
            buf: [0; 8],
            len: 0,
            consumed: 1 + i,
        };
    }
    if rest_after_amp.get(i) == Some(&b';') {
        i += 1;
    }
    let mapped = match code {
        0 | 0xD800..=0xDFFF | 0x11_0000.. => 0xFFFD,
        0x80..=0x9F => {
            let rep = WIN1252_C1[(code - 0x80) as usize];
            if rep != 0 { u32::from(rep) } else { code }
        }
        c => c,
    };
    let ch = char::from_u32(mapped).unwrap_or('\u{FFFD}');
    let mut buf = [0u8; 8];
    let len = ch.encode_utf8(&mut buf).len();
    DecodedRef {
        buf,
        len,
        consumed: 1 + i,
    }
}

/// Decodes all character references, CRLF/CR normalization, and NUL handling in `src` into `out`.
pub(crate) fn decode_entities_into(src: &[u8], in_attr: bool, out: &mut Vec<u8>) {
    let mut i = 0;
    while i < src.len() {
        let next = memchr::memchr3(b'&', b'\r', b'\0', &src[i..]);
        let stop = next.map_or(src.len(), |off| i + off);
        if stop > i {
            out.extend_from_slice(&src[i..stop]);
            i = stop;
            if i >= src.len() {
                break;
            }
        }
        match src[i] {
            b'&' => {
                let r = decode_char_ref(&src[i..], in_attr);
                if r.len > 0 {
                    out.extend_from_slice(&r.buf[..r.len]);
                } else {
                    out.extend_from_slice(&src[i..i + r.consumed]);
                }
                i += r.consumed;
            }
            b'\r' => {
                out.push(b'\n');
                i += if src.get(i + 1) == Some(&b'\n') { 2 } else { 1 };
            }
            b'\0' => {
                out.extend_from_slice("\u{FFFD}".as_bytes());
                i += 1;
            }
            _ => unreachable!(),
        }
    }
}
