//! `no_std + alloc` encodings (hex, Base64/Base64URL, RFC 3986 URL, HTML escape) and compact
//! zero-dependency cryptographic/hash digests (SHA-256, MD5, FNV-1a 64).

use alloc::string::String;
use alloc::vec::Vec;
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE, URL_SAFE_NO_PAD};

use crate::model::columnar::{ColumnData, ColumnVector, LogicalType};

use super::{EvalContext, eval_bytes_rows, eval_flat_rows, req_bytes, req_str, row_bytes, row_i64};
use crate::engine::EngineError;
use crate::engine::filter::{ErrorPolicy, EvalErrorCode};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

pub(crate) fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX_LOWER[(b >> 4) as usize] as char);
        out.push(HEX_LOWER[(b & 0x0f) as usize] as char);
    }
    out
}

#[inline]
const fn hex_nib(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub(crate) fn hex_decode_bytes(b: &[u8]) -> Result<Vec<u8>, &'static str> {
    if !b.len().is_multiple_of(2) {
        return Err("hex_decode requires even-length hex string");
    }
    let mut out = Vec::with_capacity(b.len() / 2);
    for ch in b.chunks_exact(2) {
        let (Some(hi), Some(lo)) = (hex_nib(ch[0]), hex_nib(ch[1])) else {
            return Err("hex_decode: invalid hex character");
        };
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

pub(crate) fn url_encode_bytes(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    for &ch in b {
        if ch.is_ascii_alphanumeric() || matches!(ch, b'-' | b'_' | b'.' | b'~') {
            out.push(ch);
        } else {
            out.extend_from_slice(&[
                b'%',
                HEX_UPPER[(ch >> 4) as usize],
                HEX_UPPER[(ch & 0x0f) as usize],
            ]);
        }
    }
    out
}

pub(crate) fn url_decode_bytes(b: &[u8]) -> Option<Vec<u8>> {
    let (mut dec, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        if b[i] == b'%' {
            if i + 2 >= b.len() {
                return None;
            }
            dec.push((hex_nib(b[i + 1])? << 4) | hex_nib(b[i + 2])?);
            i += 3;
        } else {
            dec.push(b[i]);
            i += 1;
        }
    }
    core::str::from_utf8(&dec).ok()?;
    Some(dec)
}

pub(crate) fn html_escape_str(s: &str, apos: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str(apos),
            _ => out.push(ch),
        }
    }
    out
}

fn eval_bytes_fn(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    ty: LogicalType,
    mut f: impl FnMut(&[u8]) -> Result<Vec<u8>, EvalErrorCode>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, ty, |r| f(req_bytes(&a[0], r)?))
}

fn eval_str_fn(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    ty: LogicalType,
    mut f: impl FnMut(&str) -> Result<Vec<u8>, EvalErrorCode>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, ty, |r| f(req_str(&a[0], r)?))
}

pub(super) fn eval_to_hex(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        if let Some(b) = row_bytes(&a[0], r) {
            Ok(bytes_to_hex(b).into_bytes())
        } else if let Some(i) = row_i64(&a[0], r) {
            Ok(alloc::format!("{i:x}").into_bytes())
        } else {
            Err(EvalErrorCode::TypeMismatch)
        }
    })
}

builtin_fns! {
    pub(super) eval_bytes_fn;
    eval_base64_encode => (LogicalType::Utf8, |b| Ok(STANDARD.encode(b).into_bytes())),
    eval_base64url_encode => (LogicalType::Utf8, |b| Ok(URL_SAFE_NO_PAD.encode(b).into_bytes())),
    eval_url_encode => (LogicalType::Utf8, |b| Ok(url_encode_bytes(b))),
    eval_sha256 => (LogicalType::Utf8, |b| Ok(bytes_to_hex(&sha256_bytes(b)).into_bytes())),
    eval_md5 => (LogicalType::Utf8, |b| Ok(bytes_to_hex(&md5_bytes(b)).into_bytes())),
}

builtin_fns! {
    pub(super) eval_str_fn;
    eval_from_hex => (LogicalType::Binary, |s| hex_decode_bytes(s.as_bytes()).map_err(|_| EvalErrorCode::InvalidCast)),
    eval_base64_decode => (LogicalType::Binary, |s| STANDARD.decode(s).map_err(|_| EvalErrorCode::InvalidCast)),
    eval_base64url_decode => (LogicalType::Binary, |s| {
        URL_SAFE_NO_PAD
            .decode(s)
            .or_else(|_| URL_SAFE.decode(s))
            .map_err(|_| EvalErrorCode::InvalidCast)
    }),
    eval_url_decode => (LogicalType::Utf8, |s| url_decode_bytes(s.as_bytes()).ok_or(EvalErrorCode::InvalidCast)),
    eval_html_escape => (LogicalType::Utf8, |s| Ok(html_escape_str(s, "&#x27;").into_bytes())),
}

/// Shared Merkle-Damgard 64-byte block padding and compression driver for SHA-256 and MD5.
fn md_pad_and_compress(data: &[u8], be_len: bool, mut compress: impl FnMut(&[u8; 64])) {
    let mut chunks = data.chunks_exact(64);
    for ch in &mut chunks {
        compress(ch.try_into().unwrap());
    }
    let (rem, mut tail) = (chunks.remainder(), [0u8; 128]);
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total = if rem.len() < 56 { 64 } else { 128 };
    let bits = (data.len() as u64).wrapping_mul(8);
    let len_bytes = if be_len {
        bits.to_be_bytes()
    } else {
        bits.to_le_bytes()
    };
    tail[total - 8..total].copy_from_slice(&len_bytes);
    compress(tail[..64].try_into().unwrap());
    if total == 128 {
        compress(tail[64..128].try_into().unwrap());
    }
}

fn words_to_bytes<const N: usize, const B: usize>(
    h: &[u32; N],
    to_bytes: fn(u32) -> [u8; 4],
) -> [u8; B] {
    let mut out = [0u8; B];
    for (i, &w) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&to_bytes(w));
    }
    out
}

/// Computes the 64-bit FNV-1a hash of `data`.
#[inline]
#[must_use]
pub const fn fnv1a64_bytes(data: &[u8]) -> u64 {
    let (mut h, mut i) = (0xcbf2_9ce4_8422_2325_u64, 0);
    while i < data.len() {
        h = (h ^ data[i] as u64).wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// Computes the FIPS 180-4 SHA-256 digest of `data` in pure `no_std`.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h = [
        0x6a09_e667u32,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    md_pad_and_compress(data, true, |blk| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let t1 = hh
                .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ ((!e) & g))
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    });
    words_to_bytes(&h, u32::to_be_bytes)
}

/// Computes the RFC 1321 MD5 digest of `data` in pure `no_std`.
#[must_use]
pub fn md5_bytes(data: &[u8]) -> [u8; 16] {
    const S: [[u32; 4]; 4] = [
        [7, 12, 17, 22],
        [5, 9, 14, 20],
        [4, 11, 16, 23],
        [6, 10, 15, 21],
    ];
    const K: [u32; 64] = [
        0xd76a_a478,
        0xe8c7_b756,
        0x2420_70db,
        0xc1bd_ceee,
        0xf57c_0faf,
        0x4787_c62a,
        0xa830_4613,
        0xfd46_9501,
        0x6980_98d8,
        0x8b44_f7af,
        0xffff_5bb1,
        0x895c_d7be,
        0x6b90_1122,
        0xfd98_7193,
        0xa679_438e,
        0x49b4_0821,
        0xf61e_2562,
        0xc040_b340,
        0x265e_5a51,
        0xe9b6_c7aa,
        0xd62f_105d,
        0x0244_1453,
        0xd8a1_e681,
        0xe7d3_fbc8,
        0x21e1_cde6,
        0xc337_07d6,
        0xf4d5_0d87,
        0x455a_14ed,
        0xa9e3_e905,
        0xfcef_a3f8,
        0x676f_02d9,
        0x8d2a_4c8a,
        0xfffa_3942,
        0x8771_f681,
        0x6d9d_6122,
        0xfde5_380c,
        0xa4be_ea44,
        0x4bde_cfa9,
        0xf6bb_4b60,
        0xbebf_bc70,
        0x289b_7ec6,
        0xeaa1_27fa,
        0xd4ef_3085,
        0x0488_1d05,
        0xd9d4_d039,
        0xe6db_99e5,
        0x1fa2_7cf8,
        0xc4ac_5665,
        0xf429_2244,
        0x432a_ff97,
        0xab94_23a7,
        0xfc93_a039,
        0x655b_59c3,
        0x8f0c_cc92,
        0xffef_f47d,
        0x8584_5dd1,
        0x6fa8_7e4f,
        0xfe2c_e6e0,
        0xa301_4314,
        0x4e08_11a1,
        0xf753_7e82,
        0xbd3a_f235,
        0x2ad7_d2bb,
        0xeb86_d391,
    ];
    let mut h = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    md_pad_and_compress(data, false, |blk| {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        let [mut a, mut b, mut c, mut d] = h;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let t = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
            (a, d, c, b) = (d, c, b, b.wrapping_add(t.rotate_left(S[i / 16][i % 4])));
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d]) {
            *dst = dst.wrapping_add(add);
        }
    });
    words_to_bytes(&h, u32::to_le_bytes)
}

pub(super) fn eval_fnv1a64(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_flat_rows(a, c, p, LogicalType::UInt64, ColumnData::FlatU64, |r| {
        req_bytes(&a[0], r).map(fnv1a64_bytes)
    })
}

const B32_ALPHABET: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

/// Encodes `data` into standard RFC 4648 Base32 with `=` padding.
#[must_use]
pub fn base32_encode_bytes(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(5) * 8);
    for chunk in data.chunks(5) {
        let mut buf = [0u8; 5];
        buf[..chunk.len()].copy_from_slice(chunk);
        let n = u64::from_be_bytes([0, 0, 0, buf[0], buf[1], buf[2], buf[3], buf[4]]);
        let chars = match chunk.len() {
            1 => 2,
            2 => 4,
            3 => 5,
            4 => 7,
            _ => 8,
        };
        for i in 0..chars {
            let idx = ((n >> (35 - i * 5)) & 0x1f) as usize;
            out.push(B32_ALPHABET[idx] as char);
        }
        for _ in chars..8 {
            out.push('=');
        }
    }
    out
}

/// Decodes a standard RFC 4648 Base32 string (optional `=` padding, case-insensitive).
pub fn base32_decode_str(s: &str) -> Result<Vec<u8>, &'static str> {
    let trimmed = s.trim_end_matches('=');
    let mut out = Vec::with_capacity(trimmed.len() * 5 / 8);
    let (mut acc, mut bits) = (0u32, 0u32);
    for b in trimmed.bytes() {
        let val = match b {
            b'A'..=b'Z' => u32::from(b - b'A'),
            b'a'..=b'z' => u32::from(b - b'a'),
            b'2'..=b'7' => u32::from(b - b'2' + 26),
            _ => return Err("base32_decode: invalid base32 character"),
        };
        acc = (acc << 5) | val;
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    if bits > 0 && acc != 0 {
        return Err("base32_decode: non-zero trailing padding bits");
    }
    Ok(out)
}

const B58_ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

/// Encodes `data` into Bitcoin-alphabet Base58 preserving leading zero bytes as `'1'`.
#[must_use]
pub fn base58_encode_bytes(data: &[u8]) -> String {
    let leading_zeros = data.iter().take_while(|&&b| b == 0).count();
    let mut digits: Vec<u8> = Vec::with_capacity(data.len() * 138 / 100 + 1);
    for &byte in &data[leading_zeros..] {
        let mut carry = u32::from(byte);
        for d in &mut digits {
            carry += u32::from(*d) << 8;
            *d = (carry % 58) as u8;
            carry /= 58;
        }
        while carry > 0 {
            digits.push((carry % 58) as u8);
            carry /= 58;
        }
    }
    let mut out = String::with_capacity(leading_zeros + digits.len());
    for _ in 0..leading_zeros {
        out.push('1');
    }
    for &d in digits.iter().rev() {
        out.push(B58_ALPHABET[d as usize] as char);
    }
    out
}

/// Decodes a Bitcoin-alphabet Base58 string into raw bytes.
pub fn base58_decode_str(s: &str) -> Result<Vec<u8>, &'static str> {
    let leading_ones = s.bytes().take_while(|&b| b == b'1').count();
    let mut bytes: Vec<u8> = Vec::with_capacity(s.len() * 733 / 1000 + 1);
    for b in s.bytes().skip(leading_ones) {
        let val = B58_ALPHABET
            .iter()
            .position(|&c| c == b)
            .ok_or("base58_decode: invalid base58 character")? as u32;
        let mut carry = val;
        for out_b in &mut bytes {
            carry += u32::from(*out_b) * 58;
            *out_b = (carry & 0xff) as u8;
            carry >>= 8;
        }
        while carry > 0 {
            bytes.push((carry & 0xff) as u8);
            carry >>= 8;
        }
    }
    let mut out = Vec::with_capacity(leading_ones + bytes.len());
    out.resize(leading_ones, 0);
    out.extend(bytes.iter().rev().copied());
    Ok(out)
}

/// Computes the FIPS 180-4 SHA-1 digest of `data` in pure `no_std`.
#[must_use]
pub fn sha1_bytes(data: &[u8]) -> [u8; 20] {
    let mut h = [
        0x6745_2301u32,
        0xefcd_ab89,
        0x98ba_dcfe,
        0x1032_5476,
        0xc3d2_e1f0,
    ];
    md_pad_and_compress(data, true, |blk| {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9_eba1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdcu32),
                _ => (b ^ c ^ d, 0xca62_c1d6u32),
            };
            let t = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e]) {
            *dst = dst.wrapping_add(add);
        }
    });
    words_to_bytes(&h, u32::to_be_bytes)
}

/// Computes the FIPS 180-4 SHA-512 digest of `data` in pure `no_std`.
#[must_use]
pub fn sha512_bytes(data: &[u8]) -> [u8; 64] {
    const K: [u64; 80] = [
        0x428a_2f98_d728_ae22,
        0x7137_4491_23ef_65cd,
        0xb5c0_fbcf_ec4d_3b2f,
        0xe9b5_dba5_8189_dbbc,
        0x3956_c25b_f348_b538,
        0x59f1_11f1_b605_d019,
        0x923f_82a4_af19_4f9b,
        0xab1c_5ed5_da6d_8118,
        0xd807_aa98_a303_0242,
        0x1283_5b01_4570_6fbe,
        0x2431_85be_4ee4_b28c,
        0x550c_7dc3_d5ff_b4e2,
        0x72be_5d74_f27b_896f,
        0x80de_b1fe_3b16_96b1,
        0x9bdc_06a7_25c7_1235,
        0xc19b_f174_cf69_2694,
        0xe49b_69c1_9ef1_4ad2,
        0xefbe_4786_384f_25e3,
        0x0fc1_9dc6_8b8c_d5b5,
        0x240c_a1cc_77ac_9c65,
        0x2de9_2c6f_592b_0275,
        0x4a74_84aa_6ea6_e483,
        0x5cb0_a9dc_bd41_fbd4,
        0x76f9_88da_8311_53b5,
        0x983e_5152_ee66_dfab,
        0xa831_c66d_2db4_3210,
        0xb003_27c8_98fb_213f,
        0xbf59_7fc7_beef_0ee4,
        0xc6e0_0bf3_3da8_8fc2,
        0xd5a7_9147_930a_a725,
        0x06ca_6351_e003_826f,
        0x1429_2967_0a0e_6e70,
        0x27b7_0a85_46d2_2ffc,
        0x2e1b_2138_5c26_c926,
        0x4d2c_6dfc_5ac4_2aed,
        0x5338_0d13_9d95_b3df,
        0x650a_7354_8baf_63de,
        0x766a_0abb_3c77_b2a8,
        0x81c2_c92e_47ed_aee6,
        0x9272_2c85_1482_353b,
        0xa2bf_e8a1_4cf1_0364,
        0xa81a_664b_bc42_3001,
        0xc24b_8b70_d0f8_9791,
        0xc76c_51a3_0654_be30,
        0xd192_e819_d6ef_5218,
        0xd699_0624_5565_a910,
        0xf40e_3585_5771_202a,
        0x106a_a070_32bb_d1b8,
        0x19a4_c116_b8d2_d0c8,
        0x1e37_6c08_5141_ab53,
        0x2748_774c_df8e_eb99,
        0x34b0_bcb5_e19b_48a8,
        0x391c_0cb3_c5c9_5a63,
        0x4ed8_aa4a_e341_8acb,
        0x5b9c_ca4f_7763_e373,
        0x682e_6ff3_d6b2_b8a3,
        0x748f_82ee_5def_b2fc,
        0x78a5_636f_4317_2f60,
        0x84c8_7814_a1f0_ab72,
        0x8cc7_0208_1a64_39ec,
        0x90be_fffa_2363_1e28,
        0xa450_6ceb_de82_bde9,
        0xbef9_a3f7_b2c6_7915,
        0xc671_78f2_e372_532b,
        0xca27_3ece_ea26_619c,
        0xd186_b8c7_21c0_c207,
        0xeada_7dd6_cde0_eb1e,
        0xf57d_4f7f_ee6e_d178,
        0x06f0_67aa_7217_6fba,
        0x0a63_7dc5_a2c8_98a6,
        0x113f_9804_bef9_0dae,
        0x1b71_0b35_131c_471b,
        0x28db_77f5_2304_7d84,
        0x32ca_ab7b_40c7_2493,
        0x3c9e_be0a_15c9_bebc,
        0x431d_67c4_9c10_0d4c,
        0x4cc5_d4be_cb3e_42b6,
        0x597f_299c_fc65_7e2a,
        0x5fcb_6fab_3ad6_faec,
        0x6c44_198c_4a47_5817,
    ];
    let mut h = [
        0x6a09_e667_f3bc_c908u64,
        0xbb67_ae85_84ca_a73b,
        0x3c6e_f372_fe94_f82b,
        0xa54f_f53a_5f1d_36f1,
        0x510e_527f_ade6_82d1,
        0x9b05_688c_2b3e_6c1f,
        0x1f83_d9ab_fb41_bd6b,
        0x5be0_cd19_137e_2179,
    ];
    let mut compress = |blk: &[u8; 128]| {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes(blk[i * 8..i * 8 + 8].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    };
    let mut chunks = data.chunks_exact(128);
    for ch in &mut chunks {
        compress(ch.try_into().unwrap());
    }
    let (rem, mut tail) = (chunks.remainder(), [0u8; 256]);
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total = if rem.len() < 112 { 128 } else { 256 };
    let bits = (data.len() as u128).wrapping_mul(8);
    tail[total - 16..total].copy_from_slice(&bits.to_be_bytes());
    compress(tail[..128].try_into().unwrap());
    if total == 256 {
        compress(tail[128..256].try_into().unwrap());
    }
    let mut out = [0u8; 64];
    for (i, &w) in h.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&w.to_be_bytes());
    }
    out
}

fn hmac<const B: usize, const D: usize>(
    key: &[u8],
    data: &[u8],
    hash: fn(&[u8]) -> [u8; D],
) -> [u8; D] {
    let mut k_block = [0u8; B];
    if key.len() > B {
        k_block[..D].copy_from_slice(&hash(key));
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(B + data.len());
    inner.extend(k_block.iter().map(|&b| b ^ 0x36));
    inner.extend_from_slice(data);
    let inner_hash = hash(&inner);
    let mut outer = [0u8; 192];
    for (dst, &b) in outer[..B].iter_mut().zip(&k_block) {
        *dst = b ^ 0x5c;
    }
    outer[B..B + D].copy_from_slice(&inner_hash);
    hash(&outer[..B + D])
}

/// Computes the RFC 2104 HMAC-SHA256 digest of `data` using `key`.
#[must_use]
pub fn hmac_sha256_bytes(key: &[u8], data: &[u8]) -> [u8; 32] {
    hmac::<64, 32>(key, data, sha256_bytes)
}

/// Computes the RFC 2104 HMAC-SHA512 digest of `data` using `key`.
#[must_use]
pub fn hmac_sha512_bytes(key: &[u8], data: &[u8]) -> [u8; 64] {
    hmac::<128, 64>(key, data, sha512_bytes)
}

const CRC32_LUT: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg());
            j += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

/// Computes the IEEE 802.3 CRC-32 checksum of `data`.
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc = CRC32_LUT[((crc ^ u32::from(b)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

/// Formats 16 raw UUID bytes as a canonical lowercase hyphenated RFC 9562 UUID string.
#[must_use]
pub(crate) fn format_uuid_bytes(bytes: [u8; 16]) -> String {
    let mut out = String::with_capacity(36);
    for (i, &byte) in bytes.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        out.push(HEX_LOWER[(byte >> 4) as usize] as char);
        out.push(HEX_LOWER[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Formats an RFC 9562 UUIDv7 string from a 48-bit Unix epoch millisecond timestamp and 10 random
/// bytes (deterministic via explicit host clock/RNG capabilities).
#[must_use]
pub fn uuid_v7_string(unix_ms: u64, rand_bytes: [u8; 10]) -> String {
    let mut b = [0u8; 16];
    let ms = unix_ms & 0x0000_ffff_ffff_ffff;
    b[0] = (ms >> 40) as u8;
    b[1] = (ms >> 32) as u8;
    b[2] = (ms >> 24) as u8;
    b[3] = (ms >> 16) as u8;
    b[4] = (ms >> 8) as u8;
    b[5] = ms as u8;
    b[6] = 0x70 | (rand_bytes[0] & 0x0f); // version 7
    b[7] = rand_bytes[1];
    b[8] = 0x80 | (rand_bytes[2] & 0x3f); // RFC 4122 variant
    b[9..16].copy_from_slice(&rand_bytes[3..10]);
    format_uuid_bytes(b)
}
