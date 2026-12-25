//! `no_std + alloc` encodings (hex, Base64/Base64URL, RFC 3986 URL, HTML escape) and compact
//! zero-dependency cryptographic/hash digests (SHA-256, MD5, FNV-1a 64).

use alloc::string::String;
use alloc::vec::Vec;
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE, URL_SAFE_NO_PAD};

use crate::model::columnar::{ColumnData, ColumnVector, LogicalType};

use super::{
    EvalContext, check_args_valid, eval_bytes_rows, mark_null, row_bytes, row_i64, row_str,
};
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

pub(crate) fn hex_nib(b: u8) -> Option<u8> {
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

pub(super) fn eval_from_hex(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Binary, |r| {
        hex_decode_bytes(
            row_str(&a[0], r)
                .ok_or(EvalErrorCode::TypeMismatch)?
                .as_bytes(),
        )
        .map_err(|_| EvalErrorCode::InvalidCast)
    })
}

pub(super) fn eval_base64_encode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(STANDARD
            .encode(row_bytes(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?)
            .into_bytes())
    })
}
pub(super) fn eval_base64_decode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Binary, |r| {
        STANDARD
            .decode(row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?)
            .map_err(|_| EvalErrorCode::InvalidCast)
    })
}
pub(super) fn eval_base64url_encode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(URL_SAFE_NO_PAD
            .encode(row_bytes(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?)
            .into_bytes())
    })
}
pub(super) fn eval_base64url_decode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Binary, |r| {
        let s = row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?;
        URL_SAFE_NO_PAD
            .decode(s)
            .or_else(|_| URL_SAFE.decode(s))
            .map_err(|_| EvalErrorCode::InvalidCast)
    })
}

pub(super) fn eval_url_encode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(url_encode_bytes(
            row_bytes(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
        ))
    })
}

pub(super) fn eval_url_decode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        url_decode_bytes(
            row_str(&a[0], r)
                .ok_or(EvalErrorCode::TypeMismatch)?
                .as_bytes(),
        )
        .ok_or(EvalErrorCode::InvalidCast)
    })
}

pub(super) fn eval_html_escape(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(html_escape_str(
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            "&#x27;",
        )
        .into_bytes())
    })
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
    let compress = |h: &mut [u32; 8], blk: &[u8; 64]| {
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let t1 = hh
                .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ ((!e) & g))
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    };
    let mut chunks = data.chunks_exact(64);
    for ch in &mut chunks {
        compress(&mut h, ch.try_into().unwrap());
    }
    let (rem, mut tail) = (chunks.remainder(), [0u8; 128]);
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total = if rem.len() < 56 { 64 } else { 128 };
    tail[total - 8..total].copy_from_slice(&(data.len() as u64).wrapping_mul(8).to_be_bytes());
    compress(&mut h, tail[..64].try_into().unwrap());
    if total == 128 {
        compress(&mut h, tail[64..128].try_into().unwrap());
    }
    let mut out = [0u8; 32];
    for (i, w) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

/// Computes the RFC 1321 MD5 digest of `data` in pure `no_std`.
#[must_use]
pub fn md5_bytes(data: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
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
    let compress = |h: &mut [u32; 4], blk: &[u8; 64]| {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
        }
        let [mut a, mut b, mut c, mut d] = *h;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let t = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(t.rotate_left(S[i]));
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d]) {
            *dst = dst.wrapping_add(add);
        }
    };
    let mut chunks = data.chunks_exact(64);
    for ch in &mut chunks {
        compress(&mut h, ch.try_into().unwrap());
    }
    let (rem, mut tail) = (chunks.remainder(), [0u8; 128]);
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total = if rem.len() < 56 { 64 } else { 128 };
    tail[total - 8..total].copy_from_slice(&(data.len() as u64).wrapping_mul(8).to_le_bytes());
    compress(&mut h, tail[..64].try_into().unwrap());
    if total == 128 {
        compress(&mut h, tail[64..128].try_into().unwrap());
    }
    let mut out = [0u8; 16];
    for (i, w) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

pub(super) fn eval_sha256(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(bytes_to_hex(&sha256_bytes(
            row_bytes(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
        ))
        .into_bytes())
    })
}
pub(super) fn eval_md5(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(bytes_to_hex(&md5_bytes(
            row_bytes(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
        ))
        .into_bytes())
    })
}
pub(super) fn eval_fnv1a64(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let (len, mut out, mut val_bm, mut abs_bm) =
        (c.row_count, Vec::with_capacity(c.row_count), None, None);
    for r in 0..len {
        if !check_args_valid(a, c, r, p, &mut val_bm, &mut abs_bm)? {
            out.push(0);
        } else if let Some(b) = row_bytes(&a[0], r) {
            out.push(fnv1a64_bytes(b));
        } else {
            p.record(r, EvalErrorCode::TypeMismatch)?;
            mark_null(&mut val_bm, len, r);
            out.push(0);
        }
    }
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::UInt64,
        ColumnData::FlatU64(out),
        val_bm,
        abs_bm,
    ))
}
