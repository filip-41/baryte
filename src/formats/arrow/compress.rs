//! Arrow IPC `BodyCompression` (`LZ4_FRAME` / `LZ4_RAW` / `ZSTD`) buffer codec reusing
//! [`crate::io::compress`] (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::io::compress::{BlockDecompressor, decompress_lz4_raw};

use super::{ArrowCompression, ArrowError, ensure};

const LZ4_FRAME_MAGIC: u32 = 0x184D_2204;

#[inline]
fn le32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

fn xxh32_seed0(d: &[u8]) -> u32 {
    const P: [u32; 5] = [
        2_654_435_761,
        2_246_822_519,
        3_266_489_917,
        668_265_263,
        374_761_393,
    ];
    let mut i = 0;
    let mut h = if d.len() >= 16 {
        let mut v = [P[0].wrapping_add(P[1]), P[1], 0, 0u32.wrapping_sub(P[0])];
        while i + 16 <= d.len() {
            for (k, a) in v.iter_mut().enumerate() {
                *a = a
                    .wrapping_add(le32(d, i + k * 4).wrapping_mul(P[1]))
                    .rotate_left(13)
                    .wrapping_mul(P[0]);
            }
            i += 16;
        }
        v[0].rotate_left(1)
            .wrapping_add(v[1].rotate_left(7))
            .wrapping_add(v[2].rotate_left(12))
            .wrapping_add(v[3].rotate_left(18))
    } else {
        P[4]
    };
    h = h.wrapping_add(d.len() as u32);
    while i + 4 <= d.len() {
        h = h
            .wrapping_add(le32(d, i).wrapping_mul(P[2]))
            .rotate_left(17)
            .wrapping_mul(P[3]);
        i += 4;
    }
    for &b in &d[i..] {
        h = h
            .wrapping_add(u32::from(b).wrapping_mul(P[4]))
            .rotate_left(11)
            .wrapping_mul(P[0]);
    }
    h = (h ^ (h >> 15)).wrapping_mul(P[1]);
    h = (h ^ (h >> 13)).wrapping_mul(P[2]);
    h ^ (h >> 16)
}

pub(crate) fn decode_compressed_buffer(
    codec: ArrowCompression,
    raw: &[u8],
    max_bytes: usize,
    decomp: &mut BlockDecompressor,
) -> Result<Option<Vec<u8>>, ArrowError> {
    ensure(raw.len() >= 8, "truncated compressed header")?;
    let uncomp = i64::from_le_bytes(raw[0..8].try_into().unwrap());
    if uncomp == -1 {
        return Ok(None);
    }
    let exp = usize::try_from(uncomp).map_err(|_| ArrowError::Corrupt("bad uncompressed len"))?;
    if exp > max_bytes {
        return Err(ArrowError::OutOfMemory);
    }
    let (pay, mut out) = (&raw[8..], Vec::new());
    match codec {
        ArrowCompression::None => return Err(ArrowError::Corrupt("unexpected compression")),
        ArrowCompression::Zstd => decomp.decompress_zstd(pay, exp, &mut out, max_bytes)?,
        ArrowCompression::Lz4Frame if pay.len() >= 4 && le32(pay, 0) == LZ4_FRAME_MAGIC => {
            decompress_lz4_frame(pay, exp, &mut out)?;
        }
        ArrowCompression::Lz4Frame => decompress_lz4_raw(pay, exp, &mut out, max_bytes)?,
    }
    ensure(out.len() == exp, "decompressed length mismatch")?;
    Ok(Some(out))
}

fn decompress_lz4_frame(src: &[u8], expected: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
    ensure(src.len() >= 7, "truncated LZ4 frame")?;
    let (flg, bd) = (src[4], src[5]);
    ensure(
        (flg >> 6) == 1 && (flg & 2) == 0 && (bd & 0x8F) == 0,
        "invalid LZ4 descriptor",
    )?;
    if (flg & 0x20) == 0 {
        return Err(ArrowError::Unsupported("dependent LZ4 blocks"));
    }
    let bmax = match (bd >> 4) & 7 {
        4 => 64 << 10,
        5 => 256 << 10,
        6 => 1 << 20,
        7 => 4 << 20,
        _ => return Err(ArrowError::Corrupt("bad LZ4 block max")),
    };
    let mut pos = 6 + 8 * usize::from((flg & 8) != 0) + 4 * usize::from((flg & 1) != 0);
    ensure(
        pos < src.len() && src[pos] == ((xxh32_seed0(&src[4..pos]) >> 8) as u8),
        "LZ4 hchk",
    )?;
    pos += 1;
    out.clear();
    out.try_reserve_exact(expected.min(64 << 10))
        .map_err(|_| ArrowError::OutOfMemory)?;
    let mut blk = Vec::new();
    loop {
        ensure(pos + 4 <= src.len(), "truncated LZ4 block")?;
        let rsz = le32(src, pos);
        pos += 4;
        if rsz == 0 {
            break;
        }
        let bsz = (rsz & 0x7FFF_FFFF) as usize;
        let end = pos
            .checked_add(bsz)
            .filter(|&e| e <= src.len())
            .ok_or(ArrowError::Corrupt("LZ4"))?;
        let data = &src[pos..end];
        pos = end;
        if (flg & 0x10) != 0 {
            ensure(
                pos + 4 <= src.len() && le32(src, pos) == xxh32_seed0(data),
                "LZ4 bchk",
            )?;
            pos += 4;
        }
        let rem = expected
            .checked_sub(out.len())
            .ok_or(ArrowError::Corrupt("LZ4 overflow"))?;
        if (rsz & 0x8000_0000) != 0 {
            ensure(bsz <= rem, "LZ4 block overflow")?;
            out.extend_from_slice(data);
        } else {
            decode_lz4_block(data, rem.min(bmax), &mut blk)?;
            out.extend_from_slice(&blk);
        }
    }
    if (flg & 4) != 0 {
        ensure(
            pos + 4 <= src.len() && le32(src, pos) == xxh32_seed0(out),
            "LZ4 cchk",
        )?;
    }
    Ok(())
}

fn lz4_ext(src: &[u8], pos: &mut usize, mut len: usize, cap: usize) -> Result<usize, ArrowError> {
    if len == 15 {
        loop {
            let &ex = src.get(*pos).ok_or(ArrowError::Corrupt("LZ4 len"))?;
            *pos += 1;
            len = len
                .checked_add(usize::from(ex))
                .filter(|&l| l <= cap)
                .ok_or(ArrowError::Corrupt("LZ4 len"))?;
            if ex != 255 {
                break;
            }
        }
    }
    Ok(len)
}

fn decode_lz4_block(src: &[u8], cap: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
    out.clear();
    let mut pos = 0;
    while pos < src.len() {
        let tok = src[pos];
        pos += 1;
        let lit = lz4_ext(src, &mut pos, usize::from(tok >> 4), cap)?;
        let end = pos
            .checked_add(lit)
            .filter(|&e| e <= src.len())
            .ok_or(ArrowError::Corrupt("lit"))?;
        ensure(out.len().saturating_add(lit) <= cap, "LZ4 overflow")?;
        out.extend_from_slice(&src[pos..end]);
        pos = end;
        if pos == src.len() {
            break;
        }
        ensure(pos + 2 <= src.len(), "LZ4 offset")?;
        let off = usize::from(u16::from_le_bytes([src[pos], src[pos + 1]]));
        pos += 2;
        ensure(off > 0 && off <= out.len(), "LZ4 offset OOB")?;
        let mlen = lz4_ext(src, &mut pos, usize::from(tok & 15), cap)? + 4;
        ensure(out.len().saturating_add(mlen) <= cap, "LZ4 match")?;
        for _ in 0..mlen {
            out.push(out[out.len() - off]);
        }
    }
    Ok(())
}

pub(crate) fn encode_compressed_buffer(
    codec: ArrowCompression,
    raw: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    out.clear();
    if raw.is_empty() || codec == ArrowCompression::None {
        out.extend_from_slice(raw);
        return Ok(());
    }
    out.extend_from_slice(&(raw.len() as i64).to_le_bytes());
    let start = out.len();
    match codec {
        ArrowCompression::None => unreachable!(),
        ArrowCompression::Lz4Frame => encode_lz4_frame(raw, out),
        ArrowCompression::Zstd => encode_zstd_frame(raw, out)?,
    }
    if out.len() - start >= raw.len() {
        out.clear();
        out.extend_from_slice(&(-1i64).to_le_bytes());
        out.extend_from_slice(raw);
    }
    Ok(())
}

fn push_ext(mut rem: usize, out: &mut Vec<u8>) {
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(rem as u8);
}

fn encode_lz4_frame(raw: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&LZ4_FRAME_MAGIC.to_le_bytes());
    out.extend_from_slice(&[0x60, 0x40, (xxh32_seed0(&[0x60, 0x40]) >> 8) as u8]);
    let mut blk = Vec::new();
    for ch in raw.chunks(64 << 10) {
        blk.clear();
        let (mut tab, mut anc, mut ip) = ([u32::MAX; 4096], 0usize, 0usize);
        while ip + 12 < ch.len() {
            let h = (le32(ch, ip).wrapping_mul(2_654_435_761) >> 20) as usize;
            let cp = core::mem::replace(&mut tab[h], ip as u32) as usize;
            if cp == u32::MAX as usize || ip - cp > 65_535 || ch[cp..cp + 4] != ch[ip..ip + 4] {
                ip += 1;
                continue;
            }
            let mut m = 4;
            while ip + m + 5 < ch.len() && ch[cp + m] == ch[ip + m] {
                m += 1;
            }
            let (lit, mex) = (ip - anc, m - 4);
            blk.push(((lit.min(15) as u8) << 4) | (mex.min(15) as u8));
            if lit >= 15 {
                push_ext(lit - 15, &mut blk);
            }
            blk.extend_from_slice(&ch[anc..ip]);
            blk.extend_from_slice(&((ip - cp) as u16).to_le_bytes());
            if mex >= 15 {
                push_ext(mex - 15, &mut blk);
            }
            ip += m;
            anc = ip;
        }
        let rem = &ch[anc..];
        if !rem.is_empty() {
            blk.push((rem.len().min(15) as u8) << 4);
            if rem.len() >= 15 {
                push_ext(rem.len() - 15, &mut blk);
            }
            blk.extend_from_slice(rem);
        }
        let (hdr, src) = if blk.len() < ch.len() {
            (blk.len() as u32, blk.as_slice())
        } else {
            ((ch.len() as u32) | 0x8000_0000, ch)
        };
        out.extend_from_slice(&hdr.to_le_bytes());
        out.extend_from_slice(src);
    }
    out.extend_from_slice(&0u32.to_le_bytes());
}

fn encode_zstd_frame(raw: &[u8], out: &mut Vec<u8>) -> Result<(), ArrowError> {
    #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
    {
        let c = zstd::bulk::compress(raw, 1).map_err(|_| ArrowError::Corrupt("Zstd compress"))?;
        out.extend_from_slice(&c);
        Ok(())
    }
    #[cfg(not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri))))]
    {
        out.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        let chunks = raw.len().div_ceil(128 << 10).max(1);
        for (i, ch) in raw.chunks(128 << 10).enumerate() {
            let hdr = ((ch.len() as u32) << 3) | u32::from(i + 1 == chunks);
            out.extend_from_slice(&hdr.to_le_bytes()[..3]);
            out.extend_from_slice(ch);
        }
        Ok(())
    }
}
