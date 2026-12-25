//! Arrow IPC `BodyCompression` (`LZ4_FRAME` / `ZSTD`) buffer codec reusing
//! [`crate::io::compress`] (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::io::compress::{BlockDecompressor, DEFAULT_ZSTD_WINDOW_LOG_MAX};

use super::{ArrowCompression, ArrowError, ensure};

const LZ4_FRAME_MAGIC: u32 = 0x184D_2204;

#[inline]
fn le32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

#[inline]
fn take<'a>(d: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], ArrowError> {
    let e = pos
        .checked_add(n)
        .filter(|&e| e <= d.len())
        .ok_or(ArrowError::Corrupt("truncated"))?;
    let s = &d[*pos..e];
    *pos = e;
    Ok(s)
}

#[inline]
fn reserve(out: &mut Vec<u8>, n: usize) -> Result<(), ArrowError> {
    out.try_reserve(n).map_err(|_| ArrowError::OutOfMemory)
}

fn xxh32_seed0(d: &[u8]) -> u32 {
    const P: [u32; 5] = [
        2_654_435_761,
        2_246_822_519,
        3_266_489_917,
        668_265_263,
        374_761_393,
    ];
    let (mut i, mut h) = (0usize, P[4]);
    if d.len() >= 16 {
        let mut v = [P[0].wrapping_add(P[1]), P[1], 0, 0u32.wrapping_sub(P[0])];
        while i + 16 <= d.len() {
            for (k, a) in v.iter_mut().enumerate() {
                let x = a.wrapping_add(le32(d, i + k * 4).wrapping_mul(P[1]));
                *a = x.rotate_left(13).wrapping_mul(P[0]);
            }
            i += 16;
        }
        h = v[0]
            .rotate_left(1)
            .wrapping_add(v[1].rotate_left(7))
            .wrapping_add(v[2].rotate_left(12))
            .wrapping_add(v[3].rotate_left(18));
    }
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
        ArrowCompression::Zstd => {
            validate_zstd_frames(pay, exp)?;
            decomp.decompress_zstd(pay, exp, &mut out, max_bytes)?;
        }
        ArrowCompression::Lz4Frame => decompress_lz4_frame(pay, exp, &mut out)?,
    }
    ensure(out.len() == exp, "decompressed length mismatch")?;
    Ok(Some(out))
}

fn validate_zstd_frames(src: &[u8], expected: usize) -> Result<(), ArrowError> {
    let max_win = 1u64 << DEFAULT_ZSTD_WINDOW_LOG_MAX;
    let (mut c, mut frames, mut all_fcs, mut fcs_sum, mut comp, mut raw, mut max_out) =
        (0, 0usize, true, 0u64, false, 0usize, 0usize);
    while c < src.len() {
        let m = le32(take(src, &mut c, 4)?, 0);
        if (m & 0xFFFF_FFF0) == 0x184D_2A50 {
            let skip = le32(take(src, &mut c, 4)?, 0) as usize;
            take(src, &mut c, skip)?;
            continue;
        }
        ensure(m == 0xFD2F_B528, "Zstd magic")?;
        let fhd = take(src, &mut c, 1)?[0];
        let (single, cchk) = ((fhd & 0x20) != 0, (fhd & 4) != 0);
        ensure((fhd & 8) == 0 && (fhd & 3) == 0, "Zstd hdr")?;
        let mut frame_win = 0u64;
        if !single {
            let wd = take(src, &mut c, 1)?[0];
            let b = 1u64
                .checked_shl(10 + u32::from(wd >> 3))
                .ok_or(ArrowError::Corrupt("win"))?;
            frame_win = b.saturating_add((b >> 3) * u64::from(wd & 7));
            ensure(frame_win <= max_win, "Zstd win")?;
        }
        let flen = [0, 2, 4, 8][(fhd >> 6) as usize] + usize::from(single && (fhd >> 6) == 0);
        let mut frame_fcs = None;
        if flen > 0 {
            let mut fcs = u64::from(flen == 2) * 256;
            for (k, &b) in take(src, &mut c, flen)?.iter().enumerate() {
                fcs += u64::from(b) << (k * 8);
            }
            if single {
                ensure(fcs <= max_win, "Zstd win")?;
                frame_win = fcs;
            }
            frame_fcs = Some(fcs);
            fcs_sum = fcs_sum.saturating_add(fcs);
        } else {
            all_fcs = false;
        }
        let blk_max = usize::try_from(frame_win)
            .unwrap_or(usize::MAX)
            .min(128 << 10);
        let mut frame_max = 0usize;
        loop {
            let hb = take(src, &mut c, 3)?;
            let hdr = u32::from(hb[0]) | (u32::from(hb[1]) << 8) | (u32::from(hb[2]) << 16);
            let (bt, bsz) = ((hdr >> 1) & 3, (hdr >> 3) as usize);
            ensure(
                bt != 3 && bsz <= (128 << 10) && !(bt == 2 && bsz == 0),
                "Zstd blk",
            )?;
            take(src, &mut c, if bt == 1 { 1 } else { bsz })?;
            comp |= bt == 2;
            raw = raw.saturating_add(if bt <= 1 { bsz } else { 0 });
            frame_max = frame_max.saturating_add(if bt == 2 { blk_max } else { bsz });
            if (hdr & 1) != 0 {
                break;
            }
        }
        if let Some(fcs) = frame_fcs {
            frame_max = frame_max.min(usize::try_from(fcs).unwrap_or(usize::MAX));
        }
        max_out = max_out.saturating_add(frame_max);
        if cchk {
            take(src, &mut c, 4)?;
        }
        frames += 1;
    }
    ensure(
        frames > 0
            && (!all_fcs || fcs_sum == expected as u64)
            && (comp || raw == expected)
            && expected <= max_out,
        "Zstd",
    )
}

fn lz4_ext(src: &[u8], pos: &mut usize, mut len: usize, cap: usize) -> Result<usize, ArrowError> {
    if len == 15 {
        loop {
            let ex = take(src, pos, 1)?[0];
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

fn decompress_lz4_frame(src: &[u8], expected: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
    ensure(
        src.len() >= 7 && le32(src, 0) == LZ4_FRAME_MAGIC,
        "invalid LZ4 frame",
    )?;
    let (flg, bd) = (src[4], src[5]);
    ensure(
        (flg >> 6) == 1 && (flg & 2) == 0 && (bd & 0x8F) == 0,
        "LZ4 desc",
    )?;
    if (flg & 1) != 0 {
        return Err(ArrowError::Unsupported("LZ4 DictID"));
    }
    let bmax = match (bd >> 4) & 7 {
        4 => 64 << 10,
        5 => 256 << 10,
        6 => 1 << 20,
        7 => 4 << 20,
        _ => return Err(ArrowError::Corrupt("LZ4 bmax")),
    };
    let mut pos = 6;
    if (flg & 8) != 0 {
        let cs = u64::from_le_bytes(take(src, &mut pos, 8)?.try_into().unwrap());
        ensure(cs == expected as u64, "LZ4 size")?;
    }
    let hchk = take(src, &mut pos, 1)?[0];
    ensure(
        hchk == ((xxh32_seed0(&src[4..pos - 1]) >> 8) as u8),
        "LZ4 hchk",
    )?;
    out.clear();
    reserve(out, expected.min(64 << 10))?;
    loop {
        let rsz = le32(take(src, &mut pos, 4)?, 0);
        if rsz == 0 {
            break;
        }
        let bsz = (rsz & 0x7FFF_FFFF) as usize;
        ensure(bsz <= bmax, "LZ4 bsz")?;
        let data = take(src, &mut pos, bsz)?;
        if (flg & 0x10) != 0 {
            ensure(
                le32(take(src, &mut pos, 4)?, 0) == xxh32_seed0(data),
                "LZ4 bchk",
            )?;
        }
        let bstart = out.len();
        let rem = expected
            .checked_sub(bstart)
            .ok_or(ArrowError::Corrupt("LZ4 ovf"))?;
        if (rsz & 0x8000_0000) != 0 {
            ensure(bsz <= rem, "LZ4 ovf")?;
            reserve(out, bsz)?;
            out.extend_from_slice(data);
            continue;
        }
        let (bcap, hist, mut bp) = (
            bstart + rem.min(bmax),
            if (flg & 0x20) != 0 { bstart } else { 0 },
            0,
        );
        while bp < data.len() {
            let tok = data[bp];
            bp += 1;
            let lit = lz4_ext(data, &mut bp, usize::from(tok >> 4), bcap - out.len())?;
            let lslice = take(data, &mut bp, lit)?;
            ensure(out.len() + lit <= bcap, "LZ4 ovf")?;
            reserve(out, lit)?;
            out.extend_from_slice(lslice);
            if bp == data.len() {
                break;
            }
            let off = usize::from(u16::from_le_bytes(
                take(data, &mut bp, 2)?.try_into().unwrap(),
            ));
            ensure(off > 0 && off <= out.len() - hist, "LZ4 off")?;
            let mlen = lz4_ext(data, &mut bp, usize::from(tok & 15), bcap - out.len())? + 4;
            ensure(out.len().saturating_add(mlen) <= bcap, "LZ4 match")?;
            reserve(out, mlen)?;
            for _ in 0..mlen {
                out.push(out[out.len() - off]);
            }
        }
    }
    if (flg & 4) != 0 {
        ensure(
            le32(take(src, &mut pos, 4)?, 0) == xxh32_seed0(out),
            "LZ4 cchk",
        )?;
    }
    ensure(pos == src.len(), "LZ4 trailing")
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
    let ok = match codec {
        ArrowCompression::None => unreachable!(),
        ArrowCompression::Lz4Frame => {
            encode_lz4_frame(raw, out);
            true
        }
        #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri)))]
        ArrowCompression::Zstd => {
            let c = zstd::bulk::compress(raw, 1).map_err(|_| ArrowError::Corrupt("Zstd"))?;
            out.extend_from_slice(&c);
            true
        }
        #[cfg(not(all(feature = "io-zstd-c", not(target_family = "wasm"), not(miri))))]
        ArrowCompression::Zstd => false,
    };
    if !ok || out.len() - start >= raw.len() {
        out.clear();
        out.extend_from_slice(&(-1i64).to_le_bytes());
        out.extend_from_slice(raw);
    }
    Ok(())
}

fn push_ext(n: usize, out: &mut Vec<u8>) {
    if n < 15 {
        return;
    }
    let mut rem = n - 15;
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
            push_ext(lit, &mut blk);
            blk.extend_from_slice(&ch[anc..ip]);
            blk.extend_from_slice(&((ip - cp) as u16).to_le_bytes());
            push_ext(mex, &mut blk);
            (ip, anc) = (ip + m, ip + m);
        }
        let rem = &ch[anc..];
        if !rem.is_empty() {
            blk.push((rem.len().min(15) as u8) << 4);
            push_ext(rem.len(), &mut blk);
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
