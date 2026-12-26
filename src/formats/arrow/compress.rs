//! Arrow IPC `BodyCompression` (`LZ4_FRAME` / `ZSTD`) buffer codec delegating to
//! [`crate::io::compress`] (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::io::compress::{
    BlockDecompressor, CompressError, DEFAULT_ZSTD_WINDOW_LOG_MAX, append_lz4_frame,
    append_zstd_level, decompress_lz4_frame, validate_zstd_frames,
};

use super::{ArrowCompression, ArrowError, ensure};

#[inline]
fn map_compress_err(err: CompressError) -> ArrowError {
    match err {
        CompressError::OutOfMemory => ArrowError::OutOfMemory,
        CompressError::Unsupported(msg) => ArrowError::Unsupported(msg),
        CompressError::Corrupt(msg) => ArrowError::Corrupt(msg),
    }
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
            validate_zstd_frames(pay, DEFAULT_ZSTD_WINDOW_LOG_MAX, exp)
                .map_err(map_compress_err)?;
            decomp.decompress_zstd(pay, exp, &mut out, max_bytes)?;
        }
        ArrowCompression::Lz4Frame => {
            decompress_lz4_frame(pay, Some(exp), &mut out, max_bytes).map_err(map_compress_err)?;
        }
    }
    ensure(out.len() == exp, "decompressed length mismatch")?;
    Ok(Some(out))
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
            append_lz4_frame(raw, out).map_err(map_compress_err)?;
            true
        }
        ArrowCompression::Zstd => match append_zstd_level(raw, 1, out) {
            Ok(()) => true,
            Err(CompressError::Unsupported(_)) => false,
            Err(e) => return Err(map_compress_err(e)),
        },
    };
    if !ok || out.len() - start >= raw.len() {
        out.clear();
        out.extend_from_slice(&(-1i64).to_le_bytes());
        out.extend_from_slice(raw);
    }
    Ok(())
}
