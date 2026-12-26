#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::host::{ByteRead, IoError};
use stury::io::compress::{
    Codec, Lz4FrameReader, append_lz4_frame, compress_block, compress_lz4_frame, compress_lz4_raw,
    decompress_lz4_block, decompress_lz4_frame, decompress_lz4_raw, decompress_snappy,
};

const MAX_FUZZ_INPUT: usize = 16 * 1024;
const MAX_DECOMP_BYTES: usize = 256 * 1024;

struct ChunkedRead<'a> {
    src: &'a [u8],
    step: usize,
}

impl ByteRead for ChunkedRead<'_> {
    fn read(&mut self, dst: &mut [u8]) -> Result<usize, IoError> {
        if self.src.is_empty() || dst.is_empty() {
            return Ok(0);
        }
        let n = dst.len().min(self.step).min(self.src.len());
        dst[..n].copy_from_slice(&self.src[..n]);
        self.src = &self.src[n..];
        Ok(n)
    }
}

fn read_lz4_frame_streaming(
    src: &[u8],
    read_step: usize,
    buf_len: usize,
    max_out: usize,
) -> Result<Vec<u8>, IoError> {
    let reader_src = ChunkedRead {
        src,
        step: read_step.max(1),
    };
    let mut reader = Lz4FrameReader::new(reader_src).with_max_output_bytes(max_out as u64);
    let mut scratch = vec![0u8; buf_len.max(1)];
    let mut out = Vec::new();
    loop {
        match reader.read(&mut scratch) {
            Ok(0) => return Ok(out),
            Ok(n) => {
                out.extend_from_slice(&scratch[..n]);
                assert!(
                    out.len() <= max_out,
                    "Lz4FrameReader exceeded max_output_bytes ({} > {max_out})",
                    out.len()
                );
            }
            Err(e) => return Err(e),
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let mode = data[0];
    let expected_raw = u16::from_le_bytes([data[1], data[2]]) as usize;
    let extra = data[3] as usize;
    let payload = &data[4..];

    let mut out = Vec::new();

    // 1. Direct raw-byte decompression fuzzing of Snappy (exercises varint, SIMD wild-copy, bounds).
    if decompress_snappy(payload, &mut out, MAX_DECOMP_BYTES).is_ok() {
        assert!(out.len() <= MAX_DECOMP_BYTES);
    }

    // 2. Direct raw-byte decompression fuzzing of LZ4_RAW (both bounded and > MAX_DECOMP_BYTES).
    let lz4_expected = if (mode & 1) == 0 {
        expected_raw
    } else {
        (expected_raw << 2).min(MAX_DECOMP_BYTES + 1024)
    };
    if decompress_lz4_raw(payload, lz4_expected, &mut out, MAX_DECOMP_BYTES).is_ok() {
        assert_eq!(out.len(), lz4_expected);
        assert!(out.len() <= MAX_DECOMP_BYTES);
    }

    // 3. Direct raw-byte fuzzing of `decompress_lz4_block`, both empty and with pre-seeded history.
    let max_block_out = expected_raw.clamp(1, MAX_DECOMP_BYTES);
    out.clear();
    if let Ok(written) = decompress_lz4_block(payload, &mut out, 0, max_block_out) {
        assert_eq!(out.len(), written);
        assert!(written <= max_block_out);
    }

    let seed_len = (extra & 0x3F).min(payload.len());
    let history_start = (extra >> 6).min(seed_len);
    let block_payload = &payload[seed_len..];
    let mut hist_out = payload[..seed_len].to_vec();
    if let Ok(written) =
        decompress_lz4_block(block_payload, &mut hist_out, history_start, max_block_out)
    {
        assert_eq!(hist_out.len(), seed_len + written);
        assert!(written <= max_block_out);
        assert_eq!(&hist_out[..seed_len], &payload[..seed_len]);
    }

    // 4. Direct raw-byte fuzzing of `decompress_lz4_frame` and `Lz4FrameReader` + parity check.
    let mut frame_out = Vec::new();
    let frame_res = decompress_lz4_frame(payload, None, &mut frame_out, MAX_DECOMP_BYTES);
    let read_step = match (mode >> 1) & 3 {
        0 => 1,
        1 => 7,
        2 => 64,
        _ => 4096,
    };
    let buf_len = match (mode >> 3) & 3 {
        0 => 1,
        1 => 13,
        2 => 257,
        _ => 4096,
    };
    let stream_res = read_lz4_frame_streaming(payload, read_step, buf_len, MAX_DECOMP_BYTES);
    match (&frame_res, &stream_res) {
        (Ok(()), Ok(stream_bytes)) => {
            assert_eq!(
                frame_out.as_slice(),
                stream_bytes.as_slice(),
                "decompress_lz4_frame and Lz4FrameReader output diverged"
            );
            let mut exact_out = Vec::new();
            decompress_lz4_frame(
                payload,
                Some(frame_out.len()),
                &mut exact_out,
                MAX_DECOMP_BYTES,
            )
            .expect("exact expected_len must accept frame that succeeded with None");
            assert_eq!(exact_out, frame_out);
        }
        (Err(_), Err(_)) => {}
        (a, b) => {
            panic!("decompress_lz4_frame ({a:?}) and Lz4FrameReader ({b:?}) validity diverged")
        }
    }

    // 5. Round-trip compress -> decompress invariants for Snappy, LZ4_RAW, and LZ4_FRAME,
    //    plus single-byte mutation of valid compressed payloads to stress match-copy bounds.
    let mut comp = Vec::new();
    let mut decomp = Vec::new();

    if compress_block(Codec::Snappy, payload, &mut comp).is_ok() {
        decompress_snappy(&comp, &mut decomp, MAX_DECOMP_BYTES)
            .expect("Snappy round-trip decompression failed");
        assert_eq!(decomp.as_slice(), payload, "Snappy round-trip mismatch");

        if !comp.is_empty() {
            let idx = extra % comp.len();
            comp[idx] ^= mode.max(1);
            if decompress_snappy(&comp, &mut decomp, MAX_DECOMP_BYTES).is_ok() {
                assert!(decomp.len() <= MAX_DECOMP_BYTES);
            }
        }
    }

    if compress_lz4_raw(payload, &mut comp).is_ok() {
        decompress_lz4_raw(&comp, payload.len(), &mut decomp, MAX_DECOMP_BYTES)
            .expect("LZ4_RAW round-trip decompression failed");
        assert_eq!(decomp.as_slice(), payload, "LZ4_RAW round-trip mismatch");

        decomp.clear();
        let written = decompress_lz4_block(&comp, &mut decomp, 0, payload.len())
            .expect("LZ4 block round-trip failed");
        assert_eq!(written, payload.len());
        assert_eq!(decomp.as_slice(), payload, "LZ4 block round-trip mismatch");

        if !comp.is_empty() {
            let idx = extra % comp.len();
            comp[idx] ^= mode.max(1);
            if decompress_lz4_raw(&comp, payload.len(), &mut decomp, MAX_DECOMP_BYTES).is_ok() {
                assert_eq!(decomp.len(), payload.len());
            }
            decomp.clear();
            let _ = decompress_lz4_block(&comp, &mut decomp, 0, MAX_DECOMP_BYTES);
        }
    }

    if compress_lz4_frame(payload, &mut comp).is_ok() {
        decompress_lz4_frame(&comp, Some(payload.len()), &mut decomp, MAX_DECOMP_BYTES)
            .expect("LZ4 frame round-trip failed");
        assert_eq!(decomp.as_slice(), payload, "LZ4 frame round-trip mismatch");

        let streamed = read_lz4_frame_streaming(&comp, read_step, buf_len, MAX_DECOMP_BYTES)
            .expect("Lz4FrameReader round-trip failed");
        assert_eq!(
            streamed.as_slice(),
            payload,
            "Lz4FrameReader round-trip mismatch"
        );

        // Concatenated two-frame stream round-trip.
        let split = payload.len() / 2;
        let mut concat = Vec::new();
        if append_lz4_frame(&payload[..split], &mut concat).is_ok()
            && append_lz4_frame(&payload[split..], &mut concat).is_ok()
        {
            let streamed2 = read_lz4_frame_streaming(&concat, read_step, buf_len, MAX_DECOMP_BYTES)
                .expect("concatenated LZ4 frame round-trip failed");
            assert_eq!(
                streamed2.as_slice(),
                payload,
                "concatenated LZ4 frame round-trip mismatch"
            );
        }

        if !comp.is_empty() {
            let idx = extra % comp.len();
            comp[idx] ^= mode.max(1);
            let _ = decompress_lz4_frame(&comp, None, &mut decomp, MAX_DECOMP_BYTES);
            let _ = read_lz4_frame_streaming(&comp, read_step, buf_len, MAX_DECOMP_BYTES);
        }
    }
});
