//! WiscKey-style append-only out-of-line large-value log (`VLOG-{id:016x}.vlg`) with parental
//! CRC32C verification, optional `LZ4_RAW` compression, rollover, and live-value GC compaction.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::host::{ReadAt, StoreFile, StoreVfs};
use crate::io::checksum::{Crc32c, mask_crc32c, unmask_crc32c};
use crate::io::compress::{BlockDecompressor, Codec, CompressError, compress_block};

use super::wire::{compute_masked_crc, try_reserve_exact_checked, verify_masked_crc, wire_usize};
use super::{CommitSeq, DbError, SegmentId, seg_name_vlog};

/// 4-byte magic prefix for every 8-byte-aligned VLog frame header.
pub(crate) const VLOG_MAGIC: [u8; 4] = *b"STYV";
/// Fixed 32-byte VLog frame header size.
pub(crate) const VLOG_FRAME_HEADER_LEN: usize = 32;
/// Fixed 24-byte `VLogPtr` wire size embedded in WAL, B+Tree leaves, and `.sty` pointers.
pub(crate) const VLOG_PTR_LEN: usize = 24;
/// Maximum uncompressed value payload permitted in a single VLog frame (`64 MiB`).
pub(crate) const VLOG_MAX_VALUE_BYTES: usize = 64 * 1024 * 1024;

const VLOG_CODEC_MASK: u16 = 0x000F;
const VLOG_CODEC_NONE: u16 = 0;
const VLOG_CODEC_LZ4_RAW: u16 = 2;
const VLOG_FLAG_SINGLE_COL_BLOB: u16 = 1 << 4;
const VLOG_KNOWN_FLAGS: u16 = VLOG_CODEC_MASK | VLOG_FLAG_SINGLE_COL_BLOB;
const VLOG_MAX_DECOMP_RATIO: usize = 256;
const VLOG_MIN_DECOMP_ALLOWANCE: usize = 65_536;

/// 24-byte parental-checksummed pointer to a frame inside `VLOG-{vlog_file_id:016x}.vlg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct VLogPtr {
    pub vlog_file_id: SegmentId,
    pub frame_offset: u64,
    pub stored_val_len: u32,
    pub expected_payload_crc32c_masked: u32,
}

impl VLogPtr {
    /// Serializes this pointer into its exact 24-byte little-endian wire layout.
    #[must_use]
    pub(crate) fn encode(&self) -> [u8; VLOG_PTR_LEN] {
        let mut out = [0u8; VLOG_PTR_LEN];
        out[0..8].copy_from_slice(&self.vlog_file_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.frame_offset.to_le_bytes());
        out[16..20].copy_from_slice(&self.stored_val_len.to_le_bytes());
        out[20..24].copy_from_slice(&self.expected_payload_crc32c_masked.to_le_bytes());
        out
    }

    /// Parses and alignment-validates a 24-byte `VLogPtr`.
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, DbError> {
        if bytes.len() != VLOG_PTR_LEN {
            return Err(DbError::CorruptVLog("invalid VLogPtr length"));
        }
        let vlog_file_id = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let frame_offset = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let stored_val_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let expected_payload_crc32c_masked =
            u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if (frame_offset & 7) != 0 {
            return Err(DbError::CorruptVLog("unaligned VLogPtr frame_offset"));
        }
        Ok(Self {
            vlog_file_id,
            frame_offset,
            stored_val_len,
            expected_payload_crc32c_masked,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct VLogFrameHeader {
    flags: u16,
    key_len: u16,
    tx_commit_seq: CommitSeq,
    stored_val_len: u32,
    uncompressed_val_len: u32,
    payload_crc32c_masked: u32,
}

impl VLogFrameHeader {
    fn encode(&self) -> [u8; VLOG_FRAME_HEADER_LEN] {
        let mut out = [0u8; VLOG_FRAME_HEADER_LEN];
        out[0..4].copy_from_slice(&VLOG_MAGIC);
        out[4..6].copy_from_slice(&self.flags.to_le_bytes());
        out[6..8].copy_from_slice(&self.key_len.to_le_bytes());
        out[8..16].copy_from_slice(&self.tx_commit_seq.to_le_bytes());
        out[16..20].copy_from_slice(&self.stored_val_len.to_le_bytes());
        out[20..24].copy_from_slice(&self.uncompressed_val_len.to_le_bytes());
        out[24..28].copy_from_slice(&self.payload_crc32c_masked.to_le_bytes());
        let hcrc = compute_masked_crc(&out[0..28]);
        out[28..32].copy_from_slice(&hcrc.to_le_bytes());
        out
    }

    fn decode(raw: &[u8; VLOG_FRAME_HEADER_LEN]) -> Result<Self, DbError> {
        let header_crc = u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]);
        verify_masked_crc(&raw[0..28], header_crc, "VLog frame header")?;
        if raw[0..4] != VLOG_MAGIC {
            return Err(DbError::CorruptVLog("invalid VLog frame magic"));
        }
        let flags = u16::from_le_bytes([raw[4], raw[5]]);
        if flags & !VLOG_KNOWN_FLAGS != 0 {
            return Err(DbError::CorruptVLog("unknown VLog frame flags"));
        }
        let codec_id = flags & VLOG_CODEC_MASK;
        if codec_id != VLOG_CODEC_NONE && codec_id != VLOG_CODEC_LZ4_RAW {
            return Err(DbError::CorruptVLog("unsupported VLog compression codec"));
        }
        let key_len = u16::from_le_bytes([raw[6], raw[7]]);
        let tx_commit_seq = u64::from_le_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        let stored_val_len = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let uncompressed_val_len = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let payload_crc32c_masked = u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]);

        let uncomp = wire_usize(u64::from(uncompressed_val_len), DbError::OutOfMemory)?;
        let stored = wire_usize(u64::from(stored_val_len), DbError::OutOfMemory)?;
        if uncomp > VLOG_MAX_VALUE_BYTES || stored > VLOG_MAX_VALUE_BYTES {
            return Err(DbError::OutOfMemory);
        }
        if codec_id == VLOG_CODEC_NONE && stored != uncomp {
            return Err(DbError::CorruptVLog(
                "uncompressed VLog frame length mismatch",
            ));
        }
        if codec_id == VLOG_CODEC_LZ4_RAW {
            let cap = VLOG_MIN_DECOMP_ALLOWANCE.max(stored.saturating_mul(VLOG_MAX_DECOMP_RATIO));
            if uncomp > cap {
                return Err(DbError::CorruptVLog(
                    "VLog LZ4 decompression ratio exceeded cap",
                ));
            }
        }
        Ok(Self {
            flags,
            key_len,
            tx_commit_seq,
            stored_val_len,
            uncompressed_val_len,
            payload_crc32c_masked,
        })
    }

    #[inline]
    fn codec(&self) -> Codec {
        if (self.flags & VLOG_CODEC_MASK) == VLOG_CODEC_LZ4_RAW {
            Codec::Lz4Raw
        } else {
            Codec::Uncompressed
        }
    }

    #[inline]
    fn aligned_frame_len(&self) -> Result<u64, DbError> {
        let raw = (VLOG_FRAME_HEADER_LEN as u64)
            .checked_add(u64::from(self.key_len))
            .and_then(|v| v.checked_add(u64::from(self.stored_val_len)))
            .ok_or(DbError::CorruptVLog("VLog frame size overflow"))?;
        raw.checked_add(7)
            .map(|v| v & !7)
            .ok_or(DbError::CorruptVLog("VLog frame alignment overflow"))
    }
}

/// Append-only writer for a single `VLOG-{id:016x}.vlg` segment.
pub(crate) struct VLogWriter {
    file: Box<dyn StoreFile>,
    vlog_id: SegmentId,
    offset: u64,
}

impl VLogWriter {
    /// Creates a new `VLOG-{vlog_id:016x}.vlg` file on `vfs` (syncing file + dir per Law 2).
    pub(crate) fn create(vfs: &dyn StoreVfs, vlog_id: SegmentId) -> Result<Self, DbError> {
        let name = seg_name_vlog(vlog_id);
        let file = vfs.create_file(&name)?;
        file.sync_data()?;
        vfs.sync_dir()?;
        Ok(Self {
            file,
            vlog_id,
            offset: 0,
        })
    }

    /// Opens an existing `VLOG` file positioned at its aligned end.
    pub(crate) fn open_append(
        file: Box<dyn StoreFile>,
        vlog_id: SegmentId,
    ) -> Result<Self, DbError> {
        let len = file.file_len()?;
        if (len & 7) != 0 {
            return Err(DbError::CorruptVLog(
                "existing VLog length is not 8B-aligned",
            ));
        }
        Ok(Self {
            file,
            vlog_id,
            offset: len,
        })
    }

    /// Appends an 8-byte-aligned `STYV` frame and returns its parental-checksummed [`VLogPtr`].
    pub(crate) fn append_frame(
        &mut self,
        commit_seq: CommitSeq,
        pk_bytes: &[u8],
        val: &[u8],
        compress: bool,
    ) -> Result<VLogPtr, DbError> {
        if val.len() > VLOG_MAX_VALUE_BYTES {
            return Err(DbError::InvalidArgument("VLog value exceeds 64 MiB limit"));
        }
        let key_len = u16::try_from(pk_bytes.len())
            .map_err(|_| DbError::InvalidArgument("VLog key exceeds u16"))?;
        let uncompressed_val_len = u32::try_from(val.len())
            .map_err(|_| DbError::InvalidArgument("VLog value exceeds u32"))?;

        let mut comp_buf = Vec::new();
        let (stored_val, codec_bits) = if compress && val.len() >= 32 {
            match compress_block(Codec::Lz4Raw, val, &mut comp_buf) {
                Ok(()) if comp_buf.len() < val.len() => (comp_buf.as_slice(), VLOG_CODEC_LZ4_RAW),
                Ok(()) => (val, VLOG_CODEC_NONE),
                Err(CompressError::OutOfMemory) => return Err(DbError::OutOfMemory),
                Err(_) => (val, VLOG_CODEC_NONE),
            }
        } else {
            (val, VLOG_CODEC_NONE)
        };
        let stored_val_len = u32::try_from(stored_val.len())
            .map_err(|_| DbError::InvalidArgument("VLog stored value exceeds u32"))?;

        let mut payload_crc = Crc32c::new();
        payload_crc.update(pk_bytes);
        payload_crc.update(stored_val);
        let payload_crc32c_masked = mask_crc32c(payload_crc.finalize());

        let hdr = VLogFrameHeader {
            flags: codec_bits,
            key_len,
            tx_commit_seq: commit_seq,
            stored_val_len,
            uncompressed_val_len,
            payload_crc32c_masked,
        };
        let aligned_len = wire_usize(hdr.aligned_frame_len()?, DbError::OutOfMemory)?;
        let frame_offset = self.offset;
        let new_offset = frame_offset
            .checked_add(aligned_len as u64)
            .ok_or(DbError::CorruptVLog("VLog file offset overflow"))?;

        let mut frame = Vec::new();
        try_reserve_exact_checked(&mut frame, aligned_len)?;
        frame.extend_from_slice(&hdr.encode());
        frame.extend_from_slice(pk_bytes);
        frame.extend_from_slice(stored_val);
        frame.resize(aligned_len, 0);

        self.file.write_all_at(frame_offset, &frame)?;
        self.offset = new_offset;

        Ok(VLogPtr {
            vlog_file_id: self.vlog_id,
            frame_offset,
            stored_val_len,
            expected_payload_crc32c_masked: payload_crc32c_masked,
        })
    }

    /// Syncs this VLog file before rolling over to `VLOG-{next_vlog_id:016x}.vlg` (Law 2).
    pub(crate) fn rollover(
        &mut self,
        vfs: &dyn StoreVfs,
        next_vlog_id: SegmentId,
    ) -> Result<SegmentId, DbError> {
        self.sync_data()?;
        let old_id = self.vlog_id;
        let next = Self::create(vfs, next_vlog_id)?;
        *self = next;
        Ok(old_id)
    }

    /// Returns `true` when this segment has reached `rollover_bytes`.
    #[inline]
    #[must_use]
    pub(crate) const fn should_rollover(&self, rollover_bytes: u64) -> bool {
        rollover_bytes > 0 && self.offset >= rollover_bytes
    }

    #[inline]
    pub(crate) fn sync_data(&self) -> Result<(), DbError> {
        self.file.sync_data().map_err(DbError::from)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn file_id(&self) -> SegmentId {
        self.vlog_id
    }

    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> u64 {
        self.offset
    }
}

fn read_frame_at_with_decomp(
    file: &dyn ReadAt,
    offset: u64,
    expected_ptr: Option<VLogPtr>,
    expected_pk: Option<&[u8]>,
    decomp: &mut BlockDecompressor,
) -> Result<(VLogFrameHeader, Vec<u8>, Vec<u8>), DbError> {
    if (offset & 7) != 0 {
        return Err(DbError::CorruptVLog("unaligned VLog frame offset"));
    }
    let mut hdr_raw = [0u8; VLOG_FRAME_HEADER_LEN];
    file.read_exact_at(offset, &mut hdr_raw)?;
    let hdr = VLogFrameHeader::decode(&hdr_raw)?;

    if let Some(ptr) = expected_ptr {
        if hdr.stored_val_len != ptr.stored_val_len {
            return Err(DbError::CorruptVLog(
                "VLog frame stored_val_len disagrees with VLogPtr",
            ));
        }
        if hdr.payload_crc32c_masked != ptr.expected_payload_crc32c_masked {
            return Err(DbError::ChecksumMismatch("VLog parental CRC mismatch"));
        }
    }

    let key_len = usize::from(hdr.key_len);
    let stored_len = wire_usize(u64::from(hdr.stored_val_len), DbError::OutOfMemory)?;
    let uncomp_len = wire_usize(u64::from(hdr.uncompressed_val_len), DbError::OutOfMemory)?;
    let payload_len = key_len
        .checked_add(stored_len)
        .ok_or(DbError::OutOfMemory)?;

    let mut payload = Vec::new();
    try_reserve_exact_checked(&mut payload, payload_len)?;
    payload.resize(payload_len, 0);
    let payload_off = offset
        .checked_add(VLOG_FRAME_HEADER_LEN as u64)
        .ok_or(DbError::CorruptVLog("VLog payload offset overflow"))?;
    file.read_exact_at(payload_off, &mut payload)?;

    let raw_crc = crate::io::checksum::crc32c(&payload);
    if raw_crc != unmask_crc32c(hdr.payload_crc32c_masked)
        || mask_crc32c(raw_crc) != hdr.payload_crc32c_masked
    {
        return Err(DbError::ChecksumMismatch("VLog frame payload CRC mismatch"));
    }

    let pk_slice = &payload[..key_len];
    let val_slice = &payload[key_len..];
    if let Some(exp) = expected_pk
        && pk_slice != exp
    {
        return Err(DbError::CorruptVLog("VLog frame primary key mismatch"));
    }

    let mut pk_out = Vec::new();
    try_reserve_exact_checked(&mut pk_out, key_len)?;
    pk_out.extend_from_slice(pk_slice);

    let val_out = match hdr.codec() {
        Codec::Uncompressed => {
            let mut v = Vec::new();
            try_reserve_exact_checked(&mut v, val_slice.len())?;
            v.extend_from_slice(val_slice);
            v
        }
        Codec::Lz4Raw => {
            let mut v = Vec::new();
            decomp
                .decompress_block(
                    Codec::Lz4Raw,
                    val_slice,
                    uncomp_len,
                    &mut v,
                    VLOG_MAX_VALUE_BYTES,
                )
                .map_err(|e| match e {
                    CompressError::OutOfMemory => DbError::OutOfMemory,
                    _ => DbError::CorruptVLog("corrupt LZ4 VLog value payload"),
                })?;
            v
        }
        _ => return Err(DbError::CorruptVLog("unsupported VLog codec")),
    };

    Ok((hdr, pk_out, val_out))
}

/// Reads and verifies a single VLog frame referenced by `ptr`, checking header CRC, parental CRC,
/// payload CRC, and optional `expected_pk`. Returns `(pk_bytes, uncompressed_val)`.
pub(crate) fn read_vlog_frame(
    file: &dyn ReadAt,
    ptr: VLogPtr,
    expected_pk: Option<&[u8]>,
) -> Result<(Vec<u8>, Vec<u8>), DbError> {
    let mut decomp = BlockDecompressor::new();
    let (_, pk, val) =
        read_frame_at_with_decomp(file, ptr.frame_offset, Some(ptr), expected_pk, &mut decomp)?;
    Ok((pk, val))
}

/// Scanned VLog frame tuple `(ptr, commit_seq, pk_bytes, uncompressed_val)`.
pub(crate) type ScannedVLogFrame = (VLogPtr, CommitSeq, Vec<u8>, Vec<u8>);

/// Relocated VLog frame tuple `(old_ptr, new_ptr, pk_bytes, commit_seq)` produced by GC.
pub(crate) type RelocatedVLogFrame = (VLogPtr, VLogPtr, Vec<u8>, CommitSeq);

/// Sequentially scans and validates every frame in `file` for GC or full `verify()`.
pub(crate) fn scan_vlog_live_frames(
    file: &dyn ReadAt,
    vlog_id: SegmentId,
) -> Result<Vec<ScannedVLogFrame>, DbError> {
    let file_len = file.len();
    if (file_len & 7) != 0 {
        return Err(DbError::CorruptVLog("VLog file length is not 8B-aligned"));
    }
    let mut out = Vec::new();
    let mut decomp = BlockDecompressor::new();
    let mut off = 0u64;
    let mut pad_buf = [0u8; 7];

    while off < file_len {
        let (hdr, pk, val) = read_frame_at_with_decomp(file, off, None, None, &mut decomp)?;
        let unaligned_end = off
            .checked_add(VLOG_FRAME_HEADER_LEN as u64)
            .and_then(|v| v.checked_add(u64::from(hdr.key_len)))
            .and_then(|v| v.checked_add(u64::from(hdr.stored_val_len)))
            .ok_or(DbError::CorruptVLog("VLog scan offset overflow"))?;
        let aligned_len = hdr.aligned_frame_len()?;
        let next_off = off
            .checked_add(aligned_len)
            .ok_or(DbError::CorruptVLog("VLog scan next offset overflow"))?;
        if next_off > file_len {
            return Err(DbError::CorruptVLog(
                "truncated VLog frame alignment padding",
            ));
        }
        let pad_len = (next_off - unaligned_end) as usize;
        if pad_len > 0 {
            file.read_exact_at(unaligned_end, &mut pad_buf[..pad_len])?;
            if !pad_buf[..pad_len].iter().all(|&b| b == 0) {
                return Err(DbError::CorruptVLog("non-zero VLog alignment padding"));
            }
        }
        let ptr = VLogPtr {
            vlog_file_id: vlog_id,
            frame_offset: off,
            stored_val_len: hdr.stored_val_len,
            expected_payload_crc32c_masked: hdr.payload_crc32c_masked,
        };
        out.push((ptr, hdr.tx_commit_seq, pk, val));
        off = next_off;
    }
    Ok(out)
}

/// Relocates live frames from `source_file` into `dest` for VLog garbage collection.
///
/// Returns `(old_ptr, new_ptr, pk_bytes, commit_seq)` for each frame where `is_live` returns `true`.
pub(crate) fn compact_live_values<F>(
    source_file: &dyn ReadAt,
    source_vlog_id: SegmentId,
    dest: &mut VLogWriter,
    compress: bool,
    mut is_live: F,
) -> Result<Vec<RelocatedVLogFrame>, DbError>
where
    F: FnMut(VLogPtr, CommitSeq, &[u8]) -> bool,
{
    let frames = scan_vlog_live_frames(source_file, source_vlog_id)?;
    let mut relocated = Vec::new();
    for (old_ptr, seq, pk, val) in frames {
        if is_live(old_ptr, seq, &pk) {
            let new_ptr = dest.append_frame(seq, &pk, &val, compress)?;
            relocated.push((old_ptr, new_ptr, pk, seq));
        }
    }
    Ok(relocated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::store::test_vfs::MemStoreVfs;
    use alloc::vec;

    #[test]
    fn vlog_open_append_rollover_and_empty_scan() {
        let vfs = MemStoreVfs::new();
        let mut w = VLogWriter::create(&vfs, 10).unwrap();
        let ro0 = vfs.open_read_only(&seg_name_vlog(10)).unwrap();
        assert!(scan_vlog_live_frames(ro0.as_ref(), 10).unwrap().is_empty());

        let p1 = w.append_frame(1, b"k1", b"val1", false).unwrap();
        w.sync_data().unwrap();
        assert!(w.should_rollover(1));
        assert!(!w.should_rollover(10_000));
        drop(w);

        let f = vfs.open_file(&seg_name_vlog(10)).unwrap();
        let mut w_re = VLogWriter::open_append(f, 10).unwrap();
        let p2 = w_re.append_frame(2, b"k2", b"val2", false).unwrap();
        let old = w_re.rollover(&vfs, 11).unwrap();
        assert_eq!(old, 10);
        assert_eq!(w_re.file_id(), 11);
        assert_eq!(w_re.len(), 0);
        assert!(p2.frame_offset > p1.frame_offset);

        let frames = scan_vlog_live_frames(ro0.as_ref(), 10).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].0, p1);
        assert_eq!(frames[1].0, p2);
    }

    #[test]
    fn vlog_roundtrip_compression_parental_crc_and_gc() {
        let vfs = MemStoreVfs::new();
        let mut w = VLogWriter::create(&vfs, 1).unwrap();

        let big_comp = vec![b'A'; if cfg!(miri) { 512 } else { 4096 }];
        let uncomp_len = if cfg!(miri) { 256 } else { 1500 };
        let mut uncomp = Vec::with_capacity(uncomp_len);
        let mut x = 1u32;
        for _ in 0..uncomp_len {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            uncomp.push((x >> 24) as u8);
        }

        let p1 = w.append_frame(10, b"pk1", &big_comp, true).unwrap();
        let p2 = w.append_frame(11, b"pk2", &uncomp, true).unwrap();
        let p3 = w.append_frame(12, b"pk3", b"small-val", false).unwrap();
        assert!(p1.stored_val_len < big_comp.len() as u32);
        assert_eq!(p2.stored_val_len as usize, uncomp.len());
        assert_eq!(p1.frame_offset % 8, 0);
        assert_eq!(p2.frame_offset % 8, 0);
        assert_eq!(p3.frame_offset % 8, 0);
        w.sync_data().unwrap();
        drop(w);

        let ro = vfs.open_read_only(&seg_name_vlog(1)).unwrap();
        assert_eq!(
            read_vlog_frame(ro.as_ref(), p1, Some(b"pk1")).unwrap(),
            (b"pk1".to_vec(), big_comp.clone())
        );
        assert_eq!(
            read_vlog_frame(ro.as_ref(), p2, Some(b"pk2")).unwrap(),
            (b"pk2".to_vec(), uncomp.clone())
        );

        // Wrong expected PK rejected.
        assert!(matches!(
            read_vlog_frame(ro.as_ref(), p1, Some(b"wrong")),
            Err(DbError::CorruptVLog(_))
        ));

        // Parental CRC mismatch detected (misdirected pointer).
        let mut bad_ptr = p1;
        bad_ptr.expected_payload_crc32c_masked ^= 1;
        assert!(matches!(
            read_vlog_frame(ro.as_ref(), bad_ptr, None),
            Err(DbError::ChecksumMismatch(_))
        ));

        // GC compaction keeps only pk1 and pk3, dropping dead pk2.
        let mut w2 = VLogWriter::create(&vfs, 2).unwrap();
        let reloc =
            compact_live_values(ro.as_ref(), 1, &mut w2, true, |_ptr, _seq, pk| pk != b"pk2")
                .unwrap();
        w2.sync_data().unwrap();
        assert_eq!(reloc.len(), 2);
        assert_eq!(reloc[0].0, p1);
        assert_eq!(reloc[0].1.vlog_file_id, 2);
        assert_eq!(reloc[1].0, p3);
        let ro2 = vfs.open_read_only(&seg_name_vlog(2)).unwrap();
        assert_eq!(
            read_vlog_frame(ro2.as_ref(), reloc[0].1, Some(b"pk1")).unwrap(),
            (b"pk1".to_vec(), big_comp)
        );
        assert_eq!(
            read_vlog_frame(ro2.as_ref(), reloc[1].1, Some(b"pk3")).unwrap(),
            (b"pk3".to_vec(), b"small-val".to_vec())
        );

        // Latent payload bit-flip caught by both direct read and scan.
        let mut raw = vfs.raw_bytes(&seg_name_vlog(1)).unwrap();
        raw[VLOG_FRAME_HEADER_LEN + 4] ^= 0x40;
        vfs.overwrite_raw(&seg_name_vlog(1), raw);
        assert!(matches!(
            read_vlog_frame(ro.as_ref(), p1, None),
            Err(DbError::ChecksumMismatch(_))
        ));
        assert!(matches!(
            scan_vlog_live_frames(ro.as_ref(), 1),
            Err(DbError::ChecksumMismatch(_))
        ));
    }
}
