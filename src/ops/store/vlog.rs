//! WiscKey-style append-only out-of-line large-value log (`VLOG-{id:016x}.vlg`) with parental
//! CRC32C verification, optional `LZ4_RAW` compression, streaming scan/GC, and committed-floor
//! torn-tail recovery.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::formats::sty::wire::check_decompression_budget;
use crate::host::{ReadAt, StoreFile, StoreVfs};
use crate::io::checksum::{Crc32c, mask_crc32c};
use crate::io::compress::{BlockDecompressor, Codec};

use super::wire::{
    LeCursor, compute_masked_crc, copy_vec, decompress_lz4_checked, push_le, try_compress_lz4,
    try_reserve_exact_checked, verify_masked_crc, wire_usize,
};
use super::{CommitSeq, DbError, SegmentId, SegmentKind, ensure};

pub(crate) const VLOG_MAGIC: [u8; 4] = *b"STYV";
pub(crate) const VLOG_FRAME_HEADER_LEN: usize = 32;
pub(crate) const VLOG_PTR_LEN: usize = 24;
pub(crate) const VLOG_MAX_VALUE_BYTES: usize = 64 * 1024 * 1024;
const VLOG_CODEC_MASK: u16 = 0x000F;
const VLOG_CODEC_NONE: u16 = 0;
const VLOG_CODEC_LZ4_RAW: u16 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct VLogPtr {
    pub vlog_file_id: SegmentId,
    pub frame_offset: u64,
    pub stored_val_len: u32,
    pub expected_payload_crc32c_masked: u32,
}

impl VLogPtr {
    #[must_use]
    pub(crate) fn encode(&self) -> [u8; VLOG_PTR_LEN] {
        let mut v = Vec::with_capacity(VLOG_PTR_LEN);
        push_le!(
            v,
            self.vlog_file_id,
            self.frame_offset,
            self.stored_val_len,
            self.expected_payload_crc32c_masked
        );
        v.as_chunks::<VLOG_PTR_LEN>().0[0]
    }
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, DbError> {
        if bytes.len() != VLOG_PTR_LEN {
            return Err(DbError::CorruptVLog("invalid VLogPtr length"));
        }
        let mut c = LeCursor::new(bytes, DbError::CorruptVLog);
        let (vlog_file_id, frame_offset) = (c.u64("vid")?, c.u64("off")?);
        if (frame_offset & 7) != 0 {
            return Err(DbError::CorruptVLog("unaligned VLogPtr frame_offset"));
        }
        Ok(Self {
            vlog_file_id,
            frame_offset,
            stored_val_len: c.u32("len")?,
            expected_payload_crc32c_masked: c.u32("crc")?,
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
        let mut v = Vec::with_capacity(VLOG_FRAME_HEADER_LEN);
        v.extend_from_slice(&VLOG_MAGIC);
        push_le!(
            v,
            self.flags,
            self.key_len,
            self.tx_commit_seq,
            self.stored_val_len,
            self.uncompressed_val_len,
            self.payload_crc32c_masked
        );
        push_le!(v, compute_masked_crc(&v));
        v.as_chunks::<VLOG_FRAME_HEADER_LEN>().0[0]
    }
    fn decode(raw: &[u8; VLOG_FRAME_HEADER_LEN]) -> Result<Self, DbError> {
        verify_masked_crc(
            &raw[0..28],
            u32::from_le_bytes(raw[28..32].as_chunks::<4>().0[0]),
            "VLog hdr",
        )?;
        let mut c = LeCursor::new(&raw[..28], DbError::CorruptVLog);
        ensure!(
            c.array::<4>("m")? == VLOG_MAGIC,
            DbError::CorruptVLog("VLog magic")
        );
        let (flags, key_len) = (c.u16("f")?, c.u16("k")?);
        let codec_id = flags & VLOG_CODEC_MASK;
        ensure!(
            (flags & !VLOG_CODEC_MASK) == 0
                && matches!(codec_id, VLOG_CODEC_NONE | VLOG_CODEC_LZ4_RAW),
            DbError::CorruptVLog("VLog flags")
        );
        let (tx_commit_seq, stored_val_len, uncompressed_val_len, payload_crc32c_masked) =
            (c.u64("s")?, c.u32("sl")?, c.u32("ul")?, c.u32("c")?);
        let (uncomp, stored) = (
            wire_usize(u64::from(uncompressed_val_len), DbError::OutOfMemory)?,
            wire_usize(u64::from(stored_val_len), DbError::OutOfMemory)?,
        );
        ensure!(
            uncomp <= VLOG_MAX_VALUE_BYTES && stored <= VLOG_MAX_VALUE_BYTES,
            DbError::OutOfMemory
        );
        ensure!(
            codec_id != VLOG_CODEC_NONE || stored == uncomp,
            DbError::CorruptVLog("VLog len mismatch")
        );
        if codec_id == VLOG_CODEC_LZ4_RAW {
            check_decompression_budget(stored, uncomp, VLOG_MAX_VALUE_BYTES, "VLog LZ4")
                .map_err(|_| DbError::CorruptVLog("VLog LZ4 ratio"))?;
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
        (VLOG_FRAME_HEADER_LEN as u64)
            .checked_add(u64::from(self.key_len))
            .and_then(|v| v.checked_add(u64::from(self.stored_val_len)))
            .and_then(|v| v.checked_add(7))
            .map(|v| v & !7)
            .ok_or(DbError::CorruptVLog("VLog frame size overflow"))
    }
}

pub(crate) struct VLogWriter {
    file: Box<dyn StoreFile>,
    vlog_id: SegmentId,
    offset: u64,
}

impl VLogWriter {
    pub(crate) fn create_unsynced(vfs: &dyn StoreVfs, vlog_id: SegmentId) -> Result<Self, DbError> {
        Ok(Self {
            file: vfs.create_file(&SegmentKind::VLog.file_name(vlog_id))?,
            vlog_id,
            offset: 0,
        })
    }
    pub(crate) fn open_append(
        file: Box<dyn StoreFile>,
        vlog_id: SegmentId,
    ) -> Result<Self, DbError> {
        let len = file.file_len()?;
        if (len & 7) != 0 {
            return Err(DbError::CorruptVLog("existing VLog not 8B-aligned"));
        }
        Ok(Self {
            file,
            vlog_id,
            offset: len,
        })
    }
    pub(crate) fn append_frame(
        &mut self,
        seq: CommitSeq,
        pk: &[u8],
        val: &[u8],
        compress: bool,
    ) -> Result<VLogPtr, DbError> {
        ensure!(
            val.len() <= VLOG_MAX_VALUE_BYTES,
            DbError::InvalidArgument("VLog > 64 MiB")
        );
        let key_len =
            u16::try_from(pk.len()).map_err(|_| DbError::InvalidArgument("VLog key > u16"))?;
        let uncomp_len =
            u32::try_from(val.len()).map_err(|_| DbError::InvalidArgument("VLog val > u32"))?;
        let comp = compress
            .then(|| try_compress_lz4(val, 0))
            .transpose()?
            .flatten();
        let (stored, flags) = match comp.as_deref() {
            Some(c) => (c, VLOG_CODEC_LZ4_RAW),
            None => (val, VLOG_CODEC_NONE),
        };
        let stored_len =
            u32::try_from(stored.len()).map_err(|_| DbError::InvalidArgument("VLog > u32"))?;
        let mut crc = Crc32c::new();
        crc.update(pk);
        crc.update(stored);
        let pcrc = mask_crc32c(crc.finalize());
        let hdr = VLogFrameHeader {
            flags,
            key_len,
            tx_commit_seq: seq,
            stored_val_len: stored_len,
            uncompressed_val_len: uncomp_len,
            payload_crc32c_masked: pcrc,
        };
        let aligned = wire_usize(hdr.aligned_frame_len()?, DbError::OutOfMemory)?;
        let off = self.offset;
        let next = off
            .checked_add(aligned as u64)
            .ok_or(DbError::CorruptVLog("VLog off ovf"))?;
        let mut frame = Vec::new();
        try_reserve_exact_checked(&mut frame, aligned)?;
        frame.extend_from_slice(&hdr.encode());
        frame.extend_from_slice(pk);
        frame.extend_from_slice(stored);
        frame.resize(aligned, 0);
        self.file.write_all_at(off, &frame)?;
        self.offset = next;
        Ok(VLogPtr {
            vlog_file_id: self.vlog_id,
            frame_offset: off,
            stored_val_len: stored_len,
            expected_payload_crc32c_masked: pcrc,
        })
    }
    pub(crate) fn truncate_unsynced(&mut self, new_len: u64) -> Result<(), DbError> {
        self.file.set_len(new_len)?;
        self.offset = new_len;
        Ok(())
    }
    #[inline]
    pub(crate) const fn should_rollover(&self, rollover_bytes: u64) -> bool {
        rollover_bytes > 0 && self.offset >= rollover_bytes
    }
    #[inline]
    pub(crate) fn sync_data(&self) -> Result<(), DbError> {
        self.file.sync_data().map_err(DbError::from)
    }
    #[inline]
    pub(crate) const fn file_id(&self) -> SegmentId {
        self.vlog_id
    }
    #[inline]
    pub(crate) const fn len(&self) -> u64 {
        self.offset
    }
}

fn read_frame_at_with_decomp(
    file: &dyn ReadAt,
    offset: u64,
    exp_ptr: Option<VLogPtr>,
    exp_pk: Option<&[u8]>,
    decomp: &mut BlockDecompressor,
) -> Result<(VLogFrameHeader, Vec<u8>, Vec<u8>), DbError> {
    ensure!(
        (offset & 7) == 0,
        DbError::CorruptVLog("unaligned VLog off")
    );
    let mut raw = [0u8; VLOG_FRAME_HEADER_LEN];
    file.read_exact_at(offset, &mut raw)?;
    let hdr = VLogFrameHeader::decode(&raw)?;
    if let Some(p) = exp_ptr {
        ensure!(
            hdr.stored_val_len == p.stored_val_len,
            DbError::CorruptVLog("VLog len")
        );
        ensure!(
            hdr.payload_crc32c_masked == p.expected_payload_crc32c_masked,
            DbError::ChecksumMismatch("VLog parental CRC")
        );
    }
    let klen = usize::from(hdr.key_len);
    let slen = wire_usize(u64::from(hdr.stored_val_len), DbError::OutOfMemory)?;
    let ulen = wire_usize(u64::from(hdr.uncompressed_val_len), DbError::OutOfMemory)?;
    let plen = klen.checked_add(slen).ok_or(DbError::OutOfMemory)?;
    let mut payload = Vec::new();
    try_reserve_exact_checked(&mut payload, plen)?;
    payload.resize(plen, 0);
    file.read_exact_at(
        offset
            .checked_add(VLOG_FRAME_HEADER_LEN as u64)
            .ok_or(DbError::CorruptVLog("off"))?,
        &mut payload,
    )?;
    verify_masked_crc(&payload, hdr.payload_crc32c_masked, "VLog payload CRC")?;
    let (pk, vs) = payload.split_at(klen);
    ensure!(
        exp_pk.is_none_or(|e| pk == e),
        DbError::CorruptVLog("VLog PK mismatch")
    );
    let val = match hdr.codec() {
        Codec::Uncompressed => copy_vec(vs)?,
        Codec::Lz4Raw => decompress_lz4_checked(
            decomp,
            vs,
            ulen,
            VLOG_MAX_VALUE_BYTES,
            DbError::CorruptVLog,
            "VLog LZ4",
        )?,
        _ => return Err(DbError::CorruptVLog("VLog codec")),
    };
    Ok((hdr, copy_vec(pk)?, val))
}

pub(crate) fn read_vlog_frame_with_len(
    file: &dyn ReadAt,
    ptr: VLogPtr,
    exp_pk: Option<&[u8]>,
) -> Result<(Vec<u8>, Vec<u8>, u64), DbError> {
    let (hdr, pk, val) = read_frame_at_with_decomp(
        file,
        ptr.frame_offset,
        Some(ptr),
        exp_pk,
        &mut BlockDecompressor::new(),
    )?;
    Ok((pk, val, hdr.aligned_frame_len()?))
}
#[cfg(test)]
pub(crate) fn read_vlog_frame(
    file: &dyn ReadAt,
    ptr: VLogPtr,
    exp_pk: Option<&[u8]>,
) -> Result<(Vec<u8>, Vec<u8>), DbError> {
    read_vlog_frame_with_len(file, ptr, exp_pk).map(|(pk, val, _)| (pk, val))
}

pub(crate) type RelocatedVLogFrame = (VLogPtr, VLogPtr, Vec<u8>, CommitSeq);

fn has_later_valid_vlog_header(file: &dyn ReadAt, file_len: u64, start_off: u64) -> bool {
    let mut hdr_raw = [0u8; VLOG_FRAME_HEADER_LEN];
    let mut pos = start_off.saturating_add(8);
    while pos.saturating_add(VLOG_FRAME_HEADER_LEN as u64) <= file_len {
        if file.read_exact_at(pos, &mut hdr_raw).is_ok()
            && hdr_raw[0..4] == VLOG_MAGIC
            && VLogFrameHeader::decode(&hdr_raw).is_ok()
        {
            return true;
        }
        pos = pos.saturating_add(8);
    }
    false
}

pub(crate) fn visit_vlog_frames<F>(
    file: &dyn ReadAt,
    vlog_id: SegmentId,
    committed_floor: u64,
    allow_torn_tail: bool,
    mut on_frame: F,
) -> Result<u64, DbError>
where
    F: FnMut(VLogPtr, CommitSeq, Vec<u8>, Vec<u8>) -> Result<(), DbError>,
{
    let file_len = file.len();
    ensure!(
        file_len >= committed_floor && (allow_torn_tail || (file_len & 7) == 0),
        DbError::CorruptVLog("VLog len")
    );
    let (mut decomp, mut off, mut pad) = (BlockDecompressor::new(), 0u64, [0u8; 7]);
    while off < file_len {
        let step = (|| -> Result<(VLogFrameHeader, Vec<u8>, Vec<u8>, u64), DbError> {
            let (hdr, pk, val) = read_frame_at_with_decomp(file, off, None, None, &mut decomp)?;
            let raw_end = off
                .checked_add(VLOG_FRAME_HEADER_LEN as u64 + u64::from(hdr.key_len))
                .and_then(|v| v.checked_add(u64::from(hdr.stored_val_len)))
                .ok_or(DbError::CorruptVLog("scan ovf"))?;
            let next = off
                .checked_add(hdr.aligned_frame_len()?)
                .ok_or(DbError::CorruptVLog("next ovf"))?;
            ensure!(next <= file_len, DbError::CorruptVLog("truncated VLog pad"));
            let plen = (next - raw_end) as usize;
            if plen > 0 {
                file.read_exact_at(raw_end, &mut pad[..plen])?;
                ensure!(
                    pad[..plen].iter().all(|&b| b == 0),
                    DbError::CorruptVLog("non-zero VLog pad")
                );
            }
            Ok((hdr, pk, val, next))
        })();
        match step {
            Ok((hdr, pk, val, next)) => {
                let ptr = VLogPtr {
                    vlog_file_id: vlog_id,
                    frame_offset: off,
                    stored_val_len: hdr.stored_val_len,
                    expected_payload_crc32c_masked: hdr.payload_crc32c_masked,
                };
                on_frame(ptr, hdr.tx_commit_seq, pk, val)?;
                off = next;
            }
            Err(_)
                if allow_torn_tail
                    && off >= committed_floor
                    && !has_later_valid_vlog_header(file, file_len, off) =>
            {
                return Ok(off);
            }
            Err(e) => return Err(e),
        }
    }
    Ok(off)
}

pub(crate) fn verify_vlog_file(
    file: &dyn ReadAt,
    vid: SegmentId,
    floor: u64,
    allow_torn: bool,
) -> Result<u64, DbError> {
    visit_vlog_frames(file, vid, floor, allow_torn, |_, _, _, _| Ok(()))
}

pub(crate) fn recover_vlog_tail(
    file: &dyn StoreFile,
    vid: SegmentId,
    floor: u64,
) -> Result<u64, DbError> {
    let vlen = verify_vlog_file(file, vid, floor, true)?;
    if vlen < file.file_len()? {
        file.set_len(vlen)?;
        file.sync_data()?;
    }
    Ok(vlen)
}

pub(crate) fn compact_live_values<F>(
    src: &dyn ReadAt,
    src_id: SegmentId,
    dest: &mut VLogWriter,
    compress: bool,
    mut is_live: F,
) -> Result<Vec<RelocatedVLogFrame>, DbError>
where
    F: FnMut(VLogPtr, CommitSeq, &[u8]) -> bool,
{
    let mut reloc = Vec::new();
    visit_vlog_frames(src, src_id, 0, false, |old, seq, pk, val| {
        if is_live(old, seq, &pk) {
            reloc.push((old, dest.append_frame(seq, &pk, &val, compress)?, pk, seq));
        }
        Ok(())
    })?;
    Ok(reloc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::store::test_vfs::MemStoreVfs;
    use alloc::vec;

    fn create_synced(vfs: &dyn StoreVfs, id: SegmentId) -> VLogWriter {
        let w = VLogWriter::create_unsynced(vfs, id).unwrap();
        w.sync_data().unwrap();
        vfs.sync_dir().unwrap();
        w
    }

    type ScannedVLogFrame = (VLogPtr, CommitSeq, Vec<u8>, Vec<u8>);

    fn scan_all(file: &dyn ReadAt, id: SegmentId) -> Result<Vec<ScannedVLogFrame>, DbError> {
        let mut out = Vec::new();
        visit_vlog_frames(file, id, 0, false, |p, s, k, v| {
            out.push((p, s, k, v));
            Ok(())
        })?;
        Ok(out)
    }

    #[test]
    fn vlog_open_append_recovery_and_empty_scan() {
        let vfs = MemStoreVfs::new();
        let mut w = create_synced(&vfs, 10);
        let name = SegmentKind::VLog.file_name(10);
        let ro0 = vfs.open_read_only(&name).unwrap();
        assert!(scan_all(ro0.as_ref(), 10).unwrap().is_empty());

        let p1 = w.append_frame(1, b"k1", b"val1", false).unwrap();
        w.sync_data().unwrap();
        let floor = w.len();
        assert!(w.should_rollover(1));
        assert!(!w.should_rollover(10_000));
        drop(w);

        let mut raw = vfs.raw_bytes(&name).unwrap();
        raw.extend_from_slice(&[0x53, 0x54, 0x59, 0x56, 0xFF]);
        vfs.overwrite_raw(&name, raw);
        let f = vfs.open_file(&name).unwrap();
        assert_eq!(recover_vlog_tail(f.as_ref(), 10, floor).unwrap(), floor);
        let mut w_re = VLogWriter::open_append(f, 10).unwrap();
        let p2 = w_re.append_frame(2, b"k2", b"val2", false).unwrap();
        assert!(p2.frame_offset > p1.frame_offset);
        drop(w_re);

        let frames = scan_all(ro0.as_ref(), 10).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].0, p1);
        assert_eq!(frames[1].0, p2);

        let mut bad = vfs.raw_bytes(&name).unwrap();
        bad[VLOG_FRAME_HEADER_LEN + 2] ^= 0x80;
        vfs.overwrite_raw(&name, bad);
        let f2 = vfs.open_file(&name).unwrap();
        assert!(matches!(
            recover_vlog_tail(f2.as_ref(), 10, floor),
            Err(DbError::ChecksumMismatch(_))
        ));
        assert_eq!(f2.file_len().unwrap(), ro0.len());
    }

    #[test]
    fn vlog_roundtrip_compression_parental_crc_and_gc() {
        let vfs = MemStoreVfs::new();
        let mut w = create_synced(&vfs, 1);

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
        let _p3 = w.append_frame(12, b"pk3", b"small-val", false).unwrap();
        assert!(p1.stored_val_len < big_comp.len() as u32);
        assert_eq!(p2.stored_val_len as usize, uncomp.len());
        assert_eq!(p1.frame_offset % 8, 0);
        w.sync_data().unwrap();
        drop(w);

        let name1 = SegmentKind::VLog.file_name(1);
        let ro = vfs.open_read_only(&name1).unwrap();
        assert_eq!(
            read_vlog_frame(ro.as_ref(), p1, Some(b"pk1")).unwrap(),
            (b"pk1".to_vec(), big_comp.clone())
        );
        assert_eq!(
            read_vlog_frame(ro.as_ref(), p2, Some(b"pk2")).unwrap(),
            (b"pk2".to_vec(), uncomp.clone())
        );
        assert!(matches!(
            read_vlog_frame(ro.as_ref(), p1, Some(b"wrong")),
            Err(DbError::CorruptVLog(_))
        ));
        let mut bad_ptr = p1;
        bad_ptr.expected_payload_crc32c_masked ^= 1;
        assert!(matches!(
            read_vlog_frame(ro.as_ref(), bad_ptr, None),
            Err(DbError::ChecksumMismatch(_))
        ));

        let mut w2 = create_synced(&vfs, 2);
        let reloc =
            compact_live_values(ro.as_ref(), 1, &mut w2, true, |_ptr, _seq, pk| pk != b"pk2")
                .unwrap();
        w2.sync_data().unwrap();
        assert_eq!(reloc.len(), 2);
        let ro2 = vfs.open_read_only(&SegmentKind::VLog.file_name(2)).unwrap();
        assert_eq!(
            read_vlog_frame(ro2.as_ref(), reloc[0].1, Some(b"pk1")).unwrap(),
            (b"pk1".to_vec(), big_comp)
        );
        assert_eq!(
            read_vlog_frame(ro2.as_ref(), reloc[1].1, Some(b"pk3")).unwrap(),
            (b"pk3".to_vec(), b"small-val".to_vec())
        );

        let mut raw = vfs.raw_bytes(&name1).unwrap();
        raw[VLOG_FRAME_HEADER_LEN + 4] ^= 0x40;
        vfs.overwrite_raw(&name1, raw);
        assert!(matches!(
            read_vlog_frame(ro.as_ref(), p1, None),
            Err(DbError::ChecksumMismatch(_))
        ));
        assert!(matches!(
            verify_vlog_file(ro.as_ref(), 1, 0, false),
            Err(DbError::ChecksumMismatch(_))
        ));
    }
}
