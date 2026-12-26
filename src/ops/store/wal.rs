//! Recyclable 32 KiB block-framed write-ahead log (`WAL-{id:016x}.wal`) and shared block log
//! engine reused by `MANIFEST-{id:016x}.mnf`.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::host::{ReadAt, StoreFile, StoreVfs};
use crate::io::checksum::{Crc32c, crc32c, mask_crc32c, unmask_crc32c};
use crate::io::compress::{BlockDecompressor, Codec, CompressError, compress_block};

use super::vlog::{VLOG_PTR_LEN, VLogPtr};
use super::wire::{
    LeCursor, decode_table_def, encode_table_def, try_reserve_exact_checked, wire_usize,
};
use super::{CommitSeq, DbError, SegmentId, TableDef, TableId, TxId, seg_name_wal};

/// Fixed block size (`32 KiB`) for `WAL-*.wal` and `MANIFEST-*.mnf` files.
pub(crate) const WAL_BLOCK_SIZE: usize = 32_768;
/// Fixed 16-byte fragment header size.
pub(crate) const WAL_HEADER_LEN: usize = 16;
/// Maximum payload bytes fitting inside a single 32 KiB block fragment.
pub(crate) const WAL_MAX_FRAGMENT_PAYLOAD: usize = WAL_BLOCK_SIZE - WAL_HEADER_LEN;
/// Maximum reassembled logical record size (`64 MiB`) guarding against OOM bombs.
pub(crate) const WAL_MAX_RECORD_BYTES: usize = 64 * 1024 * 1024;
const WAL_MAX_DECOMP_RATIO: usize = 256;
const WAL_MIN_DECOMP_ALLOWANCE: usize = 65_536;

/// `rec_flags` bit indicating the logical record payload is `[uncomp_len: u32 LE][lz4_raw]`.
pub(crate) const WAL_FLAG_BATCH_LZ4_RAW: u8 = 1 << 0;
/// `rec_flags` bit indicating the commit batch references one or more `VLOG-*.vlg` frames.
pub(crate) const WAL_FLAG_HAS_VLOG_PTRS: u8 = 1 << 1;

const WAL_BATCH_MAGIC: [u8; 4] = *b"WBTX";
const WAL_OP_PUT_INLINE: u8 = 1;
const WAL_OP_PUT_VLOG_PTR: u8 = 2;
const WAL_OP_DELETE_KEY: u8 = 3;
const WAL_OP_DDL: u8 = 4;
const WAL_OP_IGNORABLE_BIT: u8 = 0x80;
const WAL_DDL_CREATE_TABLE: u8 = 1;
const WAL_DDL_DROP_TABLE: u8 = 2;

/// Physical fragment type stored in the 16-byte `WalRecordHeader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum RecType {
    ZeroPad = 0,
    Full = 1,
    First = 2,
    Middle = 3,
    Last = 4,
    CheckpointBarrier = 5,
}

impl RecType {
    #[inline]
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::ZeroPad),
            1 => Some(Self::Full),
            2 => Some(Self::First),
            3 => Some(Self::Middle),
            4 => Some(Self::Last),
            5 => Some(Self::CheckpointBarrier),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FragmentHeader {
    crc32c_masked: u32,
    payload_len: u16,
    rec_type: u8,
    rec_flags: u8,
    wal_segment_id: SegmentId,
}

impl FragmentHeader {
    #[inline]
    fn decode(raw: &[u8; WAL_HEADER_LEN]) -> Self {
        Self {
            crc32c_masked: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            payload_len: u16::from_le_bytes([raw[4], raw[5]]),
            rec_type: raw[6],
            rec_flags: raw[7],
            wal_segment_id: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
        }
    }

    #[inline]
    fn encode_with_payload(
        rec_type: RecType,
        rec_flags: u8,
        wal_segment_id: SegmentId,
        payload: &[u8],
    ) -> [u8; WAL_HEADER_LEN] {
        let mut hdr = [0u8; WAL_HEADER_LEN];
        let payload_len = payload.len() as u16;
        hdr[4..6].copy_from_slice(&payload_len.to_le_bytes());
        hdr[6] = rec_type as u8;
        hdr[7] = rec_flags;
        hdr[8..16].copy_from_slice(&wal_segment_id.to_le_bytes());
        let mut crc = Crc32c::new();
        crc.update(&hdr[4..16]);
        crc.update(payload);
        let masked = mask_crc32c(crc.finalize());
        hdr[0..4].copy_from_slice(&masked.to_le_bytes());
        hdr
    }

    #[inline]
    fn verify_crc(&self, header_and_payload: &[u8]) -> bool {
        let raw = crc32c(header_and_payload);
        raw == unmask_crc32c(self.crc32c_masked) && mask_crc32c(raw) == self.crc32c_masked
    }
}

/// Append-only 32 KiB block-framed log writer shared by WAL and MANIFEST files.
pub(crate) struct BlockLogWriter {
    file: Box<dyn StoreFile>,
    segment_id: SegmentId,
    offset: u64,
    block_off: usize,
}

impl BlockLogWriter {
    /// Creates a brand-new empty block log file named `name` on `vfs`.
    pub(crate) fn create(
        vfs: &dyn StoreVfs,
        name: &str,
        segment_id: SegmentId,
    ) -> Result<Self, DbError> {
        let file = vfs.create_file(name)?;
        Ok(Self {
            file,
            segment_id,
            offset: 0,
            block_off: 0,
        })
    }

    /// Opens an existing block log file positioned to append starting at `valid_len`.
    pub(crate) fn open_append(
        file: Box<dyn StoreFile>,
        segment_id: SegmentId,
        valid_len: u64,
    ) -> Result<Self, DbError> {
        let block_off = (valid_len % (WAL_BLOCK_SIZE as u64)) as usize;
        Ok(Self {
            file,
            segment_id,
            offset: valid_len,
            block_off,
        })
    }

    /// Appends a logical record, fragmenting cleanly across 32 KiB block boundaries.
    pub(crate) fn append_record(
        &mut self,
        payload: &[u8],
        flags: u8,
        compress_lz4: bool,
    ) -> Result<u64, DbError> {
        self.append_record_with_crc(payload, flags, compress_lz4, None)
    }

    /// Appends a logical record and feeds every emitted wire byte into `running_crc` if supplied.
    pub(crate) fn append_record_with_crc(
        &mut self,
        payload: &[u8],
        flags: u8,
        compress_lz4: bool,
        running_crc: Option<&mut Crc32c>,
    ) -> Result<u64, DbError> {
        if payload.len() > WAL_MAX_RECORD_BYTES {
            return Err(DbError::InvalidArgument("WAL record exceeds 64 MiB limit"));
        }
        let mut comp_buf = Vec::new();
        let (wire_payload, wire_flags) = if compress_lz4 && payload.len() >= 32 {
            let mut tmp = Vec::new();
            match compress_block(Codec::Lz4Raw, payload, &mut tmp) {
                Ok(()) if tmp.len().saturating_add(4) < payload.len() => {
                    let uncomp_len = u32::try_from(payload.len())
                        .map_err(|_| DbError::InvalidArgument("WAL record exceeds u32"))?;
                    try_reserve_exact_checked(&mut comp_buf, 4 + tmp.len())?;
                    comp_buf.extend_from_slice(&uncomp_len.to_le_bytes());
                    comp_buf.extend_from_slice(&tmp);
                    (comp_buf.as_slice(), flags | WAL_FLAG_BATCH_LZ4_RAW)
                }
                Ok(()) => (payload, flags & !WAL_FLAG_BATCH_LZ4_RAW),
                Err(CompressError::OutOfMemory) => return Err(DbError::OutOfMemory),
                Err(_) => (payload, flags & !WAL_FLAG_BATCH_LZ4_RAW),
            }
        } else {
            (payload, flags & !WAL_FLAG_BATCH_LZ4_RAW)
        };
        self.write_fragmented(wire_payload, wire_flags, false, running_crc)
    }

    /// Appends a single-fragment [`RecType::CheckpointBarrier`] marker record.
    pub(crate) fn append_checkpoint_barrier(&mut self, payload: &[u8]) -> Result<u64, DbError> {
        if payload.len() > WAL_MAX_FRAGMENT_PAYLOAD {
            return Err(DbError::InvalidArgument(
                "checkpoint barrier payload exceeds single block",
            ));
        }
        self.write_fragmented(payload, 0, true, None)
    }

    fn write_fragmented(
        &mut self,
        payload: &[u8],
        flags: u8,
        is_barrier: bool,
        mut running_crc: Option<&mut Crc32c>,
    ) -> Result<u64, DbError> {
        // Stage entire wire emission into a buffer so short/ENOSPC writes do not advance offset.
        let frag_est = payload.len() / WAL_MAX_FRAGMENT_PAYLOAD + 2;
        let est_bytes = payload
            .len()
            .checked_add(frag_est.saturating_mul(WAL_HEADER_LEN + WAL_HEADER_LEN))
            .ok_or(DbError::OutOfMemory)?;
        let mut staged = Vec::new();
        try_reserve_exact_checked(&mut staged, est_bytes)?;

        let mut cur_block_off = self.block_off;
        if is_barrier {
            let need = WAL_HEADER_LEN + payload.len();
            let rem = WAL_BLOCK_SIZE - cur_block_off;
            if rem < need {
                staged.resize(staged.len() + rem, 0);
                cur_block_off = 0;
            }
            let hdr = FragmentHeader::encode_with_payload(
                RecType::CheckpointBarrier,
                flags,
                self.segment_id,
                payload,
            );
            staged.extend_from_slice(&hdr);
            staged.extend_from_slice(payload);
            cur_block_off = (cur_block_off + need) % WAL_BLOCK_SIZE;
        } else {
            let mut pos = 0usize;
            let mut is_first = true;
            loop {
                let rem_in_block = WAL_BLOCK_SIZE - cur_block_off;
                if rem_in_block < WAL_HEADER_LEN {
                    staged.resize(staged.len() + rem_in_block, 0);
                    cur_block_off = 0;
                }
                let avail = WAL_BLOCK_SIZE - cur_block_off - WAL_HEADER_LEN;
                let left = payload.len() - pos;
                let take = left.min(avail);
                let is_last = pos + take == payload.len();
                let rec_type = match (is_first, is_last) {
                    (true, true) => RecType::Full,
                    (true, false) => RecType::First,
                    (false, false) => RecType::Middle,
                    (false, true) => RecType::Last,
                };
                let frag = &payload[pos..pos + take];
                let hdr =
                    FragmentHeader::encode_with_payload(rec_type, flags, self.segment_id, frag);
                staged.extend_from_slice(&hdr);
                staged.extend_from_slice(frag);
                pos += take;
                cur_block_off = (cur_block_off + WAL_HEADER_LEN + take) % WAL_BLOCK_SIZE;
                is_first = false;
                if is_last {
                    break;
                }
            }
        }

        let new_offset = self
            .offset
            .checked_add(staged.len() as u64)
            .ok_or(DbError::CorruptWalInterior("WAL offset overflow"))?;
        self.file.write_all_at(self.offset, &staged)?;
        if let Some(crc) = running_crc.as_mut() {
            crc.update(&staged);
        }
        self.offset = new_offset;
        self.block_off = cur_block_off;
        Ok(self.offset)
    }

    /// Truncates the underlying log file to `valid_len` and syncs data (for torn-tail cleanup).
    pub(crate) fn truncate_to(&mut self, valid_len: u64) -> Result<(), DbError> {
        self.file.set_len(valid_len)?;
        self.file.sync_data()?;
        self.offset = valid_len;
        self.block_off = (valid_len % (WAL_BLOCK_SIZE as u64)) as usize;
        Ok(())
    }

    /// Flushes written log bytes to durable storage.
    #[inline]
    pub(crate) fn sync_data(&self) -> Result<(), DbError> {
        self.file.sync_data().map_err(DbError::from)
    }

    /// Current valid logical byte length of this log file.
    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> u64 {
        self.offset
    }

    /// Segment ID bound into every fragment header of this log file.
    #[inline]
    #[must_use]
    pub(crate) const fn segment_id(&self) -> SegmentId {
        self.segment_id
    }

    /// Borrows the underlying [`StoreFile`].
    #[inline]
    pub(crate) fn file(&self) -> &dyn StoreFile {
        self.file.as_ref()
    }

    /// Consumes this writer and returns the underlying [`StoreFile`].
    #[inline]
    pub(crate) fn into_file(self) -> Box<dyn StoreFile> {
        self.file
    }
}

/// Output of scanning a 32 KiB block-framed WAL or MANIFEST file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlockScanResult {
    /// Complete CRC-verified logical records `(uncompressed_payload, rec_flags)`.
    pub records: Vec<(Vec<u8>, u8)>,
    /// Exact byte offset immediately after the last complete valid record.
    pub valid_len: u64,
    /// `true` if a torn tail, trailing zero-pad, or stale recycled tail was stopped at EOF.
    pub had_torn_tail: bool,
}

fn decode_logical_payload(
    raw: Vec<u8>,
    flags: u8,
    decomp: &mut BlockDecompressor,
) -> Result<(Vec<u8>, u8), DbError> {
    if flags & WAL_FLAG_BATCH_LZ4_RAW == 0 {
        return Ok((raw, flags));
    }
    let head = raw.get(..4).ok_or(DbError::CorruptWalInterior(
        "truncated LZ4 WAL record length",
    ))?;
    let uncomp_len = wire_usize(
        u64::from(u32::from_le_bytes([head[0], head[1], head[2], head[3]])),
        DbError::OutOfMemory,
    )?;
    if uncomp_len > WAL_MAX_RECORD_BYTES {
        return Err(DbError::OutOfMemory);
    }
    let comp = &raw[4..];
    let ratio_cap = WAL_MIN_DECOMP_ALLOWANCE.max(comp.len().saturating_mul(WAL_MAX_DECOMP_RATIO));
    if uncomp_len > ratio_cap {
        return Err(DbError::CorruptWalInterior(
            "WAL LZ4 decompression ratio exceeded safety cap",
        ));
    }
    let mut out = Vec::new();
    decomp
        .decompress_block(
            Codec::Lz4Raw,
            comp,
            uncomp_len,
            &mut out,
            WAL_MAX_RECORD_BYTES,
        )
        .map_err(|e| match e {
            CompressError::OutOfMemory => DbError::OutOfMemory,
            _ => DbError::CorruptWalInterior("corrupt LZ4 WAL payload"),
        })?;
    Ok((out, flags))
}

/// Checks if a single fragment at `blk[off..]` begins a later valid logical record (`Full`,
/// `First`, or `CheckpointBarrier`) belonging to `expected_seg_id`.
///
/// `Middle` and `Last` fragments are intentionally excluded because a torn multi-block write at
/// the tail can leave an orphaned continuation fragment after a dropped/torn `First` block.
fn is_valid_fragment_at(blk: &[u8], off: usize, expected_seg_id: SegmentId) -> Option<usize> {
    let hdr_slice = blk.get(off..off.checked_add(WAL_HEADER_LEN)?)?;
    let (chunks, _) = hdr_slice.as_chunks::<WAL_HEADER_LEN>();
    let hdr = FragmentHeader::decode(chunks.first()?);
    if hdr.wal_segment_id != expected_seg_id {
        return None;
    }
    let rec_type = RecType::from_u8(hdr.rec_type)?;
    if !matches!(
        rec_type,
        RecType::Full | RecType::First | RecType::CheckpointBarrier
    ) {
        return None;
    }
    let end = off
        .checked_add(WAL_HEADER_LEN)?
        .checked_add(usize::from(hdr.payload_len))?;
    if end > blk.len() {
        return None;
    }
    hdr.verify_crc(&blk[off + 4..end]).then_some(end)
}

/// Scans forward from `(block_start, off)` to determine whether ANY subsequent CRC-valid fragment
/// belonging to `expected_seg_id` exists in `file` (proving interior corruption vs torn tail).
fn has_later_valid_record(
    file: &dyn ReadAt,
    file_len: u64,
    cur_blk: &[u8],
    cur_block_start: u64,
    bad_off: usize,
    expected_seg_id: SegmentId,
) -> Result<bool, DbError> {
    // 1. Check same block if the bad header carried a plausible payload length (catches single
    //    bit-flips in an earlier record inside the same 32 KiB block).
    if let Some(hdr_slice) = cur_blk.get(bad_off..bad_off.saturating_add(WAL_HEADER_LEN)) {
        let (chunks, _) = hdr_slice.as_chunks::<WAL_HEADER_LEN>();
        if let Some(raw_hdr) = chunks.first() {
            let hdr = FragmentHeader::decode(raw_hdr);
            if let Some(next_off) = bad_off
                .checked_add(WAL_HEADER_LEN)
                .and_then(|v| v.checked_add(usize::from(hdr.payload_len)))
                && next_off + WAL_HEADER_LEN <= cur_blk.len()
                && is_valid_fragment_at(cur_blk, next_off, expected_seg_id).is_some()
            {
                return Ok(true);
            }
        }
    }

    // 2. Check all subsequent 32 KiB blocks starting at offset 0 of each block.
    let mut blk_buf = vec![0u8; WAL_BLOCK_SIZE];
    let mut next_block = cur_block_start.saturating_add(WAL_BLOCK_SIZE as u64);
    while next_block < file_len {
        let to_read = ((file_len - next_block).min(WAL_BLOCK_SIZE as u64)) as usize;
        file.read_exact_at(next_block, &mut blk_buf[..to_read])?;
        if is_valid_fragment_at(&blk_buf[..to_read], 0, expected_seg_id).is_some() {
            return Ok(true);
        }
        next_block = next_block.saturating_add(WAL_BLOCK_SIZE as u64);
    }
    Ok(false)
}

/// Scans a 32 KiB block-framed WAL or MANIFEST file from offset `0`.
///
/// When `allow_torn_tail` is `true`, a truncated/corrupted tail or stale recycled segment tail at
/// EOF (proven to have no subsequent valid fragments for `expected_seg_id`) is reported via
/// `had_torn_tail = true` with `valid_len` set to the exact end of the last complete record.
/// Interior corruption or any mismatch when `allow_torn_tail` is `false` returns
/// [`DbError::CorruptWalInterior`].
pub(crate) fn scan_block_log(
    file: &dyn ReadAt,
    expected_seg_id: SegmentId,
    allow_torn_tail: bool,
) -> Result<BlockScanResult, DbError> {
    scan_block_log_with_mode(file, expected_seg_id, allow_torn_tail, true)
}

/// Variant of [`scan_block_log`] allowing `check_interior_after_bad = false` when recovering the
/// active tail WAL of a [`crate::ops::store::Durability::Buffered`] database whose un-fsynced
/// commits may have been reordered across sectors by a power loss.
pub(crate) fn scan_block_log_with_mode(
    file: &dyn ReadAt,
    expected_seg_id: SegmentId,
    allow_torn_tail: bool,
    check_interior_after_bad: bool,
) -> Result<BlockScanResult, DbError> {
    let file_len = file.len();
    if file_len == 0 {
        return Ok(BlockScanResult {
            records: Vec::new(),
            valid_len: 0,
            had_torn_tail: false,
        });
    }

    let mut records = Vec::new();
    let mut valid_len = 0u64;
    let mut in_progress: Option<(Vec<u8>, u8)> = None;
    let mut decomp = BlockDecompressor::new();
    let mut blk_buf = vec![0u8; WAL_BLOCK_SIZE];
    let mut block_start = 0u64;

    while block_start < file_len {
        let blk_len = ((file_len - block_start).min(WAL_BLOCK_SIZE as u64)) as usize;
        let blk = &mut blk_buf[..blk_len];
        file.read_exact_at(block_start, blk)?;

        let mut off = 0usize;
        while off < blk_len {
            let rem = blk_len - off;
            if rem < WAL_HEADER_LEN {
                // Full-block `<16B` zero-padding before next 32 KiB block is legal.
                if blk_len == WAL_BLOCK_SIZE && blk[off..].iter().all(|&b| b == 0) {
                    break;
                }
                if allow_torn_tail
                    && (!check_interior_after_bad
                        || !has_later_valid_record(
                            file,
                            file_len,
                            blk,
                            block_start,
                            off,
                            expected_seg_id,
                        )?)
                {
                    return Ok(BlockScanResult {
                        records,
                        valid_len,
                        had_torn_tail: true,
                    });
                }
                return Err(DbError::CorruptWalInterior(
                    "corrupt or truncated WAL block tail",
                ));
            }

            let hdr_slice = &blk[off..off + WAL_HEADER_LEN];
            let (chunks, _) = hdr_slice.as_chunks::<WAL_HEADER_LEN>();
            let hdr = FragmentHeader::decode(&chunks[0]);

            // Handle ZeroPad / all-zero trailing region.
            if hdr.rec_type == RecType::ZeroPad as u8 && blk[off..].iter().all(|&b| b == 0) {
                let later = check_interior_after_bad
                    && has_later_valid_record(
                        file,
                        file_len,
                        blk,
                        block_start,
                        off,
                        expected_seg_id,
                    )?;
                if later {
                    return Err(DbError::CorruptWalInterior(
                        "zeroed interior WAL block before later valid records",
                    ));
                }
                if in_progress.is_some() && !allow_torn_tail {
                    return Err(DbError::CorruptWalInterior(
                        "truncated multi-fragment WAL record before zero padding",
                    ));
                }
                let had_torn_tail = in_progress.is_some() || valid_len < file_len;
                return Ok(BlockScanResult {
                    records,
                    valid_len,
                    had_torn_tail,
                });
            }

            let payload_len = usize::from(hdr.payload_len);
            let frag_end = off + WAL_HEADER_LEN + payload_len;
            let rec_type = RecType::from_u8(hdr.rec_type);
            let valid_crc = frag_end <= blk_len
                && hdr.wal_segment_id == expected_seg_id
                && rec_type.is_some_and(|t| t != RecType::ZeroPad)
                && hdr.verify_crc(&blk[off + 4..frag_end]);

            let valid_state = matches!(
                (rec_type, in_progress.is_some()),
                (
                    Some(RecType::Full | RecType::First | RecType::CheckpointBarrier),
                    false
                ) | (Some(RecType::Middle | RecType::Last), true)
            );

            if !valid_crc || !valid_state {
                if allow_torn_tail
                    && (!check_interior_after_bad
                        || !has_later_valid_record(
                            file,
                            file_len,
                            blk,
                            block_start,
                            off,
                            expected_seg_id,
                        )?)
                {
                    return Ok(BlockScanResult {
                        records,
                        valid_len,
                        had_torn_tail: true,
                    });
                }
                return Err(DbError::CorruptWalInterior(
                    if hdr.wal_segment_id != expected_seg_id {
                        "WAL segment ID mismatch in interior or non-final segment"
                    } else if !valid_crc {
                        "WAL fragment CRC or framing mismatch"
                    } else {
                        "invalid WAL fragment sequence transition"
                    },
                ));
            }

            let frag = &blk[off + WAL_HEADER_LEN..frag_end];
            let frag_abs_end = block_start + frag_end as u64;
            match rec_type.unwrap() {
                RecType::Full => {
                    let mut owned = Vec::new();
                    try_reserve_exact_checked(&mut owned, frag.len())?;
                    owned.extend_from_slice(frag);
                    let decoded = decode_logical_payload(owned, hdr.rec_flags, &mut decomp)?;
                    records.push(decoded);
                    valid_len = frag_abs_end;
                }
                RecType::CheckpointBarrier => {
                    valid_len = frag_abs_end;
                }
                RecType::First => {
                    let mut buf = Vec::new();
                    try_reserve_exact_checked(&mut buf, frag.len())?;
                    buf.extend_from_slice(frag);
                    in_progress = Some((buf, hdr.rec_flags));
                }
                RecType::Middle => {
                    if let Some((ref mut buf, _)) = in_progress {
                        let new_len = buf
                            .len()
                            .checked_add(frag.len())
                            .ok_or(DbError::OutOfMemory)?;
                        if new_len > WAL_MAX_RECORD_BYTES {
                            return Err(DbError::OutOfMemory);
                        }
                        try_reserve_exact_checked(buf, frag.len())?;
                        buf.extend_from_slice(frag);
                    }
                }
                RecType::Last => {
                    if let Some((mut buf, init_flags)) = in_progress.take() {
                        let new_len = buf
                            .len()
                            .checked_add(frag.len())
                            .ok_or(DbError::OutOfMemory)?;
                        if new_len > WAL_MAX_RECORD_BYTES {
                            return Err(DbError::OutOfMemory);
                        }
                        try_reserve_exact_checked(&mut buf, frag.len())?;
                        buf.extend_from_slice(frag);
                        let decoded = decode_logical_payload(buf, init_flags, &mut decomp)?;
                        records.push(decoded);
                        valid_len = frag_abs_end;
                    }
                }
                RecType::ZeroPad => unreachable!(),
            }
            off = frag_end;
        }
        block_start = block_start.saturating_add(WAL_BLOCK_SIZE as u64);
    }

    if in_progress.is_some() {
        if allow_torn_tail {
            return Ok(BlockScanResult {
                records,
                valid_len,
                had_torn_tail: true,
            });
        }
        return Err(DbError::CorruptWalInterior(
            "incomplete multi-fragment WAL record at EOF",
        ));
    }

    Ok(BlockScanResult {
        records,
        valid_len,
        had_torn_tail: false,
    })
}

// ============================================================================
// Logical WAL Commit Batch Codec + Segment Rollover / Group-Commit Helper
// ============================================================================

/// Atomic logical mutation operation inside a [`WalCommitBatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WalOp {
    PutInline {
        table_id: TableId,
        user_key: Vec<u8>,
        row_bytes: Vec<u8>,
    },
    PutVLogPtr {
        table_id: TableId,
        user_key: Vec<u8>,
        ptr: VLogPtr,
    },
    DeleteKey {
        table_id: TableId,
        user_key: Vec<u8>,
    },
    CreateTable(TableDef),
    DropTable(TableId),
}

/// Atomic transaction commit batch serialized as a single logical WAL record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WalCommitBatch {
    pub tx_id: TxId,
    pub commit_seq: CommitSeq,
    pub prev_commit_seq_low32: u32,
    pub ops: Vec<WalOp>,
}

impl WalCommitBatch {
    /// Returns `true` if any operation in this batch references an out-of-line VLog frame.
    #[inline]
    #[must_use]
    pub(crate) fn has_vlog_ptrs(&self) -> bool {
        self.ops
            .iter()
            .any(|op| matches!(op, WalOp::PutVLogPtr { .. }))
    }

    /// Serializes this batch using the 32-byte `WBTX` header + uniform per-op envelope.
    pub(crate) fn encode(&self, out: &mut Vec<u8>) -> Result<(), DbError> {
        let op_count = u32::try_from(self.ops.len())
            .map_err(|_| DbError::InvalidArgument("WAL batch op_count overflow"))?;
        try_reserve_exact_checked(out, 32)?;
        out.extend_from_slice(&WAL_BATCH_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes()); // batch_flags
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved_u16
        out.extend_from_slice(&self.tx_id.to_le_bytes());
        out.extend_from_slice(&self.commit_seq.to_le_bytes());
        out.extend_from_slice(&op_count.to_le_bytes());
        out.extend_from_slice(&self.prev_commit_seq_low32.to_le_bytes());

        let mut ddl_buf = Vec::new();
        for op in &self.ops {
            match op {
                WalOp::PutInline {
                    table_id,
                    user_key,
                    row_bytes,
                } => write_wal_op_envelope(out, WAL_OP_PUT_INLINE, *table_id, user_key, row_bytes)?,
                WalOp::PutVLogPtr {
                    table_id,
                    user_key,
                    ptr,
                } => {
                    let raw = ptr.encode();
                    write_wal_op_envelope(out, WAL_OP_PUT_VLOG_PTR, *table_id, user_key, &raw)?;
                }
                WalOp::DeleteKey { table_id, user_key } => {
                    write_wal_op_envelope(out, WAL_OP_DELETE_KEY, *table_id, user_key, &[])?;
                }
                WalOp::CreateTable(def) => {
                    ddl_buf.clear();
                    ddl_buf.push(WAL_DDL_CREATE_TABLE);
                    encode_table_def(def, &mut ddl_buf)?;
                    write_wal_op_envelope(out, WAL_OP_DDL, def.table_id, &[], &ddl_buf)?;
                }
                WalOp::DropTable(table_id) => {
                    ddl_buf.clear();
                    ddl_buf.push(WAL_DDL_DROP_TABLE);
                    ddl_buf.extend_from_slice(&table_id.to_le_bytes());
                    write_wal_op_envelope(out, WAL_OP_DDL, *table_id, &[], &ddl_buf)?;
                }
            }
        }
        Ok(())
    }

    /// Decodes a `WBTX` commit batch, safely skipping reserved future ops (`op_tag & 0x80 != 0`).
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, DbError> {
        let mut c = LeCursor::new(bytes, DbError::CorruptWalInterior);
        if c.array::<4>("WAL batch magic")? != WAL_BATCH_MAGIC {
            return Err(DbError::CorruptWalInterior("invalid WAL batch magic"));
        }
        let batch_flags = c.u16("WAL batch_flags")?;
        if batch_flags != 0 {
            return Err(DbError::CorruptWalInterior("unknown WAL batch_flags"));
        }
        c.check_zeros(2, "WAL batch reserved_u16")?;
        let tx_id = c.u64("WAL tx_id")?;
        let commit_seq = c.u64("WAL commit_seq")?;
        let op_count = wire_usize(u64::from(c.u32("WAL op_count")?), DbError::OutOfMemory)?;
        let prev_commit_seq_low32 = c.u32("WAL prev_commit_seq_low32")?;

        // Each op envelope is at least 11 bytes (tag:1 + table_id:4 + pk_len:2 + val_len:4).
        if op_count.saturating_mul(11) > c.remaining() {
            return Err(DbError::CorruptWalInterior("WAL op_count exceeds payload"));
        }
        let mut ops = Vec::new();
        try_reserve_exact_checked(&mut ops, op_count)?;

        for _ in 0..op_count {
            let op_tag = c.u8("WAL op_tag")?;
            let table_id = c.u32("WAL op table_id")?;
            let pk_len = usize::from(c.u16("WAL op pk_len")?);
            let val_len = wire_usize(u64::from(c.u32("WAL op val_len")?), DbError::OutOfMemory)?;
            let pk_bytes = c.bytes(pk_len, "WAL op pk_bytes")?;
            let val_bytes = c.bytes(val_len, "WAL op val_bytes")?;

            match op_tag {
                WAL_OP_PUT_INLINE => {
                    let mut user_key = Vec::new();
                    try_reserve_exact_checked(&mut user_key, pk_bytes.len())?;
                    user_key.extend_from_slice(pk_bytes);
                    let mut row_bytes = Vec::new();
                    try_reserve_exact_checked(&mut row_bytes, val_bytes.len())?;
                    row_bytes.extend_from_slice(val_bytes);
                    ops.push(WalOp::PutInline {
                        table_id,
                        user_key,
                        row_bytes,
                    });
                }
                WAL_OP_PUT_VLOG_PTR => {
                    if val_bytes.len() != VLOG_PTR_LEN {
                        return Err(DbError::CorruptWalInterior("invalid WAL VLogPtr length"));
                    }
                    let ptr = VLogPtr::decode(val_bytes)?;
                    let mut user_key = Vec::new();
                    try_reserve_exact_checked(&mut user_key, pk_bytes.len())?;
                    user_key.extend_from_slice(pk_bytes);
                    ops.push(WalOp::PutVLogPtr {
                        table_id,
                        user_key,
                        ptr,
                    });
                }
                WAL_OP_DELETE_KEY => {
                    if !val_bytes.is_empty() {
                        return Err(DbError::CorruptWalInterior(
                            "WAL DeleteKey must have empty val_bytes",
                        ));
                    }
                    let mut user_key = Vec::new();
                    try_reserve_exact_checked(&mut user_key, pk_bytes.len())?;
                    user_key.extend_from_slice(pk_bytes);
                    ops.push(WalOp::DeleteKey { table_id, user_key });
                }
                WAL_OP_DDL => {
                    if !pk_bytes.is_empty() {
                        return Err(DbError::CorruptWalInterior(
                            "WAL DDL op must have empty pk_bytes",
                        ));
                    }
                    let mut dc = LeCursor::new(val_bytes, DbError::CorruptWalInterior);
                    match dc.u8("WAL DDL subtag")? {
                        WAL_DDL_CREATE_TABLE => {
                            let def = decode_table_def(&mut dc)?;
                            if !dc.is_empty() || def.table_id != table_id {
                                return Err(DbError::CorruptWalInterior(
                                    "malformed WAL CreateTable op",
                                ));
                            }
                            ops.push(WalOp::CreateTable(def));
                        }
                        WAL_DDL_DROP_TABLE => {
                            let tid = dc.u32("WAL DropTable table_id")?;
                            if !dc.is_empty() || tid != table_id {
                                return Err(DbError::CorruptWalInterior(
                                    "malformed WAL DropTable op",
                                ));
                            }
                            ops.push(WalOp::DropTable(tid));
                        }
                        _ => return Err(DbError::CorruptWalInterior("unknown WAL DDL subtag")),
                    }
                }
                tag if tag & WAL_OP_IGNORABLE_BIT != 0 => {
                    // Forward-compatible reserved future op tag: already skipped `pk_len + val_len`.
                }
                _ => {
                    return Err(DbError::CorruptWalInterior("unknown mandatory WAL op_tag"));
                }
            }
        }
        if !c.is_empty() {
            return Err(DbError::CorruptWalInterior("trailing bytes in WAL batch"));
        }
        Ok(Self {
            tx_id,
            commit_seq,
            prev_commit_seq_low32,
            ops,
        })
    }
}

fn write_wal_op_envelope(
    out: &mut Vec<u8>,
    tag: u8,
    table_id: TableId,
    pk: &[u8],
    val: &[u8],
) -> Result<(), DbError> {
    let pk_len = u16::try_from(pk.len())
        .map_err(|_| DbError::InvalidArgument("WAL op primary key exceeds u16"))?;
    let val_len = u32::try_from(val.len())
        .map_err(|_| DbError::InvalidArgument("WAL op value exceeds u32"))?;
    let total = 11usize
        .checked_add(pk.len())
        .and_then(|n| n.checked_add(val.len()))
        .ok_or(DbError::OutOfMemory)?;
    try_reserve_exact_checked(out, total)?;
    out.push(tag);
    out.extend_from_slice(&table_id.to_le_bytes());
    out.extend_from_slice(&pk_len.to_le_bytes());
    out.extend_from_slice(&val_len.to_le_bytes());
    out.extend_from_slice(pk);
    out.extend_from_slice(val);
    Ok(())
}

/// High-level WAL writer managing segment rollover and group-commit flushes over [`StoreVfs`].
pub(crate) struct WalSegmentWriter {
    inner: BlockLogWriter,
}

impl WalSegmentWriter {
    /// Creates a new `WAL-{seg_id:016x}.wal` file, syncs it, and syncs the store directory (Law 2).
    pub(crate) fn create_synced(vfs: &dyn StoreVfs, seg_id: SegmentId) -> Result<Self, DbError> {
        let name = seg_name_wal(seg_id);
        let inner = BlockLogWriter::create(vfs, &name, seg_id)?;
        inner.sync_data()?;
        vfs.sync_dir()?;
        Ok(Self { inner })
    }

    /// Wraps an already-opened [`BlockLogWriter`].
    #[inline]
    pub(crate) fn from_block_writer(inner: BlockLogWriter) -> Self {
        Self { inner }
    }

    /// Appends one commit batch and optionally syncs to durable storage.
    pub(crate) fn append_batch(
        &mut self,
        batch: &WalCommitBatch,
        compress_lz4: bool,
        sync: bool,
    ) -> Result<u64, DbError> {
        let mut buf = Vec::new();
        batch.encode(&mut buf)?;
        let flags = if batch.has_vlog_ptrs() {
            WAL_FLAG_HAS_VLOG_PTRS
        } else {
            0
        };
        let end = self.inner.append_record(&buf, flags, compress_lz4)?;
        if sync {
            self.inner.sync_data()?;
        }
        Ok(end)
    }

    /// Appends a slice of commit batches under a single group-commit `sync_data()` barrier.
    pub(crate) fn append_group_commit(
        &mut self,
        batches: &[WalCommitBatch],
        compress_lz4: bool,
        sync: bool,
    ) -> Result<u64, DbError> {
        let mut buf = Vec::new();
        for batch in batches {
            buf.clear();
            batch.encode(&mut buf)?;
            let flags = if batch.has_vlog_ptrs() {
                WAL_FLAG_HAS_VLOG_PTRS
            } else {
                0
            };
            self.inner.append_record(&buf, flags, compress_lz4)?;
        }
        if sync && !batches.is_empty() {
            self.inner.sync_data()?;
        }
        Ok(self.inner.len())
    }

    /// Syncs the active WAL segment and rolls over to `WAL-{next_seg_id:016x}.wal` (Law 2).
    pub(crate) fn rollover(
        &mut self,
        vfs: &dyn StoreVfs,
        next_seg_id: SegmentId,
    ) -> Result<SegmentId, DbError> {
        self.inner.sync_data()?;
        let old_id = self.inner.segment_id();
        let next = Self::create_synced(vfs, next_seg_id)?;
        self.inner = next.inner;
        Ok(old_id)
    }

    #[inline]
    pub(crate) fn sync_data(&self) -> Result<(), DbError> {
        self.inner.sync_data()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> u64 {
        self.inner.len()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn segment_id(&self) -> SegmentId {
        self.inner.segment_id()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::LogicalType;
    use crate::ops::store::test_vfs::MemStoreVfs;
    use crate::ops::store::wire::compute_masked_crc;
    use crate::ops::store::{ColumnSpec, seg_name_wal};
    use alloc::string::String;

    #[test]
    fn wal_block_wrapping_multi_fragment_lz4_and_barrier() {
        let vfs = MemStoreVfs::new();
        let name = seg_name_wal(7);
        let mut w = BlockLogWriter::create(&vfs, &name, 7).unwrap();

        // 1. Small record near end of block leaving < 16B tail so next record forces zero-pad.
        let pad_target = WAL_BLOCK_SIZE - WAL_HEADER_LEN - 10;
        let rec1 = vec![0x41u8; pad_target];
        w.append_record(&rec1, 0, false).unwrap();
        assert_eq!(w.len() as usize, WAL_BLOCK_SIZE - 10);

        // 2. Compressible record with LZ4 (multi-block natively; compact under Miri).
        let rec2_len = if cfg!(miri) {
            512
        } else {
            WAL_BLOCK_SIZE * 2 + 5000
        };
        let mut rec2 = Vec::with_capacity(rec2_len);
        for i in 0..rec2_len {
            rec2.push(((i / 16) & 0xFF) as u8);
        }
        w.append_record(&rec2, WAL_FLAG_HAS_VLOG_PTRS, true)
            .unwrap();

        // 3. Uncompressible multi-block record (exercises First -> Middle -> Last).
        let rec3_len = if cfg!(miri) {
            WAL_BLOCK_SIZE + 256
        } else {
            WAL_BLOCK_SIZE * 2 + 123
        };
        let mut rec3 = Vec::with_capacity(rec3_len);
        let mut s = 0x1234_5678u32;
        for _ in 0..rec3_len {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            rec3.push((s >> 24) as u8);
        }
        w.append_record(&rec3, 0, false).unwrap();

        // 4. Checkpoint barrier.
        w.append_checkpoint_barrier(&42u64.to_le_bytes()).unwrap();
        w.sync_data().unwrap();
        let expected_len = w.len();
        drop(w);

        let ro = vfs.open_read_only(&name).unwrap();
        let scan = scan_block_log(ro.as_ref(), 7, false).unwrap();
        assert!(!scan.had_torn_tail);
        assert_eq!(scan.valid_len, expected_len);
        assert_eq!(scan.records.len(), 3);
        assert_eq!(scan.records[0].0, rec1);
        assert_eq!(scan.records[1].0, rec2);
        assert_ne!(scan.records[1].1 & WAL_FLAG_HAS_VLOG_PTRS, 0);
        assert_eq!(scan.records[2].0, rec3);
    }

    #[test]
    fn wal_torn_tail_vs_interior_corruption_and_recycled_segment() {
        let vfs = MemStoreVfs::new();
        let name = seg_name_wal(10);
        let mut w = BlockLogWriter::create(&vfs, &name, 10).unwrap();
        let p1 = b"record-one".to_vec();
        let p2 = b"record-two".to_vec();
        let p3 = b"record-three".to_vec();
        let end1 = w.append_record(&p1, 0, false).unwrap();
        let end2 = w.append_record(&p2, 0, false).unwrap();
        let _end3 = w.append_record(&p3, 0, false).unwrap();
        drop(w);

        let full = vfs.raw_bytes(&name).unwrap();

        // Case A: Truncate mid-way through record 3 -> torn tail allowed cleanly.
        let mut torn = full[..full.len() - 4].to_vec();
        vfs.overwrite_raw(&name, torn.clone());
        let ro = vfs.open_read_only(&name).unwrap();
        let s = scan_block_log(ro.as_ref(), 10, true).unwrap();
        assert!(s.had_torn_tail);
        assert_eq!(s.valid_len, end2);
        assert_eq!(s.records.len(), 2);
        assert!(matches!(
            scan_block_log(ro.as_ref(), 10, false),
            Err(DbError::CorruptWalInterior(_))
        ));

        // Case B: Recycled tail from older segment ID (9) appended at next block after record 2.
        torn = full[..end2 as usize].to_vec();
        torn.resize(WAL_BLOCK_SIZE, 0);
        let stale_hdr = FragmentHeader::encode_with_payload(RecType::Full, 0, 9, b"stale");
        torn.extend_from_slice(&stale_hdr);
        torn.extend_from_slice(b"stale");
        vfs.overwrite_raw(&name, torn);
        let ro = vfs.open_read_only(&name).unwrap();
        let s = scan_block_log(ro.as_ref(), 10, true).unwrap();
        assert!(s.had_torn_tail);
        assert_eq!(s.valid_len, end2);
        assert_eq!(s.records.len(), 2);

        // Case C: Interior bit-flip inside record 1 while record 2 & 3 remain valid -> MUST fail!
        let mut interior = full.clone();
        interior[WAL_HEADER_LEN + 2] ^= 0x80;
        vfs.overwrite_raw(&name, interior);
        let ro = vfs.open_read_only(&name).unwrap();
        assert!(matches!(
            scan_block_log(ro.as_ref(), 10, true),
            Err(DbError::CorruptWalInterior(_))
        ));

        // Case D: Zero-padding tail after valid record 1 truncates cleanly back to end1.
        let mut ztail = full[..end1 as usize].to_vec();
        ztail.resize(end1 as usize + 64, 0);
        vfs.overwrite_raw(&name, ztail);
        let ro = vfs.open_read_only(&name).unwrap();
        let s = scan_block_log(ro.as_ref(), 10, true).unwrap();
        assert!(s.had_torn_tail);
        assert_eq!(s.valid_len, end1);
        assert_eq!(s.records.len(), 1);
    }

    #[test]
    fn wal_commit_batch_roundtrip_future_tag_skip_and_rollover() {
        let def = TableDef {
            table_id: 1,
            name: String::from("users"),
            columns: vec![
                ColumnSpec {
                    name: String::from("id"),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
                ColumnSpec {
                    name: String::from("bio"),
                    logical_type: LogicalType::Utf8,
                    nullable: true,
                },
            ],
            pk_cols: vec![0],
        };
        let batch = WalCommitBatch {
            tx_id: 11,
            commit_seq: 12,
            prev_commit_seq_low32: 11,
            ops: vec![
                WalOp::CreateTable(def),
                WalOp::PutInline {
                    table_id: 1,
                    user_key: b"k1".to_vec(),
                    row_bytes: b"row1".to_vec(),
                },
                WalOp::PutVLogPtr {
                    table_id: 1,
                    user_key: b"k2".to_vec(),
                    ptr: VLogPtr {
                        vlog_file_id: 5,
                        frame_offset: 64,
                        stored_val_len: 2000,
                        expected_payload_crc32c_masked: compute_masked_crc(b"big"),
                    },
                },
                WalOp::DeleteKey {
                    table_id: 1,
                    user_key: b"k1".to_vec(),
                },
                WalOp::DropTable(1),
            ],
        };
        let mut enc = Vec::new();
        batch.encode(&mut enc).unwrap();
        assert_eq!(WalCommitBatch::decode(&enc).unwrap(), batch);

        // Append an ignorable future op tag (0x81) and bump op_count -> must decode identically.
        let orig_count = u32::from_le_bytes([enc[24], enc[25], enc[26], enc[27]]);
        enc[24..28].copy_from_slice(&(orig_count + 1).to_le_bytes());
        write_wal_op_envelope(&mut enc, 0x81, 99, b"fpk", b"future-payload").unwrap();
        assert_eq!(WalCommitBatch::decode(&enc).unwrap(), batch);

        // Unknown mandatory op_tag (< 0x80) MUST be rejected.
        let mut bad_op = Vec::new();
        batch.encode(&mut bad_op).unwrap();
        let orig = u32::from_le_bytes([bad_op[24], bad_op[25], bad_op[26], bad_op[27]]);
        bad_op[24..28].copy_from_slice(&(orig + 1).to_le_bytes());
        write_wal_op_envelope(&mut bad_op, 0x7F, 1, b"", b"").unwrap();
        assert!(matches!(
            WalCommitBatch::decode(&bad_op),
            Err(DbError::CorruptWalInterior(_))
        ));

        // Empty WAL scans cleanly with 0 records and had_torn_tail == false.
        let vfs = MemStoreVfs::new();
        let mut ww = WalSegmentWriter::create_synced(&vfs, 3).unwrap();
        let ro_empty = vfs.open_read_only(&seg_name_wal(3)).unwrap();
        let s_empty = scan_block_log(ro_empty.as_ref(), 3, false).unwrap();
        assert!(s_empty.records.is_empty());
        assert_eq!(s_empty.valid_len, 0);
        assert!(!s_empty.had_torn_tail);

        // Group commit + rollover over MemStoreVfs.
        ww.append_group_commit(&[batch.clone(), batch.clone()], true, true)
            .unwrap();
        let old = ww.rollover(&vfs, 4).unwrap();
        assert_eq!(old, 3);
        assert_eq!(ww.segment_id(), 4);
        assert_eq!(ww.len(), 0);
        let ro = vfs.open_read_only(&seg_name_wal(3)).unwrap();
        let scanned = scan_block_log(ro.as_ref(), 3, false).unwrap();
        assert_eq!(scanned.records.len(), 2);
        assert_eq!(
            WalCommitBatch::decode(&scanned.records[0].0).unwrap(),
            batch
        );
    }
}
