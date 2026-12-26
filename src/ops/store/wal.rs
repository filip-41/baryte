//! Recyclable 32 KiB block-framed write-ahead log (`WAL-{id:016x}.wal`) and shared block log
//! engine reused by `MANIFEST-{id:016x}.mnf`.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::host::{ReadAt, StoreFile, StoreVfs};
use crate::io::checksum::{Crc32c, mask_crc32c};
use crate::io::compress::BlockDecompressor;

use super::vlog::{VLOG_PTR_LEN, VLogPtr};
use super::wire::{
    LeCursor, copy_vec, decode_index_def, decode_table_def, decompress_lz4_checked,
    encode_index_def, encode_table_def, push_le, try_compress_lz4, try_reserve_checked,
    try_reserve_exact_checked, vec_zeroed, verify_masked_crc, wire_usize,
};
use super::{CommitSeq, DbError, IndexDef, IndexId, SegmentId, TableDef, TableId, TxId, ensure};

pub(crate) const WAL_BLOCK_SIZE: usize = 32_768;
const WAL_HEADER_LEN: usize = 16;
const WAL_MAX_FRAGMENT_PAYLOAD: usize = WAL_BLOCK_SIZE - WAL_HEADER_LEN;
const WAL_MAX_RECORD_BYTES: usize = 64 * 1024 * 1024;
const WAL_MAX_SCAN_BYTES: usize = 256 * 1024 * 1024;
const WAL_FLAG_BATCH_LZ4_RAW: u8 = 1 << 0;
const WAL_FLAG_HAS_VLOG_PTRS: u8 = 1 << 1;
const WAL_BATCH_MAGIC: [u8; 4] = *b"WBTX";
const WAL_OP_PUT_INLINE: u8 = 1;
const WAL_OP_PUT_VLOG_PTR: u8 = 2;
const WAL_OP_DELETE_KEY: u8 = 3;
const WAL_OP_DDL: u8 = 4;
const WAL_OP_IGNORABLE_BIT: u8 = 0x80;
const WAL_DDL_CREATE_TABLE: u8 = 1;
const WAL_DDL_DROP_TABLE: u8 = 2;
const WAL_DDL_CREATE_INDEX: u8 = 3;
const WAL_DDL_DROP_INDEX: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
enum RecType {
    ZeroPad = 0,
    Full = 1,
    First = 2,
    Middle = 3,
    Last = 4,
    CheckpointBarrier = 5,
}

impl RecType {
    const fn from_u8(v: u8) -> Option<Self> {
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
    fn decode(raw: &[u8; WAL_HEADER_LEN]) -> Self {
        Self {
            crc32c_masked: u32::from_le_bytes(raw[0..4].as_chunks::<4>().0[0]),
            payload_len: u16::from_le_bytes([raw[4], raw[5]]),
            rec_type: raw[6],
            rec_flags: raw[7],
            wal_segment_id: u64::from_le_bytes(raw[8..16].as_chunks::<8>().0[0]),
        }
    }
    fn encode_with_payload(
        rec_type: RecType,
        rec_flags: u8,
        wal_segment_id: SegmentId,
        payload: &[u8],
    ) -> [u8; WAL_HEADER_LEN] {
        let mut hdr = [0u8; WAL_HEADER_LEN];
        hdr[4..6].copy_from_slice(&(payload.len() as u16).to_le_bytes());
        (hdr[6], hdr[7]) = (rec_type as u8, rec_flags);
        hdr[8..16].copy_from_slice(&wal_segment_id.to_le_bytes());
        let mut crc = Crc32c::new();
        crc.update(&hdr[4..16]);
        crc.update(payload);
        hdr[0..4].copy_from_slice(&mask_crc32c(crc.finalize()).to_le_bytes());
        hdr
    }
    fn verify_crc(&self, header_and_payload: &[u8]) -> bool {
        verify_masked_crc(header_and_payload, self.crc32c_masked, "WAL fragment").is_ok()
    }
}

pub(crate) struct BlockLogWriter {
    file: Box<dyn StoreFile>,
    segment_id: SegmentId,
    offset: u64,
    block_off: usize,
}

impl BlockLogWriter {
    pub(crate) fn create(
        vfs: &dyn StoreVfs,
        name: &str,
        segment_id: SegmentId,
    ) -> Result<Self, DbError> {
        Ok(Self {
            file: vfs.create_file(name)?,
            segment_id,
            offset: 0,
            block_off: 0,
        })
    }
    pub(crate) fn open_append(
        file: Box<dyn StoreFile>,
        segment_id: SegmentId,
        valid_len: u64,
    ) -> Result<Self, DbError> {
        Ok(Self {
            file,
            segment_id,
            offset: valid_len,
            block_off: (valid_len % (WAL_BLOCK_SIZE as u64)) as usize,
        })
    }
    pub(crate) fn append_record_with_crc(
        &mut self,
        payload: &[u8],
        flags: u8,
        compress_lz4: bool,
        running_crc: Option<&mut Crc32c>,
    ) -> Result<u64, DbError> {
        ensure!(
            payload.len() <= WAL_MAX_RECORD_BYTES,
            DbError::InvalidArgument("WAL > 64 MiB")
        );
        let mut comp_buf = Vec::new();
        let (wire_payload, wire_flags) =
            if compress_lz4 && let Some(tmp) = try_compress_lz4(payload, 4)? {
                let ulen = u32::try_from(payload.len())
                    .map_err(|_| DbError::InvalidArgument("WAL > u32"))?;
                try_reserve_exact_checked(&mut comp_buf, 4 + tmp.len())?;
                push_le!(comp_buf, ulen);
                comp_buf.extend_from_slice(&tmp);
                (comp_buf.as_slice(), flags | WAL_FLAG_BATCH_LZ4_RAW)
            } else {
                (payload, flags & !WAL_FLAG_BATCH_LZ4_RAW)
            };
        self.write_fragmented(wire_payload, wire_flags, running_crc)
    }

    fn write_fragmented(
        &mut self,
        payload: &[u8],
        flags: u8,
        mut running_crc: Option<&mut Crc32c>,
    ) -> Result<u64, DbError> {
        let frag_est = payload.len() / WAL_MAX_FRAGMENT_PAYLOAD + 2;
        let est_bytes = payload
            .len()
            .checked_add(frag_est.saturating_mul(WAL_HEADER_LEN * 2))
            .ok_or(DbError::OutOfMemory)?;
        let mut staged = Vec::new();
        try_reserve_exact_checked(&mut staged, est_bytes)?;

        let (mut cur_block_off, mut pos, mut is_first) = (self.block_off, 0usize, true);
        loop {
            let rem_in_block = WAL_BLOCK_SIZE - cur_block_off;
            if rem_in_block < WAL_HEADER_LEN {
                staged.resize(staged.len() + rem_in_block, 0);
                cur_block_off = 0;
            }
            let take = (payload.len() - pos).min(WAL_BLOCK_SIZE - cur_block_off - WAL_HEADER_LEN);
            let is_last = pos + take == payload.len();
            let rec_type = match (is_first, is_last) {
                (true, true) => RecType::Full,
                (true, false) => RecType::First,
                (false, false) => RecType::Middle,
                (false, true) => RecType::Last,
            };
            let frag = &payload[pos..pos + take];
            staged.extend_from_slice(&FragmentHeader::encode_with_payload(
                rec_type,
                flags,
                self.segment_id,
                frag,
            ));
            staged.extend_from_slice(frag);
            pos += take;
            cur_block_off = (cur_block_off + WAL_HEADER_LEN + take) % WAL_BLOCK_SIZE;
            is_first = false;
            if is_last {
                break;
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
        (self.offset, self.block_off) = (new_offset, cur_block_off);
        Ok(self.offset)
    }

    /// Truncates the underlying log file to `valid_len` and syncs data.
    pub(crate) fn truncate_to(&mut self, valid_len: u64) -> Result<(), DbError> {
        self.file.set_len(valid_len)?;
        self.file.sync_data()?;
        self.offset = valid_len;
        self.block_off = (valid_len % (WAL_BLOCK_SIZE as u64)) as usize;
        Ok(())
    }

    /// Appends a pre-encoded `WBTX` commit batch payload and optionally syncs.
    pub(crate) fn append_encoded_batch(
        &mut self,
        buf: &[u8],
        has_vlog_ptrs: bool,
        compress_lz4: bool,
        sync: bool,
    ) -> Result<u64, DbError> {
        let flags = if has_vlog_ptrs {
            WAL_FLAG_HAS_VLOG_PTRS
        } else {
            0
        };
        let end = self.append_record_with_crc(buf, flags, compress_lz4, None)?;
        if sync {
            self.sync_data()?;
        }
        Ok(end)
    }

    /// Appends one WAL commit batch and optionally syncs.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn append_batch(
        &mut self,
        batch: &WalCommitBatch,
        compress_lz4: bool,
        sync: bool,
    ) -> Result<u64, DbError> {
        let mut buf = Vec::new();
        batch.encode(&mut buf)?;
        self.append_encoded_batch(&buf, batch.has_vlog_ptrs(), compress_lz4, sync)
    }

    #[inline]
    pub(crate) fn sync_data(&self) -> Result<(), DbError> {
        self.file.sync_data().map_err(DbError::from)
    }
    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> u64 {
        self.offset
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
        u64::from(u32::from_le_bytes(head.as_chunks::<4>().0[0])),
        DbError::OutOfMemory,
    )?;
    let out = decompress_lz4_checked(
        decomp,
        &raw[4..],
        uncomp_len,
        WAL_MAX_RECORD_BYTES,
        DbError::CorruptWalInterior,
        "corrupt or oversized LZ4 WAL payload",
    )?;
    Ok((out, flags))
}

fn is_valid_fragment_at(blk: &[u8], off: usize, expected_seg_id: SegmentId) -> Option<usize> {
    let hdr_slice = blk.get(off..off.checked_add(WAL_HEADER_LEN)?)?;
    let hdr = FragmentHeader::decode(hdr_slice.as_chunks::<WAL_HEADER_LEN>().0.first()?);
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
    (end <= blk.len() && hdr.verify_crc(&blk[off + 4..end])).then_some(end)
}

fn has_later_valid_record(
    file: &dyn ReadAt,
    file_len: u64,
    cur_blk: &[u8],
    cur_block_start: u64,
    bad_off: usize,
    expected_seg_id: SegmentId,
) -> Result<bool, DbError> {
    if let Some(hdr_slice) = cur_blk.get(bad_off..bad_off.saturating_add(WAL_HEADER_LEN))
        && let Some(raw_hdr) = hdr_slice.as_chunks::<WAL_HEADER_LEN>().0.first()
    {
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
    let mut blk_buf = vec_zeroed(WAL_BLOCK_SIZE)?;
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
pub(crate) fn scan_block_log(
    file: &dyn ReadAt,
    expected_seg_id: SegmentId,
    allow_torn_tail: bool,
) -> Result<BlockScanResult, DbError> {
    scan_block_log_with_mode(file, expected_seg_id, allow_torn_tail, true)
}

/// Variant of [`scan_block_log`] allowing `check_interior_after_bad = false` when recovering the
/// active tail WAL of a [`crate::ops::store::Durability::Buffered`] database.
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

    let (mut records, mut total_scan_bytes, mut valid_len) = (Vec::new(), 0usize, 0u64);
    let (mut in_progress, mut decomp) = (None::<(Vec<u8>, u8)>, BlockDecompressor::new());
    let mut blk_buf = vec_zeroed(WAL_BLOCK_SIZE)?;
    let mut block_start = 0u64;

    let stop_or_err = |records: Vec<(Vec<u8>, u8)>,
                       valid_len: u64,
                       blk: &[u8],
                       bs: u64,
                       off: usize,
                       msg: &'static str|
     -> Result<BlockScanResult, DbError> {
        if allow_torn_tail
            && (!check_interior_after_bad
                || !has_later_valid_record(file, file_len, blk, bs, off, expected_seg_id)?)
        {
            Ok(BlockScanResult {
                records,
                valid_len,
                had_torn_tail: true,
            })
        } else {
            Err(DbError::CorruptWalInterior(msg))
        }
    };

    let push_decoded = |records: &mut Vec<(Vec<u8>, u8)>,
                        total_bytes: &mut usize,
                        raw: Vec<u8>,
                        flags: u8,
                        decomp: &mut BlockDecompressor|
     -> Result<(), DbError> {
        let decoded = decode_logical_payload(raw, flags, decomp)?;
        *total_bytes = total_bytes
            .checked_add(decoded.0.len())
            .ok_or(DbError::OutOfMemory)?;
        if *total_bytes > WAL_MAX_SCAN_BYTES {
            return Err(DbError::OutOfMemory);
        }
        records.try_reserve(1).map_err(|_| DbError::OutOfMemory)?;
        records.push(decoded);
        Ok(())
    };

    while block_start < file_len {
        let blk_len = ((file_len - block_start).min(WAL_BLOCK_SIZE as u64)) as usize;
        let blk = &mut blk_buf[..blk_len];
        file.read_exact_at(block_start, blk)?;

        let mut off = 0usize;
        while off < blk_len {
            if blk_len - off < WAL_HEADER_LEN {
                if blk_len == WAL_BLOCK_SIZE && blk[off..].iter().all(|&b| b == 0) {
                    break;
                }
                return stop_or_err(
                    records,
                    valid_len,
                    blk,
                    block_start,
                    off,
                    "corrupt or truncated WAL block tail",
                );
            }

            let hdr = FragmentHeader::decode(
                &blk[off..off + WAL_HEADER_LEN]
                    .as_chunks::<WAL_HEADER_LEN>()
                    .0[0],
            );
            if hdr.rec_type == RecType::ZeroPad as u8 && blk[off..].iter().all(|&b| b == 0) {
                if check_interior_after_bad
                    && has_later_valid_record(
                        file,
                        file_len,
                        blk,
                        block_start,
                        off,
                        expected_seg_id,
                    )?
                {
                    return Err(DbError::CorruptWalInterior(
                        "zeroed interior WAL block before later valid records",
                    ));
                }
                if in_progress.is_some() && !allow_torn_tail {
                    return Err(DbError::CorruptWalInterior(
                        "truncated multi-fragment WAL record before zero padding",
                    ));
                }
                return Ok(BlockScanResult {
                    records,
                    valid_len,
                    had_torn_tail: in_progress.is_some() || valid_len < file_len,
                });
            }

            let frag_end = off + WAL_HEADER_LEN + usize::from(hdr.payload_len);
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
                let msg = if hdr.wal_segment_id != expected_seg_id {
                    "WAL segment ID mismatch"
                } else if !valid_crc {
                    "WAL fragment CRC or framing mismatch"
                } else {
                    "invalid WAL fragment transition"
                };
                return stop_or_err(records, valid_len, blk, block_start, off, msg);
            }

            let frag = &blk[off + WAL_HEADER_LEN..frag_end];
            let frag_abs_end = block_start + frag_end as u64;
            match rec_type.unwrap() {
                RecType::Full => {
                    push_decoded(
                        &mut records,
                        &mut total_scan_bytes,
                        copy_vec(frag)?,
                        hdr.rec_flags,
                        &mut decomp,
                    )?;
                    valid_len = frag_abs_end;
                }
                RecType::CheckpointBarrier => valid_len = frag_abs_end,
                RecType::First => in_progress = Some((copy_vec(frag)?, hdr.rec_flags)),
                RecType::Middle | RecType::Last => {
                    let (buf, f) = in_progress.as_mut().unwrap();
                    if buf
                        .len()
                        .checked_add(frag.len())
                        .is_none_or(|n| n > WAL_MAX_RECORD_BYTES)
                    {
                        return Err(DbError::OutOfMemory);
                    }
                    try_reserve_exact_checked(buf, frag.len())?;
                    buf.extend_from_slice(frag);
                    if matches!(rec_type, Some(RecType::Last)) {
                        let (done_buf, fl) = (core::mem::take(buf), *f);
                        in_progress = None;
                        push_decoded(
                            &mut records,
                            &mut total_scan_bytes,
                            done_buf,
                            fl,
                            &mut decomp,
                        )?;
                        valid_len = frag_abs_end;
                    }
                }
                RecType::ZeroPad => unreachable!(),
            }
            off = frag_end;
        }
        block_start = block_start.saturating_add(WAL_BLOCK_SIZE as u64);
    }

    if in_progress.is_some() && !allow_torn_tail {
        return Err(DbError::CorruptWalInterior(
            "incomplete multi-fragment WAL at EOF",
        ));
    }
    Ok(BlockScanResult {
        records,
        valid_len,
        had_torn_tail: in_progress.is_some(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WalOp {
    PutInline(TableId, Vec<u8>, Vec<u8>),
    PutVLogPtr(TableId, Vec<u8>, VLogPtr),
    DeleteKey(TableId, Vec<u8>),
    CreateTable(TableDef),
    DropTable(TableId),
    CreateIndex(IndexDef),
    DropIndex {
        table_id: TableId,
        index_id: IndexId,
    },
}

/// Atomic transaction commit batch serialized as a single logical WAL record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WalCommitBatch {
    pub tx_id: TxId,
    pub commit_seq: CommitSeq,
    pub prev_commit_seq_low32: u32,
    pub ops: Vec<WalOp>,
}

/// Streaming zero-copy builder writing a `WBTX` commit batch directly into a byte buffer
/// without materializing an intermediate `Vec<WalOp>` or cloning row payloads.
pub(crate) struct WalBatchEncoder {
    buf: Vec<u8>,
    ddl: Vec<u8>,
    op_count: u32,
    has_vlog_ptrs: bool,
}

impl WalBatchEncoder {
    pub(crate) fn new(
        tx_id: TxId,
        commit_seq: CommitSeq,
        prev_commit_seq_low32: u32,
        est_bytes: usize,
    ) -> Result<Self, DbError> {
        let mut buf = Vec::new();
        try_reserve_checked(&mut buf, 32usize.saturating_add(est_bytes))?;
        buf.extend_from_slice(&WAL_BATCH_MAGIC);
        push_le!(
            buf,
            0u16,
            0u16,
            tx_id,
            commit_seq,
            0u32,
            prev_commit_seq_low32
        );
        Ok(Self {
            buf,
            ddl: Vec::new(),
            op_count: 0,
            has_vlog_ptrs: false,
        })
    }

    #[inline]
    fn bump_op(&mut self) -> Result<(), DbError> {
        self.op_count = self
            .op_count
            .checked_add(1)
            .ok_or(DbError::InvalidArgument("WAL op_count"))?;
        Ok(())
    }

    #[inline]
    pub(crate) fn put_inline(&mut self, tid: TableId, uk: &[u8], rb: &[u8]) -> Result<(), DbError> {
        self.bump_op()?;
        write_wal_op_envelope(&mut self.buf, WAL_OP_PUT_INLINE, tid, uk, rb)
    }

    #[inline]
    pub(crate) fn put_vlog_ptr(
        &mut self,
        tid: TableId,
        uk: &[u8],
        p: VLogPtr,
    ) -> Result<(), DbError> {
        self.bump_op()?;
        self.has_vlog_ptrs = true;
        write_wal_op_envelope(&mut self.buf, WAL_OP_PUT_VLOG_PTR, tid, uk, &p.encode())
    }

    #[inline]
    pub(crate) fn delete_key(&mut self, tid: TableId, uk: &[u8]) -> Result<(), DbError> {
        self.bump_op()?;
        write_wal_op_envelope(&mut self.buf, WAL_OP_DELETE_KEY, tid, uk, &[])
    }

    fn emit_ddl(
        &mut self,
        sub: u8,
        tid: TableId,
        f: impl FnOnce(&mut Vec<u8>) -> Result<(), DbError>,
    ) -> Result<(), DbError> {
        self.bump_op()?;
        self.ddl.clear();
        self.ddl.push(sub);
        f(&mut self.ddl)?;
        write_wal_op_envelope(&mut self.buf, WAL_OP_DDL, tid, &[], &self.ddl)
    }

    pub(crate) fn create_table(&mut self, def: &TableDef) -> Result<(), DbError> {
        self.emit_ddl(WAL_DDL_CREATE_TABLE, def.table_id, |b| {
            encode_table_def(def, b)
        })
    }

    pub(crate) fn drop_table(&mut self, tid: TableId) -> Result<(), DbError> {
        self.emit_ddl(WAL_DDL_DROP_TABLE, tid, |b| {
            push_le!(b, tid);
            Ok(())
        })
    }

    pub(crate) fn create_index(&mut self, def: &IndexDef) -> Result<(), DbError> {
        self.emit_ddl(WAL_DDL_CREATE_INDEX, def.table_id, |b| {
            encode_index_def(def, b)
        })
    }

    pub(crate) fn drop_index(
        &mut self,
        table_id: TableId,
        index_id: IndexId,
    ) -> Result<(), DbError> {
        self.emit_ddl(WAL_DDL_DROP_INDEX, table_id, |b| {
            push_le!(b, index_id);
            Ok(())
        })
    }

    #[inline]
    pub(crate) fn finish(mut self) -> (Vec<u8>, bool) {
        self.buf[24..28].copy_from_slice(&self.op_count.to_le_bytes());
        (self.buf, self.has_vlog_ptrs)
    }
}

impl WalCommitBatch {
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    #[must_use]
    fn has_vlog_ptrs(&self) -> bool {
        self.ops
            .iter()
            .any(|op| matches!(op, WalOp::PutVLogPtr(..)))
    }

    /// Serializes this batch using the 32-byte `WBTX` header + uniform per-op envelope.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn encode(&self, out: &mut Vec<u8>) -> Result<(), DbError> {
        let op_count =
            u32::try_from(self.ops.len()).map_err(|_| DbError::InvalidArgument("WAL op_count"))?;
        let mut est = 32usize;
        for op in &self.ops {
            let add = match op {
                WalOp::PutInline(_, uk, rb) => 11 + uk.len() + rb.len(),
                WalOp::PutVLogPtr(_, uk, _) => 11 + uk.len() + VLOG_PTR_LEN,
                WalOp::DeleteKey(_, uk) => 11 + uk.len(),
                _ => 64,
            };
            est = est.saturating_add(add);
        }
        try_reserve_checked(out, est)?;
        out.extend_from_slice(&WAL_BATCH_MAGIC);
        push_le!(
            out,
            0u16,
            0u16,
            self.tx_id,
            self.commit_seq,
            op_count,
            self.prev_commit_seq_low32
        );
        let mut ddl = Vec::new();
        let mut emit_ddl = |out: &mut Vec<u8>,
                            sub: u8,
                            tid: TableId,
                            f: &mut dyn FnMut(&mut Vec<u8>) -> Result<(), DbError>|
         -> Result<(), DbError> {
            ddl.clear();
            ddl.push(sub);
            f(&mut ddl)?;
            write_wal_op_envelope(out, WAL_OP_DDL, tid, &[], &ddl)
        };
        for op in &self.ops {
            match op {
                WalOp::PutInline(tid, uk, rb) => {
                    write_wal_op_envelope(out, WAL_OP_PUT_INLINE, *tid, uk, rb)?
                }
                WalOp::PutVLogPtr(tid, uk, p) => {
                    write_wal_op_envelope(out, WAL_OP_PUT_VLOG_PTR, *tid, uk, &p.encode())?
                }
                WalOp::DeleteKey(tid, uk) => {
                    write_wal_op_envelope(out, WAL_OP_DELETE_KEY, *tid, uk, &[])?
                }
                WalOp::CreateTable(def) => {
                    emit_ddl(out, WAL_DDL_CREATE_TABLE, def.table_id, &mut |b| {
                        encode_table_def(def, b)
                    })?
                }
                WalOp::DropTable(tid) => emit_ddl(out, WAL_DDL_DROP_TABLE, *tid, &mut |b| {
                    push_le!(b, *tid);
                    Ok(())
                })?,
                WalOp::CreateIndex(def) => {
                    emit_ddl(out, WAL_DDL_CREATE_INDEX, def.table_id, &mut |b| {
                        encode_index_def(def, b)
                    })?
                }
                WalOp::DropIndex { table_id, index_id } => {
                    emit_ddl(out, WAL_DDL_DROP_INDEX, *table_id, &mut |b| {
                        push_le!(b, *index_id);
                        Ok(())
                    })?
                }
            }
        }
        Ok(())
    }

    /// Decodes a `WBTX` commit batch, safely skipping reserved future ops (`op_tag & 0x80 != 0`).
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, DbError> {
        let mut c = LeCursor::new(bytes, DbError::CorruptWalInterior);
        ensure!(
            c.array::<4>("m")? == WAL_BATCH_MAGIC && c.u16("f")? == 0,
            DbError::CorruptWalInterior("WAL hdr")
        );
        c.check_zeros(2, "res")?;
        let (tx_id, commit_seq) = (c.u64("tx")?, c.u64("seq")?);
        let op_count = wire_usize(u64::from(c.u32("ops")?), DbError::OutOfMemory)?;
        let prev_commit_seq_low32 = c.u32("prev")?;
        ensure!(
            op_count.saturating_mul(11) <= c.remaining(),
            DbError::CorruptWalInterior("WAL op_count")
        );
        let mut ops = Vec::new();
        try_reserve_exact_checked(&mut ops, op_count)?;
        for _ in 0..op_count {
            let (tag, tid) = (c.u8("tag")?, c.u32("tid")?);
            let (pk_len, val_len) = (
                usize::from(c.u16("pk")?),
                wire_usize(u64::from(c.u32("vl")?), DbError::OutOfMemory)?,
            );
            let (pk, val) = (c.bytes(pk_len, "pkb")?, c.bytes(val_len, "vb")?);
            match tag {
                WAL_OP_PUT_INLINE => ops.push(WalOp::PutInline(tid, copy_vec(pk)?, copy_vec(val)?)),
                WAL_OP_PUT_VLOG_PTR => {
                    ensure!(
                        val.len() == VLOG_PTR_LEN,
                        DbError::CorruptWalInterior("VLogPtr len")
                    );
                    ops.push(WalOp::PutVLogPtr(tid, copy_vec(pk)?, VLogPtr::decode(val)?));
                }
                WAL_OP_DELETE_KEY => {
                    ensure!(val.is_empty(), DbError::CorruptWalInterior("DeleteKey val"));
                    ops.push(WalOp::DeleteKey(tid, copy_vec(pk)?));
                }
                WAL_OP_DDL => {
                    ensure!(pk.is_empty(), DbError::CorruptWalInterior("DDL pk"));
                    let mut dc = LeCursor::new(val, DbError::CorruptWalInterior);
                    let ddl_op = match dc.u8("ddl")? {
                        WAL_DDL_CREATE_TABLE => {
                            let d = decode_table_def(&mut dc)?;
                            ensure!(
                                d.table_id == tid,
                                DbError::CorruptWalInterior("CreateTable")
                            );
                            WalOp::CreateTable(d)
                        }
                        WAL_DDL_DROP_TABLE => {
                            ensure!(
                                dc.u32("tid")? == tid,
                                DbError::CorruptWalInterior("DropTable")
                            );
                            WalOp::DropTable(tid)
                        }
                        WAL_DDL_CREATE_INDEX => {
                            let d = decode_index_def(&mut dc)?;
                            ensure!(
                                d.table_id == tid,
                                DbError::CorruptWalInterior("CreateIndex")
                            );
                            WalOp::CreateIndex(d)
                        }
                        WAL_DDL_DROP_INDEX => WalOp::DropIndex {
                            table_id: tid,
                            index_id: dc.u32("iid")?,
                        },
                        _ => return Err(DbError::CorruptWalInterior("unknown WAL DDL subtag")),
                    };
                    ensure!(dc.is_empty(), DbError::CorruptWalInterior("trailing DDL"));
                    ops.push(ddl_op);
                }
                t if t & WAL_OP_IGNORABLE_BIT != 0 => {}
                _ => return Err(DbError::CorruptWalInterior("unknown WAL op_tag")),
            }
        }
        ensure!(
            c.is_empty(),
            DbError::CorruptWalInterior("trailing WAL bytes")
        );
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
    tid: TableId,
    pk: &[u8],
    val: &[u8],
) -> Result<(), DbError> {
    let pk_len = u16::try_from(pk.len()).map_err(|_| DbError::InvalidArgument("WAL pk > u16"))?;
    let val_len =
        u32::try_from(val.len()).map_err(|_| DbError::InvalidArgument("WAL val > u32"))?;
    let total = 11usize
        .checked_add(pk.len())
        .and_then(|n| n.checked_add(val.len()))
        .ok_or(DbError::OutOfMemory)?;
    try_reserve_checked(out, total)?;
    out.push(tag);
    push_le!(out, tid, pk_len, val_len);
    out.extend_from_slice(pk);
    out.extend_from_slice(val);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::LogicalType;
    use crate::ops::store::test_vfs::MemStoreVfs;
    use crate::ops::store::wire::compute_masked_crc;
    use crate::ops::store::{ColumnSpec, SegmentKind};
    use alloc::string::String;
    use alloc::vec;

    fn append_rec(
        w: &mut BlockLogWriter,
        payload: &[u8],
        flags: u8,
        lz4: bool,
    ) -> Result<u64, DbError> {
        w.append_record_with_crc(payload, flags, lz4, None)
    }

    fn append_checkpoint_barrier(w: &mut BlockLogWriter, payload: &[u8]) -> Result<u64, DbError> {
        let need = WAL_HEADER_LEN + payload.len();
        let mut staged = Vec::new();
        let mut cur_block_off = w.block_off;
        let rem = WAL_BLOCK_SIZE - cur_block_off;
        if rem < need {
            staged.resize(staged.len() + rem, 0);
            cur_block_off = 0;
        }
        staged.extend_from_slice(&FragmentHeader::encode_with_payload(
            RecType::CheckpointBarrier,
            0,
            w.segment_id,
            payload,
        ));
        staged.extend_from_slice(payload);
        w.file.write_all_at(w.offset, &staged)?;
        w.offset += staged.len() as u64;
        w.block_off = (cur_block_off + need) % WAL_BLOCK_SIZE;
        Ok(w.offset)
    }

    #[test]
    fn wal_block_wrapping_multi_fragment_lz4_and_barrier() {
        let vfs = MemStoreVfs::new();
        let name = SegmentKind::Wal.file_name(7);
        let mut w = BlockLogWriter::create(&vfs, &name, 7).unwrap();

        let pad_target = WAL_BLOCK_SIZE - WAL_HEADER_LEN - 10;
        let rec1 = vec![0x41u8; pad_target];
        append_rec(&mut w, &rec1, 0, false).unwrap();
        assert_eq!(w.len() as usize, WAL_BLOCK_SIZE - 10);

        let rec2_len = if cfg!(miri) {
            512
        } else {
            WAL_BLOCK_SIZE * 2 + 5000
        };
        let mut rec2 = Vec::with_capacity(rec2_len);
        for i in 0..rec2_len {
            rec2.push(((i / 16) & 0xFF) as u8);
        }
        append_rec(&mut w, &rec2, WAL_FLAG_HAS_VLOG_PTRS, true).unwrap();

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
        append_rec(&mut w, &rec3, 0, false).unwrap();
        append_checkpoint_barrier(&mut w, &42u64.to_le_bytes()).unwrap();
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
        let name = SegmentKind::Wal.file_name(10);
        let mut w = BlockLogWriter::create(&vfs, &name, 10).unwrap();
        let end1 = append_rec(&mut w, b"record-one", 0, false).unwrap();
        let end2 = append_rec(&mut w, b"record-two", 0, false).unwrap();
        let _end3 = append_rec(&mut w, b"record-three", 0, false).unwrap();
        drop(w);

        let full = vfs.raw_bytes(&name).unwrap();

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

        let mut interior = full.clone();
        interior[WAL_HEADER_LEN + 2] ^= 0x80;
        vfs.overwrite_raw(&name, interior);
        let ro = vfs.open_read_only(&name).unwrap();
        assert!(matches!(
            scan_block_log(ro.as_ref(), 10, true),
            Err(DbError::CorruptWalInterior(_))
        ));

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
                WalOp::PutInline(1, b"k1".to_vec(), b"row1".to_vec()),
                WalOp::PutVLogPtr(
                    1,
                    b"k2".to_vec(),
                    VLogPtr {
                        vlog_file_id: 5,
                        frame_offset: 64,
                        stored_val_len: 2000,
                        expected_payload_crc32c_masked: compute_masked_crc(b"big"),
                    },
                ),
                WalOp::DeleteKey(1, b"k1".to_vec()),
                WalOp::DropTable(1),
            ],
        };
        let mut enc = Vec::new();
        batch.encode(&mut enc).unwrap();
        assert_eq!(WalCommitBatch::decode(&enc).unwrap(), batch);

        let orig_count = u32::from_le_bytes(enc[24..28].as_chunks::<4>().0[0]);
        enc[24..28].copy_from_slice(&(orig_count + 1).to_le_bytes());
        write_wal_op_envelope(&mut enc, 0x81, 99, b"fpk", b"future-payload").unwrap();
        assert_eq!(WalCommitBatch::decode(&enc).unwrap(), batch);

        let mut bad_op = Vec::new();
        batch.encode(&mut bad_op).unwrap();
        let orig = u32::from_le_bytes(bad_op[24..28].as_chunks::<4>().0[0]);
        bad_op[24..28].copy_from_slice(&(orig + 1).to_le_bytes());
        write_wal_op_envelope(&mut bad_op, 0x7F, 1, b"", b"").unwrap();
        assert!(matches!(
            WalCommitBatch::decode(&bad_op),
            Err(DbError::CorruptWalInterior(_))
        ));

        let vfs = MemStoreVfs::new();
        let wname = SegmentKind::Wal.file_name(3);
        let mut ww = BlockLogWriter::create(&vfs, &wname, 3).unwrap();
        let ro_empty = vfs.open_read_only(&wname).unwrap();
        let s_empty = scan_block_log(ro_empty.as_ref(), 3, false).unwrap();
        assert!(s_empty.records.is_empty());
        assert_eq!(s_empty.valid_len, 0);
        assert!(!s_empty.had_torn_tail);

        ww.append_batch(&batch, true, false).unwrap();
        ww.append_batch(&batch, true, true).unwrap();
        let ro = vfs.open_read_only(&wname).unwrap();
        let scanned = scan_block_log(ro.as_ref(), 3, false).unwrap();
        assert_eq!(scanned.records.len(), 2);
        assert_eq!(
            WalCommitBatch::decode(&scanned.records[0].0).unwrap(),
            batch
        );
    }

    #[test]
    fn wal_create_and_drop_index_ddl_roundtrip() {
        use crate::ops::store::{IndexDef, IndexKind};
        let batch = WalCommitBatch {
            tx_id: 7,
            commit_seq: 12,
            prev_commit_seq_low32: 11,
            ops: alloc::vec![
                WalOp::CreateIndex(IndexDef {
                    index_id: 3,
                    table_id: 1,
                    name: String::from("u_email"),
                    cols: alloc::vec![1, 2],
                    kind: IndexKind::Unique,
                    col_weights: Vec::new(),
                }),
                WalOp::CreateIndex(IndexDef {
                    index_id: 4,
                    table_id: 1,
                    name: String::from("fts_body"),
                    cols: alloc::vec![2],
                    kind: IndexKind::Search,
                    col_weights: alloc::vec![32],
                }),
                WalOp::DropIndex {
                    table_id: 1,
                    index_id: 3,
                },
            ],
        };
        let mut enc = Vec::new();
        batch.encode(&mut enc).unwrap();
        assert_eq!(WalCommitBatch::decode(&enc).unwrap(), batch);
    }
}
