//! On-disk wire framing, CRC32C masking, `LOCK` and `CURRENT` superblock codecs, order-preserving
//! `ByteComparable` key encoding, row payload encoding, and `RowLocator`/`LeafValue` records.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::host::{ReadAt, SplitMix64, StoreLock};
#[allow(unused_imports)]
pub(crate) use crate::io::checksum::xxh64_seed0;
use crate::io::checksum::{crc32c, mask_crc32c, unmask_crc32c};
use crate::model::columnar::{LogicalType, ScalarValue, TimeUnit};

use super::vlog::{VLOG_PTR_LEN, VLogPtr};
use super::{ColumnSpec, CommitSeq, DbError, PageId, SegmentId, TableDef, TableId, TxId};

pub(crate) const LOCK_MAGIC: [u8; 8] = *b"DBSTYLK1";
pub(crate) const LOCK_FORMAT_VERSION: u32 = 1;
pub(crate) const LOCK_MODE_EXCLUSIVE_WRITER: u32 = 1;
pub(crate) const LOCK_MODE_READ_ONLY_VERIFY: u32 = 2;
pub(crate) const LOCK_FRAME_LEN: usize = 64;

pub(crate) const SUPERBLOCK_MAGIC: [u8; 8] = *b"DBSTYSB1";
pub(crate) const SUPERBLOCK_FORMAT_VERSION: u32 = 1;
pub(crate) const SUPERBLOCK_SLOT_LEN: usize = 4096;
pub(crate) const SUPERBLOCK_FILE_LEN: usize = 8192;
pub(crate) const SUPERBLOCK_RESERVED_LEN: usize = 3900;
pub(crate) const SUPERBLOCK_FLAG_CLEAN_SHUTDOWN: u8 = 1 << 0;
pub(crate) const SUPERBLOCK_FLAG_STRICT_DURABILITY: u8 = 1 << 1;
pub(crate) const SUPERBLOCK_KNOWN_FLAGS: u8 =
    SUPERBLOCK_FLAG_CLEAN_SHUTDOWN | SUPERBLOCK_FLAG_STRICT_DURABILITY;

pub(crate) const DEFAULT_PAGE_SIZE_EXP: u8 = 14;
pub(crate) const MIN_PAGE_SIZE_EXP: u8 = 12;
pub(crate) const MAX_PAGE_SIZE_EXP: u8 = 14;
pub(crate) const DEFAULT_WAL_BLOCK_EXP: u8 = 15;

pub(crate) const ROW_OP_PUT: u8 = 1;
pub(crate) const ROW_OP_DELETE: u8 = 2;
pub(crate) const STORAGE_TIER_TOMBSTONE: u8 = 0;
pub(crate) const STORAGE_TIER_STY_SEG: u8 = 1;
pub(crate) const STORAGE_TIER_VLOG_INLINE: u8 = 2;
pub(crate) const ROW_LOCATOR_LEN: usize = 16;

pub(crate) const MAX_TABLE_COLUMNS: usize = 4_096;
const MAX_NESTING_DEPTH: usize = 64;
const MAX_WIRE_COLLECTION_LEN: usize = 1_048_576;

const KEY_TAG_NULL: u8 = 0x00;
const KEY_TAG_NON_NULL: u8 = 0x01;
const KEY_BYTES_ESC: u8 = 0x00;
const KEY_BYTES_ESC_LITERAL: u8 = 0xFF;
const KEY_BYTES_ESC_TERM: u8 = 0x01;

/// Computes the RocksDB-masked Castagnoli CRC-32C checksum of `data`.
#[inline]
#[must_use]
pub(crate) fn compute_masked_crc(data: &[u8]) -> u32 {
    mask_crc32c(crc32c(data))
}

/// Verifies `data` against an expected masked Castagnoli CRC-32C value.
#[inline]
pub(crate) fn verify_masked_crc(
    data: &[u8],
    expected: u32,
    ctx: &'static str,
) -> Result<(), DbError> {
    let raw = crc32c(data);
    if raw != unmask_crc32c(expected) || mask_crc32c(raw) != expected {
        return Err(DbError::ChecksumMismatch(ctx));
    }
    Ok(())
}

/// Derives a deterministic 128-bit database UUID from a caller-supplied 64-bit seed.
#[must_use]
pub(crate) fn derive_db_uuid(seed: u64) -> [u8; 16] {
    let mut rng = SplitMix64::new(seed ^ 0x4442_5354_5956_3130);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&rng.next_word().to_le_bytes());
    out[8..16].copy_from_slice(&rng.next_word().to_le_bytes());
    out
}

/// Fallible `Vec::try_reserve_exact` mapped to [`DbError::OutOfMemory`].
#[inline]
pub(crate) fn try_reserve_exact_checked<T>(
    vec: &mut Vec<T>,
    additional: usize,
) -> Result<(), DbError> {
    vec.try_reserve_exact(additional)
        .map_err(|_| DbError::OutOfMemory)
}

/// Fallible `u64` -> `usize` conversion for `wasm32` address-space safety.
#[inline]
pub(crate) fn wire_usize(val: u64, err: DbError) -> Result<usize, DbError> {
    usize::try_from(val).map_err(|_| err)
}

/// Fallible `usize` -> `u16` length encoding helper.
#[inline]
pub(crate) fn push_bytes_u16(out: &mut Vec<u8>, bytes: &[u8], err: DbError) -> Result<(), DbError> {
    let len = u16::try_from(bytes.len()).map_err(|_| err)?;
    try_reserve_exact_checked(
        out,
        2usize
            .checked_add(bytes.len())
            .ok_or(DbError::OutOfMemory)?,
    )?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

/// Fallible `usize` -> `u32` length encoding helper.
#[inline]
pub(crate) fn push_bytes_u32(out: &mut Vec<u8>, bytes: &[u8], err: DbError) -> Result<(), DbError> {
    let len = u32::try_from(bytes.len()).map_err(|_| err)?;
    try_reserve_exact_checked(
        out,
        4usize
            .checked_add(bytes.len())
            .ok_or(DbError::OutOfMemory)?,
    )?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

/// Bounds-checked little-endian binary reader cursor over an untrusted byte slice.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LeCursor<'a> {
    buf: &'a [u8],
    pos: usize,
    err: fn(&'static str) -> DbError,
}

macro_rules! le_prim {
    ($($name:ident => $ty:ty : $n:expr),+ $(,)?) => {
        $(
            #[inline]
            pub(crate) fn $name(&mut self, ctx: &'static str) -> Result<$ty, DbError> {
                Ok(<$ty>::from_le_bytes(self.array::<$n>(ctx)?))
            }
        )+
    };
}

impl<'a> LeCursor<'a> {
    #[inline]
    pub(crate) const fn new(buf: &'a [u8], err: fn(&'static str) -> DbError) -> Self {
        Self { buf, pos: 0, err }
    }

    #[inline]
    pub(crate) const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    #[inline]
    pub(crate) fn bytes(&mut self, len: usize, ctx: &'static str) -> Result<&'a [u8], DbError> {
        let end = self.pos.checked_add(len).ok_or_else(|| (self.err)(ctx))?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| (self.err)(ctx))?;
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    pub(crate) fn array<const N: usize>(&mut self, ctx: &'static str) -> Result<[u8; N], DbError> {
        let s = self.bytes(N, ctx)?;
        let (chunks, _) = s.as_chunks::<N>();
        chunks.first().copied().ok_or_else(|| (self.err)(ctx))
    }

    #[inline]
    pub(crate) fn u8(&mut self, ctx: &'static str) -> Result<u8, DbError> {
        Ok(self.array::<1>(ctx)?[0])
    }

    le_prim!(
        u16 => u16: 2, u32 => u32: 4, u64 => u64: 8,
        i8 => i8: 1, i32 => i32: 4, i64 => i64: 8, i128 => i128: 16, f64 => f64: 8
    );

    pub(crate) fn check_zeros(&mut self, len: usize, ctx: &'static str) -> Result<(), DbError> {
        let s = self.bytes(len, ctx)?;
        s.iter()
            .all(|&b| b == 0)
            .then_some(())
            .ok_or_else(|| (self.err)(ctx))
    }

    pub(crate) fn bytes_u16(&mut self, ctx: &'static str) -> Result<&'a [u8], DbError> {
        let len = usize::from(self.u16(ctx)?);
        self.bytes(len, ctx)
    }

    pub(crate) fn bytes_u32(&mut self, ctx: &'static str) -> Result<&'a [u8], DbError> {
        let len = wire_usize(u64::from(self.u32(ctx)?), DbError::OutOfMemory)?;
        self.bytes(len, ctx)
    }

    fn copy_str(&self, raw: &[u8], ctx: &'static str) -> Result<String, DbError> {
        let s = core::str::from_utf8(raw).map_err(|_| (self.err)(ctx))?;
        let mut out = String::new();
        out.try_reserve_exact(s.len())
            .map_err(|_| DbError::OutOfMemory)?;
        out.push_str(s);
        Ok(out)
    }

    fn copy_vec(raw: &[u8]) -> Result<Vec<u8>, DbError> {
        let mut out = Vec::new();
        try_reserve_exact_checked(&mut out, raw.len())?;
        out.extend_from_slice(raw);
        Ok(out)
    }

    pub(crate) fn str_u16(&mut self, ctx: &'static str) -> Result<String, DbError> {
        let raw = self.bytes_u16(ctx)?;
        self.copy_str(raw, ctx)
    }

    pub(crate) fn str_u32(&mut self, ctx: &'static str) -> Result<String, DbError> {
        let raw = self.bytes_u32(ctx)?;
        self.copy_str(raw, ctx)
    }

    pub(crate) fn vec_u32(&mut self, ctx: &'static str) -> Result<Vec<u8>, DbError> {
        Self::copy_vec(self.bytes_u32(ctx)?)
    }

    pub(crate) fn vec_u16(&mut self, ctx: &'static str) -> Result<Vec<u8>, DbError> {
        Self::copy_vec(self.bytes_u16(ctx)?)
    }
}

/// 64-byte advisory lock frame stored inside `LOCK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AdvisoryLockFrame {
    pub lock_mode: u32,
    pub db_uuid: [u8; 16],
    pub holder_nonce: u64,
    pub opened_generation: u64,
    pub logical_epoch: u64,
}

impl AdvisoryLockFrame {
    /// Serializes this lock frame into its exact 64-byte little-endian representation.
    #[must_use]
    pub(crate) fn encode(&self) -> [u8; LOCK_FRAME_LEN] {
        let mut out = [0u8; LOCK_FRAME_LEN];
        out[0..8].copy_from_slice(&LOCK_MAGIC);
        out[8..12].copy_from_slice(&LOCK_FORMAT_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&self.lock_mode.to_le_bytes());
        out[16..32].copy_from_slice(&self.db_uuid);
        out[32..40].copy_from_slice(&self.holder_nonce.to_le_bytes());
        out[40..48].copy_from_slice(&self.opened_generation.to_le_bytes());
        out[48..56].copy_from_slice(&self.logical_epoch.to_le_bytes());
        // Bytes 56..60 are reserved_zero = 0.
        let crc = compute_masked_crc(&out[..60]);
        out[60..64].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Parses and checksum-verifies a 64-byte `LOCK` frame.
    pub(crate) fn decode(buf: &[u8]) -> Result<Self, DbError> {
        if buf.len() != LOCK_FRAME_LEN {
            return Err(DbError::CorruptSuperblock("invalid LOCK frame length"));
        }
        let expected_crc = u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]);
        verify_masked_crc(&buf[..60], expected_crc, "LOCK frame")?;
        let mut c = LeCursor::new(buf, DbError::CorruptSuperblock);
        let magic = c.array::<8>("LOCK magic")?;
        if magic != LOCK_MAGIC {
            return Err(DbError::CorruptSuperblock("invalid LOCK magic"));
        }
        let version = c.u32("LOCK version")?;
        if version != LOCK_FORMAT_VERSION {
            return Err(DbError::CorruptSuperblock(
                "unsupported LOCK format version",
            ));
        }
        let lock_mode = c.u32("LOCK mode")?;
        if lock_mode != LOCK_MODE_EXCLUSIVE_WRITER && lock_mode != LOCK_MODE_READ_ONLY_VERIFY {
            return Err(DbError::CorruptSuperblock("invalid LOCK mode"));
        }
        let db_uuid = c.array::<16>("LOCK db_uuid")?;
        let holder_nonce = c.u64("LOCK holder_nonce")?;
        let opened_generation = c.u64("LOCK opened_generation")?;
        let logical_epoch = c.u64("LOCK logical_epoch")?;
        c.check_zeros(4, "LOCK reserved_zero")?;
        Ok(Self {
            lock_mode,
            db_uuid,
            holder_nonce,
            opened_generation,
            logical_epoch,
        })
    }

    /// Writes and syncs this 64-byte frame directly through an acquired [`StoreLock`].
    pub(crate) fn write_and_sync(&self, lock: &dyn StoreLock) -> Result<(), DbError> {
        let frame = self.encode();
        lock.write_all_at(0, &frame)?;
        lock.sync_data()?;
        Ok(())
    }

    /// Reads and validates a 64-byte lock frame from `file`.
    pub(crate) fn read_from(file: &dyn ReadAt) -> Result<Self, DbError> {
        let mut buf = [0u8; LOCK_FRAME_LEN];
        file.read_exact_at(0, &mut buf)?;
        Self::decode(&buf)
    }
}

/// 4,096-byte superblock slot stored at offset `0` (Slot 0) or `4096` (Slot 1) inside `CURRENT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SuperblockSlot {
    pub slot_index: u8,
    pub state_flags: u8,
    pub page_size_exp: u8,
    pub wal_block_exp: u8,
    pub generation: u64,
    pub db_uuid: [u8; 16],
    pub checkpoint_commit_seq: CommitSeq,
    pub next_tx_id: TxId,
    pub next_file_id: SegmentId,
    pub active_manifest_id: SegmentId,
    pub active_manifest_valid_len: u64,
    pub active_manifest_crc32c_masked: u32,
    pub min_live_wal_id: SegmentId,
    pub index_file_id: SegmentId,
    pub index_allocated_pages: u64,
    pub root_pages: [PageId; 5],
    pub root_crcs: [u32; 5],
    pub logical_clock_watermark: u64,
    pub live_rows: u64,
}

impl SuperblockSlot {
    /// Returns the inactive alternating slot index (`self.slot_index ^ 1`).
    #[inline]
    #[must_use]
    pub(crate) const fn next_slot_index(&self) -> u8 {
        self.slot_index ^ 1
    }

    /// Serializes this superblock slot into its exact 4,096-byte little-endian layout.
    #[must_use]
    pub(crate) fn encode(&self) -> [u8; SUPERBLOCK_SLOT_LEN] {
        let mut out = [0u8; SUPERBLOCK_SLOT_LEN];
        out[0x000..0x008].copy_from_slice(&SUPERBLOCK_MAGIC);
        out[0x008..0x00C].copy_from_slice(&SUPERBLOCK_FORMAT_VERSION.to_le_bytes());
        out[0x00C] = self.slot_index;
        out[0x00D] = self.state_flags;
        out[0x00E] = self.page_size_exp;
        out[0x00F] = self.wal_block_exp;
        out[0x010..0x018].copy_from_slice(&self.generation.to_le_bytes());
        out[0x018..0x028].copy_from_slice(&self.db_uuid);
        out[0x028..0x030].copy_from_slice(&self.checkpoint_commit_seq.to_le_bytes());
        out[0x030..0x038].copy_from_slice(&self.next_tx_id.to_le_bytes());
        out[0x038..0x040].copy_from_slice(&self.next_file_id.to_le_bytes());
        out[0x040..0x048].copy_from_slice(&self.active_manifest_id.to_le_bytes());
        out[0x048..0x050].copy_from_slice(&self.active_manifest_valid_len.to_le_bytes());
        out[0x050..0x054].copy_from_slice(&self.active_manifest_crc32c_masked.to_le_bytes());
        // 0x054..0x058: pad0 = 0
        out[0x058..0x060].copy_from_slice(&self.min_live_wal_id.to_le_bytes());
        out[0x060..0x068].copy_from_slice(&self.index_file_id.to_le_bytes());
        out[0x068..0x070].copy_from_slice(&self.index_allocated_pages.to_le_bytes());
        for (i, &page) in self.root_pages.iter().enumerate() {
            let off = 0x070 + i * 8;
            out[off..off + 8].copy_from_slice(&page.to_le_bytes());
        }
        for (i, &crc) in self.root_crcs.iter().enumerate() {
            let off = 0x098 + i * 4;
            out[off..off + 4].copy_from_slice(&crc.to_le_bytes());
        }
        // 0x0AC..0x0B0: pad1 = 0
        out[0x0B0..0x0B8].copy_from_slice(&self.logical_clock_watermark.to_le_bytes());
        out[0x0B8..0x0C0].copy_from_slice(&self.live_rows.to_le_bytes());
        // 0x0C0..0xFFC: reserved_zero = [0u8; 3900]
        let crc = compute_masked_crc(&out[..0xFFC]);
        out[0xFFC..0x1000].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Parses and validates a 4,096-byte superblock slot against `expected_slot` (`0` or `1`).
    pub(crate) fn decode(buf: &[u8], expected_slot: u8) -> Result<Self, DbError> {
        if buf.len() != SUPERBLOCK_SLOT_LEN {
            return Err(DbError::CorruptSuperblock("invalid superblock slot length"));
        }
        let expected_crc = u32::from_le_bytes([buf[0xFFC], buf[0xFFD], buf[0xFFE], buf[0xFFF]]);
        verify_masked_crc(&buf[..0xFFC], expected_crc, "CURRENT superblock slot")?;

        let mut c = LeCursor::new(buf, DbError::CorruptSuperblock);
        if c.array::<8>("superblock magic")? != SUPERBLOCK_MAGIC {
            return Err(DbError::CorruptSuperblock("invalid superblock magic"));
        }
        if c.u32("superblock version")? != SUPERBLOCK_FORMAT_VERSION {
            return Err(DbError::CorruptSuperblock(
                "unsupported superblock format version",
            ));
        }
        let slot_index = c.u8("slot_index")?;
        if slot_index != expected_slot || slot_index > 1 {
            return Err(DbError::CorruptSuperblock(
                "misdirected superblock slot_index",
            ));
        }
        let state_flags = c.u8("state_flags")?;
        if state_flags & !SUPERBLOCK_KNOWN_FLAGS != 0 {
            return Err(DbError::CorruptSuperblock(
                "unknown superblock state_flags bits",
            ));
        }
        let page_size_exp = c.u8("page_size_exp")?;
        if !(MIN_PAGE_SIZE_EXP..=MAX_PAGE_SIZE_EXP).contains(&page_size_exp) {
            return Err(DbError::CorruptSuperblock("invalid page_size_exp"));
        }
        let wal_block_exp = c.u8("wal_block_exp")?;
        if wal_block_exp != DEFAULT_WAL_BLOCK_EXP {
            return Err(DbError::CorruptSuperblock("invalid wal_block_exp"));
        }
        let generation = c.u64("generation")?;
        if generation == 0 {
            return Err(DbError::CorruptSuperblock(
                "superblock generation must be >= 1",
            ));
        }
        let db_uuid = c.array::<16>("db_uuid")?;
        let checkpoint_commit_seq = c.u64("checkpoint_commit_seq")?;
        let next_tx_id = c.u64("next_tx_id")?;
        let next_file_id = c.u64("next_file_id")?;
        let active_manifest_id = c.u64("active_manifest_id")?;
        let active_manifest_valid_len = c.u64("active_manifest_valid_len")?;
        let active_manifest_crc32c_masked = c.u32("active_manifest_crc32c_masked")?;
        c.check_zeros(4, "superblock pad0")?;
        let min_live_wal_id = c.u64("min_live_wal_id")?;
        if min_live_wal_id == 0 {
            return Err(DbError::CorruptSuperblock(
                "superblock min_live_wal_id must be >= 1",
            ));
        }
        let index_file_id = c.u64("index_file_id")?;
        let index_allocated_pages = c.u64("index_allocated_pages")?;
        let mut root_pages = [0u64; 5];
        for slot in &mut root_pages {
            *slot = c.u64("root_pages")?;
        }
        let mut root_crcs = [0u32; 5];
        for slot in &mut root_crcs {
            *slot = c.u32("root_crcs")?;
        }
        c.check_zeros(4, "superblock pad1")?;
        let logical_clock_watermark = c.u64("logical_clock_watermark")?;
        let live_rows = c.u64("live_rows")?;
        c.check_zeros(SUPERBLOCK_RESERVED_LEN, "superblock reserved_zero")?;
        Ok(Self {
            slot_index,
            state_flags,
            page_size_exp,
            wal_block_exp,
            generation,
            db_uuid,
            checkpoint_commit_seq,
            next_tx_id,
            next_file_id,
            active_manifest_id,
            active_manifest_valid_len,
            active_manifest_crc32c_masked,
            min_live_wal_id,
            index_file_id,
            index_allocated_pages,
            root_pages,
            root_crcs,
            logical_clock_watermark,
            live_rows,
        })
    }
}

/// 16-byte leaf row locator stored inside primary-key CoW B+Tree leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowLocator {
    pub op_kind: u8,
    pub storage_tier: u8,
    pub row_ordinal: u32,
    pub segment_id: SegmentId,
}

impl RowLocator {
    #[must_use]
    pub(crate) fn encode(&self) -> [u8; ROW_LOCATOR_LEN] {
        let mut out = [0u8; ROW_LOCATOR_LEN];
        out[0] = self.op_kind;
        out[1] = self.storage_tier;
        out[4..8].copy_from_slice(&self.row_ordinal.to_le_bytes());
        out[8..16].copy_from_slice(&self.segment_id.to_le_bytes());
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, DbError> {
        if bytes.len() != ROW_LOCATOR_LEN {
            return Err(DbError::CorruptIndex("invalid RowLocator length"));
        }
        let mut c = LeCursor::new(bytes, DbError::CorruptIndex);
        let op_kind = c.u8("RowLocator op_kind")?;
        if op_kind != ROW_OP_PUT && op_kind != ROW_OP_DELETE {
            return Err(DbError::CorruptIndex("invalid RowLocator op_kind"));
        }
        let storage_tier = c.u8("RowLocator storage_tier")?;
        if storage_tier > STORAGE_TIER_VLOG_INLINE {
            return Err(DbError::CorruptIndex("invalid RowLocator storage_tier"));
        }
        c.check_zeros(2, "RowLocator pad")?;
        let row_ordinal = c.u32("RowLocator row_ordinal")?;
        let segment_id = c.u64("RowLocator segment_id")?;
        Ok(Self {
            op_kind,
            storage_tier,
            row_ordinal,
            segment_id,
        })
    }
}

/// Primary-key B+Tree leaf value (`16` bytes for `.sty`/tombstone, `40` bytes for inline VLog).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LeafValue {
    pub locator: RowLocator,
    pub vlog_ptr: Option<VLogPtr>,
}

impl LeafValue {
    pub(crate) fn encode(&self, out: &mut Vec<u8>) -> Result<(), DbError> {
        match (self.locator.storage_tier, self.vlog_ptr) {
            (STORAGE_TIER_VLOG_INLINE, Some(ptr)) => {
                try_reserve_exact_checked(out, ROW_LOCATOR_LEN + VLOG_PTR_LEN)?;
                out.extend_from_slice(&self.locator.encode());
                out.extend_from_slice(&ptr.encode());
                Ok(())
            }
            (STORAGE_TIER_TOMBSTONE | STORAGE_TIER_STY_SEG, None) => {
                try_reserve_exact_checked(out, ROW_LOCATOR_LEN)?;
                out.extend_from_slice(&self.locator.encode());
                Ok(())
            }
            _ => Err(DbError::InvalidArgument(
                "LeafValue storage_tier and vlog_ptr mismatch",
            )),
        }
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, DbError> {
        let head = bytes
            .get(..ROW_LOCATOR_LEN)
            .ok_or(DbError::CorruptIndex("truncated LeafValue"))?;
        let locator = RowLocator::decode(head)?;
        match locator.storage_tier {
            STORAGE_TIER_TOMBSTONE | STORAGE_TIER_STY_SEG => {
                if bytes.len() != ROW_LOCATOR_LEN {
                    return Err(DbError::CorruptIndex("unexpected trailing LeafValue bytes"));
                }
                Ok(Self {
                    locator,
                    vlog_ptr: None,
                })
            }
            STORAGE_TIER_VLOG_INLINE => {
                if bytes.len() != ROW_LOCATOR_LEN + VLOG_PTR_LEN {
                    return Err(DbError::CorruptIndex("invalid VLog LeafValue length"));
                }
                let ptr = VLogPtr::decode(&bytes[ROW_LOCATOR_LEN..])?;
                Ok(Self {
                    locator,
                    vlog_ptr: Some(ptr),
                })
            }
            _ => Err(DbError::CorruptIndex("invalid LeafValue storage_tier")),
        }
    }
}

// ============================================================================
// Order-preserving ByteComparable PK key codec + MVCC descending seq suffix
// ============================================================================

#[inline]
fn encode_f64_ordered(v: f64) -> [u8; 8] {
    let bits = if v.is_nan() {
        // Canonical quiet positive NaN so all NaNs compare equal and sort strictly > +inf.
        0x7FF8_0000_0000_0000u64
    } else if v == 0.0 {
        // Normalize -0.0 to +0.0 per spec §6.
        0u64
    } else {
        v.to_bits()
    };
    let ordered = if (bits & (1u64 << 63)) != 0 {
        !bits
    } else {
        bits ^ (1u64 << 63)
    };
    ordered.to_be_bytes()
}

#[inline]
fn decode_f64_ordered(raw: [u8; 8]) -> f64 {
    let enc = u64::from_be_bytes(raw);
    let bits = if (enc & (1u64 << 63)) == 0 {
        !enc
    } else {
        enc ^ (1u64 << 63)
    };
    f64::from_bits(bits)
}

fn encode_escaped_bytes(src: &[u8], out: &mut Vec<u8>) -> Result<(), DbError> {
    let extra = src.iter().filter(|&&b| b == KEY_BYTES_ESC).count();
    let needed = src
        .len()
        .checked_add(extra)
        .and_then(|n| n.checked_add(2))
        .ok_or(DbError::OutOfMemory)?;
    try_reserve_exact_checked(out, needed)?;
    for &b in src {
        if b == KEY_BYTES_ESC {
            out.push(KEY_BYTES_ESC);
            out.push(KEY_BYTES_ESC_LITERAL);
        } else {
            out.push(b);
        }
    }
    out.push(KEY_BYTES_ESC);
    out.push(KEY_BYTES_ESC_TERM);
    Ok(())
}

fn decode_escaped_bytes(bytes: &[u8], pos: &mut usize) -> Result<Vec<u8>, DbError> {
    let mut out = Vec::new();
    while let Some(&b) = bytes.get(*pos) {
        *pos += 1;
        if b == KEY_BYTES_ESC {
            let next = *bytes.get(*pos).ok_or(DbError::CorruptIndex(
                "truncated escaped ByteComparable key",
            ))?;
            *pos += 1;
            match next {
                KEY_BYTES_ESC_LITERAL => {
                    try_reserve_exact_checked(&mut out, 1)?;
                    out.push(KEY_BYTES_ESC);
                }
                KEY_BYTES_ESC_TERM => return Ok(out),
                _ => {
                    return Err(DbError::CorruptIndex(
                        "invalid escape sequence in ByteComparable key",
                    ));
                }
            }
        } else {
            try_reserve_exact_checked(&mut out, 1)?;
            out.push(b);
        }
    }
    Err(DbError::CorruptIndex(
        "unterminated ByteComparable byte/string key",
    ))
}

#[inline]
fn push_checked(out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), DbError> {
    try_reserve_exact_checked(out, bytes.len())?;
    out.extend_from_slice(bytes);
    Ok(())
}

#[inline]
fn push_tagged(out: &mut Vec<u8>, tag: u8, payload: &[u8]) -> Result<(), DbError> {
    try_reserve_exact_checked(
        out,
        1usize
            .checked_add(payload.len())
            .ok_or(DbError::OutOfMemory)?,
    )?;
    out.push(tag);
    out.extend_from_slice(payload);
    Ok(())
}

/// Appends the order-preserving `ByteComparable` encoding of a single primary-key scalar.
pub(crate) fn encode_pk_scalar(val: &ScalarValue, out: &mut Vec<u8>) -> Result<(), DbError> {
    if matches!(val, ScalarValue::Null) {
        return push_checked(out, &[KEY_TAG_NULL]);
    }
    match val {
        ScalarValue::Bool(b) => push_tagged(out, KEY_TAG_NON_NULL, &[u8::from(*b)]),
        ScalarValue::Int32(v) | ScalarValue::Date32(v) => push_tagged(
            out,
            KEY_TAG_NON_NULL,
            &((*v as u32) ^ (1u32 << 31)).to_be_bytes(),
        ),
        ScalarValue::Int64(v) | ScalarValue::Timestamp64 { ticks: v, .. } => push_tagged(
            out,
            KEY_TAG_NON_NULL,
            &((*v as u64) ^ (1u64 << 63)).to_be_bytes(),
        ),
        ScalarValue::UInt64(v) => push_tagged(out, KEY_TAG_NON_NULL, &v.to_be_bytes()),
        ScalarValue::Int128(v) | ScalarValue::Decimal128 { value: v, .. } => push_tagged(
            out,
            KEY_TAG_NON_NULL,
            &((*v as u128) ^ (1u128 << 127)).to_be_bytes(),
        ),
        ScalarValue::Float64(v) => push_tagged(out, KEY_TAG_NON_NULL, &encode_f64_ordered(*v)),
        ScalarValue::Utf8(s) => {
            push_checked(out, &[KEY_TAG_NON_NULL])?;
            encode_escaped_bytes(s.as_bytes(), out)
        }
        ScalarValue::Binary(b) => {
            push_checked(out, &[KEY_TAG_NON_NULL])?;
            encode_escaped_bytes(b, out)
        }
        ScalarValue::Null => unreachable!(),
        _ => Err(DbError::InvalidArgument(
            "unsupported scalar type in primary key",
        )),
    }
}

/// Encodes `table_id.to_be_bytes() || ByteComparable(pk_vals)` into `out`.
pub(crate) fn encode_pk_key(
    table_id: TableId,
    pk_vals: &[ScalarValue],
    out: &mut Vec<u8>,
) -> Result<(), DbError> {
    if pk_vals.is_empty() {
        return Err(DbError::InvalidArgument(
            "primary key values cannot be empty",
        ));
    }
    try_reserve_exact_checked(out, 4)?;
    out.extend_from_slice(&table_id.to_be_bytes());
    for v in pk_vals {
        encode_pk_scalar(v, out)?;
    }
    Ok(())
}

/// Decodes a `ByteComparable` primary key produced by [`encode_pk_key`] given its column types.
pub(crate) fn decode_pk_key(
    bytes: &[u8],
    pk_types: &[LogicalType],
) -> Result<(TableId, Vec<ScalarValue>), DbError> {
    let head = bytes
        .get(..4)
        .ok_or(DbError::CorruptIndex("truncated PK table_id"))?;
    let table_id = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    let mut pos = 4usize;
    let mut vals = Vec::new();
    try_reserve_exact_checked(&mut vals, pk_types.len())?;
    for ty in pk_types {
        let tag = *bytes
            .get(pos)
            .ok_or(DbError::CorruptIndex("truncated PK null tag"))?;
        pos += 1;
        if tag == KEY_TAG_NULL {
            vals.push(ScalarValue::Null);
            continue;
        }
        if tag != KEY_TAG_NON_NULL {
            return Err(DbError::CorruptIndex("invalid PK null tag"));
        }
        let val = match ty.unwrap_dict() {
            LogicalType::Bool => {
                let b = *bytes
                    .get(pos)
                    .ok_or(DbError::CorruptIndex("truncated Bool PK"))?;
                pos += 1;
                match b {
                    0 => ScalarValue::Bool(false),
                    1 => ScalarValue::Bool(true),
                    _ => return Err(DbError::CorruptIndex("invalid Bool PK byte")),
                }
            }
            LogicalType::Int32 => {
                let raw = take_arr::<4>(bytes, &mut pos)?;
                ScalarValue::Int32((u32::from_be_bytes(raw) ^ (1u32 << 31)) as i32)
            }
            LogicalType::Date32 => {
                let raw = take_arr::<4>(bytes, &mut pos)?;
                ScalarValue::Date32((u32::from_be_bytes(raw) ^ (1u32 << 31)) as i32)
            }
            LogicalType::Int64 => {
                let raw = take_arr::<8>(bytes, &mut pos)?;
                ScalarValue::Int64((u64::from_be_bytes(raw) ^ (1u64 << 63)) as i64)
            }
            LogicalType::UInt64 => {
                let raw = take_arr::<8>(bytes, &mut pos)?;
                ScalarValue::UInt64(u64::from_be_bytes(raw))
            }
            LogicalType::Timestamp64 { unit, tz_id } => {
                let raw = take_arr::<8>(bytes, &mut pos)?;
                ScalarValue::Timestamp64 {
                    ticks: (u64::from_be_bytes(raw) ^ (1u64 << 63)) as i64,
                    tz_id: *tz_id,
                    unit: *unit,
                }
            }
            LogicalType::Decimal { precision, scale } => {
                let raw = take_arr::<16>(bytes, &mut pos)?;
                ScalarValue::Decimal128 {
                    value: (u128::from_be_bytes(raw) ^ (1u128 << 127)) as i128,
                    precision: *precision,
                    scale: *scale,
                }
            }
            LogicalType::Float64 => {
                let raw = take_arr::<8>(bytes, &mut pos)?;
                ScalarValue::Float64(decode_f64_ordered(raw))
            }
            LogicalType::Utf8 => {
                let raw = decode_escaped_bytes(bytes, &mut pos)?;
                let s = String::from_utf8(raw)
                    .map_err(|_| DbError::CorruptIndex("invalid UTF-8 in PK"))?;
                ScalarValue::Utf8(s)
            }
            LogicalType::Binary => ScalarValue::Binary(decode_escaped_bytes(bytes, &mut pos)?),
            _ => {
                return Err(DbError::InvalidArgument(
                    "unsupported LogicalType in primary key decode",
                ));
            }
        };
        vals.push(val);
    }
    if pos != bytes.len() {
        return Err(DbError::CorruptIndex("trailing bytes in encoded PK"));
    }
    Ok((table_id, vals))
}

#[inline]
fn take_arr<const N: usize>(bytes: &[u8], pos: &mut usize) -> Result<[u8; N], DbError> {
    let end = pos
        .checked_add(N)
        .ok_or(DbError::CorruptIndex("PK slice overflow"))?;
    let s = bytes
        .get(*pos..end)
        .ok_or(DbError::CorruptIndex("truncated PK scalar"))?;
    *pos = end;
    let (chunks, _) = s.as_chunks::<N>();
    chunks
        .first()
        .copied()
        .ok_or(DbError::CorruptIndex("truncated PK scalar"))
}

/// Appends `user_key || (!seq).to_be_bytes()` so newer versions sort first.
pub(crate) fn encode_mvcc_key(user_key: &[u8], seq: CommitSeq, out: &mut Vec<u8>) {
    out.reserve(user_key.len().saturating_add(8));
    out.extend_from_slice(user_key);
    out.extend_from_slice(&(!seq).to_be_bytes());
}

/// Splits an MVCC key into `(user_key, commit_seq)`.
pub(crate) fn split_mvcc_key(mvcc_key: &[u8]) -> Result<(&[u8], CommitSeq), DbError> {
    if mvcc_key.len() < 8 {
        return Err(DbError::CorruptIndex(
            "MVCC key shorter than 8-byte seq suffix",
        ));
    }
    let split = mvcc_key.len() - 8;
    let tail = &mvcc_key[split..];
    let inv = u64::from_be_bytes([
        tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7],
    ]);
    Ok((&mvcc_key[..split], !inv))
}

// ============================================================================
// Compact binary row payload codec (WAL / VLog / MemTable)
// ============================================================================

const SCALAR_TAG_NULL: u8 = 0;
const SCALAR_TAG_ABSENT: u8 = 1;
const SCALAR_TAG_BOOL: u8 = 2;
const SCALAR_TAG_I32: u8 = 3;
const SCALAR_TAG_I64: u8 = 4;
const SCALAR_TAG_U64: u8 = 5;
const SCALAR_TAG_I128: u8 = 6;
const SCALAR_TAG_DECIMAL128: u8 = 7;
const SCALAR_TAG_DATE32: u8 = 8;
const SCALAR_TAG_TIMESTAMP64: u8 = 9;
const SCALAR_TAG_F64: u8 = 10;
const SCALAR_TAG_UTF8: u8 = 11;
const SCALAR_TAG_BINARY: u8 = 12;
const SCALAR_TAG_VARIANT: u8 = 13;
const SCALAR_TAG_STRUCT: u8 = 14;
const SCALAR_TAG_LIST: u8 = 15;

fn encode_scalar_rec(val: &ScalarValue, out: &mut Vec<u8>, depth: usize) -> Result<(), DbError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(DbError::InvalidArgument("row nesting depth exceeded"));
    }
    match val {
        ScalarValue::Null => push_checked(out, &[SCALAR_TAG_NULL]),
        ScalarValue::Absent => push_checked(out, &[SCALAR_TAG_ABSENT]),
        ScalarValue::Bool(b) => push_tagged(out, SCALAR_TAG_BOOL, &[u8::from(*b)]),
        ScalarValue::Int32(v) => push_tagged(out, SCALAR_TAG_I32, &v.to_le_bytes()),
        ScalarValue::Int64(v) => push_tagged(out, SCALAR_TAG_I64, &v.to_le_bytes()),
        ScalarValue::UInt64(v) => push_tagged(out, SCALAR_TAG_U64, &v.to_le_bytes()),
        ScalarValue::Int128(v) => push_tagged(out, SCALAR_TAG_I128, &v.to_le_bytes()),
        ScalarValue::Decimal128 {
            value,
            precision,
            scale,
        } => {
            push_tagged(out, SCALAR_TAG_DECIMAL128, &value.to_le_bytes())?;
            push_checked(out, &[*precision, *scale as u8])
        }
        ScalarValue::Date32(v) => push_tagged(out, SCALAR_TAG_DATE32, &v.to_le_bytes()),
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            push_tagged(out, SCALAR_TAG_TIMESTAMP64, &ticks.to_le_bytes())?;
            let [t0, t1] = tz_id.to_le_bytes();
            push_checked(out, &[t0, t1, *unit as u8])
        }
        ScalarValue::Float64(v) => push_tagged(out, SCALAR_TAG_F64, &v.to_bits().to_le_bytes()),
        ScalarValue::Utf8(s) => {
            push_checked(out, &[SCALAR_TAG_UTF8])?;
            push_bytes_u32(
                out,
                s.as_bytes(),
                DbError::InvalidArgument("UTF-8 scalar too large"),
            )
        }
        ScalarValue::Binary(b) => {
            push_checked(out, &[SCALAR_TAG_BINARY])?;
            push_bytes_u32(out, b, DbError::InvalidArgument("Binary scalar too large"))
        }
        ScalarValue::Variant(b) => {
            push_checked(out, &[SCALAR_TAG_VARIANT])?;
            push_bytes_u32(out, b, DbError::InvalidArgument("Variant scalar too large"))
        }
        ScalarValue::Struct(fields) => {
            let count = u32::try_from(fields.len())
                .map_err(|_| DbError::InvalidArgument("Struct field count overflow"))?;
            push_tagged(out, SCALAR_TAG_STRUCT, &count.to_le_bytes())?;
            for (name, v) in fields {
                push_bytes_u16(
                    out,
                    name.as_bytes(),
                    DbError::InvalidArgument("Struct field name too long"),
                )?;
                encode_scalar_rec(v, out, depth + 1)?;
            }
            Ok(())
        }
        ScalarValue::List(items) => {
            let count = u32::try_from(items.len())
                .map_err(|_| DbError::InvalidArgument("List length overflow"))?;
            push_tagged(out, SCALAR_TAG_LIST, &count.to_le_bytes())?;
            for item in items {
                encode_scalar_rec(item, out, depth + 1)?;
            }
            Ok(())
        }
    }
}

fn decode_scalar_rec(c: &mut LeCursor<'_>, depth: usize) -> Result<ScalarValue, DbError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(DbError::CorruptWalInterior(
            "row payload nesting depth exceeded",
        ));
    }
    let tag = c.u8("row scalar tag")?;
    match tag {
        SCALAR_TAG_NULL => Ok(ScalarValue::Null),
        SCALAR_TAG_ABSENT => Ok(ScalarValue::Absent),
        SCALAR_TAG_BOOL => match c.u8("row bool")? {
            0 => Ok(ScalarValue::Bool(false)),
            1 => Ok(ScalarValue::Bool(true)),
            _ => Err(DbError::CorruptWalInterior("invalid bool byte in row")),
        },
        SCALAR_TAG_I32 => Ok(ScalarValue::Int32(c.i32("row i32")?)),
        SCALAR_TAG_I64 => Ok(ScalarValue::Int64(c.i64("row i64")?)),
        SCALAR_TAG_U64 => Ok(ScalarValue::UInt64(c.u64("row u64")?)),
        SCALAR_TAG_I128 => Ok(ScalarValue::Int128(c.i128("row i128")?)),
        SCALAR_TAG_DECIMAL128 => {
            let value = c.i128("row decimal128")?;
            let precision = c.u8("row decimal precision")?;
            let scale = c.i8("row decimal scale")?;
            Ok(ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            })
        }
        SCALAR_TAG_DATE32 => Ok(ScalarValue::Date32(c.i32("row date32")?)),
        SCALAR_TAG_TIMESTAMP64 => {
            let ticks = c.i64("row timestamp ticks")?;
            let tz_id = c.u16("row timestamp tz_id")?;
            let unit = decode_time_unit(c.u8("row timestamp unit")?)?;
            Ok(ScalarValue::Timestamp64 { ticks, tz_id, unit })
        }
        SCALAR_TAG_F64 => Ok(ScalarValue::Float64(c.f64("row f64")?)),
        SCALAR_TAG_UTF8 => Ok(ScalarValue::Utf8(c.str_u32("row utf8")?)),
        SCALAR_TAG_BINARY => Ok(ScalarValue::Binary(c.vec_u32("row binary")?)),
        SCALAR_TAG_VARIANT => Ok(ScalarValue::Variant(c.vec_u32("row variant")?)),
        SCALAR_TAG_STRUCT => {
            let count = wire_usize(u64::from(c.u32("row struct count")?), DbError::OutOfMemory)?;
            if count > MAX_WIRE_COLLECTION_LEN {
                return Err(DbError::OutOfMemory);
            }
            let mut fields = Vec::new();
            try_reserve_exact_checked(&mut fields, count)?;
            for _ in 0..count {
                let name = c.str_u16("row struct field name")?.into_boxed_str();
                let v = decode_scalar_rec(c, depth + 1)?;
                fields.push((name, v));
            }
            Ok(ScalarValue::Struct(fields))
        }
        SCALAR_TAG_LIST => {
            let count = wire_usize(u64::from(c.u32("row list count")?), DbError::OutOfMemory)?;
            if count > MAX_WIRE_COLLECTION_LEN {
                return Err(DbError::OutOfMemory);
            }
            let mut items = Vec::new();
            try_reserve_exact_checked(&mut items, count)?;
            for _ in 0..count {
                items.push(decode_scalar_rec(c, depth + 1)?);
            }
            Ok(ScalarValue::List(items))
        }
        _ => Err(DbError::CorruptWalInterior("unknown row scalar tag")),
    }
}

/// Encodes a row of [`ScalarValue`]s into compact tagged little-endian binary framing.
pub(crate) fn encode_row_payload(vals: &[ScalarValue], out: &mut Vec<u8>) -> Result<(), DbError> {
    let count = u32::try_from(vals.len())
        .map_err(|_| DbError::InvalidArgument("row column count overflow"))?;
    try_reserve_exact_checked(out, 4)?;
    out.extend_from_slice(&count.to_le_bytes());
    for v in vals {
        encode_scalar_rec(v, out, 0)?;
    }
    Ok(())
}

/// Decodes a row payload produced by [`encode_row_payload`] and validates column count against `cols`.
pub(crate) fn decode_row_payload(
    bytes: &[u8],
    cols: &[ColumnSpec],
) -> Result<Vec<ScalarValue>, DbError> {
    let mut c = LeCursor::new(bytes, DbError::CorruptWalInterior);
    let count = wire_usize(u64::from(c.u32("row column count")?), DbError::OutOfMemory)?;
    if count != cols.len() {
        return Err(DbError::SchemaMismatch(alloc::format!(
            "row column count {count} does not match schema {}",
            cols.len()
        )));
    }
    let mut vals = Vec::new();
    try_reserve_exact_checked(&mut vals, count)?;
    for _ in 0..count {
        vals.push(decode_scalar_rec(&mut c, 0)?);
    }
    if !c.is_empty() {
        return Err(DbError::CorruptWalInterior("trailing bytes in row payload"));
    }
    Ok(vals)
}

// ============================================================================
// Shared LogicalType & TableDef wire codec (WAL DDL + MANIFEST catalog)
// ============================================================================

const LT_NULL: u8 = 0;
const LT_BOOL: u8 = 1;
const LT_I32: u8 = 2;
const LT_I64: u8 = 3;
const LT_U64: u8 = 4;
const LT_F64: u8 = 5;
const LT_DECIMAL: u8 = 6;
const LT_DATE32: u8 = 7;
const LT_TIMESTAMP64: u8 = 8;
const LT_UTF8: u8 = 9;
const LT_BINARY: u8 = 10;
const LT_DICT: u8 = 11;
const LT_VARIANT: u8 = 12;
const LT_STRUCT: u8 = 13;
const LT_LIST: u8 = 14;

#[inline]
fn decode_time_unit(v: u8) -> Result<TimeUnit, DbError> {
    match v {
        0 => Ok(TimeUnit::Second),
        1 => Ok(TimeUnit::Millisecond),
        2 => Ok(TimeUnit::Microsecond),
        3 => Ok(TimeUnit::Nanosecond),
        _ => Err(DbError::CorruptManifest("invalid Timestamp64 time unit")),
    }
}

pub(crate) fn encode_logical_type(
    ty: &LogicalType,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), DbError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(DbError::InvalidArgument(
            "LogicalType nesting depth exceeded",
        ));
    }
    match ty {
        LogicalType::Null => out.push(LT_NULL),
        LogicalType::Bool => out.push(LT_BOOL),
        LogicalType::Int32 => out.push(LT_I32),
        LogicalType::Int64 => out.push(LT_I64),
        LogicalType::UInt64 => out.push(LT_U64),
        LogicalType::Float64 => out.push(LT_F64),
        LogicalType::Decimal { precision, scale } => {
            out.push(LT_DECIMAL);
            out.push(*precision);
            out.push(*scale as u8);
        }
        LogicalType::Date32 => out.push(LT_DATE32),
        LogicalType::Timestamp64 { unit, tz_id } => {
            out.push(LT_TIMESTAMP64);
            out.push(*unit as u8);
            out.extend_from_slice(&tz_id.to_le_bytes());
        }
        LogicalType::Utf8 => out.push(LT_UTF8),
        LogicalType::Binary => out.push(LT_BINARY),
        LogicalType::Dict {
            key_bits,
            value_type,
        } => {
            out.push(LT_DICT);
            out.push(*key_bits);
            encode_logical_type(value_type, out, depth + 1)?;
        }
        LogicalType::Variant => out.push(LT_VARIANT),
        LogicalType::Struct(fields) => {
            let n = u16::try_from(fields.len())
                .map_err(|_| DbError::InvalidArgument("Struct type field count overflow"))?;
            out.push(LT_STRUCT);
            out.extend_from_slice(&n.to_le_bytes());
            for (name, child) in fields.iter() {
                push_bytes_u16(
                    out,
                    name.as_bytes(),
                    DbError::InvalidArgument("Struct type field name too long"),
                )?;
                encode_logical_type(child, out, depth + 1)?;
            }
        }
        LogicalType::List(elem) => {
            out.push(LT_LIST);
            encode_logical_type(elem, out, depth + 1)?;
        }
    }
    Ok(())
}

pub(crate) fn decode_logical_type(
    c: &mut LeCursor<'_>,
    depth: usize,
) -> Result<LogicalType, DbError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(DbError::CorruptManifest(
            "LogicalType nesting depth exceeded",
        ));
    }
    match c.u8("logical type tag")? {
        LT_NULL => Ok(LogicalType::Null),
        LT_BOOL => Ok(LogicalType::Bool),
        LT_I32 => Ok(LogicalType::Int32),
        LT_I64 => Ok(LogicalType::Int64),
        LT_U64 => Ok(LogicalType::UInt64),
        LT_F64 => Ok(LogicalType::Float64),
        LT_DECIMAL => Ok(LogicalType::Decimal {
            precision: c.u8("decimal precision")?,
            scale: c.i8("decimal scale")?,
        }),
        LT_DATE32 => Ok(LogicalType::Date32),
        LT_TIMESTAMP64 => Ok(LogicalType::Timestamp64 {
            unit: decode_time_unit(c.u8("timestamp unit")?)?,
            tz_id: c.u16("timestamp tz_id")?,
        }),
        LT_UTF8 => Ok(LogicalType::Utf8),
        LT_BINARY => Ok(LogicalType::Binary),
        LT_DICT => {
            let key_bits = c.u8("dict key_bits")?;
            let value_type = Box::new(decode_logical_type(c, depth + 1)?);
            Ok(LogicalType::Dict {
                key_bits,
                value_type,
            })
        }
        LT_VARIANT => Ok(LogicalType::Variant),
        LT_STRUCT => {
            let n = usize::from(c.u16("struct field count")?);
            let mut fields = Vec::new();
            try_reserve_exact_checked(&mut fields, n)?;
            for _ in 0..n {
                let name = c.str_u16("struct field name")?.into_boxed_str();
                let child = decode_logical_type(c, depth + 1)?;
                fields.push((name, child));
            }
            Ok(LogicalType::Struct(Arc::from(fields)))
        }
        LT_LIST => Ok(LogicalType::List(Box::new(decode_logical_type(
            c,
            depth + 1,
        )?))),
        _ => Err(DbError::CorruptManifest("unknown LogicalType tag")),
    }
}

/// Encodes a [`TableDef`] into `out`.
pub(crate) fn encode_table_def(def: &TableDef, out: &mut Vec<u8>) -> Result<(), DbError> {
    def.validate()?;
    out.extend_from_slice(&def.table_id.to_le_bytes());
    push_bytes_u16(
        out,
        def.name.as_bytes(),
        DbError::InvalidArgument("table name too long"),
    )?;
    let col_count = u16::try_from(def.columns.len())
        .map_err(|_| DbError::InvalidArgument("too many columns"))?;
    out.extend_from_slice(&col_count.to_le_bytes());
    for col in &def.columns {
        push_bytes_u16(
            out,
            col.name.as_bytes(),
            DbError::InvalidArgument("column name too long"),
        )?;
        encode_logical_type(&col.logical_type, out, 0)?;
        out.push(u8::from(col.nullable));
    }
    let pk_count = u16::try_from(def.pk_cols.len())
        .map_err(|_| DbError::InvalidArgument("too many pk columns"))?;
    out.extend_from_slice(&pk_count.to_le_bytes());
    for &idx in &def.pk_cols {
        let u = u16::try_from(idx).map_err(|_| DbError::InvalidArgument("pk index overflow"))?;
        out.extend_from_slice(&u.to_le_bytes());
    }
    Ok(())
}

/// Decodes and validates a [`TableDef`] from `c`.
pub(crate) fn decode_table_def(c: &mut LeCursor<'_>) -> Result<TableDef, DbError> {
    let table_id = c.u32("table_id")?;
    let name = c.str_u16("table name")?;
    let col_count = usize::from(c.u16("column count")?);
    if col_count == 0 || col_count > MAX_TABLE_COLUMNS {
        return Err(DbError::CorruptManifest("invalid table column count"));
    }
    let mut columns = Vec::new();
    try_reserve_exact_checked(&mut columns, col_count)?;
    for _ in 0..col_count {
        let cname = c.str_u16("column name")?;
        let logical_type = decode_logical_type(c, 0)?;
        let nullable = match c.u8("column nullable")? {
            0 => false,
            1 => true,
            _ => return Err(DbError::CorruptManifest("invalid column nullable flag")),
        };
        columns.push(ColumnSpec {
            name: cname,
            logical_type,
            nullable,
        });
    }
    let pk_count = usize::from(c.u16("pk_cols count")?);
    if pk_count == 0 || pk_count > col_count {
        return Err(DbError::CorruptManifest("invalid table pk_cols count"));
    }
    let mut pk_cols = Vec::new();
    try_reserve_exact_checked(&mut pk_cols, pk_count)?;
    for _ in 0..pk_count {
        pk_cols.push(usize::from(c.u16("pk_col index")?));
    }
    let def = TableDef {
        table_id,
        name,
        columns,
        pk_cols,
    };
    def.validate()
        .map_err(|_| DbError::CorruptManifest("invalid decoded TableDef"))?;
    Ok(def)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn advisory_lock_and_superblock_roundtrip_and_tamper() {
        let lock = AdvisoryLockFrame {
            lock_mode: LOCK_MODE_EXCLUSIVE_WRITER,
            db_uuid: derive_db_uuid(42),
            holder_nonce: 0xDEAD_BEEF_CAFE_BABE,
            opened_generation: 7,
            logical_epoch: 1234,
        };
        let mut raw = lock.encode();
        assert_eq!(AdvisoryLockFrame::decode(&raw).unwrap(), lock);
        raw[20] ^= 0x01;
        assert!(matches!(
            AdvisoryLockFrame::decode(&raw),
            Err(DbError::ChecksumMismatch(_))
        ));

        // Roundtrip AdvisoryLockFrame directly through StoreLock + StoreVfs.
        let vfs = crate::ops::store::test_vfs::MemStoreVfs::new();
        let handle = crate::host::StoreVfs::try_lock_exclusive(&vfs, "LOCK").unwrap();
        lock.write_and_sync(handle.as_ref()).unwrap();
        assert_eq!(AdvisoryLockFrame::read_from(handle.as_ref()).unwrap(), lock);
        // Contended lock fails with WouldBlock.
        assert_eq!(
            crate::host::StoreVfs::try_lock_exclusive(&vfs, "LOCK").err(),
            Some(crate::host::IoError::WouldBlock)
        );
        drop(handle);

        let sb = SuperblockSlot {
            slot_index: 1,
            state_flags: SUPERBLOCK_FLAG_CLEAN_SHUTDOWN | SUPERBLOCK_FLAG_STRICT_DURABILITY,
            page_size_exp: 14,
            wal_block_exp: 15,
            generation: 9,
            db_uuid: derive_db_uuid(99),
            checkpoint_commit_seq: 55,
            next_tx_id: 56,
            next_file_id: 100,
            active_manifest_id: 12,
            active_manifest_valid_len: 4096,
            active_manifest_crc32c_masked: compute_masked_crc(b"manifest"),
            min_live_wal_id: 3,
            index_file_id: 2,
            index_allocated_pages: 64,
            root_pages: [1, 2, 0, 3, 4],
            root_crcs: [10, 20, 0, 30, 40],
            logical_clock_watermark: 999,
            live_rows: 1024,
        };
        let mut sraw = sb.encode();
        assert_eq!(SuperblockSlot::decode(&sraw, 1).unwrap(), sb);
        // Misdirected slot read detected.
        assert!(matches!(
            SuperblockSlot::decode(&sraw, 0),
            Err(DbError::CorruptSuperblock(_))
        ));
        // Non-zero reserved byte with recomputed CRC rejected.
        sraw[0x0C0 + 5] = 0xAA;
        let new_crc = compute_masked_crc(&sraw[..0xFFC]);
        sraw[0xFFC..0x1000].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            SuperblockSlot::decode(&sraw, 1),
            Err(DbError::CorruptSuperblock(_))
        ));
    }

    #[test]
    fn byte_comparable_key_ordering_ints_floats_strings_composite_mvcc() {
        // Signed 64-bit integers.
        let ints = [i64::MIN, -1_000_000, -1, 0, 1, 1_000_000, i64::MAX];
        let enc_ints: Vec<Vec<u8>> = ints
            .iter()
            .map(|&v| {
                let mut out = Vec::new();
                encode_pk_key(1, &[ScalarValue::Int64(v)], &mut out).unwrap();
                out
            })
            .collect();
        for w in enc_ints.windows(2) {
            assert!(w[0] < w[1]);
        }
        // Roundtrip decode.
        for (&v, enc) in ints.iter().zip(&enc_ints) {
            let (tid, vals) = decode_pk_key(enc, &[LogicalType::Int64]).unwrap();
            assert_eq!(tid, 1);
            assert_eq!(vals, vec![ScalarValue::Int64(v)]);
        }

        // Null sorts before all non-nulls.
        let mut null_k = Vec::new();
        encode_pk_key(1, &[ScalarValue::Null], &mut null_k).unwrap();
        assert!(null_k < enc_ints[0]);

        // IEEE-754 floats: -inf < -1.0 < -min_sub < -0.0 == +0.0 < +min_sub < +1.0 < +inf < NaN.
        let floats = [
            f64::NEG_INFINITY,
            -1e100,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            1e100,
            f64::INFINITY,
            f64::NAN,
        ];
        let enc_floats: Vec<Vec<u8>> = floats
            .iter()
            .map(|&f| {
                let mut out = Vec::new();
                encode_pk_key(2, &[ScalarValue::Float64(f)], &mut out).unwrap();
                out
            })
            .collect();
        for w in enc_floats.windows(2) {
            assert!(w[0] < w[1]);
        }
        let mut neg_zero = Vec::new();
        encode_pk_key(2, &[ScalarValue::Float64(-0.0)], &mut neg_zero).unwrap();
        assert_eq!(neg_zero, enc_floats[5]);
        let mut sig_nan = Vec::new();
        encode_pk_key(
            2,
            &[ScalarValue::Float64(f64::from_bits(0xFFF8_0000_0000_1234))],
            &mut sig_nan,
        )
        .unwrap();
        assert_eq!(sig_nan, *enc_floats.last().unwrap());

        // Escaped strings & composite PKs with embedded 0x00 bytes.
        let pairs: &[(&str, &str)] = &[
            ("", "z"),
            ("\0", "a"),
            ("a", "z"),
            ("a\0", "a"),
            ("a\0\0", "a"),
            ("a\0\x7f", "a"),
            ("a\x01", "a"),
            ("ab", "a"),
        ];
        let enc_pairs: Vec<Vec<u8>> = pairs
            .iter()
            .map(|&(a, b)| {
                let mut out = Vec::new();
                encode_pk_key(
                    3,
                    &[ScalarValue::Utf8(a.into()), ScalarValue::Utf8(b.into())],
                    &mut out,
                )
                .unwrap();
                out
            })
            .collect();
        for w in enc_pairs.windows(2) {
            assert!(w[0] < w[1]);
        }
        for (&(a, b), enc) in pairs.iter().zip(&enc_pairs) {
            let (tid, vals) = decode_pk_key(enc, &[LogicalType::Utf8, LogicalType::Utf8]).unwrap();
            assert_eq!(tid, 3);
            assert_eq!(
                vals,
                vec![ScalarValue::Utf8(a.into()), ScalarValue::Utf8(b.into())]
            );
        }

        // MVCC descending commit_seq suffix.
        let mut k10 = Vec::new();
        let mut k20 = Vec::new();
        encode_mvcc_key(&enc_ints[3], 10, &mut k10);
        encode_mvcc_key(&enc_ints[3], 20, &mut k20);
        assert!(k20 < k10);
        assert_eq!(split_mvcc_key(&k20).unwrap(), (enc_ints[3].as_slice(), 20));
        assert_eq!(split_mvcc_key(&k10).unwrap(), (enc_ints[3].as_slice(), 10));
    }

    #[test]
    fn row_payload_and_leaf_value_roundtrip() {
        let cols = vec![
            ColumnSpec {
                name: "id".into(),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: "name".into(),
                logical_type: LogicalType::Utf8,
                nullable: true,
            },
            ColumnSpec {
                name: "score".into(),
                logical_type: LogicalType::Float64,
                nullable: true,
            },
            ColumnSpec {
                name: "meta".into(),
                logical_type: LogicalType::List(Box::new(LogicalType::Int32)),
                nullable: true,
            },
        ];
        let row = vec![
            ScalarValue::Int64(42),
            ScalarValue::Utf8("alice".into()),
            ScalarValue::Float64(98.5),
            ScalarValue::List(vec![ScalarValue::Int32(1), ScalarValue::Null]),
        ];
        let mut buf = Vec::new();
        encode_row_payload(&row, &mut buf).unwrap();
        assert_eq!(decode_row_payload(&buf, &cols).unwrap(), row);

        let sty_leaf = LeafValue {
            locator: RowLocator {
                op_kind: ROW_OP_PUT,
                storage_tier: STORAGE_TIER_STY_SEG,
                row_ordinal: 17,
                segment_id: 5,
            },
            vlog_ptr: None,
        };
        let mut lb = Vec::new();
        sty_leaf.encode(&mut lb).unwrap();
        assert_eq!(lb.len(), 16);
        assert_eq!(LeafValue::decode(&lb).unwrap(), sty_leaf);

        let vlog_leaf = LeafValue {
            locator: RowLocator {
                op_kind: ROW_OP_PUT,
                storage_tier: STORAGE_TIER_VLOG_INLINE,
                row_ordinal: 0,
                segment_id: 9,
            },
            vlog_ptr: Some(VLogPtr {
                vlog_file_id: 9,
                frame_offset: 64,
                stored_val_len: 2048,
                expected_payload_crc32c_masked: compute_masked_crc(b"payload"),
            }),
        };
        lb.clear();
        vlog_leaf.encode(&mut lb).unwrap();
        assert_eq!(lb.len(), 40);
        assert_eq!(LeafValue::decode(&lb).unwrap(), vlog_leaf);
    }
}
