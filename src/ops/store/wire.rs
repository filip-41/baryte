//! On-disk wire framing, CRC32C masking, `LOCK` and `CURRENT` superblock codecs, order-preserving
//! `ByteComparable` key encoding, row payload encoding, and `RowLocator`/`LeafValue` records.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::formats::sty::wire::{check_decompression_budget, time_unit_from_u8};
use crate::host::{SplitMix64, StoreLock};
pub(crate) use crate::io::checksum::compute_masked_crc;
use crate::io::compress::{BlockDecompressor, Codec, CompressError, compress_block};
use crate::model::columnar::{LogicalType, ScalarValue};

use super::vlog::{VLOG_PTR_LEN, VLogPtr};
use super::{
    ColumnSpec, CommitSeq, DbError, IndexDef, IndexKind, PageId, SegmentId, TableDef, TableId,
    TxId, ensure, validate_row_against_cols,
};

const LOCK_MAGIC: [u8; 8] = *b"DBSTYLK1";
const LOCK_FORMAT_VERSION: u32 = 1;
const LOCK_MODE_EXCLUSIVE_WRITER: u32 = 1;
const LOCK_FRAME_LEN: usize = 64;

pub(crate) const SUPERBLOCK_MAGIC: [u8; 8] = *b"DBSTYSB1";
const SUPERBLOCK_FORMAT_VERSION: u32 = 1;
pub(crate) const SUPERBLOCK_SLOT_LEN: usize = 4096;
pub(crate) const SUPERBLOCK_FILE_LEN: usize = 8192;
const SUPERBLOCK_RESERVED_LEN: usize = 3900;
pub(crate) const SUPERBLOCK_FLAG_CLEAN_SHUTDOWN: u8 = 1 << 0;
pub(crate) const SUPERBLOCK_FLAG_STRICT_DURABILITY: u8 = 1 << 1;
const SUPERBLOCK_KNOWN_FLAGS: u8 =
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
const ROW_LOCATOR_LEN: usize = 16;

pub(crate) const MAX_TABLE_COLUMNS: usize = 4_096;
const MAX_NESTING_DEPTH: usize = 64;
const MAX_WIRE_COLLECTION_LEN: usize = 1_048_576;

const KEY_TAG_NULL: u8 = 0x00;
const KEY_TAG_NON_NULL: u8 = 0x01;
const KEY_BYTES_ESC: u8 = 0x00;
const KEY_BYTES_ESC_LITERAL: u8 = 0xFF;
const KEY_BYTES_ESC_TERM: u8 = 0x01;

pub(crate) fn verify_masked_crc(
    data: &[u8],
    expected: u32,
    ctx: &'static str,
) -> Result<(), DbError> {
    crate::io::checksum::verify_masked_crc(data, expected)
        .then_some(())
        .ok_or(DbError::ChecksumMismatch(ctx))
}

#[must_use]
pub(crate) fn derive_db_uuid(seed: u64) -> [u8; 16] {
    let mut rng = SplitMix64::new(seed ^ 0x4442_5354_5956_3130);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&rng.next_word().to_le_bytes());
    out[8..16].copy_from_slice(&rng.next_word().to_le_bytes());
    out
}

pub(crate) fn try_reserve_checked<T>(vec: &mut Vec<T>, additional: usize) -> Result<(), DbError> {
    vec.try_reserve(additional)
        .map_err(|_| DbError::OutOfMemory)
}

pub(crate) fn try_reserve_exact_checked<T>(
    vec: &mut Vec<T>,
    additional: usize,
) -> Result<(), DbError> {
    vec.try_reserve_exact(additional)
        .map_err(|_| DbError::OutOfMemory)
}

pub(crate) fn copy_vec(raw: &[u8]) -> Result<Vec<u8>, DbError> {
    let mut out = Vec::new();
    try_reserve_exact_checked(&mut out, raw.len())?;
    out.extend_from_slice(raw);
    Ok(out)
}

pub(crate) fn vec_zeroed(n: usize) -> Result<Vec<u8>, DbError> {
    let mut out = Vec::new();
    try_reserve_exact_checked(&mut out, n)?;
    out.resize(n, 0);
    Ok(out)
}

#[inline]
pub(crate) fn key_prefix_u32(k: &[u8]) -> Option<u32> {
    k.as_chunks::<4>()
        .0
        .first()
        .copied()
        .map(u32::from_be_bytes)
}

pub(crate) fn wire_usize(val: u64, err: DbError) -> Result<usize, DbError> {
    usize::try_from(val).map_err(|_| err)
}

pub(crate) fn push_len_bytes(
    out: &mut Vec<u8>,
    bytes: &[u8],
    wide: bool,
    err: DbError,
) -> Result<(), DbError> {
    let n = bytes.len();
    try_reserve_checked(
        out,
        n.checked_add(if wide { 4 } else { 2 })
            .ok_or(DbError::OutOfMemory)?,
    )?;
    if wide {
        push_le!(out, u32::try_from(n).map_err(|_| err)?);
    } else {
        push_le!(out, u16::try_from(n).map_err(|_| err)?);
    }
    out.extend_from_slice(bytes);
    Ok(())
}

pub(crate) fn try_compress_lz4(src: &[u8], overhead: usize) -> Result<Option<Vec<u8>>, DbError> {
    if src.len() < 32 {
        return Ok(None);
    }
    let mut tmp = Vec::new();
    match compress_block(Codec::Lz4Raw, src, &mut tmp) {
        Ok(()) if tmp.len().saturating_add(overhead) < src.len() => Ok(Some(tmp)),
        Ok(()) => Ok(None),
        Err(CompressError::OutOfMemory) => Err(DbError::OutOfMemory),
        Err(_) => Ok(None),
    }
}

pub(crate) fn decompress_lz4_checked(
    decomp: &mut BlockDecompressor,
    comp: &[u8],
    uncomp_len: usize,
    max_bytes: usize,
    err: fn(&'static str) -> DbError,
    ctx: &'static str,
) -> Result<Vec<u8>, DbError> {
    ensure!(uncomp_len <= max_bytes, DbError::OutOfMemory);
    check_decompression_budget(comp.len(), uncomp_len, max_bytes, ctx).map_err(|_| err(ctx))?;
    let mut out = Vec::new();
    decomp
        .decompress_block(Codec::Lz4Raw, comp, uncomp_len, &mut out, max_bytes)
        .map_err(|e| {
            if matches!(e, CompressError::OutOfMemory) {
                DbError::OutOfMemory
            } else {
                err(ctx)
            }
        })?;
    Ok(out)
}

macro_rules! push_le {
    ($out:expr, $($val:expr),+ $(,)?) => {{
        $($out.extend_from_slice(&($val).to_le_bytes());)+
    }};
}
pub(crate) use push_le;

#[derive(Debug, Clone, Copy)]
pub(crate) struct LeCursor<'a>(&'a [u8], fn(&'static str) -> DbError);

macro_rules! le_prim {
    ($($name:ident => $ty:ty : $n:expr),+ $(,)?) => {
        $(#[inline] pub(crate) fn $name(&mut self, ctx: &'static str) -> Result<$ty, DbError> {
            Ok(<$ty>::from_le_bytes(self.array::<$n>(ctx)?))
        })+
    };
}

impl<'a> LeCursor<'a> {
    pub(crate) const fn new(buf: &'a [u8], err: fn(&'static str) -> DbError) -> Self {
        Self(buf, err)
    }
    pub(crate) const fn remaining(&self) -> usize {
        self.0.len()
    }
    pub(crate) const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(crate) fn bytes(&mut self, len: usize, ctx: &'static str) -> Result<&'a [u8], DbError> {
        let (h, t) = self.0.split_at_checked(len).ok_or_else(|| (self.1)(ctx))?;
        self.0 = t;
        Ok(h)
    }
    pub(crate) fn array<const N: usize>(&mut self, ctx: &'static str) -> Result<[u8; N], DbError> {
        Ok(self.bytes(N, ctx)?.as_chunks::<N>().0[0])
    }
    pub(crate) fn u8(&mut self, ctx: &'static str) -> Result<u8, DbError> {
        Ok(self.array::<1>(ctx)?[0])
    }
    le_prim!(u16 => u16: 2, u32 => u32: 4, u64 => u64: 8, i8 => i8: 1, i32 => i32: 4, i64 => i64: 8, i128 => i128: 16, f64 => f64: 8);
    pub(crate) fn check_zeros(&mut self, len: usize, ctx: &'static str) -> Result<(), DbError> {
        ensure!(self.bytes(len, ctx)?.iter().all(|&b| b == 0), (self.1)(ctx));
        Ok(())
    }
    fn len_bytes(&mut self, wide: bool, ctx: &'static str) -> Result<&'a [u8], DbError> {
        let n = if wide {
            wire_usize(u64::from(self.u32(ctx)?), DbError::OutOfMemory)?
        } else {
            usize::from(self.u16(ctx)?)
        };
        self.bytes(n, ctx)
    }
    fn str_len(&mut self, wide: bool, ctx: &'static str) -> Result<String, DbError> {
        let s = core::str::from_utf8(self.len_bytes(wide, ctx)?).map_err(|_| (self.1)(ctx))?;
        let mut out = String::new();
        out.try_reserve_exact(s.len())
            .map_err(|_| DbError::OutOfMemory)?;
        out.push_str(s);
        Ok(out)
    }
    pub(crate) fn str_u16(&mut self, ctx: &'static str) -> Result<String, DbError> {
        self.str_len(false, ctx)
    }
    pub(crate) fn vec_u16(&mut self, ctx: &'static str) -> Result<Vec<u8>, DbError> {
        copy_vec(self.len_bytes(false, ctx)?)
    }
    pub(crate) fn vec_u32(&mut self, ctx: &'static str) -> Result<Vec<u8>, DbError> {
        copy_vec(self.len_bytes(true, ctx)?)
    }
}

pub(crate) fn write_lock_frame_opt_sync(
    lock: &dyn StoreLock,
    db_uuid: [u8; 16],
    holder_nonce: u64,
    opened_generation: u64,
    logical_epoch: u64,
    sync: bool,
) -> Result<(), DbError> {
    let mut v = Vec::with_capacity(LOCK_FRAME_LEN);
    v.extend_from_slice(&LOCK_MAGIC);
    push_le!(v, LOCK_FORMAT_VERSION, LOCK_MODE_EXCLUSIVE_WRITER);
    v.extend_from_slice(&db_uuid);
    push_le!(v, holder_nonce, opened_generation, logical_epoch, 0u32);
    push_le!(v, compute_masked_crc(&v));
    lock.write_all_at(0, &v)?;
    if sync {
        lock.sync_data()?;
    }
    Ok(())
}

pub(crate) fn write_lock_frame(
    lock: &dyn StoreLock,
    db_uuid: [u8; 16],
    holder_nonce: u64,
    opened_generation: u64,
    logical_epoch: u64,
) -> Result<(), DbError> {
    write_lock_frame_opt_sync(
        lock,
        db_uuid,
        holder_nonce,
        opened_generation,
        logical_epoch,
        true,
    )
}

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
    #[inline]
    #[must_use]
    pub(crate) const fn next_slot_index(&self) -> u8 {
        self.slot_index ^ 1
    }

    #[must_use]
    pub(crate) fn encode(&self) -> [u8; SUPERBLOCK_SLOT_LEN] {
        let mut v = Vec::with_capacity(SUPERBLOCK_SLOT_LEN);
        v.extend_from_slice(&SUPERBLOCK_MAGIC);
        push_le!(v, SUPERBLOCK_FORMAT_VERSION);
        v.extend_from_slice(&[
            self.slot_index,
            self.state_flags,
            self.page_size_exp,
            self.wal_block_exp,
        ]);
        push_le!(v, self.generation);
        v.extend_from_slice(&self.db_uuid);
        push_le!(
            v,
            self.checkpoint_commit_seq,
            self.next_tx_id,
            self.next_file_id,
            self.active_manifest_id,
            self.active_manifest_valid_len,
            self.active_manifest_crc32c_masked,
            0u32,
            self.min_live_wal_id,
            self.index_file_id,
            self.index_allocated_pages
        );
        self.root_pages.iter().for_each(|&p| push_le!(v, p));
        self.root_crcs.iter().for_each(|&c| push_le!(v, c));
        push_le!(v, 0u32, self.logical_clock_watermark, self.live_rows);
        v.resize(0xFFC, 0);
        push_le!(v, compute_masked_crc(&v));
        v.as_chunks::<SUPERBLOCK_SLOT_LEN>().0[0]
    }

    pub(crate) fn decode(buf: &[u8], expected_slot: u8) -> Result<Self, DbError> {
        ensure!(
            buf.len() == SUPERBLOCK_SLOT_LEN,
            DbError::CorruptSuperblock("slot len")
        );
        verify_masked_crc(
            &buf[..0xFFC],
            u32::from_le_bytes(buf[0xFFC..0x1000].as_chunks::<4>().0[0]),
            "CURRENT",
        )?;
        let mut c = LeCursor::new(buf, DbError::CorruptSuperblock);
        let ok = c.array::<8>("m")? == SUPERBLOCK_MAGIC && c.u32("v")? == SUPERBLOCK_FORMAT_VERSION;
        let [slot_index, state_flags, page_size_exp, wal_block_exp] = c.array::<4>("meta")?;
        let generation = c.u64("gen")?;
        ensure!(
            ok && slot_index == expected_slot
                && slot_index <= 1
                && (state_flags & !SUPERBLOCK_KNOWN_FLAGS) == 0
                && (MIN_PAGE_SIZE_EXP..=MAX_PAGE_SIZE_EXP).contains(&page_size_exp)
                && wal_block_exp == DEFAULT_WAL_BLOCK_EXP
                && generation > 0,
            DbError::CorruptSuperblock("superblock hdr")
        );
        let db_uuid = c.array::<16>("id")?;
        let checkpoint_commit_seq = c.u64("c")?;
        let next_tx_id = c.u64("t")?;
        let next_file_id = c.u64("f")?;
        let active_manifest_id = c.u64("m")?;
        let active_manifest_valid_len = c.u64("l")?;
        let active_manifest_crc32c_masked = c.u32("mc")?;
        c.check_zeros(4, "p0")?;
        let min_live_wal_id = c.u64("w")?;
        ensure!(
            min_live_wal_id > 0,
            DbError::CorruptSuperblock("min_live_wal_id")
        );
        let index_file_id = c.u64("i")?;
        let index_allocated_pages = c.u64("a")?;
        let mut root_pages = [0u64; 5];
        for s in &mut root_pages {
            *s = c.u64("rp")?;
        }
        let mut root_crcs = [0u32; 5];
        for s in &mut root_crcs {
            *s = c.u32("rc")?;
        }
        c.check_zeros(4, "p1")?;
        let (logical_clock_watermark, live_rows) = (c.u64("clk")?, c.u64("lr")?);
        c.check_zeros(SUPERBLOCK_RESERVED_LEN, "rz")?;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LeafValue {
    pub op_kind: u8,
    pub storage_tier: u8,
    pub row_ordinal: u32,
    pub segment_id: SegmentId,
    pub vlog_ptr: Option<VLogPtr>,
}

impl LeafValue {
    pub(crate) fn encode_sty(seg: SegmentId, ord: u32) -> Result<Vec<u8>, DbError> {
        Self::pack(ROW_OP_PUT, STORAGE_TIER_STY_SEG, ord, seg, None)
    }
    pub(crate) fn encode_vlog(p: VLogPtr) -> Result<Vec<u8>, DbError> {
        Self::pack(
            ROW_OP_PUT,
            STORAGE_TIER_VLOG_INLINE,
            0,
            p.vlog_file_id,
            Some(p),
        )
    }
    pub(crate) fn encode_tomb() -> Result<Vec<u8>, DbError> {
        Self::pack(ROW_OP_DELETE, STORAGE_TIER_TOMBSTONE, 0, 0, None)
    }
    fn pack(
        op: u8,
        tier: u8,
        ord: u32,
        seg: SegmentId,
        vlog: Option<VLogPtr>,
    ) -> Result<Vec<u8>, DbError> {
        let mut out = Vec::new();
        try_reserve_exact_checked(
            &mut out,
            ROW_LOCATOR_LEN + if vlog.is_some() { VLOG_PTR_LEN } else { 0 },
        )?;
        out.extend_from_slice(&[op, tier, 0, 0]);
        push_le!(out, ord, seg);
        if let Some(p) = vlog {
            out.extend_from_slice(&p.encode());
        }
        Ok(out)
    }
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, DbError> {
        ensure!(
            bytes.len() >= ROW_LOCATOR_LEN,
            DbError::CorruptIndex("LeafValue")
        );
        let mut c = LeCursor::new(bytes, DbError::CorruptIndex);
        let (op_kind, storage_tier) = (c.u8("op")?, c.u8("tier")?);
        ensure!(
            matches!(op_kind, ROW_OP_PUT | ROW_OP_DELETE)
                && storage_tier <= STORAGE_TIER_VLOG_INLINE,
            DbError::CorruptIndex("LeafValue tags")
        );
        c.check_zeros(2, "pad")?;
        let (row_ordinal, segment_id) = (c.u32("ord")?, c.u64("seg")?);
        let vlog_ptr = match (storage_tier, c.remaining()) {
            (STORAGE_TIER_TOMBSTONE | STORAGE_TIER_STY_SEG, 0) => None,
            (STORAGE_TIER_VLOG_INLINE, VLOG_PTR_LEN) => {
                Some(VLogPtr::decode(c.bytes(VLOG_PTR_LEN, "vp")?)?)
            }
            _ => return Err(DbError::CorruptIndex("LeafValue len/tier")),
        };
        Ok(Self {
            op_kind,
            storage_tier,
            row_ordinal,
            segment_id,
            vlog_ptr,
        })
    }
}

#[inline]
fn encode_f64_ordered(v: f64) -> [u8; 8] {
    let bits = if v.is_nan() {
        0x7FF8_0000_0000_0000
    } else if v == 0.0 {
        0
    } else {
        v.to_bits()
    };
    (if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1u64 << 63)
    })
    .to_be_bytes()
}

fn encode_escaped_bytes(src: &[u8], out: &mut Vec<u8>) -> Result<(), DbError> {
    let extra = src.iter().filter(|&&b| b == KEY_BYTES_ESC).count();
    try_reserve_checked(
        out,
        src.len()
            .checked_add(extra + 3)
            .ok_or(DbError::OutOfMemory)?,
    )?;
    out.push(KEY_TAG_NON_NULL);
    if extra == 0 {
        out.extend_from_slice(src);
    } else {
        for &b in src {
            if b == KEY_BYTES_ESC {
                out.extend_from_slice(&[KEY_BYTES_ESC, KEY_BYTES_ESC_LITERAL]);
            } else {
                out.push(b);
            }
        }
    }
    out.extend_from_slice(&[KEY_BYTES_ESC, KEY_BYTES_ESC_TERM]);
    Ok(())
}

#[inline]
fn push_checked(out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), DbError> {
    try_reserve_checked(out, bytes.len())?;
    out.extend_from_slice(bytes);
    Ok(())
}

#[inline]
fn push_tagged(out: &mut Vec<u8>, tag: u8, payload: &[u8]) -> Result<(), DbError> {
    try_reserve_checked(
        out,
        payload.len().checked_add(1).ok_or(DbError::OutOfMemory)?,
    )?;
    out.push(tag);
    out.extend_from_slice(payload);
    Ok(())
}

pub(crate) fn encode_pk_scalar(val: &ScalarValue, out: &mut Vec<u8>) -> Result<(), DbError> {
    match val {
        ScalarValue::Null | ScalarValue::Absent => push_checked(out, &[KEY_TAG_NULL]),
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
        ScalarValue::Utf8(s) => encode_escaped_bytes(s.as_bytes(), out),
        ScalarValue::Binary(b) => encode_escaped_bytes(b, out),
        _ => Err(DbError::InvalidArgument("unsupported scalar type in PK")),
    }
}

fn pk_scalar_encoded_len(val: &ScalarValue) -> Option<usize> {
    Some(match val {
        ScalarValue::Null | ScalarValue::Absent => 1,
        ScalarValue::Bool(_) => 2,
        ScalarValue::Int32(_) | ScalarValue::Date32(_) => 5,
        ScalarValue::Int64(_)
        | ScalarValue::UInt64(_)
        | ScalarValue::Float64(_)
        | ScalarValue::Timestamp64 { .. } => 9,
        ScalarValue::Int128(_) | ScalarValue::Decimal128 { .. } => 17,
        ScalarValue::Utf8(s) => {
            let b = s.as_bytes();
            b.len() + 3 + b.iter().filter(|&&x| x == KEY_BYTES_ESC).count()
        }
        ScalarValue::Binary(b) => b.len() + 3 + b.iter().filter(|&&x| x == KEY_BYTES_ESC).count(),
        _ => return None,
    })
}

pub(crate) fn encode_pk_key(
    table_id: TableId,
    pk_vals: &[ScalarValue],
    out: &mut Vec<u8>,
) -> Result<(), DbError> {
    ensure!(
        !pk_vals.is_empty(),
        DbError::InvalidArgument("PK cannot be empty")
    );
    let mut est = 4usize;
    for v in pk_vals {
        est = est.saturating_add(pk_scalar_encoded_len(v).unwrap_or(0));
    }
    try_reserve_exact_checked(out, est)?;
    out.extend_from_slice(&table_id.to_be_bytes());
    pk_vals.iter().try_for_each(|v| encode_pk_scalar(v, out))
}

pub(crate) fn encode_pk_key_from_row(
    table_id: TableId,
    pk_cols: &[usize],
    row: &[ScalarValue],
    out: &mut Vec<u8>,
) -> Result<(), DbError> {
    ensure!(
        !pk_cols.is_empty(),
        DbError::InvalidArgument("PK cannot be empty")
    );
    let mut est = 4usize;
    for &i in pk_cols {
        est = est.saturating_add(pk_scalar_encoded_len(&row[i]).unwrap_or(0));
    }
    try_reserve_exact_checked(out, est)?;
    out.extend_from_slice(&table_id.to_be_bytes());
    pk_cols
        .iter()
        .try_for_each(|&i| encode_pk_scalar(&row[i], out))
}

/// Encodes a primary key directly into a 64-byte stack buffer when it fits, avoiding heap allocation.
/// Returns `Ok(Some(len))` on fit, `Ok(None)` when caller must fall back to `encode_pk_key`.
#[inline]
pub(crate) fn encode_pk_key_inline(
    table_id: TableId,
    pk_vals: &[ScalarValue],
    buf: &mut [u8; 64],
) -> Result<Option<usize>, DbError> {
    ensure!(
        !pk_vals.is_empty(),
        DbError::InvalidArgument("PK cannot be empty")
    );
    buf[0..4].copy_from_slice(&table_id.to_be_bytes());
    let mut pos = 4usize;
    for val in pk_vals {
        match val {
            ScalarValue::Null | ScalarValue::Absent => {
                if pos + 1 > 64 {
                    return Ok(None);
                }
                buf[pos] = KEY_TAG_NULL;
                pos += 1;
            }
            ScalarValue::Bool(b) => {
                if pos + 2 > 64 {
                    return Ok(None);
                }
                buf[pos] = KEY_TAG_NON_NULL;
                buf[pos + 1] = u8::from(*b);
                pos += 2;
            }
            ScalarValue::Int32(v) | ScalarValue::Date32(v) => {
                if pos + 5 > 64 {
                    return Ok(None);
                }
                buf[pos] = KEY_TAG_NON_NULL;
                buf[pos + 1..pos + 5].copy_from_slice(&((*v as u32) ^ (1u32 << 31)).to_be_bytes());
                pos += 5;
            }
            ScalarValue::Int64(v) | ScalarValue::Timestamp64 { ticks: v, .. } => {
                if pos + 9 > 64 {
                    return Ok(None);
                }
                buf[pos] = KEY_TAG_NON_NULL;
                buf[pos + 1..pos + 9].copy_from_slice(&((*v as u64) ^ (1u64 << 63)).to_be_bytes());
                pos += 9;
            }
            ScalarValue::UInt64(v) => {
                if pos + 9 > 64 {
                    return Ok(None);
                }
                buf[pos] = KEY_TAG_NON_NULL;
                buf[pos + 1..pos + 9].copy_from_slice(&v.to_be_bytes());
                pos += 9;
            }
            ScalarValue::Float64(v) => {
                if pos + 9 > 64 {
                    return Ok(None);
                }
                buf[pos] = KEY_TAG_NON_NULL;
                buf[pos + 1..pos + 9].copy_from_slice(&encode_f64_ordered(*v));
                pos += 9;
            }
            ScalarValue::Int128(v) | ScalarValue::Decimal128 { value: v, .. } => {
                if pos + 17 > 64 {
                    return Ok(None);
                }
                buf[pos] = KEY_TAG_NON_NULL;
                buf[pos + 1..pos + 17]
                    .copy_from_slice(&((*v as u128) ^ (1u128 << 127)).to_be_bytes());
                pos += 17;
            }
            ScalarValue::Utf8(s) => {
                let b = s.as_bytes();
                let need = b.len() + 3;
                if pos + need > 64 || b.contains(&KEY_BYTES_ESC) {
                    return Ok(None);
                }
                buf[pos] = KEY_TAG_NON_NULL;
                buf[pos + 1..pos + 1 + b.len()].copy_from_slice(b);
                buf[pos + 1 + b.len()] = KEY_BYTES_ESC;
                buf[pos + 2 + b.len()] = KEY_BYTES_ESC_TERM;
                pos += need;
            }
            ScalarValue::Binary(b) => {
                let need = b.len() + 3;
                if pos + need > 64 || b.contains(&KEY_BYTES_ESC) {
                    return Ok(None);
                }
                buf[pos] = KEY_TAG_NON_NULL;
                buf[pos + 1..pos + 1 + b.len()].copy_from_slice(b);
                buf[pos + 1 + b.len()] = KEY_BYTES_ESC;
                buf[pos + 2 + b.len()] = KEY_BYTES_ESC_TERM;
                pos += need;
            }
            _ => return Err(DbError::InvalidArgument("unsupported scalar type in PK")),
        }
    }
    Ok(Some(pos))
}

pub(crate) fn encode_sec_user_key(
    def: &IndexDef,
    row: &[ScalarValue],
    pk_uk: &[u8],
) -> Result<Option<Vec<u8>>, DbError> {
    if def.kind == IndexKind::Search
        || (def.kind == IndexKind::Unique
            && def
                .cols
                .iter()
                .any(|&c| row.get(c).is_none_or(ScalarValue::is_null_or_absent)))
    {
        return Ok(None);
    }
    let mut out = Vec::new();
    push_checked(&mut out, &def.index_id.to_be_bytes())?;
    for &c in &def.cols {
        encode_pk_scalar(
            row.get(c).ok_or(DbError::InvalidArgument("col OOB"))?,
            &mut out,
        )?;
    }
    if def.kind == IndexKind::Secondary {
        push_checked(&mut out, pk_uk)?;
    }
    Ok(Some(out))
}

pub(crate) fn encode_sec_put_val(pk_uk: &[u8]) -> Result<Vec<u8>, DbError> {
    let mut out = Vec::new();
    push_tagged(&mut out, ROW_OP_PUT, pk_uk)?;
    Ok(out)
}
pub(crate) fn decode_sec_leaf(bytes: &[u8]) -> Result<Option<&[u8]>, DbError> {
    match bytes {
        [ROW_OP_DELETE] => Ok(None),
        [ROW_OP_PUT, pk @ ..] if !pk.is_empty() => Ok(Some(pk)),
        _ => Err(DbError::CorruptIndex("bad sec leaf")),
    }
}

pub(crate) fn mvcc_key(uk: &[u8], seq: CommitSeq) -> Result<Vec<u8>, DbError> {
    let mut out = Vec::new();
    try_reserve_exact_checked(
        &mut out,
        uk.len().checked_add(8).ok_or(DbError::OutOfMemory)?,
    )?;
    out.extend_from_slice(uk);
    out.extend_from_slice(&(!seq).to_be_bytes());
    Ok(out)
}

#[inline]
pub(crate) fn mvcc_key_inline<'a>(
    uk: &[u8],
    seq: CommitSeq,
    buf: &'a mut [u8; 72],
) -> Option<&'a [u8]> {
    let n = uk.len().checked_add(8)?;
    if n > buf.len() {
        return None;
    }
    buf[..uk.len()].copy_from_slice(uk);
    buf[uk.len()..n].copy_from_slice(&(!seq).to_be_bytes());
    Some(&buf[..n])
}

pub(crate) fn split_mvcc_key(mk: &[u8]) -> Result<(&[u8], CommitSeq), DbError> {
    let split = mk
        .len()
        .checked_sub(8)
        .ok_or(DbError::CorruptIndex("short MVCC key"))?;
    Ok((
        &mk[..split],
        !u64::from_be_bytes(mk[split..].as_chunks::<8>().0[0]),
    ))
}

fn encode_scalar_rec(val: &ScalarValue, out: &mut Vec<u8>, depth: usize) -> Result<(), DbError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(DbError::InvalidArgument("row nesting depth exceeded"));
    }
    let big = DbError::InvalidArgument("scalar exceeds wire limit");
    match val {
        ScalarValue::Null => push_checked(out, &[0]),
        ScalarValue::Absent => push_checked(out, &[1]),
        ScalarValue::Bool(b) => push_tagged(out, 2, &[u8::from(*b)]),
        ScalarValue::Int32(v) => push_tagged(out, 3, &v.to_le_bytes()),
        ScalarValue::Int64(v) => push_tagged(out, 4, &v.to_le_bytes()),
        ScalarValue::UInt64(v) => push_tagged(out, 5, &v.to_le_bytes()),
        ScalarValue::Int128(v) => push_tagged(out, 6, &v.to_le_bytes()),
        ScalarValue::Decimal128 {
            value,
            precision,
            scale,
        } => {
            push_tagged(out, 7, &value.to_le_bytes())?;
            push_checked(out, &[*precision, *scale as u8])
        }
        ScalarValue::Date32(v) => push_tagged(out, 8, &v.to_le_bytes()),
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            push_tagged(out, 9, &ticks.to_le_bytes())?;
            let [t0, t1] = tz_id.to_le_bytes();
            push_checked(out, &[t0, t1, *unit as u8])
        }
        ScalarValue::Float64(v) => push_tagged(out, 10, &v.to_bits().to_le_bytes()),
        ScalarValue::Utf8(s) => {
            push_checked(out, &[11])?;
            push_len_bytes(out, s.as_bytes(), true, big)
        }
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => {
            push_checked(
                out,
                &[if matches!(val, ScalarValue::Binary(_)) {
                    12
                } else {
                    13
                }],
            )?;
            push_len_bytes(out, b, true, big)
        }
        ScalarValue::Struct(fields) => {
            let n = u32::try_from(fields.len()).map_err(|_| big.clone())?;
            push_tagged(out, 14, &n.to_le_bytes())?;
            for (name, v) in fields {
                push_len_bytes(out, name.as_bytes(), false, big.clone())?;
                encode_scalar_rec(v, out, depth + 1)?;
            }
            Ok(())
        }
        ScalarValue::List(items) => {
            let n = u32::try_from(items.len()).map_err(|_| big)?;
            push_tagged(out, 15, &n.to_le_bytes())?;
            items
                .iter()
                .try_for_each(|it| encode_scalar_rec(it, out, depth + 1))
        }
    }
}

fn decode_vec_checked<T>(
    c: &mut LeCursor<'_>,
    n: usize,
    min_b: usize,
    ctx: &'static str,
    mut f: impl FnMut(&mut LeCursor<'_>) -> Result<T, DbError>,
) -> Result<Vec<T>, DbError> {
    ensure!(
        n <= MAX_WIRE_COLLECTION_LEN && n.saturating_mul(min_b) <= c.remaining(),
        (c.1)(ctx)
    );
    let mut out = Vec::new();
    try_reserve_exact_checked(&mut out, n)?;
    for _ in 0..n {
        out.push(f(c)?);
    }
    Ok(out)
}

fn decode_scalar_rec(c: &mut LeCursor<'_>, depth: usize) -> Result<ScalarValue, DbError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(DbError::CorruptWalInterior("row nesting depth exceeded"));
    }
    match c.u8("tag")? {
        0 => Ok(ScalarValue::Null),
        1 => Ok(ScalarValue::Absent),
        2 => match c.u8("bool")? {
            0 => Ok(ScalarValue::Bool(false)),
            1 => Ok(ScalarValue::Bool(true)),
            _ => Err(DbError::CorruptWalInterior("invalid bool byte")),
        },
        3 => Ok(ScalarValue::Int32(c.i32("i32")?)),
        4 => Ok(ScalarValue::Int64(c.i64("i64")?)),
        5 => Ok(ScalarValue::UInt64(c.u64("u64")?)),
        6 => Ok(ScalarValue::Int128(c.i128("i128")?)),
        7 => Ok(ScalarValue::Decimal128 {
            value: c.i128("dec")?,
            precision: c.u8("prec")?,
            scale: c.i8("scale")?,
        }),
        8 => Ok(ScalarValue::Date32(c.i32("d32")?)),
        9 => Ok(ScalarValue::Timestamp64 {
            ticks: c.i64("ts")?,
            tz_id: c.u16("tz")?,
            unit: time_unit_from_u8(c.u8("tu")?)
                .map_err(|_| DbError::CorruptWalInterior("invalid Timestamp64 time unit"))?,
        }),
        10 => Ok(ScalarValue::Float64(c.f64("f64")?)),
        11 => Ok(ScalarValue::Utf8(c.str_len(true, "utf8")?)),
        12 => Ok(ScalarValue::Binary(c.vec_u32("bin")?)),
        13 => Ok(ScalarValue::Variant(c.vec_u32("var")?)),
        14 => {
            let n = wire_usize(u64::from(c.u32("struct")?), DbError::OutOfMemory)?;
            Ok(ScalarValue::Struct(decode_vec_checked(
                c,
                n,
                3,
                "struct",
                |c| {
                    Ok((
                        c.str_u16("sf")?.into_boxed_str(),
                        decode_scalar_rec(c, depth + 1)?,
                    ))
                },
            )?))
        }
        15 => {
            let n = wire_usize(u64::from(c.u32("list")?), DbError::OutOfMemory)?;
            Ok(ScalarValue::List(decode_vec_checked(
                c,
                n,
                1,
                "list",
                |c| decode_scalar_rec(c, depth + 1),
            )?))
        }
        _ => Err(DbError::CorruptWalInterior("unknown row scalar tag")),
    }
}

fn scalar_encoded_len(val: &ScalarValue, depth: usize) -> Option<usize> {
    if depth > MAX_NESTING_DEPTH {
        return None;
    }
    Some(match val {
        ScalarValue::Null | ScalarValue::Absent => 1,
        ScalarValue::Bool(_) => 2,
        ScalarValue::Int32(_) | ScalarValue::Date32(_) => 5,
        ScalarValue::Int64(_) | ScalarValue::UInt64(_) | ScalarValue::Float64(_) => 9,
        ScalarValue::Timestamp64 { .. } => 12,
        ScalarValue::Int128(_) => 17,
        ScalarValue::Decimal128 { .. } => 19,
        ScalarValue::Utf8(s) => 5usize.checked_add(s.len())?,
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => 5usize.checked_add(b.len())?,
        ScalarValue::Struct(fields) => {
            let mut sum = 5usize;
            for (name, v) in fields {
                sum = sum
                    .checked_add(2)?
                    .checked_add(name.len())?
                    .checked_add(scalar_encoded_len(v, depth + 1)?)?;
            }
            sum
        }
        ScalarValue::List(items) => {
            let mut sum = 5usize;
            for it in items {
                sum = sum.checked_add(scalar_encoded_len(it, depth + 1)?)?;
            }
            sum
        }
    })
}

fn encode_scalar_prealloc(val: &ScalarValue, out: &mut Vec<u8>) -> Result<(), DbError> {
    let big = DbError::InvalidArgument("scalar exceeds wire limit");
    match val {
        ScalarValue::Null => out.push(0),
        ScalarValue::Absent => out.push(1),
        ScalarValue::Bool(b) => out.extend_from_slice(&[2, u8::from(*b)]),
        ScalarValue::Int32(v) => {
            out.push(3);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ScalarValue::Int64(v) => {
            out.push(4);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ScalarValue::UInt64(v) => {
            out.push(5);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ScalarValue::Int128(v) => {
            out.push(6);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ScalarValue::Decimal128 {
            value,
            precision,
            scale,
        } => {
            out.push(7);
            out.extend_from_slice(&value.to_le_bytes());
            out.extend_from_slice(&[*precision, *scale as u8]);
        }
        ScalarValue::Date32(v) => {
            out.push(8);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            out.push(9);
            out.extend_from_slice(&ticks.to_le_bytes());
            let [t0, t1] = tz_id.to_le_bytes();
            out.extend_from_slice(&[t0, t1, *unit as u8]);
        }
        ScalarValue::Float64(v) => {
            out.push(10);
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        ScalarValue::Utf8(s) => {
            let b = s.as_bytes();
            let n = u32::try_from(b.len()).map_err(|_| big)?;
            out.push(11);
            out.extend_from_slice(&n.to_le_bytes());
            out.extend_from_slice(b);
        }
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => {
            let n = u32::try_from(b.len()).map_err(|_| big)?;
            out.push(if matches!(val, ScalarValue::Binary(_)) {
                12
            } else {
                13
            });
            out.extend_from_slice(&n.to_le_bytes());
            out.extend_from_slice(b);
        }
        ScalarValue::Struct(fields) => {
            let n = u32::try_from(fields.len()).map_err(|_| big.clone())?;
            out.push(14);
            out.extend_from_slice(&n.to_le_bytes());
            for (name, v) in fields {
                let nl = u16::try_from(name.len()).map_err(|_| big.clone())?;
                out.extend_from_slice(&nl.to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                encode_scalar_prealloc(v, out)?;
            }
        }
        ScalarValue::List(items) => {
            let n = u32::try_from(items.len()).map_err(|_| big)?;
            out.push(15);
            out.extend_from_slice(&n.to_le_bytes());
            for it in items {
                encode_scalar_prealloc(it, out)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn encode_row_payload(vals: &[ScalarValue], out: &mut Vec<u8>) -> Result<(), DbError> {
    let n = u32::try_from(vals.len()).map_err(|_| DbError::InvalidArgument("row cols overflow"))?;
    let mut exact = Some(4usize);
    for v in vals {
        exact = exact
            .zip(scalar_encoded_len(v, 0))
            .and_then(|(a, b)| a.checked_add(b));
    }
    if let Some(len) = exact {
        try_reserve_exact_checked(out, len)?;
        out.extend_from_slice(&n.to_le_bytes());
        vals.iter().try_for_each(|v| encode_scalar_prealloc(v, out))
    } else {
        push_checked(out, &n.to_le_bytes())?;
        vals.iter().try_for_each(|v| encode_scalar_rec(v, out, 0))
    }
}

pub(crate) fn decode_row_payload(
    bytes: &[u8],
    cols: &[ColumnSpec],
) -> Result<Vec<ScalarValue>, DbError> {
    let mut c = LeCursor::new(bytes, DbError::CorruptWalInterior);
    let count = wire_usize(u64::from(c.u32("row cols")?), DbError::OutOfMemory)?;
    if count != cols.len() {
        return Err(DbError::SchemaMismatch(alloc::format!(
            "row cols {count} != {}",
            cols.len()
        )));
    }
    let vals = decode_vec_checked(&mut c, count, 1, "truncated row payload", |c| {
        decode_scalar_rec(c, 0)
    })?;
    if !c.is_empty() {
        return Err(DbError::CorruptWalInterior("trailing bytes in row payload"));
    }
    validate_row_against_cols(&vals, cols)?;
    Ok(vals)
}

const SIMPLE_LT: &[(u8, LogicalType)] = &[
    (0, LogicalType::Null),
    (1, LogicalType::Bool),
    (2, LogicalType::Int32),
    (3, LogicalType::Int64),
    (4, LogicalType::UInt64),
    (5, LogicalType::Float64),
    (7, LogicalType::Date32),
    (9, LogicalType::Utf8),
    (10, LogicalType::Binary),
    (12, LogicalType::Variant),
];

fn encode_logical_type(ty: &LogicalType, out: &mut Vec<u8>, depth: usize) -> Result<(), DbError> {
    ensure!(
        depth <= MAX_NESTING_DEPTH,
        DbError::InvalidArgument("LogicalType depth")
    );
    if let Some(&(tag, _)) = SIMPLE_LT.iter().find(|(_, t)| t == ty) {
        out.push(tag);
        return Ok(());
    }
    match ty {
        LogicalType::Decimal { precision, scale } => {
            out.extend_from_slice(&[6, *precision, *scale as u8])
        }
        LogicalType::Timestamp64 { unit, tz_id } => {
            out.extend_from_slice(&[8, *unit as u8]);
            push_le!(out, *tz_id);
        }
        LogicalType::Dict {
            key_bits,
            value_type,
        } => {
            out.extend_from_slice(&[11, *key_bits]);
            encode_logical_type(value_type, out, depth + 1)?;
        }
        LogicalType::Struct(fields) => {
            out.push(13);
            push_le!(
                out,
                u16::try_from(fields.len()).map_err(|_| DbError::InvalidArgument("Struct ovf"))?
            );
            for (name, child) in fields.iter() {
                push_len_bytes(
                    out,
                    name.as_bytes(),
                    false,
                    DbError::InvalidArgument("field len"),
                )?;
                encode_logical_type(child, out, depth + 1)?;
            }
        }
        LogicalType::List(elem) => {
            out.push(14);
            encode_logical_type(elem, out, depth + 1)?;
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn decode_logical_type(c: &mut LeCursor<'_>, depth: usize) -> Result<LogicalType, DbError> {
    ensure!(
        depth <= MAX_NESTING_DEPTH,
        DbError::CorruptManifest("LogicalType depth")
    );
    let tag = c.u8("lt")?;
    if let Some((_, t)) = SIMPLE_LT.iter().find(|(k, _)| *k == tag) {
        return Ok(t.clone());
    }
    match tag {
        6 => Ok(LogicalType::Decimal {
            precision: c.u8("p")?,
            scale: c.i8("s")?,
        }),
        8 => Ok(LogicalType::Timestamp64 {
            unit: time_unit_from_u8(c.u8("u")?).map_err(|_| DbError::CorruptManifest("ts unit"))?,
            tz_id: c.u16("tz")?,
        }),
        11 => Ok(LogicalType::Dict {
            key_bits: c.u8("kb")?,
            value_type: Box::new(decode_logical_type(c, depth + 1)?),
        }),
        13 => {
            let n = usize::from(c.u16("sn")?);
            let fields = decode_vec_checked(c, n, 3, "Struct", |c| {
                Ok((
                    c.str_u16("sf")?.into_boxed_str(),
                    decode_logical_type(c, depth + 1)?,
                ))
            })?;
            Ok(LogicalType::Struct(Arc::from(fields)))
        }
        14 => Ok(LogicalType::List(Box::new(decode_logical_type(
            c,
            depth + 1,
        )?))),
        _ => Err(DbError::CorruptManifest("unknown LogicalType tag")),
    }
}

fn push_u16_idxs(out: &mut Vec<u8>, idxs: &[usize], big: DbError) -> Result<(), DbError> {
    push_le!(out, u16::try_from(idxs.len()).map_err(|_| big.clone())?);
    for &i in idxs {
        push_le!(out, u16::try_from(i).map_err(|_| big.clone())?);
    }
    Ok(())
}

fn decode_u16_idxs(
    c: &mut LeCursor<'_>,
    n: usize,
    ctx: &'static str,
) -> Result<Vec<usize>, DbError> {
    decode_vec_checked(c, n, 2, ctx, |c| Ok(usize::from(c.u16(ctx)?)))
}

pub(crate) fn encode_table_def(def: &TableDef, out: &mut Vec<u8>) -> Result<(), DbError> {
    def.validate()?;
    let big = DbError::InvalidArgument("TableDef wire overflow");
    push_le!(out, def.table_id);
    push_len_bytes(out, def.name.as_bytes(), false, big.clone())?;
    push_le!(
        out,
        u16::try_from(def.columns.len()).map_err(|_| big.clone())?
    );
    for col in &def.columns {
        push_len_bytes(out, col.name.as_bytes(), false, big.clone())?;
        encode_logical_type(&col.logical_type, out, 0)?;
        out.push(u8::from(col.nullable));
    }
    push_u16_idxs(out, &def.pk_cols, big)
}

pub(crate) fn decode_table_def(c: &mut LeCursor<'_>) -> Result<TableDef, DbError> {
    let (table_id, name, cc) = (
        c.u32("tid")?,
        c.str_u16("tname")?,
        usize::from(c.u16("cc")?),
    );
    ensure!(
        cc > 0 && cc <= MAX_TABLE_COLUMNS,
        DbError::CorruptManifest("table cols")
    );
    let columns = decode_vec_checked(c, cc, 4, "table cols", |c| {
        let (name, logical_type) = (c.str_u16("cn")?, decode_logical_type(c, 0)?);
        let nullable = match c.u8("nul")? {
            0 => false,
            1 => true,
            _ => return Err(DbError::CorruptManifest("nullable")),
        };
        Ok(ColumnSpec {
            name,
            logical_type,
            nullable,
        })
    })?;
    let pkc = usize::from(c.u16("pkc")?);
    ensure!(pkc > 0 && pkc <= cc, DbError::CorruptManifest("pk_cols"));
    let pk_cols = decode_u16_idxs(c, pkc, "pk_cols")?;
    let def = TableDef {
        table_id,
        name,
        columns,
        pk_cols,
    };
    def.validate()
        .map_err(|_| DbError::CorruptManifest("TableDef"))?;
    Ok(def)
}

pub(crate) fn encode_index_def(def: &IndexDef, out: &mut Vec<u8>) -> Result<(), DbError> {
    let big = DbError::InvalidArgument("IndexDef wire overflow");
    ensure!(
        def.index_id > 0
            && !def.name.is_empty()
            && !def.cols.is_empty()
            && (def.col_weights.is_empty() || def.col_weights.len() == def.cols.len()),
        DbError::InvalidArgument("invalid IndexDef")
    );
    push_le!(out, def.index_id, def.table_id);
    out.extend_from_slice(&[def.kind as u8, 0]);
    push_len_bytes(out, def.name.as_bytes(), false, big.clone())?;
    push_u16_idxs(out, &def.cols, big.clone())?;
    push_le!(out, u16::try_from(def.col_weights.len()).map_err(|_| big)?);
    def.col_weights.iter().for_each(|&w| push_le!(out, w));
    Ok(())
}

pub(crate) fn decode_index_def(c: &mut LeCursor<'_>) -> Result<IndexDef, DbError> {
    let (index_id, table_id) = (c.u32("iid")?, c.u32("tid")?);
    let kind = IndexKind::from_u8(c.u8("ikind")?).ok_or(DbError::CorruptManifest("IndexKind"))?;
    c.check_zeros(1, "IndexDef pad")?;
    let (name, cc) = (c.str_u16("iname")?, usize::from(c.u16("icc")?));
    ensure!(
        index_id > 0 && !name.is_empty() && cc > 0 && cc <= MAX_TABLE_COLUMNS,
        DbError::CorruptManifest("IndexDef")
    );
    let cols = decode_u16_idxs(c, cc, "index cols")?;
    let wc = usize::from(c.u16("iwc")?);
    ensure!(
        wc == 0 || wc == cc,
        DbError::CorruptManifest("index weights")
    );
    let col_weights = decode_vec_checked(c, wc, 2, "index weights", |c| c.u16("iw"))?;
    Ok(IndexDef {
        index_id,
        table_id,
        name,
        cols,
        kind,
        col_weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::ReadAt;
    use alloc::vec;

    const LOCK_MODE_READ_ONLY_VERIFY: u32 = 2;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct AdvisoryLockFrame {
        lock_mode: u32,
        db_uuid: [u8; 16],
        holder_nonce: u64,
        opened_generation: u64,
        logical_epoch: u64,
    }
    impl AdvisoryLockFrame {
        fn encode(&self) -> [u8; LOCK_FRAME_LEN] {
            let mut v = Vec::with_capacity(LOCK_FRAME_LEN);
            v.extend_from_slice(&LOCK_MAGIC);
            push_le!(v, LOCK_FORMAT_VERSION, self.lock_mode);
            v.extend_from_slice(&self.db_uuid);
            push_le!(
                v,
                self.holder_nonce,
                self.opened_generation,
                self.logical_epoch,
                0u32
            );
            push_le!(v, compute_masked_crc(&v));
            v.as_chunks::<LOCK_FRAME_LEN>().0[0]
        }
        fn write_and_sync(&self, lock: &dyn StoreLock) -> Result<(), DbError> {
            write_lock_frame(
                lock,
                self.db_uuid,
                self.holder_nonce,
                self.opened_generation,
                self.logical_epoch,
            )
        }
        fn decode(buf: &[u8]) -> Result<Self, DbError> {
            if buf.len() != LOCK_FRAME_LEN {
                return Err(DbError::CorruptSuperblock("invalid LOCK frame length"));
            }
            let expected_crc = u32::from_le_bytes(buf[60..64].as_chunks::<4>().0[0]);
            verify_masked_crc(&buf[..60], expected_crc, "LOCK frame")?;
            let mut c = LeCursor::new(buf, DbError::CorruptSuperblock);
            if c.array::<8>("LOCK magic")? != LOCK_MAGIC
                || c.u32("LOCK version")? != LOCK_FORMAT_VERSION
            {
                return Err(DbError::CorruptSuperblock("invalid LOCK header"));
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

        fn read_from(file: &dyn ReadAt) -> Result<Self, DbError> {
            let mut buf = [0u8; LOCK_FRAME_LEN];
            file.read_exact_at(0, &mut buf)?;
            Self::decode(&buf)
        }
    }

    fn decode_f64_ordered(raw: [u8; 8]) -> f64 {
        let enc = u64::from_be_bytes(raw);
        let bits = if (enc & (1u64 << 63)) == 0 {
            !enc
        } else {
            enc ^ (1u64 << 63)
        };
        f64::from_bits(bits)
    }

    fn decode_escaped_bytes(bytes: &[u8], pos: &mut usize) -> Result<Vec<u8>, DbError> {
        let mut out = Vec::new();
        while let Some(&b) = bytes.get(*pos) {
            *pos += 1;
            if b == KEY_BYTES_ESC {
                let next = *bytes
                    .get(*pos)
                    .ok_or(DbError::CorruptIndex("truncated PK"))?;
                *pos += 1;
                match next {
                    KEY_BYTES_ESC_LITERAL => out.push(KEY_BYTES_ESC),
                    KEY_BYTES_ESC_TERM => return Ok(out),
                    _ => return Err(DbError::CorruptIndex("invalid escape in PK")),
                }
            } else {
                out.push(b);
            }
        }
        Err(DbError::CorruptIndex("unterminated PK bytes"))
    }

    fn take_arr<const N: usize>(bytes: &[u8], pos: &mut usize) -> Result<[u8; N], DbError> {
        let end = pos
            .checked_add(N)
            .ok_or(DbError::CorruptIndex("PK overflow"))?;
        let s = bytes
            .get(*pos..end)
            .ok_or(DbError::CorruptIndex("truncated PK"))?;
        *pos = end;
        Ok(s.as_chunks::<N>().0[0])
    }

    fn decode_pk_key(
        bytes: &[u8],
        pk_types: &[LogicalType],
    ) -> Result<(TableId, Vec<ScalarValue>), DbError> {
        let mut pos = 0usize;
        let table_id = u32::from_be_bytes(take_arr::<4>(bytes, &mut pos)?);
        let mut vals = Vec::with_capacity(pk_types.len());
        for ty in pk_types {
            let tag = take_arr::<1>(bytes, &mut pos)?[0];
            if tag == KEY_TAG_NULL {
                vals.push(ScalarValue::Null);
                continue;
            }
            if tag != KEY_TAG_NON_NULL {
                return Err(DbError::CorruptIndex("invalid PK null tag"));
            }
            let val = match ty.unwrap_dict() {
                LogicalType::Bool => match take_arr::<1>(bytes, &mut pos)?[0] {
                    0 => ScalarValue::Bool(false),
                    1 => ScalarValue::Bool(true),
                    _ => return Err(DbError::CorruptIndex("invalid Bool PK byte")),
                },
                LogicalType::Int32 => ScalarValue::Int32(
                    (u32::from_be_bytes(take_arr::<4>(bytes, &mut pos)?) ^ (1u32 << 31)) as i32,
                ),
                LogicalType::Date32 => ScalarValue::Date32(
                    (u32::from_be_bytes(take_arr::<4>(bytes, &mut pos)?) ^ (1u32 << 31)) as i32,
                ),
                LogicalType::Int64 => ScalarValue::Int64(
                    (u64::from_be_bytes(take_arr::<8>(bytes, &mut pos)?) ^ (1u64 << 63)) as i64,
                ),
                LogicalType::UInt64 => {
                    ScalarValue::UInt64(u64::from_be_bytes(take_arr::<8>(bytes, &mut pos)?))
                }
                LogicalType::Timestamp64 { unit, tz_id } => ScalarValue::Timestamp64 {
                    ticks: (u64::from_be_bytes(take_arr::<8>(bytes, &mut pos)?) ^ (1u64 << 63))
                        as i64,
                    tz_id: *tz_id,
                    unit: *unit,
                },
                LogicalType::Decimal { precision, scale } => ScalarValue::Decimal128 {
                    value: (u128::from_be_bytes(take_arr::<16>(bytes, &mut pos)?) ^ (1u128 << 127))
                        as i128,
                    precision: *precision,
                    scale: *scale,
                },
                LogicalType::Float64 => {
                    ScalarValue::Float64(decode_f64_ordered(take_arr::<8>(bytes, &mut pos)?))
                }
                LogicalType::Utf8 => {
                    let raw = decode_escaped_bytes(bytes, &mut pos)?;
                    ScalarValue::Utf8(
                        String::from_utf8(raw)
                            .map_err(|_| DbError::CorruptIndex("invalid UTF-8 in PK"))?,
                    )
                }
                LogicalType::Binary => ScalarValue::Binary(decode_escaped_bytes(bytes, &mut pos)?),
                _ => return Err(DbError::InvalidArgument("unsupported PK type")),
            };
            vals.push(val);
        }
        if pos != bytes.len() {
            return Err(DbError::CorruptIndex("trailing bytes in encoded PK"));
        }
        Ok((table_id, vals))
    }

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

        let vfs = crate::ops::store::test_vfs::MemStoreVfs::new();
        let handle = crate::host::StoreVfs::try_lock_exclusive(&vfs, "LOCK").unwrap();
        lock.write_and_sync(handle.as_ref()).unwrap();
        assert_eq!(AdvisoryLockFrame::read_from(handle.as_ref()).unwrap(), lock);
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
        assert!(matches!(
            SuperblockSlot::decode(&sraw, 0),
            Err(DbError::CorruptSuperblock(_))
        ));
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
        for (&v, enc) in ints.iter().zip(&enc_ints) {
            let (tid, vals) = decode_pk_key(enc, &[LogicalType::Int64]).unwrap();
            assert_eq!(tid, 1);
            assert_eq!(vals, vec![ScalarValue::Int64(v)]);
        }

        let mut null_k = Vec::new();
        encode_pk_key(1, &[ScalarValue::Null], &mut null_k).unwrap();
        assert!(null_k < enc_ints[0]);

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

        let k10 = mvcc_key(&enc_ints[3], 10).unwrap();
        let k20 = mvcc_key(&enc_ints[3], 20).unwrap();
        assert!(k20 < k10);
        assert_eq!(split_mvcc_key(&k20).unwrap(), (enc_ints[3].as_slice(), 20));
        assert_eq!(split_mvcc_key(&k10).unwrap(), (enc_ints[3].as_slice(), 10));
    }

    #[test]
    fn row_payload_leaf_value_and_oom_bounds() {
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

        let mut bad_row = Vec::new();
        encode_row_payload(
            &[
                ScalarValue::Utf8("bad".into()),
                ScalarValue::Null,
                ScalarValue::Null,
                ScalarValue::Null,
            ],
            &mut bad_row,
        )
        .unwrap();
        assert!(matches!(
            decode_row_payload(&bad_row, &cols),
            Err(DbError::SchemaMismatch(_))
        ));

        let mut c = LeCursor::new(&[14, 0, 0, 16, 0], DbError::CorruptWalInterior);
        assert!(matches!(
            decode_scalar_rec(&mut c, 0),
            Err(DbError::CorruptWalInterior(_))
        ));
        let mut c2 = LeCursor::new(&[15, 0, 0, 16, 0], DbError::CorruptWalInterior);
        assert!(matches!(
            decode_scalar_rec(&mut c2, 0),
            Err(DbError::CorruptWalInterior(_))
        ));
        let mut c3 = LeCursor::new(&[13, 0xFF, 0xFF], DbError::CorruptManifest);
        assert!(matches!(
            decode_logical_type(&mut c3, 0),
            Err(DbError::CorruptManifest(_))
        ));

        let lb = LeafValue::encode_sty(5, 17).unwrap();
        assert_eq!(lb.len(), 16);
        assert_eq!(LeafValue::decode(&lb).unwrap().row_ordinal, 17);

        let ptr = VLogPtr {
            vlog_file_id: 9,
            frame_offset: 64,
            stored_val_len: 2048,
            expected_payload_crc32c_masked: compute_masked_crc(b"payload"),
        };
        let lb = LeafValue::encode_vlog(ptr).unwrap();
        assert_eq!(lb.len(), 40);
        assert_eq!(LeafValue::decode(&lb).unwrap().vlog_ptr, Some(ptr));
    }
}
