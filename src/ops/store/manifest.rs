//! `CURRENT` 8 KiB dual-slot ping-pong superblock quorum I/O and `MANIFEST-{id:016x}.mnf`
//! snapshot + delta catalog log (reusing the 32 KiB block engine from `wal.rs`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::host::{ReadAt, StoreFile, StoreVfs};
use crate::io::checksum::{Crc32c, mask_crc32c};

use super::wal::{BlockLogWriter, WAL_BLOCK_SIZE, scan_block_log};
use super::wire::{
    LeCursor, SUPERBLOCK_FILE_LEN, SUPERBLOCK_SLOT_LEN, SuperblockSlot, decode_table_def,
    encode_table_def, push_bytes_u16, push_bytes_u32, try_reserve_exact_checked, wire_usize,
};
use super::{
    CURRENT_FILE_NAME, CommitSeq, DbError, SegmentId, TableDef, TableId, seg_name_manifest,
    seg_name_sty, seg_name_vlog, validate_segment_name,
};

const MANIFEST_BATCH_MAGIC: [u8; 4] = *b"MNFE";
const MANIFEST_BATCH_VERSION: u16 = 1;
const MANIFEST_TAG_IGNORABLE_BIT: u16 = 0x8000;

const EDIT_TAG_SNAPSHOT: u16 = 1;
const EDIT_TAG_CREATE_TABLE: u16 = 2;
const EDIT_TAG_DROP_TABLE: u16 = 3;
const EDIT_TAG_ADD_SEGMENT: u16 = 4;
const EDIT_TAG_RETIRE_SEGMENT: u16 = 5;
const EDIT_TAG_UPDATE_SEGMENT_DELETES: u16 = 6;
const EDIT_TAG_ADD_VLOG: u16 = 7;
const EDIT_TAG_UPDATE_VLOG_STATS: u16 = 8;
const EDIT_TAG_RETIRE_VLOG: u16 = 9;
const EDIT_TAG_SET_MIN_LIVE_WAL: u16 = 10;
const EDIT_TAG_CLEAR_RETIRED_BEFORE: u16 = 11;

const MAX_MANIFEST_ITEMS: usize = 1_048_576;

/// Metadata for a single live immutable `SEG-{seg_id:016x}.sty` segment in [`CatalogState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StySegmentMeta {
    pub seg_id: SegmentId,
    pub table_id: TableId,
    pub level: u8,
    pub row_count: u64,
    pub min_user_key: Vec<u8>,
    pub max_user_key: Vec<u8>,
    pub min_seq: CommitSeq,
    pub max_seq: CommitSeq,
    pub deleted_bitmap: Vec<u8>,
}

/// Accounting metadata for a live `VLOG-{vlog_id:016x}.vlg` segment in [`CatalogState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VLogFileMeta {
    pub vlog_id: SegmentId,
    pub total_bytes: u64,
    pub dead_bytes: u64,
}

/// Materialized database catalog and live-segment inventory reconstructed from `MANIFEST-*.mnf`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CatalogState {
    pub tables: BTreeMap<TableId, TableDef>,
    pub table_names: BTreeMap<String, TableId>,
    pub next_table_id: TableId,
    pub segments: BTreeMap<SegmentId, StySegmentMeta>,
    pub vlogs: BTreeMap<SegmentId, VLogFileMeta>,
    pub min_live_wal_id: SegmentId,
    pub retired_files: Vec<(CommitSeq, String)>,
}

impl CatalogState {
    /// Applies a single [`VersionEdit`] atomically to this catalog state.
    pub(crate) fn apply_edit(&mut self, edit: VersionEdit) -> Result<(), DbError> {
        match edit {
            VersionEdit::Snapshot(snap) => {
                *self = snap;
            }
            VersionEdit::CreateTable(def) => {
                def.validate()
                    .map_err(|_| DbError::CorruptManifest("invalid TableDef in manifest"))?;
                if self.tables.contains_key(&def.table_id)
                    || self.table_names.contains_key(&def.name)
                {
                    return Err(DbError::CorruptManifest(
                        "duplicate table in manifest CreateTable",
                    ));
                }
                let tid = def.table_id;
                self.next_table_id = self.next_table_id.max(tid.saturating_add(1));
                self.table_names.insert(def.name.clone(), tid);
                self.tables.insert(tid, def);
            }
            VersionEdit::DropTable(tid) => {
                if let Some(def) = self.tables.remove(&tid) {
                    self.table_names.remove(&def.name);
                }
            }
            VersionEdit::AddSegment(meta) => {
                self.segments.insert(meta.seg_id, meta);
            }
            VersionEdit::RetireSegment {
                seg_id,
                retired_seq,
            } => {
                self.segments.remove(&seg_id);
                self.retired_files.push((retired_seq, seg_name_sty(seg_id)));
            }
            VersionEdit::UpdateSegmentDeletes {
                seg_id,
                deleted_bitmap,
            } => {
                if let Some(seg) = self.segments.get_mut(&seg_id) {
                    seg.deleted_bitmap = deleted_bitmap;
                }
            }
            VersionEdit::AddVLog(meta) => {
                self.vlogs.insert(meta.vlog_id, meta);
            }
            VersionEdit::UpdateVLogStats {
                vlog_id,
                total_bytes,
                dead_bytes,
            } => {
                self.vlogs.insert(
                    vlog_id,
                    VLogFileMeta {
                        vlog_id,
                        total_bytes,
                        dead_bytes,
                    },
                );
            }
            VersionEdit::RetireVLog {
                vlog_id,
                retired_seq,
            } => {
                self.vlogs.remove(&vlog_id);
                self.retired_files
                    .push((retired_seq, seg_name_vlog(vlog_id)));
            }
            VersionEdit::SetMinLiveWal(wal_id) => {
                self.min_live_wal_id = self.min_live_wal_id.max(wal_id);
            }
            VersionEdit::ClearRetiredBefore(seq) => {
                self.retired_files.retain(|(rseq, _)| *rseq >= seq);
            }
        }
        Ok(())
    }
}

/// Atomic manifest catalog/segment version edit persisted in `MANIFEST-{id:016x}.mnf`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VersionEdit {
    Snapshot(CatalogState),
    CreateTable(TableDef),
    DropTable(TableId),
    AddSegment(StySegmentMeta),
    RetireSegment {
        seg_id: SegmentId,
        retired_seq: CommitSeq,
    },
    UpdateSegmentDeletes {
        seg_id: SegmentId,
        deleted_bitmap: Vec<u8>,
    },
    AddVLog(VLogFileMeta),
    UpdateVLogStats {
        vlog_id: SegmentId,
        total_bytes: u64,
        dead_bytes: u64,
    },
    RetireVLog {
        vlog_id: SegmentId,
        retired_seq: CommitSeq,
    },
    SetMinLiveWal(SegmentId),
    ClearRetiredBefore(CommitSeq),
}

impl VersionEdit {
    /// Serializes a slice of version edits into a length-prefixed `MNFE` batch payload.
    pub(crate) fn encode_batch(edits: &[Self], out: &mut Vec<u8>) -> Result<(), DbError> {
        let count = u32::try_from(edits.len())
            .map_err(|_| DbError::InvalidArgument("manifest edit batch too large"))?;
        try_reserve_exact_checked(out, 12)?;
        out.extend_from_slice(&MANIFEST_BATCH_MAGIC);
        out.extend_from_slice(&MANIFEST_BATCH_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved_u16
        out.extend_from_slice(&count.to_le_bytes());

        let mut body = Vec::new();
        for edit in edits {
            body.clear();
            let tag = match edit {
                Self::Snapshot(state) => {
                    encode_catalog_state(state, &mut body)?;
                    EDIT_TAG_SNAPSHOT
                }
                Self::CreateTable(def) => {
                    encode_table_def(def, &mut body)?;
                    EDIT_TAG_CREATE_TABLE
                }
                Self::DropTable(tid) => {
                    body.extend_from_slice(&tid.to_le_bytes());
                    EDIT_TAG_DROP_TABLE
                }
                Self::AddSegment(meta) => {
                    encode_segment_meta(meta, &mut body)?;
                    EDIT_TAG_ADD_SEGMENT
                }
                Self::RetireSegment {
                    seg_id,
                    retired_seq,
                } => {
                    body.extend_from_slice(&seg_id.to_le_bytes());
                    body.extend_from_slice(&retired_seq.to_le_bytes());
                    EDIT_TAG_RETIRE_SEGMENT
                }
                Self::UpdateSegmentDeletes {
                    seg_id,
                    deleted_bitmap,
                } => {
                    body.extend_from_slice(&seg_id.to_le_bytes());
                    push_bytes_u32(
                        &mut body,
                        deleted_bitmap,
                        DbError::InvalidArgument("deleted_bitmap too large"),
                    )?;
                    EDIT_TAG_UPDATE_SEGMENT_DELETES
                }
                Self::AddVLog(meta) => {
                    encode_vlog_meta(meta, &mut body);
                    EDIT_TAG_ADD_VLOG
                }
                Self::UpdateVLogStats {
                    vlog_id,
                    total_bytes,
                    dead_bytes,
                } => {
                    body.extend_from_slice(&vlog_id.to_le_bytes());
                    body.extend_from_slice(&total_bytes.to_le_bytes());
                    body.extend_from_slice(&dead_bytes.to_le_bytes());
                    EDIT_TAG_UPDATE_VLOG_STATS
                }
                Self::RetireVLog {
                    vlog_id,
                    retired_seq,
                } => {
                    body.extend_from_slice(&vlog_id.to_le_bytes());
                    body.extend_from_slice(&retired_seq.to_le_bytes());
                    EDIT_TAG_RETIRE_VLOG
                }
                Self::SetMinLiveWal(id) => {
                    body.extend_from_slice(&id.to_le_bytes());
                    EDIT_TAG_SET_MIN_LIVE_WAL
                }
                Self::ClearRetiredBefore(seq) => {
                    body.extend_from_slice(&seq.to_le_bytes());
                    EDIT_TAG_CLEAR_RETIRED_BEFORE
                }
            };
            let blen = u32::try_from(body.len())
                .map_err(|_| DbError::InvalidArgument("manifest edit body exceeds u32"))?;
            try_reserve_exact_checked(
                out,
                6usize.checked_add(body.len()).ok_or(DbError::OutOfMemory)?,
            )?;
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&blen.to_le_bytes());
            out.extend_from_slice(&body);
        }
        Ok(())
    }

    /// Decodes an `MNFE` batch payload, cleanly skipping unknown ignorable tags (`tag & 0x8000 != 0`).
    pub(crate) fn decode_batch(bytes: &[u8]) -> Result<Vec<Self>, DbError> {
        let mut c = LeCursor::new(bytes, DbError::CorruptManifest);
        if c.array::<4>("manifest batch magic")? != MANIFEST_BATCH_MAGIC {
            return Err(DbError::CorruptManifest("invalid manifest batch magic"));
        }
        if c.u16("manifest batch version")? != MANIFEST_BATCH_VERSION {
            return Err(DbError::CorruptManifest(
                "unsupported manifest batch version",
            ));
        }
        c.check_zeros(2, "manifest batch reserved_u16")?;
        let count = wire_usize(
            u64::from(c.u32("manifest edit count")?),
            DbError::OutOfMemory,
        )?;
        if count > MAX_MANIFEST_ITEMS || count.saturating_mul(6) > c.remaining() {
            return Err(DbError::CorruptManifest(
                "manifest edit count out of bounds",
            ));
        }

        let mut edits = Vec::new();
        try_reserve_exact_checked(&mut edits, count)?;
        for _ in 0..count {
            let tag = c.u16("manifest edit tag")?;
            let blen = wire_usize(
                u64::from(c.u32("manifest edit body_len")?),
                DbError::OutOfMemory,
            )?;
            let body = c.bytes(blen, "manifest edit body")?;
            let mut bc = LeCursor::new(body, DbError::CorruptManifest);
            let edit = match tag {
                EDIT_TAG_SNAPSHOT => Self::Snapshot(decode_catalog_state(&mut bc)?),
                EDIT_TAG_CREATE_TABLE => Self::CreateTable(decode_table_def(&mut bc)?),
                EDIT_TAG_DROP_TABLE => Self::DropTable(bc.u32("DropTable id")?),
                EDIT_TAG_ADD_SEGMENT => Self::AddSegment(decode_segment_meta(&mut bc)?),
                EDIT_TAG_RETIRE_SEGMENT => Self::RetireSegment {
                    seg_id: bc.u64("RetireSegment seg_id")?,
                    retired_seq: bc.u64("RetireSegment retired_seq")?,
                },
                EDIT_TAG_UPDATE_SEGMENT_DELETES => Self::UpdateSegmentDeletes {
                    seg_id: bc.u64("UpdateSegmentDeletes seg_id")?,
                    deleted_bitmap: bc.vec_u32("UpdateSegmentDeletes bitmap")?,
                },
                EDIT_TAG_ADD_VLOG => Self::AddVLog(decode_vlog_meta(&mut bc)?),
                EDIT_TAG_UPDATE_VLOG_STATS => Self::UpdateVLogStats {
                    vlog_id: bc.u64("UpdateVLogStats vlog_id")?,
                    total_bytes: bc.u64("UpdateVLogStats total_bytes")?,
                    dead_bytes: bc.u64("UpdateVLogStats dead_bytes")?,
                },
                EDIT_TAG_RETIRE_VLOG => Self::RetireVLog {
                    vlog_id: bc.u64("RetireVLog vlog_id")?,
                    retired_seq: bc.u64("RetireVLog retired_seq")?,
                },
                EDIT_TAG_SET_MIN_LIVE_WAL => Self::SetMinLiveWal(bc.u64("SetMinLiveWal id")?),
                EDIT_TAG_CLEAR_RETIRED_BEFORE => {
                    Self::ClearRetiredBefore(bc.u64("ClearRetiredBefore seq")?)
                }
                t if t & MANIFEST_TAG_IGNORABLE_BIT != 0 => {
                    // Forward-compatible ignorable tag: skip `body` cleanly.
                    continue;
                }
                _ => {
                    return Err(DbError::CorruptManifest(
                        "unknown mandatory manifest edit tag",
                    ));
                }
            };
            if !bc.is_empty() {
                return Err(DbError::CorruptManifest(
                    "trailing bytes in manifest edit body",
                ));
            }
            edits.push(edit);
        }
        if !c.is_empty() {
            return Err(DbError::CorruptManifest("trailing bytes in manifest batch"));
        }
        Ok(edits)
    }
}

fn encode_segment_meta(meta: &StySegmentMeta, out: &mut Vec<u8>) -> Result<(), DbError> {
    if meta.level > 3 {
        return Err(DbError::InvalidArgument("segment level must be 0..=3"));
    }
    try_reserve_exact_checked(out, 45)?;
    out.extend_from_slice(&meta.seg_id.to_le_bytes());
    out.extend_from_slice(&meta.table_id.to_le_bytes());
    out.push(meta.level);
    out.extend_from_slice(&[0u8; 3]); // pad
    out.extend_from_slice(&meta.row_count.to_le_bytes());
    out.extend_from_slice(&meta.min_seq.to_le_bytes());
    out.extend_from_slice(&meta.max_seq.to_le_bytes());
    // Forward-compatible M4.2b reserved `.sidx` binding slot (`bound_sidx_id = 0`, `reserved_u32 = 0`).
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    push_bytes_u16(
        out,
        &meta.min_user_key,
        DbError::InvalidArgument("segment min_user_key exceeds u16"),
    )?;
    push_bytes_u16(
        out,
        &meta.max_user_key,
        DbError::InvalidArgument("segment max_user_key exceeds u16"),
    )?;
    push_bytes_u32(
        out,
        &meta.deleted_bitmap,
        DbError::InvalidArgument("segment deleted_bitmap exceeds u32"),
    )?;
    Ok(())
}

fn decode_segment_meta(c: &mut LeCursor<'_>) -> Result<StySegmentMeta, DbError> {
    let seg_id = c.u64("StySegmentMeta seg_id")?;
    let table_id = c.u32("StySegmentMeta table_id")?;
    let level = c.u8("StySegmentMeta level")?;
    if level > 3 {
        return Err(DbError::CorruptManifest("invalid StySegmentMeta level"));
    }
    c.check_zeros(3, "StySegmentMeta pad")?;
    let row_count = c.u64("StySegmentMeta row_count")?;
    let min_seq = c.u64("StySegmentMeta min_seq")?;
    let max_seq = c.u64("StySegmentMeta max_seq")?;
    c.check_zeros(8, "StySegmentMeta reserved bound_sidx_id")?;
    c.check_zeros(4, "StySegmentMeta reserved flags")?;
    let min_user_key = c.vec_u16("StySegmentMeta min_user_key")?;
    let max_user_key = c.vec_u16("StySegmentMeta max_user_key")?;
    let deleted_bitmap = c.vec_u32("StySegmentMeta deleted_bitmap")?;
    Ok(StySegmentMeta {
        seg_id,
        table_id,
        level,
        row_count,
        min_user_key,
        max_user_key,
        min_seq,
        max_seq,
        deleted_bitmap,
    })
}

fn encode_vlog_meta(meta: &VLogFileMeta, out: &mut Vec<u8>) {
    out.extend_from_slice(&meta.vlog_id.to_le_bytes());
    out.extend_from_slice(&meta.total_bytes.to_le_bytes());
    out.extend_from_slice(&meta.dead_bytes.to_le_bytes());
}

fn decode_vlog_meta(c: &mut LeCursor<'_>) -> Result<VLogFileMeta, DbError> {
    Ok(VLogFileMeta {
        vlog_id: c.u64("VLogFileMeta vlog_id")?,
        total_bytes: c.u64("VLogFileMeta total_bytes")?,
        dead_bytes: c.u64("VLogFileMeta dead_bytes")?,
    })
}

fn encode_catalog_state(state: &CatalogState, out: &mut Vec<u8>) -> Result<(), DbError> {
    out.extend_from_slice(&state.next_table_id.to_le_bytes());
    out.extend_from_slice(&state.min_live_wal_id.to_le_bytes());
    // Forward-compatible reserved secondary/search index catalog counts (`0u32, 0u32`).
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let tcount = u32::try_from(state.tables.len())
        .map_err(|_| DbError::InvalidArgument("too many catalog tables"))?;
    out.extend_from_slice(&tcount.to_le_bytes());
    for def in state.tables.values() {
        encode_table_def(def, out)?;
    }

    let scount = u32::try_from(state.segments.len())
        .map_err(|_| DbError::InvalidArgument("too many catalog segments"))?;
    out.extend_from_slice(&scount.to_le_bytes());
    for seg in state.segments.values() {
        encode_segment_meta(seg, out)?;
    }

    let vcount = u32::try_from(state.vlogs.len())
        .map_err(|_| DbError::InvalidArgument("too many catalog vlogs"))?;
    out.extend_from_slice(&vcount.to_le_bytes());
    for v in state.vlogs.values() {
        encode_vlog_meta(v, out);
    }

    let rcount = u32::try_from(state.retired_files.len())
        .map_err(|_| DbError::InvalidArgument("too many retired files"))?;
    out.extend_from_slice(&rcount.to_le_bytes());
    for (seq, name) in &state.retired_files {
        validate_segment_name(name)?;
        out.extend_from_slice(&seq.to_le_bytes());
        push_bytes_u16(
            out,
            name.as_bytes(),
            DbError::InvalidArgument("retired filename too long"),
        )?;
    }
    Ok(())
}

fn decode_catalog_state(c: &mut LeCursor<'_>) -> Result<CatalogState, DbError> {
    let next_table_id = c.u32("CatalogState next_table_id")?;
    let min_live_wal_id = c.u64("CatalogState min_live_wal_id")?;
    c.check_zeros(8, "CatalogState reserved secondary/sidx counts")?;

    let tcount = wire_usize(
        u64::from(c.u32("CatalogState table count")?),
        DbError::OutOfMemory,
    )?;
    if tcount > MAX_MANIFEST_ITEMS {
        return Err(DbError::CorruptManifest(
            "CatalogState table count too large",
        ));
    }
    let mut tables = BTreeMap::new();
    let mut table_names = BTreeMap::new();
    for _ in 0..tcount {
        let def = decode_table_def(c)?;
        if tables.contains_key(&def.table_id) || table_names.contains_key(&def.name) {
            return Err(DbError::CorruptManifest("duplicate table in Snapshot"));
        }
        table_names.insert(def.name.clone(), def.table_id);
        tables.insert(def.table_id, def);
    }

    let scount = wire_usize(
        u64::from(c.u32("CatalogState segment count")?),
        DbError::OutOfMemory,
    )?;
    if scount > MAX_MANIFEST_ITEMS {
        return Err(DbError::CorruptManifest(
            "CatalogState segment count too large",
        ));
    }
    let mut segments = BTreeMap::new();
    for _ in 0..scount {
        let seg = decode_segment_meta(c)?;
        segments.insert(seg.seg_id, seg);
    }

    let vcount = wire_usize(
        u64::from(c.u32("CatalogState vlog count")?),
        DbError::OutOfMemory,
    )?;
    if vcount > MAX_MANIFEST_ITEMS {
        return Err(DbError::CorruptManifest(
            "CatalogState vlog count too large",
        ));
    }
    let mut vlogs = BTreeMap::new();
    for _ in 0..vcount {
        let v = decode_vlog_meta(c)?;
        vlogs.insert(v.vlog_id, v);
    }

    let rcount = wire_usize(
        u64::from(c.u32("CatalogState retired count")?),
        DbError::OutOfMemory,
    )?;
    if rcount > MAX_MANIFEST_ITEMS {
        return Err(DbError::CorruptManifest(
            "CatalogState retired count too large",
        ));
    }
    let mut retired_files = Vec::new();
    try_reserve_exact_checked(&mut retired_files, rcount)?;
    for _ in 0..rcount {
        let seq = c.u64("CatalogState retired seq")?;
        let name = c.str_u16("CatalogState retired name")?;
        validate_segment_name(&name)
            .map_err(|_| DbError::CorruptManifest("invalid retired filename in manifest"))?;
        retired_files.push((seq, name));
    }

    Ok(CatalogState {
        tables,
        table_names,
        next_table_id,
        segments,
        vlogs,
        min_live_wal_id,
        retired_files,
    })
}

// ============================================================================
// CURRENT 8 KiB Dual-Slot Ping-Pong Superblock Quorum I/O
// ============================================================================

/// Reads both 4 KiB slots of `CURRENT` and selects the highest-generation valid slot.
///
/// Survives single-slot torn writes. Fails with [`DbError::CorruptSuperblock`] if both slots are
/// invalid or disagree on `db_uuid`, and [`DbError::SplitSuperblockGeneration`] on equal valid
/// generations.
pub(crate) fn read_superblock_quorum(file: &dyn ReadAt) -> Result<SuperblockSlot, DbError> {
    if file.len() != SUPERBLOCK_FILE_LEN as u64 {
        return Err(DbError::CorruptSuperblock(
            "CURRENT file size must be exactly 8192 bytes",
        ));
    }
    let mut raw = [0u8; SUPERBLOCK_FILE_LEN];
    file.read_exact_at(0, &mut raw)?;
    let s0 = SuperblockSlot::decode(&raw[..SUPERBLOCK_SLOT_LEN], 0);
    let s1 = SuperblockSlot::decode(&raw[SUPERBLOCK_SLOT_LEN..], 1);
    match (s0, s1) {
        (Ok(a), Ok(b)) => {
            if a.db_uuid != b.db_uuid {
                return Err(DbError::CorruptSuperblock(
                    "CURRENT slots have mismatched db_uuid",
                ));
            }
            if a.generation == b.generation {
                return Err(DbError::SplitSuperblockGeneration(a.generation));
            }
            Ok(if a.generation > b.generation { a } else { b })
        }
        (Ok(a), Err(_)) => Ok(a),
        (Err(_), Ok(b)) => Ok(b),
        (Err(_), Err(_)) => Err(DbError::CorruptSuperblock(
            "both CURRENT superblock slots are corrupt",
        )),
    }
}

/// Writes `slot` (`slot_index` 0 or 1) to its fixed 4 KiB window inside `CURRENT` without resizing.
pub(crate) fn write_superblock_slot(
    file: &dyn StoreFile,
    slot: &SuperblockSlot,
) -> Result<(), DbError> {
    if slot.slot_index > 1 {
        return Err(DbError::InvalidArgument(
            "superblock slot_index must be 0 or 1",
        ));
    }
    if slot.generation == 0 {
        return Err(DbError::InvalidArgument(
            "superblock generation must be >= 1",
        ));
    }
    let encoded = slot.encode();
    let offset = u64::from(slot.slot_index) * (SUPERBLOCK_SLOT_LEN as u64);
    file.write_all_at(offset, &encoded)?;
    Ok(())
}

/// Preallocates `CURRENT` to 8,192 bytes, writes `initial_slot`, syncs file data, and syncs dir.
pub(crate) fn bootstrap_current_file(
    vfs: &dyn StoreVfs,
    initial_slot: &SuperblockSlot,
) -> Result<Box<dyn StoreFile>, DbError> {
    let file = vfs.create_file(CURRENT_FILE_NAME)?;
    file.set_len(SUPERBLOCK_FILE_LEN as u64)?;
    write_superblock_slot(file.as_ref(), initial_slot)?;
    file.sync_data()?;
    vfs.sync_dir()?;
    Ok(file)
}

// ============================================================================
// Rolling ManifestLog (Snapshot + Delta Log over 32 KiB Block Engine)
// ============================================================================

fn hash_file_range(
    file: &dyn ReadAt,
    start: u64,
    end: u64,
    crc: &mut Crc32c,
) -> Result<(), DbError> {
    let mut buf = vec![0u8; WAL_BLOCK_SIZE];
    let mut pos = start;
    while pos < end {
        let take = ((end - pos).min(WAL_BLOCK_SIZE as u64)) as usize;
        file.read_exact_at(pos, &mut buf[..take])?;
        crc.update(&buf[..take]);
        pos += take as u64;
    }
    Ok(())
}

/// Bounded read-only view capping a [`ReadAt`] handle at `limit` bytes.
struct PrefixReadAt<'a> {
    inner: &'a dyn ReadAt,
    limit: u64,
}

impl ReadAt for PrefixReadAt<'_> {
    #[inline]
    fn len(&self) -> u64 {
        self.inner.len().min(self.limit)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), crate::host::IoError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(crate::host::IoError::UnexpectedEof)?;
        if end > self.limit {
            return Err(crate::host::IoError::UnexpectedEof);
        }
        self.inner.read_exact_at(offset, buf)
    }
}

/// Result of opening and replaying a `MANIFEST-{id:016x}.mnf` file during P3 recovery.
pub(crate) struct ManifestReplay {
    /// Writable handle positioned at `valid_len` (`None` when opened strictly read-only).
    pub log: Option<ManifestLog>,
    /// Reconstructed catalog and live-segment state.
    pub state: CatalogState,
    /// Exact valid prefix byte length after replaying post-checkpoint deltas.
    pub valid_len: u64,
    /// Masked CRC32C of `MANIFEST[0..valid_len]`.
    pub prefix_crc_masked: u32,
    /// `true` if a torn tail past the last complete batch was detected (and truncated if RW).
    pub had_torn_tail: bool,
}

/// Rolling manifest log storing a baseline [`VersionEdit::Snapshot`] plus delta batches.
pub(crate) struct ManifestLog {
    writer: BlockLogWriter,
    manifest_id: SegmentId,
    prefix_crc: Crc32c,
    state: CatalogState,
}

impl ManifestLog {
    /// Creates `MANIFEST-{manifest_id:016x}.mnf` with an initial [`VersionEdit::Snapshot`],
    /// syncs data, and syncs the directory (Law 2).
    pub(crate) fn bootstrap(
        vfs: &dyn StoreVfs,
        manifest_id: SegmentId,
        initial_state: &CatalogState,
    ) -> Result<(Self, u64, u32), DbError> {
        let name = seg_name_manifest(manifest_id);
        let writer = BlockLogWriter::create(vfs, &name, manifest_id)?;
        let mut log = Self {
            writer,
            manifest_id,
            prefix_crc: Crc32c::new(),
            state: initial_state.clone(),
        };
        let (valid_len, crc_masked) =
            log.append_edits(&[VersionEdit::Snapshot(initial_state.clone())])?;
        log.sync_data()?;
        vfs.sync_dir()?;
        Ok((log, valid_len, crc_masked))
    }

    /// Opens `MANIFEST-{manifest_id:016x}.mnf`, verifies the superblock prefix CRC, replays all
    /// valid batches, and truncates any proven torn tail when `read_only == false`.
    pub(crate) fn open_and_replay(
        vfs: &dyn StoreVfs,
        manifest_id: SegmentId,
        expected_valid_len: u64,
        expected_prefix_crc: u32,
        read_only: bool,
    ) -> Result<ManifestReplay, DbError> {
        Self::open_replay_impl(
            vfs,
            manifest_id,
            expected_valid_len,
            expected_prefix_crc,
            read_only,
            false,
        )
    }

    /// Opens `MANIFEST-{manifest_id:016x}.mnf` strictly at the `CURRENT`-committed prefix
    /// `[0..expected_valid_len]`, discarding (and truncating when RW) any uncommitted bytes written
    /// after the last atomic `CURRENT` superblock flip.
    pub(crate) fn open_at_checkpoint(
        vfs: &dyn StoreVfs,
        manifest_id: SegmentId,
        expected_valid_len: u64,
        expected_prefix_crc: u32,
        read_only: bool,
    ) -> Result<ManifestReplay, DbError> {
        Self::open_replay_impl(
            vfs,
            manifest_id,
            expected_valid_len,
            expected_prefix_crc,
            read_only,
            true,
        )
    }

    fn open_replay_impl(
        vfs: &dyn StoreVfs,
        manifest_id: SegmentId,
        expected_valid_len: u64,
        expected_prefix_crc: u32,
        read_only: bool,
        stop_at_checkpoint: bool,
    ) -> Result<ManifestReplay, DbError> {
        let name = seg_name_manifest(manifest_id);
        let ro_handle = if read_only {
            Some(vfs.open_read_only(&name)?)
        } else {
            None
        };
        let rw_handle = if read_only {
            None
        } else {
            Some(vfs.open_file(&name)?)
        };
        let reader: &dyn ReadAt = match (&ro_handle, &rw_handle) {
            (Some(r), None) => r.as_ref(),
            (None, Some(w)) => w.as_ref(),
            _ => unreachable!(),
        };

        let file_len = reader.len();
        if file_len < expected_valid_len {
            return Err(DbError::CorruptManifest(
                "MANIFEST shorter than superblock active_manifest_valid_len",
            ));
        }

        // Verify checkpointed prefix CRC before trusting or replaying records.
        let mut prefix_crc = Crc32c::new();
        hash_file_range(reader, 0, expected_valid_len, &mut prefix_crc)?;
        if mask_crc32c(prefix_crc.finalize()) != expected_prefix_crc {
            return Err(DbError::ChecksumMismatch(
                "MANIFEST checkpointed prefix CRC mismatch",
            ));
        }

        let scan = if stop_at_checkpoint {
            let bounded = PrefixReadAt {
                inner: reader,
                limit: expected_valid_len,
            };
            let s = scan_block_log(&bounded, manifest_id, false).map_err(|e| match e {
                DbError::CorruptWalInterior(m) => DbError::CorruptManifest(m),
                other => other,
            })?;
            if s.valid_len != expected_valid_len {
                return Err(DbError::CorruptManifest(
                    "MANIFEST checkpointed prefix does not end on record boundary",
                ));
            }
            s
        } else {
            let s = scan_block_log(reader, manifest_id, true).map_err(|e| match e {
                DbError::CorruptWalInterior(m) => DbError::CorruptManifest(m),
                other => other,
            })?;
            if s.valid_len < expected_valid_len {
                return Err(DbError::CorruptManifest(
                    "MANIFEST block scan ended before active_manifest_valid_len",
                ));
            }
            // Extend running prefix CRC across any valid post-checkpoint batches.
            if s.valid_len > expected_valid_len {
                hash_file_range(reader, expected_valid_len, s.valid_len, &mut prefix_crc)?;
            }
            s
        };

        let mut state = CatalogState::default();
        let mut saw_snapshot = false;
        for (idx, (payload, _flags)) in scan.records.into_iter().enumerate() {
            let edits = VersionEdit::decode_batch(&payload)?;
            for (eidx, edit) in edits.into_iter().enumerate() {
                if idx == 0 && eidx == 0 {
                    if !matches!(edit, VersionEdit::Snapshot(_)) {
                        return Err(DbError::CorruptManifest(
                            "MANIFEST must begin with VersionEdit::Snapshot",
                        ));
                    }
                    saw_snapshot = true;
                }
                state.apply_edit(edit)?;
            }
        }
        if !saw_snapshot {
            return Err(DbError::CorruptManifest(
                "MANIFEST contains no baseline Snapshot record",
            ));
        }

        let valid_len = scan.valid_len;
        let had_torn_tail = scan.had_torn_tail || (stop_at_checkpoint && file_len > valid_len);
        let crc_masked = mask_crc32c(prefix_crc.finalize());
        let log = if let Some(file) = rw_handle {
            let mut writer = BlockLogWriter::open_append(file, manifest_id, valid_len)?;
            if had_torn_tail {
                writer.truncate_to(valid_len)?;
            }
            Some(Self {
                writer,
                manifest_id,
                prefix_crc,
                state: state.clone(),
            })
        } else {
            None
        };

        Ok(ManifestReplay {
            log,
            state,
            valid_len,
            prefix_crc_masked: crc_masked,
            had_torn_tail,
        })
    }

    /// Appends a batch of [`VersionEdit`]s, updates in-memory [`CatalogState`], and returns
    /// `(new_valid_len, new_masked_prefix_crc)`.
    pub(crate) fn append_edits(&mut self, edits: &[VersionEdit]) -> Result<(u64, u32), DbError> {
        if edits.is_empty() {
            return Ok((self.valid_len(), self.prefix_crc_masked()));
        }
        // Validate edits against a scratch copy before mutating disk or live state.
        let mut next_state = self.state.clone();
        for edit in edits {
            next_state.apply_edit(edit.clone())?;
        }
        let mut encoded = Vec::new();
        VersionEdit::encode_batch(edits, &mut encoded)?;
        let valid_len =
            self.writer
                .append_record_with_crc(&encoded, 0, false, Some(&mut self.prefix_crc))?;
        self.state = next_state;
        Ok((valid_len, self.prefix_crc_masked()))
    }

    /// Compacts current [`CatalogState`] into a fresh snapshot `MANIFEST-{next_manifest_id:016x}.mnf`,
    /// persists it + `sync_dir()` (Law 2), and atomically flips the inactive `CURRENT` slot +
    /// `sync_data()` (Law 3). Returns `(new_superblock_slot, old_manifest_id)`.
    pub(crate) fn rollover_snapshot(
        &mut self,
        vfs: &dyn StoreVfs,
        next_manifest_id: SegmentId,
        current_file: &dyn StoreFile,
        current_slot: &SuperblockSlot,
    ) -> Result<(SuperblockSlot, SegmentId), DbError> {
        let (new_log, new_valid_len, new_crc) =
            Self::bootstrap(vfs, next_manifest_id, &self.state)?;
        let next_gen = current_slot
            .generation
            .checked_add(1)
            .ok_or(DbError::CorruptSuperblock("superblock generation overflow"))?;
        let mut next_slot = *current_slot;
        next_slot.slot_index = current_slot.next_slot_index();
        next_slot.generation = next_gen;
        next_slot.active_manifest_id = next_manifest_id;
        next_slot.active_manifest_valid_len = new_valid_len;
        next_slot.active_manifest_crc32c_masked = new_crc;
        next_slot.next_file_id = next_slot
            .next_file_id
            .max(next_manifest_id.saturating_add(1));

        write_superblock_slot(current_file, &next_slot)?;
        current_file.sync_data()?;

        let old_id = self.manifest_id;
        *self = new_log;
        Ok((next_slot, old_id))
    }

    #[inline]
    pub(crate) fn sync_data(&self) -> Result<(), DbError> {
        self.writer.sync_data()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn manifest_id(&self) -> SegmentId {
        self.manifest_id
    }

    #[inline]
    #[must_use]
    pub(crate) const fn valid_len(&self) -> u64 {
        self.writer.len()
    }

    #[inline]
    #[must_use]
    pub(crate) const fn prefix_crc_masked(&self) -> u32 {
        mask_crc32c(self.prefix_crc.finalize())
    }

    #[inline]
    #[must_use]
    pub(crate) const fn state(&self) -> &CatalogState {
        &self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::LogicalType;
    use crate::ops::store::ColumnSpec;
    use crate::ops::store::test_vfs::MemStoreVfs;
    use crate::ops::store::wire::{
        DEFAULT_PAGE_SIZE_EXP, DEFAULT_WAL_BLOCK_EXP, SUPERBLOCK_FLAG_STRICT_DURABILITY,
        derive_db_uuid,
    };

    fn sample_slot(
        generation: u64,
        slot_index: u8,
        manifest_id: SegmentId,
        len: u64,
        crc: u32,
    ) -> SuperblockSlot {
        SuperblockSlot {
            slot_index,
            state_flags: SUPERBLOCK_FLAG_STRICT_DURABILITY,
            page_size_exp: DEFAULT_PAGE_SIZE_EXP,
            wal_block_exp: DEFAULT_WAL_BLOCK_EXP,
            generation,
            db_uuid: derive_db_uuid(123),
            checkpoint_commit_seq: 10,
            next_tx_id: 11,
            next_file_id: 20,
            active_manifest_id: manifest_id,
            active_manifest_valid_len: len,
            active_manifest_crc32c_masked: crc,
            min_live_wal_id: 3,
            index_file_id: 2,
            index_allocated_pages: 5,
            root_pages: [1, 2, 0, 3, 4],
            root_crcs: [11, 22, 0, 33, 44],
            logical_clock_watermark: 100,
            live_rows: 50,
        }
    }

    #[test]
    fn current_ping_pong_torn_slot_and_split_generation_quorum() {
        let vfs = MemStoreVfs::new();
        let s1 = sample_slot(1, 0, 1, 128, 0xAAAA_BBBB);
        let cur = bootstrap_current_file(&vfs, &s1).unwrap();
        assert_eq!(read_superblock_quorum(cur.as_ref()).unwrap(), s1);

        // Write gen 2 to Slot 1 (inactive slot = 0 ^ 1 = 1).
        let mut s2 = s1;
        s2.slot_index = s1.next_slot_index();
        assert_eq!(s2.slot_index, 1);
        s2.generation = 2;
        write_superblock_slot(cur.as_ref(), &s2).unwrap();
        cur.sync_data().unwrap();
        assert_eq!(read_superblock_quorum(cur.as_ref()).unwrap(), s2);

        // Simulate torn write on Slot 1 (gen 2) -> quorum cleanly falls back to Slot 0 (gen 1)!
        let mut raw = vfs.raw_bytes(CURRENT_FILE_NAME).unwrap();
        raw[SUPERBLOCK_SLOT_LEN + 100] ^= 0xFF;
        vfs.overwrite_raw(CURRENT_FILE_NAME, raw.clone());
        assert_eq!(read_superblock_quorum(cur.as_ref()).unwrap(), s1);

        // Corrupt BOTH slots -> MUST return CorruptSuperblock (never open as empty!).
        raw[100] ^= 0xFF;
        vfs.overwrite_raw(CURRENT_FILE_NAME, raw);
        assert!(matches!(
            read_superblock_quorum(cur.as_ref()),
            Err(DbError::CorruptSuperblock(_))
        ));

        // Split generation (both slots valid with same generation) -> SplitSuperblockGeneration.
        let mut dup = s1;
        dup.slot_index = 1;
        write_superblock_slot(cur.as_ref(), &s1).unwrap();
        write_superblock_slot(cur.as_ref(), &dup).unwrap();
        assert_eq!(
            read_superblock_quorum(cur.as_ref()),
            Err(DbError::SplitSuperblockGeneration(1))
        );
    }

    #[test]
    fn manifest_snapshot_delta_future_tag_skip_torn_tail_and_rollover() {
        let vfs = MemStoreVfs::new();
        let init = CatalogState {
            next_table_id: 1,
            min_live_wal_id: 3,
            ..CatalogState::default()
        };
        let (mut mlog, init_len, init_crc) = ManifestLog::bootstrap(&vfs, 1, &init).unwrap();
        let slot1 = sample_slot(1, 0, 1, init_len, init_crc);
        let cur = bootstrap_current_file(&vfs, &slot1).unwrap();

        let tdef = TableDef {
            table_id: 1,
            name: String::from("events"),
            columns: vec![
                ColumnSpec {
                    name: String::from("id"),
                    logical_type: LogicalType::UInt64,
                    nullable: false,
                },
                ColumnSpec {
                    name: String::from("payload"),
                    logical_type: LogicalType::Binary,
                    nullable: true,
                },
            ],
            pk_cols: vec![0],
        };
        let seg = StySegmentMeta {
            seg_id: 5,
            table_id: 1,
            level: 0,
            row_count: 100,
            min_user_key: b"a".to_vec(),
            max_user_key: b"z".to_vec(),
            min_seq: 1,
            max_seq: 10,
            deleted_bitmap: vec![0x01],
        };
        let vmeta = VLogFileMeta {
            vlog_id: 6,
            total_bytes: 8192,
            dead_bytes: 512,
        };
        let (len2, crc2) = mlog
            .append_edits(&[
                VersionEdit::CreateTable(tdef.clone()),
                VersionEdit::AddSegment(seg.clone()),
                VersionEdit::AddVLog(vmeta),
                VersionEdit::UpdateSegmentDeletes {
                    seg_id: 5,
                    deleted_bitmap: vec![0x03],
                },
                VersionEdit::SetMinLiveWal(4),
            ])
            .unwrap();
        mlog.sync_data().unwrap();
        let expected_state = mlog.state().clone();

        // Append torn garbage at EOF of MANIFEST-1 and verify open_and_replay truncates cleanly.
        let mname = seg_name_manifest(1);
        let mut raw = vfs.raw_bytes(&mname).unwrap();
        assert_eq!(raw.len() as u64, len2);
        raw.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01]);
        vfs.overwrite_raw(&mname, raw);

        // Replay using checkpointed (init_len, init_crc) recovers post-checkpoint deltas + truncates torn tail!
        let replay = ManifestLog::open_and_replay(&vfs, 1, init_len, init_crc, false).unwrap();
        assert!(replay.had_torn_tail);
        assert_eq!(replay.valid_len, len2);
        assert_eq!(replay.prefix_crc_masked, crc2);
        assert_eq!(replay.state, expected_state);
        assert_eq!(vfs.raw_bytes(&mname).unwrap().len() as u64, len2);

        // Rollover into MANIFEST-2 and flip CURRENT to Slot 1 gen=2; verify durability syncs fired.
        let (sd_before, sdir_before) = vfs.sync_counts();
        let mut mlog = replay.log.unwrap();
        let (slot2, old_id) = mlog
            .rollover_snapshot(&vfs, 2, cur.as_ref(), &slot1)
            .unwrap();
        let (sd_after, sdir_after) = vfs.sync_counts();
        assert!(sd_after >= sd_before + 2); // new MANIFEST sync_data + CURRENT sync_data
        assert!(sdir_after > sdir_before); // Law 2 sync_dir before CURRENT flip
        assert_eq!(old_id, 1);
        assert_eq!(slot2.slot_index, 1);
        assert_eq!(slot2.generation, 2);
        assert_eq!(slot2.active_manifest_id, 2);
        assert_eq!(read_superblock_quorum(cur.as_ref()).unwrap(), slot2);

        // Replay MANIFEST-2 read-only right after rollover.
        let replay2 = ManifestLog::open_and_replay(
            &vfs,
            slot2.active_manifest_id,
            slot2.active_manifest_valid_len,
            slot2.active_manifest_crc32c_masked,
            true,
        )
        .unwrap();
        assert!(replay2.log.is_none());
        assert_eq!(replay2.state, expected_state);

        // Corrupt MANIFEST-2 checkpointed prefix CRC -> MUST fail with ChecksumMismatch!
        assert!(matches!(
            ManifestLog::open_and_replay(
                &vfs,
                slot2.active_manifest_id,
                slot2.active_manifest_valid_len,
                slot2.active_manifest_crc32c_masked ^ 1,
                true,
            ),
            Err(DbError::ChecksumMismatch(_))
        ));

        // Retire segment & vlog, then ClearRetiredBefore lifecycle; verify replay picks up deltas.
        mlog.append_edits(&[
            VersionEdit::RetireSegment {
                seg_id: 5,
                retired_seq: 12,
            },
            VersionEdit::RetireVLog {
                vlog_id: 6,
                retired_seq: 15,
            },
            VersionEdit::ClearRetiredBefore(13),
        ])
        .unwrap();
        assert!(mlog.state().segments.is_empty());
        assert!(mlog.state().vlogs.is_empty());
        assert_eq!(mlog.state().retired_files, vec![(15, seg_name_vlog(6))]);

        let replay3 = ManifestLog::open_and_replay(
            &vfs,
            slot2.active_manifest_id,
            slot2.active_manifest_valid_len,
            slot2.active_manifest_crc32c_masked,
            true,
        )
        .unwrap();
        assert_eq!(replay3.state, *mlog.state());

        // Future ignorable tag (`tag & 0x8000 != 0`) skipped cleanly; unknown mandatory rejected.
        let mut batch_bytes = Vec::new();
        VersionEdit::encode_batch(&[VersionEdit::SetMinLiveWal(9)], &mut batch_bytes).unwrap();
        batch_bytes[8..12].copy_from_slice(&2u32.to_le_bytes()); // edit_count = 2
        batch_bytes.extend_from_slice(&0x8001u16.to_le_bytes()); // ignorable future tag
        batch_bytes.extend_from_slice(&5u32.to_le_bytes());
        batch_bytes.extend_from_slice(b"hello");
        assert_eq!(
            VersionEdit::decode_batch(&batch_bytes).unwrap(),
            vec![VersionEdit::SetMinLiveWal(9)]
        );

        let mut bad_batch = Vec::new();
        VersionEdit::encode_batch(&[], &mut bad_batch).unwrap();
        bad_batch[8..12].copy_from_slice(&1u32.to_le_bytes());
        bad_batch.extend_from_slice(&0x007Fu16.to_le_bytes()); // unknown mandatory tag
        bad_batch.extend_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            VersionEdit::decode_batch(&bad_batch),
            Err(DbError::CorruptManifest(_))
        ));
    }
}
