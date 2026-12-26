//! `CURRENT` 8 KiB dual-slot ping-pong superblock quorum I/O and `MANIFEST-{id:016x}.mnf`
//! snapshot + delta catalog log (reusing the 32 KiB block engine from `wal.rs`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::host::{ReadAt, StoreFile, StoreVfs};
use crate::io::checksum::{Crc32c, mask_crc32c};

use super::wal::{BlockLogWriter, WAL_BLOCK_SIZE, scan_block_log};
use super::wire::{
    LeCursor, SUPERBLOCK_FILE_LEN, SUPERBLOCK_SLOT_LEN, SuperblockSlot, decode_index_def,
    decode_table_def, encode_index_def, encode_table_def, push_le, push_len_bytes,
    try_reserve_checked, try_reserve_exact_checked, vec_zeroed, wire_usize,
};
use super::{
    CURRENT_FILE_NAME, CommitSeq, DbError, IndexDef, IndexId, SegmentId, SegmentKind, TableDef,
    TableId, ensure, parse_segment_name, validate_segment_name,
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
const EDIT_TAG_CREATE_INDEX: u16 = 12;
const EDIT_TAG_DROP_INDEX: u16 = 13;
const EDIT_TAG_ADD_SIDX: u16 = 14;
const EDIT_TAG_RETIRE_SIDX: u16 = 15;
const MAX_MANIFEST_ITEMS: usize = 1_048_576;

pub(crate) fn is_retirable_segment(name: &str) -> bool {
    matches!(
        parse_segment_name(name),
        Some((
            SegmentKind::Sty
                | SegmentKind::VLog
                | SegmentKind::Wal
                | SegmentKind::Manifest
                | SegmentKind::Search,
            _
        ))
    )
}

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
    pub bound_sidx_id: SegmentId,
    pub deleted_bitmap: Vec<u8>,
}

/// Accounting metadata for a live `SRCH-{sidx_id:016x}.sidx` search index segment in [`CatalogState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SidxSegmentMeta {
    pub sidx_id: SegmentId,
    pub bound_sty_id: SegmentId,
    pub table_id: TableId,
    pub index_id: IndexId,
    pub doc_count: u32,
    pub min_seq: CommitSeq,
    pub max_seq: CommitSeq,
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
    pub indexes: BTreeMap<IndexId, IndexDef>,
    pub index_names: BTreeMap<String, IndexId>,
    pub next_index_id: IndexId,
    pub segments: BTreeMap<SegmentId, StySegmentMeta>,
    pub sidx_segments: BTreeMap<SegmentId, SidxSegmentMeta>,
    pub vlogs: BTreeMap<SegmentId, VLogFileMeta>,
    pub min_live_wal_id: SegmentId,
    pub retired_files: Vec<(CommitSeq, String)>,
}

impl CatalogState {
    /// Applies a single [`VersionEdit`] atomically to this catalog state.
    pub(crate) fn apply_edit(&mut self, edit: VersionEdit) -> Result<(), DbError> {
        match edit {
            VersionEdit::Snapshot(snap) => *self = snap,
            VersionEdit::CreateTable(def) => {
                def.validate()
                    .map_err(|_| DbError::CorruptManifest("invalid TableDef"))?;
                ensure!(
                    !self.tables.contains_key(&def.table_id)
                        && !self.table_names.contains_key(&def.name),
                    DbError::CorruptManifest("dup table in manifest")
                );
                let tid = def.table_id;
                self.next_table_id = self.next_table_id.max(tid.saturating_add(1));
                self.table_names.insert(def.name.clone(), tid);
                self.tables.insert(tid, def);
            }
            VersionEdit::DropTable(tid, rseq) => {
                if let Some(d) = self.tables.remove(&tid) {
                    self.table_names.remove(&d.name);
                }
                self.indexes.retain(|_, i| {
                    i.table_id != tid || {
                        self.index_names.remove(&i.name);
                        false
                    }
                });
                self.sidx_segments.retain(|&id, s| {
                    s.table_id != tid || {
                        self.retired_files
                            .push((rseq.max(s.max_seq), SegmentKind::Search.file_name(id)));
                        false
                    }
                });
            }
            VersionEdit::AddSegment(m) => {
                self.segments.insert(m.seg_id, m);
            }
            VersionEdit::RetireSegment(sid, rseq) => {
                self.segments.remove(&sid);
                self.retired_files
                    .push((rseq, SegmentKind::Sty.file_name(sid)));
                self.sidx_segments.retain(|&id, s| {
                    s.bound_sty_id != sid || {
                        self.retired_files
                            .push((rseq, SegmentKind::Search.file_name(id)));
                        false
                    }
                });
            }
            VersionEdit::UpdateSegmentDeletes(sid, bm) => {
                if let Some(s) = self.segments.get_mut(&sid) {
                    s.deleted_bitmap = bm;
                }
            }
            VersionEdit::AddVLog(m) | VersionEdit::UpdateVLogStats(m) => {
                self.vlogs.insert(m.vlog_id, m);
            }
            VersionEdit::RetireVLog(vid, rseq) => {
                self.vlogs.remove(&vid);
                self.retired_files
                    .push((rseq, SegmentKind::VLog.file_name(vid)));
            }
            VersionEdit::SetMinLiveWal(w) => self.min_live_wal_id = self.min_live_wal_id.max(w),
            VersionEdit::ClearRetiredBefore(s) => self.retired_files.retain(|(rs, _)| *rs >= s),
            VersionEdit::CreateIndex(def) => {
                let tbl = self
                    .tables
                    .get(&def.table_id)
                    .ok_or(DbError::CorruptManifest("index references missing table"))?;
                def.validate(tbl)
                    .map_err(|_| DbError::CorruptManifest("invalid IndexDef"))?;
                ensure!(
                    def.index_id > 0
                        && !self.indexes.contains_key(&def.index_id)
                        && !self.index_names.contains_key(&def.name),
                    DbError::CorruptManifest("dup index in manifest")
                );
                let iid = def.index_id;
                self.next_index_id = self.next_index_id.max(iid.saturating_add(1));
                self.index_names.insert(def.name.clone(), iid);
                self.indexes.insert(iid, def);
            }
            VersionEdit::DropIndex(iid) => {
                if let Some(d) = self.indexes.remove(&iid) {
                    self.index_names.remove(&d.name);
                }
            }
            VersionEdit::AddSidx(m) => {
                self.sidx_segments.insert(m.sidx_id, m);
            }
            VersionEdit::RetireSidx(sid, rseq) => {
                self.sidx_segments.remove(&sid);
                self.retired_files
                    .push((rseq, SegmentKind::Search.file_name(sid)));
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
    DropTable(TableId, CommitSeq),
    AddSegment(StySegmentMeta),
    RetireSegment(SegmentId, CommitSeq),
    UpdateSegmentDeletes(SegmentId, Vec<u8>),
    AddVLog(VLogFileMeta),
    UpdateVLogStats(VLogFileMeta),
    RetireVLog(SegmentId, CommitSeq),
    SetMinLiveWal(SegmentId),
    ClearRetiredBefore(CommitSeq),
    CreateIndex(IndexDef),
    DropIndex(IndexId),
    AddSidx(SidxSegmentMeta),
    RetireSidx(SegmentId, CommitSeq),
}

impl VersionEdit {
    /// Serializes a slice of version edits into a length-prefixed `MNFE` batch payload.
    fn encode_batch(edits: &[Self], out: &mut Vec<u8>) -> Result<(), DbError> {
        let count =
            u32::try_from(edits.len()).map_err(|_| DbError::InvalidArgument("manifest batch"))?;
        try_reserve_exact_checked(out, 12)?;
        out.extend_from_slice(&MANIFEST_BATCH_MAGIC);
        push_le!(out, MANIFEST_BATCH_VERSION, 0u16, count);
        let mut b = Vec::new();
        for edit in edits {
            b.clear();
            let tag = match edit {
                Self::Snapshot(s) => (encode_catalog_state(s, &mut b)?, EDIT_TAG_SNAPSHOT).1,
                Self::CreateTable(d) => (encode_table_def(d, &mut b)?, EDIT_TAG_CREATE_TABLE).1,
                Self::DropTable(t, rseq) => {
                    push_le!(b, *t);
                    if *rseq > 0 {
                        push_le!(b, *rseq);
                    }
                    EDIT_TAG_DROP_TABLE
                }
                Self::AddSegment(m) => (encode_segment_meta(m, &mut b)?, EDIT_TAG_ADD_SEGMENT).1,
                Self::RetireSegment(id, s) => (push_le!(b, *id, *s), EDIT_TAG_RETIRE_SEGMENT).1,
                Self::UpdateSegmentDeletes(id, bm) => {
                    push_le!(b, *id);
                    push_len_bytes(&mut b, bm, true, DbError::InvalidArgument("bitmap"))?;
                    EDIT_TAG_UPDATE_SEGMENT_DELETES
                }
                Self::AddVLog(m) => (encode_vlog_meta(m, &mut b), EDIT_TAG_ADD_VLOG).1,
                Self::UpdateVLogStats(m) => {
                    (encode_vlog_meta(m, &mut b), EDIT_TAG_UPDATE_VLOG_STATS).1
                }
                Self::RetireVLog(id, s) => (push_le!(b, *id, *s), EDIT_TAG_RETIRE_VLOG).1,
                Self::SetMinLiveWal(id) => (push_le!(b, *id), EDIT_TAG_SET_MIN_LIVE_WAL).1,
                Self::ClearRetiredBefore(s) => (push_le!(b, *s), EDIT_TAG_CLEAR_RETIRED_BEFORE).1,
                Self::CreateIndex(d) => (encode_index_def(d, &mut b)?, EDIT_TAG_CREATE_INDEX).1,
                Self::DropIndex(id) => (push_le!(b, *id), EDIT_TAG_DROP_INDEX).1,
                Self::AddSidx(m) => (encode_sidx_meta(m, &mut b), EDIT_TAG_ADD_SIDX).1,
                Self::RetireSidx(id, s) => (push_le!(b, *id, *s), EDIT_TAG_RETIRE_SIDX).1,
            };
            let blen =
                u32::try_from(b.len()).map_err(|_| DbError::InvalidArgument("edit body > u32"))?;
            try_reserve_checked(
                out,
                6usize.checked_add(b.len()).ok_or(DbError::OutOfMemory)?,
            )?;
            push_le!(out, tag, blen);
            out.extend_from_slice(&b);
        }
        Ok(())
    }

    /// Decodes an `MNFE` batch payload, cleanly skipping unknown ignorable tags (`tag & 0x8000 != 0`).
    fn decode_batch(bytes: &[u8]) -> Result<Vec<Self>, DbError> {
        let mut c = LeCursor::new(bytes, DbError::CorruptManifest);
        ensure!(
            c.array::<4>("m")? == MANIFEST_BATCH_MAGIC && c.u16("v")? == MANIFEST_BATCH_VERSION,
            DbError::CorruptManifest("hdr")
        );
        c.check_zeros(2, "res")?;
        let count = read_bounded_count(&mut c, 6, "edit count")?;
        let mut edits = Vec::new();
        try_reserve_exact_checked(&mut edits, count)?;
        for _ in 0..count {
            let (tag, blen) = (
                c.u16("tag")?,
                wire_usize(u64::from(c.u32("blen")?), DbError::OutOfMemory)?,
            );
            let mut bc = LeCursor::new(c.bytes(blen, "body")?, DbError::CorruptManifest);
            let edit = match tag {
                EDIT_TAG_SNAPSHOT => Self::Snapshot(decode_catalog_state(&mut bc)?),
                EDIT_TAG_CREATE_TABLE => Self::CreateTable(decode_table_def(&mut bc)?),
                EDIT_TAG_DROP_TABLE => {
                    let tid = bc.u32("tid")?;
                    let rseq = if bc.is_empty() { 0 } else { bc.u64("rseq")? };
                    Self::DropTable(tid, rseq)
                }
                EDIT_TAG_ADD_SEGMENT => Self::AddSegment(decode_segment_meta(&mut bc)?),
                EDIT_TAG_RETIRE_SEGMENT => Self::RetireSegment(bc.u64("sid")?, bc.u64("rseq")?),
                EDIT_TAG_UPDATE_SEGMENT_DELETES => {
                    Self::UpdateSegmentDeletes(bc.u64("sid")?, bc.vec_u32("bm")?)
                }
                EDIT_TAG_ADD_VLOG => Self::AddVLog(decode_vlog_meta(&mut bc)?),
                EDIT_TAG_UPDATE_VLOG_STATS => Self::UpdateVLogStats(decode_vlog_meta(&mut bc)?),
                EDIT_TAG_RETIRE_VLOG => Self::RetireVLog(bc.u64("vid")?, bc.u64("rseq")?),
                EDIT_TAG_SET_MIN_LIVE_WAL => Self::SetMinLiveWal(bc.u64("wid")?),
                EDIT_TAG_CLEAR_RETIRED_BEFORE => Self::ClearRetiredBefore(bc.u64("seq")?),
                EDIT_TAG_CREATE_INDEX => Self::CreateIndex(decode_index_def(&mut bc)?),
                EDIT_TAG_DROP_INDEX => Self::DropIndex(bc.u32("iid")?),
                EDIT_TAG_ADD_SIDX => Self::AddSidx(decode_sidx_meta(&mut bc)?),
                EDIT_TAG_RETIRE_SIDX => Self::RetireSidx(bc.u64("sidx_id")?, bc.u64("rseq")?),
                t if t & MANIFEST_TAG_IGNORABLE_BIT != 0 => continue,
                _ => return Err(DbError::CorruptManifest("unknown edit tag")),
            };
            ensure!(
                bc.is_empty(),
                DbError::CorruptManifest("trailing edit bytes")
            );
            edits.push(edit);
        }
        ensure!(
            c.is_empty(),
            DbError::CorruptManifest("trailing batch bytes")
        );
        Ok(edits)
    }
}

fn encode_u32_list<T>(
    out: &mut Vec<u8>,
    len: usize,
    items: impl IntoIterator<Item = T>,
    mut encode_one: impl FnMut(T, &mut Vec<u8>) -> Result<(), DbError>,
) -> Result<(), DbError> {
    let count =
        u32::try_from(len).map_err(|_| DbError::InvalidArgument("manifest list count overflow"))?;
    push_le!(out, count);
    for item in items {
        encode_one(item, out)?;
    }
    Ok(())
}

fn read_bounded_count(
    c: &mut LeCursor<'_>,
    min_elem_bytes: usize,
    ctx: &'static str,
) -> Result<usize, DbError> {
    let n = wire_usize(u64::from(c.u32(ctx)?), DbError::OutOfMemory)?;
    if n > MAX_MANIFEST_ITEMS || n.saturating_mul(min_elem_bytes) > c.remaining() {
        return Err(DbError::CorruptManifest(ctx));
    }
    Ok(n)
}

fn decode_map<K: Ord, V>(
    c: &mut LeCursor<'_>,
    fixed_n: Option<usize>,
    min_b: usize,
    ctx: &'static str,
    mut f: impl FnMut(&mut LeCursor<'_>) -> Result<(K, V), DbError>,
) -> Result<BTreeMap<K, V>, DbError> {
    let n = match fixed_n {
        Some(n) => {
            ensure!(
                n <= MAX_MANIFEST_ITEMS && n.saturating_mul(min_b) <= c.remaining(),
                DbError::CorruptManifest(ctx)
            );
            n
        }
        None => read_bounded_count(c, min_b, ctx)?,
    };
    let mut map = BTreeMap::new();
    for _ in 0..n {
        let (k, v) = f(c)?;
        map.insert(k, v);
    }
    Ok(map)
}

fn encode_segment_meta(meta: &StySegmentMeta, out: &mut Vec<u8>) -> Result<(), DbError> {
    ensure!(meta.level <= 3, DbError::InvalidArgument("level 0..=3"));
    try_reserve_exact_checked(out, 52)?;
    push_le!(out, meta.seg_id, meta.table_id);
    out.extend_from_slice(&[meta.level, 0, 0, 0]);
    push_le!(
        out,
        meta.row_count,
        meta.min_seq,
        meta.max_seq,
        meta.bound_sidx_id,
        0u32
    );
    let big = DbError::InvalidArgument("StySegmentMeta field overflow");
    push_len_bytes(out, &meta.min_user_key, false, big.clone())?;
    push_len_bytes(out, &meta.max_user_key, false, big.clone())?;
    push_len_bytes(out, &meta.deleted_bitmap, true, big)
}

fn decode_segment_meta(c: &mut LeCursor<'_>) -> Result<StySegmentMeta, DbError> {
    let (seg_id, table_id, level) = (c.u64("seg_id")?, c.u32("table_id")?, c.u8("level")?);
    ensure!(level <= 3, DbError::CorruptManifest("StySegmentMeta level"));
    c.check_zeros(3, "StySegmentMeta pad")?;
    let (row_count, min_seq, max_seq, bound_sidx_id) = (
        c.u64("rc")?,
        c.u64("min_seq")?,
        c.u64("max_seq")?,
        c.u64("sidx")?,
    );
    c.check_zeros(4, "StySegmentMeta reserved")?;
    Ok(StySegmentMeta {
        seg_id,
        table_id,
        level,
        row_count,
        min_user_key: c.vec_u16("min_uk")?,
        max_user_key: c.vec_u16("max_uk")?,
        min_seq,
        max_seq,
        bound_sidx_id,
        deleted_bitmap: c.vec_u32("del_bm")?,
    })
}

fn encode_sidx_meta(m: &SidxSegmentMeta, out: &mut Vec<u8>) {
    push_le!(
        out,
        m.sidx_id,
        m.bound_sty_id,
        m.table_id,
        m.index_id,
        m.doc_count,
        m.min_seq,
        m.max_seq
    );
}
fn decode_sidx_meta(c: &mut LeCursor<'_>) -> Result<SidxSegmentMeta, DbError> {
    Ok(SidxSegmentMeta {
        sidx_id: c.u64("sidx_id")?,
        bound_sty_id: c.u64("bound_sty_id")?,
        table_id: c.u32("table_id")?,
        index_id: c.u32("index_id")?,
        doc_count: c.u32("doc_count")?,
        min_seq: c.u64("min_seq")?,
        max_seq: c.u64("max_seq")?,
    })
}
fn encode_vlog_meta(m: &VLogFileMeta, out: &mut Vec<u8>) {
    push_le!(out, m.vlog_id, m.total_bytes, m.dead_bytes);
}
fn decode_vlog_meta(c: &mut LeCursor<'_>) -> Result<VLogFileMeta, DbError> {
    Ok(VLogFileMeta {
        vlog_id: c.u64("vlog_id")?,
        total_bytes: c.u64("total_bytes")?,
        dead_bytes: c.u64("dead_bytes")?,
    })
}

fn encode_catalog_state(s: &CatalogState, out: &mut Vec<u8>) -> Result<(), DbError> {
    let ovf = |_| DbError::InvalidArgument("manifest count ovf");
    push_le!(
        out,
        s.next_table_id,
        s.min_live_wal_id,
        u32::try_from(s.indexes.len()).map_err(ovf)?,
        u32::try_from(s.sidx_segments.len()).map_err(ovf)?
    );
    encode_u32_list(out, s.tables.len(), s.tables.values(), encode_table_def)?;
    encode_u32_list(
        out,
        s.segments.len(),
        s.segments.values(),
        encode_segment_meta,
    )?;
    encode_u32_list(out, s.vlogs.len(), s.vlogs.values(), |v, o| {
        encode_vlog_meta(v, o);
        Ok(())
    })?;
    encode_u32_list(
        out,
        s.retired_files.len(),
        &s.retired_files,
        |(seq, n), o| {
            validate_segment_name(n)?;
            ensure!(
                is_retirable_segment(n),
                DbError::InvalidSegmentName(n.clone())
            );
            push_le!(o, *seq);
            push_len_bytes(
                o,
                n.as_bytes(),
                false,
                DbError::InvalidArgument("retired name"),
            )
        },
    )?;
    s.indexes
        .values()
        .try_for_each(|d| encode_index_def(d, out))?;
    s.sidx_segments
        .values()
        .for_each(|m| encode_sidx_meta(m, out));
    if s.next_index_id > 1 || !s.indexes.is_empty() || !s.sidx_segments.is_empty() {
        push_le!(out, s.next_index_id);
    }
    Ok(())
}

fn decode_catalog_state(c: &mut LeCursor<'_>) -> Result<CatalogState, DbError> {
    let (next_table_id, min_live_wal_id) = (c.u32("next_table_id")?, c.u64("min_live_wal_id")?);
    let icount = wire_usize(u64::from(c.u32("icount")?), DbError::OutOfMemory)?;
    let sidx_count = wire_usize(u64::from(c.u32("sidx_count")?), DbError::OutOfMemory)?;
    let mut state = CatalogState {
        next_table_id,
        next_index_id: 1,
        min_live_wal_id,
        ..CatalogState::default()
    };
    for _ in 0..read_bounded_count(c, 12, "table count")? {
        state.apply_edit(VersionEdit::CreateTable(decode_table_def(c)?))?;
    }
    state.next_table_id = next_table_id;
    state.segments = decode_map(c, None, 60, "seg count", |c| {
        let s = decode_segment_meta(c)?;
        Ok((s.seg_id, s))
    })?;
    state.vlogs = decode_map(c, None, 24, "vlog count", |c| {
        let v = decode_vlog_meta(c)?;
        Ok((v.vlog_id, v))
    })?;
    let rcount = read_bounded_count(c, 11, "retired count")?;
    try_reserve_exact_checked(&mut state.retired_files, rcount)?;
    for _ in 0..rcount {
        let (seq, name) = (c.u64("rseq")?, c.str_u16("rname")?);
        ensure!(
            validate_segment_name(&name).is_ok() && is_retirable_segment(&name),
            DbError::CorruptManifest("retired")
        );
        state.retired_files.push((seq, name));
    }
    ensure!(
        icount <= MAX_MANIFEST_ITEMS && icount.saturating_mul(16) <= c.remaining(),
        DbError::CorruptManifest("icount")
    );
    for _ in 0..icount {
        state.apply_edit(VersionEdit::CreateIndex(decode_index_def(c)?))?;
    }
    state.sidx_segments = decode_map(c, Some(sidx_count), 44, "sidx_count", |c| {
        let m = decode_sidx_meta(c)?;
        Ok((m.sidx_id, m))
    })?;
    if !c.is_empty() {
        let saved_next_iid = c.u32("next_index_id")?;
        state.next_index_id = state.next_index_id.max(saved_next_iid);
    }
    Ok(state)
}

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
    if slot.slot_index > 1 || slot.generation == 0 {
        return Err(DbError::InvalidArgument("invalid superblock slot or gen"));
    }
    let offset = u64::from(slot.slot_index) * (SUPERBLOCK_SLOT_LEN as u64);
    file.write_all_at(offset, &slot.encode())?;
    Ok(())
}

/// Preallocates `CURRENT` to 8,192 bytes, writes `initial_slot`, syncs file data, and syncs dir.
pub(crate) fn bootstrap_current_file_opt_sync(
    vfs: &dyn StoreVfs,
    initial_slot: &SuperblockSlot,
    sync: bool,
) -> Result<Box<dyn StoreFile>, DbError> {
    let file = vfs.create_file(CURRENT_FILE_NAME)?;
    file.set_len(SUPERBLOCK_FILE_LEN as u64)?;
    write_superblock_slot(file.as_ref(), initial_slot)?;
    if sync {
        file.sync_data()?;
        vfs.sync_dir()?;
    }
    Ok(file)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn bootstrap_current_file(
    vfs: &dyn StoreVfs,
    initial_slot: &SuperblockSlot,
) -> Result<Box<dyn StoreFile>, DbError> {
    bootstrap_current_file_opt_sync(vfs, initial_slot, true)
}

fn hash_file_range(file: &dyn ReadAt, end: u64, crc: &mut Crc32c) -> Result<(), DbError> {
    let mut buf = vec_zeroed(WAL_BLOCK_SIZE)?;
    let mut pos = 0u64;
    while pos < end {
        let take = ((end - pos).min(WAL_BLOCK_SIZE as u64)) as usize;
        file.read_exact_at(pos, &mut buf[..take])?;
        crc.update(&buf[..take]);
        pos += take as u64;
    }
    Ok(())
}

struct PrefixReadAt<'a>(&'a dyn ReadAt, u64);
impl ReadAt for PrefixReadAt<'_> {
    #[inline]
    fn len(&self) -> u64 {
        self.0.len().min(self.1)
    }
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), crate::host::IoError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(crate::host::IoError::UnexpectedEof)?;
        if end > self.1 {
            return Err(crate::host::IoError::UnexpectedEof);
        }
        self.0.read_exact_at(offset, buf)
    }
}

pub(crate) struct ManifestReplay {
    pub log: Option<ManifestLog>,
    pub state: CatalogState,
    #[cfg_attr(not(test), allow(dead_code))]
    pub had_torn_tail: bool,
}

pub(crate) struct ManifestCheckpoint {
    valid_len: u64,
    prefix_crc: Crc32c,
    state: CatalogState,
}

pub(crate) struct ManifestLog {
    writer: BlockLogWriter,
    manifest_id: SegmentId,
    prefix_crc: Crc32c,
    state: CatalogState,
}

impl ManifestLog {
    pub(crate) fn create_snapshot_unsynced(
        vfs: &dyn StoreVfs,
        manifest_id: SegmentId,
        initial_state: &CatalogState,
    ) -> Result<(Self, u64, u32), DbError> {
        let name = SegmentKind::Manifest.file_name(manifest_id);
        let mut log = Self {
            writer: BlockLogWriter::create(vfs, &name, manifest_id)?,
            manifest_id,
            prefix_crc: Crc32c::new(),
            state: initial_state.clone(),
        };
        let (valid_len, crc_masked) =
            log.append_edits(&[VersionEdit::Snapshot(initial_state.clone())])?;
        Ok((log, valid_len, crc_masked))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn bootstrap(
        vfs: &dyn StoreVfs,
        manifest_id: SegmentId,
        initial_state: &CatalogState,
    ) -> Result<(Self, u64, u32), DbError> {
        let (log, valid_len, crc_masked) =
            Self::create_snapshot_unsynced(vfs, manifest_id, initial_state)?;
        log.sync_data()?;
        vfs.sync_dir()?;
        Ok((log, valid_len, crc_masked))
    }

    pub(crate) fn open_at_checkpoint(
        vfs: &dyn StoreVfs,
        manifest_id: SegmentId,
        expected_valid_len: u64,
        expected_prefix_crc: u32,
        read_only: bool,
    ) -> Result<ManifestReplay, DbError> {
        let name = SegmentKind::Manifest.file_name(manifest_id);
        let (ro_h, rw_h) = if read_only {
            (Some(vfs.open_read_only(&name)?), None)
        } else {
            (None, Some(vfs.open_file(&name)?))
        };
        let reader: &dyn ReadAt = ro_h.as_deref().unwrap_or_else(|| rw_h.as_deref().unwrap());
        let file_len = reader.len();
        ensure!(
            file_len >= expected_valid_len,
            DbError::CorruptManifest("MANIFEST too short")
        );
        let mut prefix_crc = Crc32c::new();
        hash_file_range(reader, expected_valid_len, &mut prefix_crc)?;
        ensure!(
            mask_crc32c(prefix_crc.finalize()) == expected_prefix_crc,
            DbError::ChecksumMismatch("MANIFEST prefix CRC")
        );
        let scan = scan_block_log(
            &PrefixReadAt(reader, expected_valid_len),
            manifest_id,
            false,
        )
        .map_err(|e| match e {
            DbError::CorruptWalInterior(m) => DbError::CorruptManifest(m),
            other => other,
        })?;
        ensure!(
            scan.valid_len == expected_valid_len,
            DbError::CorruptManifest("MANIFEST boundary mismatch")
        );
        let (mut state, mut saw_snap) = (CatalogState::default(), false);
        for (idx, (payload, _)) in scan.records.into_iter().enumerate() {
            for (ei, edit) in VersionEdit::decode_batch(&payload)?.into_iter().enumerate() {
                if idx == 0 && ei == 0 {
                    ensure!(
                        matches!(edit, VersionEdit::Snapshot(_)),
                        DbError::CorruptManifest("missing Snapshot")
                    );
                    saw_snap = true;
                }
                state.apply_edit(edit)?;
            }
        }
        ensure!(saw_snap, DbError::CorruptManifest("no baseline Snapshot"));

        let had_torn_tail = file_len > expected_valid_len;
        let log = if let Some(file) = rw_h {
            let mut writer = BlockLogWriter::open_append(file, manifest_id, expected_valid_len)?;
            if had_torn_tail {
                writer.truncate_to(expected_valid_len)?;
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
            had_torn_tail,
        })
    }

    /// Captures a rollback checkpoint before appending uncommitted manifest edits.
    pub(crate) fn checkpoint(&self) -> ManifestCheckpoint {
        ManifestCheckpoint {
            valid_len: self.writer.len(),
            prefix_crc: self.prefix_crc,
            state: self.state.clone(),
        }
    }

    /// Rolls back uncommitted manifest edits on clean `CURRENT` write `ENOSPC`.
    pub(crate) fn rollback(&mut self, ckpt: ManifestCheckpoint) -> Result<(), DbError> {
        self.writer.truncate_to(ckpt.valid_len)?;
        self.prefix_crc = ckpt.prefix_crc;
        self.state = ckpt.state;
        Ok(())
    }

    /// Appends a batch of [`VersionEdit`]s, updates in-memory [`CatalogState`], and returns
    /// `(new_valid_len, new_masked_prefix_crc)`.
    pub(crate) fn append_edits(&mut self, edits: &[VersionEdit]) -> Result<(u64, u32), DbError> {
        if edits.is_empty() {
            return Ok((self.writer.len(), self.prefix_crc_masked()));
        }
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
    const fn prefix_crc_masked(&self) -> u32 {
        mask_crc32c(self.prefix_crc.finalize())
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
    use alloc::vec;

    impl ManifestLog {
        const fn state(&self) -> &CatalogState {
            &self.state
        }
    }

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

        let mut s2 = s1;
        s2.slot_index = s1.next_slot_index();
        s2.generation = 2;
        write_superblock_slot(cur.as_ref(), &s2).unwrap();
        cur.sync_data().unwrap();
        assert_eq!(read_superblock_quorum(cur.as_ref()).unwrap(), s2);

        let mut raw = vfs.raw_bytes(CURRENT_FILE_NAME).unwrap();
        raw[SUPERBLOCK_SLOT_LEN + 100] ^= 0xFF;
        vfs.overwrite_raw(CURRENT_FILE_NAME, raw.clone());
        assert_eq!(read_superblock_quorum(cur.as_ref()).unwrap(), s1);

        raw[100] ^= 0xFF;
        vfs.overwrite_raw(CURRENT_FILE_NAME, raw);
        assert!(matches!(
            read_superblock_quorum(cur.as_ref()),
            Err(DbError::CorruptSuperblock(_))
        ));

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
    fn manifest_snapshot_delta_future_tag_skip_torn_tail_and_oom_bounds() {
        let vfs = MemStoreVfs::new();
        let init = CatalogState {
            next_table_id: 1,
            next_index_id: 1,
            min_live_wal_id: 3,
            ..CatalogState::default()
        };
        let (mut mlog, init_len, init_crc) = ManifestLog::bootstrap(&vfs, 1, &init).unwrap();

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
            bound_sidx_id: 0,
            deleted_bitmap: vec![0x01],
        };
        let vmeta = VLogFileMeta {
            vlog_id: 6,
            total_bytes: 8192,
            dead_bytes: 512,
        };
        let (len2, crc2) = mlog
            .append_edits(&[
                VersionEdit::CreateTable(tdef),
                VersionEdit::AddSegment(seg),
                VersionEdit::AddVLog(vmeta),
                VersionEdit::UpdateSegmentDeletes(5, vec![0x03]),
                VersionEdit::SetMinLiveWal(4),
            ])
            .unwrap();
        mlog.sync_data().unwrap();
        let expected_state = mlog.state().clone();

        // Append torn garbage at EOF of MANIFEST-1 and verify open_at_checkpoint truncates cleanly.
        let mname = SegmentKind::Manifest.file_name(1);
        let mut raw = vfs.raw_bytes(&mname).unwrap();
        assert_eq!(raw.len() as u64, len2);
        raw.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01]);
        vfs.overwrite_raw(&mname, raw);

        let replay = ManifestLog::open_at_checkpoint(&vfs, 1, len2, crc2, false).unwrap();
        assert!(replay.had_torn_tail);
        assert_eq!(replay.state, expected_state);
        assert_eq!(vfs.raw_bytes(&mname).unwrap().len() as u64, len2);

        // Corrupt prefix CRC rejected.
        assert!(matches!(
            ManifestLog::open_at_checkpoint(&vfs, 1, init_len, init_crc ^ 1, true),
            Err(DbError::ChecksumMismatch(_))
        ));

        // Snapshot rollover + rollback test.
        let mut mlog = replay.log.unwrap();
        let ckpt = mlog.checkpoint();
        let (len3, _) = mlog
            .append_edits(&[VersionEdit::RetireSegment(5, 12)])
            .unwrap();
        assert!(len3 > len2);
        mlog.rollback(ckpt).unwrap();
        assert_eq!(mlog.state(), &expected_state);
        assert_eq!(vfs.raw_bytes(&mname).unwrap().len() as u64, len2);

        // Retire + ClearRetiredBefore.
        let (len4, crc4) = mlog
            .append_edits(&[
                VersionEdit::RetireSegment(5, 12),
                VersionEdit::RetireVLog(6, 15),
                VersionEdit::ClearRetiredBefore(13),
            ])
            .unwrap();
        assert_eq!(
            mlog.state().retired_files,
            vec![(15, SegmentKind::VLog.file_name(6))]
        );
        let replay3 = ManifestLog::open_at_checkpoint(&vfs, 1, len4, crc4, true).unwrap();
        assert_eq!(replay3.state, *mlog.state());

        // Reject retired_files OOM bomb and non-segment retired filenames ("CURRENT").
        let mut bomb = Vec::new();
        push_le!(bomb, 1u32, 1u64, 0u64, 0u32, 0u32, 0u32, 1_000_000u32);
        let mut bc = LeCursor::new(&bomb, DbError::CorruptManifest);
        assert!(matches!(
            decode_catalog_state(&mut bc),
            Err(DbError::CorruptManifest(_))
        ));

        let mut bad_ret = Vec::new();
        push_le!(bad_ret, 1u32, 1u64, 0u64, 0u32, 0u32, 0u32, 1u32, 1u64);
        push_len_bytes(&mut bad_ret, b"CURRENT", false, DbError::OutOfMemory).unwrap();
        let mut rc = LeCursor::new(&bad_ret, DbError::CorruptManifest);
        assert!(matches!(
            decode_catalog_state(&mut rc),
            Err(DbError::CorruptManifest(_))
        ));

        // Ignorable future tag skipped; unknown mandatory rejected.
        let mut batch_bytes = Vec::new();
        VersionEdit::encode_batch(&[VersionEdit::SetMinLiveWal(9)], &mut batch_bytes).unwrap();
        batch_bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        push_le!(batch_bytes, 0x8001u16, 5u32);
        batch_bytes.extend_from_slice(b"hello");
        assert_eq!(
            VersionEdit::decode_batch(&batch_bytes).unwrap(),
            vec![VersionEdit::SetMinLiveWal(9)]
        );
        let mut bad_batch = Vec::new();
        VersionEdit::encode_batch(&[], &mut bad_batch).unwrap();
        bad_batch[8..12].copy_from_slice(&1u32.to_le_bytes());
        push_le!(bad_batch, 0x007Fu16, 0u32);
        assert!(matches!(
            VersionEdit::decode_batch(&bad_batch),
            Err(DbError::CorruptManifest(_))
        ));
    }

    #[test]
    fn manifest_indexes_sidx_cascades_and_m42a_wire_compat() {
        use crate::ops::store::IndexKind;
        // 0 indexes + 0 sidx segments produces the exact M4.2a header zeros (next_tid, min_wal, 0u32, 0u32, 4x0u32).
        let empty = CatalogState {
            next_table_id: 1,
            next_index_id: 1,
            min_live_wal_id: 3,
            ..CatalogState::default()
        };
        let mut raw = Vec::new();
        encode_catalog_state(&empty, &mut raw).unwrap();
        assert_eq!(raw.len(), 36);
        assert_eq!(&raw[12..20], &[0u8; 8]);
        let mut c = LeCursor::new(&raw, DbError::CorruptManifest);
        assert_eq!(decode_catalog_state(&mut c).unwrap(), empty);

        let tbl = TableDef {
            table_id: 1,
            name: String::from("docs"),
            columns: alloc::vec![
                ColumnSpec {
                    name: String::from("id"),
                    logical_type: LogicalType::Int64,
                    nullable: false
                },
                ColumnSpec {
                    name: String::from("email"),
                    logical_type: LogicalType::Utf8,
                    nullable: true
                },
                ColumnSpec {
                    name: String::from("body"),
                    logical_type: LogicalType::Utf8,
                    nullable: true
                },
            ],
            pk_cols: alloc::vec![0],
        };
        let uidx = IndexDef {
            index_id: 1,
            table_id: 1,
            name: String::from("idx_email"),
            cols: alloc::vec![1],
            kind: IndexKind::Unique,
            col_weights: Vec::new(),
        };
        let sidx = IndexDef {
            index_id: 2,
            table_id: 1,
            name: String::from("idx_body"),
            cols: alloc::vec![2],
            kind: IndexKind::Search,
            col_weights: alloc::vec![16],
        };
        let sty = StySegmentMeta {
            seg_id: 10,
            table_id: 1,
            level: 0,
            row_count: 5,
            min_user_key: alloc::vec![1],
            max_user_key: alloc::vec![5],
            min_seq: 1,
            max_seq: 5,
            bound_sidx_id: 20,
            deleted_bitmap: Vec::new(),
        };
        let smeta = SidxSegmentMeta {
            sidx_id: 20,
            bound_sty_id: 10,
            table_id: 1,
            index_id: 2,
            doc_count: 5,
            min_seq: 1,
            max_seq: 5,
        };
        let edits = alloc::vec![
            VersionEdit::CreateTable(tbl),
            VersionEdit::CreateIndex(uidx),
            VersionEdit::CreateIndex(sidx),
            VersionEdit::AddSegment(sty),
            VersionEdit::AddSidx(smeta),
        ];
        let mut enc = Vec::new();
        VersionEdit::encode_batch(&edits, &mut enc).unwrap();
        assert_eq!(VersionEdit::decode_batch(&enc).unwrap(), edits);

        let mut st = empty;
        for e in edits {
            st.apply_edit(e).unwrap();
        }
        assert_eq!(st.indexes.len(), 2);
        assert_eq!(st.sidx_segments.len(), 1);
        assert_eq!(st.segments[&10].bound_sidx_id, 20);
        assert!(is_retirable_segment(&SegmentKind::Search.file_name(20)));

        // Roundtrip CatalogState snapshot with indexes + sidx_segments.
        let mut snap = Vec::new();
        encode_catalog_state(&st, &mut snap).unwrap();
        let mut sc = LeCursor::new(&snap, DbError::CorruptManifest);
        assert_eq!(decode_catalog_state(&mut sc).unwrap(), st);

        // RetireSegment cascades bound SidxSegmentMeta; DropTable cascades remaining indexes + sidx.
        let mut st_ret = st.clone();
        st_ret
            .apply_edit(VersionEdit::RetireSegment(10, 9))
            .unwrap();
        assert!(st_ret.sidx_segments.is_empty());
        assert!(
            st_ret
                .retired_files
                .contains(&(9, SegmentKind::Search.file_name(20)))
        );

        st.apply_edit(VersionEdit::DropTable(1, 12)).unwrap();
        assert!(st.indexes.is_empty() && st.index_names.is_empty() && st.sidx_segments.is_empty());
        assert!(
            st.retired_files
                .contains(&(12, SegmentKind::Search.file_name(20)))
        );
        // P0-1: Snapshot preserves next_index_id even after all indexes are dropped!
        let mut snap2 = Vec::new();
        encode_catalog_state(&st, &mut snap2).unwrap();
        let mut sc2 = LeCursor::new(&snap2, DbError::CorruptManifest);
        let decoded2 = decode_catalog_state(&mut sc2).unwrap();
        assert_eq!(decoded2.next_index_id, 3);
        assert_eq!(decoded2, st);
    }
}
