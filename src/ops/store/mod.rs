//! Embedded ACID/MVCC directory database (`.dbsty/` v1.0) built over [`crate::host::StoreVfs`]
//! and `.sty` columnar segments.
//!
//! All modules enforce `#![forbid(unsafe_code)]`, `#![no_std] + alloc`, zero ambient OS I/O or
//! mutable globals, checked arithmetic, and `wasm32`-safe fallible allocations.

#![forbid(unsafe_code)]

pub(crate) mod btree;
pub mod db;
#[allow(dead_code)] // Re-exports/helpers used by W3 query seam & tests.
pub(crate) mod manifest;
#[cfg(feature = "query-core")]
pub mod query;
#[allow(dead_code)]
pub(crate) mod vlog;
#[allow(dead_code)]
pub(crate) mod wal;
#[allow(dead_code)]
pub(crate) mod wire;

pub use db::{DbEngine, MaintenanceStepper, OptimisticTx, ReadTx, RowIter, WriteTx};
#[cfg(feature = "query-core")]
pub use query::{DbTableSource, attach_db_tables};

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::formats::sty::StyError;
use crate::host::IoError;
use crate::model::columnar::LogicalType;

/// Stable 32-bit identifier for a table in the database catalog.
pub type TableId = u32;

/// Monotonic 64-bit transaction identifier.
pub type TxId = u64;

/// Monotonic 64-bit MVCC commit sequence number.
pub type CommitSeq = u64;

/// Monotonic 64-bit file and segment identifier within a `.dbsty/` directory.
pub type SegmentId = u64;

/// Zero-based page index inside an `INDEX-*.idx` file.
pub type PageId = u64;

/// Commit durability policy controlling whether foreground commits flush the WAL before returning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Durability {
    /// Sync VLog and WAL data to durable storage before acknowledging a commit.
    Immediate,
    /// Append to WAL without invoking `sync_data()` on each commit.
    Buffered,
}

/// Lifecycle and health state of an open database engine instance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum EngineState {
    /// Open and accepting read and write transactions.
    #[default]
    Ready,
    /// Open strictly read-only without acquiring `LOCK` or mutating files.
    ReadOnly,
    /// A durability barrier (`sync_data` or `sync_dir`) failed; commits are rejected until reopen.
    IoPoisoned,
    /// Closed cleanly after persisting a shutdown superblock slot.
    Closed,
}

/// Specification of a single column within a [`TableDef`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnSpec {
    /// Column name (unique within its table).
    pub name: String,
    /// Column logical type.
    pub logical_type: LogicalType,
    /// Whether `NULL` values are permitted in this column.
    pub nullable: bool,
}

/// Schema definition for a table registered in the `.dbsty/` catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableDef {
    /// Stable catalog identifier assigned at table creation.
    pub table_id: TableId,
    /// Unique table name within the database catalog.
    pub name: String,
    /// Ordered table column definitions.
    pub columns: Vec<ColumnSpec>,
    /// Non-empty list of column indices into `columns` forming the primary key.
    pub pk_cols: Vec<usize>,
}

impl TableDef {
    /// Validates structural invariants of this table definition.
    pub fn validate(&self) -> Result<(), DbError> {
        if self.name.is_empty() || self.name.len() > u16::MAX as usize {
            return Err(DbError::InvalidArgument("invalid table name length"));
        }
        if self.columns.is_empty() || self.columns.len() > wire::MAX_TABLE_COLUMNS {
            return Err(DbError::InvalidArgument("invalid table column count"));
        }
        if self.pk_cols.is_empty() || self.pk_cols.len() > self.columns.len() {
            return Err(DbError::InvalidArgument("invalid primary key column list"));
        }
        for (i, col) in self.columns.iter().enumerate() {
            if col.name.is_empty() || col.name.len() > u16::MAX as usize {
                return Err(DbError::InvalidArgument("invalid column name length"));
            }
            if self.columns[..i].iter().any(|prev| prev.name == col.name) {
                return Err(DbError::InvalidArgument("duplicate column name in table"));
            }
        }
        for (i, &pk) in self.pk_cols.iter().enumerate() {
            if pk >= self.columns.len() {
                return Err(DbError::InvalidArgument(
                    "primary key column index out of bounds",
                ));
            }
            if self.pk_cols[..i].contains(&pk) {
                return Err(DbError::InvalidArgument(
                    "duplicate primary key column index",
                ));
            }
        }
        Ok(())
    }
}

/// Configuration options for opening or bootstrapping a `.dbsty/` database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbOptions {
    /// Create a fresh database if the store directory is empty.
    pub create_if_missing: bool,
    /// Open in read-only mode without acquiring `LOCK` or modifying files.
    pub read_only: bool,
    /// Foreground commit durability mode.
    pub durability: Durability,
    /// Deterministic seed used to derive `db_uuid` on database creation.
    pub init_seed: u64,
    /// Base-2 exponent of B+Tree page size (`12..=14`; default `14` = 16 KiB).
    pub page_size_exp: u8,
    /// MemTable byte threshold triggering a flush into an immutable `.sty` segment.
    pub memtable_flush_bytes: usize,
    /// WAL byte threshold triggering a CoW checkpoint.
    pub wal_checkpoint_bytes: u64,
    /// Row payload byte threshold above which values are separated into `VLOG-*.vlg`.
    pub vlog_threshold_bytes: usize,
    /// Maximum size of a single `VLOG-*.vlg` segment before rolling over.
    pub vlog_rollover_bytes: u64,
    /// Maximum size of a `MANIFEST-*.mnf` log before compacting into a fresh snapshot.
    pub manifest_rollover_bytes: u64,
    /// Number of L0 `.sty` segments triggering leveled compaction.
    pub l0_compaction_trigger: usize,
    /// Minimum commit sequence retained for historical snapshots (`0` keeps only active snapshots).
    pub history_retention_seq: CommitSeq,
    /// Inline maintenance pacing multiplier (`0` disables automatic stepping on commit).
    pub auto_maintenance_mult: usize,
}

impl DbOptions {
    /// Returns default options for opening or creating a read-write database.
    #[must_use]
    pub const fn read_write() -> Self {
        Self {
            create_if_missing: true,
            read_only: false,
            durability: Durability::Immediate,
            init_seed: 0,
            page_size_exp: wire::DEFAULT_PAGE_SIZE_EXP,
            memtable_flush_bytes: 8 * 1024 * 1024,
            wal_checkpoint_bytes: 32 * 1024 * 1024,
            vlog_threshold_bytes: 1024,
            vlog_rollover_bytes: 256 * 1024 * 1024,
            manifest_rollover_bytes: 16 * 1024 * 1024,
            l0_compaction_trigger: 4,
            history_retention_seq: 0,
            auto_maintenance_mult: 4,
        }
    }

    /// Returns default options for opening an existing database strictly read-only.
    #[must_use]
    pub const fn read_only() -> Self {
        let mut opts = Self::read_write();
        opts.create_if_missing = false;
        opts.read_only = true;
        opts
    }

    /// Validates option bounds before opening or bootstrapping a database.
    pub fn validate(&self) -> Result<(), DbError> {
        if !(wire::MIN_PAGE_SIZE_EXP..=wire::MAX_PAGE_SIZE_EXP).contains(&self.page_size_exp) {
            return Err(DbError::InvalidArgument(
                "page_size_exp must be between 12 and 14",
            ));
        }
        if self.read_only && self.create_if_missing {
            return Err(DbError::InvalidArgument(
                "read_only and create_if_missing cannot both be true",
            ));
        }
        Ok(())
    }
}

impl Default for DbOptions {
    #[inline]
    fn default() -> Self {
        Self::read_write()
    }
}

/// Error returned by `.dbsty/` storage, recovery, verification, and catalog operations.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DbError {
    /// Underlying virtual filesystem or file I/O error.
    Io(IoError),
    /// Error from the underlying `.sty` columnar segment reader or writer.
    Sty(StyError),
    /// Exclusive writer lock (`LOCK`) is currently held by another handle.
    Locked,
    /// Mutation attempted on a read-only database handle.
    ReadOnly,
    /// A durability sync barrier failed; engine is poisoned until reopened.
    IoPoisoned,
    /// Requested table, database, or resource was not found.
    NotFound(String),
    /// Table or resource with the same name already exists.
    AlreadyExists(String),
    /// Caller supplied an invalid argument or option.
    InvalidArgument(&'static str),
    /// Segment filename violated the flat `^[A-Za-z0-9._-]{1,32}$` contract.
    InvalidSegmentName(String),
    /// `CURRENT` superblock structure, magic, version, or quorum is invalid.
    CorruptSuperblock(&'static str),
    /// Both `CURRENT` superblock slots are valid with identical generation numbers.
    SplitSuperblockGeneration(u64),
    /// `MANIFEST-*.mnf` record framing or payload is corrupt.
    CorruptManifest(&'static str),
    /// Interior or non-final `WAL-*.wal` corruption detected during recovery.
    CorruptWalInterior(&'static str),
    /// `VLOG-*.vlg` frame header, alignment, key binding, or payload is corrupt.
    CorruptVLog(&'static str),
    /// `INDEX-*.idx` CoW B+Tree page or structure is corrupt.
    CorruptIndex(&'static str),
    /// A live segment referenced by the manifest is missing from the directory.
    MissingLiveSegment(String),
    /// Masked Castagnoli CRC32C checksum mismatch.
    ChecksumMismatch(&'static str),
    /// Row or payload did not match the expected table schema.
    SchemaMismatch(String),
    /// Memory allocation failed or wire size exceeded bounds.
    OutOfMemory,
    /// Operation was cancelled via [`crate::host::CancelToken`].
    Cancelled,
}

impl fmt::Display for DbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "dbsty I/O error: {e}"),
            Self::Sty(e) => write!(f, "dbsty segment error: {e}"),
            Self::Locked => f.write_str("dbsty database is locked by another writer"),
            Self::ReadOnly => f.write_str("dbsty database is open read-only"),
            Self::IoPoisoned => f.write_str("dbsty engine is I/O poisoned after sync failure"),
            Self::NotFound(m) => write!(f, "dbsty not found: {m}"),
            Self::AlreadyExists(m) => write!(f, "dbsty already exists: {m}"),
            Self::InvalidArgument(m) => write!(f, "dbsty invalid argument: {m}"),
            Self::InvalidSegmentName(m) => write!(f, "dbsty invalid segment name: {m}"),
            Self::CorruptSuperblock(m) => write!(f, "dbsty corrupt superblock: {m}"),
            Self::SplitSuperblockGeneration(g) => {
                write!(f, "dbsty split superblock generation {g}")
            }
            Self::CorruptManifest(m) => write!(f, "dbsty corrupt manifest: {m}"),
            Self::CorruptWalInterior(m) => write!(f, "dbsty corrupt WAL: {m}"),
            Self::CorruptVLog(m) => write!(f, "dbsty corrupt VLog: {m}"),
            Self::CorruptIndex(m) => write!(f, "dbsty corrupt index: {m}"),
            Self::MissingLiveSegment(m) => write!(f, "dbsty missing live segment: {m}"),
            Self::ChecksumMismatch(m) => write!(f, "dbsty checksum mismatch: {m}"),
            Self::SchemaMismatch(m) => write!(f, "dbsty schema mismatch: {m}"),
            Self::OutOfMemory => f.write_str("dbsty out of memory"),
            Self::Cancelled => f.write_str("dbsty operation cancelled"),
        }
    }
}

impl core::error::Error for DbError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Sty(e) => Some(e),
            _ => None,
        }
    }
}

impl From<IoError> for DbError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}

impl From<StyError> for DbError {
    #[inline]
    fn from(err: StyError) -> Self {
        match err {
            StyError::OutOfMemory => Self::OutOfMemory,
            StyError::Cancelled => Self::Cancelled,
            other => Self::Sty(other),
        }
    }
}

/// Error returned by write and optimistic transactions.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TxError {
    /// Optimistic transaction conflicted with a concurrent committed write.
    WriteConflict,
    /// Engine entered [`EngineState::IoPoisoned`] after a durability failure.
    IoPoisoned,
    /// Mutation attempted on a read-only database.
    ReadOnly,
    /// Underlying database or storage error.
    Db(DbError),
}

impl fmt::Display for TxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WriteConflict => f.write_str("transaction write conflict"),
            Self::IoPoisoned => f.write_str("engine is I/O poisoned"),
            Self::ReadOnly => f.write_str("database is read-only"),
            Self::Db(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for TxError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Db(e) => Some(e),
            _ => None,
        }
    }
}

impl From<DbError> for TxError {
    #[inline]
    fn from(err: DbError) -> Self {
        match err {
            DbError::IoPoisoned => Self::IoPoisoned,
            DbError::ReadOnly => Self::ReadOnly,
            other => Self::Db(other),
        }
    }
}

/// Per-table summary included in [`DbStatus`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableStatus {
    /// Table schema definition.
    pub def: TableDef,
    /// Number of live `.sty` segments belonging to this table.
    pub segment_count: usize,
    /// Estimated live row count for this table.
    pub row_count_estimate: u64,
}

/// Point-in-time diagnostic snapshot of a `.dbsty/` database.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DbStatus {
    /// Immutable 128-bit database instance identifier.
    pub db_uuid: [u8; 16],
    /// Current engine lifecycle state.
    pub state: EngineState,
    /// Active superblock generation counter.
    pub generation: u64,
    /// Highest commit sequence durably folded into checkpointed index and `.sty` segments.
    pub checkpoint_commit_seq: CommitSeq,
    /// Highest committed MVCC sequence visible to new readers.
    pub published_commit_seq: CommitSeq,
    /// Number of currently pinned reader snapshots.
    pub active_snapshots: usize,
    /// Lowest sequence pinned by an active reader snapshot, if any.
    pub min_active_snapshot_seq: Option<CommitSeq>,
    /// Estimated total live rows across all tables.
    pub live_rows_estimate: u64,
    /// Per-table status entries.
    pub tables: Vec<TableStatus>,
    /// Number of live `.sty` columnar segments.
    pub live_sty_segments: usize,
    /// Number of live `.wal` log segments.
    pub live_wal_segments: usize,
    /// Number of live `.vlg` value-log segments.
    pub live_vlog_segments: usize,
    /// Total allocated pages in the active `INDEX-*.idx` file.
    pub index_allocated_pages: u64,
    /// Sum of total bytes across live `.vlg` segments.
    pub vlog_total_bytes: u64,
    /// Sum of dead bytes across live `.vlg` segments eligible for GC.
    pub vlog_dead_bytes: u64,
}

/// Counters produced by incremental maintenance, flush, checkpoint, or compaction steps.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactStats {
    /// Number of rows flushed from MemTable into `.sty` segments.
    pub flushed_rows: u64,
    /// Number of `.sty` segments merged during compaction.
    pub merged_segments: usize,
    /// Number of CoW B+Tree pages reclaimed back to the free bitmap.
    pub reclaimed_pages: u64,
    /// Number of live VLog value bytes relocated during GC.
    pub vlog_relocated_bytes: u64,
    /// Number of retired files unlinked from the store directory.
    pub unlinked_files: usize,
}

/// Summary report returned by full database integrity verification.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerifyReport {
    /// Verified superblock generation number.
    pub generation: u64,
    /// Count of verified live `.sty` segments.
    pub verified_sty_segments: usize,
    /// Count of verified live `.vlg` segments.
    pub verified_vlog_segments: usize,
    /// Count of reachable verified pages in `INDEX-*.idx`.
    pub verified_index_pages: u64,
    /// Count of free pages accounted for in `INDEX-*.idx`.
    pub free_index_pages: u64,
    /// Count of live tables in the catalog.
    pub live_tables: usize,
}

/// Canonical filename for the advisory writer lock file.
#[allow(dead_code)]
pub(crate) const LOCK_FILE_NAME: &str = "LOCK";

/// Canonical filename for the 8 KiB dual-slot ping-pong superblock.
#[allow(dead_code)]
pub(crate) const CURRENT_FILE_NAME: &str = "CURRENT";

/// Classification of canonical `.dbsty/` segment filenames.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SegmentKind {
    Manifest,
    Wal,
    VLog,
    Index,
    Sty,
    Search,
}

/// Validates a flat `.dbsty/` segment name (`1..=32` ASCII `[A-Za-z0-9._-]`, no path traversal).
#[allow(dead_code)]
pub(crate) fn validate_segment_name(name: &str) -> Result<(), DbError> {
    if name.is_empty()
        || name.len() > 32
        || name == "."
        || name == ".."
        || name.starts_with('.')
        || name.contains("..")
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(DbError::InvalidSegmentName(String::from(name)));
    }
    Ok(())
}

/// Formats the canonical manifest filename `MANIFEST-{id:016x}.mnf`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn seg_name_manifest(id: SegmentId) -> String {
    format!("MANIFEST-{id:016x}.mnf")
}

/// Formats the canonical WAL filename `WAL-{id:016x}.wal`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn seg_name_wal(id: SegmentId) -> String {
    format!("WAL-{id:016x}.wal")
}

/// Formats the canonical VLog filename `VLOG-{id:016x}.vlg`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn seg_name_vlog(id: SegmentId) -> String {
    format!("VLOG-{id:016x}.vlg")
}

/// Formats the canonical CoW B+Tree index filename `INDEX-{id:016x}.idx`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn seg_name_index(id: SegmentId) -> String {
    format!("INDEX-{id:016x}.idx")
}

/// Formats the canonical `.sty` columnar segment filename `SEG-{id:016x}.sty`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn seg_name_sty(id: SegmentId) -> String {
    format!("SEG-{id:016x}.sty")
}

/// Parses a canonical numbered segment filename into its `(SegmentKind, SegmentId)`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn parse_segment_name(name: &str) -> Option<(SegmentKind, SegmentId)> {
    const SPECS: &[(&str, &str, SegmentKind)] = &[
        ("MANIFEST-", ".mnf", SegmentKind::Manifest),
        ("WAL-", ".wal", SegmentKind::Wal),
        ("VLOG-", ".vlg", SegmentKind::VLog),
        ("INDEX-", ".idx", SegmentKind::Index),
        ("SEG-", ".sty", SegmentKind::Sty),
        ("SRCH-", ".sidx", SegmentKind::Search),
    ];
    for &(prefix, suffix, kind) in SPECS {
        if let Some(hex) = name
            .strip_prefix(prefix)
            .and_then(|rest| rest.strip_suffix(suffix))
            && hex.len() == 16
            && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            && let Ok(id) = u64::from_str_radix(hex, 16)
        {
            return Some((kind, id));
        }
    }
    None
}

#[cfg(test)]
pub(crate) mod test_vfs {
    use alloc::boxed::Box;
    use alloc::collections::BTreeMap;
    use alloc::string::String;
    use alloc::sync::Arc;
    use alloc::vec::Vec;

    use crate::host::{IoError, ReadAt, StoreFile, StoreLock, StoreVfs, SyncLock, WriteAt};

    #[derive(Default)]
    struct MemState {
        files: BTreeMap<String, Vec<u8>>,
        locked: bool,
        sync_data_count: usize,
        sync_dir_count: usize,
    }

    /// Minimal `no_std + alloc` in-memory [`StoreVfs`] for unit tests (Miri & wasm32 safe).
    #[derive(Clone)]
    pub(crate) struct MemStoreVfs {
        state: Arc<SyncLock<MemState>>,
    }

    impl MemStoreVfs {
        pub(crate) fn new() -> Self {
            Self {
                state: Arc::new(SyncLock::new(MemState::default())),
            }
        }

        pub(crate) fn raw_bytes(&self, name: &str) -> Option<Vec<u8>> {
            self.state.with(|s| s.files.get(name).cloned())
        }

        pub(crate) fn overwrite_raw(&self, name: &str, data: Vec<u8>) {
            self.state.with(|s| {
                s.files.insert(String::from(name), data);
            });
        }

        pub(crate) fn sync_counts(&self) -> (usize, usize) {
            self.state.with(|s| (s.sync_data_count, s.sync_dir_count))
        }
    }

    struct MemFile {
        name: String,
        state: Arc<SyncLock<MemState>>,
    }

    impl ReadAt for MemFile {
        fn len(&self) -> u64 {
            self.state
                .with(|s| s.files.get(&self.name).map_or(0, |v| v.len() as u64))
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            self.state.with(|s| {
                let data = s.files.get(&self.name).ok_or(IoError::NotFound)?;
                let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
                let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
                let slice = data.get(start..end).ok_or(IoError::UnexpectedEof)?;
                buf.copy_from_slice(slice);
                Ok(())
            })
        }
    }

    impl WriteAt for MemFile {
        fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
            self.state.with(|s| {
                let data = s.files.get_mut(&self.name).ok_or(IoError::NotFound)?;
                let start = usize::try_from(offset).map_err(|_| IoError::InvalidInput)?;
                let end = start.checked_add(buf.len()).ok_or(IoError::InvalidInput)?;
                if end > data.len() {
                    data.resize(end, 0);
                }
                data[start..end].copy_from_slice(buf);
                Ok(buf.len())
            })
        }
    }

    impl StoreFile for MemFile {
        fn set_len(&self, new_len: u64) -> Result<(), IoError> {
            self.state.with(|s| {
                let data = s.files.get_mut(&self.name).ok_or(IoError::NotFound)?;
                let len = usize::try_from(new_len).map_err(|_| IoError::InvalidInput)?;
                data.resize(len, 0);
                Ok(())
            })
        }

        fn sync_data(&self) -> Result<(), IoError> {
            self.state.with(|s| {
                s.sync_data_count += 1;
                Ok(())
            })
        }

        fn sync_all(&self) -> Result<(), IoError> {
            self.sync_data()
        }
    }

    struct MemLock {
        file: MemFile,
    }

    impl ReadAt for MemLock {
        fn len(&self) -> u64 {
            self.file.len()
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            self.file.read_exact_at(offset, buf)
        }
    }

    impl WriteAt for MemLock {
        fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
            self.file.write_at(offset, buf)
        }
    }

    impl StoreFile for MemLock {
        fn set_len(&self, new_len: u64) -> Result<(), IoError> {
            self.file.set_len(new_len)
        }
        fn sync_data(&self) -> Result<(), IoError> {
            self.file.sync_data()
        }
        fn sync_all(&self) -> Result<(), IoError> {
            self.file.sync_all()
        }
    }

    impl StoreLock for MemLock {}

    impl Drop for MemLock {
        fn drop(&mut self) {
            self.file.state.with(|s| s.locked = false);
        }
    }

    impl StoreVfs for MemStoreVfs {
        fn open_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError> {
            self.state.with(|s| {
                if !s.files.contains_key(name) {
                    return Err(IoError::NotFound);
                }
                Ok(Box::new(MemFile {
                    name: String::from(name),
                    state: Arc::clone(&self.state),
                }) as Box<dyn StoreFile>)
            })
        }

        fn open_read_only(&self, name: &str) -> Result<Box<dyn ReadAt>, IoError> {
            self.state.with(|s| {
                if !s.files.contains_key(name) {
                    return Err(IoError::NotFound);
                }
                Ok(Box::new(MemFile {
                    name: String::from(name),
                    state: Arc::clone(&self.state),
                }) as Box<dyn ReadAt>)
            })
        }

        fn create_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError> {
            self.state.with(|s| {
                if s.files.contains_key(name) {
                    return Err(IoError::AlreadyExists);
                }
                s.files.insert(String::from(name), Vec::new());
                Ok(Box::new(MemFile {
                    name: String::from(name),
                    state: Arc::clone(&self.state),
                }) as Box<dyn StoreFile>)
            })
        }

        fn rename(&self, from: &str, to: &str) -> Result<(), IoError> {
            self.state.with(|s| {
                let data = s.files.remove(from).ok_or(IoError::NotFound)?;
                s.files.insert(String::from(to), data);
                Ok(())
            })
        }

        fn remove_file(&self, name: &str) -> Result<(), IoError> {
            self.state.with(|s| {
                s.files.remove(name).ok_or(IoError::NotFound)?;
                Ok(())
            })
        }

        fn read_dir_names(&self) -> Result<Vec<String>, IoError> {
            self.state.with(|s| Ok(s.files.keys().cloned().collect()))
        }

        fn sync_dir(&self) -> Result<(), IoError> {
            self.state.with(|s| {
                s.sync_dir_count += 1;
                Ok(())
            })
        }

        fn try_lock_exclusive(&self, name: &str) -> Result<Box<dyn StoreLock>, IoError> {
            self.state.with(|s| {
                if s.locked {
                    return Err(IoError::WouldBlock);
                }
                s.locked = true;
                s.files.entry(String::from(name)).or_default();
                Ok(Box::new(MemLock {
                    file: MemFile {
                        name: String::from(name),
                        state: Arc::clone(&self.state),
                    },
                }) as Box<dyn StoreLock>)
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_name_validation_and_parsing() {
        for ok in [
            LOCK_FILE_NAME,
            CURRENT_FILE_NAME,
            &seg_name_manifest(1),
            &seg_name_wal(0x00ab_cdef_1234_5678),
            &seg_name_vlog(4),
            &seg_name_index(2),
            &seg_name_sty(9),
        ] {
            validate_segment_name(ok).unwrap();
        }
        for bad in [
            "",
            ".",
            "..",
            ".hidden",
            "a..b",
            "a/b",
            "a\\b",
            "a\0b",
            "C:foo",
            "space name",
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ] {
            assert!(matches!(
                validate_segment_name(bad),
                Err(DbError::InvalidSegmentName(_))
            ));
        }
        assert_eq!(
            parse_segment_name(&seg_name_manifest(42)),
            Some((SegmentKind::Manifest, 42))
        );
        assert_eq!(
            parse_segment_name(&seg_name_wal(0xdead_beef)),
            Some((SegmentKind::Wal, 0xdead_beef))
        );
        assert_eq!(
            parse_segment_name(&seg_name_vlog(7)),
            Some((SegmentKind::VLog, 7))
        );
        assert_eq!(
            parse_segment_name(&seg_name_index(2)),
            Some((SegmentKind::Index, 2))
        );
        assert_eq!(
            parse_segment_name(&seg_name_sty(99)),
            Some((SegmentKind::Sty, 99))
        );
        assert_eq!(parse_segment_name("LOCK"), None);
        assert_eq!(parse_segment_name("WAL-000000000000000Z.wal"), None);
    }

    #[test]
    fn options_and_error_conversions() {
        let rw = DbOptions::read_write();
        rw.validate().unwrap();
        let ro = DbOptions::read_only();
        ro.validate().unwrap();
        let mut bad = rw.clone();
        bad.page_size_exp = 15;
        assert!(bad.validate().is_err());

        assert_eq!(DbError::from(IoError::OutOfMemory), DbError::OutOfMemory);
        assert_eq!(TxError::from(DbError::IoPoisoned), TxError::IoPoisoned);
        assert_eq!(TxError::from(DbError::ReadOnly), TxError::ReadOnly);
    }
}
