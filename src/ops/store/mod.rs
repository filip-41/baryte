//! Embedded ACID/MVCC directory database (`.dbsty/` v1.0) built over [`crate::host::StoreVfs`]
//! and `.sty` columnar segments.
//!
//! All modules enforce `#![forbid(unsafe_code)]`, `#![no_std] + alloc`, zero ambient OS I/O or
//! mutable globals, checked arithmetic, and `wasm32`-safe fallible allocations.

#![forbid(unsafe_code)]

pub(crate) mod btree;
pub(crate) mod db;
pub(crate) mod manifest;
#[cfg(feature = "query-core")]
pub(crate) mod query;
pub(crate) mod sidx;
pub(crate) mod vlog;
pub(crate) mod wal;
pub(crate) mod wire;

pub use db::{DbEngine, OptimisticTx, ReadTx, RowIter, SearchHit, WriteTx};
#[cfg(feature = "query-core")]
pub use query::{DbTableSource, attach_db_tables};
pub use sidx::SearchOptions;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::formats::sty::StyError;
use crate::host::IoError;
use crate::model::columnar::{LogicalType, ScalarValue};

/// Stable 32-bit identifier for a table in the database catalog.
pub type TableId = u32;
/// Stable 32-bit identifier for a secondary or search index in the database catalog.
pub type IndexId = u32;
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

/// Kind of secondary index maintained over a table's columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IndexKind {
    /// Unique B+Tree secondary index (SQL NULL-distinct).
    Unique = 1,
    /// Non-unique B+Tree secondary index.
    Secondary = 2,
    /// Immutable `.sidx` full-text / BM25F / trigram search index.
    Search = 3,
}

impl IndexKind {
    #[must_use]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Unique),
            2 => Some(Self::Secondary),
            3 => Some(Self::Search),
            _ => None,
        }
    }
}

/// Schema definition for a secondary or search index registered in the `.dbsty/` catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexDef {
    /// Stable catalog identifier assigned at index creation.
    pub index_id: IndexId,
    /// Owning table catalog identifier.
    pub table_id: TableId,
    /// Globally unique index name within the database catalog.
    pub name: String,
    /// Non-empty unique column indices into the owning table's columns.
    pub cols: Vec<usize>,
    /// Index kind (`Unique`, `Secondary`, or `Search`).
    pub kind: IndexKind,
    /// Optional per-column BM25F weights (`x16` fixed-point; empty for non-`Search`).
    pub col_weights: Vec<u16>,
}

impl IndexDef {
    /// Validates structural and type invariants of this index against its owning [`TableDef`].
    pub fn validate(&self, table: &TableDef) -> Result<(), DbError> {
        let is_s = self.kind == IndexKind::Search;
        ensure!(
            self.table_id == table.table_id
                && !self.name.is_empty()
                && self.name.len() <= u16::MAX as usize
                && !self.cols.is_empty()
                && self.cols.len() <= table.columns.len()
                && (self.col_weights.is_empty()
                    || (is_s && self.col_weights.len() == self.cols.len())),
            DbError::InvalidArgument("invalid IndexDef")
        );
        for (i, &c) in self.cols.iter().enumerate() {
            ensure!(
                c < table.columns.len() && !self.cols[..i].contains(&c),
                DbError::InvalidArgument("bad index col")
            );
            let col = &table.columns[c];
            if is_s {
                ensure!(
                    !col.name.contains('\0') && col.name.len() < sidx::MAX_SEARCH_FIELD_NAME_BYTES,
                    DbError::InvalidArgument("invalid search column name")
                );
            }
            let ty = col.logical_type.unwrap_dict();
            ensure!(
                if is_s {
                    matches!(ty, LogicalType::Utf8 | LogicalType::Variant)
                } else {
                    is_pk_comparable_type(ty)
                },
                DbError::InvalidArgument("unsupported index column type")
            );
        }
        Ok(())
    }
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

macro_rules! ensure {
    ($cond:expr, $err:expr) => {
        if !($cond) {
            return Err($err);
        }
    };
}
pub(crate) use ensure;

/// Returns `true` if `ty` supports order-preserving `ByteComparable` primary-key encoding.
#[inline]
pub(crate) fn is_pk_comparable_type(ty: &LogicalType) -> bool {
    use LogicalType as LT;
    matches!(
        ty.unwrap_dict(),
        LT::Bool
            | LT::Int32
            | LT::Int64
            | LT::UInt64
            | LT::Float64
            | LT::Date32
            | LT::Timestamp64 { .. }
            | LT::Decimal { .. }
            | LT::Utf8
            | LT::Binary
    )
}

impl TableDef {
    /// Validates structural invariants of this table definition.
    pub fn validate(&self) -> Result<(), DbError> {
        let bad = DbError::InvalidArgument;
        ensure!(
            !self.name.is_empty() && self.name.len() <= u16::MAX as usize,
            bad("invalid table name length")
        );
        ensure!(
            !self.columns.is_empty() && self.columns.len() <= wire::MAX_TABLE_COLUMNS,
            bad("invalid table column count")
        );
        ensure!(
            !self.pk_cols.is_empty() && self.pk_cols.len() <= self.columns.len(),
            bad("invalid PK column list")
        );
        for (i, col) in self.columns.iter().enumerate() {
            ensure!(
                !col.name.is_empty() && col.name.len() <= u16::MAX as usize,
                bad("invalid column name length")
            );
            ensure!(
                !self.columns[..i].iter().any(|p| p.name == col.name),
                bad("duplicate column name")
            );
        }
        for (i, &pk) in self.pk_cols.iter().enumerate() {
            ensure!(
                pk < self.columns.len() && !self.pk_cols[..i].contains(&pk),
                bad("invalid or duplicate PK index")
            );
            ensure!(
                is_pk_comparable_type(&self.columns[pk].logical_type),
                bad("PK type is not ByteComparable")
            );
        }
        Ok(())
    }
}

/// Validates a single [`ScalarValue`] against `col`.
pub(crate) fn validate_scalar_against_col(
    val: &ScalarValue,
    col: &ColumnSpec,
    enforce_not_null: bool,
) -> Result<(), DbError> {
    use LogicalType as LT;
    use ScalarValue as SV;
    if matches!(val, SV::Null | SV::Absent) {
        ensure!(
            !enforce_not_null || col.nullable,
            DbError::SchemaMismatch(format!("non-nullable `{}` is null", col.name))
        );
        return Ok(());
    }
    let ok = match (col.logical_type.unwrap_dict(), val) {
        (LT::Null, SV::Null)
        | (LT::Bool, SV::Bool(_))
        | (LT::Int32, SV::Int32(_))
        | (LT::Int64, SV::Int64(_))
        | (LT::UInt64, SV::UInt64(_))
        | (LT::Float64, SV::Float64(_))
        | (LT::Date32, SV::Date32(_))
        | (LT::Utf8, SV::Utf8(_))
        | (LT::Binary, SV::Binary(_))
        | (LT::Variant, SV::Variant(_))
        | (LT::List(_), SV::List(_))
        | (LT::Struct(_), SV::Struct(_)) => true,
        (
            LT::Timestamp64 { unit, tz_id },
            SV::Timestamp64 {
                unit: su,
                tz_id: stz,
                ..
            },
        ) => su == unit && stz == tz_id,
        (LT::Decimal { scale, .. }, SV::Decimal128 { scale: vs, .. }) => vs == scale,
        _ => false,
    };
    ensure!(
        ok,
        DbError::SchemaMismatch(format!("column `{}` type mismatch", col.name))
    );
    Ok(())
}

/// Validates a row of [`ScalarValue`]s against `cols`.
pub(crate) fn validate_row_against_cols(
    row: &[ScalarValue],
    cols: &[ColumnSpec],
) -> Result<(), DbError> {
    ensure!(
        row.len() == cols.len(),
        DbError::SchemaMismatch(format!("row cols {} != {}", row.len(), cols.len()))
    );
    for (col, val) in cols.iter().zip(row) {
        validate_scalar_against_col(val, col, true)?;
    }
    Ok(())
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
        (opts.create_if_missing, opts.read_only) = (false, true);
        opts
    }
    /// Validates option bounds before opening or bootstrapping a database.
    pub fn validate(&self) -> Result<(), DbError> {
        ensure!(
            (wire::MIN_PAGE_SIZE_EXP..=wire::MAX_PAGE_SIZE_EXP).contains(&self.page_size_exp),
            DbError::InvalidArgument("page_size_exp must be 12..=14")
        );
        ensure!(
            !(self.read_only && self.create_if_missing),
            DbError::InvalidArgument("read_only and create_if_missing cannot both be true")
        );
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
    /// `SRCH-*.sidx` search index header, trailer, or section is corrupt.
    CorruptSearch(&'static str),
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
            Self::Io(e) => write!(f, "dbsty I/O: {e}"),
            Self::Sty(e) => write!(f, "dbsty sty: {e}"),
            Self::Locked => f.write_str("dbsty database locked"),
            Self::ReadOnly => f.write_str("dbsty database read-only"),
            Self::IoPoisoned => f.write_str("dbsty engine I/O poisoned"),
            Self::NotFound(m) => write!(f, "dbsty not found: {m}"),
            Self::AlreadyExists(m) => write!(f, "dbsty exists: {m}"),
            Self::InvalidArgument(m) => write!(f, "dbsty invalid arg: {m}"),
            Self::InvalidSegmentName(m) => write!(f, "dbsty bad seg name: {m}"),
            Self::CorruptSuperblock(m) => write!(f, "dbsty corrupt superblock: {m}"),
            Self::SplitSuperblockGeneration(g) => write!(f, "dbsty split gen {g}"),
            Self::CorruptManifest(m) => write!(f, "dbsty corrupt manifest: {m}"),
            Self::CorruptWalInterior(m) => write!(f, "dbsty corrupt WAL: {m}"),
            Self::CorruptVLog(m) => write!(f, "dbsty corrupt VLog: {m}"),
            Self::CorruptIndex(m) => write!(f, "dbsty corrupt index: {m}"),
            Self::CorruptSearch(m) => write!(f, "dbsty corrupt search: {m}"),
            Self::MissingLiveSegment(m) => write!(f, "dbsty missing segment: {m}"),
            Self::ChecksumMismatch(m) => write!(f, "dbsty checksum mismatch: {m}"),
            Self::SchemaMismatch(m) => write!(f, "dbsty schema mismatch: {m}"),
            Self::OutOfMemory => f.write_str("dbsty out of memory"),
            Self::Cancelled => f.write_str("dbsty cancelled"),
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
    /// Mutation violated a unique secondary index constraint.
    UniqueViolation {
        /// Name of the violated unique index.
        index: String,
    },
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
            Self::UniqueViolation { index } => {
                write!(f, "unique constraint violation on index `{index}`")
            }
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
    /// Live secondary and search index definitions across all tables.
    pub indexes: Vec<IndexDef>,
    /// Number of live `.sty` columnar segments.
    pub live_sty_segments: usize,
    /// Number of live `.sidx` search index segments.
    pub live_sidx_segments: usize,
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
    /// Count of verified live `.sidx` search index segments.
    pub verified_sidx_segments: usize,
    /// Count of verified live `.vlg` segments.
    pub verified_vlog_segments: usize,
    /// Count of reachable verified pages in `INDEX-*.idx`.
    pub verified_index_pages: u64,
    /// Count of free pages accounted for in `INDEX-*.idx`.
    pub free_index_pages: u64,
    /// Count of live tables in the catalog.
    pub live_tables: usize,
}

pub(crate) const LOCK_FILE_NAME: &str = "LOCK";
pub(crate) const CURRENT_FILE_NAME: &str = "CURRENT";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SegmentKind {
    Manifest,
    Wal,
    VLog,
    Index,
    Sty,
    Search,
}

const SEG_SPECS: &[(&str, &str, SegmentKind)] = &[
    ("MANIFEST-", ".mnf", SegmentKind::Manifest),
    ("WAL-", ".wal", SegmentKind::Wal),
    ("VLOG-", ".vlg", SegmentKind::VLog),
    ("INDEX-", ".idx", SegmentKind::Index),
    ("SEG-", ".sty", SegmentKind::Sty),
    ("SRCH-", ".sidx", SegmentKind::Search),
];

impl SegmentKind {
    #[must_use]
    pub(crate) fn file_name(self, id: SegmentId) -> String {
        let (p, s, _) = SEG_SPECS.iter().find(|&&(_, _, k)| k == self).unwrap();
        format!("{p}{id:016x}{s}")
    }
}

#[must_use]
pub(crate) fn seg_name_search(id: SegmentId) -> String {
    SegmentKind::Search.file_name(id)
}

pub(crate) fn validate_segment_name(name: &str) -> Result<(), DbError> {
    let ok = !name.is_empty()
        && name.len() <= 32
        && !name.starts_with('.')
        && !name.ends_with('.')
        && !name.contains("..")
        && !crate::host::is_windows_reserved_name(name)
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    ensure!(ok, DbError::InvalidSegmentName(String::from(name)));
    Ok(())
}

#[must_use]
pub(crate) fn parse_segment_name(name: &str) -> Option<(SegmentKind, SegmentId)> {
    for &(prefix, suffix, kind) in SEG_SPECS {
        if let Some(hex) = name
            .strip_prefix(prefix)
            .and_then(|r| r.strip_suffix(suffix))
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
            &SegmentKind::Manifest.file_name(1),
            &SegmentKind::Wal.file_name(0x00ab_cdef_1234_5678),
            &SegmentKind::VLog.file_name(4),
            &SegmentKind::Index.file_name(2),
            &SegmentKind::Sty.file_name(9),
        ] {
            validate_segment_name(ok).unwrap();
        }
        for bad in [
            "",
            ".",
            "..",
            ".hidden",
            "trailing.",
            "CON",
            "nul.txt",
            "com1",
            "LPT9.dat",
            "a..b",
            "a/b",
            "a\\b",
            "a\0b",
            "C:foo",
            "space name",
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ] {
            assert!(
                validate_segment_name(bad).is_err(),
                "expected {bad:?} rejected"
            );
        }
        assert_eq!(
            parse_segment_name(&SegmentKind::Wal.file_name(0x00ab_cdef_1234_5678)),
            Some((SegmentKind::Wal, 0x00ab_cdef_1234_5678))
        );
        assert_eq!(parse_segment_name("WAL-000000000000000A.wal"), None);
        assert_eq!(parse_segment_name("WAL-1234.wal"), None);
        assert_eq!(parse_segment_name(CURRENT_FILE_NAME), None);
    }

    #[test]
    fn table_def_rejects_non_comparable_pk_types() {
        for bad_ty in [
            LogicalType::Null,
            LogicalType::Variant,
            LogicalType::List(alloc::boxed::Box::new(LogicalType::Int64)),
            LogicalType::Struct(alloc::sync::Arc::from([])),
        ] {
            let def = TableDef {
                table_id: 1,
                name: String::from("t"),
                columns: alloc::vec![ColumnSpec {
                    name: String::from("k"),
                    logical_type: bad_ty,
                    nullable: false,
                }],
                pk_cols: alloc::vec![0],
            };
            assert!(def.validate().is_err());
        }
    }
}
