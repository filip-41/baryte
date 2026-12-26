//! Multi-version linearizability and ACID `ShadowOracle` for `.dbsty/` VOPR DST.
//!
//! Tracks the exact commit history `H = [(S_1, delta_1), ..., (S_m, delta_m)]`, distinguishing
//! `DurableAcked` (`Durability::Immediate` or checkpointed) commits from `InFlight` commits, and
//! enforces all five storage invariants across live execution and simulated power-loss recovery:
//!
//! 1. **Zero lost durable commits:** `S_rec >= S_max_durable_acked`.
//! 2. **Atomic prefix closure:** recovered state matches exact prefix `H[0..=S_rec]` across all
//!    tables (zero half-applied batches, zero sequence gaps).
//! 3. **Strict Snapshot Isolation & First-Committer-Wins:** pinned `ReadTx` snapshots remain
//!    bit-exact across concurrent writes, flushes, compactions, and VLog GC; conflicting
//!    `OptimisticTx` commits fail with `TxError::WriteConflict`.
//! 4. **Cross-access-path bit-equivalence:** `ReadTx::get` (PK B+Tree + `.sty` `fetch_rows` +
//!    VLog) == `ReadTx::scan_rows` == `ReadTx::scan_table` (full and projected).
//! 5. **Zero space and file leaks:** `verify()` confirms `reachable + pending + free == allocated`
//!    and `SimVfs::durable_file_names()` contains zero orphan files after clean checkpoint + close.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use stury::host::{InlineExecutor, NeverCancel};
use stury::lang::sql::TableSchema;
use stury::model::columnar::{
    ColumnVector, LogicalType, OwnedBatch, ScalarValue, VariantRef, VectorBatch,
};
use stury::ops::query::{
    BatchTableSource, QueryEngine, RowLookup, ScanHint, TableSource, TextSearchHint,
};
use stury::ops::store::{
    ColumnSpec, CommitSeq, DbEngine, DbTableSource, Durability, IndexDef, IndexKind, ReadTx,
    SearchOptions, TableDef,
};

use crate::sim_vfs::SimVfs;

// ============================================================================
// Canonical Deterministic Scalar Key & Bit-Exact Comparison
// ============================================================================

/// Total-order canonical key wrapper for [`ScalarValue`] (deterministic across `f64` bit patterns).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum CanonicalScalar {
    Null,
    Absent,
    Bool(bool),
    Int32(i32),
    Int64(i64),
    Int128(i128),
    UInt64(u64),
    Float64Bits(u64),
    Date32(i32),
    Timestamp64 {
        ticks: i64,
        tz_id: u16,
        unit_disc: u8,
    },
    Decimal128 {
        value: i128,
        precision: u8,
        scale: i8,
    },
    Utf8(String),
    Binary(Vec<u8>),
    Variant(Vec<u8>),
    List(Vec<Self>),
    Struct(Vec<(String, Self)>),
}

impl CanonicalScalar {
    /// Converts a [`ScalarValue`] into its canonical totally-ordered representation.
    #[must_use]
    pub fn from_scalar(v: &ScalarValue) -> Self {
        match v {
            ScalarValue::Null => Self::Null,
            ScalarValue::Absent => Self::Absent,
            ScalarValue::Bool(b) => Self::Bool(*b),
            ScalarValue::Int32(x) => Self::Int32(*x),
            ScalarValue::Int64(x) => Self::Int64(*x),
            ScalarValue::Int128(x) => Self::Int128(*x),
            ScalarValue::UInt64(x) => Self::UInt64(*x),
            ScalarValue::Float64(x) => Self::Float64Bits(x.to_bits()),
            ScalarValue::Date32(x) => Self::Date32(*x),
            ScalarValue::Timestamp64 { ticks, tz_id, unit } => Self::Timestamp64 {
                ticks: *ticks,
                tz_id: *tz_id,
                unit_disc: *unit as u8,
            },
            ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            } => Self::Decimal128 {
                value: *value,
                precision: *precision,
                scale: *scale,
            },
            ScalarValue::Utf8(s) => Self::Utf8(s.clone()),
            ScalarValue::Binary(b) => Self::Binary(b.clone()),
            ScalarValue::Variant(b) => Self::Variant(b.clone()),
            ScalarValue::List(items) => Self::List(items.iter().map(Self::from_scalar).collect()),
            ScalarValue::Struct(fields) => Self::Struct(
                fields
                    .iter()
                    .map(|(k, val)| (String::from(k.as_ref()), Self::from_scalar(val)))
                    .collect(),
            ),
            other => Self::Utf8(format!("{other:?}")),
        }
    }
}

/// Bit-exact equality for [`ScalarValue`] (distinguishing `-0.0` vs `+0.0` and comparing `NaN` bits).
#[must_use]
pub fn scalar_bit_eq(a: &ScalarValue, b: &ScalarValue) -> bool {
    CanonicalScalar::from_scalar(a) == CanonicalScalar::from_scalar(b)
}

/// Bit-exact equality for two rows.
#[must_use]
pub fn row_bit_eq(a: &[ScalarValue], b: &[ScalarValue]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| scalar_bit_eq(x, y))
}

/// Canonical primary-key tuple used as `BTreeMap` key inside the shadow state.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct PkKey(pub Vec<CanonicalScalar>);

impl PkKey {
    /// Builds a [`PkKey`] from a slice of primary-key [`ScalarValue`]s.
    #[must_use]
    pub fn from_scalars(pk: &[ScalarValue]) -> Self {
        Self(pk.iter().map(CanonicalScalar::from_scalar).collect())
    }
}

/// Flattens columnar [`OwnedBatch`]es returned by `ReadTx::scan_table` into row vectors.
#[must_use]
pub fn flatten_owned_batches(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::new();
    for b in batches {
        if let Some(ref sel) = b.sel {
            for &r in sel {
                rows.push(
                    b.columns
                        .iter()
                        .map(|c| c.slice_row_typed_scalar(r as usize))
                        .collect(),
                );
            }
        } else {
            for r in 0..b.raw_len {
                rows.push(
                    b.columns
                        .iter()
                        .map(|c| c.slice_row_typed_scalar(r))
                        .collect(),
                );
            }
        }
    }
    rows
}

// ============================================================================
// Model Operations & Snapshot State
// ============================================================================

/// Atomic logical mutation tracked by [`ShadowOracle`].
#[derive(Debug, Clone)]
pub enum ModelOp {
    CreateTable {
        name: String,
        columns: Vec<ColumnSpec>,
        pk_cols: Vec<usize>,
    },
    DropTable {
        name: String,
    },
    CreateIndex {
        table: String,
        name: String,
        cols: Vec<usize>,
        kind: IndexKind,
    },
    DropIndex {
        name: String,
    },
    Put {
        table: String,
        row: Vec<ScalarValue>,
    },
    Delete {
        table: String,
        pk: Vec<ScalarValue>,
    },
}

/// Reference secondary/search index descriptor tracked per snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexModel {
    pub table: String,
    pub name: String,
    pub cols: Vec<usize>,
    pub kind: IndexKind,
}

fn sec_key_canonical(v: &ScalarValue) -> CanonicalScalar {
    match v {
        ScalarValue::Float64(f) if f.is_nan() => {
            CanonicalScalar::Float64Bits(0x7FF8_0000_0000_0000)
        }
        ScalarValue::Float64(f) if *f == 0.0 => CanonicalScalar::Float64Bits(0),
        ScalarValue::Absent => CanonicalScalar::Null,
        other => CanonicalScalar::from_scalar(other),
    }
}

fn sec_tuple_eq(row: &[ScalarValue], cols: &[usize], key_vals: &[ScalarValue]) -> bool {
    cols.len() == key_vals.len()
        && cols
            .iter()
            .zip(key_vals)
            .all(|(&c, kv)| sec_key_canonical(&row[c]) == sec_key_canonical(kv))
}

fn sql_literal(v: &ScalarValue) -> Option<String> {
    match v {
        ScalarValue::Int32(n) => Some(format!("{n}")),
        ScalarValue::Int64(n) => Some(format!("{n}")),
        ScalarValue::UInt64(n) => Some(format!("{n}")),
        ScalarValue::Bool(b) => Some(if *b { "TRUE" } else { "FALSE" }.into()),
        ScalarValue::Utf8(s) => Some(format!("'{}'", s.replace('\'', "''"))),
        _ => None,
    }
}

fn oracle_tokenize(s: &str) -> Vec<String> {
    let (mut out, mut cur) = (Vec::new(), String::new());
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            cur.extend(ch.to_lowercase());
        } else if !cur.is_empty() {
            if cur.len() <= 128 {
                out.push(core::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty() && cur.len() <= 128 {
        out.push(cur);
    }
    out
}

fn oracle_row_text(v: &ScalarValue) -> &str {
    match v {
        ScalarValue::Utf8(s) => s.as_str(),
        ScalarValue::Variant(b) => {
            if b.len() < 4 {
                return "";
            }
            let mlen = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
            let Some(meta) = b.get(4..4 + mlen) else {
                return "";
            };
            match VariantRef::decode(meta, &b[4 + mlen..]) {
                Some(VariantRef::Str(s) | VariantRef::Binary(s)) => {
                    core::str::from_utf8(s).unwrap_or("")
                }
                _ => "",
            }
        }
        _ => "",
    }
}

fn oracle_bm25f_scores(
    tmodel: &TableModel,
    cols: &[usize],
    col_weights: &[u16],
    q_toks: &[String],
    req_all: bool,
) -> BTreeMap<PkKey, f64> {
    let n = tmodel.rows.len() as f64;
    if n == 0.0 || q_toks.is_empty() {
        return BTreeMap::new();
    }
    let fc = cols.len();
    let weights: Vec<f64> = if col_weights.is_empty() {
        vec![1.0; fc]
    } else {
        col_weights.iter().map(|&w| f64::from(w) / 16.0).collect()
    };
    let mut fl_sums = vec![0.0f64; fc];
    let mut dfs = vec![0u64; q_toks.len()];
    let mut doc_data = Vec::with_capacity(tmodel.rows.len());
    for (pk, (_, row)) in &tmodel.rows {
        let mut flens = vec![0.0f64; fc];
        let mut tfs = Vec::new();
        let mut seen = vec![false; q_toks.len()];
        for (fi, &ci) in cols.iter().enumerate() {
            let toks = oracle_tokenize(oracle_row_text(&row[ci]));
            flens[fi] = toks.len() as f64;
            fl_sums[fi] += flens[fi];
            for (ti, qt) in q_toks.iter().enumerate() {
                let tf = toks.iter().filter(|t| *t == qt).count() as u32;
                if tf > 0 {
                    if !core::mem::replace(&mut seen[ti], true) {
                        dfs[ti] += 1;
                    }
                    tfs.push((ti, fi, tf));
                }
            }
        }
        if !tfs.is_empty() {
            doc_data.push((pk.clone(), flens, tfs));
        }
    }
    let avg_fl: Vec<f64> = fl_sums.into_iter().map(|s| s / n).collect();
    let (k1, b) = (1.2f64, 0.75f64);
    let idfs: Vec<f64> = dfs
        .iter()
        .map(|&df| {
            let df_c = (df as f64).min(n);
            (1.0 + ((n - df_c + 0.5) / (df_c + 0.5)).max(0.0)).ln()
        })
        .collect();
    let mut out = BTreeMap::new();
    for (pk, flens, tfs) in doc_data {
        let mut eff = vec![0.0f64; q_toks.len()];
        for (ti, fi, tf) in tfs {
            let ratio = if avg_fl[fi] > 0.0 {
                flens[fi] / avg_fl[fi]
            } else {
                1.0
            };
            eff[ti] += weights[fi] * f64::from(tf) / ((1.0 - b) + b * ratio).max(1e-9);
        }
        if req_all && eff.iter().any(|&v| v <= 0.0) {
            continue;
        }
        let mut score = 0.0;
        for (&i, &t) in idfs.iter().zip(&eff) {
            if t > 0.0 {
                score += i * t / (k1 + t);
            }
        }
        if score > 0.0 {
            out.insert(pk, score);
        }
    }
    out
}

fn oracle_batch_source(tmodel: &TableModel) -> BatchTableSource {
    let schema = TableSchema::from_pairs(
        tmodel
            .columns
            .iter()
            .map(|c| (c.name.clone(), c.logical_type.clone())),
    );
    let rows: Vec<&Vec<ScalarValue>> = tmodel.rows.values().map(|(_, r)| r).collect();
    let batches = if rows.is_empty() {
        Vec::new()
    } else {
        let cols: Vec<_> = tmodel
            .columns
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                let vals: Vec<_> = rows.iter().map(|r| r[ci].clone()).collect();
                ColumnVector::try_from_scalars(c.logical_type.clone(), &vals).unwrap()
            })
            .collect();
        vec![VectorBatch {
            columns: cols,
            sel: None,
            raw_len: rows.len(),
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }]
    };
    BatchTableSource::new(schema, batches)
}

/// Durability state of a recorded commit in `H`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitDurability {
    /// Committed and acknowledged under `Durability::Immediate` (or persisted by checkpoint/reopen).
    DurableAcked,
    /// Committed under `Durability::Buffered` or interrupted mid-commit by a simulated crash.
    InFlight,
}

/// Reference table state at a single MVCC commit sequence.
#[derive(Debug, Clone)]
pub struct TableModel {
    pub columns: Vec<ColumnSpec>,
    pub pk_cols: Vec<usize>,
    /// Live rows keyed by canonical PK, storing `(raw_pk_scalars, full_row_scalars)`.
    pub rows: BTreeMap<PkKey, (Vec<ScalarValue>, Vec<ScalarValue>)>,
    /// Historical PKs ever touched in this table (used as negative/tombstone lookup probes).
    pub touched_pks: BTreeMap<PkKey, Vec<ScalarValue>>,
}

impl TableModel {
    fn new(columns: Vec<ColumnSpec>, pk_cols: Vec<usize>) -> Self {
        Self {
            columns,
            pk_cols,
            rows: BTreeMap::new(),
            touched_pks: BTreeMap::new(),
        }
    }

    fn extract_pk(&self, row: &[ScalarValue]) -> Vec<ScalarValue> {
        self.pk_cols.iter().map(|&idx| row[idx].clone()).collect()
    }
}

/// Full materialized database state at a single commit sequence `S`.
#[derive(Debug, Clone, Default)]
pub struct DbSnapshot {
    pub seq: CommitSeq,
    pub tables: BTreeMap<String, TableModel>,
    pub indexes: BTreeMap<String, IndexModel>,
}

impl DbSnapshot {
    /// Checks whether inserting/updating `row` into `table` violates any `Unique` index
    /// (enforcing SQL NULL-distinct semantics and allowing self-upsert on the same PK).
    #[allow(dead_code)]
    #[must_use]
    pub fn check_unique_put(&self, table: &str, row: &[ScalarValue]) -> Option<String> {
        let tbl = self.tables.get(table)?;
        let pk = PkKey::from_scalars(&tbl.extract_pk(row));
        for idx in self.indexes.values() {
            if idx.table != table || idx.kind != IndexKind::Unique {
                continue;
            }
            if idx.cols.iter().any(|&c| row[c].is_null_or_absent()) {
                continue;
            }
            let key_vals: Vec<ScalarValue> = idx.cols.iter().map(|&c| row[c].clone()).collect();
            for (other_pk, (_, other_row)) in &tbl.rows {
                if *other_pk != pk && sec_tuple_eq(other_row, &idx.cols, &key_vals) {
                    return Some(idx.name.clone());
                }
            }
        }
        None
    }

    /// Computes expected matching rows for `index_name` + `key_vals` in this snapshot.
    #[must_use]
    pub fn expected_rows_by_index(
        &self,
        index_name: &str,
        key_vals: &[ScalarValue],
    ) -> Vec<Vec<ScalarValue>> {
        let Some(idx) = self.indexes.get(index_name) else {
            return Vec::new();
        };
        let Some(tbl) = self.tables.get(&idx.table) else {
            return Vec::new();
        };
        if idx.kind == IndexKind::Unique && key_vals.iter().any(ScalarValue::is_null_or_absent) {
            return Vec::new();
        }
        tbl.rows
            .values()
            .filter(|(_, row)| sec_tuple_eq(row, &idx.cols, key_vals))
            .map(|(_, row)| row.clone())
            .collect()
    }

    fn apply_ops(&mut self, ops: &[ModelOp]) {
        for op in ops {
            match op {
                ModelOp::CreateTable {
                    name,
                    columns,
                    pk_cols,
                } => {
                    self.tables.insert(
                        name.clone(),
                        TableModel::new(columns.clone(), pk_cols.clone()),
                    );
                }
                ModelOp::DropTable { name } => {
                    self.tables.remove(name);
                    self.indexes.retain(|_, idx| idx.table != *name);
                }
                ModelOp::CreateIndex {
                    table,
                    name,
                    cols,
                    kind,
                } => {
                    assert!(
                        self.tables.contains_key(table),
                        "oracle CreateIndex references missing table `{table}`"
                    );
                    self.indexes.insert(
                        name.clone(),
                        IndexModel {
                            table: table.clone(),
                            name: name.clone(),
                            cols: cols.clone(),
                            kind: *kind,
                        },
                    );
                }
                ModelOp::DropIndex { name } => {
                    self.indexes.remove(name);
                }
                ModelOp::Put { table, row } => {
                    let tbl = self
                        .tables
                        .get_mut(table)
                        .expect("oracle Put references missing table");
                    let pk = tbl.extract_pk(row);
                    let key = PkKey::from_scalars(&pk);
                    tbl.touched_pks.insert(key.clone(), pk.clone());
                    tbl.rows.insert(key, (pk, row.clone()));
                }
                ModelOp::Delete { table, pk } => {
                    let tbl = self
                        .tables
                        .get_mut(table)
                        .expect("oracle Delete references missing table");
                    let key = PkKey::from_scalars(pk);
                    tbl.touched_pks.insert(key.clone(), pk.clone());
                    tbl.rows.remove(&key);
                }
            }
        }
    }
}

/// Single entry in the multi-version commit history `H`.
#[derive(Debug, Clone)]
pub struct CommitRecord {
    pub seq: CommitSeq,
    #[allow(dead_code)]
    pub delta: Vec<ModelOp>,
    pub durability: CommitDurability,
    pub snapshot: DbSnapshot,
}

// ============================================================================
// ShadowOracle
// ============================================================================

/// Multi-version ACID & Snapshot Isolation oracle tracking commit history `H[0..=m]`.
#[derive(Debug, Clone)]
pub struct ShadowOracle {
    /// `history[s]` holds the materialized state after commit `s` (`history[0]` is empty DB).
    history: Vec<CommitRecord>,
    /// Highest commit sequence acknowledged as durable (`S_max_durable_acked`).
    max_durable_acked: CommitSeq,
    /// Optional staged in-flight batch currently executing `commit()` (may or may not persist on crash).
    staged_in_flight: Option<(CommitSeq, Vec<ModelOp>, DbSnapshot)>,
}

impl Default for ShadowOracle {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadowOracle {
    /// Creates a fresh [`ShadowOracle`] initialized at `seq = 0` (empty database).
    #[must_use]
    pub fn new() -> Self {
        let initial = CommitRecord {
            seq: 0,
            delta: Vec::new(),
            durability: CommitDurability::DurableAcked,
            snapshot: DbSnapshot::default(),
        };
        Self {
            history: vec![initial],
            max_durable_acked: 0,
            staged_in_flight: None,
        }
    }

    /// Returns the highest committed sequence currently recorded in `H`.
    #[must_use]
    pub fn head_seq(&self) -> CommitSeq {
        self.history.last().map_or(0, |r| r.seq)
    }

    /// Returns the highest sequence guaranteed durable (`S_max_durable_acked`).
    #[allow(dead_code)]
    #[must_use]
    pub fn max_durable_acked(&self) -> CommitSeq {
        self.max_durable_acked
    }

    /// Returns the maximum sequence that could legally appear after recovery (includes any staged
    /// mid-flight commit that may have reached disk before power loss).
    #[must_use]
    pub fn max_possible_recovered_seq(&self) -> CommitSeq {
        self.staged_in_flight
            .as_ref()
            .map_or_else(|| self.head_seq(), |(s, _, _)| *s)
    }

    /// Returns the materialized [`DbSnapshot`] at commit sequence `seq`.
    #[must_use]
    pub fn snapshot_at(&self, seq: CommitSeq) -> &DbSnapshot {
        if let Some((s, _, ref snap)) = self.staged_in_flight
            && s == seq
        {
            return snap;
        }
        let idx = usize::try_from(seq).expect("commit_seq fits usize");
        &self.history[idx].snapshot
    }

    /// Returns the latest committed [`DbSnapshot`] at `head_seq()`.
    #[must_use]
    pub fn latest_snapshot(&self) -> &DbSnapshot {
        self.snapshot_at(self.head_seq())
    }

    /// Stages a batch of operations right before calling `tx.commit()`.
    ///
    /// If `tx.commit()` is interrupted by a power loss (`IoError::Detached` / `IoPoisoned`),
    /// leaving it staged allows crash recovery to legally recover either `head_seq()` (commit
    /// dropped/torn) or `head_seq() + 1` (commit fully persisted before crash).
    pub fn stage_commit(&mut self, ops: Vec<ModelOp>) {
        assert!(
            self.staged_in_flight.is_none(),
            "nested stage_commit without finishing previous staged commit"
        );
        if ops.is_empty() {
            return;
        }
        let next_seq = self.head_seq() + 1;
        let mut next_snap = self.latest_snapshot().clone();
        next_snap.seq = next_seq;
        next_snap.apply_ops(&ops);
        self.staged_in_flight = Some((next_seq, ops, next_snap));
    }

    /// Confirms a previously staged commit that returned `Ok(seq)`.
    pub fn confirm_staged(&mut self, seq: CommitSeq, durability: Durability) {
        let Some((expected_seq, delta, snapshot)) = self.staged_in_flight.take() else {
            assert_eq!(
                seq,
                self.head_seq(),
                "empty commit should return unchanged commit_seq"
            );
            return;
        };
        assert_eq!(
            seq, expected_seq,
            "commit sequence gap: expected {expected_seq}, got {seq}"
        );
        let dur_state = match durability {
            Durability::Immediate => {
                self.max_durable_acked = self.max_durable_acked.max(seq);
                CommitDurability::DurableAcked
            }
            Durability::Buffered => CommitDurability::InFlight,
        };
        self.history.push(CommitRecord {
            seq,
            delta,
            durability: dur_state,
            snapshot,
        });
    }

    /// Discards a previously staged commit that cleanly aborted (e.g. `WriteConflict` or `ENOSPC`
    /// where the engine remained `Ready` and never wrote a valid WAL commit).
    pub fn discard_staged(&mut self) {
        self.staged_in_flight = None;
    }

    /// Marks all commits up to `seq` as durably acknowledged (e.g. after `flush_and_checkpoint`,
    /// `compact_all`, or clean `close`).
    pub fn mark_durable_up_to(&mut self, seq: CommitSeq) {
        let capped = seq.min(self.head_seq());
        self.max_durable_acked = self.max_durable_acked.max(capped);
        for rec in &mut self.history {
            if rec.seq <= capped {
                rec.durability = CommitDurability::DurableAcked;
            }
        }
    }

    // ---- Invariant Assertions ----

    /// **Invariants 1, 2, 4 on Crash Recovery:**
    /// Verifies that the reopened `db`:
    /// - Lost zero durable commits (`S_rec >= S_max_durable_acked`),
    /// - Recovered an exact atomic prefix `H[0..=S_rec]` across every table and row,
    /// - Satisfies cross-access-path bit-equivalence (`get` == `scan_rows` == `scan_table`).
    ///
    /// Collapses `ShadowOracle` history to `H[0..=S_rec]` so subsequent mutations continue cleanly.
    pub fn verify_and_adopt_recovery(
        &mut self,
        db: &std::sync::Arc<DbEngine>,
        ctx: &str,
    ) -> CommitSeq {
        let rec_seq = db.status().published_commit_seq;
        let min_ok = self.max_durable_acked;
        let max_ok = self.max_possible_recovered_seq();
        assert!(
            rec_seq >= min_ok,
            "[{ctx}] INVARIANT 1 VIOLATION (lost durable commit): recovered seq {rec_seq} < max_durable_acked {min_ok}"
        );
        assert!(
            rec_seq <= max_ok,
            "[{ctx}] INVARIANT 2 VIOLATION (phantom future commit): recovered seq {rec_seq} > max_possible {max_ok}"
        );

        // If the staged in-flight commit survived the crash atomically, promote it into history.
        if let Some((staged_seq, delta, snapshot)) = self.staged_in_flight.take()
            && rec_seq == staged_seq
        {
            self.history.push(CommitRecord {
                seq: staged_seq,
                delta,
                durability: CommitDurability::DurableAcked,
                snapshot,
            });
        }

        // Truncate any un-persisted buffered tail beyond `rec_seq`.
        let keep_len = usize::try_from(rec_seq + 1).expect("rec_seq fits usize");
        self.history.truncate(keep_len);
        self.mark_durable_up_to(rec_seq);

        // Verify exact bit-level prefix closure across all access paths.
        let rtx = Arc::new(
            db.begin_read()
                .unwrap_or_else(|e| panic!("[{ctx}] begin_read failed after recovery: {e}")),
        );
        assert_eq!(
            rtx.read_seq(),
            rec_seq,
            "[{ctx}] ReadTx::read_seq diverged from status().published_commit_seq"
        );
        self.assert_snapshot_matches(&rtx, rec_seq, ctx);
        rec_seq
    }

    /// **Invariants 2, 3, 4 on any `ReadTx`:**
    /// Verifies that `rtx` sees the exact table catalog and bit-exact rows of `H[0..=expected_seq]`,
    /// AND that `ReadTx::get`, `ReadTx::scan_rows`, full `ReadTx::scan_table`, projected
    /// `ReadTx::scan_table`, and `DbTableSource` / `QueryEngine` SQL (`COUNT(*)` + `SELECT *` +
    /// `RowLookup`) are all bit-identical.
    pub fn assert_snapshot_matches(&self, rtx: &Arc<ReadTx>, expected_seq: CommitSeq, ctx: &str) {
        assert_eq!(
            rtx.read_seq(),
            expected_seq,
            "[{ctx}] ReadTx snapshot seq mismatch"
        );
        let expected = self.snapshot_at(expected_seq);

        // 1. Catalog table & index set exact match.
        let actual_tables: Vec<TableDef> = rtx.tables();
        let actual_names: BTreeSet<String> = actual_tables.iter().map(|t| t.name.clone()).collect();
        let expected_names: BTreeSet<String> = expected.tables.keys().cloned().collect();
        assert_eq!(
            actual_names, expected_names,
            "[{ctx}] table catalog mismatch at seq={expected_seq}"
        );
        let actual_indexes: Vec<IndexDef> = rtx.indexes();
        let actual_idx_names: BTreeSet<String> =
            actual_indexes.iter().map(|i| i.name.clone()).collect();
        let expected_idx_names: BTreeSet<String> = expected.indexes.keys().cloned().collect();
        assert_eq!(
            actual_idx_names, expected_idx_names,
            "[{ctx}] index catalog mismatch at seq={expected_seq}"
        );

        // 2. Per-table cross-access-path equivalence & bit-exact content check.
        for (tname, tmodel) in &expected.tables {
            let def = rtx.table_def(tname).unwrap_or_else(|| {
                panic!("[{ctx}] missing table_def({tname}) at seq={expected_seq}")
            });
            assert_eq!(
                def.columns, tmodel.columns,
                "[{ctx}] column spec mismatch for `{tname}` at seq={expected_seq}"
            );
            assert_eq!(
                def.pk_cols, tmodel.pk_cols,
                "[{ctx}] pk_cols mismatch for `{tname}` at seq={expected_seq}"
            );

            // Access path A: ReadTx::scan_rows
            let scanned_rows: Vec<Vec<ScalarValue>> = rtx
                .scan_rows(tname)
                .unwrap_or_else(|e| {
                    panic!("[{ctx}] scan_rows({tname}) failed at seq={expected_seq}: {e}")
                })
                .collect();

            // Access path B: ReadTx::scan_table (full projection)
            let scanned_batches = rtx
                .scan_table(tname, None, &NeverCancel)
                .unwrap_or_else(|e| {
                    panic!("[{ctx}] scan_table({tname}) failed at seq={expected_seq}: {e}")
                });
            let batch_rows = flatten_owned_batches(&scanned_batches);

            assert_eq!(
                scanned_rows.len(),
                batch_rows.len(),
                "[{ctx}] INVARIANT 4 VIOLATION: scan_rows len != scan_table len for `{tname}` at seq={expected_seq}"
            );
            for (idx, (a, b)) in scanned_rows.iter().zip(batch_rows.iter()).enumerate() {
                assert!(
                    row_bit_eq(a, b),
                    "[{ctx}] INVARIANT 4 VIOLATION: scan_rows[{idx}] != scan_table[{idx}] for `{tname}` at seq={expected_seq}: {a:?} vs {b:?}"
                );
            }

            // Access path C: projected ReadTx::scan_table (first PK + last column if >1 col)
            let proj: Vec<usize> = if def.columns.len() >= 2 {
                let last = def.columns.len() - 1;
                if def.pk_cols[0] == last {
                    vec![0]
                } else {
                    vec![def.pk_cols[0], last]
                }
            } else {
                vec![0]
            };
            let proj_batches = rtx
                .scan_table(tname, Some(&proj), &NeverCancel)
                .unwrap_or_else(|e| panic!("[{ctx}] projected scan_table({tname}) failed: {e}"));
            let proj_rows = flatten_owned_batches(&proj_batches);
            assert_eq!(
                proj_rows.len(),
                scanned_rows.len(),
                "[{ctx}] INVARIANT 4 VIOLATION: projected scan_table len mismatch for `{tname}`"
            );
            for (idx, (full, p_row)) in scanned_rows.iter().zip(proj_rows.iter()).enumerate() {
                let expected_proj: Vec<ScalarValue> =
                    proj.iter().map(|&c| full[c].clone()).collect();
                assert!(
                    row_bit_eq(p_row, &expected_proj),
                    "[{ctx}] INVARIANT 4 VIOLATION: projected scan_table[{idx}] mismatch for `{tname}`: {p_row:?} vs {expected_proj:?}"
                );
            }

            // Verify scanned row set matches exact oracle map (checking no duplicates, no missing, no extras).
            assert_eq!(
                scanned_rows.len(),
                tmodel.rows.len(),
                "[{ctx}] INVARIANT 2/3 VIOLATION: row count mismatch for `{tname}` at seq={expected_seq}: actual={} expected={}",
                scanned_rows.len(),
                tmodel.rows.len()
            );
            let mut seen_pks = BTreeSet::new();
            for row in &scanned_rows {
                let pk = tmodel.extract_pk(row);
                let key = PkKey::from_scalars(&pk);
                assert!(
                    seen_pks.insert(key.clone()),
                    "[{ctx}] duplicate PK {pk:?} returned by scan_rows({tname}) at seq={expected_seq}"
                );
                let (_, exp_row) = tmodel.rows.get(&key).unwrap_or_else(|| {
                    panic!("[{ctx}] unexpected row PK={pk:?} in `{tname}` at seq={expected_seq}")
                });
                assert!(
                    row_bit_eq(row, exp_row),
                    "[{ctx}] row value mismatch for `{tname}` PK={pk:?} at seq={expected_seq}: actual={row:?} expected={exp_row:?}"
                );
            }

            // Access path D: ReadTx::get for every live AND historically touched (including deleted) PK!
            for (key, pk) in &tmodel.touched_pks {
                let got = rtx.get(tname, pk).unwrap_or_else(|e| {
                    panic!("[{ctx}] ReadTx::get({tname}, {pk:?}) failed at seq={expected_seq}: {e}")
                });
                match (got, tmodel.rows.get(key)) {
                    (Some(actual_row), Some((_, exp_row))) => {
                        assert!(
                            row_bit_eq(&actual_row, exp_row),
                            "[{ctx}] INVARIANT 4 VIOLATION: get({tname}, {pk:?}) mismatch at seq={expected_seq}: actual={actual_row:?} expected={exp_row:?}"
                        );
                    }
                    (None, None) => {}
                    (actual, expected_opt) => {
                        panic!(
                            "[{ctx}] INVARIANT 4 VIOLATION: get({tname}, {pk:?}) presence mismatch at seq={expected_seq}: actual={actual:?}, expected={expected_opt:?}"
                        );
                    }
                }
            }

            // Access path E: DbTableSource + QueryEngine SQL parity (`COUNT(*)`, `SELECT *`, `RowLookup`)
            let src = Arc::new(
                DbTableSource::from_read_tx(Arc::clone(rtx), tname).unwrap_or_else(|e| {
                    panic!("[{ctx}] DbTableSource::from_read_tx({tname}) failed: {e}")
                }),
            );
            let qe = QueryEngine::new().with_table(tname, Arc::clone(&src) as Arc<dyn TableSource>);
            let cnt_rows = qe
                .query_sql_serial(&format!("SELECT COUNT(*) FROM {tname}"))
                .unwrap_or_else(|e| panic!("[{ctx}] SQL COUNT(*) on `{tname}` failed: {e}"))
                .rows();
            assert_eq!(
                cnt_rows.len(),
                1,
                "[{ctx}] SQL COUNT(*) must return 1 row for `{tname}`"
            );
            assert_eq!(
                cnt_rows[0][0],
                ScalarValue::Int64(tmodel.rows.len() as i64),
                "[{ctx}] INVARIANT 4 VIOLATION: SQL COUNT(*) mismatch for `{tname}` at seq={expected_seq}"
            );

            let sql_rows = qe
                .query_sql_serial(&format!("SELECT * FROM {tname}"))
                .unwrap_or_else(|e| panic!("[{ctx}] SQL SELECT * on `{tname}` failed: {e}"))
                .rows();
            assert_eq!(
                sql_rows.len(),
                tmodel.rows.len(),
                "[{ctx}] INVARIANT 4 VIOLATION: SQL SELECT * len mismatch for `{tname}` at seq={expected_seq}"
            );
            let mut sql_seen = BTreeSet::new();
            for row in &sql_rows {
                let pk = tmodel.extract_pk(row);
                let key = PkKey::from_scalars(&pk);
                assert!(
                    sql_seen.insert(key.clone()),
                    "[{ctx}] duplicate PK {pk:?} from SQL SELECT * on `{tname}`"
                );
                let (_, exp_row) = tmodel
                    .rows
                    .get(&key)
                    .unwrap_or_else(|| panic!("[{ctx}] unexpected SQL row PK={pk:?} in `{tname}`"));
                assert!(
                    row_bit_eq(row, exp_row),
                    "[{ctx}] INVARIANT 4 VIOLATION: SQL SELECT * row mismatch for `{tname}` PK={pk:?}"
                );
            }

            if def.pk_cols.len() == 1 {
                let pk_col = def.pk_cols[0];
                for (key, pk) in tmodel.touched_pks.iter().take(8) {
                    if pk[0].is_null_or_absent()
                        || matches!(pk[0], ScalarValue::Float64(f) if f.is_nan())
                    {
                        continue;
                    }
                    let looked = src
                        .lookup_rows(pk_col, &pk[0], None, &NeverCancel)
                        .unwrap_or_else(|e| {
                            panic!("[{ctx}] RowLookup({tname}, {:?}) failed: {e}", pk[0])
                        });
                    let lrows = flatten_owned_batches(&looked);
                    match tmodel.rows.get(key) {
                        Some((_, exp_row)) => {
                            assert_eq!(
                                lrows.len(),
                                1,
                                "[{ctx}] RowLookup expected 1 row for `{tname}` PK={pk:?}"
                            );
                            assert!(
                                row_bit_eq(&lrows[0], exp_row),
                                "[{ctx}] RowLookup row mismatch for `{tname}` PK={pk:?}"
                            );
                        }
                        None => assert!(
                            lrows.is_empty(),
                            "[{ctx}] RowLookup expected 0 rows for deleted PK={pk:?}"
                        ),
                    }
                }
            }

            // Access path F: Secondary index parity (`ReadTx::get_by_index`, `RowLookup`, and SQL `WHERE`).
            for idx in expected.indexes.values() {
                if idx.table != *tname
                    || !matches!(idx.kind, IndexKind::Unique | IndexKind::Secondary)
                {
                    continue;
                }
                let mut probe_keys: Vec<Vec<ScalarValue>> = Vec::new();
                let mut seen_probes = BTreeSet::new();
                for (_, row) in tmodel.rows.values() {
                    let kv: Vec<ScalarValue> = idx.cols.iter().map(|&c| row[c].clone()).collect();
                    let ck: Vec<CanonicalScalar> = kv.iter().map(sec_key_canonical).collect();
                    if seen_probes.insert(ck) {
                        probe_keys.push(kv);
                        if probe_keys.len() >= 12 {
                            break;
                        }
                    }
                }
                // Also probe a synthetic absent key to verify zero phantom index hits.
                let absent_key: Vec<ScalarValue> = idx
                    .cols
                    .iter()
                    .map(|&c| match def.columns[c].logical_type.unwrap_dict() {
                        stury::model::columnar::LogicalType::Int64 => {
                            ScalarValue::Int64(-999_999_999)
                        }
                        stury::model::columnar::LogicalType::Utf8 => {
                            ScalarValue::Utf8(String::from("__dbsty_absent_probe__"))
                        }
                        stury::model::columnar::LogicalType::Float64 => {
                            ScalarValue::Float64(-999_999.25)
                        }
                        _ => ScalarValue::Null,
                    })
                    .collect();
                probe_keys.push(absent_key);

                for key_vals in &probe_keys {
                    let exp_rows = expected.expected_rows_by_index(&idx.name, key_vals);
                    let got_rows = rtx
                        .get_by_index(tname, &idx.name, key_vals)
                        .unwrap_or_else(|e| {
                            panic!(
                                "[{ctx}] get_by_index({tname}, {}, {key_vals:?}) failed at seq={expected_seq}: {e}",
                                idx.name
                            )
                        });
                    assert_eq!(
                        got_rows.len(),
                        exp_rows.len(),
                        "[{ctx}] INVARIANT 4 VIOLATION: get_by_index({}, {key_vals:?}) len {} != expected {} at seq={expected_seq}",
                        idx.name,
                        got_rows.len(),
                        exp_rows.len()
                    );
                    let exp_map: BTreeMap<PkKey, &Vec<ScalarValue>> = exp_rows
                        .iter()
                        .map(|r| (PkKey::from_scalars(&tmodel.extract_pk(r)), r))
                        .collect();
                    for row in &got_rows {
                        let pk_k = PkKey::from_scalars(&tmodel.extract_pk(row));
                        let exp_r = exp_map.get(&pk_k).unwrap_or_else(|| {
                            panic!(
                                "[{ctx}] INVARIANT 4 VIOLATION: unexpected row from get_by_index({}, {key_vals:?}): {row:?}",
                                idx.name
                            )
                        });
                        assert!(
                            row_bit_eq(row, exp_r),
                            "[{ctx}] INVARIANT 4 VIOLATION: get_by_index({}, {key_vals:?}) value mismatch",
                            idx.name
                        );
                    }

                    // Single-col index RowLookup parity (for non-null, non-NaN keys).
                    if idx.cols.len() == 1
                        && !key_vals[0].is_null_or_absent()
                        && !matches!(key_vals[0], ScalarValue::Float64(f) if f.is_nan())
                    {
                        let looked = src
                            .lookup_rows(idx.cols[0], &key_vals[0], None, &NeverCancel)
                            .unwrap_or_else(|e| {
                                panic!("[{ctx}] sec RowLookup({tname}, {}) failed: {e}", idx.name)
                            });
                        let lrows = flatten_owned_batches(&looked);
                        assert_eq!(
                            lrows.len(),
                            exp_rows.len(),
                            "[{ctx}] INVARIANT 4 VIOLATION: sec RowLookup({}, {key_vals:?}) len mismatch",
                            idx.name
                        );
                    }

                    // SQL index-accelerated WHERE predicate parity (when all key_vals have SQL literals).
                    let lits: Option<Vec<String>> = idx
                        .cols
                        .iter()
                        .zip(key_vals)
                        .map(|(&c, v)| {
                            Some(format!("{} = {}", def.columns[c].name, sql_literal(v)?))
                        })
                        .collect();
                    if let Some(conds) = lits {
                        let sql = format!("SELECT * FROM {tname} WHERE {}", conds.join(" AND "));
                        let qrows = qe
                            .query_sql_serial(&sql)
                            .unwrap_or_else(|e| panic!("[{ctx}] SQL `{sql}` failed: {e}"))
                            .rows();
                        assert_eq!(
                            qrows.len(),
                            exp_rows.len(),
                            "[{ctx}] INVARIANT 4 VIOLATION: SQL `{sql}` len {} != expected {} at seq={expected_seq}",
                            qrows.len(),
                            exp_rows.len()
                        );
                    }
                }
            }

            // Access path G: Search index parity (`ReadTx::search`, `search_source`, and SQL
            // `search()`/`LIKE`/`ILIKE`/`contains()`/`=~` pushdown vs unindexed brute-force oracle).
            let search_idxs: Vec<_> = expected
                .indexes
                .values()
                .filter(|i| i.table == *tname && i.kind == IndexKind::Search)
                .collect();
            if !search_idxs.is_empty() {
                let ref_qe = QueryEngine::new().with_table(
                    tname,
                    Arc::new(oracle_batch_source(tmodel)) as Arc<dyn TableSource>,
                );
                let assert_sql_eq = |sql: &str| {
                    let got = qe
                        .query_sql_serial(sql)
                        .unwrap_or_else(|e| panic!("[{ctx}] indexed SQL `{sql}` failed: {e}"))
                        .rows();
                    let exp = ref_qe
                        .query_sql_serial(sql)
                        .unwrap_or_else(|e| panic!("[{ctx}] oracle SQL `{sql}` failed: {e}"))
                        .rows();
                    let to_map = |rs: &[Vec<ScalarValue>]| -> BTreeMap<PkKey, Vec<ScalarValue>> {
                        rs.iter()
                            .map(|r| (PkKey::from_scalars(&tmodel.extract_pk(r)), r.clone()))
                            .collect()
                    };
                    let (gm, em) = (to_map(&got), to_map(&exp));
                    assert_eq!(
                        gm.len(),
                        em.len(),
                        "[{ctx}] INVARIANT 4 VIOLATION: SQL `{sql}` len {} != oracle {} at seq={expected_seq}",
                        gm.len(),
                        em.len()
                    );
                    for (k, er) in &em {
                        let gr = gm.get(k).unwrap_or_else(|| {
                            panic!("[{ctx}] INVARIANT 4 VIOLATION: SQL `{sql}` missed PK {k:?}")
                        });
                        assert!(
                            row_bit_eq(gr, er),
                            "[{ctx}] INVARIANT 4 VIOLATION: SQL `{sql}` row mismatch for PK {k:?}"
                        );
                    }
                };
                for idx in search_idxs {
                    let mut sample_toks = Vec::new();
                    for (_, row) in tmodel.rows.values() {
                        for &c in &idx.cols {
                            for tok in oracle_tokenize(oracle_row_text(&row[c])) {
                                if !sample_toks.contains(&tok) {
                                    sample_toks.push(tok);
                                }
                                if sample_toks.len() >= 4 {
                                    break;
                                }
                            }
                        }
                        if sample_toks.len() >= 4 {
                            break;
                        }
                    }
                    let mut queries = vec![String::from("__dbsty_absent_tok__")];
                    if let Some(t0) = sample_toks.first() {
                        queries.push(t0.clone());
                    }
                    if sample_toks.len() >= 2 {
                        queries.push(format!("{} {}", sample_toks[0], sample_toks[1]));
                    }
                    for q in &queries {
                        let q_toks_set: BTreeSet<String> = oracle_tokenize(q).into_iter().collect();
                        let q_toks_vec: Vec<String> = q_toks_set.iter().cloned().collect();
                        for req_all in [false, true] {
                            let sopts = SearchOptions {
                                require_all_terms: req_all,
                                ..SearchOptions::default()
                            };
                            let hits =
                                rtx.search(tname, &idx.name, q, &sopts).unwrap_or_else(|e| {
                                    panic!("[{ctx}] search({}, `{q}`) failed: {e}", idx.name)
                                });
                            let col_weights = rtx
                                .table_indexes(def.table_id)
                                .into_iter()
                                .find(|i| i.name == idx.name)
                                .map(|i| i.col_weights)
                                .unwrap_or_default();
                            let exp_scores = oracle_bm25f_scores(
                                tmodel,
                                &idx.cols,
                                &col_weights,
                                &q_toks_vec,
                                req_all,
                            );
                            let exp_pks: BTreeSet<PkKey> = exp_scores.keys().cloned().collect();
                            let got_pks: BTreeSet<PkKey> =
                                hits.iter().map(|h| PkKey::from_scalars(&h.pk)).collect();
                            assert_eq!(
                                got_pks, exp_pks,
                                "[{ctx}] INVARIANT 4 VIOLATION: ReadTx::search({}, `{q}`, all={req_all}) PK set mismatch at seq={expected_seq}",
                                idx.name
                            );
                            for w in hits.windows(2) {
                                assert!(
                                    w[0].score > 0.0
                                        && w[1].score > 0.0
                                        && w[0].score >= w[1].score,
                                    "[{ctx}] search score ordering broken"
                                );
                                if (w[0].score - w[1].score).abs() == 0.0 {
                                    assert!(
                                        PkKey::from_scalars(&w[0].pk)
                                            < PkKey::from_scalars(&w[1].pk),
                                        "[{ctx}] INVARIANT 4 VIOLATION: search tie-break (score DESC, pk ASC) broken"
                                    );
                                }
                            }
                            for h in &hits {
                                let k = PkKey::from_scalars(&h.pk);
                                assert!(row_bit_eq(&h.row, &tmodel.rows[&k].1));
                                let exp_s = exp_scores[&k];
                                assert!(
                                    (h.score - exp_s).abs() <= exp_s * 0.15 + 1e-5,
                                    "[{ctx}] BM25F score parity mismatch for pk={k:?}: got={} exp={exp_s}",
                                    h.score
                                );
                            }
                        }
                        let ssrc = rtx
                            .search_source(tname, &idx.name, q, &SearchOptions::default())
                            .unwrap_or_else(|e| panic!("[{ctx}] search_source failed: {e}"));
                        let srows = QueryEngine::new()
                            .with_table("hits", Arc::new(ssrc) as Arc<dyn TableSource>)
                            .query_sql_serial("SELECT * FROM hits")
                            .unwrap()
                            .rows();
                        let hits = rtx
                            .search(tname, &idx.name, q, &SearchOptions::default())
                            .unwrap();
                        assert_eq!(srows.len(), hits.len());
                    }
                    let col0 = &def.columns[idx.cols[0]];
                    if matches!(
                        col0.logical_type.unwrap_dict(),
                        LogicalType::Utf8 | LogicalType::Variant
                    ) {
                        let cn = &col0.name;
                        let probe = sample_toks
                            .first()
                            .map_or("xyz", String::as_str)
                            .replace('\'', "''");
                        assert_sql_eq(&format!(
                            "SELECT * FROM {tname} WHERE search({cn}, '{probe}')"
                        ));
                        assert_sql_eq(&format!(
                            "SELECT * FROM {tname} WHERE {cn} LIKE '%{probe}%'"
                        ));
                        assert_sql_eq(&format!(
                            "SELECT * FROM {tname} WHERE {cn} ILIKE '%{}%'",
                            probe.to_uppercase()
                        ));
                        assert_sql_eq(&format!(
                            "SELECT * FROM {tname} WHERE contains({cn}, '{probe}')"
                        ));
                        assert_sql_eq(&format!(
                            "SELECT * FROM {tname} WHERE search({cn}, '__dbsty_absent_tok__')"
                        ));
                        // Verify `TextSearchHint::Regex` pre-filter returns a sound superset of all
                        // matching rows (zero false negatives) across literal, alternation, `(?i)`,
                        // and non-quantifier `{...}` with `|`.
                        let re_probes = [
                            (probe.clone(), false),
                            (format!("{probe}|__dbsty_alt_tok__"), false),
                            (format!("(?i){}", probe.to_uppercase()), true),
                            (format!("zzzz{{x|{probe}}}"), false),
                        ];
                        for (pat, ci) in re_probes {
                            let mut re_hint = ScanHint::default();
                            re_hint
                                .text_hints
                                .push((idx.cols[0], TextSearchHint::Regex(pat.clone())));
                            let msrc = src
                                .open_source_with_hint(
                                    None,
                                    &[],
                                    None,
                                    None,
                                    &re_hint,
                                    &InlineExecutor,
                                    &NeverCancel,
                                )
                                .unwrap();
                            let mut cur = msrc.new_cursor();
                            let mut re_pks = BTreeSet::new();
                            let mut b = OwnedBatch::new_with_schema(&[], 0);
                            while cur.next_batch(&mut b, &NeverCancel).unwrap() {
                                for r in flatten_owned_batches(core::slice::from_ref(&b)) {
                                    re_pks.insert(PkKey::from_scalars(&tmodel.extract_pk(&r)));
                                }
                            }
                            let needle = if ci {
                                probe.to_lowercase()
                            } else {
                                probe.clone()
                            };
                            for (k, (_, r)) in &tmodel.rows {
                                let txt = oracle_row_text(&r[idx.cols[0]]);
                                let matches = if ci {
                                    txt.to_lowercase().contains(&needle)
                                } else {
                                    txt.contains(&needle)
                                };
                                if matches {
                                    assert!(
                                        re_pks.contains(k),
                                        "[{ctx}] INVARIANT 4 VIOLATION: TextSearchHint::Regex(`{pat}`) missed matching PK {k:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// **Invariant 5 (Zero space and file leaks):**
    /// Runs `db.verify()` and verifies page conservation (`verified_index_pages + free_index_pages
    /// == index_allocated_pages`). When `require_clean_directory` is `true` (after clean
    /// checkpoint/compact/close with zero active snapshots), also asserts zero orphan files in
    /// `SimVfs::durable_file_names()`.
    pub fn assert_zero_leaks(
        db: &DbEngine,
        vfs: &SimVfs,
        require_clean_directory: bool,
        ctx: &str,
    ) {
        let rep = db
            .verify()
            .unwrap_or_else(|e| panic!("[{ctx}] INVARIANT 5 VIOLATION: verify() failed: {e}"));
        let st = db.status();
        assert_eq!(
            rep.verified_index_pages + rep.free_index_pages,
            st.index_allocated_pages,
            "[{ctx}] INVARIANT 5 VIOLATION: page leak in INDEX: verified={} + free={} != allocated={}",
            rep.verified_index_pages,
            rep.free_index_pages,
            st.index_allocated_pages
        );
        assert_eq!(
            rep.live_tables,
            st.tables.len(),
            "[{ctx}] INVARIANT 5 VIOLATION: live_tables mismatch"
        );
        assert_eq!(
            rep.verified_sty_segments, st.live_sty_segments,
            "[{ctx}] INVARIANT 5 VIOLATION: verified_sty_segments mismatch"
        );
        assert_eq!(
            rep.verified_sidx_segments, st.live_sidx_segments,
            "[{ctx}] INVARIANT 5 VIOLATION: verified_sidx_segments mismatch"
        );
        assert_eq!(
            rep.verified_vlog_segments, st.live_vlog_segments,
            "[{ctx}] INVARIANT 5 VIOLATION: verified_vlog_segments mismatch"
        );

        if require_clean_directory {
            let durable = vfs.durable_file_names();
            let mut manifests = 0usize;
            let mut indexes = 0usize;
            let mut wals = 0usize;
            let mut stys = 0usize;
            let mut sidxs = 0usize;
            let mut vlogs = 0usize;
            for name in &durable {
                if name == "LOCK" || name == "CURRENT" {
                    continue;
                } else if name.starts_with("MANIFEST-") && name.ends_with(".mnf") {
                    manifests += 1;
                } else if name.starts_with("INDEX-") && name.ends_with(".idx") {
                    indexes += 1;
                } else if name.starts_with("WAL-") && name.ends_with(".wal") {
                    wals += 1;
                } else if name.starts_with("SEG-") && name.ends_with(".sty") {
                    stys += 1;
                } else if name.starts_with("SRCH-") && name.ends_with(".sidx") {
                    sidxs += 1;
                } else if name.starts_with("VLOG-") && name.ends_with(".vlg") {
                    vlogs += 1;
                } else {
                    panic!(
                        "[{ctx}] INVARIANT 5 VIOLATION: unexpected orphan file `{name}` in durable dir: {durable:?}"
                    );
                }
            }
            assert_eq!(
                manifests, 1,
                "[{ctx}] INVARIANT 5 VIOLATION: expected 1 MANIFEST file, got {manifests}: {durable:?}"
            );
            assert_eq!(
                indexes, 1,
                "[{ctx}] INVARIANT 5 VIOLATION: expected 1 INDEX file, got {indexes}: {durable:?}"
            );
            assert_eq!(
                wals, st.live_wal_segments,
                "[{ctx}] INVARIANT 5 VIOLATION: durable WAL file count {wals} != live_wal_segments {} ({durable:?})",
                st.live_wal_segments
            );
            assert_eq!(
                stys, rep.verified_sty_segments,
                "[{ctx}] INVARIANT 5 VIOLATION: durable SEG file count {stys} != verified {} ({durable:?})",
                rep.verified_sty_segments
            );
            assert_eq!(
                sidxs, rep.verified_sidx_segments,
                "[{ctx}] INVARIANT 5 VIOLATION: durable SRCH file count {sidxs} != verified {} ({durable:?})",
                rep.verified_sidx_segments
            );
            assert_eq!(
                vlogs, rep.verified_vlog_segments,
                "[{ctx}] INVARIANT 5 VIOLATION: durable VLOG file count {vlogs} != verified {} ({durable:?})",
                rep.verified_vlog_segments
            );
        }
    }
}
