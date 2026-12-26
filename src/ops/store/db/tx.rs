//! Transaction overlays (`TxOverlay`), [`WriteTx`], [`OptimisticTx`], superblock flips, VLog
//! staging, and the atomic WAL commit path.

use super::open::apply_catalog_edit;
use super::*;

const CONFLICT_RING_LEN: usize = 256;
type ConflictSlot = (
    CommitSeq,
    Sbbf256,
    Vec<Vec<u8>>,
    Vec<TableId>,
    (Vec<String>, Vec<String>),
);

#[derive(Default)]
pub(super) struct ConflictRing {
    slots: Vec<ConflictSlot>,
    head: usize,
}
impl ConflictRing {
    fn record(
        &mut self,
        seq: CommitSeq,
        keys: Vec<Vec<u8>>,
        ddl_tables: Vec<TableId>,
        created_names: (Vec<String>, Vec<String>),
    ) {
        let mut filter = Sbbf256::with_ndv(keys.len().max(1));
        for k in &keys {
            filter.insert_hash(xxh64_seed0(k));
        }
        let e = (seq, filter, keys, ddl_tables, created_names);
        if self.slots.len() < CONFLICT_RING_LEN {
            self.slots.push(e);
        } else {
            self.slots[self.head] = e;
            self.head = (self.head + 1) % CONFLICT_RING_LEN;
        }
    }
    fn has_conflict(
        &self,
        snap: CommitSeq,
        keys: &BTreeSet<Vec<u8>>,
        tables: &BTreeSet<TableId>,
        created: (&BTreeSet<String>, &BTreeSet<String>),
    ) -> bool {
        self.slots.iter().any(|(seq, f, ks, dt, (ctn, cin))| {
            *seq > snap
                && (dt.iter().any(|t| tables.contains(t))
                    || ctn.iter().any(|n| created.0.contains(n))
                    || cin.iter().any(|n| created.1.contains(n))
                    || keys
                        .iter()
                        .any(|k| f.contains_hash(xxh64_seed0(k)) && ks.iter().any(|ek| ek == k)))
        })
    }
}

impl WriterState {
    fn has_write_conflict(
        &self,
        snap: CommitSeq,
        cur_pub: CommitSeq,
        keys: &BTreeSet<Vec<u8>>,
        tables: &BTreeSet<TableId>,
        created: (&BTreeSet<String>, &BTreeSet<String>),
    ) -> Result<bool, DbError> {
        if cur_pub <= snap {
            return Ok(false);
        }
        if cur_pub - snap <= CONFLICT_RING_LEN as u64 {
            return Ok(self
                .rt
                .conflict_ring
                .has_conflict(snap, keys, tables, created));
        }
        let changed = |born: CommitSeq, drop: Option<CommitSeq>| {
            born > snap || drop.is_some_and(|d| d > snap)
        };
        if tables.iter().any(|t| {
            self.rt
                .tables_mvcc
                .get(t)
                .is_some_and(|vt| changed(vt.born_seq, vt.dropped_seq))
                || self
                    .rt
                    .indexes_mvcc
                    .values()
                    .any(|vi| vi.def.table_id == *t && changed(vi.born_seq, vi.dropped_seq))
        }) || created.0.iter().any(|n| {
            self.rt
                .tables_mvcc
                .values()
                .any(|vt| vt.def.name == *n && vt.born_seq > snap)
        }) || created.1.iter().any(|n| {
            self.rt
                .indexes_mvcc
                .values()
                .any(|vi| vi.def.name == *n && vi.born_seq > snap)
        }) {
            return Ok(true);
        }
        let cache = self.btree.page_cache();
        for k in keys {
            if lookup_mvcc_layers(&self.rt.mem_layers, k, cur_pub)?.is_some_and(|(s, _)| s > snap)
                || (self.roots.pages[1] != 0
                    && seek_mvcc_cached(
                        cache.as_ref(),
                        PageDomain::Pk,
                        self.roots.root(1),
                        k,
                        cur_pub,
                    )?
                    .is_some_and(|(s, _)| s > snap))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[derive(Clone, Copy)]
struct TxEnv<'a> {
    vfs: &'a dyn StoreVfs,
    view: &'a PublishedView,
    seq: CommitSeq,
    eager: bool,
}

#[derive(Debug, Clone)]
enum OverlayOp {
    CreateTable(TableDef),
    DropTable(String),
    CreateIndex(String, IndexDef),
    DropIndex(String),
    Put(Arc<str>, Vec<u8>, Vec<ScalarValue>),
    Delete(Arc<str>, Vec<u8>, Vec<ScalarValue>),
}

#[derive(Default)]
struct OverlayRowIndex {
    rows: BTreeMap<Vec<u8>, Option<usize>>,
    dirty_from: usize,
}

impl OverlayRowIndex {
    fn sync(&mut self, ops: &[OverlayOp]) {
        if self.dirty_from >= ops.len() {
            return;
        }
        for (i, op) in ops.iter().enumerate().skip(self.dirty_from) {
            match op {
                OverlayOp::Put(_, uk, _) => {
                    self.rows.insert(uk.clone(), Some(i));
                }
                OverlayOp::Delete(_, uk, _) => {
                    self.rows.insert(uk.clone(), None);
                }
                _ => {}
            }
        }
        self.dirty_from = ops.len();
    }
}

struct TxOverlay {
    ops: Vec<OverlayOp>,
    ddl_tables: BTreeMap<String, Option<TableDef>>,
    ddl_index_ops: Vec<OverlayOp>,
    /// Lazily populated map from `uk` (prefixed with 4-byte `table_id`) to `Some(op_idx)` in
    /// `self.ops` for `Put`, or `None` for `Delete`, avoiding both row deep-cloning and BTreeMap
    /// insertion cost on write-only batch inserts while keeping repeated `get()` calls $O(\log N)$.
    row_index: SyncLock<OverlayRowIndex>,
    old_base: BTreeMap<Vec<u8>, Option<Vec<ScalarValue>>>,
    sec: BTreeMap<Vec<u8>, Vec<u8>>,
    read_lock_keys: BTreeSet<Vec<u8>>,
    read_lock_tables: BTreeSet<TableId>,
    write_conflict_keys: BTreeSet<Vec<u8>>,
    write_touched_tables: BTreeSet<TableId>,
    created_table_names: BTreeSet<String>,
    created_index_names: BTreeSet<String>,
    last_table_name: Option<Arc<str>>,
    next_temp_tid: TableId,
    next_temp_iid: IndexId,
}

impl Default for TxOverlay {
    fn default() -> Self {
        Self {
            ops: Vec::new(),
            ddl_tables: BTreeMap::new(),
            ddl_index_ops: Vec::new(),
            row_index: SyncLock::new(OverlayRowIndex::default()),
            old_base: BTreeMap::new(),
            sec: BTreeMap::new(),
            read_lock_keys: BTreeSet::new(),
            read_lock_tables: BTreeSet::new(),
            write_conflict_keys: BTreeSet::new(),
            write_touched_tables: BTreeSet::new(),
            created_table_names: BTreeSet::new(),
            created_index_names: BTreeSet::new(),
            last_table_name: None,
            next_temp_tid: 0,
            next_temp_iid: 0,
        }
    }
}

impl TxOverlay {
    fn intern_table_name(&mut self, name: &str) -> Arc<str> {
        if let Some(ref cached) = self.last_table_name
            && cached.as_ref() == name
        {
            return Arc::clone(cached);
        }
        let arc: Arc<str> = Arc::from(name);
        self.last_table_name = Some(Arc::clone(&arc));
        arc
    }
    fn resolve_table_ref<'a>(&'a self, env: TxEnv<'a>, name: &str) -> Option<(&'a TableDef, bool)> {
        if let Some(ov) = self.ddl_tables.get(name) {
            return ov.as_ref().map(|d| (d, true));
        }
        env.view.table_by_name(name, env.seq).map(|d| (d, false))
    }
    fn resolve_table_ref_req<'a>(
        &'a self,
        env: TxEnv<'a>,
        name: &str,
    ) -> Result<(&'a TableDef, bool), DbError> {
        self.resolve_table_ref(env, name)
            .ok_or_else(|| DbError::NotFound(String::from(name)))
    }
    fn resolve_table(&self, env: TxEnv<'_>, name: &str) -> Option<(TableDef, bool)> {
        self.resolve_table_ref(env, name)
            .map(|(d, is_new)| (d.clone(), is_new))
    }
    fn resolve_table_req(&self, env: TxEnv<'_>, name: &str) -> Result<(TableDef, bool), DbError> {
        self.resolve_table(env, name)
            .ok_or_else(|| DbError::NotFound(String::from(name)))
    }
    fn row_at(&self, op_idx: usize) -> &[ScalarValue] {
        match &self.ops[op_idx] {
            OverlayOp::Put(_, _, r) => r,
            _ => unreachable!("TxOverlay::rows only references Put ops"),
        }
    }
    fn push_ddl(&mut self, op: OverlayOp) {
        self.ddl_index_ops.push(op.clone());
        self.ops.push(op);
    }
    fn has_any_indexes(&self, env: TxEnv<'_>) -> bool {
        !env.view.indexes.is_empty() || !self.ddl_index_ops.is_empty()
    }
    fn live_indexes(&self, env: TxEnv<'_>) -> Vec<(String, IndexDef, bool)> {
        let mut out: Vec<_> = vis(&env.view.indexes, env.seq)
            .filter_map(|i| {
                Some((
                    env.view.tables.get(&i.table_id)?.def.name.clone(),
                    i.clone(),
                    false,
                ))
            })
            .collect();
        for op in &self.ddl_index_ops {
            match op {
                OverlayOp::CreateTable(d) => out.retain(|(t, _, _)| t != &d.name),
                OverlayOp::DropTable(n) => out.retain(|(t, _, _)| t != n),
                OverlayOp::CreateIndex(t, d) => out.push((t.clone(), d.clone(), true)),
                OverlayOp::DropIndex(n) => out.retain(|(_, i, _)| i.name != *n),
                _ => {}
            }
        }
        out
    }
    fn effective_rows(
        &mut self,
        env: TxEnv<'_>,
        tdef: &TableDef,
        load_view: bool,
    ) -> Result<BTreeMap<Vec<u8>, Vec<ScalarValue>>, DbError> {
        let mut cur: BTreeMap<_, _> = if load_view {
            env.view
                .collect_visible_rows_with_pks(env.vfs, tdef, env.seq, None, &NeverCancel)?
                .into_iter()
                .collect()
        } else {
            BTreeMap::new()
        };
        let pfx = tdef.table_id.to_be_bytes();
        self.row_index.with(|idx| {
            idx.sync(&self.ops);
            for (k, v) in &idx.rows {
                if k.starts_with(&pfx) {
                    match v {
                        Some(op_idx) => {
                            cur.insert(k.clone(), self.row_at(*op_idx).to_vec());
                        }
                        None => {
                            cur.remove(k);
                        }
                    }
                }
            }
        });
        Ok(cur)
    }
    fn next_temp_id<T>(m: &BTreeMap<u32, T>, floor: u32, cur: &mut u32) -> u32 {
        let next = m
            .keys()
            .next_back()
            .map_or(1, |k| k.saturating_add(1))
            .max(floor)
            .max(*cur)
            .max(1);
        *cur = next.saturating_add(1);
        next
    }
    fn create_table(
        &mut self,
        env: TxEnv<'_>,
        name: &str,
        cols: Vec<ColumnSpec>,
        pk_cols: Vec<usize>,
    ) -> Result<TableId, TxError> {
        ensure!(
            self.resolve_table(env, name).is_none(),
            TxError::Db(DbError::AlreadyExists(String::from(name)))
        );
        let tid = Self::next_temp_id(
            &env.view.tables,
            env.view.next_table_id,
            &mut self.next_temp_tid,
        );
        let def = TableDef {
            table_id: tid,
            name: String::from(name),
            columns: cols,
            pk_cols,
        };
        def.validate()?;
        self.created_table_names.insert(String::from(name));
        self.ddl_tables
            .insert(String::from(name), Some(def.clone()));
        self.push_ddl(OverlayOp::CreateTable(def));
        Ok(tid)
    }
    fn drop_table(&mut self, env: TxEnv<'_>, name: &str) -> Result<(), TxError> {
        let (def, is_new) = self.resolve_table_req(env, name)?;
        let drop_iids: BTreeSet<_> = self
            .live_indexes(env)
            .into_iter()
            .filter(|(t, _, _)| t == name)
            .map(|(_, i, _)| i.index_id)
            .collect();
        self.sec
            .retain(|k, _| key_prefix_u32(k).is_none_or(|id| !drop_iids.contains(&id)));
        let pfx = def.table_id.to_be_bytes();
        self.row_index.with(|idx| {
            idx.sync(&self.ops);
            idx.rows.retain(|k, _| !k.starts_with(&pfx));
        });
        self.old_base.retain(|k, _| !k.starts_with(&pfx));
        if !is_new {
            self.write_touched_tables.insert(def.table_id);
        }
        self.ddl_tables.insert(String::from(name), None);
        self.push_ddl(OverlayOp::DropTable(String::from(name)));
        Ok(())
    }
    fn create_index(
        &mut self,
        env: TxEnv<'_>,
        table: &str,
        spec: (&str, Vec<usize>, IndexKind, Vec<u16>),
    ) -> Result<IndexId, TxError> {
        let (tdef, is_new) = self.resolve_table_req(env, table)?;
        let (name, cols, kind, col_weights) = spec;
        ensure!(
            self.live_indexes(env)
                .iter()
                .all(|(_, i, _)| i.name != name),
            TxError::Db(DbError::AlreadyExists(String::from(name)))
        );
        let iid = Self::next_temp_id(
            &env.view.indexes,
            env.view.next_index_id,
            &mut self.next_temp_iid,
        );
        let def = IndexDef {
            index_id: iid,
            table_id: tdef.table_id,
            name: String::from(name),
            cols,
            kind,
            col_weights,
        };
        def.validate(&tdef)?;
        if def.kind == IndexKind::Unique {
            let cur = self.effective_rows(env, &tdef, env.eager && !is_new)?;
            let mut tmp = BTreeMap::new();
            backfill_sec_index(&def, cur, Some(&mut tmp))?;
            self.sec.extend(tmp);
        }
        if !is_new {
            self.write_touched_tables.insert(tdef.table_id);
        }
        self.created_index_names.insert(String::from(name));
        self.push_ddl(OverlayOp::CreateIndex(String::from(table), def));
        Ok(iid)
    }
    fn drop_index(&mut self, env: TxEnv<'_>, name: &str) -> Result<(), TxError> {
        let (_, def, is_new) = self
            .live_indexes(env)
            .into_iter()
            .find(|(_, i, _)| i.name == name)
            .ok_or_else(|| TxError::Db(DbError::NotFound(String::from(name))))?;
        let pfx = def.index_id.to_be_bytes();
        self.sec.retain(|k, _| !k.starts_with(&pfx));
        if !is_new {
            self.write_touched_tables.insert(def.table_id);
        }
        self.push_ddl(OverlayOp::DropIndex(String::from(name)));
        Ok(())
    }
    fn track_write(&mut self, tid: TableId, is_new: bool, uk: &[u8]) {
        if !is_new {
            self.write_touched_tables.insert(tid);
            self.write_conflict_keys.insert(uk.to_vec());
        }
    }
    fn uniq_indexes_for(&self, env: TxEnv<'_>, table: &str) -> (Vec<IndexDef>, BTreeSet<IndexId>) {
        let (mut idxs, mut new_iids) = (Vec::new(), BTreeSet::new());
        for (t, i, ni) in self.live_indexes(env) {
            if t == table && i.kind == IndexKind::Unique {
                if ni {
                    new_iids.insert(i.index_id);
                }
                idxs.push(i);
            }
        }
        (idxs, new_iids)
    }
    fn update_unique_sec_with(
        &mut self,
        env: TxEnv<'_>,
        def: &TableDef,
        is_new: bool,
        uniq: (&[IndexDef], &BTreeSet<IndexId>),
        uk: &[u8],
        new_row: Option<&[ScalarValue]>,
    ) -> Result<(), TxError> {
        if uniq.0.is_empty() {
            return Ok(());
        }
        let rctx = env.view.ctx(env.vfs);
        let staged = self.row_index.with(|idx| {
            idx.sync(&self.ops);
            idx.rows.get(uk).copied()
        });
        let old_row = match staged {
            Some(Some(op_idx)) => Some(self.row_at(op_idx).to_vec()),
            Some(None) => None,
            None if env.eager && !is_new => {
                let base = rctx.get_row(&env.view.mem_layers, &def.columns, uk, env.seq, None)?;
                self.old_base.insert(uk.to_vec(), base.clone());
                base
            }
            None => None,
        };
        apply_sec_row_delta(
            uniq.0,
            uk,
            old_row.as_deref(),
            new_row,
            &mut self.sec,
            |idx, k, staged| {
                check_unique_owner(idx, k, uk, staged, || {
                    if env.eager && !is_new && !uniq.1.contains(&idx.index_id) {
                        rctx.resolve_sec_unique(&env.view.mem_sec_layers, k, env.seq)
                    } else {
                        Ok(None)
                    }
                })
            },
        )
    }
    fn put_with(
        &mut self,
        env: TxEnv<'_>,
        def: &TableDef,
        is_new: bool,
        uniq: (&[IndexDef], &BTreeSet<IndexId>),
        row: Vec<ScalarValue>,
    ) -> Result<(), TxError> {
        validate_row_against_cols(&row, &def.columns)?;
        let mut uk = Vec::new();
        encode_pk_key_from_row(def.table_id, &def.pk_cols, &row, &mut uk)?;
        self.update_unique_sec_with(env, def, is_new, uniq, &uk, Some(&row))?;
        self.track_write(def.table_id, is_new, &uk);
        let tname = self.intern_table_name(&def.name);
        if !uniq.0.is_empty() {
            let op_idx = self.ops.len();
            self.row_index.with(|idx| {
                idx.sync(&self.ops);
                idx.rows.insert(uk.clone(), Some(op_idx));
                idx.dirty_from = op_idx + 1;
            });
            self.ops.push(OverlayOp::Put(tname, uk, row));
        } else {
            self.ops.push(OverlayOp::Put(tname, uk, row));
        }
        Ok(())
    }
    fn put(&mut self, env: TxEnv<'_>, table: &str, row: Vec<ScalarValue>) -> Result<(), TxError> {
        if !self.has_any_indexes(env) {
            let (def, is_new) = self.resolve_table_ref_req(env, table)?;
            validate_row_against_cols(&row, &def.columns)?;
            let tid = def.table_id;
            let mut uk = Vec::new();
            encode_pk_key_from_row(tid, &def.pk_cols, &row, &mut uk)?;
            self.track_write(tid, is_new, &uk);
            let tname = self.intern_table_name(table);
            self.ops.push(OverlayOp::Put(tname, uk, row));
            return Ok(());
        }
        let (def, is_new) = self.resolve_table_req(env, table)?;
        let (idxs, new_iids) = self.uniq_indexes_for(env, &def.name);
        self.put_with(env, &def, is_new, (&idxs, &new_iids), row)
    }
    fn put_batch(
        &mut self,
        env: TxEnv<'_>,
        table: &str,
        batch: &VectorBatch<'_>,
    ) -> Result<usize, TxError> {
        let (def, is_new) = self.resolve_table_req(env, table)?;
        let (idxs, new_iids) = if self.has_any_indexes(env) {
            self.uniq_indexes_for(env, &def.name)
        } else {
            (Vec::new(), BTreeSet::new())
        };
        let uniq = (idxs.as_slice(), &new_iids);
        let mut put_at = |r| self.put_with(env, &def, is_new, uniq, row_from_batch(batch, r));
        if let Some(sel) = &batch.sel {
            for &p in sel {
                put_at(p as usize)?;
            }
            Ok(sel.len())
        } else {
            for r in 0..batch.raw_len {
                put_at(r)?;
            }
            Ok(batch.raw_len)
        }
    }
    fn resolve_pk(
        &self,
        env: TxEnv<'_>,
        table: &str,
        pk: &[ScalarValue],
    ) -> Result<(TableDef, bool, Vec<u8>), DbError> {
        let (def, is_new) = self.resolve_table_req(env, table)?;
        validate_pk_len(pk, &def)?;
        let mut uk = Vec::new();
        encode_pk_key(def.table_id, pk, &mut uk)?;
        Ok((def, is_new, uk))
    }
    fn delete(&mut self, env: TxEnv<'_>, table: &str, pk: &[ScalarValue]) -> Result<(), TxError> {
        let (def, is_new, uk) = self.resolve_pk(env, table, pk)?;
        if self.has_any_indexes(env) {
            let (idxs, new_iids) = self.uniq_indexes_for(env, &def.name);
            self.update_unique_sec_with(env, &def, is_new, (&idxs, &new_iids), &uk, None)?;
        }
        self.track_write(def.table_id, is_new, &uk);
        let tname = self.intern_table_name(table);
        self.ops.push(OverlayOp::Delete(tname, uk, pk.to_vec()));
        Ok(())
    }
    fn get(
        &self,
        env: TxEnv<'_>,
        table: &str,
        pk: &[ScalarValue],
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let (def, is_new) = self.resolve_table_ref_req(env, table)?;
        validate_pk_len(pk, def)?;
        let mut stack_buf = [0u8; 64];
        let mut heap_buf = Vec::new();
        let uk: &[u8] = if let Some(n) = encode_pk_key_inline(def.table_id, pk, &mut stack_buf)? {
            &stack_buf[..n]
        } else {
            encode_pk_key(def.table_id, pk, &mut heap_buf)?;
            &heap_buf
        };
        if !self.ops.is_empty() {
            let hit = self.row_index.with(|idx| {
                idx.sync(&self.ops);
                idx.rows.get(uk).copied()
            });
            if let Some(ov) = hit {
                return Ok(ov.map(|op_idx| self.row_at(op_idx).to_vec()));
            }
        }
        if is_new {
            Ok(None)
        } else {
            env.view
                .ctx(env.vfs)
                .get_row(&env.view.mem_layers, &def.columns, uk, env.seq, None)
        }
    }
    fn rollback_to(&mut self, env: TxEnv<'_>, sp: usize) {
        if sp >= self.ops.len() {
            return;
        }
        self.ops.truncate(sp);
        let (replay, rlk, rlt) = (
            core::mem::take(&mut self.ops),
            core::mem::take(&mut self.read_lock_keys),
            core::mem::take(&mut self.read_lock_tables),
        );
        *self = Self {
            read_lock_keys: rlk,
            read_lock_tables: rlt,
            ..Self::default()
        };
        for op in replay {
            let _ = match op {
                OverlayOp::CreateTable(d) => self
                    .create_table(env, &d.name, d.columns, d.pk_cols)
                    .map(|_| ()),
                OverlayOp::DropTable(n) => self.drop_table(env, &n),
                OverlayOp::CreateIndex(t, d) => self
                    .create_index(env, &t, (&d.name, d.cols, d.kind, d.col_weights))
                    .map(|_| ()),
                OverlayOp::DropIndex(n) => self.drop_index(env, &n),
                OverlayOp::Put(t, _, r) => self.put(env, &t, r),
                OverlayOp::Delete(t, _, p) => self.delete(env, &t, &p),
            };
        }
    }
}

macro_rules! tx_env {
    ($tx:expr, $eager:expr) => {
        TxEnv {
            vfs: $tx.engine.vfs.as_ref(),
            view: &$tx.view,
            seq: $tx.read_seq,
            eager: $eager,
        }
    };
}

macro_rules! impl_tx_overlay_methods {
    ($eager:expr) => {
        /// Creates a new table in the database catalog.
        pub fn create_table(
            &mut self,
            name: &str,
            cols: Vec<ColumnSpec>,
            pk_cols: Vec<usize>,
        ) -> Result<TableId, TxError> {
            self.overlay
                .create_table(tx_env!(self, $eager), name, cols, pk_cols)
        }
        /// Drops an existing table from the database catalog.
        pub fn drop_table(&mut self, name: &str) -> Result<(), TxError> {
            self.overlay.drop_table(tx_env!(self, $eager), name)
        }
        /// Creates a secondary or search index on `table`.
        pub fn create_index(
            &mut self,
            table: &str,
            name: &str,
            cols: Vec<usize>,
            kind: IndexKind,
        ) -> Result<IndexId, TxError> {
            self.overlay
                .create_index(tx_env!(self, $eager), table, (name, cols, kind, Vec::new()))
        }
        /// Drops an existing secondary or search index by globally unique `name`.
        pub fn drop_index(&mut self, name: &str) -> Result<(), TxError> {
            self.overlay.drop_index(tx_env!(self, $eager), name)
        }
        /// Inserts or replaces a row in `table`.
        pub fn put(&mut self, table: &str, row: Vec<ScalarValue>) -> Result<(), TxError> {
            self.overlay.put(tx_env!(self, $eager), table, row)
        }
        /// Inserts or replaces every active row of a columnar [`VectorBatch`] into `table`.
        pub fn put_batch(
            &mut self,
            table: &str,
            batch: &VectorBatch<'_>,
        ) -> Result<usize, TxError> {
            let sp = self.savepoint();
            let res = self.overlay.put_batch(tx_env!(self, $eager), table, batch);
            if res.is_err() {
                self.rollback_to(sp);
            }
            res
        }
        /// Deletes the row identified by `pk` from `table`.
        pub fn delete(&mut self, table: &str, pk: &[ScalarValue]) -> Result<(), TxError> {
            self.overlay.delete(tx_env!(self, $eager), table, pk)
        }
        /// Point-fetches a row by primary key, reflecting uncommitted writes in this transaction (RYOW).
        pub fn get(
            &self,
            table: &str,
            pk: &[ScalarValue],
        ) -> Result<Option<Vec<ScalarValue>>, DbError> {
            self.overlay.get(tx_env!(self, $eager), table, pk)
        }
        /// Records a savepoint handle for [`Self::rollback_to`].
        #[must_use]
        pub fn savepoint(&mut self) -> usize {
            self.overlay.ops.len()
        }
        /// Discards all mutations made after savepoint `sp`.
        pub fn rollback_to(&mut self, sp: usize) {
            self.overlay.rollback_to(tx_env!(self, $eager), sp);
        }
        /// Aborts this transaction, discarding all uncommitted writes.
        pub fn abort(self) {}
        /// Alias for [`Self::abort`].
        pub fn rollback(self) {}
    };
}

/// Exclusive read-write transaction with Read-Your-Own-Writes, savepoints, and atomic WAL commit.
pub struct WriteTx {
    engine: Arc<DbEngine>,
    _permit: OwnedWritePermit,
    read_seq: CommitSeq,
    view: Arc<PublishedView>,
    overlay: TxOverlay,
}
impl WriteTx {
    impl_tx_overlay_methods!(true);
    /// Atomically commits all buffered mutations to VLog/WAL and publishes the new [`CommitSeq`].
    pub fn commit(self) -> Result<CommitSeq, TxError> {
        let Self {
            engine,
            _permit,
            overlay,
            ..
        } = self;
        engine.commit_overlay_with_permit(overlay, None)
    }
}

/// Optimistic Snapshot Isolation transaction enforcing First-Committer-Wins at [`Self::commit`].
pub struct OptimisticTx {
    engine: Arc<DbEngine>,
    slot_idx: Option<usize>,
    read_seq: CommitSeq,
    view: Arc<PublishedView>,
    overlay: TxOverlay,
}
impl OptimisticTx {
    /// Returns the MVCC commit sequence pinned when this transaction began.
    #[must_use]
    pub const fn read_seq(&self) -> CommitSeq {
        self.read_seq
    }
    /// Alias for [`Self::read_seq`].
    #[must_use]
    pub const fn snapshot_seq(&self) -> CommitSeq {
        self.read_seq
    }
    impl_tx_overlay_methods!(false);
    /// Point-fetches a row and registers its primary key in the write-conflict set (FCW intent).
    pub fn get_for_update(
        &mut self,
        table: &str,
        pk: &[ScalarValue],
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let (def, is_new, uk) = self.overlay.resolve_pk(tx_env!(self, false), table, pk)?;
        if !is_new {
            self.overlay.read_lock_tables.insert(def.table_id);
            self.overlay.read_lock_keys.insert(uk);
        }
        self.get(table, pk)
    }
    /// Validates First-Committer-Wins against commits since `read_seq` and commits atomically.
    pub fn commit(mut self) -> Result<CommitSeq, TxError> {
        let permit = WritePermit::acquire(&self.engine.write_busy);
        let mut overlay = core::mem::take(&mut self.overlay);
        let mut ckeys = core::mem::take(&mut overlay.write_conflict_keys);
        ckeys.extend(core::mem::take(&mut overlay.read_lock_keys));
        let mut ctbls = core::mem::take(&mut overlay.write_touched_tables);
        ctbls.extend(core::mem::take(&mut overlay.read_lock_tables));
        let cnames = core::mem::take(&mut overlay.created_table_names);
        let cidx_names = core::mem::take(&mut overlay.created_index_names);
        let res = self.engine.commit_overlay_with_permit(
            overlay,
            Some((self.read_seq, &ckeys, &ctbls, (&cnames, &cidx_names))),
        );
        drop(permit);
        if let Some(idx) = self.slot_idx.take() {
            self.engine.snapshots.unpin(idx);
        }
        res
    }
}
impl Drop for OptimisticTx {
    fn drop(&mut self) {
        if let Some(idx) = self.slot_idx.take() {
            self.engine.snapshots.unpin(idx);
        }
    }
}

impl DbEngine {
    /// Creates a secondary or search index on `table` in a single committed write transaction.
    pub fn create_index(
        self: &Arc<Self>,
        table: &str,
        name: &str,
        cols: Vec<usize>,
        kind: IndexKind,
    ) -> Result<IndexId, TxError> {
        self.create_index_with_weights(table, name, cols, kind, Vec::new())
    }
    /// Creates an index with explicit BM25F column weights (for [`IndexKind::Search`]).
    pub fn create_index_with_weights(
        self: &Arc<Self>,
        table: &str,
        name: &str,
        cols: Vec<usize>,
        kind: IndexKind,
        col_weights: Vec<u16>,
    ) -> Result<IndexId, TxError> {
        let mut w = self.begin_write()?;
        let id =
            w.overlay
                .create_index(tx_env!(w, true), table, (name, cols, kind, col_weights))?;
        w.commit()?;
        Ok(id)
    }
    /// Drops a live secondary or search index by globally unique `name`.
    pub fn drop_index(self: &Arc<Self>, name: &str) -> Result<(), TxError> {
        let mut w = self.begin_write()?;
        w.drop_index(name)?;
        w.commit()?;
        Ok(())
    }

    /// Begins an exclusive read-write transaction (RYOW + savepoints + conflict-free commit).
    pub fn begin_write(self: &Arc<Self>) -> Result<WriteTx, TxError> {
        self.check_state(true)?;
        let permit = OwnedWritePermit::acquire(self);
        self.finish_begin_write(permit)
    }
    /// Non-blocking variant of [`Self::begin_write`]: returns [`TxError::Busy`] immediately if
    /// another exclusive write transaction is already active.
    pub fn try_begin_write(self: &Arc<Self>) -> Result<WriteTx, TxError> {
        self.check_state(true)?;
        let permit = OwnedWritePermit::try_acquire(self).ok_or(TxError::Busy)?;
        self.finish_begin_write(permit)
    }
    fn finish_begin_write(self: &Arc<Self>, permit: OwnedWritePermit) -> Result<WriteTx, TxError> {
        self.check_state(true)?;
        Ok(WriteTx {
            engine: Arc::clone(self),
            _permit: permit,
            read_seq: self.published_commit_seq.load(Ordering::Acquire),
            view: self.published.with(|v| Arc::clone(v)),
            overlay: TxOverlay::default(),
        })
    }
    /// Begins an optimistic Snapshot Isolation transaction with First-Committer-Wins detection.
    pub fn begin_optimistic_tx(self: &Arc<Self>) -> Result<OptimisticTx, TxError> {
        self.check_state(true)?;
        let (slot_idx, read_seq) = self.snapshots.pin(&self.published_commit_seq)?;
        Ok(OptimisticTx {
            engine: Arc::clone(self),
            slot_idx: Some(slot_idx),
            read_seq,
            view: self.published.with(|v| Arc::clone(v)),
            overlay: TxOverlay::default(),
        })
    }

    // ---- Shared Law-3 Superblock Flip, VLog Staging & WAL Commit ----

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_next_superblock(
        &self,
        ws: &WriterState,
        new_roots: CowRoots,
        new_alloc: u64,
        ckpt: Option<(CommitSeq, SegmentId)>,
        clean: bool,
        mid: SegmentId,
        mlen: u64,
        mcrc: u32,
    ) -> Result<SuperblockSlot, DbError> {
        let mut next = ws.current_slot;
        next.slot_index = next.next_slot_index();
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(DbError::CorruptSuperblock("gen ovf"))?;
        next.state_flags = if clean {
            SUPERBLOCK_FLAG_CLEAN_SHUTDOWN
        } else {
            0
        } | if self.opts.durability == Durability::Immediate {
            SUPERBLOCK_FLAG_STRICT_DURABILITY
        } else {
            0
        };
        if let Some((s, w)) = ckpt {
            (next.checkpoint_commit_seq, next.min_live_wal_id) = (s, w);
        }
        (next.next_tx_id, next.next_file_id) =
            (self.next_tx_id.load(Ordering::Acquire), ws.next_file_id);
        (
            next.active_manifest_id,
            next.active_manifest_valid_len,
            next.active_manifest_crc32c_masked,
        ) = (mid, mlen, mcrc);
        (next.index_allocated_pages, next.root_pages, next.root_crcs) =
            (new_alloc, new_roots.pages, new_roots.crcs);
        let next_live_rows = if ckpt.is_some() || ws.rt.mem_layers.is_empty() {
            ws.live_rows
        } else {
            ws.current_slot.live_rows
        };
        (next.logical_clock_watermark, next.live_rows) =
            (self.logical_clock.load(Ordering::Acquire), next_live_rows);
        Ok(next)
    }

    pub(super) fn persist_superblock_flip(
        &self,
        ws: &mut WriterState,
        edits: &[VersionEdit],
        new_roots: CowRoots,
        new_alloc: u64,
        ckpt: Option<(CommitSeq, SegmentId)>,
        clean: bool,
    ) -> Result<(), DbError> {
        let mlog = ws
            .rt
            .manifest
            .as_mut()
            .ok_or(DbError::CorruptManifest("missing ManifestLog"))?;
        let wal_slice: &[VersionEdit] = if ckpt.is_some() {
            &ws.rt.pending_wal_edits
        } else {
            &[]
        };
        let has_manifest_edits =
            !wal_slice.is_empty() || !ws.rt.pending_maint_edits.is_empty() || !edits.is_empty();
        let (mlog_ckpt, mid, mlen, mcrc) = if has_manifest_edits {
            let ck = mlog.checkpoint();
            let all_edits: Vec<_> = wal_slice
                .iter()
                .chain(&ws.rt.pending_maint_edits)
                .chain(edits)
                .cloned()
                .collect();
            let (mlen, mcrc) = self.guard_write(mlog.append_edits(&all_edits))?;
            self.guard_sync(mlog.sync_data())?;
            (Some(ck), mlog.manifest_id(), mlen, mcrc)
        } else {
            (
                None,
                ws.current_slot.active_manifest_id,
                ws.current_slot.active_manifest_valid_len,
                ws.current_slot.active_manifest_crc32c_masked,
            )
        };
        let next =
            self.build_next_superblock(ws, new_roots, new_alloc, ckpt, clean, mid, mlen, mcrc)?;
        if let Err(e) = self.write_and_sync_slot(ws, &next) {
            if let Some(ck) = mlog_ckpt
                && self.state() == EngineState::Ready
                && ws.rt.manifest.as_mut().unwrap().rollback(ck).is_err()
            {
                self.poison_io();
                return Err(DbError::IoPoisoned);
            }
            return Err(e);
        }
        ws.btree.on_superblock_synced();
        if ckpt.is_some() {
            ws.rt.pending_wal_edits.clear();
        }
        ws.rt.pending_maint_edits.clear();
        for e in edits {
            ws.catalog.apply_edit(e.clone())?;
        }
        (ws.roots, ws.index_allocated_pages, ws.current_slot) = (new_roots, new_alloc, next);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_cow_and_flip(
        &self,
        ws: &mut WriterState,
        ops: (&[KvOp], &[KvOp]),
        edits: &[VersionEdit],
        seqs: (CommitSeq, CommitSeq),
        ckpt: Option<(CommitSeq, SegmentId)>,
        staged: &[String],
        on_synced: impl FnOnce(&mut WriterState),
    ) -> Result<u64, DbError> {
        let res = (|| -> Result<u64, DbError> {
            let mut batches = Vec::with_capacity(2);
            if !ops.0.is_empty() {
                batches.push((PageDomain::Pk, ops.0));
            }
            if !ops.1.is_empty() {
                batches.push((PageDomain::SecIdx, ops.1));
            }
            let (nr, na, rec) = self.guard_write(ws.btree.apply_batches(
                ws.roots,
                ws.index_allocated_pages,
                seqs.0,
                &batches,
                seqs.1,
            ))?;
            self.guard_sync(ws.btree.sync_data())?;
            self.persist_superblock_flip(ws, edits, nr, na, ckpt, false)?;
            on_synced(ws);
            self.publish_view(ws);
            Ok(rec)
        })();
        if res.is_err() {
            self.cleanup_staged_if_ready(staged);
        }
        res
    }

    pub(super) fn create_synced_vlog(&self, vid: SegmentId) -> Result<VLogWriter, DbError> {
        let vw = self.guard_write(VLogWriter::create_unsynced(self.vfs.as_ref(), vid))?;
        self.guard_sync(vw.sync_data())?;
        self.sync_dir()?;
        Ok(vw)
    }

    pub(super) fn sync_active_vlog_stats(
        &self,
        ws: &WriterState,
        extra_dead: &[(SegmentId, u64)],
        edits: &mut Vec<VersionEdit>,
    ) -> Result<(), DbError> {
        if let Some(ref vw) = ws.rt.active_vlog {
            self.guard_sync(vw.sync_data())?;
            let (vid, nlen) = (vw.file_id(), vw.len());
            let bump: u64 = extra_dead
                .iter()
                .filter(|&&(v, _)| v == vid)
                .map(|&(_, d)| d)
                .sum();
            let dead = ws
                .catalog
                .vlogs
                .get(&vid)
                .map_or(0, |m| m.dead_bytes)
                .saturating_add(bump)
                .min(nlen);
            edits.push(VersionEdit::UpdateVLogStats(VLogFileMeta {
                vlog_id: vid,
                total_bytes: nlen,
                dead_bytes: dead,
            }));
        }
        Ok(())
    }

    fn ensure_active_vlog(
        &self,
        ws: &mut WriterState,
        edits: &mut Vec<VersionEdit>,
        created_vlogs: &mut Vec<SegmentId>,
    ) -> Result<(), DbError> {
        if ws
            .rt
            .active_vlog
            .as_ref()
            .is_some_and(|v| !v.should_rollover(self.opts.vlog_rollover_bytes))
        {
            return Ok(());
        }
        if let Some(ref existing) = ws.rt.active_vlog {
            self.guard_sync(existing.sync_data())?;
        }
        let vid = ws.alloc_file_id();
        ws.rt.active_vlog = Some(self.create_synced_vlog(vid)?);
        created_vlogs.push(vid);
        ws.rt.vlog_readers.insert(
            vid,
            open_ro(self.vfs.as_ref(), &SegmentKind::VLog.file_name(vid))?,
        );
        edits.push(VersionEdit::AddVLog(VLogFileMeta {
            vlog_id: vid,
            total_bytes: 0,
            dead_bytes: 0,
        }));
        Ok(())
    }

    fn rollback_created_vlogs(
        &self,
        ws: &mut WriterState,
        created_vlogs: &[SegmentId],
        prev_vlog: Option<(SegmentId, u64)>,
    ) {
        if self.state() != EngineState::Ready {
            return;
        }
        if !created_vlogs.is_empty() {
            ws.rt.active_vlog = None;
            let names: Vec<_> = created_vlogs
                .iter()
                .map(|&vid| {
                    ws.rt.vlog_readers.remove(&vid);
                    SegmentKind::VLog.file_name(vid)
                })
                .collect();
            self.cleanup_staged_if_ready(&names);
            if let Some((pid, plen)) = prev_vlog
                && let Ok(f) = self.vfs.open_file(&SegmentKind::VLog.file_name(pid))
                && let Ok(mut vw) = VLogWriter::open_append(f, pid)
            {
                let _ = vw.truncate_unsynced(plen);
                ws.rt.active_vlog = Some(vw);
            }
        } else if let Some((pid, plen)) = prev_vlog
            && let Some(ref mut vw) = ws.rt.active_vlog
            && vw.file_id() == pid
            && vw.len() > plen
        {
            let _ = vw.truncate_unsynced(plen);
        }
    }

    fn commit_overlay_with_permit(
        &self,
        overlay: TxOverlay,
        opt_check: Option<OptCheck<'_>>,
    ) -> Result<CommitSeq, TxError> {
        self.check_state(true)?;
        if overlay.ops.is_empty() {
            let cur_pub = self.published_commit_seq.load(Ordering::Acquire);
            if let Some((snap, ckeys, ctbls, cnames)) = opt_check
                && self
                    .writer
                    .with(|ws| ws.has_write_conflict(snap, cur_pub, ckeys, ctbls, cnames))?
            {
                return Err(TxError::WriteConflict);
            }
            return Ok(cur_pub);
        }
        let (new_seq, written_bytes, need_sidx_backfill) = self
            .writer
            .with(|ws| self.commit_locked(ws, overlay, opt_check))?;
        if need_sidx_backfill {
            match self.writer.with(|ws| self.flush_locked_inner(ws)) {
                Ok(_) | Err(DbError::Io(_)) => {}
                Err(DbError::IoPoisoned) => return Err(TxError::IoPoisoned),
                Err(e) => return Err(TxError::Db(e)),
            }
        }
        if self.opts.auto_maintenance_mult > 0 && written_bytes > 0 {
            let budget = written_bytes.saturating_mul(self.opts.auto_maintenance_mult);
            if let Err(DbError::IoPoisoned) = self
                .writer
                .with(|ws| self.step_maintenance_inner(ws, budget))
            {
                return Err(TxError::IoPoisoned);
            }
        }
        Ok(new_seq)
    }

    fn commit_locked(
        &self,
        ws: &mut WriterState,
        overlay: TxOverlay,
        opt_check: Option<OptCheck<'_>>,
    ) -> Result<(CommitSeq, usize, bool), TxError> {
        let cur_pub = self.published_commit_seq.load(Ordering::Acquire);
        if let Some((snap, ck, ct, cn)) = opt_check {
            ensure!(
                !ws.has_write_conflict(snap, cur_pub, ck, ct, cn)?,
                TxError::WriteConflict
            );
        }
        let commit_seq = cur_pub
            .checked_add(1)
            .ok_or(DbError::CorruptWalInterior("seq ovf"))?;
        let tx_id = self.next_tx_id.fetch_add(1, Ordering::AcqRel);
        let prev_vlog = ws.rt.active_vlog.as_ref().map(|v| (v.file_id(), v.len()));
        let mut created_vlogs = Vec::new();
        let (mut st_cat, mut st_rows, mut st_sec) = (
            ws.catalog.clone(),
            BTreeMap::<Vec<u8>, Option<Vec<ScalarValue>>>::new(),
            BTreeMap::<Vec<u8>, Vec<u8>>::new(),
        );
        let mut wal_enc = WalBatchEncoder::new(
            tx_id,
            commit_seq,
            cur_pub as u32,
            overlay.ops.len().saturating_mul(128).min(4 * 1024 * 1024),
        )?;
        let mut new_mem = BTreeMap::new();
        let (mut mem_added, mut written_bytes, mut live_delta, mut wrote_vlog) =
            (0usize, 0usize, 0i64, false);
        let (mut wkeys, mut ddl_t, mut cnames, mut cidx_names, mut edits, mut vdead) = (
            Vec::with_capacity(overlay.ops.len()),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let is_exclusive = opt_check.is_none();
        let mut old_base = overlay.old_base;
        let idx_cache = ws.btree.page_cache();
        let mut active_sec_cache = BTreeMap::<TableId, Vec<IndexDef>>::new();
        let mut created_search = Vec::new();
        let mut staged_mem_search = None::<BTreeMap<IndexId, Arc<MemSearchDelta>>>;
        let need_st_rows = !ws.catalog.indexes.is_empty()
            || !ws.rt.mem_search.is_empty()
            || overlay
                .ops
                .iter()
                .any(|op| matches!(op, OverlayOp::CreateIndex(..)));
        let track_vdead = !ws.catalog.vlogs.is_empty();
        let mut touched_vkeys = BTreeSet::<Vec<u8>>::new();
        let mut last_tid: Option<(Arc<str>, TableId)> = None;

        let stage_res: Result<(), TxError> = (|| {
            for op in overlay.ops {
                let is_put = matches!(op, OverlayOp::Put(..));
                match op {
                    OverlayOp::CreateTable(mut def) => {
                        ensure!(
                            !st_cat.table_names.contains_key(&def.name),
                            TxError::Db(DbError::AlreadyExists(def.name))
                        );
                        def.table_id = st_cat.next_table_id.max(1);
                        def.validate()?;
                        ddl_t.push(def.table_id);
                        cnames.push(def.name.clone());
                        wal_enc.create_table(&def)?;
                        let e = VersionEdit::CreateTable(def);
                        st_cat.apply_edit(e.clone())?;
                        edits.push(e);
                        last_tid = None;
                    }
                    OverlayOp::DropTable(name) => {
                        let Some(&tid) = st_cat.table_names.get(&name) else {
                            return Err(TxError::Db(DbError::NotFound(name)));
                        };
                        if need_st_rows {
                            st_rows.retain(|k, _| !k.starts_with(&tid.to_be_bytes()));
                        }
                        active_sec_cache.remove(&tid);
                        ddl_t.push(tid);
                        let e = VersionEdit::DropTable(tid, commit_seq);
                        st_cat.apply_edit(e.clone())?;
                        edits.push(e);
                        wal_enc.drop_table(tid)?;
                        last_tid = None;
                    }
                    OverlayOp::CreateIndex(table_name, mut def) => {
                        let Some(&tid) = st_cat.table_names.get(&table_name) else {
                            return Err(TxError::Db(DbError::NotFound(table_name)));
                        };
                        ensure!(
                            !st_cat.index_names.contains_key(&def.name),
                            TxError::Db(DbError::AlreadyExists(def.name))
                        );
                        def.table_id = tid;
                        def.index_id = st_cat.next_index_id.max(1);
                        let tdef = st_cat.tables.get(&tid).unwrap().clone();
                        def.validate(&tdef)?;
                        if matches!(def.kind, IndexKind::Unique | IndexKind::Secondary) {
                            let mut cur: BTreeMap<_, _> = if ws.catalog.tables.contains_key(&tid) {
                                ws.ctx(self.vfs.as_ref(), idx_cache.as_ref())
                                    .collect_rows(
                                        ws.rt.mem_layers.iter().map(Arc::as_ref),
                                        &tdef,
                                        cur_pub,
                                        None,
                                        &NeverCancel,
                                    )?
                                    .into_iter()
                                    .collect()
                            } else {
                                BTreeMap::new()
                            };
                            for (k, v) in &st_rows {
                                if k.starts_with(&tid.to_be_bytes()) {
                                    match v {
                                        Some(r) => {
                                            cur.insert(k.clone(), r.clone());
                                        }
                                        None => {
                                            cur.remove(k);
                                        }
                                    }
                                }
                            }
                            backfill_sec_index(&def, cur, Some(&mut st_sec))?;
                        }
                        if def.kind == IndexKind::Search {
                            created_search.push(def.clone());
                        }
                        active_sec_cache.remove(&tid);
                        ddl_t.push(tid);
                        cidx_names.push(def.name.clone());
                        wal_enc.create_index(&def)?;
                        let e = VersionEdit::CreateIndex(def);
                        st_cat.apply_edit(e.clone())?;
                        edits.push(e);
                    }
                    OverlayOp::DropIndex(name) => {
                        let Some(&iid) = st_cat.index_names.get(&name) else {
                            return Err(TxError::Db(DbError::NotFound(name)));
                        };
                        let tid = st_cat.indexes.get(&iid).unwrap().table_id;
                        active_sec_cache.remove(&tid);
                        retire_sidx_for_index(&ws.catalog, iid, commit_seq, &mut edits);
                        ddl_t.push(tid);
                        st_cat.apply_edit(VersionEdit::DropIndex(iid))?;
                        edits.push(VersionEdit::DropIndex(iid));
                        wal_enc.drop_index(tid, iid)?;
                    }
                    OverlayOp::Put(table_name, mut user_key, row)
                    | OverlayOp::Delete(table_name, mut user_key, row) => {
                        let tid = if let Some((ref cn, ctid)) = last_tid
                            && cn.as_ref() == table_name.as_ref()
                        {
                            ctid
                        } else {
                            let Some(&t) = st_cat.table_names.get(table_name.as_ref()) else {
                                return Err(TxError::Db(DbError::NotFound(String::from(
                                    table_name.as_ref(),
                                ))));
                            };
                            last_tid = Some((Arc::clone(&table_name), t));
                            t
                        };
                        user_key[0..4].copy_from_slice(&tid.to_be_bytes());
                        let mut known_absent_base = false;
                        let first_touch = if need_st_rows {
                            let rctx = ws.ctx(self.vfs.as_ref(), idx_cache.as_ref());
                            let active_idxs = active_sec_cache
                                .entry(tid)
                                .or_insert_with(|| active_indexes(&st_cat.indexes, tid, false));
                            let ft = !st_rows.contains_key(&user_key);
                            if !active_idxs.is_empty() {
                                let tdef = st_cat.tables.get(&tid).unwrap();
                                let old_row = if let Some(o) = st_rows.get(&user_key) {
                                    o.clone()
                                } else if is_exclusive
                                    && let Some(cached) = old_base.remove(&user_key)
                                {
                                    known_absent_base = cached.is_none();
                                    cached
                                } else if ws.catalog.tables.contains_key(&tid) {
                                    let r = rctx.get_row(
                                        &ws.rt.mem_layers,
                                        &tdef.columns,
                                        &user_key,
                                        cur_pub,
                                        None,
                                    )?;
                                    known_absent_base = r.is_none();
                                    r
                                } else {
                                    known_absent_base = true;
                                    None
                                };
                                apply_sec_row_delta(
                                    active_idxs,
                                    &user_key,
                                    old_row.as_deref(),
                                    is_put.then_some(row.as_slice()),
                                    &mut st_sec,
                                    |idx, k, cur_sec| {
                                        if is_exclusive {
                                            return Ok(());
                                        }
                                        check_unique_owner(idx, k, &user_key, cur_sec, || {
                                            if ws.catalog.indexes.contains_key(&idx.index_id) {
                                                rctx.resolve_sec_unique(
                                                    &ws.rt.mem_sec_layers,
                                                    k,
                                                    cur_pub,
                                                )
                                            } else {
                                                Ok(None)
                                            }
                                        })
                                    },
                                )?;
                            }
                            st_rows.insert(user_key.clone(), is_put.then_some(row.clone()));
                            ft
                        } else if track_vdead {
                            touched_vkeys.insert(user_key.clone())
                        } else {
                            false
                        };

                        let rbytes = is_put
                            .then(|| {
                                let mut rb = Vec::new();
                                encode_row_payload(&row, &mut rb).map(|()| rb)
                            })
                            .transpose()?;
                        if track_vdead && first_touch && !known_absent_base {
                            let rctx = ws.ctx(self.vfs.as_ref(), idx_cache.as_ref());
                            let m = lookup_mvcc_layers(&ws.rt.mem_layers, &user_key, cur_pub)?;
                            if let Some(RowSrc::VLog(p)) = rctx.resolve_pk(m, &user_key, cur_pub)? {
                                vdead.push((p.vlog_file_id, u64::from(p.stored_val_len) + 32));
                            }
                        }
                        written_bytes = written_bytes
                            .saturating_add(user_key.len() + rbytes.as_ref().map_or(0, Vec::len));
                        let mk = mvcc_key(&user_key, commit_seq)?;
                        let entry = match rbytes {
                            Some(rb) if rb.len() >= self.opts.vlog_threshold_bytes => {
                                self.ensure_active_vlog(ws, &mut edits, &mut created_vlogs)?;
                                let vw = ws.rt.active_vlog.as_mut().unwrap();
                                let ptr = self.guard_write(
                                    vw.append_frame(commit_seq, &user_key, &rb, true),
                                )?;
                                wrote_vlog = true;
                                wal_enc.put_vlog_ptr(tid, &user_key, ptr)?;
                                MemEntry::PutVLog(ptr)
                            }
                            Some(rb) => {
                                wal_enc.put_inline(tid, &user_key, &rb)?;
                                MemEntry::PutInline(rb)
                            }
                            None => {
                                wal_enc.delete_key(tid, &user_key)?;
                                MemEntry::Delete
                            }
                        };
                        wkeys.push(user_key);
                        mem_added = mem_added.saturating_add(mk.len() + entry.est_bytes());
                        new_mem.insert(mk, entry);
                        live_delta += if is_put { 1 } else { -1 };
                    }
                }
            }
            let has_search = !ws.rt.mem_search.is_empty()
                || !created_search.is_empty()
                || st_cat.indexes.values().any(|i| i.kind == IndexKind::Search);
            if has_search {
                let mut deltas = ws.rt.mem_search.clone();
                deltas.retain(|id, _| st_cat.indexes.contains_key(id));
                let rctx = ws.ctx(self.vfs.as_ref(), idx_cache.as_ref());
                for sd in &created_search {
                    if st_cat.indexes.contains_key(&sd.index_id)
                        && let Some(td) = st_cat.tables.get(&sd.table_id)
                    {
                        populate_mem_search_from_layers(
                            &mut deltas,
                            sd,
                            td,
                            ws.rt.mem_layers.iter().map(Arc::as_ref),
                            &rctx,
                        )?;
                    }
                }
                for (uk, row_opt) in &st_rows {
                    if let Some(tid) = key_prefix_u32(uk) {
                        let sidxs = active_indexes(&st_cat.indexes, tid, true);
                        if !sidxs.is_empty() {
                            upsert_mem_search(&mut deltas, &sidxs, uk, row_opt.as_deref());
                        }
                    }
                }
                staged_mem_search = Some(deltas);
            }
            Ok(())
        })();
        if let Err(e) = stage_res {
            self.rollback_created_vlogs(ws, &created_vlogs, prev_vlog);
            return Err(e);
        }
        let (mut new_sec, mut sec_added) = (BTreeMap::new(), 0usize);
        flush_sec_batch(commit_seq, &mut st_sec, &mut new_sec, &mut sec_added)?;
        if wrote_vlog {
            self.sync_active_vlog_stats(ws, &vdead, &mut edits)?;
        }
        let (wal_buf, has_vlog_ptrs) = wal_enc.finish();
        let compress_wal = self.opts.durability == Durability::Immediate;
        let wal = ws
            .rt
            .wal
            .as_mut()
            .ok_or(DbError::InvalidArgument("WAL writer closed"))?;
        if let Err(e) =
            self.guard_write(wal.append_encoded_batch(&wal_buf, has_vlog_ptrs, compress_wal, false))
        {
            self.rollback_created_vlogs(ws, &created_vlogs, prev_vlog);
            return Err(TxError::from(e));
        }
        if self.opts.durability == Durability::Immediate {
            self.guard_sync(wal.sync_data())?;
        }
        for e in edits {
            ws.rt.pending_wal_edits.push(e.clone());
            apply_catalog_edit(
                &mut ws.catalog,
                Some((&mut ws.rt.tables_mvcc, &mut ws.rt.indexes_mvcc)),
                commit_seq,
                e,
            )?;
        }
        ws.apply_vdead(vdead);
        ws.live_rows = add_signed(ws.live_rows, live_delta);
        if let Some(deltas) = staged_mem_search {
            ws.rt.mem_search = deltas;
        }
        push_layer(
            &mut ws.rt.mem_layers,
            &mut ws.rt.mem_bytes,
            new_mem,
            mem_added,
        );
        push_layer(
            &mut ws.rt.mem_sec_layers,
            &mut ws.rt.mem_bytes,
            new_sec,
            sec_added,
        );
        ws.rt
            .conflict_ring
            .record(commit_seq, wkeys, ddl_t, (cnames, cidx_names));
        ws.published_seq = commit_seq;
        self.publish_view(ws);
        self.published_commit_seq
            .store(commit_seq, Ordering::Release);
        let need_backfill = created_search.iter().any(|sd| {
            ws.catalog.indexes.contains_key(&sd.index_id)
                && ws
                    .catalog
                    .segments
                    .values()
                    .any(|s| s.table_id == sd.table_id)
        });
        Ok((commit_seq, written_bytes, need_backfill))
    }
}
