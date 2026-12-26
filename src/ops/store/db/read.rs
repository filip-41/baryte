//! Snapshot-isolation [`ReadTx`]: point reads, secondary-index lookups, table scans, `.sidx`
//! BM25F full-text search, and `query-core` text-prefiltered / delta streaming bridges.

use super::*;

#[derive(Clone)]
pub(crate) enum RowSrc {
    Inline(Vec<u8>),
    VLog(VLogPtr),
    Sty(SegmentId, u32),
    Delete,
}
pub(super) fn leaf_to_src(lv: LeafValue) -> Result<RowSrc, DbError> {
    if lv.op_kind == ROW_OP_DELETE || lv.storage_tier == STORAGE_TIER_TOMBSTONE {
        Ok(RowSrc::Delete)
    } else if lv.storage_tier == STORAGE_TIER_STY_SEG {
        Ok(RowSrc::Sty(lv.segment_id, lv.row_ordinal))
    } else if lv.storage_tier == STORAGE_TIER_VLOG_INLINE {
        Ok(RowSrc::VLog(
            lv.vlog_ptr
                .ok_or(DbError::CorruptIndex("missing VLogPtr"))?,
        ))
    } else {
        Err(DbError::CorruptIndex("unknown LeafValue tier"))
    }
}

pub(crate) struct StyDeltaPlan {
    pub shadowed_by_seg: BTreeMap<SegmentId, Vec<u32>>,
    pub mem_live: Vec<(Vec<u8>, RowSrc)>,
}

pub(super) struct PublishedView {
    pub(super) roots: CowRoots,
    pub(super) page_size_exp: u8,
    pub(super) next_table_id: TableId,
    pub(super) next_index_id: IndexId,
    #[cfg(feature = "query-core")]
    pub(super) live_rows: u64,
    pub(super) index_cache: Arc<IdxPageCache>,
    pub(super) mem_layers: Vec<Arc<BTreeMap<Vec<u8>, MemEntry>>>,
    pub(super) mem_sec_layers: Vec<Arc<BTreeMap<Vec<u8>, Vec<u8>>>>,
    pub(super) mem_search: BTreeMap<IndexId, Arc<MemSearchDelta>>,
    pub(super) mem_search_seq: CommitSeq,
    pub(super) tables: BTreeMap<TableId, Versioned<TableDef>>,
    pub(super) indexes: BTreeMap<IndexId, Versioned<IndexDef>>,
    pub(super) segments: BTreeMap<SegmentId, StySegmentMeta>,
    pub(super) sidx_segments: BTreeMap<SegmentId, SidxSegmentMeta>,
    pub(super) sty_readers: BTreeMap<SegmentId, StyEntry>,
    pub(super) sidx_readers: BTreeMap<SegmentId, Arc<SidxReader>>,
    pub(super) vlog_readers: BTreeMap<SegmentId, Arc<dyn ReadAt>>,
}

impl PublishedView {
    pub(super) fn ctx<'a>(&'a self, vfs: &'a dyn StoreVfs) -> StoreRead<'a> {
        StoreRead {
            vfs,
            idx: self.index_cache.as_ref(),
            exp: self.page_size_exp,
            roots: self.roots,
            sty: &self.sty_readers,
            vlogs: &self.vlog_readers,
        }
    }
    pub(super) fn table_by_name(&self, name: &str, seq: CommitSeq) -> Option<&TableDef> {
        vis(&self.tables, seq).find(|t| t.name == name)
    }
    fn table_has_mem_entries(&self, tid: TableId, read_seq: CommitSeq) -> bool {
        self.mem_layers.iter().any(|l| {
            prefix_range(l, &tid.to_be_bytes())
                .any(|(mk, _)| split_mvcc_key(mk).is_ok_and(|(_, s)| s <= read_seq))
        })
    }
    fn single_clean_sty(&self, tid: TableId, read_seq: CommitSeq) -> Option<&StySegmentMeta> {
        if self.mem_search_seq != read_seq
            || !self.vlog_readers.is_empty()
            || self.table_has_mem_entries(tid, read_seq)
        {
            return None;
        }
        let mut it = self.segments.values().filter(|s| s.table_id == tid);
        let seg = it.next()?;
        (it.next().is_none()
            && seg.max_seq <= read_seq
            && seg.deleted_bitmap.iter().all(|&b| b == 0))
        .then_some(seg)
    }
    fn can_stream_sty_delta(&self, tid: TableId, read_seq: CommitSeq) -> bool {
        if self.mem_search_seq != read_seq || !self.vlog_readers.is_empty() {
            return false;
        }
        let mut any = false;
        for s in self.segments.values().filter(|s| s.table_id == tid) {
            if s.max_seq > read_seq {
                return false;
            }
            any = true;
        }
        any
    }
    fn collect_sty_delta(
        &self,
        tid: TableId,
        read_seq: CommitSeq,
        cancel: &dyn CancelToken,
    ) -> Result<StyDeltaPlan, DbError> {
        let mut latest = BTreeMap::new();
        merge_mem_layers(
            &mut latest,
            self.mem_layers.iter().map(Arc::as_ref),
            &tid.to_be_bytes(),
            read_seq,
            cancel,
            MemEntry::to_row_src,
        )?;
        let (mut shadowed_by_seg, mut mem_live) =
            (BTreeMap::<SegmentId, Vec<u32>>::new(), Vec::new());
        let pk_root = self.roots.root(PageDomain::Pk.root_index());
        for (uk, (_, src)) in latest {
            ensure!(!cancel.is_cancelled(), DbError::Cancelled);
            if pk_root.0 != 0
                && let Some((_, raw)) = seek_mvcc_cached(
                    self.index_cache.as_ref(),
                    PageDomain::Pk,
                    pk_root,
                    &uk,
                    read_seq,
                )?
                && let RowSrc::Sty(sid, ord) = leaf_to_src(LeafValue::decode(&raw)?)?
            {
                shadowed_by_seg.entry(sid).or_default().push(ord);
            }
            if !matches!(src, RowSrc::Delete) {
                mem_live.push((uk, src));
            }
        }
        Ok(StyDeltaPlan {
            shadowed_by_seg,
            mem_live,
        })
    }
    fn visible_sources(
        &self,
        vfs: &dyn StoreVfs,
        tid: TableId,
        seq: CommitSeq,
        cancel: &dyn CancelToken,
    ) -> Result<BTreeMap<Vec<u8>, (CommitSeq, RowSrc)>, DbError> {
        self.ctx(vfs).merge_prefix(
            PageDomain::Pk,
            self.mem_layers.iter().map(Arc::as_ref),
            &tid.to_be_bytes(),
            seq,
            cancel,
            |v| leaf_to_src(LeafValue::decode(&v)?),
            MemEntry::to_row_src,
        )
    }
    fn materialize_batches(
        &self,
        vfs: &dyn StoreVfs,
        def: &TableDef,
        surviving: Vec<(Vec<u8>, RowSrc)>,
        proj: &[usize],
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        if surviving.is_empty() {
            return Ok(Vec::new());
        }
        let rows: Vec<_> = self
            .ctx(vfs)
            .materialize_sources(def, surviving, proj, cancel)?
            .into_iter()
            .map(|(_, r)| r)
            .collect();
        let schema: Vec<_> = proj
            .iter()
            .map(|&c| def.columns[c].logical_type.clone())
            .collect();
        rows_to_batches(&rows, &schema)
    }
    pub(super) fn collect_visible_rows_with_pks(
        &self,
        vfs: &dyn StoreVfs,
        def: &TableDef,
        read_seq: CommitSeq,
        projection: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<PkRow>, DbError> {
        self.ctx(vfs).collect_rows(
            self.mem_layers.iter().map(Arc::as_ref),
            def,
            read_seq,
            projection,
            cancel,
        )
    }
}

/// Ranked full-text search hit returned by [`ReadTx::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    /// Primary-key scalar values of the matched row.
    pub pk: Vec<ScalarValue>,
    /// Full row values in table column order.
    pub row: Vec<ScalarValue>,
    /// BM25F relevance score (`> 0.0`).
    pub score: f64,
}

fn make_search_hit(def: &TableDef, row: Vec<ScalarValue>, score: f64) -> SearchHit {
    SearchHit {
        pk: def.pk_cols.iter().map(|&c| row[c].clone()).collect(),
        row,
        score,
    }
}

fn sidx_avg_fl(sr: &SidxReader, fc: usize) -> Result<Vec<f64>, DbError> {
    let avg_dls = sr.avg_dl_x16()?;
    ensure!(
        avg_dls.len() == fc,
        DbError::CorruptSearch("sidx field_count mismatch")
    );
    Ok(avg_dls.into_iter().map(|a| f64::from(a) / 16.0).collect())
}

/// Iterator over visible rows returned by [`ReadTx::scan_rows`] in primary-key order.
pub struct RowIter {
    rows: alloc::vec::IntoIter<Vec<ScalarValue>>,
}
impl RowIter {
    /// Returns the remaining number of rows in this iterator.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    /// Returns `true` if no rows remain.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.len() == 0
    }
}
impl Iterator for RowIter {
    type Item = Vec<ScalarValue>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.rows.next()
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.rows.size_hint()
    }
}
impl ExactSizeIterator for RowIter {}

#[cfg(feature = "query-core")]
pub(crate) enum SearchFilterOp {
    Trigram(TrigramQuery),
    FullText {
        query: String,
        col_name: Option<String>,
    },
}
#[cfg(feature = "query-core")]
impl SearchFilterOp {
    fn eval_sidx(&self, sr: &SidxReader) -> Result<CandidateDocs, DbError> {
        Ok(match self {
            Self::Trigram(tq) => sr.eval_trigram(tq)?,
            Self::FullText { query, col_name } => {
                CandidateDocs::Docs(sr.eval_col_fulltext_and(query, col_name.as_deref())?)
            }
        })
    }
    fn eval_mem(&self, d: &MemSearchDelta) -> MemTrigramResult {
        match self {
            Self::Trigram(tq) => d.eval_trigram(tq),
            Self::FullText { query, .. } => MemTrigramResult::Keys(
                d.eval_terms(&tokenize_unique(query), true)
                    .into_iter()
                    .map(|c| c.key)
                    .collect(),
            ),
        }
    }
}

/// Lock-free Snapshot Isolation read transaction pinned at a fixed [`CommitSeq`].
pub struct ReadTx {
    engine: Arc<DbEngine>,
    slot_idx: usize,
    read_seq: CommitSeq,
    view: Arc<PublishedView>,
}
impl ReadTx {
    /// Returns the MVCC commit sequence pinned by this snapshot.
    #[must_use]
    pub const fn read_seq(&self) -> CommitSeq {
        self.read_seq
    }
    /// Alias for [`Self::read_seq`].
    #[must_use]
    pub const fn snapshot_seq(&self) -> CommitSeq {
        self.read_seq
    }
    /// Looks up a table schema visible at this snapshot's commit sequence.
    #[must_use]
    pub fn table_def(&self, name: &str) -> Option<TableDef> {
        self.view.table_by_name(name, self.read_seq).cloned()
    }
    /// Lists all tables visible at this snapshot's commit sequence.
    #[must_use]
    pub fn tables(&self) -> Vec<TableDef> {
        vis(&self.view.tables, self.read_seq).cloned().collect()
    }
    /// Lists all secondary and search indexes visible at this snapshot's commit sequence.
    #[must_use]
    pub fn indexes(&self) -> Vec<IndexDef> {
        vis(&self.view.indexes, self.read_seq).cloned().collect()
    }
    /// Lists all indexes belonging to `table_id` visible at this snapshot's commit sequence.
    #[must_use]
    pub fn table_indexes(&self, table_id: TableId) -> Vec<IndexDef> {
        vis(&self.view.indexes, self.read_seq)
            .filter(|i| i.table_id == table_id)
            .cloned()
            .collect()
    }
    fn table_req(&self, name: &str) -> Result<&TableDef, DbError> {
        self.view
            .table_by_name(name, self.read_seq)
            .ok_or_else(|| DbError::NotFound(String::from(name)))
    }
    fn index_req(&self, table_id: TableId, name: &str) -> Result<&IndexDef, DbError> {
        vis(&self.view.indexes, self.read_seq)
            .find(|i| i.name == name && i.table_id == table_id)
            .ok_or_else(|| DbError::NotFound(String::from(name)))
    }

    /// Point-fetches a single row by primary key at this snapshot's commit sequence.
    pub fn get(
        &self,
        table: &str,
        pk: &[ScalarValue],
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        self.get_projected(table, pk, None)
    }
    /// Resolves all visible rows in `table` matching `key_vals` on secondary index `index_name`.
    pub fn get_by_index(
        &self,
        table: &str,
        index_name: &str,
        key_vals: &[ScalarValue],
    ) -> Result<Vec<Vec<ScalarValue>>, DbError> {
        self.get_by_index_projected(table, index_name, key_vals, None)
    }
    pub(crate) fn get_by_index_projected(
        &self,
        table: &str,
        index_name: &str,
        key_vals: &[ScalarValue],
        proj: Option<&[usize]>,
    ) -> Result<Vec<Vec<ScalarValue>>, DbError> {
        let def = self.table_req(table)?;
        let idx = self.index_req(def.table_id, index_name)?;
        ensure!(
            matches!(idx.kind, IndexKind::Unique | IndexKind::Secondary),
            DbError::InvalidArgument("get_by_index requires Unique or Secondary index")
        );
        ensure!(
            key_vals.len() == idx.cols.len(),
            DbError::SchemaMismatch(format!(
                "index key len {} != {}",
                key_vals.len(),
                idx.cols.len()
            ))
        );
        for (&ci, val) in idx.cols.iter().zip(key_vals) {
            validate_scalar_against_col(val, &def.columns[ci], false)?;
        }
        if idx.kind == IndexKind::Unique && key_vals.iter().any(ScalarValue::is_null_or_absent) {
            return Ok(Vec::new());
        }
        let mut pfx = Vec::new();
        encode_pk_key(idx.index_id, key_vals, &mut pfx)?;
        let ctx = self.view.ctx(self.engine.vfs.as_ref());
        let pks: Vec<Vec<u8>> = if idx.kind == IndexKind::Unique {
            ctx.resolve_sec_unique(&self.view.mem_sec_layers, &pfx, self.read_seq)?
                .into_iter()
                .collect()
        } else {
            ctx.merge_prefix(
                PageDomain::SecIdx,
                self.view.mem_sec_layers.iter().map(Arc::as_ref),
                &pfx,
                self.read_seq,
                &NeverCancel,
                Ok,
                Clone::clone,
            )?
            .into_values()
            .filter_map(|(_, v)| {
                decode_sec_leaf(&v)
                    .map(|o| o.map(<[u8]>::to_vec))
                    .transpose()
            })
            .collect::<Result<_, _>>()?
        };
        if pks.is_empty() {
            return Ok(Vec::new());
        }
        if pks.len() == 1 {
            return Ok(ctx
                .get_row(
                    &self.view.mem_layers,
                    &def.columns,
                    &pks[0],
                    self.read_seq,
                    proj,
                )?
                .into_iter()
                .collect());
        }
        let mut surviving = Vec::with_capacity(pks.len());
        for pk in pks {
            let m = lookup_mvcc_layers(&self.view.mem_layers, &pk, self.read_seq)?;
            if let Some(src) = ctx.resolve_pk(m, &pk, self.read_seq)?
                && !matches!(src, RowSrc::Delete)
            {
                surviving.push((pk, src));
            }
        }
        if proj.is_some_and(<[usize]>::is_empty) {
            return Ok(vec![Vec::new(); surviving.len()]);
        }
        let proj_vec = resolve_proj(def, proj)?;
        Ok(ctx
            .materialize_sources(def, surviving, &proj_vec, &NeverCancel)?
            .into_iter()
            .map(|(_, r)| r)
            .collect())
    }
    pub(crate) fn get_projected(
        &self,
        table: &str,
        pk: &[ScalarValue],
        proj: Option<&[usize]>,
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let def = self.table_req(table)?;
        validate_pk_len(pk, def)?;
        let mut stack_buf = [0u8; 64];
        let mut heap_buf = Vec::new();
        let uk: &[u8] = if let Some(n) = encode_pk_key_inline(def.table_id, pk, &mut stack_buf)? {
            &stack_buf[..n]
        } else {
            encode_pk_key(def.table_id, pk, &mut heap_buf)?;
            &heap_buf
        };
        self.view.ctx(self.engine.vfs.as_ref()).get_row(
            &self.view.mem_layers,
            &def.columns,
            uk,
            self.read_seq,
            proj,
        )
    }
    pub(crate) fn count_visible_rows(
        &self,
        table: &str,
        cancel: &dyn CancelToken,
    ) -> Result<u64, DbError> {
        let def = self.table_req(table)?;
        if self.view.can_stream_sty_delta(def.table_id, self.read_seq) {
            let plan = self
                .view
                .collect_sty_delta(def.table_id, self.read_seq, cancel)?;
            let mut total = plan.mem_live.len() as u64;
            for sm in self
                .view
                .segments
                .values()
                .filter(|s| s.table_id == def.table_id)
            {
                let mut live = sm.row_count.saturating_sub(bitmap_ones(&sm.deleted_bitmap));
                if let Some(mut ords) = plan.shadowed_by_seg.get(&sm.seg_id).cloned() {
                    ords.sort_unstable();
                    ords.dedup();
                    for ord in ords {
                        if u64::from(ord) < sm.row_count
                            && !bitmap_get(&sm.deleted_bitmap, ord as usize)
                        {
                            live = live.saturating_sub(1);
                        }
                    }
                }
                total = total.saturating_add(live);
            }
            return Ok(total);
        }
        Ok(self
            .view
            .visible_sources(
                self.engine.vfs.as_ref(),
                def.table_id,
                self.read_seq,
                cancel,
            )?
            .into_values()
            .filter(|(_, src)| !matches!(src, RowSrc::Delete))
            .count() as u64)
    }
    /// Scans all visible rows of `table` at this snapshot's commit sequence into columnar batches.
    pub fn scan_table(
        &self,
        table: &str,
        proj: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        let def = self.table_req(table)?;
        if let Some(&[]) = proj {
            let mut rem = self.count_visible_rows(table, cancel)? as usize;
            let (mut out, mut seq) = (Vec::new(), 0u64);
            while rem > 0 {
                let take = rem.min(BATCH_SIZE);
                out.push(VectorBatch::dense(Vec::new(), take, seq));
                (rem, seq) = (rem - take, seq + 1);
            }
            return Ok(out);
        }
        let proj_vec = resolve_proj(def, proj)?;
        let vfs = self.engine.vfs.as_ref();
        let surviving: Vec<_> = self
            .view
            .visible_sources(vfs, def.table_id, self.read_seq, cancel)?
            .into_iter()
            .filter_map(|(uk, (_, src))| (!matches!(src, RowSrc::Delete)).then_some((uk, src)))
            .collect();
        self.view
            .materialize_batches(vfs, def, surviving, &proj_vec, cancel)
    }
    /// Scans all visible rows of `table` in primary-key order as a [`RowIter`].
    pub fn scan_rows(&self, table: &str) -> Result<RowIter, DbError> {
        let def = self.table_req(table)?;
        let rows: Vec<_> = self
            .view
            .collect_visible_rows_with_pks(
                self.engine.vfs.as_ref(),
                def,
                self.read_seq,
                None,
                &NeverCancel,
            )?
            .into_iter()
            .map(|(_, r)| r)
            .collect();
        Ok(RowIter {
            rows: rows.into_iter(),
        })
    }

    /// Runs a BM25F full-text query against search index `index_name` on `table` at this
    /// snapshot's commit sequence, returning hits ranked by `(score DESC, pk ASC)`.
    pub fn search(
        &self,
        table: &str,
        index_name: &str,
        query: &str,
        opts: &SearchOptions,
    ) -> Result<Vec<SearchHit>, DbError> {
        let def = self.table_req(table)?;
        let idx = self.index_req(def.table_id, index_name)?;
        ensure!(
            idx.kind == IndexKind::Search,
            DbError::InvalidArgument("search requires Search index")
        );
        let toks = tokenize_unique(query);
        if toks.is_empty() {
            return Ok(Vec::new());
        }
        let eff_owned = (opts.field_weights.is_empty() && !idx.col_weights.is_empty()).then(|| {
            let mut eff = opts.clone();
            eff.field_weights = idx
                .col_weights
                .iter()
                .map(|&w| f64::from(w) / 16.0)
                .collect();
            eff
        });
        let eff = eff_owned.as_ref().unwrap_or(opts);
        let fnames: Vec<&str> = idx
            .cols
            .iter()
            .map(|&c| def.columns[c].name.as_str())
            .collect();
        let fc = idx.cols.len();
        let vfs = self.engine.vfs.as_ref();

        // SingleCleanSty fast path: zero B+Tree scan and zero intermediate BTreeMap when one
        // clean `.sty` + bound `.sidx` covers all rows.
        if let Some(seg) = self.view.single_clean_sty(def.table_id, self.read_seq)
            && let Some(sr) = self
                .view
                .sidx_segments
                .values()
                .find(|s| {
                    s.bound_sty_id == seg.seg_id
                        && s.index_id == idx.index_id
                        && s.table_id == def.table_id
                })
                .and_then(|s| self.view.sidx_readers.get(&s.sidx_id))
        {
            let scored = sr.search_bm25f(&toks, &fnames, eff)?;
            if scored.is_empty() {
                return Ok(Vec::new());
            }
            let ords: Vec<u64> = scored.iter().map(|sd| u64::from(sd.key)).collect();
            let rows = if let Some(entry) = self.view.sty_readers.get(&seg.seg_id) {
                entry.fetch_many_rows(&ords, def.columns.len())?
            } else {
                self.view
                    .ctx(vfs)
                    .get_sty(seg.seg_id)?
                    .fetch_many_rows(&ords, def.columns.len())?
            };
            return Ok(scored
                .into_iter()
                .zip(rows)
                .map(|(sd, row)| make_search_hit(def, row, sd.score))
                .collect());
        }

        let sidx_by_sty: BTreeMap<SegmentId, Arc<SidxReader>> = self
            .view
            .sidx_segments
            .values()
            .filter(|s| s.index_id == idx.index_id && s.table_id == def.table_id)
            .filter_map(|s| {
                self.view
                    .sidx_readers
                    .get(&s.sidx_id)
                    .map(|r| (s.bound_sty_id, Arc::clone(r)))
            })
            .collect();

        let vis_map = self
            .view
            .visible_sources(vfs, def.table_id, self.read_seq, &NeverCancel)?;
        let delta = (self.read_seq == self.view.mem_search_seq)
            .then(|| self.view.mem_search.get(&idx.index_id))
            .flatten();

        let (mut total_docs, mut srcs, mut sty_live) = (
            0u64,
            BTreeMap::<Vec<u8>, RowSrc>::new(),
            BTreeMap::<SegmentId, BTreeMap<u32, Vec<u8>>>::new(),
        );
        let (mut mem_live, mut fb_list) = (BTreeSet::<Vec<u8>>::new(), Vec::new());
        for (uk, (_, src)) in vis_map {
            if matches!(src, RowSrc::Delete) {
                continue;
            }
            total_docs += 1;
            match &src {
                RowSrc::Sty(sid, ord) if sidx_by_sty.contains_key(sid) => {
                    sty_live.entry(*sid).or_default().insert(*ord, uk.clone());
                }
                _ if delta.is_some_and(|d| d.contains_doc(&uk)) => {
                    mem_live.insert(uk.clone());
                }
                _ => fb_list.push((uk.clone(), src.clone())),
            }
            srcs.insert(uk, src);
        }
        if total_docs == 0 {
            return Ok(Vec::new());
        }

        let (mut fl_sums, mut term_dfs, mut cands) =
            (vec![0.0f64; fc], vec![0u64; toks.len()], Vec::new());
        let mut seen_t = vec![false; toks.len()];
        for (sid, ords) in &sty_live {
            let sr = &sidx_by_sty[sid];
            let (dc, clean) = (
                sr.header().doc_count,
                ords.len() == sr.header().doc_count as usize,
            );
            let (sdfs, scands) =
                sr.collect_bm25f_candidates(&toks, &fnames, clean && eff.require_all_terms)?;
            if clean {
                for (sum, avg) in fl_sums.iter_mut().zip(sidx_avg_fl(sr, fc)?) {
                    *sum += avg * f64::from(dc);
                }
                for (d, sd) in term_dfs.iter_mut().zip(sdfs) {
                    *d += sd;
                }
            } else {
                sr.sum_doc_lens(ords.keys().copied(), &mut fl_sums)?;
            }
            for c in scands {
                if let Some(uk) = ords.get(&c.key) {
                    if !clean {
                        seen_t.fill(false);
                        for &(ti, _, _) in &c.term_field_tfs {
                            if !core::mem::replace(&mut seen_t[ti], true) {
                                term_dfs[ti] += 1;
                            }
                        }
                    }
                    cands.push(Bm25fDocInput {
                        key: uk.clone(),
                        field_lens: c.field_lens,
                        term_field_tfs: c.term_field_tfs,
                    });
                }
            }
        }
        if let Some(d) = delta
            && !mem_live.is_empty()
        {
            for (sum, &s) in fl_sums.iter_mut().zip(d.field_len_sums()) {
                *sum += s as f64;
            }
            for (df, tok) in term_dfs.iter_mut().zip(&toks) {
                *df += d.term_df(tok);
            }
            cands.extend(
                d.eval_terms(&toks, eff.require_all_terms)
                    .into_iter()
                    .filter(|c| mem_live.contains(&c.key)),
            );
        }
        if !fb_list.is_empty() {
            let (mut tbuf, mut tfm) = (Vec::new(), BTreeMap::<usize, u32>::new());
            for (uk, vals) in
                self.view
                    .ctx(vfs)
                    .materialize_sources(def, fb_list, &idx.cols, &NeverCancel)?
            {
                let (mut flens, mut tfs) = (vec![0.0f64; fc], Vec::new());
                seen_t.fill(false);
                for (fi, val) in vals.iter().enumerate() {
                    tbuf.clear();
                    tokenize_utf8(scalar_as_search_str(val), &mut tbuf);
                    flens[fi] = tbuf.len() as f64;
                    fl_sums[fi] += flens[fi];
                    tfm.clear();
                    for tok in tbuf.drain(..) {
                        if let Ok(ti) = toks.binary_search(&tok) {
                            *tfm.entry(ti).or_insert(0) += 1;
                        }
                    }
                    for (&ti, &tf) in &tfm {
                        if !core::mem::replace(&mut seen_t[ti], true) {
                            term_dfs[ti] += 1;
                        }
                        tfs.push((ti, fi, tf));
                    }
                }
                if !tfs.is_empty() {
                    tfs.sort_unstable_by_key(|&(ti, fi, _)| (ti, fi));
                    cands.push(Bm25fDocInput {
                        key: uk,
                        field_lens: flens,
                        term_field_tfs: tfs,
                    });
                }
            }
        }
        if cands.is_empty() {
            return Ok(Vec::new());
        }

        let avg_fl: Vec<f64> = fl_sums
            .into_iter()
            .map(|s| s / (total_docs as f64))
            .collect();
        let scored = bm25f_merge_hits(total_docs, &term_dfs, &avg_fl, cands, eff);
        if scored.is_empty() {
            return Ok(Vec::new());
        }
        let proj: Vec<usize> = (0..def.columns.len()).collect();
        let hit_srcs: Vec<_> = scored
            .iter()
            .map(|sd| (sd.key.clone(), srcs.remove(&sd.key).unwrap()))
            .collect();
        let mat = self
            .view
            .ctx(vfs)
            .materialize_sources(def, hit_srcs, &proj, &NeverCancel)?;
        Ok(scored
            .into_iter()
            .zip(mat)
            .map(|(sd, (_, row))| make_search_hit(def, row, sd.score))
            .collect())
    }

    #[cfg(feature = "query-core")]
    pub(crate) fn eval_seg_text_filters(
        &self,
        sty_id: SegmentId,
        filters: &[(IndexId, SearchFilterOp)],
    ) -> Result<Option<CandidateDocs>, DbError> {
        let mut acc: Option<CandidateDocs> = None;
        for (iid, op) in filters {
            let sr = self
                .view
                .sidx_segments
                .values()
                .find(|s| s.bound_sty_id == sty_id && s.index_id == *iid)
                .and_then(|s| self.view.sidx_readers.get(&s.sidx_id));
            if let Some(sr) = sr {
                let c = op.eval_sidx(sr)?;
                acc = Some(acc.map_or(c.clone(), |p| p.intersect(c)));
                if acc.as_ref().is_some_and(CandidateDocs::is_empty) {
                    break;
                }
            }
        }
        Ok(acc)
    }

    #[cfg(feature = "query-core")]
    pub(crate) fn fetch_sty_ordinals(
        &self,
        sty_id: SegmentId,
        ords: &[u32],
        proj: &[usize],
        budget: Option<Arc<dyn BudgetAccount>>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        if ords.is_empty() {
            return Ok(Vec::new());
        }
        let entry = self.view.ctx(self.engine.vfs.as_ref()).get_sty(sty_id)?;
        let ropts = StyReadOptions {
            budget,
            ..Default::default()
        };
        let ords64: Vec<u64> = ords.iter().map(|&o| u64::from(o)).collect();
        ords64
            .chunks(BATCH_SIZE)
            .enumerate()
            .map(|(bi, ch)| {
                ensure!(!cancel.is_cancelled(), DbError::Cancelled);
                let mut b = entry.reader.fetch_rows(ch, Some(proj), &ropts, cancel)?;
                b.batch_seq = bi as u64;
                Ok(b)
            })
            .filter(|r| !matches!(r, Ok(b) if b.is_empty()))
            .collect()
    }

    #[cfg(feature = "query-core")]
    pub(crate) fn scan_table_text_prefiltered(
        &self,
        table: &str,
        proj: &[usize],
        filters: &[(IndexId, SearchFilterOp)],
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        let (def, vfs) = (self.table_req(table)?, self.engine.vfs.as_ref());
        let vis_map = self
            .view
            .visible_sources(vfs, def.table_id, self.read_seq, cancel)?;
        let mut mem_keep: BTreeMap<IndexId, Option<BTreeSet<Vec<u8>>>> = BTreeMap::new();
        if self.read_seq == self.view.mem_search_seq {
            for (iid, op) in filters {
                if let Some(d) = self.view.mem_search.get(iid)
                    && let MemTrigramResult::Keys(ks) = op.eval_mem(d)
                {
                    let e = mem_keep.entry(*iid).or_insert(None);
                    *e = Some(
                        e.take()
                            .map_or(ks.clone(), |p| p.intersection(&ks).cloned().collect()),
                    );
                }
            }
        }
        let (mut seg_cands, mut surviving) = (
            BTreeMap::<SegmentId, Option<CandidateDocs>>::new(),
            Vec::new(),
        );
        for (uk, (_, src)) in vis_map {
            let keep = match &src {
                RowSrc::Delete => false,
                RowSrc::Sty(sid, ord) => {
                    let cands = match seg_cands.entry(*sid) {
                        Entry::Occupied(e) => e.into_mut(),
                        Entry::Vacant(e) => e.insert(self.eval_seg_text_filters(*sid, filters)?),
                    };
                    !matches!(cands, Some(CandidateDocs::All(0)))
                        && !matches!(cands, Some(CandidateDocs::Docs(v)) if v.binary_search(ord).is_err())
                }
                _ => {
                    self.read_seq != self.view.mem_search_seq
                        || !mem_keep.iter().any(|(iid, ks)| {
                            self.view
                                .mem_search
                                .get(iid)
                                .is_some_and(|d| d.contains_doc(&uk))
                                && ks.as_ref().is_some_and(|s| !s.contains(&uk))
                        })
                }
            };
            if keep {
                surviving.push((uk, src));
            }
        }
        self.view
            .materialize_batches(vfs, def, surviving, proj, cancel)
    }

    #[cfg(feature = "query-core")]
    pub(crate) fn can_stream_sty_delta(&self, tid: TableId) -> bool {
        self.view.can_stream_sty_delta(tid, self.read_seq)
    }
    #[cfg(feature = "query-core")]
    pub(crate) fn collect_sty_delta(
        &self,
        tid: TableId,
        cancel: &dyn CancelToken,
    ) -> Result<StyDeltaPlan, DbError> {
        self.view.collect_sty_delta(tid, self.read_seq, cancel)
    }
    #[cfg(feature = "query-core")]
    pub(crate) fn materialize_mem_delta_batches(
        &self,
        def: &TableDef,
        mem_live: Vec<(Vec<u8>, RowSrc)>,
        proj: &[usize],
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        self.view
            .materialize_batches(self.engine.vfs.as_ref(), def, mem_live, proj, cancel)
    }

    #[cfg(feature = "query-core")]
    pub(crate) fn table_cached_segments(
        &self,
        tid: TableId,
    ) -> Result<Vec<CachedSegTuple>, DbError> {
        self.view
            .segments
            .values()
            .filter(|s| s.table_id == tid)
            .map(|sm| {
                let entry = self.view.ctx(self.engine.vfs.as_ref()).get_sty(sm.seg_id)?;
                Ok((sm.clone(), entry.ra, entry.reader.meta_arc()))
            })
            .collect()
    }
    #[cfg(feature = "query-core")]
    pub(crate) fn table_clean_info(&self, tid: TableId) -> (bool, bool, u64) {
        (
            self.view.table_has_mem_entries(tid, self.read_seq),
            !self.view.vlog_readers.is_empty(),
            self.view.live_rows,
        )
    }
}
impl Drop for ReadTx {
    fn drop(&mut self) {
        self.engine.snapshots.unpin(self.slot_idx);
    }
}

impl DbEngine {
    /// Begins a lock-free Snapshot Isolation read transaction pinned in `SnapshotTracker`.
    pub fn begin_read(self: &Arc<Self>) -> Result<ReadTx, DbError> {
        self.check_state(false).map_err(tx_err_to_db)?;
        let (slot_idx, read_seq) = self.snapshots.pin(&self.published_commit_seq)?;
        let view = self.published.with(|v| Arc::clone(v));
        Ok(ReadTx {
            engine: Arc::clone(self),
            slot_idx,
            read_seq,
            view,
        })
    }
}
