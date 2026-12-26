//! Flush, `.sty`/`.sidx` segment writing, compaction, VLog GC and MVCC pruning.

use super::*;

fn staged_file_names(
    segs: &[(SegmentId, StyEntry)],
    sidxs: &[(SegmentId, Arc<SidxReader>)],
) -> Vec<String> {
    let mut ns = Vec::with_capacity(segs.len() + sidxs.len());
    ns.extend(segs.iter().map(|(s, _)| SegmentKind::Sty.file_name(*s)));
    ns.extend(sidxs.iter().map(|(s, _)| SegmentKind::Search.file_name(*s)));
    ns
}

fn merge_stats(d: &mut CompactStats, s: &CompactStats) {
    d.flushed_rows = d.flushed_rows.saturating_add(s.flushed_rows);
    d.merged_segments = d.merged_segments.saturating_add(s.merged_segments);
    d.reclaimed_pages = d.reclaimed_pages.saturating_add(s.reclaimed_pages);
    d.vlog_relocated_bytes = d
        .vlog_relocated_bytes
        .saturating_add(s.vlog_relocated_bytes);
    d.unlinked_files = d.unlinked_files.saturating_add(s.unlinked_files);
}

fn mvcc_keep(seq: CommitSeq, gc_h: CommitSeq, anc: &mut bool, del: bool, elide: bool) -> bool {
    seq > gc_h || !(core::mem::replace(anc, true) || (del && elide))
}

fn scan_prune_btree(
    ws: &WriterState,
    dom: PageDomain,
    prefix: &[u8],
    ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
    mut keep: impl FnMut(&[u8], CommitSeq, &[u8], &mut bool) -> Result<bool, DbError>,
) -> Result<(), DbError> {
    let root = ws.roots.root(dom.root_index());
    if root.0 == 0 {
        return Ok(());
    }
    let idx_r = ws.btree.reader_arc();
    let (mut cur_uk, mut anc) = (None::<Vec<u8>>, false);
    for (mk, val) in scan_prefix_in(idx_r.as_ref(), ws.btree.page_size_exp(), dom, root, prefix)? {
        let (uk, seq) = split_mvcc_key(&mk)?;
        if cur_uk.as_deref() != Some(uk) {
            (cur_uk, anc) = (Some(uk.to_vec()), false);
        }
        if !keep(uk, seq, &val, &mut anc)? {
            ops.push((mk, None));
        }
    }
    Ok(())
}

fn is_dropped_unpinned_tid(ws: &WriterState, tid: TableId, gc_h: CommitSeq) -> bool {
    !ws.catalog.tables.contains_key(&tid)
        && ws
            .rt
            .tables_mvcc
            .get(&tid)
            .is_none_or(|vt| vt.can_gc(gc_h, ws.current_slot.checkpoint_commit_seq))
}

type PrunedPk = (Vec<(Vec<u8>, CommitSeq, LeafValue)>, Vec<(SegmentId, u64)>);

fn prune_mvcc_btree(
    ws: &WriterState,
    prefix: &[u8],
    gc_h: CommitSeq,
    elide: bool,
    pk_ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
) -> Result<PrunedPk, DbError> {
    let (mut kept, mut vdead) = (Vec::new(), Vec::new());
    scan_prune_btree(ws, PageDomain::Pk, prefix, pk_ops, |uk, seq, val, anc| {
        let lv = LeafValue::decode(val)?;
        let dropped = key_prefix_u32(uk).is_some_and(|tid| is_dropped_unpinned_tid(ws, tid, gc_h));
        let del = lv.op_kind == ROW_OP_DELETE || lv.storage_tier == STORAGE_TIER_TOMBSTONE;
        let k = !dropped && mvcc_keep(seq, gc_h, anc, del, elide);
        if k {
            kept.push((uk.to_vec(), seq, lv));
        } else if let Some(p) = lv.vlog_ptr {
            vdead.push((p.vlog_file_id, u64::from(p.stored_val_len) + 32));
        }
        Ok(k)
    })?;
    Ok((kept, vdead))
}

fn prune_sec_btree(
    ws: &WriterState,
    tid: Option<TableId>,
    gc_h: CommitSeq,
    elide: bool,
    sec_ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
) -> Result<(), DbError> {
    scan_prune_btree(ws, PageDomain::SecIdx, &[], sec_ops, |uk, seq, val, anc| {
        let iid = key_prefix_u32(uk).ok_or(DbError::CorruptIndex("short SecIdx key"))?;
        if tid.is_some_and(|t| {
            ws.rt
                .indexes_mvcc
                .get(&iid)
                .is_some_and(|v| v.def.table_id != t)
        }) {
            return Ok(true);
        }
        let dropped = !ws.catalog.indexes.contains_key(&iid)
            && ws
                .rt
                .indexes_mvcc
                .get(&iid)
                .is_none_or(|v| v.can_gc(gc_h, ws.current_slot.checkpoint_commit_seq));
        Ok(!dropped && mvcc_keep(seq, gc_h, anc, decode_sec_leaf(val)?.is_none(), elide))
    })
}

fn prune_dropped_indexes_mvcc(ws: &mut WriterState, tid: Option<TableId>, gc_h: CommitSeq) {
    let ckpt = ws.current_slot.checkpoint_commit_seq;
    ws.rt.indexes_mvcc.retain(|id, v| {
        tid.is_some_and(|t| v.def.table_id != t)
            || ws.catalog.indexes.contains_key(id)
            || !v.can_gc(gc_h, ckpt)
    });
}

impl DbEngine {
    pub(super) fn gc_params(&self) -> (CommitSeq, CommitSeq, bool) {
        let pub_seq = self.published_commit_seq.load(Ordering::Acquire);
        let min_s = self.snapshots.snapshot_stats().1;
        let cap = min_s.unwrap_or_else(|| pub_seq.saturating_add(1));
        let gc_h = if self.opts.history_retention_seq > 0 {
            cap.min(self.opts.history_retention_seq)
        } else {
            cap
        };
        (
            pub_seq,
            gc_h,
            min_s.is_none() && self.opts.history_retention_seq == 0,
        )
    }
    pub(super) fn with_write_permit<R>(
        &self,
        f: impl FnOnce(&mut WriterState) -> Result<R, DbError>,
    ) -> Result<R, DbError> {
        self.check_state(true).map_err(tx_err_to_db)?;
        let _p = WritePermit::acquire(&self.write_busy);
        self.check_state(true).map_err(tx_err_to_db)?;
        self.writer.with(f)
    }

    /// Steps deterministic background maintenance within `byte_budget`.
    pub fn step_maintenance(&self, byte_budget: usize) -> Result<CompactStats, DbError> {
        self.with_write_permit(|ws| self.step_maintenance_inner(ws, byte_budget))
    }
    fn try_maint(
        &self,
        ws: &mut WriterState,
        stats: &mut CompactStats,
        cond: bool,
        f: impl FnOnce(&mut WriterState) -> Result<CompactStats, DbError>,
    ) -> Result<(), DbError> {
        const COST: usize = 4096;
        if cond && ws.rt.maintenance_credit >= COST {
            ws.rt.maintenance_credit -= COST;
            merge_stats(stats, &f(ws)?);
        }
        Ok(())
    }
    pub(super) fn drain_pending_free(&self, ws: &mut WriterState) -> Result<u64, DbError> {
        let (pub_seq, gc_h, _) = self.gc_params();
        if ws.roots.pages[4] != 0 && pub_seq < gc_h {
            self.apply_cow_and_flip(ws, (&[], &[]), &[], (pub_seq, gc_h), None, &[], |_| {})
        } else {
            Ok(0)
        }
    }
    pub(super) fn step_maintenance_inner(
        &self,
        ws: &mut WriterState,
        byte_budget: usize,
    ) -> Result<CompactStats, DbError> {
        ws.rt.maintenance_credit = ws.rt.maintenance_credit.saturating_add(byte_budget);
        let mut stats = CompactStats::default();
        let wlen = ws.rt.wal.as_ref().map_or(0, BlockLogWriter::len);
        let need_flush = (!ws.rt.mem_layers.is_empty()
            || !ws.rt.mem_sec_layers.is_empty()
            || !ws.rt.pending_wal_edits.is_empty())
            && (ws.rt.mem_bytes >= self.opts.memtable_flush_bytes
                || (self.opts.wal_checkpoint_bytes > 0 && wlen >= self.opts.wal_checkpoint_bytes));
        self.try_maint(ws, &mut stats, need_flush, |ws| self.flush_locked_inner(ws))?;
        let (_, gc_h, elide) = self.gc_params();
        if let Some((tid, is_purge)) =
            self.pick_compaction_candidate(ws, false, gc_h, elide, &BTreeSet::new())
        {
            self.try_maint(ws, &mut stats, true, |ws| {
                self.compact_table_inner(ws, tid, is_purge, false)
            })?;
        }
        let need_vgc = ws
            .catalog
            .vlogs
            .values()
            .any(|v| v.total_bytes > 0 && v.dead_bytes.saturating_mul(2) >= v.total_bytes);
        self.try_maint(ws, &mut stats, need_vgc, |ws| {
            self.gc_vlogs_inner(ws, false)
        })?;
        stats.unlinked_files = stats
            .unlinked_files
            .saturating_add(self.unlink_retired_inner(ws)?);
        Ok(stats)
    }

    /// Flushes MemTable entries into sorted immutable `SEG-*.sty` segments, updates `CowBTreeStore`,
    /// rolls the WAL, and atomically advances `CURRENT`.
    pub fn flush_and_checkpoint(&self) -> Result<CompactStats, DbError> {
        self.with_write_permit(|ws| self.flush_locked_inner(ws))
    }

    /// Flushes MemTable, compacts all `.sty` segments per table (and purges dropped tables),
    /// compacts eligible `VLOG` files, drains `PendingFree`, and unlinks retired files.
    pub fn compact_all(&self) -> Result<CompactStats, DbError> {
        self.with_write_permit(|ws| {
            let mut total = self.flush_locked_inner(ws)?;
            let mut compacted = BTreeSet::new();
            while let Some((tid, is_purge)) = {
                let (_, gc_h, elide) = self.gc_params();
                self.pick_compaction_candidate(ws, true, gc_h, elide, &compacted)
            } {
                compacted.insert(tid);
                merge_stats(
                    &mut total,
                    &self.compact_table_inner(ws, tid, is_purge, true)?,
                );
            }
            merge_stats(&mut total, &self.gc_vlogs_inner(ws, true)?);
            let (pub_seq, gc_h, elide) = self.gc_params();
            let (mut pk_ops, mut sec_ops) = (Vec::new(), Vec::new());
            let vdead = if ws.catalog.vlogs.is_empty() && ws.roots.pages[1] != 0 {
                prune_mvcc_btree(ws, &[], gc_h, elide, &mut pk_ops)?.1
            } else {
                Vec::new()
            };
            prune_sec_btree(ws, None, gc_h, elide, &mut sec_ops)?;
            if !pk_ops.is_empty() || !sec_ops.is_empty() || ws.roots.pages[4] != 0 {
                let r = self.apply_cow_and_flip(
                    ws,
                    (&pk_ops, &sec_ops),
                    &[],
                    (pub_seq, gc_h),
                    None,
                    &[],
                    |ws| {
                        ws.apply_vdead(vdead);
                        prune_dropped_indexes_mvcc(ws, None, gc_h);
                    },
                )?;
                total.reclaimed_pages = total.reclaimed_pages.saturating_add(r);
            } else {
                prune_dropped_indexes_mvcc(ws, None, gc_h);
            }
            total.reclaimed_pages = total
                .reclaimed_pages
                .saturating_add(self.drain_pending_free(ws)?);
            total.unlinked_files = total
                .unlinked_files
                .saturating_add(self.unlink_retired_inner(ws)?);
            Ok(total)
        })
    }

    fn write_sidx_segment<D: AsRef<[S]>, S: AsRef<str>>(
        &self,
        ids: (SegmentId, SegmentId),
        seqs: (CommitSeq, CommitSeq),
        idx: &IndexDef,
        def: &TableDef,
        docs: &[D],
    ) -> Result<(SidxSegmentMeta, Arc<SidxReader>), DbError> {
        let (sidx_id, sty_id) = ids;
        let name = SegmentKind::Search.file_name(sidx_id);
        let spec = SidxBuildSpec::standard(
            sidx_id,
            sty_id,
            seqs.0,
            seqs.1,
            idx.index_id,
            search_field_names(idx, def),
        );
        let bytes = SidxWriter::write_to_vec(&spec, docs)?;
        self.write_staged_file(&name, |file| {
            self.guard_write(
                WriteAtByteWrite::new(file)
                    .write_all(&bytes)
                    .map_err(DbError::from),
            )
        })?;
        let smeta = SidxSegmentMeta {
            sidx_id,
            bound_sty_id: sty_id,
            table_id: def.table_id,
            index_id: idx.index_id,
            doc_count: docs.len() as u32,
            min_seq: seqs.0,
            max_seq: seqs.1,
        };
        Ok((
            smeta,
            open_sidx(
                self.vfs.as_ref(),
                sidx_id,
                &smeta,
                docs.len() as u64,
                Some(idx.cols.len()),
            )?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_sidx_segment<D: AsRef<[S]>, S: AsRef<str>>(
        &self,
        ws: &mut WriterState,
        sty_id: SegmentId,
        seqs: (CommitSeq, CommitSeq),
        idx: &IndexDef,
        def: &TableDef,
        docs: &[D],
        edits: &mut Vec<VersionEdit>,
        staged_sidxs: &mut Vec<(SegmentId, Arc<SidxReader>)>,
    ) -> Result<SegmentId, DbError> {
        let sidx_id = ws.alloc_file_id();
        let (smeta, sr) = self.write_sidx_segment((sidx_id, sty_id), seqs, idx, def, docs)?;
        staged_sidxs.push((sidx_id, sr));
        edits.push(VersionEdit::AddSidx(smeta));
        Ok(sidx_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_sty_and_index(
        &self,
        ws: &mut WriterState,
        def: &TableDef,
        level: u8,
        entries: &[(Vec<u8>, CommitSeq, Vec<ScalarValue>)],
        shadowed_ords: &[usize],
        pk_ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
        edits: &mut Vec<VersionEdit>,
        staged_segs: &mut Vec<(SegmentId, StyEntry)>,
        staged_sidxs: &mut Vec<(SegmentId, Arc<SidxReader>)>,
    ) -> Result<(), DbError> {
        let seg_id = ws.alloc_file_id();
        let meta = self.write_sty_segment(seg_id, def, level, entries, shadowed_ords)?;
        let (sidx_base, edit_base, pk_base) = (staged_sidxs.len(), edits.len(), pk_ops.len());
        let res: Result<StyEntry, DbError> = (|| {
            for idx in active_indexes(&ws.catalog.indexes, def.table_id, true) {
                let docs: Vec<Vec<&str>> = entries
                    .iter()
                    .map(|(_, _, r)| {
                        idx.cols
                            .iter()
                            .map(|&c| scalar_as_search_str(&r[c]))
                            .collect()
                    })
                    .collect();
                self.emit_sidx_segment(
                    ws,
                    seg_id,
                    (meta.min_seq, meta.max_seq),
                    &idx,
                    def,
                    &docs,
                    edits,
                    staged_sidxs,
                )?;
            }
            for (ord, (uk, seq, _)) in entries.iter().enumerate() {
                pk_ops.push((
                    mvcc_key(uk, *seq)?,
                    Some(LeafValue::encode_sty(seg_id, ord as u32)?),
                ));
            }
            open_sty(
                self.vfs.as_ref(),
                seg_id,
                Some(def),
                Arc::clone(&self.stripe_cache_budget),
            )
        })();
        match res {
            Ok(entry) => {
                staged_segs.push((seg_id, entry));
                edits.push(VersionEdit::AddSegment(meta));
                Ok(())
            }
            Err(e) => {
                let mut ns = vec![SegmentKind::Sty.file_name(seg_id)];
                ns.extend(
                    staged_sidxs
                        .drain(sidx_base..)
                        .map(|(id, _)| SegmentKind::Search.file_name(id)),
                );
                edits.truncate(edit_base);
                pk_ops.truncate(pk_base);
                self.cleanup_staged_if_ready(&ns);
                Err(e)
            }
        }
    }

    fn missing_sidx_pairs(ws: &WriterState) -> Vec<(IndexDef, StySegmentMeta)> {
        let mut out = Vec::new();
        for idx in ws.catalog.indexes.values() {
            if idx.kind != IndexKind::Search {
                continue;
            }
            for sm in ws.catalog.segments.values() {
                if sm.table_id == idx.table_id
                    && !ws
                        .catalog
                        .sidx_segments
                        .values()
                        .any(|sx| sx.bound_sty_id == sm.seg_id && sx.index_id == idx.index_id)
                {
                    out.push((idx.clone(), sm.clone()));
                }
            }
        }
        out
    }

    fn backfill_missing_sidx(
        &self,
        ws: &mut WriterState,
        edits: &mut Vec<VersionEdit>,
        staged_sidxs: &mut Vec<(SegmentId, Arc<SidxReader>)>,
    ) -> Result<(), DbError> {
        let ropts = StyReadOptions::default();
        for (idx, sm) in Self::missing_sidx_pairs(ws) {
            let Some(def) = ws.catalog.tables.get(&idx.table_id).cloned() else {
                continue;
            };
            let sty = ws.sty_reader(sm.seg_id)?;
            let rc = usize::try_from(sty.meta().row_count()).map_err(|_| DbError::OutOfMemory)?;
            let mut docs = Vec::new();
            try_reserve_exact_checked(&mut docs, rc.min(4096))?;
            for st in 0..sty.meta().stripe_count() {
                let b = sty.read_stripe(st, Some(&idx.cols), &ropts, &NeverCancel)?;
                for r in 0..b.raw_len {
                    docs.push(
                        b.columns
                            .iter()
                            .map(|c| {
                                String::from(scalar_as_search_str(&c.slice_row_typed_scalar(r)))
                            })
                            .collect::<Vec<_>>(),
                    );
                }
            }
            self.emit_sidx_segment(
                ws,
                sm.seg_id,
                (sm.min_seq, sm.max_seq),
                &idx,
                &def,
                &docs,
                edits,
                staged_sidxs,
            )?;
        }
        Ok(())
    }

    pub(super) fn flush_locked_inner(&self, ws: &mut WriterState) -> Result<CompactStats, DbError> {
        let (pub_seq, gc_h, _) = self.gc_params();
        let mut stats = CompactStats::default();
        let (flat, flat_sec) = (
            flatten_layers(&ws.rt.mem_layers),
            flatten_layers(&ws.rt.mem_sec_layers),
        );
        if flat.is_empty()
            && flat_sec.is_empty()
            && ws.current_slot.checkpoint_commit_seq == pub_seq
            && Self::missing_sidx_pairs(ws).is_empty()
        {
            return Ok(stats);
        }
        let sec_ops: Vec<_> = flat_sec.into_iter().map(|(k, v)| (k, Some(v))).collect();
        let (mut per_tbl, mut shadowed, mut pk_ops) = (
            BTreeMap::<TableId, Vec<(Vec<u8>, CommitSeq, Vec<ScalarValue>)>>::new(),
            BTreeMap::<TableId, Vec<usize>>::new(),
            Vec::new(),
        );
        let (mut seg_del_updates, mut seen_uk) =
            (BTreeMap::<SegmentId, Vec<u8>>::new(), BTreeSet::new());
        let idx_c = ws.btree.page_cache();
        for (mk, entry) in &flat {
            let (uk, seq) = split_mvcc_key(mk)?;
            let tid = key_prefix_u32(uk).ok_or(DbError::CorruptIndex("truncated table_id"))?;
            let is_shadowed = !seen_uk.insert(uk.to_vec());
            if !is_shadowed
                && ws.roots.pages[1] != 0
                && let Some((_, prev_raw)) = seek_mvcc_cached(
                    idx_c.as_ref(),
                    PageDomain::Pk,
                    ws.roots.root(1),
                    uk,
                    seq.saturating_sub(1),
                )?
            {
                let prev_lv = LeafValue::decode(&prev_raw)?;
                if prev_lv.storage_tier == STORAGE_TIER_STY_SEG
                    && let Some(sm) = ws.catalog.segments.get(&prev_lv.segment_id)
                {
                    let bm = seg_del_updates
                        .entry(sm.seg_id)
                        .or_insert_with(|| sm.deleted_bitmap.clone());
                    set_bitmap_bit(bm, prev_lv.row_ordinal as usize);
                }
            }
            match entry {
                MemEntry::PutInline(b) => {
                    if let Some(vt) = ws.rt.tables_mvcc.get(&tid) {
                        let list = per_tbl.entry(tid).or_default();
                        if is_shadowed {
                            shadowed.entry(tid).or_default().push(list.len());
                        }
                        list.push((uk.to_vec(), seq, decode_row_payload(b, &vt.def.columns)?));
                        stats.flushed_rows += 1;
                    }
                }
                MemEntry::PutVLog(ptr) => {
                    pk_ops.push((mk.clone(), Some(LeafValue::encode_vlog(*ptr)?)));
                    stats.flushed_rows += 1;
                }
                MemEntry::Delete => pk_ops.push((mk.clone(), Some(LeafValue::encode_tomb()?))),
            }
        }
        let mut edits: Vec<_> = seg_del_updates
            .into_iter()
            .map(|(sid, bm)| VersionEdit::UpdateSegmentDeletes(sid, bm))
            .collect();
        let (mut staged_segs, mut staged_sidxs) = (Vec::new(), Vec::new());
        let stage_res: Result<(), DbError> = (|| {
            for (tid, entries) in per_tbl {
                if let Some(def) = ws.rt.tables_mvcc.get(&tid).map(|v| v.def.clone()) {
                    let sh = shadowed.remove(&tid).unwrap_or_default();
                    self.write_sty_and_index(
                        ws,
                        &def,
                        0,
                        &entries,
                        &sh,
                        &mut pk_ops,
                        &mut edits,
                        &mut staged_segs,
                        &mut staged_sidxs,
                    )?;
                }
            }
            self.backfill_missing_sidx(ws, &mut edits, &mut staged_sidxs)
        })();
        if let Err(e) = stage_res {
            self.cleanup_staged_if_ready(&staged_file_names(&staged_segs, &staged_sidxs));
            return Err(e);
        }
        let mut staged_names = staged_file_names(&staged_segs, &staged_sidxs);
        self.sync_active_vlog_stats(ws, &[], &mut edits)?;
        let (new_wal_id, old_wals) = (
            ws.alloc_file_id(),
            ws.rt.live_wal_ids.iter().copied().collect::<Vec<_>>(),
        );
        if let Some(ref wal) = ws.rt.wal {
            self.guard_sync(wal.sync_data())?;
        }
        let wname = SegmentKind::Wal.file_name(new_wal_id);
        staged_names.push(wname.clone());
        let staged_wal = match self.guard_write(BlockLogWriter::create(
            self.vfs.as_ref(),
            &wname,
            new_wal_id,
        )) {
            Ok(w) => {
                self.guard_sync(w.sync_data())?;
                self.sync_dir()?;
                w
            }
            Err(e) => {
                self.cleanup_staged_if_ready(&staged_names);
                return Err(e);
            }
        };
        edits.push(VersionEdit::SetMinLiveWal(new_wal_id));
        stats.reclaimed_pages = self.apply_cow_and_flip(
            ws,
            (&pk_ops, &sec_ops),
            &edits,
            (pub_seq, gc_h),
            Some((pub_seq, new_wal_id)),
            &staged_names,
            |ws| {
                ws.rt.sty_readers.extend(staged_segs);
                ws.rt.sidx_readers.extend(staged_sidxs);
                (ws.rt.wal, ws.rt.mem_bytes) = (Some(staged_wal), 0);
                ws.rt.mem_layers.clear();
                ws.rt.mem_sec_layers.clear();
                ws.rt.mem_search.clear();
                ws.rt.live_wal_ids = BTreeSet::from([new_wal_id]);
            },
        )?;

        let mut unlinked = 0usize;
        for ow in old_wals {
            unlinked += usize::from(remove_ignore_not_found(
                self.vfs.as_ref(),
                &SegmentKind::Wal.file_name(ow),
            )?);
        }
        if self.opts.manifest_rollover_bytes > 0
            && ws.current_slot.active_manifest_valid_len >= self.opts.manifest_rollover_bytes
        {
            unlinked += self.rollover_manifest(ws)?;
        }
        if unlinked > 0 {
            self.sync_dir()?;
        }
        stats.unlinked_files = unlinked.saturating_add(self.unlink_retired_inner(ws)?);
        Ok(stats)
    }

    fn rollover_manifest(&self, ws: &mut WriterState) -> Result<usize, DbError> {
        let next_mid = ws.alloc_file_id();
        let (new_mlog, new_len, new_crc) = self.guard_write(
            ManifestLog::create_snapshot_unsynced(self.vfs.as_ref(), next_mid, &ws.catalog),
        )?;
        self.guard_sync(new_mlog.sync_data())?;
        self.sync_dir()?;
        let next_slot = self.build_next_superblock(
            ws,
            ws.roots,
            ws.index_allocated_pages,
            None,
            false,
            next_mid,
            new_len,
            new_crc,
        )?;
        if let Err(e) = self.write_and_sync_slot(ws, &next_slot) {
            drop(new_mlog);
            self.cleanup_staged_if_ready(&[SegmentKind::Manifest.file_name(next_mid)]);
            return Err(e);
        }
        let old_mid = ws.rt.manifest.as_ref().unwrap().manifest_id();
        (ws.rt.manifest, ws.current_slot) = (Some(new_mlog), next_slot);
        Ok(usize::from(remove_ignore_not_found(
            self.vfs.as_ref(),
            &SegmentKind::Manifest.file_name(old_mid),
        )?))
    }

    fn write_sty_segment(
        &self,
        seg_id: SegmentId,
        def: &TableDef,
        level: u8,
        entries: &[(Vec<u8>, CommitSeq, Vec<ScalarValue>)],
        shadowed_ords: &[usize],
    ) -> Result<StySegmentMeta, DbError> {
        let seg_name = SegmentKind::Sty.file_name(seg_id);
        let names: Vec<&str> = def
            .columns
            .iter()
            .map(|c| c.name.as_str())
            .chain(["__dbsty_seq", "__dbsty_op"])
            .collect();
        let schema: Vec<_> = def
            .columns
            .iter()
            .map(|c| c.logical_type.clone())
            .chain([LogicalType::UInt64, LogicalType::Int32])
            .collect();
        let (min_seq, max_seq) = (
            entries.iter().map(|(_, s, _)| *s).min().unwrap_or(0),
            entries.iter().map(|(_, s, _)| *s).max().unwrap_or(0),
        );
        let mut opts = StyWriteOptions::default()
            .with_sorted_by_pk(true)
            .with_immutable_dbsty_segment(true);
        opts.writer_epoch = max_seq;
        let map_e = |e: crate::model::write::WriteError| match e {
            crate::model::write::WriteError::Io(io) => DbError::from(io),
            crate::model::write::WriteError::OutOfMemory => DbError::OutOfMemory,
            _ => DbError::InvalidArgument("write .sty failed"),
        };
        self.write_staged_file(&seg_name, |file| {
            let (mut writer, mut sink) = (StyWriter::new(opts), WriteAtByteWrite::new(file));
            self.guard_write(writer.begin(&names, &schema, &mut sink).map_err(map_e))?;
            for chunk in entries.chunks(BATCH_SIZE) {
                let rows: Vec<_> = chunk
                    .iter()
                    .map(|(_, s, r)| {
                        [
                            r.as_slice(),
                            &[
                                ScalarValue::UInt64(*s),
                                ScalarValue::Int32(i32::from(ROW_OP_PUT)),
                            ],
                        ]
                        .concat()
                    })
                    .collect();
                self.guard_write(
                    writer
                        .write_batch(&rows_to_owned_batch(&rows, &schema)?, &mut sink)
                        .map_err(map_e),
                )?;
            }
            self.guard_write(writer.finish(&mut sink).map_err(map_e))?;
            Ok(())
        })?;
        let mut deleted_bitmap = vec![0u8; entries.len().div_ceil(8)];
        for &ord in shadowed_ords {
            set_bitmap_bit(&mut deleted_bitmap, ord);
        }
        Ok(StySegmentMeta {
            seg_id,
            table_id: def.table_id,
            level,
            row_count: entries.len() as u64,
            min_user_key: entries.first().map_or_else(Vec::new, |(k, _, _)| k.clone()),
            max_user_key: entries.last().map_or_else(Vec::new, |(k, _, _)| k.clone()),
            min_seq,
            max_seq,
            bound_sidx_id: 0,
            deleted_bitmap,
        })
    }

    fn pick_compaction_candidate(
        &self,
        ws: &WriterState,
        force_all: bool,
        gc_h: CommitSeq,
        elide: bool,
        skip: &BTreeSet<TableId>,
    ) -> Option<(TableId, bool)> {
        if let Some(s) =
            ws.catalog.segments.values().find(|s| {
                !skip.contains(&s.table_id) && is_dropped_unpinned_tid(ws, s.table_id, gc_h)
            })
        {
            return Some((s.table_id, true));
        }
        if let Some(&tid) = ws
            .rt
            .tables_mvcc
            .keys()
            .find(|&&t| !skip.contains(&t) && is_dropped_unpinned_tid(ws, t, gc_h))
        {
            return Some((tid, true));
        }
        let mut per_tbl = BTreeMap::<TableId, (usize, usize, bool, bool)>::new();
        for s in ws.catalog.segments.values() {
            if skip.contains(&s.table_id) || !ws.catalog.tables.contains_key(&s.table_id) {
                continue;
            }
            let e = per_tbl.entry(s.table_id).or_insert((0, 0, false, false));
            (e.0, e.1, e.2) = (
                e.0 + 1,
                e.1 + usize::from(s.level == 0),
                e.2 | (s.level < 3),
            );
            let del = bitmap_ones(&s.deleted_bitmap);
            e.3 |= elide && s.row_count > 0 && del.saturating_mul(4) >= s.row_count;
        }
        let trigger = self.opts.l0_compaction_trigger.max(2);
        per_tbl
            .into_iter()
            .find(|&(_, (total, l0, low, high_del))| {
                if force_all {
                    total >= 2 || low || high_del
                } else {
                    high_del || l0 >= trigger
                }
            })
            .map(|(tid, _)| (tid, false))
    }

    fn compact_table_inner(
        &self,
        ws: &mut WriterState,
        tid: TableId,
        is_purge: bool,
        force_all: bool,
    ) -> Result<CompactStats, DbError> {
        let (pub_seq, gc_h, elide_tomb) = self.gc_params();
        let mut stats = CompactStats::default();
        let inputs: Vec<_> = ws
            .catalog
            .segments
            .values()
            .filter(|s| s.table_id == tid)
            .cloned()
            .collect();
        if is_purge {
            let (mut pk_ops, mut sec_ops) = (Vec::new(), Vec::new());
            let (_, vdead) = prune_mvcc_btree(ws, &tid.to_be_bytes(), gc_h, true, &mut pk_ops)?;
            prune_sec_btree(ws, Some(tid), gc_h, elide_tomb, &mut sec_ops)?;
            let edits: Vec<_> = inputs
                .iter()
                .map(|s| VersionEdit::RetireSegment(s.seg_id, pub_seq))
                .collect();
            let finish_purge = |ws: &mut WriterState| {
                ws.apply_vdead(vdead);
                ws.rt.tables_mvcc.remove(&tid);
                prune_dropped_indexes_mvcc(ws, Some(tid), gc_h);
            };
            if !pk_ops.is_empty() || !sec_ops.is_empty() || !edits.is_empty() {
                stats.reclaimed_pages = self.apply_cow_and_flip(
                    ws,
                    (&pk_ops, &sec_ops),
                    &edits,
                    (pub_seq, gc_h),
                    None,
                    &[],
                    finish_purge,
                )?;
                stats.merged_segments = inputs
                    .len()
                    .max(usize::from(!pk_ops.is_empty() || !sec_ops.is_empty()));
                stats.unlinked_files = self.unlink_retired_inner(ws)?;
            } else {
                finish_purge(ws);
                self.publish_view(ws);
            }
            return Ok(stats);
        }

        let Some(def) = ws.rt.tables_mvcc.get(&tid).map(|v| v.def.clone()) else {
            return Ok(stats);
        };
        if inputs.is_empty() {
            return Ok(stats);
        }
        let in_ids: BTreeSet<_> = inputs.iter().map(|s| s.seg_id).collect();
        let tgt_lvl = if force_all {
            3
        } else {
            inputs
                .iter()
                .map(|s| s.level)
                .max()
                .unwrap_or(0)
                .saturating_add(1)
                .min(3)
        };
        let mut pk_ops = Vec::new();
        let (mut sty_reqs, mut surv_meta, mut shadowed, mut seen_uk) = (
            BTreeMap::<SegmentId, Vec<(usize, u64)>>::new(),
            Vec::new(),
            Vec::new(),
            BTreeSet::<Vec<u8>>::new(),
        );
        let (kept_pk, vdead) =
            prune_mvcc_btree(ws, &tid.to_be_bytes(), gc_h, elide_tomb, &mut pk_ops)?;
        for (uk, seq, lv) in kept_pk {
            let is_sh = !seen_uk.insert(uk.clone());
            if lv.storage_tier == STORAGE_TIER_STY_SEG && in_ids.contains(&lv.segment_id) {
                if is_sh {
                    shadowed.push(surv_meta.len());
                }
                sty_reqs
                    .entry(lv.segment_id)
                    .or_default()
                    .push((surv_meta.len(), u64::from(lv.row_ordinal)));
                surv_meta.push((uk, seq));
            }
        }
        let proj: Vec<usize> = (0..def.columns.len()).collect();
        let fetched = fetch_batched_sty(sty_reqs, surv_meta.len(), &proj, &NeverCancel, |sid| {
            ws.sty_reader(sid)
        })?;
        let surv_sty: Vec<_> = surv_meta
            .into_iter()
            .zip(fetched)
            .filter_map(|((u, s), r)| r.map(|v| (u, s, v)))
            .collect();
        let (mut edits, mut staged_segs, mut staged_sidxs) = (Vec::new(), Vec::new(), Vec::new());
        if !surv_sty.is_empty() {
            self.write_sty_and_index(
                ws,
                &def,
                tgt_lvl,
                &surv_sty,
                &shadowed,
                &mut pk_ops,
                &mut edits,
                &mut staged_segs,
                &mut staged_sidxs,
            )?;
        }
        for s in &inputs {
            for (&sid, sm) in &ws.catalog.sidx_segments {
                if sm.bound_sty_id == s.seg_id {
                    edits.push(VersionEdit::RetireSidx(sid, pub_seq));
                }
            }
            edits.push(VersionEdit::RetireSegment(s.seg_id, pub_seq));
        }
        let mut sec_ops = Vec::new();
        prune_sec_btree(ws, Some(tid), gc_h, elide_tomb, &mut sec_ops)?;
        let staged_names = staged_file_names(&staged_segs, &staged_sidxs);
        stats.reclaimed_pages = self.apply_cow_and_flip(
            ws,
            (&pk_ops, &sec_ops),
            &edits,
            (pub_seq, gc_h),
            None,
            &staged_names,
            |ws| {
                ws.apply_vdead(vdead);
                ws.rt.sty_readers.extend(staged_segs);
                ws.rt.sidx_readers.extend(staged_sidxs);
                prune_dropped_indexes_mvcc(ws, Some(tid), gc_h);
            },
        )?;
        stats.merged_segments = inputs.len();
        stats.unlinked_files = self.unlink_retired_inner(ws)?;
        Ok(stats)
    }

    fn gc_vlogs_inner(&self, ws: &mut WriterState, force: bool) -> Result<CompactStats, DbError> {
        let (pub_seq, gc_h, elide_tomb) = self.gc_params();
        let mut stats = CompactStats::default();
        if ws.catalog.vlogs.is_empty() {
            return Ok(stats);
        }
        let (mut live_ptrs, mut pk_ops, mut pinned_mem) =
            (BTreeSet::new(), Vec::new(), BTreeSet::new());
        let (kept_pk, vdead) = prune_mvcc_btree(ws, &[], gc_h, elide_tomb, &mut pk_ops)?;
        for (_, _, lv) in kept_pk {
            if let Some(p) = lv.vlog_ptr {
                live_ptrs.insert((p.vlog_file_id, p.frame_offset));
            }
        }
        let mut pending_dead = BTreeMap::<SegmentId, u64>::new();
        for &(vid, bytes) in &vdead {
            let e = pending_dead.entry(vid).or_insert(0);
            *e = e.saturating_add(bytes);
        }
        for l in &ws.rt.mem_layers {
            for e in l.values() {
                if let MemEntry::PutVLog(p) = e {
                    live_ptrs.insert((p.vlog_file_id, p.frame_offset));
                    pinned_mem.insert(p.vlog_file_id);
                }
            }
        }
        let cands: Vec<SegmentId> = ws
            .catalog
            .vlogs
            .values()
            .filter(|v| {
                let dead = v
                    .dead_bytes
                    .saturating_add(pending_dead.get(&v.vlog_id).copied().unwrap_or(0))
                    .min(v.total_bytes);
                v.total_bytes > 0
                    && !pinned_mem.contains(&v.vlog_id)
                    && if force {
                        dead > 0 || !live_ptrs.iter().any(|&(id, _)| id == v.vlog_id)
                    } else {
                        dead.saturating_mul(2) >= v.total_bytes
                    }
            })
            .map(|v| v.vlog_id)
            .collect();
        if cands.is_empty() && pk_ops.is_empty() {
            return Ok(stats);
        }
        let (mut edits, mut staged_dest) = (Vec::new(), None);
        if !cands.is_empty() {
            let dest_id = ws.alloc_file_id();
            let mut dest = self.create_synced_vlog(dest_id)?;
            for &src_id in &cands {
                let src_ra = open_ro(self.vfs.as_ref(), &SegmentKind::VLog.file_name(src_id))?;
                let reloc = match self.guard_write(compact_live_values(
                    src_ra.as_ref(),
                    src_id,
                    &mut dest,
                    true,
                    |p, _, _| live_ptrs.contains(&(p.vlog_file_id, p.frame_offset)),
                )) {
                    Ok(r) => r,
                    Err(e) => {
                        drop(dest);
                        self.cleanup_staged_if_ready(&[SegmentKind::VLog.file_name(dest_id)]);
                        return Err(e);
                    }
                };
                for (_, np, pk, seq) in reloc {
                    stats.vlog_relocated_bytes = stats
                        .vlog_relocated_bytes
                        .saturating_add(u64::from(np.stored_val_len));
                    pk_ops.push((mvcc_key(&pk, seq)?, Some(LeafValue::encode_vlog(np)?)));
                }
                edits.push(VersionEdit::RetireVLog(src_id, pub_seq));
            }
            if dest.len() > 0 {
                self.guard_sync(dest.sync_data())?;
                self.sync_dir()?;
                edits.push(VersionEdit::AddVLog(VLogFileMeta {
                    vlog_id: dest_id,
                    total_bytes: dest.len(),
                    dead_bytes: 0,
                }));
                staged_dest = Some((
                    dest_id,
                    dest,
                    open_ro(self.vfs.as_ref(), &SegmentKind::VLog.file_name(dest_id))?,
                ));
            } else {
                drop(dest);
                let _ = remove_ignore_not_found(
                    self.vfs.as_ref(),
                    &SegmentKind::VLog.file_name(dest_id),
                );
                self.sync_dir()?;
            }
        }
        let staged_names: Vec<_> = staged_dest
            .as_ref()
            .map(|(id, _, _)| SegmentKind::VLog.file_name(*id))
            .into_iter()
            .collect();
        stats.reclaimed_pages = self.apply_cow_and_flip(
            ws,
            (&pk_ops, &[]),
            &edits,
            (pub_seq, gc_h),
            None,
            &staged_names,
            |ws| {
                ws.apply_vdead(vdead);
                if let Some((did, dest, ro)) = staged_dest {
                    ws.rt.vlog_readers.insert(did, ro);
                    ws.rt.active_vlog = Some(dest);
                } else if ws
                    .rt
                    .active_vlog
                    .as_ref()
                    .is_some_and(|v| cands.contains(&v.file_id()))
                {
                    ws.rt.active_vlog = None;
                }
            },
        )?;
        stats.unlinked_files = self.unlink_retired_inner(ws)?;
        Ok(stats)
    }

    pub(super) fn unlink_retired_inner(&self, ws: &mut WriterState) -> Result<usize, DbError> {
        if ws.catalog.retired_files.is_empty() {
            return Ok(0);
        }
        // Re-sample SnapshotTracker AFTER the preceding publish_view so concurrent readers
        // that cloned the previous view cannot observe unlinked files.
        let (_, gc_h, _) = self.gc_params();
        let live = build_live_file_set(&ws.current_slot, &ws.catalog, &ws.rt.live_wal_ids, false);
        let (mut keep, mut drop_names) = (Vec::new(), Vec::new());
        for (rseq, name) in core::mem::take(&mut ws.catalog.retired_files) {
            if rseq >= gc_h {
                keep.push((rseq, name));
            } else if is_retirable_segment(&name) && !live.contains(&name) {
                match parse_segment_name(&name) {
                    Some((SegmentKind::Sty, id)) => {
                        ws.rt.sty_readers.remove(&id);
                    }
                    Some((SegmentKind::VLog, id)) => {
                        ws.rt.vlog_readers.remove(&id);
                    }
                    Some((SegmentKind::Search, id)) => {
                        ws.rt.sidx_readers.remove(&id);
                    }
                    _ => {}
                }
                drop_names.push(name);
            }
        }
        ws.catalog.retired_files = keep;
        if drop_names.is_empty() {
            return Ok(0);
        }
        self.publish_view(ws);
        let mut unlinked = 0usize;
        for name in drop_names {
            unlinked += usize::from(remove_ignore_not_found(self.vfs.as_ref(), &name)?);
        }
        if unlinked > 0 {
            self.sync_dir()?;
            ws.rt
                .pending_maint_edits
                .push(VersionEdit::ClearRetiredBefore(gc_h));
        }
        Ok(unlinked)
    }
}
