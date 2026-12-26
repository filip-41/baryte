//! Crash recovery (P0–P5), WAL replay, fresh bootstrap and offline `verify`.

use super::*;

fn check_vlog_ptr_floor(
    vf: &dyn ReadAt,
    ptr: VLogPtr,
    uk: &[u8],
    floors: &mut FlorMap,
) -> Result<(), DbError> {
    let (_, _, alen) = read_vlog_frame_with_len(vf, ptr, Some(uk))?;
    let end = ptr
        .frame_offset
        .checked_add(alen)
        .ok_or(DbError::CorruptVLog("end ovf"))?;
    let fl = floors.entry(ptr.vlog_file_id).or_insert(0);
    *fl = (*fl).max(end);
    Ok(())
}
fn open_vlogs(vfs: &dyn StoreVfs, cat: &CatalogState) -> Result<(VlogMap, FlorMap), DbError> {
    let (mut readers, mut floors) = (BTreeMap::new(), BTreeMap::new());
    for (&vid, vm) in &cat.vlogs {
        readers.insert(vid, open_ro(vfs, &SegmentKind::VLog.file_name(vid))?);
        floors.insert(vid, vm.total_bytes);
    }
    Ok((readers, floors))
}
type LiveSegs = (
    BTreeMap<SegmentId, StyEntry>,
    BTreeMap<SegmentId, Arc<SidxReader>>,
);

fn open_live_segments(
    vfs: &dyn StoreVfs,
    cat: &CatalogState,
    validate_all: bool,
    cache_budget: &Arc<StripeCacheBudget>,
) -> Result<LiveSegs, DbError> {
    let (mut sty_readers, mut sidx_readers) = (BTreeMap::new(), BTreeMap::new());
    for (&sid, smeta) in &cat.segments {
        let entry = open_sty(
            vfs,
            sid,
            cat.tables.get(&smeta.table_id),
            Arc::clone(cache_budget),
        )?;
        if validate_all {
            entry.reader.validate(&InlineExecutor, &NeverCancel)?;
        }
        ensure!(
            smeta.row_count == entry.reader.meta().row_count(),
            DbError::CorruptManifest("segment row_count mismatch")
        );
        sty_readers.insert(sid, entry);
    }
    for (&sid, smeta) in &cat.sidx_segments {
        let sty_rc = sty_readers
            .get(&smeta.bound_sty_id)
            .map(|e| e.reader.meta().row_count())
            .ok_or(DbError::CorruptSearch("sidx bound to missing .sty"))?;
        let exp_fc = cat.indexes.get(&smeta.index_id).map(|i| i.cols.len());
        let sr = open_sidx(vfs, sid, smeta, sty_rc, exp_fc)?;
        if validate_all {
            sr.verify()?;
        }
        sidx_readers.insert(sid, sr);
    }
    Ok((sty_readers, sidx_readers))
}

fn collect_live_wal_ids(names: &[String], min_wal: SegmentId) -> Result<Vec<SegmentId>, DbError> {
    let mut ids: Vec<_> = names
        .iter()
        .filter_map(|n| match parse_segment_name(n) {
            Some((SegmentKind::Wal, id)) if id >= min_wal => Some(id),
            _ => None,
        })
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids.contains(&min_wal)
        .then_some(ids)
        .ok_or_else(|| DbError::MissingLiveSegment(SegmentKind::Wal.file_name(min_wal)))
}
pub(super) fn apply_catalog_edit(
    cat: &mut CatalogState,
    mvcc: Option<MvccCatalog<'_>>,
    seq: CommitSeq,
    edit: VersionEdit,
) -> Result<(), DbError> {
    if let Some((tm, im)) = mvcc {
        match &edit {
            VersionEdit::CreateTable(d) => {
                tm.insert(d.table_id, Versioned::born(d.clone(), seq));
            }
            VersionEdit::CreateIndex(d) => {
                im.insert(d.index_id, Versioned::born(d.clone(), seq));
            }
            VersionEdit::DropIndex(id) => {
                if let Some(v) = im.get_mut(id) {
                    v.dropped_seq = Some(seq);
                }
            }
            VersionEdit::DropTable(t, _) => {
                if let Some(v) = tm.get_mut(t) {
                    v.dropped_seq = Some(seq);
                }
                im.values_mut()
                    .filter(|v| v.def.table_id == *t && v.dropped_seq.is_none())
                    .for_each(|v| v.dropped_seq = Some(seq));
            }
            _ => {}
        }
    }
    cat.apply_edit(edit)
}

#[allow(clippy::too_many_arguments)]
fn replay_wal_segments(
    vfs: &dyn StoreVfs,
    wal_ids: &[SegmentId],
    mode: (CommitSeq, bool, bool, bool),
    cat: &mut CatalogState,
    mut mvcc: Option<MvccCatalog<'_>>,
    vlogs: (&mut VlogMap, &mut FlorMap),
    mut pending: Option<&mut Vec<VersionEdit>>,
    mut on_op: impl FnMut(CommitSeq, TxId, &WalOp, &CatalogState, &VlogMap) -> Result<(), DbError>,
) -> Result<(CommitSeq, u64, u64), DbError> {
    let ((ckpt_seq, allow_torn, strict_dur, trunc_rw), (vlogs, floors)) = (mode, vlogs);
    let (mut pub_seq, mut max_tx, mut last_len) = (ckpt_seq, 0u64, 0u64);
    for (idx, &wid) in wal_ids.iter().enumerate() {
        let (is_last, wname) = (idx + 1 == wal_ids.len(), SegmentKind::Wal.file_name(wid));
        let scan = scan_block_log_with_mode(
            vfs.open_read_only(&wname)?.as_ref(),
            wid,
            allow_torn && is_last,
            !is_last || strict_dur,
        )?;
        if is_last {
            last_len = scan.valid_len;
            if scan.had_torn_tail && trunc_rw {
                BlockLogWriter::open_append(vfs.open_file(&wname)?, wid, scan.valid_len)?
                    .truncate_to(scan.valid_len)?;
            }
        }
        for (payload, _) in scan.records {
            let batch = WalCommitBatch::decode(&payload)?;
            max_tx = max_tx.max(batch.tx_id);
            if batch.commit_seq <= ckpt_seq {
                continue;
            }
            let exp_seq = pub_seq
                .checked_add(1)
                .ok_or(DbError::CorruptWalInterior("seq ovf"))?;
            ensure!(
                batch.commit_seq == exp_seq,
                DbError::CorruptWalInterior("non-contiguous commit_seq")
            );
            for op in &batch.ops {
                let ddl_edit = match op {
                    WalOp::CreateTable(d) => {
                        ensure!(
                            !cat.tables.contains_key(&d.table_id),
                            DbError::CorruptWalInterior("dup table_id")
                        );
                        Some(VersionEdit::CreateTable(d.clone()))
                    }
                    WalOp::DropTable(tid) => Some(VersionEdit::DropTable(*tid, batch.commit_seq)),
                    WalOp::CreateIndex(d) => {
                        ensure!(
                            !cat.indexes.contains_key(&d.index_id),
                            DbError::CorruptWalInterior("dup index_id")
                        );
                        Some(VersionEdit::CreateIndex(d.clone()))
                    }
                    WalOp::DropIndex { index_id, .. } => {
                        let mut rets = Vec::new();
                        retire_sidx_for_index(cat, *index_id, batch.commit_seq, &mut rets);
                        for re in rets {
                            if let Some(pe) = pending.as_deref_mut() {
                                pe.push(re.clone());
                            }
                            cat.apply_edit(re)?;
                        }
                        Some(VersionEdit::DropIndex(*index_id))
                    }
                    WalOp::PutVLogPtr(_, user_key, ptr) => {
                        let vid = ptr.vlog_file_id;
                        let vf = match vlogs.get(&vid) {
                            Some(r) => Arc::clone(r),
                            None => {
                                let ra = open_ro(vfs, &SegmentKind::VLog.file_name(vid))?;
                                let m = VLogFileMeta {
                                    vlog_id: vid,
                                    total_bytes: ra.len(),
                                    dead_bytes: 0,
                                };
                                vlogs.insert(vid, Arc::clone(&ra));
                                if let Entry::Vacant(e) = cat.vlogs.entry(vid) {
                                    e.insert(m);
                                    if let Some(pe) = pending.as_deref_mut() {
                                        pe.push(VersionEdit::AddVLog(m));
                                    }
                                }
                                ra
                            }
                        };
                        check_vlog_ptr_floor(vf.as_ref(), *ptr, user_key, floors)?;
                        None
                    }
                    WalOp::PutInline(..) | WalOp::DeleteKey(..) => None,
                };
                if let Some(e) = ddl_edit {
                    if let Some(pe) = pending.as_deref_mut() {
                        pe.push(e.clone());
                    }
                    let m = mvcc.as_mut().map(|(t, i)| (&mut **t, &mut **i));
                    apply_catalog_edit(cat, m, batch.commit_seq, e)?;
                }
                on_op(batch.commit_seq, batch.tx_id, op, cat, vlogs)?;
            }
            pub_seq = batch.commit_seq;
        }
    }
    Ok((pub_seq, max_tx, last_len))
}

impl DbEngine {
    /// Opens an existing `.dbsty/` database or bootstraps a new one if `opts.create_if_missing`.
    pub fn open(vfs: Arc<dyn StoreVfs>, opts: DbOptions) -> Result<Arc<Self>, DbError> {
        opts.validate()?;
        // P0: Acquire exclusive LOCK (RW only) and inventory directory.
        let lock = (!opts.read_only)
            .then(|| {
                vfs.try_lock_exclusive(LOCK_FILE_NAME).map_err(|e| match e {
                    IoError::WouldBlock => DbError::Locked,
                    other => DbError::from(other),
                })
            })
            .transpose()?;
        let mut dir_names = vfs.read_dir_names()?;
        dir_names.sort();
        if !dir_names.iter().any(|n| n == CURRENT_FILE_NAME) {
            if dir_names
                .iter()
                .any(|n| n != LOCK_FILE_NAME && parse_segment_name(n).is_some())
            {
                return Err(DbError::CorruptSuperblock(
                    "missing CURRENT in non-empty directory",
                ));
            }
            if opts.read_only || !opts.create_if_missing {
                return Err(DbError::NotFound(String::from(
                    "CURRENT superblock not found",
                )));
            }
            return Self::bootstrap_fresh(vfs, opts, lock.unwrap());
        }

        // P1: CURRENT dual-slot quorum & advisory lock metadata.
        let (current_file, slot) = if opts.read_only {
            (
                None,
                read_superblock_quorum(vfs.open_read_only(CURRENT_FILE_NAME)?.as_ref())?,
            )
        } else {
            let rw = vfs.open_file(CURRENT_FILE_NAME)?;
            let s = read_superblock_quorum(rw.as_ref())?;
            (Some(rw), s)
        };
        if let Some(ref l) = lock {
            let nonce = slot.generation.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ opts.init_seed;
            write_lock_frame(
                l.as_ref(),
                slot.db_uuid,
                nonce,
                slot.generation,
                slot.logical_clock_watermark,
            )?;
        }

        // P2: Verify CoW B+Tree INDEX roots and truncate uncheckpointed tail (CP-07).
        let roots = CowRoots {
            pages: slot.root_pages,
            crcs: slot.root_crcs,
        };
        let idx_name = SegmentKind::Index.file_name(slot.index_file_id);
        let (idx_r, idx_w) = if opts.read_only {
            (open_ro(vfs.as_ref(), &idx_name)?, None)
        } else {
            let wf: Arc<dyn StoreFile> = Arc::from(open_rw(vfs.as_ref(), &idx_name)?);
            (Arc::clone(&wf) as Arc<dyn ReadAt>, Some(wf))
        };
        let btree = CowBTreeStore::open_verified(
            idx_r,
            idx_w,
            slot.page_size_exp,
            slot.index_allocated_pages,
            roots,
        )?;

        // P3: Replay MANIFEST strictly at CURRENT checkpoint and open live .sty / .vlg handles.
        let replay = ManifestLog::open_at_checkpoint(
            vfs.as_ref(),
            slot.active_manifest_id,
            slot.active_manifest_valid_len,
            slot.active_manifest_crc32c_masked,
            opts.read_only,
        )?;
        let (mut catalog, manifest_log) = (replay.state, replay.log);
        let (mut pending_wal_edits, mut pending_maint_edits) = (Vec::new(), Vec::new());
        let stripe_cache_budget = StripeCacheBudget::new(DEFAULT_MAX_STRIPE_CACHE_BYTES);
        let (sty_readers, mut sidx_readers) =
            open_live_segments(vfs.as_ref(), &catalog, false, &stripe_cache_budget)?;
        let (mut vlog_readers, mut vlog_floors) = open_vlogs(vfs.as_ref(), &catalog)?;
        let mut tables_mvcc: BTreeMap<TableId, Versioned<TableDef>> = catalog
            .tables
            .iter()
            .map(|(&tid, d)| (tid, Versioned::born(d.clone(), 0)))
            .collect();
        let mut indexes_mvcc: BTreeMap<IndexId, Versioned<IndexDef>> = catalog
            .indexes
            .iter()
            .map(|(&iid, d)| (iid, Versioned::born(d.clone(), 0)))
            .collect();

        // P4: Scan & redo WAL segments (`>= min_live_wal_id`) BEFORE truncating VLog tails.
        let wal_ids = collect_live_wal_ids(
            &dir_names,
            slot.min_live_wal_id.max(catalog.min_live_wal_id),
        )?;
        let strict_dur = (slot.state_flags & SUPERBLOCK_FLAG_STRICT_DURABILITY) != 0;
        let (idx_c_p4, exp_p4) = (btree.page_cache(), btree.page_size_exp());
        let (mut live_rows, mut redo_map, mut redo_bytes) =
            (slot.live_rows, BTreeMap::new(), 0usize);
        let (mut redo_sec_map, mut redo_sec_bytes, mut cur_seq) = (BTreeMap::new(), 0usize, 0u64);
        let mut batch_sec = BTreeMap::<Vec<u8>, Vec<u8>>::new();
        let mut mem_search = BTreeMap::<IndexId, Arc<MemSearchDelta>>::new();
        let (pub_seq, max_tx, newest_wal_len) = replay_wal_segments(
            vfs.as_ref(),
            &wal_ids,
            (
                slot.checkpoint_commit_seq,
                true,
                strict_dur,
                !opts.read_only,
            ),
            &mut catalog,
            Some((&mut tables_mvcc, &mut indexes_mvcc)),
            (&mut vlog_readers, &mut vlog_floors),
            Some(&mut pending_wal_edits),
            |seq, _, op, cat, vlogs| {
                if seq != cur_seq {
                    if cur_seq != 0 {
                        flush_sec_batch(
                            cur_seq,
                            &mut batch_sec,
                            &mut redo_sec_map,
                            &mut redo_sec_bytes,
                        )?;
                    }
                    cur_seq = seq;
                }
                let rctx = StoreRead {
                    vfs: vfs.as_ref(),
                    idx: idx_c_p4.as_ref(),
                    exp: exp_p4,
                    roots,
                    sty: &sty_readers,
                    vlogs,
                };
                match op {
                    WalOp::DropIndex { index_id, .. } => {
                        mem_search.remove(index_id);
                        return Ok(());
                    }
                    WalOp::DropTable(_) => {
                        mem_search.retain(|id, _| cat.indexes.contains_key(id));
                        return Ok(());
                    }
                    WalOp::CreateIndex(def) => {
                        if let Some(td) = cat.tables.get(&def.table_id) {
                            if matches!(def.kind, IndexKind::Unique | IndexKind::Secondary) {
                                let rows = rctx.collect_rows(
                                    core::iter::once(&redo_map),
                                    td,
                                    seq,
                                    None,
                                    &NeverCancel,
                                )?;
                                backfill_sec_index(def, rows, Some(&mut batch_sec))
                                    .map_err(tx_err_to_db)?;
                            } else if def.kind == IndexKind::Search {
                                populate_mem_search_from_layers(
                                    &mut mem_search,
                                    def,
                                    td,
                                    core::iter::once(&redo_map),
                                    &rctx,
                                )?;
                            }
                        }
                        return Ok(());
                    }
                    _ => {}
                }
                let (tid, uk, entry, delta) = match op {
                    WalOp::PutInline(t, uk, rb) => {
                        (*t, uk.as_slice(), MemEntry::PutInline(rb.clone()), 1)
                    }
                    WalOp::PutVLogPtr(t, uk, p) => (*t, uk.as_slice(), MemEntry::PutVLog(*p), 1),
                    WalOp::DeleteKey(t, uk) => (*t, uk.as_slice(), MemEntry::Delete, -1),
                    _ => return Ok(()),
                };
                let (active, search_idxs) = (
                    active_indexes(&cat.indexes, tid, false),
                    active_indexes(&cat.indexes, tid, true),
                );
                if (!active.is_empty() || !search_idxs.is_empty())
                    && let Some(td) = cat.tables.get(&tid)
                {
                    let new_r = rctx.decode_row_src(&td.columns, uk, entry.to_row_src(), None)?;
                    if !active.is_empty() {
                        let probe = mvcc_key(uk, seq)?;
                        let old_r = rctx
                            .resolve_pk(lookup_mvcc_map(&redo_map, &probe, uk, seq), uk, seq)?
                            .and_then(|s| rctx.decode_row_src(&td.columns, uk, s, None).transpose())
                            .transpose()?;
                        apply_sec_row_delta(
                            &active,
                            uk,
                            old_r.as_deref(),
                            new_r.as_deref(),
                            &mut batch_sec,
                            |_, _, _| Ok(()),
                        )
                        .map_err(tx_err_to_db)?;
                    }
                    if !search_idxs.is_empty() {
                        upsert_mem_search(&mut mem_search, &search_idxs, uk, new_r.as_deref());
                    }
                }
                let mk = mvcc_key(uk, seq)?;
                redo_bytes = redo_bytes.saturating_add(mk.len() + entry.est_bytes());
                redo_map.insert(mk, entry);
                live_rows = add_signed(live_rows, delta);
                Ok(())
            },
        )?;
        if cur_seq != 0 {
            flush_sec_batch(
                cur_seq,
                &mut batch_sec,
                &mut redo_sec_map,
                &mut redo_sec_bytes,
            )?;
        }
        let next_tx_id = slot.next_tx_id.max(max_tx.saturating_add(1));

        // Recover VLog tails strictly above committed floor (P0-1).
        let mut active_vlog = None;
        if !opts.read_only {
            let max_vid = catalog.vlogs.keys().next_back().copied();
            for vid in catalog.vlogs.keys().copied().collect::<Vec<_>>() {
                let name = SegmentKind::VLog.file_name(vid);
                let f = open_rw(vfs.as_ref(), &name)?;
                let vlen = recover_vlog_tail(
                    f.as_ref(),
                    vid,
                    vlog_floors.get(&vid).copied().unwrap_or(0),
                )?;
                if let Some(vm) = catalog.vlogs.get_mut(&vid) {
                    (vm.total_bytes, vm.dead_bytes) = (vlen, vm.dead_bytes.min(vlen));
                }
                if max_vid == Some(vid) {
                    active_vlog = Some(VLogWriter::open_append(f, vid)?);
                }
                vlog_readers.insert(vid, open_ro(vfs.as_ref(), &name)?);
            }
        }
        let wal_writer = (!opts.read_only)
            .then(|| {
                let newest = *wal_ids.last().unwrap();
                BlockLogWriter::open_append(
                    vfs.open_file(&SegmentKind::Wal.file_name(newest))?,
                    newest,
                    newest_wal_len,
                )
            })
            .transpose()?;

        // P5: Advance next_file_id and sweep unreferenced orphan/retired files.
        let max_dir_id = dir_names
            .iter()
            .filter_map(|n| parse_segment_name(n).map(|(_, id)| id))
            .max()
            .unwrap_or(0);
        let next_file_id = slot.next_file_id.max(max_dir_id.saturating_add(1));
        let live_wal_ids: BTreeSet<SegmentId> = wal_ids.into_iter().collect();
        if !opts.read_only {
            let live_files = build_live_file_set(&slot, &catalog, &live_wal_ids, false);
            let mut removed = false;
            for name in &dir_names {
                if parse_segment_name(name).is_some() && !live_files.contains(name) {
                    removed |= remove_ignore_not_found(vfs.as_ref(), name)?;
                }
            }
            if !catalog.retired_files.is_empty() {
                catalog.retired_files.clear();
                pending_maint_edits.push(VersionEdit::ClearRetiredBefore(u64::MAX));
            }
            if removed {
                vfs.sync_dir()?;
            }
        }

        sidx_readers.retain(|id, _| catalog.sidx_segments.contains_key(id));
        let dur_changed =
            !opts.read_only && (strict_dur != (opts.durability == Durability::Immediate));
        let mut ws = WriterState {
            index_allocated_pages: slot.index_allocated_pages,
            current_slot: slot,
            catalog,
            btree,
            roots,
            next_file_id,
            live_rows,
            published_seq: pub_seq,
            rt: WriterRuntime {
                _lock: lock,
                current_file,
                manifest: manifest_log,
                wal: wal_writer,
                active_vlog,
                mem_search,
                tables_mvcc,
                indexes_mvcc,
                sty_readers,
                sidx_readers,
                vlog_readers,
                live_wal_ids,
                pending_wal_edits,
                pending_maint_edits,
                ..WriterRuntime::default()
            },
        };
        push_layer(
            &mut ws.rt.mem_layers,
            &mut ws.rt.mem_bytes,
            redo_map,
            redo_bytes,
        );
        push_layer(
            &mut ws.rt.mem_sec_layers,
            &mut ws.rt.mem_bytes,
            redo_sec_map,
            redo_sec_bytes,
        );
        let ro = opts.read_only;
        let eng = Self::finish_open(
            vfs,
            opts,
            stripe_cache_budget,
            ws,
            (pub_seq, next_tx_id, slot.logical_clock_watermark),
            if ro { STATE_READ_ONLY } else { STATE_READY },
        );
        if dur_changed {
            eng.writer.with(|ws| {
                eng.persist_superblock_flip(
                    ws,
                    &[],
                    ws.roots,
                    ws.index_allocated_pages,
                    None,
                    false,
                )
            })?;
        }
        Ok(eng)
    }

    /// Opens an existing `.dbsty/` database strictly read-only without acquiring `LOCK`.
    pub fn open_read_only(
        vfs: Arc<dyn StoreVfs>,
        mut opts: DbOptions,
    ) -> Result<Arc<Self>, DbError> {
        (opts.read_only, opts.create_if_missing) = (true, false);
        Self::open(vfs, opts)
    }

    fn finish_open(
        vfs: Arc<dyn StoreVfs>,
        opts: DbOptions,
        stripe_cache_budget: Arc<StripeCacheBudget>,
        ws: WriterState,
        (pub_seq, next_tx_id, clock): (CommitSeq, u64, u64),
        state: u8,
    ) -> Arc<Self> {
        let view = ws.build_published_view();
        Arc::new(Self {
            vfs,
            opts,
            stripe_cache_budget,
            state_flag: AtomicU8::new(state),
            published_commit_seq: AtomicU64::new(pub_seq),
            next_tx_id: AtomicU64::new(next_tx_id.max(1)),
            logical_clock: AtomicU64::new(clock),
            write_busy: AtomicBool::new(false),
            snapshots: SnapshotTracker::new(),
            published: SyncLock::new(view),
            writer: SyncLock::new(ws),
        })
    }

    fn bootstrap_fresh(
        vfs: Arc<dyn StoreVfs>,
        opts: DbOptions,
        lock: Box<dyn StoreLock>,
    ) -> Result<Arc<Self>, DbError> {
        let db_uuid = derive_db_uuid(opts.init_seed);
        let (mid, iid, wid, next_id) = (1u64, 2u64, 3u64, 4u64);
        let init_cat = CatalogState {
            next_table_id: 1,
            next_index_id: 1,
            min_live_wal_id: wid,
            ..CatalogState::default()
        };
        let sync = opts.durability == Durability::Immediate;
        let (mlog, mlen, mcrc) =
            ManifestLog::create_snapshot_unsynced(vfs.as_ref(), mid, &init_cat)?;
        if sync {
            mlog.sync_data()?;
        }
        let idx_f: Arc<dyn StoreFile> =
            Arc::from(vfs.create_file(&SegmentKind::Index.file_name(iid))?);
        let idx_r: Arc<dyn ReadAt> = Arc::clone(&idx_f) as Arc<dyn ReadAt>;
        let (btree, roots, alloc_pages) =
            CowBTreeStore::bootstrap_opt_sync(idx_f, idx_r, opts.page_size_exp, sync)?;
        let wal = BlockLogWriter::create(vfs.as_ref(), &SegmentKind::Wal.file_name(wid), wid)?;
        if sync {
            wal.sync_data()?;
            vfs.sync_dir()?;
        }
        let slot = SuperblockSlot {
            slot_index: 0,
            state_flags: if sync {
                SUPERBLOCK_FLAG_STRICT_DURABILITY
            } else {
                0
            },
            page_size_exp: opts.page_size_exp,
            wal_block_exp: DEFAULT_WAL_BLOCK_EXP,
            generation: 1,
            db_uuid,
            checkpoint_commit_seq: 0,
            next_tx_id: 1,
            next_file_id: next_id,
            active_manifest_id: mid,
            active_manifest_valid_len: mlen,
            active_manifest_crc32c_masked: mcrc,
            min_live_wal_id: wid,
            index_file_id: iid,
            index_allocated_pages: alloc_pages,
            root_pages: roots.pages,
            root_crcs: roots.crcs,
            logical_clock_watermark: 0,
            live_rows: 0,
        };
        let cur = bootstrap_current_file_opt_sync(vfs.as_ref(), &slot, sync)?;
        write_lock_frame_opt_sync(
            lock.as_ref(),
            db_uuid,
            opts.init_seed ^ 0x4442_5354_5901_0001,
            1,
            0,
            sync,
        )?;
        let ws = WriterState {
            current_slot: slot,
            catalog: init_cat,
            btree,
            roots,
            index_allocated_pages: alloc_pages,
            next_file_id: next_id,
            live_rows: 0,
            published_seq: 0,
            rt: WriterRuntime {
                _lock: Some(lock),
                current_file: Some(cur),
                manifest: Some(mlog),
                wal: Some(wal),
                live_wal_ids: BTreeSet::from([wid]),
                ..WriterRuntime::default()
            },
        };
        Ok(Self::finish_open(
            vfs,
            opts,
            StripeCacheBudget::new(DEFAULT_MAX_STRIPE_CACHE_BYTES),
            ws,
            (0, 1, 0),
            STATE_READY,
        ))
    }

    /// Performs a full CRC32C and structural integrity audit across `CURRENT`, `MANIFEST`,
    /// `INDEX`, `VLOG`, `SEG-*.sty`, and `WAL` files.
    pub fn verify(&self) -> Result<VerifyReport, DbError> {
        let _permit = (!self.opts.read_only && self.state() == EngineState::Ready)
            .then(|| WritePermit::acquire(&self.write_busy));
        let vfs = self.vfs.as_ref();
        let slot = read_superblock_quorum(vfs.open_read_only(CURRENT_FILE_NAME)?.as_ref())?;
        let mut cat = ManifestLog::open_at_checkpoint(
            vfs,
            slot.active_manifest_id,
            slot.active_manifest_valid_len,
            slot.active_manifest_crc32c_masked,
            true,
        )?
        .state;
        let idx_ro = open_ro(vfs, &SegmentKind::Index.file_name(slot.index_file_id))?;
        let roots = CowRoots {
            pages: slot.root_pages,
            crcs: slot.root_crcs,
        };
        let (reach, pend, free) = verify_index_file(
            idx_ro.as_ref(),
            slot.page_size_exp,
            roots,
            slot.index_allocated_pages,
        )?;
        let clean = (slot.state_flags & SUPERBLOCK_FLAG_CLEAN_SHUTDOWN) != 0;
        let strict_dur = (slot.state_flags & SUPERBLOCK_FLAG_STRICT_DURABILITY) != 0;

        let mut dir_names = vfs.read_dir_names()?;
        dir_names.sort();
        let wal_ids =
            collect_live_wal_ids(&dir_names, slot.min_live_wal_id.max(cat.min_live_wal_id))?;
        let (mut vlog_readers, mut vlog_floors) = open_vlogs(vfs, &cat)?;
        replay_wal_segments(
            vfs,
            &wal_ids,
            (slot.checkpoint_commit_seq, !clean, strict_dur, false),
            &mut cat,
            None,
            (&mut vlog_readers, &mut vlog_floors),
            None,
            |_, _, _, _, _| Ok(()),
        )?;
        let verify_budget = StripeCacheBudget::new(0);
        let (sty_readers, _) = open_live_segments(vfs, &cat, true, &verify_budget)?;
        if roots.pages[1] != 0 {
            for (mk, val) in scan_prefix_in(
                idx_ro.as_ref(),
                slot.page_size_exp,
                PageDomain::Pk,
                roots.root(1),
                &[],
            )? {
                let (uk, _) = split_mvcc_key(&mk)?;
                let lv = LeafValue::decode(&val)?;
                match lv.storage_tier {
                    STORAGE_TIER_STY_SEG => {
                        let rc = sty_readers
                            .get(&lv.segment_id)
                            .map(|e| e.reader.meta().row_count())
                            .ok_or(DbError::CorruptIndex("B+Tree leaf references missing .sty"))?;
                        ensure!(
                            u64::from(lv.row_ordinal) < rc,
                            DbError::CorruptIndex("RowLocator OOB")
                        );
                    }
                    STORAGE_TIER_VLOG_INLINE => {
                        let ptr = lv
                            .vlog_ptr
                            .ok_or(DbError::CorruptIndex("missing VLogPtr"))?;
                        let vf = vlog_readers
                            .get(&ptr.vlog_file_id)
                            .ok_or(DbError::CorruptIndex("missing VLog"))?;
                        check_vlog_ptr_floor(vf.as_ref(), ptr, uk, &mut vlog_floors)?;
                    }
                    _ => {}
                }
            }
        }
        if roots.pages[2] != 0 {
            for (mk, val) in scan_prefix_in(
                idx_ro.as_ref(),
                slot.page_size_exp,
                PageDomain::SecIdx,
                roots.root(2),
                &[],
            )? {
                ensure!(
                    split_mvcc_key(&mk)?.0.len() >= 4,
                    DbError::CorruptIndex("short SecIdx key")
                );
                decode_sec_leaf(&val)?;
            }
        }
        let max_vid = cat.vlogs.keys().next_back().copied();
        for (&vid, vf) in &vlog_readers {
            let floor = vlog_floors.get(&vid).copied().unwrap_or(0);
            verify_vlog_file(vf.as_ref(), vid, floor, !clean && max_vid == Some(vid))?;
        }
        let live_wals: BTreeSet<_> = wal_ids.into_iter().collect();
        let known = build_live_file_set(&slot, &cat, &live_wals, true);
        if clean
            && dir_names
                .iter()
                .any(|n| parse_segment_name(n).is_some() && !known.contains(n))
        {
            return Err(DbError::CorruptManifest(
                "unreferenced orphan file during verify",
            ));
        }
        Ok(VerifyReport {
            generation: slot.generation,
            verified_sty_segments: cat.segments.len(),
            verified_sidx_segments: cat.sidx_segments.len(),
            verified_vlog_segments: cat.vlogs.len(),
            verified_index_pages: reach + pend,
            free_index_pages: free,
            live_tables: cat.tables.len(),
        })
    }
}
