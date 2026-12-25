//! Streaming sort-merge join over pre-sorted left and right batch streams.
//!
//! Uses `O(1)` working memory on 1:1 joins and a bounded equal-key group buffer on N:M duplicate
//! groups, supporting `Inner`, `Left`, `Right`, `Full`, `Semi`, `Anti`, `Mark`, `Single`,
//! `LeftDelim`, and `RightDelim` with `null_eq` (`IS NOT DISTINCT FROM`) and residual predicates.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::host::CancelToken;
use crate::ir::{CmpMode, JoinKind, JoinSpec, SortKey};
use crate::model::columnar::{BATCH_SIZE, LogicalType, OwnedBatch, VectorBatch};

use super::super::EngineError;
use super::super::eval_ops::cmp_scalars;
use super::super::pipeline::BatchSink;
use super::super::row_store::{RowBlockStore, RowId, RowLayout};
use super::super::sort::col_row_is_null;
use super::super::unwrap_dict_type;
use super::probe::{build_mark_column, eval_residual_3vl, materialize_join_chunk};
use super::table::row_may_match_3vl;

struct StreamCursor<'a> {
    batches: &'a [VectorBatch<'a>],
    b_idx: usize,
    r_idx: usize,
}

impl<'a> StreamCursor<'a> {
    fn new(batches: &'a [VectorBatch<'a>]) -> Self {
        let mut c = Self {
            batches,
            b_idx: 0,
            r_idx: 0,
        };
        c.skip_empty();
        c
    }

    fn skip_empty(&mut self) {
        while self.b_idx < self.batches.len() && self.r_idx >= self.batches[self.b_idx].len() {
            self.b_idx += 1;
            self.r_idx = 0;
        }
    }

    #[inline]
    fn current(&self) -> Option<(&'a VectorBatch<'a>, usize)> {
        let b = self.batches.get(self.b_idx)?;
        Some((
            b,
            b.sel
                .as_ref()
                .map_or(self.r_idx, |s| s[self.r_idx] as usize),
        ))
    }

    #[inline]
    fn advance(&mut self) {
        self.r_idx += 1;
        self.skip_empty();
    }
}

fn cmp_join_keys(
    lb: &VectorBatch<'_>,
    lp: usize,
    rb: &VectorBatch<'_>,
    rp: usize,
    spec: &JoinSpec,
    cmp_mode: CmpMode,
) -> Ordering {
    let asc = SortKey::asc(0);
    for (&lc, &rc) in spec.left_keys.iter().zip(&spec.right_keys) {
        let ord = cmp_scalars(
            &lb.columns[lc].slice_row_typed_scalar(lp),
            &rb.columns[rc].slice_row_typed_scalar(rp),
            &asc,
            cmp_mode,
        );
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

#[inline]
fn has_disqualifying_null(
    b: &VectorBatch<'_>,
    phys: usize,
    keys: &[usize],
    spec: &JoinSpec,
) -> bool {
    keys.iter()
        .enumerate()
        .any(|(i, &c)| !spec.key_null_eq(i) && col_row_is_null(&b.columns[c], phys))
}

fn gather_store_pair(
    l_store: &RowBlockStore,
    l_ids: &[Option<RowId>],
    r_store: &RowBlockStore,
    r_ids: &[Option<RowId>],
    seq: u64,
) -> Result<OwnedBatch, EngineError> {
    let mut left_b = l_store.gather_optional_to_batch(l_ids, seq, None)?;
    left_b
        .columns
        .extend(r_store.gather_optional_to_batch(r_ids, seq, None)?.columns);
    left_b.raw_len = l_ids.len();
    left_b.sel = None;
    left_b.batch_seq = seq;
    Ok(left_b)
}

struct MergeOut {
    kind: JoinKind,
    l_store: RowBlockStore,
    r_store: RowBlockStore,
    l_ids: Vec<Option<RowId>>,
    r_ids: Vec<Option<RowId>>,
    marks: Vec<Option<bool>>,
    seq: u64,
}

impl MergeOut {
    fn new(kind: JoinKind, flat_left: &[LogicalType], flat_right: &[LogicalType]) -> Self {
        Self {
            kind,
            l_store: RowBlockStore::new(RowLayout::new(flat_left)),
            r_store: RowBlockStore::new(RowLayout::new(flat_right)),
            l_ids: Vec::with_capacity(BATCH_SIZE),
            r_ids: Vec::with_capacity(BATCH_SIZE),
            marks: Vec::with_capacity(BATCH_SIZE),
            seq: 0,
        }
    }

    fn push_left_only(
        &mut self,
        b: &VectorBatch<'_>,
        phys: usize,
        mark: Option<bool>,
        sink: &mut dyn BatchSink,
    ) -> Result<(), EngineError> {
        let lid = self.l_store.append_row(b, phys)?;
        self.l_ids.push(Some(lid));
        self.r_ids.push(None);
        if self.kind == JoinKind::Mark {
            self.marks.push(mark);
        }
        if self.l_ids.len() >= BATCH_SIZE {
            self.flush(sink)?;
        }
        Ok(())
    }

    fn push_right_only(
        &mut self,
        b: &VectorBatch<'_>,
        phys: usize,
        sink: &mut dyn BatchSink,
    ) -> Result<(), EngineError> {
        let rid = self.r_store.append_row(b, phys)?;
        self.l_ids.push(None);
        self.r_ids.push(Some(rid));
        if self.l_ids.len() >= BATCH_SIZE {
            self.flush(sink)?;
        }
        Ok(())
    }

    fn push_pair(
        &mut self,
        lb: &VectorBatch<'_>,
        lp: usize,
        rb: &VectorBatch<'_>,
        rp: usize,
        sink: &mut dyn BatchSink,
    ) -> Result<(), EngineError> {
        let lid = self.l_store.append_row(lb, lp)?;
        let rid = self.r_store.append_row(rb, rp)?;
        self.l_ids.push(Some(lid));
        self.r_ids.push(Some(rid));
        if self.l_ids.len() >= BATCH_SIZE {
            self.flush(sink)?;
        }
        Ok(())
    }

    fn flush(&mut self, sink: &mut dyn BatchSink) -> Result<(), EngineError> {
        if self.l_ids.is_empty() {
            return Ok(());
        }
        let batch = match self.kind {
            JoinKind::Semi | JoinKind::Anti => {
                let ids: Vec<RowId> = self.l_ids.iter().map(|o| o.unwrap()).collect();
                self.l_store.gather_to_batch(&ids, self.seq, None)?
            }
            JoinKind::Mark => {
                let ids: Vec<RowId> = self.l_ids.iter().map(|o| o.unwrap()).collect();
                let mut b = self.l_store.gather_to_batch(&ids, self.seq, None)?;
                b.columns.push(build_mark_column(&self.marks));
                b
            }
            _ => gather_store_pair(
                &self.l_store,
                &self.l_ids,
                &self.r_store,
                &self.r_ids,
                self.seq,
            )?,
        };
        self.seq += 1;
        sink.push_batch(batch)?;
        self.l_store.clear();
        self.r_store.clear();
        self.l_ids.clear();
        self.r_ids.clear();
        self.marks.clear();
        Ok(())
    }
}

fn collect_equal_group(
    cur: &mut StreamCursor<'_>,
    store: &mut RowBlockStore,
    keys: &[usize],
    spec: &JoinSpec,
    dedup: bool,
) -> Result<OwnedBatch, EngineError> {
    store.clear();
    let (b0, p0) = cur.current().unwrap();
    let first = store.append_row(b0, p0)?;
    cur.advance();
    let delim_null_eq = matches!(spec.kind, JoinKind::LeftDelim | JoinKind::RightDelim);
    while let Some((nb, np)) = cur.current() {
        if !has_disqualifying_null(nb, np, keys, spec)
            && store.eq_row_vs_batch_mapped(first, nb, np, keys, keys, &spec.null_eq, delim_null_eq)
        {
            if !dedup {
                let _ = store.append_row(nb, np)?;
            }
            cur.advance();
        } else {
            break;
        }
    }
    let ids: Vec<RowId> = (0..store.len() as u32).map(RowId).collect();
    store.gather_to_batch(&ids, 0, None)
}

fn batch_rows_may_match_3vl(
    lb: &VectorBatch<'_>,
    lp: usize,
    rb: &VectorBatch<'_>,
    rp: usize,
    spec: &JoinSpec,
    cmp_mode: CmpMode,
) -> bool {
    let asc = SortKey::asc(0);
    for (ki, (&lc, &rc)) in spec.left_keys.iter().zip(&spec.right_keys).enumerate() {
        let (ln, rn) = (
            col_row_is_null(&lb.columns[lc], lp),
            col_row_is_null(&rb.columns[rc], rp),
        );
        if ln || rn {
            if spec.key_null_eq(ki) && (ln != rn) {
                return false;
            }
            continue;
        }
        if cmp_scalars(
            &lb.columns[lc].slice_row_typed_scalar(lp),
            &rb.columns[rc].slice_row_typed_scalar(rp),
            &asc,
            cmp_mode,
        ) != Ordering::Equal
        {
            return false;
        }
    }
    true
}

struct MarkRightInfo<'a> {
    right_batches: &'a [VectorBatch<'a>],
    right_non_empty: bool,
    right_has_null: bool,
    right_null_store: RowBlockStore,
    right_all_store: Option<RowBlockStore>,
}

impl<'a> MarkRightInfo<'a> {
    fn build(
        right_batches: &'a [VectorBatch<'a>],
        flat_right: &[LogicalType],
        spec: &JoinSpec,
    ) -> Result<Self, EngineError> {
        let right_non_empty = right_batches.iter().any(|b| !b.is_empty());
        let mut right_has_null = false;
        let need_detail = spec.left_keys.len() > 1 || spec.residual_expr.is_some();
        let mut right_null_store = RowBlockStore::new(RowLayout::new(flat_right));
        let mut right_all_store = (spec.residual_expr.is_some() && right_non_empty)
            .then(|| RowBlockStore::new(RowLayout::new(flat_right)));

        for rb in right_batches {
            let sel = rb.sel.as_deref();
            for i in 0..rb.len() {
                let rp = sel.map_or(i, |s| s[i] as usize);
                if let Some(all_s) = right_all_store.as_mut() {
                    let _ = all_s.append_row(rb, rp)?;
                }
                if has_disqualifying_null(rb, rp, &spec.right_keys, spec) {
                    right_has_null = true;
                    if need_detail {
                        let _ = right_null_store.append_row(rb, rp)?;
                    }
                }
            }
        }
        Ok(Self {
            right_batches,
            right_non_empty,
            right_has_null,
            right_null_store,
            right_all_store,
        })
    }

    fn eval_unmatched_mark(
        &self,
        lb: &VectorBatch<'_>,
        lp: usize,
        l_null: bool,
        saw_null_res: bool,
        spec: &JoinSpec,
        cmp_mode: CmpMode,
    ) -> Result<Option<bool>, EngineError> {
        if saw_null_res {
            return Ok(None);
        }
        if !self.right_non_empty {
            return Ok(Some(false));
        }
        if spec.left_keys.len() == 1 && spec.residual_expr.is_none() {
            if !spec.key_null_eq(0) && (l_null || self.right_has_null) {
                return Ok(None);
            }
            return Ok(Some(false));
        }
        let check_store = |store: &RowBlockStore| -> Result<bool, EngineError> {
            if store.is_empty() {
                return Ok(false);
            }
            let mut cands = Vec::new();
            for r in 0..store.len() {
                let rid = RowId(r as u32);
                if row_may_match_3vl(store, rid, lb, lp, spec) {
                    if spec.residual_expr.is_none() {
                        return Ok(true);
                    }
                    cands.push(rid);
                }
            }
            if cands.is_empty() {
                return Ok(false);
            }
            for chunk in cands.chunks(BATCH_SIZE) {
                let l_rows = vec![lp as u32; chunk.len()];
                let r_rows: Vec<Option<RowId>> = chunk.iter().copied().map(Some).collect();
                let comb = materialize_join_chunk(lb, &l_rows, store, &r_rows, 0, None)?;
                if eval_residual_3vl(&comb, spec)?
                    .into_iter()
                    .any(|f| f != Some(false))
                {
                    return Ok(true);
                }
            }
            Ok(false)
        };

        let unknown = if l_null {
            if let Some(all_s) = &self.right_all_store {
                check_store(all_s)?
            } else {
                let mut found = false;
                'scan: for rb in self.right_batches {
                    let sel = rb.sel.as_deref();
                    for i in 0..rb.len() {
                        let rp = sel.map_or(i, |s| s[i] as usize);
                        if batch_rows_may_match_3vl(lb, lp, rb, rp, spec, cmp_mode) {
                            found = true;
                            break 'scan;
                        }
                    }
                }
                found
            }
        } else {
            check_store(&self.right_null_store)?
        };
        Ok(if unknown { None } else { Some(false) })
    }
}

/// Executes a streaming sort-merge join over pre-sorted `left_batches` and `right_batches`
/// (sorted ascending, nulls last on `left_keys` / `right_keys`), streaming output into `sink`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_sort_merge_join(
    left_batches: &[VectorBatch<'_>],
    left_schema: &[LogicalType],
    right_batches: &[VectorBatch<'_>],
    right_schema: &[LogicalType],
    spec: &JoinSpec,
    cancel: &dyn CancelToken,
    sink: &mut dyn BatchSink,
) -> Result<(), EngineError> {
    let flat_left: Vec<LogicalType> = left_schema.iter().map(unwrap_dict_type).collect();
    let flat_right: Vec<LogicalType> = right_schema.iter().map(unwrap_dict_type).collect();
    let (cmp_mode, kind) = (spec.dialect.cmp_mode(), spec.kind);
    let preserve_left = matches!(kind, JoinKind::Left | JoinKind::Full | JoinKind::Single);
    let preserve_right = matches!(kind, JoinKind::Right | JoinKind::Full);
    let emit_unmatched_left = preserve_left || matches!(kind, JoinKind::Anti | JoinKind::Mark);
    let mark_info = (kind == JoinKind::Mark)
        .then(|| MarkRightInfo::build(right_batches, &flat_right, spec))
        .transpose()?;

    let (mut l_cur, mut r_cur) = (
        StreamCursor::new(left_batches),
        StreamCursor::new(right_batches),
    );
    let mut out = MergeOut::new(kind, &flat_left, &flat_right);
    let mut l_grp = RowBlockStore::new(RowLayout::new(&flat_left));
    let mut r_grp = RowBlockStore::new(RowLayout::new(&flat_right));

    while let (Some((lb, lp)), Some((rb, rp))) = (l_cur.current(), r_cur.current()) {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let l_null = has_disqualifying_null(lb, lp, &spec.left_keys, spec);
        if l_null {
            if emit_unmatched_left {
                let mark = if let Some(mi) = &mark_info {
                    mi.eval_unmatched_mark(lb, lp, true, false, spec, cmp_mode)?
                } else {
                    None
                };
                out.push_left_only(lb, lp, mark, sink)?;
            }
            l_cur.advance();
            continue;
        }
        let r_null = has_disqualifying_null(rb, rp, &spec.right_keys, spec);
        if r_null {
            if preserve_right {
                out.push_right_only(rb, rp, sink)?;
            }
            r_cur.advance();
            continue;
        }

        match cmp_join_keys(lb, lp, rb, rp, spec, cmp_mode) {
            Ordering::Less => {
                if emit_unmatched_left {
                    let mark = if let Some(mi) = &mark_info {
                        mi.eval_unmatched_mark(lb, lp, false, false, spec, cmp_mode)?
                    } else {
                        Some(false)
                    };
                    out.push_left_only(lb, lp, mark, sink)?;
                }
                l_cur.advance();
            }
            Ordering::Greater => {
                if preserve_right {
                    out.push_right_only(rb, rp, sink)?;
                }
                r_cur.advance();
            }
            Ordering::Equal => {
                let l_batch = collect_equal_group(
                    &mut l_cur,
                    &mut l_grp,
                    &spec.left_keys,
                    spec,
                    kind == JoinKind::LeftDelim,
                )?;
                let r_batch = collect_equal_group(
                    &mut r_cur,
                    &mut r_grp,
                    &spec.right_keys,
                    spec,
                    kind == JoinKind::RightDelim,
                )?;
                let (nl, nr) = (l_grp.len(), r_grp.len());
                let mut r_matched = vec![false; nr];

                for li in 0..nl {
                    let mut matches = Vec::new();
                    let mut saw_null_res = false;
                    if spec.residual_expr.is_none() {
                        matches.extend(0..nr);
                    } else {
                        let l_rep = vec![Some(RowId(li as u32)); nr];
                        let r_all: Vec<Option<RowId>> =
                            (0..nr as u32).map(|x| Some(RowId(x))).collect();
                        let comb = gather_store_pair(&l_grp, &l_rep, &r_grp, &r_all, 0)?;
                        for (ri, flag) in eval_residual_3vl(&comb, spec)?.into_iter().enumerate() {
                            match flag {
                                Some(true) => matches.push(ri),
                                None => saw_null_res = true,
                                Some(false) => {}
                            }
                        }
                    }

                    match kind {
                        JoinKind::Semi => {
                            if !matches.is_empty() {
                                out.push_left_only(&l_batch, li, None, sink)?;
                            }
                        }
                        JoinKind::Anti => {
                            if matches.is_empty() {
                                out.push_left_only(&l_batch, li, None, sink)?;
                            }
                        }
                        JoinKind::Mark => {
                            let m = if !matches.is_empty() {
                                Some(true)
                            } else if let Some(mi) = &mark_info {
                                mi.eval_unmatched_mark(
                                    &l_batch,
                                    li,
                                    false,
                                    saw_null_res,
                                    spec,
                                    cmp_mode,
                                )?
                            } else if saw_null_res {
                                None
                            } else {
                                Some(false)
                            };
                            out.push_left_only(&l_batch, li, m, sink)?;
                        }
                        JoinKind::Single => {
                            if matches.len() > 1 {
                                return Err(EngineError::CardinalityViolation(
                                    "single join matched more than one build row",
                                ));
                            }
                            if let Some(&ri) = matches.first() {
                                out.push_pair(&l_batch, li, &r_batch, ri, sink)?;
                            } else {
                                out.push_left_only(&l_batch, li, None, sink)?;
                            }
                        }
                        _ => {
                            if matches.is_empty() {
                                if preserve_left {
                                    out.push_left_only(&l_batch, li, None, sink)?;
                                }
                            } else {
                                for &ri in &matches {
                                    r_matched[ri] = true;
                                    out.push_pair(&l_batch, li, &r_batch, ri, sink)?;
                                }
                            }
                        }
                    }
                }
                if preserve_right {
                    for (ri, &m) in r_matched.iter().enumerate() {
                        if !m {
                            out.push_right_only(&r_batch, ri, sink)?;
                        }
                    }
                }
            }
        }
    }

    while let Some((lb, lp)) = l_cur.current() {
        if emit_unmatched_left {
            let mark = if let Some(mi) = &mark_info {
                let l_null = has_disqualifying_null(lb, lp, &spec.left_keys, spec);
                mi.eval_unmatched_mark(lb, lp, l_null, false, spec, cmp_mode)?
            } else {
                Some(false)
            };
            out.push_left_only(lb, lp, mark, sink)?;
        }
        l_cur.advance();
    }
    if preserve_right {
        while let Some((rb, rp)) = r_cur.current() {
            out.push_right_only(rb, rp, sink)?;
            r_cur.advance();
        }
    }
    out.flush(sink)
}
