//! Resumable fork-stack `JqVm` (`no_std + alloc`, zero `unsafe`, Miri-verified) with unified
//! `BufferBacking` / `StringView` zero-copy boundary, `Arc<ColumnVector>` dictionary pass-through,
//! and lossless Parquet VARIANT v1 output materialization.

mod exec;
mod store;
mod value;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::engine::EngineError;
use crate::engine::budget::MemoryReservation;
use crate::host::CancelToken;
use crate::ir::{EvalDialect, Instr, JqProgram};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector,
    LogicalType, MAX_VARIANT_DEPTH, OutlierRows, ScalarValue, StringView, TimeUnit,
    VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VariantMetadata, VariantMetadataBuilder,
    VectorBatch, decode_variant_framed, pack_variant_view, variant_enc,
};
use crate::model::{NodeKind, TreeTape};

pub use exec::{DEFAULT_MAX_STEPS, ForkFrame, STACK_EMPTY, StepResult, VmFrame, VmState};
pub use store::VmStore;
pub use value::{
    ARENA_FLAG_OLD, ARENA_FLAG_SHARED, ArenaObject, ArenaSlot, ArenaSlotKind, BigIntVal,
    ValueArena, ValueHandle, ValueTag,
};

#[derive(Default)]
struct CurBatch<'src> {
    col_arcs: Vec<Arc<ColumnVector<'src>>>,
    sel: Option<Vec<u32>>,
    source_seq: u64,
    next_sub_seq: u32,
    outlier_mask: Option<ValidityBitmap>,
    outlier_rows: Option<OutlierRows<'src>>,
}

/// Resumable `VectorBatch <-> JqVm` operator with mid-row [`BATCH_SIZE`] suspension, zero-clone
/// `Arc<ColumnVector>` `Dictionary` pass-through, pinned output typing, and [`MemoryReservation`] /
/// [`BudgetAccount`] hooks.
pub struct VectorVmOperator<'src> {
    code: Vec<Instr>,
    consts: Vec<ValueHandle>,
    key_consts: Vec<String>,
    dialect: EvalDialect,
    output_type: Option<LogicalType>,
    emitted_output_type: Option<LogicalType>,
    passthrough_cols: Vec<usize>,
    output_budget: Option<Arc<dyn BudgetAccount>>,
    /// Persistent VM store.
    pub store: VmStore<'src>,
    /// Fork-safe SoA VM execution state.
    pub state: VmState,
    /// Per-step bytecode execution limit (defaults to [`DEFAULT_MAX_STEPS`]).
    pub max_steps: u64,
    cur: CurBatch<'src>,
    cur_inputs: Vec<ValueHandle>,
    cur_row: usize,
    suspended_mid_row: bool,
    /// Cumulative emitted rows.
    pub total_emitted: u64,
    /// Cumulative mid-row suspensions performed at `Op::Ret`.
    pub mid_row_suspensions: u64,
}

impl<'src> VectorVmOperator<'src> {
    /// Constructs a [`VectorVmOperator`] from a compiled [`JqProgram`] and [`VmStore`].
    #[must_use]
    pub fn from_program(program: &JqProgram, mut store: VmStore<'src>) -> Self {
        Self {
            code: program.code.clone(),
            consts: program
                .consts
                .iter()
                .map(|c| store.from_scalar(c))
                .collect(),
            key_consts: program.key_consts.clone(),
            dialect: program.dialect,
            output_type: program.output_type.clone(),
            emitted_output_type: None,
            passthrough_cols: program.passthrough_cols.clone(),
            output_budget: None,
            store,
            state: VmState::new(),
            max_steps: DEFAULT_MAX_STEPS,
            cur: CurBatch::default(),
            cur_inputs: Vec::new(),
            cur_row: 0,
            suspended_mid_row: false,
            total_emitted: 0,
            mid_row_suspensions: 0,
        }
    }

    /// Attaches a [`BudgetAccount`] for tracking materialized output allocations.
    #[inline]
    #[must_use]
    pub fn with_output_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        self.output_budget = Some(budget);
        self
    }

    /// Feeds one input [`VectorBatch`] together with its per-row [`ValueHandle`] inputs.
    pub fn push_input(&mut self, batch: VectorBatch<'src>, row_inputs: Vec<ValueHandle>) {
        let raw_len = batch.raw_len();
        let (sel, active_inputs) = match batch.sel {
            Some(sel) => {
                assert!(sel.iter().all(|&r| (r as usize) < raw_len));
                let inputs = if row_inputs.len() == sel.len() {
                    row_inputs
                } else {
                    assert_eq!(row_inputs.len(), raw_len);
                    sel.iter().map(|&r| row_inputs[r as usize]).collect()
                };
                (Some(sel), inputs)
            }
            None => {
                assert_eq!(raw_len, row_inputs.len());
                (None, row_inputs)
            }
        };
        let source_seq = batch.batch_seq;
        self.cur = CurBatch {
            col_arcs: batch.columns.into_iter().map(Arc::new).collect(),
            sel,
            source_seq,
            next_sub_seq: 0,
            outlier_mask: batch.outlier_mask,
            outlier_rows: batch.outlier_rows,
        };
        self.cur_inputs = active_inputs;
        (self.cur_row, self.suspended_mid_row) = (0, false);
        self.state.clear_all();
    }

    /// Emits the next output [`VectorBatch`] capped at [`BATCH_SIZE`] rows using `reservation` and
    /// cooperative `cancel` polling inside the VM loop.
    pub fn get_output_with_cancel(
        &mut self,
        mut budget: Option<&mut MemoryReservation>,
        cancel: Option<&dyn CancelToken>,
    ) -> Result<Option<VectorBatch<'src>>, EngineError> {
        let n_in = self.cur_inputs.len();
        if self.cur.col_arcs.is_empty() && self.cur_inputs.is_empty() {
            return Ok(None);
        }
        if self.cur_row >= n_in {
            self.cur = CurBatch::default();
            return Ok(None);
        }
        let (mut yielded, mut parent_rows) = (
            Vec::with_capacity(BATCH_SIZE),
            Vec::with_capacity(BATCH_SIZE),
        );
        while self.cur_row < n_in && yielded.len() < BATCH_SIZE {
            let mut row_in = self.cur_inputs[self.cur_row];
            let phys = self
                .cur
                .sel
                .as_ref()
                .map_or(self.cur_row as u32, |s| s[self.cur_row]);
            if !self.suspended_mid_row {
                self.state.reset_for_row();
            }
            let step = exec::run_vm_with_budget(
                &mut self.store,
                &self.code,
                &mut self.consts,
                &self.key_consts,
                &mut self.state,
                self.dialect,
                self.max_steps,
                0,
                self.suspended_mid_row,
                &mut row_in,
                budget.as_deref_mut(),
                cancel,
                &mut yielded,
                &mut self.cur_inputs[self.cur_row + 1..],
            )?;
            self.cur_inputs[self.cur_row] = row_in;
            match step {
                StepResult::Yield(v) => {
                    yielded.push(v);
                    parent_rows.push(phys);
                    self.suspended_mid_row = true;
                    if yielded.len() == BATCH_SIZE {
                        self.mid_row_suspensions += u64::from(!self.state.forks.is_empty());
                        break;
                    }
                }
                StepResult::RowDone => {
                    (self.cur_row, self.suspended_mid_row) = (self.cur_row + 1, false)
                }
            }
        }
        if let Some(b) = budget
            && self.store.sync_reservation(b).is_err()
        {
            self.store.compact_if_needed_with_visitor(true, |visit| {
                self.state.visit_gc_roots(&mut *visit);
                yielded.iter_mut().for_each(&mut *visit);
                self.cur_inputs[self.cur_row..]
                    .iter_mut()
                    .for_each(&mut *visit);
                self.consts.iter_mut().for_each(&mut *visit);
            });
            self.store.sync_reservation(b)?;
        }
        if yielded.is_empty() {
            if self.cur_row >= n_in {
                self.cur = CurBatch::default();
            }
            return Ok(None);
        }
        let out_len = yielded.len();
        self.total_emitted += out_len as u64;
        let expected_ty = self
            .output_type
            .as_ref()
            .or(self.emitted_output_type.as_ref());
        let out_col = materialize_vm_output(
            &mut yielded,
            &mut self.store,
            self.output_budget.as_ref(),
            expected_ty,
        )?;
        if self.output_type.is_none()
            && self.emitted_output_type.is_none()
            && !matches!(out_col.logical_type, LogicalType::Null)
        {
            self.emitted_output_type = Some(out_col.logical_type.clone());
        }
        let mut columns: Vec<ColumnVector<'src>> = if self.passthrough_cols.is_empty() {
            self.cur
                .col_arcs
                .iter()
                .map(|c| ColumnVector::wrap_dictionary_arc(parent_rows.clone(), Arc::clone(c)))
                .collect()
        } else {
            let mut cols = Vec::with_capacity(self.passthrough_cols.len() + 1);
            for &idx in &self.passthrough_cols {
                let c = self
                    .cur
                    .col_arcs
                    .get(idx)
                    .ok_or(EngineError::ColumnOutOfBounds {
                        index: idx,
                        num_columns: self.cur.col_arcs.len(),
                    })?;
                cols.push(ColumnVector::wrap_dictionary_arc(
                    parent_rows.clone(),
                    Arc::clone(c),
                ));
            }
            cols
        };
        columns.push(out_col);
        let outlier_mask = self.cur.outlier_mask.as_ref().and_then(|bm| {
            let c = bm.compact_by_sel(&parent_rows);
            (c.count_valid() > 0).then_some(c)
        });
        let outlier_rows = self
            .cur
            .outlier_rows
            .as_ref()
            .and_then(|rows| rows.compact_by_sel(&parent_rows));
        let sub_seq = self.cur.next_sub_seq;
        self.cur.next_sub_seq = self.cur.next_sub_seq.saturating_add(1);
        Ok(Some(VectorBatch {
            columns,
            sel: None,
            raw_len: out_len,
            batch_seq: self.cur.source_seq,
            batch_sub_seq: sub_seq,
            outlier_mask,
            outlier_rows,
        }))
    }

    /// Emits the next output [`VectorBatch`] capped at [`BATCH_SIZE`] rows using `reservation`.
    pub fn get_output_with_reservation(
        &mut self,
        budget: Option<&mut MemoryReservation>,
    ) -> Result<Option<VectorBatch<'src>>, EngineError> {
        self.get_output_with_cancel(budget, None)
    }

    /// Emits the next output [`VectorBatch`] without a [`MemoryReservation`].
    pub fn get_output(&mut self) -> Result<Option<VectorBatch<'src>>, EngineError> {
        self.get_output_with_cancel(None, None)
    }

    /// Compacts the internal [`VmStore`] between completed input batches, retaining only constants.
    pub fn compact_idle_store(&mut self) {
        if self.cur_row < self.cur_inputs.len() {
            return;
        }
        self.cur = CurBatch::default();
        self.cur_inputs.clear();
        (self.cur_row, self.suspended_mid_row) = (0, false);
        self.state.clear_all();
        if self.store.scratch_bytes() > 0
            || !self.store.arena.is_empty()
            || self.store.buffers.len() > 1
        {
            self.store.compact_if_needed_with_visitor(true, |visit| {
                self.consts.iter_mut().for_each(&mut *visit);
            });
        }
    }

    /// Detaches chunk-borrowed strings and attached tapes across all live roots and rebinds to
    /// `next_chunk`.
    #[must_use]
    pub fn detach_and_rebind<'next>(mut self, next_chunk: &'next [u8]) -> VectorVmOperator<'next> {
        let has_pending = self.cur_row < self.cur_inputs.len();
        let store = self
            .store
            .detach_and_rebind_with_visitor(next_chunk, |visit| {
                self.state.visit_gc_roots(&mut *visit);
                self.consts.iter_mut().for_each(&mut *visit);
                if has_pending {
                    self.cur_inputs[self.cur_row..]
                        .iter_mut()
                        .for_each(&mut *visit);
                }
            });
        if !has_pending {
            self.cur_inputs.clear();
        }
        let cur = if has_pending {
            CurBatch {
                col_arcs: self
                    .cur
                    .col_arcs
                    .into_iter()
                    .map(|c| Arc::new(Arc::unwrap_or_clone(c).into_owned()))
                    .collect(),
                sel: self.cur.sel,
                source_seq: self.cur.source_seq,
                next_sub_seq: self.cur.next_sub_seq,
                outlier_mask: self.cur.outlier_mask,
                outlier_rows: self.cur.outlier_rows.map(|r| {
                    r.into_owned_with_budget(None)
                        .expect("untracked outlier detach")
                }),
            }
        } else {
            (self.cur_row, self.suspended_mid_row) = (0, false);
            CurBatch::default()
        };
        VectorVmOperator {
            code: self.code,
            consts: self.consts,
            key_consts: self.key_consts,
            dialect: self.dialect,
            output_type: self.output_type,
            emitted_output_type: self.emitted_output_type,
            passthrough_cols: self.passthrough_cols,
            output_budget: self.output_budget,
            store,
            state: self.state,
            max_steps: self.max_steps,
            cur,
            cur_inputs: self.cur_inputs,
            cur_row: self.cur_row,
            suspended_mid_row: self.suspended_mid_row,
            total_emitted: self.total_emitted,
            mid_row_suspensions: self.mid_row_suspensions,
        }
    }
}

fn collect_tree_keys(
    tape: &TreeTape<'_>,
    idx: usize,
    mb: &mut VariantMetadataBuilder,
    depth: usize,
) -> Result<(), EngineError> {
    if depth >= MAX_VARIANT_DEPTH {
        return Err(EngineError::InvalidPlan(
            "variant nesting depth limit exceeded",
        ));
    }
    let nodes = tape.nodes();
    let Some(&node) = nodes.get(idx) else {
        return Ok(());
    };
    let (end, mut cur, mut tmp) = (
        idx.saturating_add(node.n() as usize).min(nodes.len()),
        idx + 1,
        Vec::new(),
    );
    match node.kind() {
        Some(NodeKind::Array) => {
            while cur < end {
                collect_tree_keys(tape, cur, mb, depth + 1)?;
                cur = store::tape_next_sibling(nodes, cur);
            }
        }
        Some(NodeKind::Object) => {
            while cur + 1 < end {
                let _ = mb.intern(store::tape_key_bytes(tape, nodes[cur], &mut tmp));
                collect_tree_keys(tape, cur + 1, mb, depth + 1)?;
                cur = store::tape_next_sibling(nodes, cur + 1);
            }
        }
        _ => {}
    }
    Ok(())
}

fn encode_tree_node_variant(
    tape: &TreeTape<'_>,
    idx: usize,
    store: &VmStore<'_>,
    meta: Option<&VariantMetadata<'_>>,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), EngineError> {
    if depth >= MAX_VARIANT_DEPTH {
        return Err(EngineError::InvalidPlan(
            "variant nesting depth limit exceeded",
        ));
    }
    let nodes = tape.nodes();
    let Some(&node) = nodes.get(idx) else {
        variant_enc::encode_null(out);
        return Ok(());
    };
    if let Some(h) = store::decode_tree_scalar_inline(tape, node) {
        return encode_handle_variant(h, store, meta, out, depth);
    }
    let (end, mut cur, mut tmp) = (
        idx.saturating_add(node.n() as usize).min(nodes.len()),
        idx + 1,
        Vec::new(),
    );
    match node.kind() {
        Some(NodeKind::Array) => {
            let mut enc = Vec::new();
            while cur < end {
                let mut buf = Vec::new();
                encode_tree_node_variant(tape, cur, store, meta, &mut buf, depth + 1)?;
                enc.push(buf);
                cur = store::tape_next_sibling(nodes, cur);
            }
            let refs: Vec<&[u8]> = enc.iter().map(Vec::as_slice).collect();
            variant_enc::encode_array(out, &refs);
        }
        Some(NodeKind::Object) => {
            let mut fields = Vec::new();
            while cur + 1 < end {
                let fid = meta
                    .and_then(|m| m.find_key(store::tape_key_bytes(tape, nodes[cur], &mut tmp)))
                    .unwrap_or(0);
                let mut vbuf = Vec::new();
                encode_tree_node_variant(tape, cur + 1, store, meta, &mut vbuf, depth + 1)?;
                fields.push((fid, vbuf));
                cur = store::tape_next_sibling(nodes, cur + 1);
            }
            fields.sort_unstable_by_key(|&(id, _)| id);
            let refs: Vec<(u32, &[u8])> =
                fields.iter().map(|(id, v)| (*id, v.as_slice())).collect();
            variant_enc::encode_object(out, &refs);
        }
        Some(NodeKind::Number) => {
            let s = core::str::from_utf8(tape.raw_bytes(node).unwrap_or(&[])).unwrap_or("0");
            if let Ok(iv) = s.parse::<i128>() {
                variant_enc::encode_decimal16(out, iv, 0);
            } else {
                variant_enc::encode_f64(out, s.parse::<f64>().unwrap_or(0.0));
            }
        }
        Some(NodeKind::Bytes) => {
            variant_enc::encode_binary(out, tape.raw_bytes(node).unwrap_or(&[]))
        }
        _ => variant_enc::encode_str(out, store::tape_key_bytes(tape, node, &mut tmp)),
    }
    Ok(())
}

pub(super) fn collect_object_keys(
    h: ValueHandle,
    store: &VmStore<'_>,
    mb: &mut VariantMetadataBuilder,
    depth: usize,
) -> Result<(), EngineError> {
    if depth >= MAX_VARIANT_DEPTH {
        return Err(EngineError::InvalidPlan(
            "variant nesting depth limit exceeded",
        ));
    }
    if let Some((tid, nidx)) = h.as_tree_node() {
        let tape = store.tape(tid).ok_or(EngineError::InvalidPlan(
            "unwired TreeNode handle cannot be encoded as Variant",
        ))?;
        collect_tree_keys(tape, nidx as usize, mb, depth)?;
    } else if h.tag() == ValueTag::VariantRef {
        if let Some((m, _)) = decode_variant_framed(store.str_bytes(&h))
            && m != VARIANT_EMPTY_METADATA
            && let Some(pm) = VariantMetadata::parse(m)
        {
            (0..pm.len() as u32)
                .filter_map(|i| pm.get_key(i))
                .for_each(|k| {
                    let _ = mb.intern(k);
                });
        }
    } else if let Some(slot) = h.arena_slot().and_then(|s| store.arena.slot(s)) {
        match &slot.kind {
            ArenaSlotKind::Array(es) => {
                for &e in es {
                    collect_object_keys(e, store, mb, depth + 1)?;
                }
            }
            ArenaSlotKind::Object(o) => {
                for &(k, v) in &o.entries {
                    let _ = mb.intern(store.str_bytes(&k));
                    collect_object_keys(v, store, mb, depth + 1)?;
                }
            }
            ArenaSlotKind::Decimal128 { .. } | ArenaSlotKind::BigInt(_) => {}
        }
    }
    Ok(())
}

fn encode_variant_ref_with_meta(
    vref: crate::model::columnar::VariantRef<'_>,
    meta: &VariantMetadata<'_>,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), EngineError> {
    use crate::model::columnar::VariantRef;
    if depth >= MAX_VARIANT_DEPTH {
        return Err(EngineError::InvalidPlan(
            "variant nesting depth limit exceeded",
        ));
    }
    match vref {
        VariantRef::Null => variant_enc::encode_null(out),
        VariantRef::Bool(b) => variant_enc::encode_bool(out, b),
        VariantRef::Int8(v) => variant_enc::encode_i64(out, i64::from(v)),
        VariantRef::Int16(v) => variant_enc::encode_i64(out, i64::from(v)),
        VariantRef::Int32(v) => variant_enc::encode_i64(out, i64::from(v)),
        VariantRef::Int64(v) => variant_enc::encode_i64(out, v),
        VariantRef::Float64(v) => variant_enc::encode_f64(out, v),
        VariantRef::Decimal4 { value, scale } => {
            variant_enc::encode_decimal(out, i128::from(value), 9, scale)
        }
        VariantRef::Decimal8 { value, scale } => {
            variant_enc::encode_decimal(out, i128::from(value), 18, scale)
        }
        VariantRef::Decimal16 { value, scale } => variant_enc::encode_decimal16(out, value, scale),
        VariantRef::Date32(d) => variant_enc::encode_date32(out, d),
        VariantRef::Timestamp64 { ticks, tz_id, unit } => {
            if !variant_enc::encode_timestamp64(out, ticks, tz_id, unit) {
                return Err(EngineError::Overflow);
            }
        }
        VariantRef::Str(s) => variant_enc::encode_str(out, s),
        VariantRef::Binary(b) => variant_enc::encode_binary(out, b),
        VariantRef::Array(arr) => {
            let mut enc = Vec::with_capacity(arr.len());
            for i in 0..arr.len() {
                let mut buf = Vec::new();
                encode_variant_ref_with_meta(
                    arr.get(i).unwrap_or(VariantRef::Null),
                    meta,
                    &mut buf,
                    depth + 1,
                )?;
                enc.push(buf);
            }
            let refs: Vec<&[u8]> = enc.iter().map(Vec::as_slice).collect();
            variant_enc::encode_array(out, &refs);
        }
        VariantRef::Object(obj) => {
            let mut fields = Vec::with_capacity(obj.len());
            for i in 0..obj.len() {
                if let Some((k, v)) = obj.get_at(i) {
                    let fid = meta.find_key(k).unwrap_or(0);
                    let mut vbuf = Vec::new();
                    encode_variant_ref_with_meta(v, meta, &mut vbuf, depth + 1)?;
                    fields.push((fid, vbuf));
                }
            }
            fields.sort_unstable_by_key(|&(id, _)| id);
            let refs: Vec<(u32, &[u8])> =
                fields.iter().map(|(id, v)| (*id, v.as_slice())).collect();
            variant_enc::encode_object(out, &refs);
        }
    }
    Ok(())
}

pub(super) fn encode_handle_variant(
    h: ValueHandle,
    store: &VmStore<'_>,
    meta: Option<&VariantMetadata<'_>>,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), EngineError> {
    if depth >= MAX_VARIANT_DEPTH {
        return Err(EngineError::InvalidPlan(
            "variant nesting depth limit exceeded",
        ));
    }
    match h.tag() {
        ValueTag::Null | ValueTag::Absent => variant_enc::encode_null(out),
        ValueTag::TreeNode => {
            let (tid, nidx) = h.as_tree_node().unwrap();
            let tape = store.tape(tid).ok_or(EngineError::InvalidPlan(
                "unwired TreeNode handle cannot be encoded as Variant",
            ))?;
            encode_tree_node_variant(tape, nidx as usize, store, meta, out, depth)?;
        }
        ValueTag::Bool => variant_enc::encode_bool(out, h.as_bool().unwrap_or(false)),
        ValueTag::Int => variant_enc::encode_i64(out, h.as_i64().unwrap_or(0)),
        ValueTag::UInt => {
            let v = h.as_u64().unwrap_or(0);
            if let Ok(iv) = i64::try_from(v) {
                variant_enc::encode_i64(out, iv);
            } else {
                variant_enc::encode_decimal16(out, i128::from(v), 0);
            }
        }
        ValueTag::Float => variant_enc::encode_f64(out, h.as_f64().unwrap_or(0.0)),
        ValueTag::Date32 => variant_enc::encode_date32(out, h.as_date32().unwrap_or(0)),
        ValueTag::Timestamp64 => {
            let (t, tz, u) = h.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
            if !variant_enc::encode_timestamp64(out, t, tz, u) {
                return Err(EngineError::Overflow);
            }
        }
        ValueTag::Decimal64 => {
            let (v, p, s) = h.as_decimal64().unwrap_or((0, 18, 0));
            variant_enc::encode_decimal(out, i128::from(v), p, s);
        }
        ValueTag::StrInline | ValueTag::StrSpan => {
            variant_enc::encode_str(out, store.str_bytes(&h))
        }
        ValueTag::BytesInline | ValueTag::BytesSpan => {
            variant_enc::encode_binary(out, store.str_bytes(&h))
        }
        ValueTag::VariantRef => match decode_variant_framed(store.str_bytes(&h)) {
            Some((sm, raw)) if !raw.is_empty() => {
                if sm != VARIANT_EMPTY_METADATA
                    && let Some(dm) = meta
                    && let Some(vref) = crate::model::columnar::VariantRef::decode(sm, raw)
                {
                    encode_variant_ref_with_meta(vref, dm, out, depth)?;
                } else {
                    out.extend_from_slice(raw);
                }
            }
            _ => variant_enc::encode_null(out),
        },
        _ => match h
            .arena_slot()
            .and_then(|s| store.arena.slot(s))
            .map(|s| &s.kind)
        {
            Some(&ArenaSlotKind::Decimal128 {
                value,
                precision,
                scale,
            }) => variant_enc::encode_decimal(out, value, precision, scale),
            Some(ArenaSlotKind::BigInt(bi)) => {
                variant_enc::encode_decimal16(out, bi.to_i128().ok_or(EngineError::Overflow)?, 0)
            }
            Some(ArenaSlotKind::Array(elems)) => {
                let enc: Vec<Vec<u8>> = elems
                    .iter()
                    .map(|&e| {
                        let mut buf = Vec::new();
                        encode_handle_variant(e, store, meta, &mut buf, depth + 1).map(|()| buf)
                    })
                    .collect::<Result<_, _>>()?;
                let refs: Vec<&[u8]> = enc.iter().map(Vec::as_slice).collect();
                variant_enc::encode_array(out, &refs);
            }
            Some(ArenaSlotKind::Object(obj)) => {
                let mut fields: Vec<(u32, Vec<u8>)> = obj
                    .entries
                    .iter()
                    .map(|&(k, v)| {
                        let fid = meta
                            .and_then(|m| m.find_key(store.str_bytes(&k)))
                            .unwrap_or(0);
                        let mut vbuf = Vec::new();
                        encode_handle_variant(v, store, meta, &mut vbuf, depth + 1)
                            .map(|()| (fid, vbuf))
                    })
                    .collect::<Result<_, _>>()?;
                fields.sort_unstable_by_key(|&(id, _)| id);
                let refs: Vec<(u32, &[u8])> =
                    fields.iter().map(|(id, v)| (*id, v.as_slice())).collect();
                variant_enc::encode_object(out, &refs);
            }
            None => variant_enc::encode_null(out),
        },
    }
    Ok(())
}

fn materialize_zero_copy_views<'src>(
    vals: &[ValueHandle],
    store: &mut VmStore<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
    bin: bool,
) -> Result<(Vec<StringView>, BufferBackingList<'src>), EngineError> {
    store.flush_active_scratch_with_budget(budget)?;
    let (wi, ws) = if bin {
        (ValueTag::BytesInline, ValueTag::BytesSpan)
    } else {
        (ValueTag::StrInline, ValueTag::StrSpan)
    };
    let mut map = vec![None; store.buffers.len()];
    let mut out_bufs = BufferBackingList::Empty;
    let views = vals
        .iter()
        .map(|&h| {
            if h.tag() == wi {
                StringView::new_inline(h.inline_bytes().unwrap_or(&[]))
            } else if h.tag() == ws
                && let Some((sb, off, len)) = h.as_span()
            {
                let sl = store.get_span(sb, off, len).unwrap_or(&[]);
                StringView::try_new_inline(sl).unwrap_or_else(|| {
                    let db = *map[sb as usize]
                        .get_or_insert_with(|| out_bufs.push(store.buffers[sb as usize].clone()));
                    StringView::new_outline(sl, db, off)
                })
            } else {
                StringView::EMPTY
            }
        })
        .collect();
    Ok((views, out_bufs))
}

fn track_uniform<T: Copy + Eq>(slot: &mut Option<T>, uni: &mut bool, v: T) {
    if *slot.get_or_insert(v) != v {
        *uni = false;
    }
}

fn materialize_vm_output<'src>(
    vals: &mut [ValueHandle],
    store: &mut VmStore<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
    expected_type: Option<&LogicalType>,
) -> Result<ColumnVector<'src>, EngineError> {
    for h in vals.iter_mut() {
        if let Some((tid, _)) = h.as_tree_node() {
            if store.tape(tid).is_none() {
                return Err(EngineError::InvalidPlan(
                    "unwired TreeNode handle cannot be encoded as Variant",
                ));
            }
            *h = store.unbox_tree_scalar(*h);
        }
    }
    let n = vals.len();
    let (mut val_bm, mut abs_bm) = (None, None);
    let (mut mask, mut ts_meta, mut ts_uni, mut dec_meta, mut dec_uni) =
        (0u16, None, true, None, true);
    for (i, &h) in vals.iter().enumerate() {
        match h.tag() {
            ValueTag::Null => val_bm
                .get_or_insert_with(|| ValidityBitmap::all_valid(n))
                .set_null(i),
            ValueTag::Absent => {
                val_bm
                    .get_or_insert_with(|| ValidityBitmap::all_valid(n))
                    .set_null(i);
                abs_bm
                    .get_or_insert_with(|| Box::new(ValidityBitmap::all_null(n)))
                    .set_valid(i);
            }
            ValueTag::Int => mask |= 1 << 0,
            ValueTag::Float => mask |= 1 << 1,
            ValueTag::Bool => mask |= 1 << 2,
            ValueTag::StrInline | ValueTag::StrSpan => mask |= 1 << 3,
            ValueTag::BytesInline | ValueTag::BytesSpan => mask |= 1 << 4,
            ValueTag::Date32 => mask |= 1 << 5,
            ValueTag::Timestamp64 => {
                mask |= 1 << 6;
                if let Some((_, tz, u)) = h.as_timestamp64() {
                    track_uniform(&mut ts_meta, &mut ts_uni, (tz, u));
                }
            }
            ValueTag::Decimal64 => {
                mask |= 1 << 7;
                if let Some((_, p, s)) = h.as_decimal64() {
                    track_uniform(&mut dec_meta, &mut dec_uni, (p, s));
                }
            }
            ValueTag::ArenaDecimal128 => {
                mask |= 1 << 8;
                if let Some(&ArenaSlotKind::Decimal128 {
                    precision, scale, ..
                }) = h
                    .arena_slot()
                    .and_then(|s| store.arena.slot(s))
                    .map(|s| &s.kind)
                {
                    track_uniform(&mut dec_meta, &mut dec_uni, (precision, scale));
                }
            }
            ValueTag::UInt => mask |= 1 << 9,
            _ => mask |= 1 << 10,
        }
    }

    macro_rules! flat {
        ($var:ident, $f:expr) => {
            ColumnData::$var(vals.iter().map($f).collect())
        };
    }

    let force_variant = matches!(expected_type, Some(LogicalType::Variant));
    if !force_variant && let Some(pinned) = expected_type {
        if mask == 0 {
            let data = match pinned {
                LogicalType::Int64 | LogicalType::Timestamp64 { .. } => {
                    ColumnData::FlatI64(vec![0; n])
                }
                LogicalType::Int32 | LogicalType::Date32 => ColumnData::FlatI32(vec![0; n]),
                LogicalType::UInt64 => ColumnData::FlatU64(vec![0; n]),
                LogicalType::Float64 => ColumnData::FlatF64(vec![0.0; n]),
                LogicalType::Bool => ColumnData::FlatBool(vec![0; n]),
                LogicalType::Utf8 | LogicalType::Binary => ColumnData::StringView {
                    views: vec![StringView::EMPTY; n],
                    buffers: BufferBackingList::Empty,
                },
                LogicalType::Decimal { precision, .. } if *precision <= 9 => {
                    ColumnData::FlatI32(vec![0; n])
                }
                LogicalType::Decimal { precision, .. } if *precision <= 18 => {
                    ColumnData::FlatI64(vec![0; n])
                }
                LogicalType::Decimal { .. } => ColumnData::FlatI128(vec![0; n]),
                _ => {
                    return Err(EngineError::TypeMismatch(
                        "VM output schema mismatch; pin JqProgram::output_type to LogicalType::Variant",
                    ));
                }
            };
            return Ok(ColumnVector::with_validity_and_absent(
                pinned.clone(),
                data,
                val_bm,
                abs_bm,
            ));
        }
        if *pinned == LogicalType::Float64 && (mask & !(1 | 2 | 512)) == 0 {
            let data = flat!(FlatF64, |h| {
                h.as_f64()
                    .or_else(|| h.as_i64().map(|v| v as f64))
                    .or_else(|| h.as_u64().map(|v| v as f64))
                    .unwrap_or(0.0)
            });
            return Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Float64,
                data,
                val_bm,
                abs_bm,
            ));
        }
    }

    let (ty, data) = match if force_variant { u16::MAX } else { mask } {
        0 => (
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: n,
            },
        ),
        1 => (
            LogicalType::Int64,
            flat!(FlatI64, |h| h.as_i64().unwrap_or(0)),
        ),
        2 => (
            LogicalType::Float64,
            flat!(FlatF64, |h| h.as_f64().unwrap_or(0.0)),
        ),
        4 => (
            LogicalType::Bool,
            flat!(FlatBool, |h| u8::from(h.as_bool().unwrap_or(false))),
        ),
        8 | 16 => {
            let (views, buffers) = materialize_zero_copy_views(vals, store, budget, mask == 16)?;
            (
                if mask == 16 {
                    LogicalType::Binary
                } else {
                    LogicalType::Utf8
                },
                ColumnData::StringView { views, buffers },
            )
        }
        32 => (
            LogicalType::Date32,
            flat!(FlatI32, |h| h.as_date32().unwrap_or(0)),
        ),
        64 if ts_uni => {
            let (tz_id, unit) = ts_meta.unwrap_or((0, TimeUnit::Microsecond));
            (
                LogicalType::Timestamp64 { unit, tz_id },
                flat!(FlatI64, |h| h.as_timestamp64().map_or(0, |(t, _, _)| t)),
            )
        }
        128 if dec_uni => {
            let (precision, scale) = dec_meta.unwrap_or((18, 0));
            if precision <= 9
                && let Some(i32s) = vals
                    .iter()
                    .map(|h| {
                        h.as_decimal64()
                            .map_or(Some(0), |(v, _, _)| i32::try_from(v).ok())
                    })
                    .collect::<Option<Vec<i32>>>()
            {
                (
                    LogicalType::Decimal { precision, scale },
                    ColumnData::FlatI32(i32s),
                )
            } else {
                (
                    LogicalType::Decimal {
                        precision: if precision <= 9 { 18 } else { precision },
                        scale,
                    },
                    flat!(FlatI64, |h| h.as_decimal64().map_or(0, |(v, _, _)| v)),
                )
            }
        }
        256 if dec_uni => {
            let (precision, scale) = dec_meta.unwrap_or((38, 0));
            (
                LogicalType::Decimal { precision, scale },
                flat!(FlatI128, |h| match h
                    .arena_slot()
                    .and_then(|s| store.arena.slot(s))
                    .map(|s| &s.kind)
                {
                    Some(&ArenaSlotKind::Decimal128 { value, .. }) => value,
                    _ => 0,
                }),
            )
        }
        512 => (
            LogicalType::UInt64,
            flat!(FlatU64, |h| h.as_u64().unwrap_or(0)),
        ),
        _ => {
            let mut mb = VariantMetadataBuilder::new();
            for &h in vals.iter() {
                collect_object_keys(h, store, &mut mb, 0)?;
            }
            let (metadata, _) = mb.finish();
            let pm = VariantMetadata::parse(&metadata);
            let (mut vc, mut pack, mut enc) = (
                VariantColumn::with_capacity(n),
                Vec::new(),
                Vec::with_capacity(32),
            );
            for (i, &h) in vals.iter().enumerate() {
                if matches!(h.tag(), ValueTag::Null | ValueTag::Absent) {
                    vc.metadata.push_row_meta(i, &VARIANT_EMPTY_METADATA);
                    vc.values.push(VariantColumn::null_view());
                    continue;
                }
                if h.tag() == ValueTag::VariantRef
                    && let Some((sm, raw)) = decode_variant_framed(store.str_bytes(&h))
                    && !raw.is_empty()
                {
                    vc.metadata.push_row_meta(i, sm);
                    vc.values.push(
                        pack_variant_view(raw, &mut pack, &mut vc.buffers, budget)
                            .ok_or(EngineError::OutOfMemory)?,
                    );
                    continue;
                }
                enc.clear();
                encode_handle_variant(h, store, pm.as_ref(), &mut enc, 0)?;
                vc.metadata.push_row_meta(i, &metadata);
                vc.values.push(
                    pack_variant_view(&enc, &mut pack, &mut vc.buffers, budget)
                        .ok_or(EngineError::OutOfMemory)?,
                );
            }
            if !pack.is_empty() {
                let _ = vc.buffers.push(
                    BufferBacking::from_vec_with_budget(pack, budget)
                        .ok_or(EngineError::OutOfMemory)?,
                );
            }
            (LogicalType::Variant, ColumnData::Variant(Box::new(vc)))
        }
    };
    if let Some(pinned) = expected_type
        && ty != *pinned
    {
        return Err(EngineError::TypeMismatch(
            "VM output schema mismatch; pin JqProgram::output_type to LogicalType::Variant",
        ));
    }
    Ok(ColumnVector::with_validity_and_absent(
        ty, data, val_bm, abs_bm,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Op;

    #[test]
    fn miri_vm_mid_row_suspension_and_dict_passthrough() {
        let n: usize = if cfg!(miri) { 2_200 } else { 5_000 };
        let prog = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Iter, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![],
            vec![],
            EvalDialect::Jq2vl,
        );
        let mut store = VmStore::new(b"");
        let arr = store.alloc_array((0..n as i64).map(ValueHandle::from_i64).collect());
        let mut vm = VectorVmOperator::from_program(&prog, store);
        let batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![99]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        vm.push_input(batch, vec![arr]);
        let mut total = 0;
        while let Some(out) = vm.get_output().unwrap() {
            assert!(
                out.raw_len <= BATCH_SIZE
                    && matches!(out.columns[0].data, ColumnData::Dictionary { .. })
            );
            total += out.raw_len;
        }
        assert!(total == n && vm.mid_row_suspensions >= 1);
    }

    #[test]
    fn vm_variant_unboxing_container_cmp_bigint_overflow_setfield_and_outliers() {
        let mut store = VmStore::new(b"");

        let mut raw_null = Vec::new();
        variant_enc::encode_null(&mut raw_null);
        let mut framed_null = (VARIANT_EMPTY_METADATA.len() as u32).to_le_bytes().to_vec();
        framed_null.extend_from_slice(&VARIANT_EMPTY_METADATA);
        framed_null.extend_from_slice(&raw_null);
        assert_eq!(
            store.from_scalar(&ScalarValue::Variant(framed_null)),
            ValueHandle::NULL
        );

        let mut raw_false = Vec::new();
        variant_enc::encode_bool(&mut raw_false, false);
        let mut framed_false = (VARIANT_EMPTY_METADATA.len() as u32).to_le_bytes().to_vec();
        framed_false.extend_from_slice(&VARIANT_EMPTY_METADATA);
        framed_false.extend_from_slice(&raw_false);
        assert_eq!(
            store.from_scalar(&ScalarValue::Variant(framed_false)),
            ValueHandle::from_bool(false)
        );

        let add_prog = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::Add, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![ScalarValue::Int64(1)],
            vec![],
            EvalDialect::Jq2vl,
        );
        let mut vm_add = VectorVmOperator::from_program(&add_prog, VmStore::new(b""));
        let b_add = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![i64::MAX]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        vm_add.push_input(b_add, vec![ValueHandle::from_i64(i64::MAX)]);
        let out_add = vm_add.get_output().unwrap().unwrap();
        let ColumnData::Variant(vc) = &out_add.columns[1].data else {
            panic!("expected Variant Decimal16 for i64::MAX + 1")
        };
        assert!(matches!(
            vc.value_ref(0),
            Some(crate::model::columnar::VariantRef::Decimal16 { value, scale: 0 }) if value == i128::from(i64::MAX) + 1
        ));

        let set_prog = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::SetField, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![ScalarValue::Int64(7)],
            vec!["a".into()],
            EvalDialect::Jq2vl,
        );
        let mut st_set = VmStore::new(b"");
        let mut mb = VariantMetadataBuilder::with_seed(3);
        let kb = mb.intern(b"b");
        let (meta_b, rm_b) = mb.finish();
        let mut v_b = Vec::new();
        variant_enc::encode_i64(&mut v_b, 99);
        let mut obj_b = Vec::new();
        variant_enc::encode_object(&mut obj_b, &[(rm_b[kb as usize], &v_b)]);
        let mut framed_obj = (meta_b.len() as u32).to_le_bytes().to_vec();
        framed_obj.extend_from_slice(&meta_b);
        framed_obj.extend_from_slice(&obj_b);
        let h_obj = st_set.from_scalar(&ScalarValue::Variant(framed_obj));

        let mut vm_set = VectorVmOperator::from_program(&set_prog, st_set);
        let mut b_set = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![10, 20]),
            )],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        b_set.mark_outlier(1);
        b_set.outlier_rows = Some(OutlierRows {
            entries: vec![(1, StringView::new_outline(b"raw_outlier_row", 0, 0))],
            buffers: BufferBackingList::One(BufferBacking::from_vec(b"raw_outlier_row".to_vec())),
        });
        vm_set.push_input(b_set, vec![ValueHandle::NULL, h_obj]);
        let out_set = vm_set.get_output().unwrap().unwrap();
        assert!(out_set.is_outlier(1));
        assert_eq!(out_set.outlier_rows.as_ref().unwrap().len(), 1);
        let ColumnData::Variant(vc_set) = &out_set.columns[1].data else {
            panic!("expected Variant objects")
        };
        let Some(crate::model::columnar::VariantRef::Object(o0)) = vc_set.value_ref(0) else {
            panic!("null | .a = 7 must produce object")
        };
        assert!(matches!(
            o0.get(b"a"),
            Some(
                crate::model::columnar::VariantRef::Int8(7)
                    | crate::model::columnar::VariantRef::Int64(7)
            )
        ));
        let Some(crate::model::columnar::VariantRef::Object(o1)) = vc_set.value_ref(1) else {
            panic!("variant object | .a = 7 must produce object")
        };
        assert!(matches!(
            o1.get(b"a"),
            Some(
                crate::model::columnar::VariantRef::Int8(7)
                    | crate::model::columnar::VariantRef::Int64(7)
            )
        ));
        assert!(matches!(
            o1.get(b"b"),
            Some(
                crate::model::columnar::VariantRef::Int8(99)
                    | crate::model::columnar::VariantRef::Int64(99)
            )
        ));

        let mut st_gt = VmStore::new(b"");
        let a1 = st_gt.alloc_array(vec![ValueHandle::from_i64(1), ValueHandle::from_i64(2)]);
        let a2 = st_gt.alloc_array(vec![ValueHandle::from_i64(1), ValueHandle::from_i64(3)]);
        let mut vm_state = VmState::new();
        vm_state.reset_for_row();
        vm_state.push_val(a2).unwrap();
        vm_state.push_val(a1).unwrap();
        let mut consts = vec![ValueHandle::from_i64(0)];
        let code_gt = [Instr::new(Op::Gt, 0), Instr::new(Op::Ret, 0)];
        let mut row_in = ValueHandle::NULL;
        let step = exec::run_vm_with_budget(
            &mut st_gt,
            &code_gt,
            &mut consts,
            &[],
            &mut vm_state,
            EvalDialect::Jq2vl,
            DEFAULT_MAX_STEPS,
            0,
            false,
            &mut row_in,
            None,
            None,
            &mut [],
            &mut [],
        )
        .unwrap();
        assert_eq!(step, StepResult::Yield(ValueHandle::from_bool(true)));

        let b_tree = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let tree_code = JqProgram::new(
            vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
            vec![],
            vec![],
            EvalDialect::Jq2vl,
        );
        let mut vm_tree = VectorVmOperator::from_program(&tree_code, VmStore::new(b""));
        vm_tree.push_input(b_tree, vec![ValueHandle::from_tree_node(0, 0)]);
        assert!(matches!(
            vm_tree.get_output(),
            Err(EngineError::InvalidPlan(_))
        ));

        // Decimal(12, 2) output preserves pinned precision 12 rather than widening to 18.
        let dec12 = LogicalType::Decimal {
            precision: 12,
            scale: 2,
        };
        let b_dec = VectorBatch {
            columns: vec![ColumnVector::new(
                dec12.clone(),
                ColumnData::FlatI64(vec![12345]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let id_prog = JqProgram::new(
            vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
            vec![],
            vec![],
            EvalDialect::Sql3vl,
        );
        let mut vm_dec = VectorVmOperator::from_program(&id_prog, VmStore::new(b""));
        let h_in = vm_dec.store.from_column_row(&b_dec.columns[0], 0);
        vm_dec.push_input(b_dec, vec![h_in]);
        let out_dec = vm_dec.get_output().unwrap().unwrap();
        assert_eq!(out_dec.columns[1].logical_type, dec12);
        assert_eq!(
            out_dec.columns[1].slice_row_scalar(0),
            ScalarValue::Int64(12345)
        );
    }
}
