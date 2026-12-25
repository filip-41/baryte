//! Resumable fork-stack `JqVm` (`no_std + alloc`, zero `unsafe`, Miri-verified).

mod exec;
mod store;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::engine::EngineError;
use crate::engine::budget::BudgetChunker;
use crate::ir::{EvalDialect, Instr, JqProgram};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, ColumnData, ColumnVector, DenseUnionData,
    LogicalType, PlanarState, ScalarValue, State4, StringView, UNION_TAG_BINARY_OVERFLOW,
    UNION_TAG_NON_VALUE, VectorBatch,
};
use crate::model::value::{ArenaSlotKind, ValueHandle, ValueTag};

pub use exec::{DEFAULT_MAX_STEPS, EvalCtx, ForkFrame, StepResult};
pub use store::VmStore;

const MAX_ENCODE_DEPTH: usize = 64;

/// Resumable `VectorBatch <-> JqVm` operator with mid-row [`BATCH_SIZE`] suspension, zero-copy
/// `Dictionary` pass-through, and [`BudgetChunker`] / [`BudgetAccount`] integration.
pub struct VectorVmOperator<'src> {
    code: Vec<Instr>,
    consts: Vec<ValueHandle>,
    key_consts: Vec<String>,
    dialect: EvalDialect,
    output_budget: Option<Arc<dyn BudgetAccount>>,
    /// Persistent VM store.
    pub store: VmStore<'src>,
    /// Contiguous value stack.
    pub stack: Vec<ValueHandle>,
    /// Backtrack fork stack.
    pub forks: Vec<ForkFrame>,
    /// Per-step bytecode execution limit (defaults to [`DEFAULT_MAX_STEPS`]).
    pub max_steps: u64,
    cur_batch: Option<VectorBatch<'src>>,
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
            output_budget: None,
            store,
            stack: Vec::with_capacity(64),
            forks: Vec::with_capacity(32),
            max_steps: DEFAULT_MAX_STEPS,
            cur_batch: None,
            cur_inputs: Vec::new(),
            cur_row: 0,
            suspended_mid_row: false,
            total_emitted: 0,
            mid_row_suspensions: 0,
        }
    }

    /// Attaches a [`BudgetAccount`] for tracking materialized output string allocations.
    #[inline]
    #[must_use]
    pub fn with_output_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        self.output_budget = Some(budget);
        self
    }

    /// Feeds one input [`VectorBatch`] together with its per-row [`ValueHandle`] inputs.
    ///
    /// # Panics
    /// Panics if `batch.raw_len() != row_inputs.len()`.
    pub fn push_input(&mut self, batch: VectorBatch<'src>, row_inputs: Vec<ValueHandle>) {
        assert_eq!(batch.raw_len(), row_inputs.len());
        self.cur_batch = Some(batch);
        self.cur_inputs = row_inputs;
        (self.cur_row, self.suspended_mid_row) = (0, false);
        self.stack.clear();
        self.forks.clear();
    }

    /// Emits the next output [`VectorBatch`] capped at [`BATCH_SIZE`] rows, enforcing `chunker`
    /// memory limits and rewriting all live roots on mid-batch compaction.
    pub fn get_output_with_budget(
        &mut self,
        chunker: Option<&mut BudgetChunker<'_>>,
    ) -> Result<Option<VectorBatch<'src>>, EngineError> {
        let n_in = self.cur_inputs.len();
        if self.cur_batch.is_none() || self.cur_row >= n_in {
            self.cur_batch = None;
            return Ok(None);
        }
        let mut yielded = Vec::with_capacity(BATCH_SIZE);
        let mut parent_rows = Vec::with_capacity(BATCH_SIZE);
        while self.cur_row < n_in && yielded.len() < BATCH_SIZE {
            let row_in = self.cur_inputs[self.cur_row];
            if !self.suspended_mid_row {
                self.stack.clear();
                self.forks.clear();
            }
            let mut ctx = EvalCtx {
                store: &mut self.store,
                code: &self.code,
                consts: &self.consts,
                key_consts: &self.key_consts,
                stack: &mut self.stack,
                forks: &mut self.forks,
                dialect: self.dialect,
                max_steps: self.max_steps,
            };
            match ctx.run_until_yield(0, self.suspended_mid_row, row_in)? {
                StepResult::Yield(v) => {
                    yielded.push(v);
                    parent_rows.push(self.cur_row as u32);
                    self.suspended_mid_row = true;
                    if yielded.len() == BATCH_SIZE {
                        self.mid_row_suspensions += u64::from(!self.forks.is_empty());
                        break;
                    }
                }
                StepResult::RowDone => {
                    self.cur_row += 1;
                    self.suspended_mid_row = false;
                }
            }
        }
        if let Some(ch) = chunker
            && self.store.sync_budget(ch).is_err()
        {
            let mut roots: [&mut [ValueHandle]; 4] = [
                &mut self.stack,
                &mut yielded,
                &mut self.cur_inputs[self.cur_row..],
                &mut self.consts,
            ];
            self.store
                .compact_if_needed(&mut roots, &mut self.forks, true);
            self.store.sync_budget(ch)?;
        }
        if yielded.is_empty() {
            if self.cur_row >= n_in {
                self.cur_batch = None;
            }
            return Ok(None);
        }
        let Some(batch_ref) = self.cur_batch.as_ref() else {
            return Ok(None);
        };
        let out_len = yielded.len();
        self.total_emitted += out_len as u64;
        let mut out_bufs = batch_ref.buffers.clone();
        let out_col = materialize_vm_output(
            &yielded,
            &self.store,
            &mut out_bufs,
            self.output_budget.as_ref(),
        )?;
        let mut columns: Vec<ColumnVector> = batch_ref
            .columns
            .iter()
            .map(|col| {
                ColumnVector::new(
                    LogicalType::Dict {
                        key_bits: 32,
                        value_type: Box::new(col.logical_type.clone()),
                    },
                    ColumnData::Dictionary {
                        keys: parent_rows.clone(),
                        values: Box::new(col.clone()),
                    },
                )
            })
            .collect();
        columns.push(out_col);
        Ok(Some(VectorBatch {
            columns,
            buffers: out_bufs,
            sel: None,
            raw_len: out_len,
            batch_seq: self.total_emitted,
            outlier_mask: None,
        }))
    }

    /// Emits the next output [`VectorBatch`] without a [`BudgetChunker`].
    pub fn get_output(&mut self) -> Result<Option<VectorBatch<'src>>, EngineError> {
        self.get_output_with_budget(None)
    }

    /// Detaches chunk-borrowed strings across `stack`, `forks`, and arena slots and rebinds.
    #[must_use]
    pub fn detach_and_rebind<'next>(self, next_chunk: &'next [u8]) -> VectorVmOperator<'next> {
        let (mut stack, mut forks) = (self.stack, self.forks);
        let store = self
            .store
            .detach_and_rebind(next_chunk, &mut stack, &mut forks);
        VectorVmOperator {
            code: self.code,
            consts: self.consts,
            key_consts: self.key_consts,
            dialect: self.dialect,
            output_budget: self.output_budget,
            store,
            stack,
            forks,
            max_steps: self.max_steps,
            cur_batch: None,
            cur_inputs: Vec::new(),
            cur_row: 0,
            suspended_mid_row: false,
            total_emitted: self.total_emitted,
            mid_row_suspensions: self.mid_row_suspensions,
        }
    }
}

/// Compact deterministic tagged binary encoding for container handles (`ArenaArr`/`ArenaObj`).
fn encode_handle_bytes(h: ValueHandle, store: &VmStore<'_>, out: &mut Vec<u8>, depth: usize) {
    if depth >= MAX_ENCODE_DEPTH {
        return out.push(ValueTag::Null as u8);
    }
    let tag = h.tag();
    out.push(tag as u8);
    match tag {
        ValueTag::Null | ValueTag::Absent => {}
        ValueTag::Bool => out.push(u8::from(h.as_bool().unwrap_or(false))),
        ValueTag::Int => out.extend_from_slice(&h.as_i64().unwrap_or(0).to_le_bytes()),
        ValueTag::Float => out.extend_from_slice(&h.as_f64().unwrap_or(0.0).to_le_bytes()),
        ValueTag::StrInline | ValueTag::StrSpan | ValueTag::BytesInline | ValueTag::BytesSpan => {
            let b = store.str_bytes(&h);
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        ValueTag::ArenaArr | ValueTag::ArenaObj => {
            match h
                .arena_slot()
                .and_then(|s| store.arena.slot(s))
                .map(|s| &s.kind)
            {
                Some(ArenaSlotKind::Array(es)) => {
                    out.extend_from_slice(&(es.len() as u32).to_le_bytes());
                    es.iter()
                        .for_each(|&e| encode_handle_bytes(e, store, out, depth + 1));
                }
                Some(ArenaSlotKind::Object(es)) => {
                    out.extend_from_slice(&(es.len() as u32).to_le_bytes());
                    for &(k, v) in es {
                        encode_handle_bytes(k, store, out, depth + 1);
                        encode_handle_bytes(v, store, out, depth + 1);
                    }
                }
                None => out.extend_from_slice(&0u32.to_le_bytes()),
            }
        }
    }
}

#[inline]
fn intern_str_view(bytes: &[u8], arena: &mut Vec<u8>, buf_idx: u32) -> StringView {
    StringView::try_new_inline(bytes).unwrap_or_else(|| {
        let off = arena.len() as u32;
        arena.extend_from_slice(bytes);
        StringView::new_outline(bytes, buf_idx, off)
    })
}

fn push_arena<'src>(
    arena: Vec<u8>,
    out_bufs: &mut Vec<BufferBacking<'src>>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<(), EngineError> {
    if !arena.is_empty() {
        let bk =
            BufferBacking::from_vec_with_budget(arena, budget).ok_or(EngineError::OutOfMemory)?;
        out_bufs.push(bk);
    }
    Ok(())
}

fn materialize_vm_output<'src>(
    vals: &[ValueHandle],
    store: &VmStore<'src>,
    out_bufs: &mut Vec<BufferBacking<'src>>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<ColumnVector, EngineError> {
    let (n, mut mask) = (vals.len(), 0u8);
    let states: Vec<State4> = vals
        .iter()
        .map(|h| match h.tag() {
            ValueTag::Absent => State4::Absent,
            ValueTag::Null => State4::Null,
            t => {
                mask |= match t {
                    ValueTag::Int => 1,
                    ValueTag::Float => 2,
                    ValueTag::Bool => 4,
                    ValueTag::StrInline | ValueTag::StrSpan => 8,
                    _ => 16,
                };
                State4::Valid
            }
        })
        .collect();
    let state = PlanarState::from_states(&states);
    let fast_data = match mask {
        0 => Some((
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: n,
            },
        )),
        1 => Some((
            LogicalType::Int64,
            ColumnData::FlatI64(vals.iter().map(|h| h.as_i64().unwrap_or(0)).collect()),
        )),
        2 => Some((
            LogicalType::Float64,
            ColumnData::FlatF64(vals.iter().map(|h| h.as_f64().unwrap_or(0.0)).collect()),
        )),
        4 => Some((
            LogicalType::Bool,
            ColumnData::FlatBool(
                vals.iter()
                    .map(|h| u8::from(h.as_bool().unwrap_or(false)))
                    .collect(),
            ),
        )),
        8 => {
            let (mut arena, buf_idx) = (Vec::new(), out_bufs.len() as u32);
            let views = vals
                .iter()
                .map(|h| match h.tag() {
                    ValueTag::StrInline | ValueTag::StrSpan => {
                        intern_str_view(store.str_bytes(h), &mut arena, buf_idx)
                    }
                    _ => StringView::EMPTY,
                })
                .collect();
            push_arena(arena, out_bufs, budget)?;
            Some((LogicalType::Utf8, ColumnData::StringView(views)))
        }
        _ => None,
    };
    if let Some((lt, data)) = fast_data {
        return Ok(ColumnVector::with_state(lt, data, state));
    }

    let (mut u, mut arena, mut enc_buf, buf_idx) = (
        DenseUnionData::with_capacity(n),
        Vec::new(),
        Vec::new(),
        out_bufs.len() as u32,
    );
    macro_rules! push_child {
        ($ty:expr, $var:ident, $val:expr) => {{
            let tag = u.ensure_child($ty).expect("<= 4 VM scalar union children");
            if let ColumnData::$var(dst) = &mut u.children[tag as usize].data {
                (
                    u.tags.push(tag),
                    u.offsets.push(dst.len() as u32),
                    dst.push($val),
                );
                u.children[tag as usize].sync_state_len();
            }
        }};
    }
    let push_ovf = |u: &mut DenseUnionData, b: &[u8]| {
        let off = u.push_overflow(b);
        u.tags.push(UNION_TAG_BINARY_OVERFLOW);
        u.offsets.push(off);
    };
    for &h in vals {
        match h.tag() {
            ValueTag::Null | ValueTag::Absent => {
                u.tags.push(UNION_TAG_NON_VALUE);
                u.offsets.push(0);
            }
            ValueTag::Int => push_child!(LogicalType::Int64, FlatI64, h.as_i64().unwrap_or(0)),
            ValueTag::Float => {
                push_child!(LogicalType::Float64, FlatF64, h.as_f64().unwrap_or(0.0))
            }
            ValueTag::Bool => push_child!(
                LogicalType::Bool,
                FlatBool,
                u8::from(h.as_bool().unwrap_or(false))
            ),
            ValueTag::StrInline | ValueTag::StrSpan => push_child!(
                LogicalType::Utf8,
                StringView,
                intern_str_view(store.str_bytes(&h), &mut arena, buf_idx)
            ),
            ValueTag::BytesInline | ValueTag::BytesSpan => push_ovf(&mut u, store.str_bytes(&h)),
            ValueTag::ArenaArr | ValueTag::ArenaObj => {
                enc_buf.clear();
                encode_handle_bytes(h, store, &mut enc_buf, 0);
                push_ovf(&mut u, &enc_buf);
            }
        }
    }
    push_arena(arena, out_bufs, budget)?;
    Ok(ColumnVector::with_state(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(u)),
        state,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Op;
    use alloc::vec;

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
            buffers: vec![],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            outlier_mask: None,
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
}
