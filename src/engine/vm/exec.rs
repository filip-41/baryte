//! Fork-stack execution loop ([`ForkFrame`], [`StepResult`]) with bounded steps/depth, O(1)
//! hash-indexed object lookups, and dialect-accurate `Add`/`Gt`/`Select`/`Iter`/`SetField`.

use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::engine::EngineError;
use crate::engine::budget::MemoryReservation;
use crate::engine::eval_ops::decimal_to_f64;
use crate::host::CancelToken;
use crate::ir::{ACC_STEP_BACKTRACK, ErrorMode, EvalDialect, Instr, NumMode, Op, on_backtrack};
use crate::model::columnar::{
    MAX_VARIANT_DEPTH, VariantMetadata, VariantRef, cmp_decimal_vs_f64, cmp_decimal128_exact,
    decode_variant_framed, timestamp_to_nanos,
};
use crate::model::{NodeKind, node_flags};

use super::store::{
    VmStore, decode_tree_scalar_inline, subslice_offset, tape_key_bytes, tape_next_sibling,
};
use super::value::{ARENA_FLAG_SHARED, ArenaSlotKind, BigIntVal, ValueHandle, ValueTag};

/// Default maximum bytecode steps executed per VM run.
pub const DEFAULT_MAX_STEPS: u64 = 10_000_000;
const MAX_STACK_DEPTH: usize = 4096;
const MAX_FORK_DEPTH: usize = 4096;
const MAX_PATH_DEPTH: usize = 4096;
const MAX_ACC_SLOTS: usize = 1024;
const MAX_LOCAL_SLOTS: usize = 1024;
const BUDGET_CHECK_ALLOC_INTERVAL: u32 = 256;
const CANCEL_POLL_INTERVAL_MASK: u64 = 255;
/// Sentinel indicating an empty SoA value-stack chain in [`VmState`].
pub const STACK_EMPTY: u32 = u32::MAX;

/// Fork-stack frame snapshotting the SoA arena-linked value stack and path-tape watermark in O(1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForkFrame {
    /// Instruction pointer to resume on backtrack.
    pub pc: usize,
    /// Dual-mode backtrack opcode (`on_backtrack(op)`).
    pub backtrack_opcode: u8,
    /// Saved [`VmState`] value-stack head index (`STACK_EMPTY` when empty).
    pub saved_sp: u32,
    pub(crate) saved_depth: u32,
    pub(crate) saved_arena_len: u32,
    pub(crate) saved_path_len: u32,
    pub(crate) saved_path_mark_top: u32,
    pub(crate) saved_path_marks_len: u32,
    /// Generator container or branch value preserved across backtracks.
    pub saved_val: ValueHandle,
    /// Next logical element index for [`Op::Iter`].
    pub next_idx: u32,
    pub(crate) iter_cursor: u32,
}

impl ForkFrame {
    /// Constructs a [`ForkFrame`] with default zeroed path/cursor snapshots.
    #[inline]
    #[must_use]
    pub const fn new(
        pc: usize,
        backtrack_opcode: u8,
        saved_sp: u32,
        saved_val: ValueHandle,
        next_idx: u32,
    ) -> Self {
        Self {
            pc,
            backtrack_opcode,
            saved_sp,
            saved_depth: 0,
            saved_arena_len: 0,
            saved_path_len: 0,
            saved_path_mark_top: STACK_EMPTY,
            saved_path_marks_len: 0,
            saved_val,
            next_idx,
            iter_cursor: 0,
        }
    }
}

/// Active call/lexical frame indexing into [`VmState::locals`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmFrame {
    /// Base slot offset in [`VmState::locals`].
    pub local_base: u32,
    /// Number of local slots allocated for this frame.
    pub local_len: u32,
    /// Return instruction pointer (`0` for the root frame).
    pub ret_pc: u32,
}

/// Fork-safe SoA execution state for `JqVm`: arena-linked value stack (`val_vals`/`val_prev`),
/// backtrack `forks`, backtrack-persistent `acc_heap`, call `frames`/`locals`, and `path_tape`.
#[derive(Debug, Clone)]
pub struct VmState {
    /// SoA value-stack payloads.
    pub val_vals: Vec<ValueHandle>,
    /// SoA value-stack predecessor indices (`STACK_EMPTY` for stack bottom).
    pub val_prev: Vec<u32>,
    pub(crate) val_top: u32,
    pub(crate) val_depth: u32,
    /// Backtrack fork stack.
    pub forks: Vec<ForkFrame>,
    /// Accumulator slots surviving `BACKTRACK` (`Op::AccInit`/`Op::AccStep`/`Op::AccLoad`).
    pub acc_heap: Vec<ValueHandle>,
    /// Active call frames.
    pub frames: Vec<VmFrame>,
    /// Flat local-variable storage indexed by `VmFrame::local_base + reg_a`.
    pub locals: Vec<ValueHandle>,
    /// Recorded path steps (`ValueHandle` string keys / `Int` indices) for `PathBegin`..`PathEnd`.
    pub path_tape: Vec<ValueHandle>,
    pub(crate) path_marks: Vec<(u32, u32)>,
    pub(crate) path_mark_top: u32,
}

impl Default for VmState {
    fn default() -> Self {
        Self::new()
    }
}

impl VmState {
    /// Allocates a fresh [`VmState`] with pre-sized scratch capacities.
    #[must_use]
    pub fn new() -> Self {
        Self {
            val_vals: Vec::with_capacity(64),
            val_prev: Vec::with_capacity(64),
            val_top: STACK_EMPTY,
            val_depth: 0,
            forks: Vec::with_capacity(32),
            acc_heap: Vec::new(),
            frames: Vec::with_capacity(4),
            locals: Vec::new(),
            path_tape: Vec::new(),
            path_marks: Vec::new(),
            path_mark_top: STACK_EMPTY,
        }
    }

    /// Resets per-row execution state and activates the root [`VmFrame`].
    pub fn reset_for_row(&mut self) {
        self.clear_all();
        self.frames.push(VmFrame {
            local_base: 0,
            local_len: 0,
            ret_pc: 0,
        });
    }

    /// Clears all stacks, forks, accumulators, frames, locals, and path tape.
    pub fn clear_all(&mut self) {
        self.val_vals.clear();
        self.val_prev.clear();
        self.val_top = STACK_EMPTY;
        self.val_depth = 0;
        self.forks.clear();
        self.acc_heap.clear();
        self.frames.clear();
        self.locals.clear();
        self.path_tape.clear();
        self.path_marks.clear();
        self.path_mark_top = STACK_EMPTY;
    }

    /// Pushes `val` onto the SoA arena-linked value stack.
    #[inline]
    pub fn push_val(&mut self, val: ValueHandle) -> Result<(), EngineError> {
        if self.val_depth as usize >= MAX_STACK_DEPTH {
            return Err(EngineError::InvalidPlan("VM stack depth limit exceeded"));
        }
        let idx = u32::try_from(self.val_vals.len())
            .map_err(|_| EngineError::InvalidPlan("VM value arena exceeded u32::MAX"))?;
        self.val_vals.push(val);
        self.val_prev.push(self.val_top);
        (self.val_top, self.val_depth) = (idx, self.val_depth + 1);
        Ok(())
    }

    /// Pops the top value from the SoA arena-linked value stack, reclaiming unpinned tail slots.
    #[inline]
    pub fn pop_val(&mut self) -> ValueHandle {
        if self.val_top == STACK_EMPTY {
            return ValueHandle::NULL;
        }
        let idx = self.val_top;
        let v = self.val_vals[idx as usize];
        (self.val_top, self.val_depth) = (
            self.val_prev[idx as usize],
            self.val_depth.saturating_sub(1),
        );
        if idx as usize + 1 == self.val_vals.len()
            && idx >= self.forks.last().map_or(0, |f| f.saved_arena_len)
        {
            self.val_vals.pop();
            self.val_prev.pop();
        }
        v
    }

    /// Returns the top value without popping, or [`ValueHandle::NULL`] when empty.
    #[inline]
    #[must_use]
    pub fn peek_val(&self) -> ValueHandle {
        if self.val_top == STACK_EMPTY {
            ValueHandle::NULL
        } else {
            self.val_vals[self.val_top as usize]
        }
    }

    #[inline]
    fn push_path(&mut self, h: ValueHandle, store: &mut VmStore<'_>) -> Result<(), EngineError> {
        if self.path_tape.len() >= MAX_PATH_DEPTH {
            return Err(EngineError::InvalidPlan(
                "VM path tape depth limit exceeded",
            ));
        }
        self.path_tape.push(h);
        store.allocs_since_check = store.allocs_since_check.saturating_add(1);
        Ok(())
    }

    #[inline]
    fn restore_fork(&mut self, f: &ForkFrame) {
        self.val_vals.truncate(f.saved_arena_len as usize);
        self.val_prev.truncate(f.saved_arena_len as usize);
        self.val_top = f.saved_sp;
        self.val_depth = f.saved_depth;
        self.path_tape.truncate(f.saved_path_len as usize);
        self.path_marks.truncate(f.saved_path_marks_len as usize);
        self.path_mark_top = f.saved_path_mark_top;
    }

    #[inline]
    fn set_bounded_slot(
        slots: &mut Vec<ValueHandle>,
        idx: usize,
        lim: usize,
        val: ValueHandle,
        msg: &'static str,
    ) -> Result<(), EngineError> {
        if idx >= lim {
            return Err(EngineError::InvalidPlan(msg));
        }
        if idx >= slots.len() {
            slots.resize(idx + 1, ValueHandle::NULL);
        }
        slots[idx] = val;
        Ok(())
    }

    #[inline]
    fn snapshot_fork(
        &self,
        pc: usize,
        backtrack_opcode: u8,
        saved_val: ValueHandle,
        next_idx: u32,
        iter_cursor: u32,
    ) -> ForkFrame {
        ForkFrame {
            pc,
            backtrack_opcode,
            saved_sp: self.val_top,
            saved_depth: self.val_depth,
            saved_arena_len: self.val_vals.len() as u32,
            saved_path_len: self.path_tape.len() as u32,
            saved_path_mark_top: self.path_mark_top,
            saved_path_marks_len: self.path_marks.len() as u32,
            saved_val,
            next_idx,
            iter_cursor,
        }
    }

    #[inline]
    fn store_local(&mut self, slot: u16, val: ValueHandle) -> Result<(), EngineError> {
        let idx = slot as usize;
        if self.frames.is_empty() {
            self.frames.push(VmFrame {
                local_base: 0,
                local_len: 0,
                ret_pc: 0,
            });
        }
        let frame = self.frames.last_mut().expect("root frame");
        let abs = frame.local_base as usize + idx;
        Self::set_bounded_slot(
            &mut self.locals,
            abs,
            frame.local_base as usize + MAX_LOCAL_SLOTS,
            val,
            "VM local slot out of bounds",
        )?;
        frame.local_len = frame.local_len.max((idx + 1) as u32);
        Ok(())
    }

    #[inline]
    fn load_local(&self, slot: u16) -> ValueHandle {
        self.frames
            .last()
            .filter(|f| (slot as u32) < f.local_len)
            .and_then(|f| self.locals.get(f.local_base as usize + slot as usize))
            .copied()
            .unwrap_or(ValueHandle::NULL)
    }

    /// Visits every live [`ValueHandle`] GC root across value stack, forks, accumulators, locals,
    /// and path keys.
    pub fn visit_gc_roots(&mut self, mut visit: impl FnMut(&mut ValueHandle)) {
        self.val_vals.iter_mut().for_each(&mut visit);
        self.forks.iter_mut().for_each(|f| visit(&mut f.saved_val));
        self.acc_heap.iter_mut().for_each(&mut visit);
        self.locals.iter_mut().for_each(&mut visit);
        self.path_tape.iter_mut().for_each(&mut visit);
    }
}

/// Result of stepping the VM execution loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepResult {
    /// `Op::Ret` yielded one value for the current row.
    Yield(ValueHandle),
    /// All backtrack branches for the current row are exhausted.
    RowDone,
}

#[derive(Clone, Copy)]
pub(super) enum ExtractedVariant {
    Handle(ValueHandle),
    Decimal16(i128, i8),
    SubVariant(u32, u32, u32, u32, u32),
}

#[inline]
fn extract_bytes_handle(
    buf_id: u32,
    base_off: u32,
    framed: &[u8],
    bytes: &[u8],
    bin: bool,
) -> ValueHandle {
    let inl = if bin {
        ValueHandle::try_bytes_inline(bytes)
    } else {
        ValueHandle::try_str_inline(bytes)
    };
    inl.unwrap_or_else(|| {
        let off = base_off + subslice_offset(framed, bytes).unwrap_or(0) as u32;
        VmStore::make_span(
            if bin {
                ValueTag::BytesSpan
            } else {
                ValueTag::StrSpan
            },
            buf_id,
            off,
            bytes.len() as u32,
        )
    })
}

#[inline]
pub(super) fn extract_variant_child(
    (buf_id, base_off): (u32, u32),
    framed: &[u8],
    meta: &[u8],
    child_raw: &[u8],
) -> ExtractedVariant {
    let Some(vref) = VariantRef::decode(meta, child_raw) else {
        return ExtractedVariant::Handle(ValueHandle::NULL);
    };
    if let Some(h) = VmStore::decode_inline_variant_prim(vref) {
        return ExtractedVariant::Handle(h);
    }
    match vref {
        VariantRef::Decimal16 { value, scale } => ExtractedVariant::Decimal16(value, scale),
        VariantRef::Str(s) => {
            ExtractedVariant::Handle(extract_bytes_handle(buf_id, base_off, framed, s, false))
        }
        VariantRef::Binary(b) => {
            ExtractedVariant::Handle(extract_bytes_handle(buf_id, base_off, framed, b, true))
        }
        VariantRef::Array(_) | VariantRef::Object(_) => ExtractedVariant::SubVariant(
            buf_id,
            base_off + subslice_offset(framed, meta).unwrap_or(4) as u32,
            meta.len() as u32,
            base_off + subslice_offset(framed, child_raw).unwrap_or(0) as u32,
            child_raw.len() as u32,
        ),
        _ => ExtractedVariant::Handle(ValueHandle::NULL),
    }
}

#[inline]
pub(super) fn materialize_extracted(ext: ExtractedVariant, store: &mut VmStore<'_>) -> ValueHandle {
    match ext {
        ExtractedVariant::Handle(h) => h,
        ExtractedVariant::Decimal16(v, s) => store.alloc_decimal128(v, 38, s),
        ExtractedVariant::SubVariant(b, mo, ml, ro, rl) => {
            store.alloc_variant_subvalue_from_buf(b, mo, ml, ro, rl)
        }
    }
}

pub(super) type DecodedVariant<'a> = (u32, u32, &'a [u8], &'a [u8], &'a [u8], VariantRef<'a>);

pub(super) fn decode_variant_ref<'a>(
    h: ValueHandle,
    store: &'a VmStore<'_>,
) -> Option<DecodedVariant<'a>> {
    if h.tag() != ValueTag::VariantRef {
        return None;
    }
    let (bid, base, len) = h.as_span()?;
    let framed = store.get_span(bid, base, len)?;
    let (meta, val) = decode_variant_framed(framed)?;
    Some((bid, base, framed, meta, val, VariantRef::decode(meta, val)?))
}

#[inline]
pub(super) fn unbox_primitive(h: ValueHandle, store: &mut VmStore<'_>) -> ValueHandle {
    if h.tag() == ValueTag::TreeNode {
        return store.unbox_tree_scalar(h);
    }
    if h.tag() != ValueTag::VariantRef {
        return h;
    }
    let ext = {
        let Some((bid, base, framed, meta, val, vref)) = decode_variant_ref(h, store) else {
            return ValueHandle::NULL;
        };
        if matches!(vref, VariantRef::Array(_) | VariantRef::Object(_)) {
            return h;
        }
        extract_variant_child((bid, base), framed, meta, val)
    };
    materialize_extracted(ext, store)
}

pub(super) fn tree_field_lookup(
    store: &mut VmStore<'_>,
    tid: u32,
    obj_idx: u32,
    kb: &[u8],
) -> Option<ValueHandle> {
    let hit = {
        let tape = store.tape(tid)?;
        let nodes = tape.nodes();
        let node = *nodes.get(obj_idx as usize)?;
        if node.kind() != Some(NodeKind::Object) {
            return None;
        }
        let end = (obj_idx as usize)
            .saturating_add(node.n() as usize)
            .min(nodes.len());
        let (mut cur, mut tmp) = (obj_idx as usize + 1, Vec::new());
        let mut found = None;
        while cur + 1 < end {
            if tape_key_bytes(tape, nodes[cur], &mut tmp) == kb {
                found = Some((cur + 1) as u32);
            }
            cur = tape_next_sibling(nodes, cur + 1);
        }
        found?
    };
    Some(store.tree_node_to_handle(tid, hit))
}

/// Zero-copy `TreeNode` field lookup for `Op::Field` (handles `ArenaObj`, `TreeNode`, `VariantRef`).
#[inline]
pub(super) fn lookup_field_bytes(
    target: ValueHandle,
    kb: &[u8],
    store: &mut VmStore<'_>,
) -> Option<ValueHandle> {
    if target.tag() == ValueTag::ArenaObj
        && let Some(slot) = target.arena_slot()
    {
        store.get_object_field(slot, kb)
    } else if let Some((tid, nidx)) = target.as_tree_node() {
        tree_field_lookup(store, tid, nidx, kb)
    } else {
        let ext = decode_variant_ref(target, store).and_then(|(bid, base, f, m, _, v)| match v {
            VariantRef::Object(o) => o
                .get_raw_by_key(kb)
                .map(|r| extract_variant_child((bid, base), f, m, r)),
            _ => None,
        });
        ext.map(|e| materialize_extracted(e, store))
    }
}

fn promote_tree_object_shallow(store: &mut VmStore<'_>, tid: u32, obj_idx: u32) -> Option<u32> {
    let pairs: Vec<(u32, u32)> = {
        let nodes = store.tape(tid)?.nodes();
        let node = *nodes.get(obj_idx as usize)?;
        if node.kind() != Some(NodeKind::Object) {
            return None;
        }
        let end = (obj_idx as usize)
            .saturating_add(node.n() as usize)
            .min(nodes.len());
        let (mut cur, mut out) = (obj_idx as usize + 1, Vec::new());
        while cur + 1 < end {
            out.push((cur as u32, (cur + 1) as u32));
            cur = tape_next_sibling(nodes, cur + 1);
        }
        out
    };
    let entries = pairs
        .into_iter()
        .map(|(k, v)| {
            (
                store.tree_node_to_handle(tid, k),
                store.tree_node_to_handle(tid, v),
            )
        })
        .collect();
    store.alloc_object(entries).arena_slot()
}

pub(super) struct IterStep {
    pub elem: ValueHandle,
    pub more: bool,
    pub next_cursor: u32,
    pub path_step: Option<ValueHandle>,
}

pub(super) fn iter_handle_elem(
    store: &mut VmStore<'_>,
    h: ValueHandle,
    idx: usize,
    cursor: u32,
    record_path: bool,
) -> Option<IterStep> {
    if let Some((tid, nidx)) = h.as_tree_node() {
        let (is_obj, key_idx, val_idx, next_cursor, more) = {
            let nodes = store.tape(tid)?.nodes();
            let container = *nodes.get(nidx as usize)?;
            let end = (nidx as usize)
                .saturating_add(container.n() as usize)
                .min(nodes.len());
            let cur = if idx == 0 {
                nidx as usize + 1
            } else {
                cursor as usize
            };
            match container.kind() {
                Some(NodeKind::Array) if cur < end => {
                    let next = tape_next_sibling(nodes, cur);
                    (false, 0u32, cur as u32, next as u32, next < end)
                }
                Some(NodeKind::Object) if cur + 1 < end => {
                    let next = tape_next_sibling(nodes, cur + 1);
                    (
                        true,
                        cur as u32,
                        (cur + 1) as u32,
                        next as u32,
                        next + 1 < end,
                    )
                }
                _ => return None,
            }
        };
        let elem = store.tree_node_to_handle(tid, val_idx);
        let path_step = record_path.then(|| {
            if is_obj {
                store.tree_node_to_handle(tid, key_idx)
            } else {
                ValueHandle::from_i64(idx as i64)
            }
        });
        return Some(IterStep {
            elem,
            more,
            next_cursor,
            path_step,
        });
    }
    if h.tag() == ValueTag::VariantRef {
        let (ext, more, key_opt) = {
            let (bid, base, framed, meta, _, vref) = decode_variant_ref(h, store)?;
            let (raw, len, key_opt) = match vref {
                VariantRef::Array(a) => (a.get_raw(idx)?, a.len(), None),
                VariantRef::Object(o) => {
                    let (fid, raw) = o.get_raw_at(idx)?;
                    let kh = if record_path {
                        let pm = VariantMetadata::parse(meta)?;
                        Some(extract_bytes_handle(
                            bid,
                            base,
                            framed,
                            pm.get_key(fid)?,
                            false,
                        ))
                    } else {
                        None
                    };
                    (raw, o.len(), kh)
                }
                _ => return None,
            };
            (
                extract_variant_child((bid, base), framed, meta, raw),
                idx + 1 < len,
                key_opt,
            )
        };
        let elem = materialize_extracted(ext, store);
        let path_step =
            record_path.then(|| key_opt.unwrap_or_else(|| ValueHandle::from_i64(idx as i64)));
        return Some(IterStep {
            elem,
            more,
            next_cursor: 0,
            path_step,
        });
    }
    let slot_id = h.arena_slot()?;
    let (is_shared, step) = {
        let slot = store.arena.slot(slot_id)?;
        let is_shared = (slot.flags & ARENA_FLAG_SHARED) != 0;
        let step = match &slot.kind {
            ArenaSlotKind::Array(v) => v.get(idx).map(|&elem| IterStep {
                elem,
                more: idx + 1 < v.len(),
                next_cursor: 0,
                path_step: record_path.then_some(ValueHandle::from_i64(idx as i64)),
            }),
            ArenaSlotKind::Object(o) => o.entries.get(idx).map(|&(k, elem)| IterStep {
                elem,
                more: idx + 1 < o.entries.len(),
                next_cursor: 0,
                path_step: record_path.then_some(k),
            }),
            ArenaSlotKind::Decimal128 { .. } | ArenaSlotKind::BigInt(_) => None,
        }?;
        (is_shared, step)
    };
    if is_shared {
        store.mark_shared(step.elem);
    }
    Some(step)
}

fn promote_variant_object(h: ValueHandle, store: &mut VmStore<'_>) -> Option<u32> {
    let extracted: Vec<(ValueHandle, ExtractedVariant)> = {
        let (bid, base, framed, meta, _, VariantRef::Object(obj)) = decode_variant_ref(h, store)?
        else {
            return None;
        };
        let pm = VariantMetadata::parse(meta)?;
        (0..obj.len())
            .map(|i| {
                let (fid, raw) = obj.get_raw_at(i)?;
                Some((
                    extract_bytes_handle(bid, base, framed, pm.get_key(fid)?, false),
                    extract_variant_child((bid, base), framed, meta, raw),
                ))
            })
            .collect::<Option<Vec<_>>>()?
    };
    let entries = extracted
        .into_iter()
        .map(|(kh, ve)| (kh, materialize_extracted(ve, store)))
        .collect();
    store.alloc_object(entries).arena_slot()
}

#[inline]
fn push_bounded<T>(
    v: &mut Vec<T>,
    item: T,
    lim: usize,
    msg: &'static str,
) -> Result<(), EngineError> {
    if v.len() >= lim {
        return Err(EngineError::InvalidPlan(msg));
    }
    v.push(item);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_vm_with_budget(
    store: &mut VmStore<'_>,
    code: &[Instr],
    consts: &mut [ValueHandle],
    key_consts: &[String],
    state: &mut VmState,
    dialect: EvalDialect,
    max_steps: u64,
    mut pc: usize,
    mut backtracking: bool,
    row_input: &mut ValueHandle,
    mut budget: Option<&mut MemoryReservation>,
    cancel: Option<&dyn CancelToken>,
    yielded_roots: &mut [ValueHandle],
    remaining_inputs: &mut [ValueHandle],
) -> Result<StepResult, EngineError> {
    macro_rules! push_s {
        ($v:expr) => {
            state.push_val($v)?
        };
    }
    macro_rules! push_f {
        ($f:expr) => {
            push_bounded(
                &mut state.forks,
                $f,
                MAX_FORK_DEPTH,
                "VM fork depth limit exceeded",
            )?
        };
    }
    macro_rules! pop_s {
        () => {
            state.pop_val()
        };
    }
    macro_rules! key_at {
        ($arg:expr) => {
            key_consts
                .get($arg as usize)
                .map(String::as_bytes)
                .ok_or(EngineError::InvalidPlan("VM key index out of bounds"))?
        };
    }
    store.num_mode = dialect.config().num_mode;
    let mut steps = 0u64;
    loop {
        if steps >= max_steps {
            return Err(EngineError::InvalidPlan("VM step limit exceeded"));
        }
        if (steps & CANCEL_POLL_INTERVAL_MASK) == 0 && cancel.is_some_and(CancelToken::is_cancelled)
        {
            return Err(EngineError::Cancelled);
        }
        steps += 1;
        if store.allocs_since_check >= BUDGET_CHECK_ALLOC_INTERVAL {
            store.allocs_since_check = 0;
            if let Some(b) = budget.as_deref_mut()
                && store.sync_reservation(b).is_err()
            {
                store.compact_if_needed_with_visitor(true, |visit| {
                    state.visit_gc_roots(&mut *visit);
                    yielded_roots.iter_mut().for_each(&mut *visit);
                    remaining_inputs.iter_mut().for_each(&mut *visit);
                    visit(row_input);
                    consts.iter_mut().for_each(&mut *visit);
                });
                store.sync_reservation(b)?;
            }
        }
        if backtracking {
            let Some(mut f) = state.forks.pop() else {
                return Ok(StepResult::RowDone);
            };
            state.restore_fork(&f);
            if f.backtrack_opcode == on_backtrack(Op::Iter) {
                let record_path = state.path_mark_top != STACK_EMPTY;
                if let Some(step) = iter_handle_elem(
                    store,
                    f.saved_val,
                    f.next_idx as usize,
                    f.iter_cursor,
                    record_path,
                ) {
                    if step.more {
                        f.next_idx += 1;
                        f.iter_cursor = step.next_cursor;
                        push_f!(f);
                    }
                    if let Some(ps) = step.path_step {
                        state.push_path(ps, store)?;
                    }
                    push_s!(step.elem);
                    (pc, backtracking) = (f.pc + 1, false);
                }
            } else if f.backtrack_opcode == on_backtrack(Op::Comma) {
                push_s!(f.saved_val);
                (pc, backtracking) = (f.pc, false);
            }
            continue;
        }
        let Some(&instr) = code.get(pc) else {
            backtracking = true;
            continue;
        };
        match instr.op {
            Op::PushConst => {
                let &c = consts
                    .get(instr.imm32 as usize)
                    .ok_or(EngineError::InvalidPlan("VM const index out of bounds"))?;
                store.mark_shared(c);
                push_s!(c);
            }
            Op::LoadInput => {
                store.mark_shared(*row_input);
                push_s!(*row_input);
            }
            Op::Field => {
                let (top, kb) = (pop_s!(), key_at!(instr.imm32));
                if state.path_mark_top != STACK_EMPTY {
                    let kh = store.alloc_owned_str(kb);
                    state.push_path(kh, store)?;
                }
                let missing = if dialect == EvalDialect::Sq {
                    ValueHandle::ABSENT
                } else {
                    ValueHandle::NULL
                };
                let found = lookup_field_bytes(top, kb, store).unwrap_or(missing);
                push_s!(found);
            }
            Op::Iter => {
                let top = pop_s!();
                let record_path = state.path_mark_top != STACK_EMPTY;
                let Some(step) = iter_handle_elem(store, top, 0, 0, record_path) else {
                    backtracking = true;
                    continue;
                };
                if step.more {
                    store.mark_shared(top);
                    let f =
                        state.snapshot_fork(pc, on_backtrack(Op::Iter), top, 1, step.next_cursor);
                    push_f!(f);
                }
                if let Some(ps) = step.path_step {
                    state.push_path(ps, store)?;
                }
                push_s!(step.elem);
            }
            Op::Comma => {
                let top = pop_s!();
                store.mark_shared(top);
                let f =
                    state.snapshot_fork(instr.imm32 as usize, on_backtrack(Op::Comma), top, 0, 0);
                push_f!(f);
                push_s!(top);
            }
            Op::Add | Op::Gt => {
                let (rhs, lhs) = (pop_s!(), pop_s!());
                push_s!(if instr.op == Op::Add {
                    eval_vm_add(lhs, rhs, store, dialect)?
                } else {
                    eval_vm_gt(lhs, rhs, store, dialect)?
                });
            }
            Op::Select => {
                let cond = unbox_primitive(pop_s!(), store);
                let truthy = match (dialect, cond.tag()) {
                    (_, ValueTag::Null | ValueTag::Absent) => false,
                    (_, ValueTag::Bool) => cond.as_bool().unwrap_or(false),
                    (EvalDialect::Jq2vl, _) => true,
                    _ => {
                        return Err(EngineError::TypeMismatch(
                            "VM Select condition must be Bool or nullish",
                        ));
                    }
                };
                if !truthy {
                    backtracking = true;
                    continue;
                }
            }
            Op::SetField => {
                let (new_val, raw_obj, kb) = (pop_s!(), pop_s!(), key_at!(instr.imm32));
                let obj = unbox_primitive(raw_obj, store);
                let out = match obj.tag() {
                    ValueTag::ArenaObj => obj
                        .arena_slot()
                        .map_or(obj, |s| store.set_object_field_bytes(s, kb, new_val)),
                    ValueTag::VariantRef => {
                        let slot = promote_variant_object(obj, store)
                            .ok_or(EngineError::TypeMismatch("cannot set field on non-object"))?;
                        store.set_object_field_bytes(slot, kb, new_val)
                    }
                    ValueTag::TreeNode => {
                        let (tid, nidx) = obj.as_tree_node().unwrap();
                        let slot = promote_tree_object_shallow(store, tid, nidx)
                            .ok_or(EngineError::TypeMismatch("cannot set field on non-object"))?;
                        store.set_object_field_bytes(slot, kb, new_val)
                    }
                    ValueTag::Null | ValueTag::Absent => {
                        let key = store.alloc_owned_str(kb);
                        store.alloc_object(alloc::vec![(key, new_val)])
                    }
                    _ => return Err(EngineError::TypeMismatch("cannot set field on non-object")),
                };
                push_s!(out);
            }
            Op::Dup => {
                let top = state.peek_val();
                store.mark_shared(top);
                push_s!(top);
            }
            Op::Jump => {
                pc = instr.imm32 as usize;
                continue;
            }
            Op::Ret => return Ok(StepResult::Yield(pop_s!())),
            Op::AccInit | Op::AccStep => {
                let val = pop_s!();
                VmState::set_bounded_slot(
                    &mut state.acc_heap,
                    instr.reg_a as usize,
                    MAX_ACC_SLOTS,
                    val,
                    "VM accumulator slot out of bounds",
                )?;
                if instr.op == Op::AccStep && (instr.flags & ACC_STEP_BACKTRACK) != 0 {
                    backtracking = true;
                    continue;
                }
            }
            Op::AccLoad => {
                let acc = state
                    .acc_heap
                    .get(instr.reg_a as usize)
                    .copied()
                    .unwrap_or(ValueHandle::NULL);
                store.mark_shared(acc);
                push_s!(acc);
            }
            Op::PathBegin => {
                if state.path_marks.len() >= MAX_PATH_DEPTH {
                    return Err(EngineError::InvalidPlan(
                        "VM path mark depth limit exceeded",
                    ));
                }
                let idx = state.path_marks.len() as u32;
                state
                    .path_marks
                    .push((state.path_tape.len() as u32, state.path_mark_top));
                state.path_mark_top = idx;
                store.allocs_since_check = store.allocs_since_check.saturating_add(1);
            }
            Op::PathEnd => {
                let _ = pop_s!();
                let popped = state.path_mark_top;
                let (start, prev) = if popped != STACK_EMPTY {
                    state.path_marks[popped as usize]
                } else {
                    (0, STACK_EMPTY)
                };
                state.path_mark_top = prev;
                let (path_pin, marks_pin) = state.forks.last().map_or((0, 0), |f| {
                    (f.saved_path_len as usize, f.saved_path_marks_len)
                });
                if popped != STACK_EMPTY
                    && popped as usize + 1 == state.path_marks.len()
                    && popped >= marks_pin
                {
                    state.path_marks.pop();
                }
                let elems = state.path_tape[start as usize..].to_vec();
                state.path_tape.truncate((start as usize).max(path_pin));
                push_s!(store.alloc_array(elems));
            }
            Op::LoadLocal => {
                let v = state.load_local(instr.reg_a);
                store.mark_shared(v);
                push_s!(v);
            }
            Op::StoreLocal => {
                let v = pop_s!();
                state.store_local(instr.reg_a, v)?;
            }
            _ => {
                return Err(EngineError::InvalidPlan(
                    "extended jq opcode requires eval_jq_program",
                ));
            }
        }
        pc += 1;
    }
}

enum VmNum<'a> {
    Float(f64),
    Decimal(i128, u8, i8),
    BigInt(&'a BigIntVal),
    BigIntOwned(BigIntVal),
}

impl VmNum<'_> {
    #[inline]
    fn to_f64(&self) -> f64 {
        match self {
            Self::Float(f) => *f,
            Self::Decimal(v, _, s) => decimal_to_f64(*v, *s),
            Self::BigInt(bi) => bi.to_f64(),
            Self::BigIntOwned(bi) => bi.to_f64(),
        }
    }
}

#[inline]
fn dec_to_bigint(v: i128, s: i8) -> BigIntVal {
    BigIntVal::from_i128(v).mul_pow10((-i32::from(s)) as u32)
}

fn as_vm_num<'a>(h: ValueHandle, store: &'a VmStore<'_>) -> Option<VmNum<'a>> {
    match h.tag() {
        ValueTag::Int => Some(VmNum::Decimal(i128::from(h.as_i64()?), 18, 0)),
        ValueTag::UInt => Some(VmNum::Decimal(i128::from(h.as_u64()?), 20, 0)),
        ValueTag::Float => Some(VmNum::Float(h.as_f64()?)),
        ValueTag::Decimal64 => h
            .as_decimal64()
            .map(|(v, p, s)| VmNum::Decimal(i128::from(v), p, s)),
        ValueTag::ArenaDecimal128 => match store.arena.slot(h.arena_slot()?)?.kind {
            ArenaSlotKind::Decimal128 {
                value,
                precision,
                scale,
            } => Some(VmNum::Decimal(value, precision, scale)),
            _ => None,
        },
        ValueTag::ArenaBigInt => match &store.arena.slot(h.arena_slot()?)?.kind {
            ArenaSlotKind::BigInt(bi) => Some(
                bi.to_i128()
                    .map_or(VmNum::BigInt(bi), |v| VmNum::Decimal(v, 38, 0)),
            ),
            _ => None,
        },
        _ => None,
    }
}

/// Shared numeric scalar addition for `eval_vm_add` and `eval_jq_add`.
/// Returns `Ok(Some(res))` if both operands are numeric, `Ok(None)` if not both numeric,
/// or `Err(EngineError::Overflow)` on overflow / BigInt limb cap.
pub(super) fn try_add_numbers(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &mut VmStore<'_>,
    allow_bigint: bool,
) -> Result<Option<ValueHandle>, EngineError> {
    let (lt, rt) = (lhs.tag(), rhs.tag());
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        return match a.checked_add(b) {
            Some(s) => Ok(Some(ValueHandle::from_i64(s))),
            None if allow_bigint => Ok(Some(
                store.alloc_bigint(BigIntVal::from_i128(i128::from(a) + i128::from(b))),
            )),
            None => Err(EngineError::Overflow),
        };
    }
    if let (Some(a), Some(b)) = (lhs.as_u64(), rhs.as_u64()) {
        return match a.checked_add(b) {
            Some(s) => Ok(Some(ValueHandle::from_u64(s))),
            None if allow_bigint => Ok(Some(
                store.alloc_bigint(BigIntVal::from_i128(i128::from(a) + i128::from(b))),
            )),
            None => Err(EngineError::Overflow),
        };
    }
    let big_res = match as_vm_num(lhs, store).zip(as_vm_num(rhs, store)) {
        Some((a, b)) if matches!(a, VmNum::Float(_)) || matches!(b, VmNum::Float(_)) => {
            return Ok(Some(ValueHandle::from_f64(a.to_f64() + b.to_f64())));
        }
        Some((VmNum::Decimal(va, pa, sa), VmNum::Decimal(vb, pb, sb))) => {
            let ts = sa.max(sb);
            let sc = |v: i128, s: i8| {
                if s == ts {
                    Some(v)
                } else {
                    10i128
                        .checked_pow((i32::from(ts) - i32::from(s)) as u32)
                        .and_then(|p| v.checked_mul(p))
                }
            };
            if let Some(sum) = sc(va, sa)
                .zip(sc(vb, sb))
                .and_then(|(a, b)| a.checked_add(b))
            {
                let both_int = ts == 0
                    && matches!(lt, ValueTag::Int | ValueTag::UInt | ValueTag::ArenaBigInt)
                    && matches!(rt, ValueTag::Int | ValueTag::UInt | ValueTag::ArenaBigInt);
                return Ok(Some(if both_int {
                    if let Ok(v64) = i64::try_from(sum) {
                        ValueHandle::from_i64(v64)
                    } else if let Ok(u64v) = u64::try_from(sum) {
                        ValueHandle::from_u64(u64v)
                    } else if allow_bigint {
                        store.alloc_bigint(BigIntVal::from_i128(sum))
                    } else {
                        return Err(EngineError::Overflow);
                    }
                } else if pa.max(pb) <= 18
                    && let Ok(v64) = i64::try_from(sum)
                {
                    ValueHandle::from_decimal64(v64, pa.max(pb), ts)
                } else {
                    store.alloc_decimal128(sum, 38, ts)
                }));
            }
            if ts != 0 || !allow_bigint {
                return Err(EngineError::Overflow);
            }
            Some(
                dec_to_bigint(va, sa)
                    .try_add_exact(&dec_to_bigint(vb, sb))
                    .map_err(|_| EngineError::Overflow)?,
            )
        }
        Some((VmNum::BigInt(a), VmNum::BigInt(b))) => {
            if !allow_bigint {
                return Err(EngineError::Overflow);
            }
            Some(a.try_add_exact(b).map_err(|_| EngineError::Overflow)?)
        }
        Some((VmNum::BigInt(a), VmNum::Decimal(vb, _, sb)))
        | Some((VmNum::Decimal(vb, _, sb), VmNum::BigInt(a))) => {
            if sb > 0 {
                return Ok(Some(ValueHandle::from_f64(
                    a.to_f64() + decimal_to_f64(vb, sb),
                )));
            }
            if !allow_bigint {
                return Err(EngineError::Overflow);
            }
            Some(
                a.try_add_exact(&dec_to_bigint(vb, sb))
                    .map_err(|_| EngineError::Overflow)?,
            )
        }
        _ => None,
    };
    Ok(big_res.map(|bi| {
        bi.to_i64()
            .map_or_else(|| store.alloc_bigint(bi), ValueHandle::from_i64)
    }))
}

fn eval_vm_add(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &mut VmStore<'_>,
    dialect: EvalDialect,
) -> Result<ValueHandle, EngineError> {
    let cfg = dialect.config();
    let (lhs, rhs) = (unbox_primitive(lhs, store), unbox_primitive(rhs, store));
    let (lt, rt) = (lhs.tag(), rhs.tag());
    let (ln, rn) = (
        matches!(lt, ValueTag::Null | ValueTag::Absent),
        matches!(rt, ValueTag::Null | ValueTag::Absent),
    );
    if ln || rn {
        return match dialect {
            EvalDialect::Jq2vl => Ok(if !ln {
                lhs
            } else if rt == ValueTag::Absent {
                ValueHandle::NULL
            } else {
                rhs
            }),
            _ if cfg.err_mode == ErrorMode::ErrorOnAbsent
                && (lt == ValueTag::Absent || rt == ValueTag::Absent) =>
            {
                Err(EngineError::TypeMismatch("absent operand in strict Add"))
            }
            _ => Ok(ValueHandle::NULL),
        };
    }
    if let Some(v) = try_add_numbers(lhs, rhs, store, cfg.num_mode == NumMode::JqBigInt)? {
        return Ok(v);
    }
    if dialect == EvalDialect::Jq2vl
        && matches!(lt, ValueTag::StrInline | ValueTag::StrSpan)
        && matches!(rt, ValueTag::StrInline | ValueTag::StrSpan)
    {
        return Ok(store.concat_str_handles(lhs, rhs));
    }
    Err(EngineError::TypeMismatch(
        "incompatible operands for VM Add",
    ))
}

#[inline]
fn handle_bytes_in<'a>(h: ValueHandle, store: &'a VmStore<'_>, buf: &'a mut [u8; 12]) -> &'a [u8] {
    if let Some(inl) = h.inline_bytes() {
        buf[..inl.len()].copy_from_slice(inl);
        &buf[..inl.len()]
    } else {
        h.as_span()
            .and_then(|(bid, off, len)| store.get_span(bid, off, len))
            .unwrap_or(&[])
    }
}

#[inline]
fn arena_kind<'a>(h: ValueHandle, store: &'a VmStore<'_>) -> Option<&'a ArenaSlotKind> {
    Some(&store.arena.slot(h.arena_slot()?)?.kind)
}

#[derive(Clone, Copy)]
enum CmpVal<'a> {
    Handle(ValueHandle),
    Variant(VariantRef<'a>),
    TreeNode(u32, u32),
}

enum ObjKey<'a> {
    Handle(ValueHandle),
    Slice(&'a [u8]),
    Owned(Vec<u8>),
}

enum ArrCursor<'a> {
    Indexed {
        val: CmpVal<'a>,
        idx: usize,
        len: usize,
    },
    Tree {
        tid: u32,
        cur: usize,
        end: usize,
    },
}

impl<'a> ArrCursor<'a> {
    #[inline]
    fn from_val(v: CmpVal<'a>, store: &'a VmStore<'_>) -> Self {
        match v {
            CmpVal::TreeNode(tid, nidx) => {
                if let Some(tape) = store.tape(tid)
                    && let Some(&node) = tape.nodes().get(nidx as usize)
                {
                    let end = (nidx as usize)
                        .saturating_add(node.n() as usize)
                        .min(tape.nodes().len());
                    return Self::Tree {
                        tid,
                        cur: (nidx as usize).saturating_add(1),
                        end,
                    };
                }
                Self::Tree {
                    tid,
                    cur: 0,
                    end: 0,
                }
            }
            other => Self::Indexed {
                val: other,
                idx: 0,
                len: other.array_len(store),
            },
        }
    }

    #[inline]
    fn next(&mut self, store: &'a VmStore<'_>) -> Option<CmpVal<'a>> {
        match self {
            Self::Indexed { val, idx, len } => {
                if *idx < *len {
                    let i = *idx;
                    *idx += 1;
                    Some(val.array_get(i, store))
                } else {
                    None
                }
            }
            Self::Tree { tid, cur, end } => {
                if *cur < *end {
                    let tape = store.tape(*tid)?;
                    let node_idx = *cur as u32;
                    *cur = tape_next_sibling(tape.nodes(), *cur);
                    Some(CmpVal::from_tree_node(*tid, node_idx, store))
                } else {
                    None
                }
            }
        }
    }
}

impl<'a> CmpVal<'a> {
    #[inline]
    fn from_tree_node(tid: u32, nidx: u32, store: &'a VmStore<'_>) -> Self {
        if let Some(tape) = store.tape(tid)
            && let Some(&node) = tape.nodes().get(nidx as usize)
        {
            if let Some(h) = decode_tree_scalar_inline(tape, node) {
                return Self::Handle(h);
            }
            return Self::TreeNode(tid, nidx);
        }
        Self::Handle(ValueHandle::NULL)
    }

    #[inline]
    fn from_handle(h: ValueHandle, store: &'a VmStore<'_>) -> Self {
        if let Some((tid, nidx)) = h.as_tree_node() {
            return Self::from_tree_node(tid, nidx, store);
        }
        if h.tag() != ValueTag::VariantRef {
            return Self::Handle(h);
        }
        let bytes = h
            .as_span()
            .and_then(|(bid, off, len)| store.get_span(bid, off, len))
            .unwrap_or(&[]);
        Self::Variant(
            decode_variant_framed(bytes)
                .and_then(|(m, v)| VariantRef::decode(m, v))
                .unwrap_or(VariantRef::Null),
        )
    }

    #[inline]
    fn jq_rank(self, store: &VmStore<'_>) -> u8 {
        match self {
            Self::Handle(h) => match h.tag() {
                ValueTag::Bool => 1 + u8::from(h.as_bool() == Some(true)),
                ValueTag::Int
                | ValueTag::UInt
                | ValueTag::Float
                | ValueTag::Decimal64
                | ValueTag::ArenaDecimal128
                | ValueTag::ArenaBigInt => 3,
                ValueTag::StrInline | ValueTag::StrSpan => 4,
                ValueTag::BytesInline | ValueTag::BytesSpan => 5,
                ValueTag::Date32 | ValueTag::Timestamp64 => 6,
                ValueTag::ArenaArr => 7,
                ValueTag::ArenaObj => 8,
                _ => 0,
            },
            Self::Variant(v) => match v {
                VariantRef::Null => 0,
                VariantRef::Bool(b) => 1 + u8::from(b),
                VariantRef::Str(_) => 4,
                VariantRef::Binary(_) => 5,
                VariantRef::Date32(_) | VariantRef::Timestamp64 { .. } => 6,
                VariantRef::Array(_) => 7,
                VariantRef::Object(_) => 8,
                _ => 3,
            },
            Self::TreeNode(tid, nidx) => store
                .tape(tid)
                .and_then(|t| t.nodes().get(nidx as usize))
                .and_then(|n| n.kind())
                .map_or(0, |k| match k {
                    NodeKind::Number => 3,
                    NodeKind::String => 4,
                    NodeKind::Bytes => 5,
                    NodeKind::Array => 7,
                    NodeKind::Object => 8,
                    _ => 0,
                }),
        }
    }

    #[inline]
    fn as_num(self, store: &'a VmStore<'_>) -> Option<VmNum<'a>> {
        match self {
            Self::Handle(h) => as_vm_num(h, store),
            Self::Variant(v) => match v {
                VariantRef::Int8(x) => Some(VmNum::Decimal(i128::from(x), 18, 0)),
                VariantRef::Int16(x) => Some(VmNum::Decimal(i128::from(x), 18, 0)),
                VariantRef::Int32(x) => Some(VmNum::Decimal(i128::from(x), 18, 0)),
                VariantRef::Int64(x) => Some(VmNum::Decimal(i128::from(x), 18, 0)),
                VariantRef::Float64(f) => Some(VmNum::Float(f)),
                VariantRef::Decimal4 { value, scale } => {
                    Some(VmNum::Decimal(i128::from(value), 9, scale))
                }
                VariantRef::Decimal8 { value, scale } => {
                    Some(VmNum::Decimal(i128::from(value), 18, scale))
                }
                VariantRef::Decimal16 { value, scale } => Some(VmNum::Decimal(value, 38, scale)),
                _ => None,
            },
            Self::TreeNode(tid, nidx) => {
                let tape = store.tape(tid)?;
                let &node = tape.nodes().get(nidx as usize)?;
                let s = core::str::from_utf8(tape.raw_bytes(node)?).ok()?;
                if let Ok(v) = s.parse::<i128>() {
                    Some(VmNum::Decimal(v, 38, 0))
                } else if let Some(bi) = BigIntVal::parse_decimal_ascii(s) {
                    Some(VmNum::BigIntOwned(bi))
                } else {
                    s.parse::<f64>().ok().map(VmNum::Float)
                }
            }
        }
    }

    #[inline]
    fn bytes_in<'b>(
        self,
        store: &'b VmStore<'_>,
        buf: &'b mut [u8; 12],
        tmp: &'b mut Vec<u8>,
    ) -> &'b [u8]
    where
        'a: 'b,
    {
        match self {
            Self::Handle(h) => handle_bytes_in(h, store, buf),
            Self::Variant(VariantRef::Str(s) | VariantRef::Binary(s)) => s,
            Self::TreeNode(tid, nidx) => {
                if let Some(tape) = store.tape(tid)
                    && let Some(&node) = tape.nodes().get(nidx as usize)
                {
                    if node.kind() == Some(NodeKind::Bytes) {
                        tape.raw_bytes(node).unwrap_or(&[])
                    } else {
                        tape_key_bytes(tape, node, tmp)
                    }
                } else {
                    &[]
                }
            }
            Self::Variant(_) => &[],
        }
    }

    #[inline]
    fn cmp_bytes(self, other: Self, store: &VmStore<'_>) -> Ordering {
        let (mut ab, mut bb) = ([0u8; 12], [0u8; 12]);
        let (mut at, mut bt) = (Vec::new(), Vec::new());
        self.bytes_in(store, &mut ab, &mut at)
            .cmp(other.bytes_in(store, &mut bb, &mut bt))
    }

    #[inline]
    fn to_temporal(self) -> Option<(u8, i128)> {
        match self {
            Self::Handle(h) => h.as_date32().map(|d| (0, i128::from(d))).or_else(|| {
                h.as_timestamp64()
                    .map(|(t, _, u)| (1, timestamp_to_nanos(t, u)))
            }),
            Self::Variant(VariantRef::Date32(d)) => Some((0, i128::from(d))),
            Self::Variant(VariantRef::Timestamp64 { ticks, unit, .. }) => {
                Some((1, timestamp_to_nanos(ticks, unit)))
            }
            _ => None,
        }
    }

    #[inline]
    fn array_len(self, store: &VmStore<'_>) -> usize {
        match self {
            Self::Handle(h) => match arena_kind(h, store) {
                Some(ArenaSlotKind::Array(elems)) => elems.len(),
                _ => 0,
            },
            Self::Variant(VariantRef::Array(a)) => a.len(),
            _ => 0,
        }
    }

    #[inline]
    fn array_get(self, idx: usize, store: &'a VmStore<'_>) -> Self {
        match self {
            Self::Handle(h) => match arena_kind(h, store) {
                Some(ArenaSlotKind::Array(elems)) => elems
                    .get(idx)
                    .map_or(Self::Handle(ValueHandle::NULL), |&eh| {
                        Self::from_handle(eh, store)
                    }),
                _ => Self::Handle(ValueHandle::NULL),
            },
            Self::Variant(VariantRef::Array(a)) => {
                Self::Variant(a.get(idx).unwrap_or(VariantRef::Null))
            }
            _ => Self::Handle(ValueHandle::NULL),
        }
    }

    fn sorted_object_entries(self, store: &'a VmStore<'_>) -> Vec<(ObjKey<'a>, Self)> {
        let mut out: Vec<(ObjKey<'a>, Self)> = match self {
            Self::Handle(h) => match arena_kind(h, store) {
                Some(ArenaSlotKind::Object(obj)) => obj
                    .entries
                    .iter()
                    .map(|&(kh, vh)| (ObjKey::Handle(kh), Self::from_handle(vh, store)))
                    .collect(),
                _ => Vec::new(),
            },
            Self::Variant(VariantRef::Object(obj)) => (0..obj.len())
                .filter_map(|i| {
                    obj.get_at(i)
                        .map(|(k, vv)| (ObjKey::Slice(k), Self::Variant(vv)))
                })
                .collect(),
            Self::TreeNode(tid, nidx) => {
                let mut entries = Vec::new();
                if let Some(tape) = store.tape(tid) {
                    let nodes = tape.nodes();
                    if let Some(&node) = nodes.get(nidx as usize) {
                        let end = (nidx as usize)
                            .saturating_add(node.n() as usize)
                            .min(nodes.len());
                        let mut cur = nidx as usize + 1;
                        while cur + 1 < end {
                            let kn = nodes[cur];
                            let v_idx = cur + 1;
                            let key = if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                                ObjKey::Slice(tape.raw_bytes(kn).unwrap_or(&[]))
                            } else {
                                let mut dec = Vec::new();
                                let _ = tape.decode_string(kn, &mut dec);
                                ObjKey::Owned(dec)
                            };
                            entries.push((key, Self::from_tree_node(tid, v_idx as u32, store)));
                            cur = tape_next_sibling(nodes, v_idx);
                        }
                    }
                }
                entries
            }
            _ => Vec::new(),
        };
        out.sort_unstable_by(|(ka, _), (kb, _)| cmp_obj_key(ka, kb, store));
        out
    }
}

#[inline]
fn cmp_obj_key(a: &ObjKey<'_>, b: &ObjKey<'_>, store: &VmStore<'_>) -> Ordering {
    let (mut ab, mut bb) = ([0u8; 12], [0u8; 12]);
    let ba = match a {
        ObjKey::Handle(h) => handle_bytes_in(*h, store, &mut ab),
        ObjKey::Slice(s) => s,
        ObjKey::Owned(v) => v.as_slice(),
    };
    let bb = match b {
        ObjKey::Handle(h) => handle_bytes_in(*h, store, &mut bb),
        ObjKey::Slice(s) => s,
        ObjKey::Owned(v) => v.as_slice(),
    };
    ba.cmp(bb)
}

#[inline]
fn cmp_bigint_vs_num(bi: &BigIntVal, other: VmNum<'_>) -> Option<Ordering> {
    match other {
        VmNum::BigInt(b) => Some(bi.cmp_exact(b)),
        VmNum::BigIntOwned(ref b) => Some(bi.cmp_exact(b)),
        VmNum::Float(f) => bi.cmp_f64(f),
        VmNum::Decimal(v, _, s) => Some(if s <= 0 {
            bi.cmp_exact(&dec_to_bigint(v, s))
        } else {
            bi.mul_pow10(s as u32).cmp_exact(&BigIntVal::from_i128(v))
        }),
    }
}

#[inline]
fn cmp_val_num<'a>(a: CmpVal<'a>, b: CmpVal<'a>, store: &'a VmStore<'_>) -> Option<Ordering> {
    if let (CmpVal::Handle(lh), CmpVal::Handle(rh)) = (a, b) {
        if let (Some(x), Some(y)) = (lh.as_i64(), rh.as_i64()) {
            return Some(x.cmp(&y));
        }
        if let (Some(x), Some(y)) = (lh.as_u64(), rh.as_u64()) {
            return Some(x.cmp(&y));
        }
        if let (Some(x), Some(y)) = (lh.as_f64(), rh.as_f64()) {
            return x.partial_cmp(&y);
        }
    }
    match (a.as_num(store)?, b.as_num(store)?) {
        (VmNum::Float(fa), VmNum::Float(fb)) => fa.partial_cmp(&fb),
        (VmNum::Decimal(va, _, sa), VmNum::Decimal(vb, _, sb)) => {
            Some(cmp_decimal128_exact(va, sa, vb, sb))
        }
        (VmNum::Decimal(v, _, s), VmNum::Float(f)) => cmp_decimal_vs_f64(v, s, f),
        (VmNum::Float(f), VmNum::Decimal(v, _, s)) => {
            cmp_decimal_vs_f64(v, s, f).map(Ordering::reverse)
        }
        (VmNum::BigInt(ba), other) => cmp_bigint_vs_num(ba, other),
        (VmNum::BigIntOwned(ref ba), other) => cmp_bigint_vs_num(ba, other),
        (other, VmNum::BigInt(bb)) => cmp_bigint_vs_num(bb, other).map(Ordering::reverse),
        (other, VmNum::BigIntOwned(ref bb)) => cmp_bigint_vs_num(bb, other).map(Ordering::reverse),
    }
}

enum CmpFrame<'a> {
    Array {
        a: ArrCursor<'a>,
        b: ArrCursor<'a>,
        depth: usize,
    },
    Object {
        a_vals: Vec<CmpVal<'a>>,
        b_vals: Vec<CmpVal<'a>>,
        idx: usize,
        depth: usize,
    },
}

/// Unified iterative jq comparison supporting `Arena`, `TreeNode`, and `VariantRef` up to
/// `max_depth`, optional `NaN != NaN` (`nan_neq`), node work budget, and `CancelToken` polling.
pub(super) fn cmp_values_jq(
    a: ValueHandle,
    b: ValueHandle,
    store: &VmStore<'_>,
    max_depth: usize,
    nan_neq: bool,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<Option<Ordering>, &'static str> {
    if a == b
        && !matches!(
            a.tag(),
            ValueTag::Float
                | ValueTag::ArenaArr
                | ValueTag::ArenaObj
                | ValueTag::TreeNode
                | ValueTag::VariantRef
        )
    {
        return Ok(Some(Ordering::Equal));
    }
    let (mut cur_a, mut cur_b) = (CmpVal::from_handle(a, store), CmpVal::from_handle(b, store));
    let (mut stack, mut depth, mut work): (Vec<CmpFrame<'_>>, usize, usize) = (Vec::new(), 0, 0);
    let deep_err = if nan_neq {
        "Equality check too deep"
    } else {
        "Comparison too deep"
    };
    loop {
        work = work.saturating_add(1);
        if work > work_limit {
            return Err("Comparison work budget exceeded");
        }
        if (work & 255) == 0 && cancel.is_some_and(CancelToken::is_cancelled) {
            return Err("cancelled");
        }
        let (ra, rb) = (cur_a.jq_rank(store), cur_b.jq_rank(store));
        let ord = if ra != rb {
            ra.cmp(&rb)
        } else {
            match ra {
                0..=2 => Ordering::Equal,
                3 => match cmp_val_num(cur_a, cur_b, store) {
                    Some(o) => o,
                    None if nan_neq => return Ok(None),
                    None => {
                        let is_nan = |v: CmpVal<'_>| match v {
                            CmpVal::Handle(h) => h.as_f64().is_some_and(f64::is_nan),
                            CmpVal::Variant(VariantRef::Float64(f)) => f.is_nan(),
                            _ => false,
                        };
                        is_nan(cur_b).cmp(&is_nan(cur_a))
                    }
                },
                4 | 5 => cur_a.cmp_bytes(cur_b, store),
                6 => cur_a
                    .to_temporal()
                    .unwrap_or((0, 0))
                    .cmp(&cur_b.to_temporal().unwrap_or((0, 0))),
                7 => {
                    if depth >= max_depth {
                        return Err(deep_err);
                    }
                    let (mut ca, mut cb) = (
                        ArrCursor::from_val(cur_a, store),
                        ArrCursor::from_val(cur_b, store),
                    );
                    if nan_neq
                        && let (
                            ArrCursor::Indexed { len: la, .. },
                            ArrCursor::Indexed { len: lb, .. },
                        ) = (&ca, &cb)
                        && la != lb
                    {
                        return Ok(Some(la.cmp(lb)));
                    }
                    match (ca.next(store), cb.next(store)) {
                        (Some(ea), Some(eb)) => {
                            depth += 1;
                            stack.push(CmpFrame::Array {
                                a: ca,
                                b: cb,
                                depth,
                            });
                            (cur_a, cur_b) = (ea, eb);
                            continue;
                        }
                        (None, None) => Ordering::Equal,
                        (None, Some(_)) => Ordering::Less,
                        (Some(_), None) => Ordering::Greater,
                    }
                }
                8 => {
                    if depth >= max_depth {
                        return Err(deep_err);
                    }
                    let (ea, eb) = (
                        cur_a.sorted_object_entries(store),
                        cur_b.sorted_object_entries(store),
                    );
                    if nan_neq && ea.len() != eb.len() {
                        return Ok(Some(ea.len().cmp(&eb.len())));
                    }
                    let key_ord = ea
                        .iter()
                        .zip(&eb)
                        .find_map(|((ka, _), (kb, _))| {
                            let o = cmp_obj_key(ka, kb, store);
                            (o != Ordering::Equal).then_some(o)
                        })
                        .unwrap_or_else(|| ea.len().cmp(&eb.len()));
                    if key_ord != Ordering::Equal || ea.is_empty() {
                        key_ord
                    } else {
                        let a_vals: Vec<_> = ea.into_iter().map(|(_, v)| v).collect();
                        let b_vals: Vec<_> = eb.into_iter().map(|(_, v)| v).collect();
                        let (va0, vb0) = (a_vals[0], b_vals[0]);
                        depth += 1;
                        if a_vals.len() > 1 {
                            stack.push(CmpFrame::Object {
                                a_vals,
                                b_vals,
                                idx: 1,
                                depth,
                            });
                        }
                        (cur_a, cur_b) = (va0, vb0);
                        continue;
                    }
                }
                _ => Ordering::Equal,
            }
        };
        if ord != Ordering::Equal {
            return Ok(Some(ord));
        }
        loop {
            match stack.last_mut() {
                None => return Ok(Some(Ordering::Equal)),
                Some(CmpFrame::Array { a, b, depth: d }) => match (a.next(store), b.next(store)) {
                    (Some(ea), Some(eb)) => {
                        (cur_a, cur_b, depth) = (ea, eb, *d);
                        break;
                    }
                    (None, None) => {
                        stack.pop();
                    }
                    (None, Some(_)) => return Ok(Some(Ordering::Less)),
                    (Some(_), None) => return Ok(Some(Ordering::Greater)),
                },
                Some(CmpFrame::Object {
                    a_vals,
                    b_vals,
                    idx,
                    depth: d,
                }) => {
                    if *idx < a_vals.len() {
                        let i = *idx;
                        *idx += 1;
                        (cur_a, cur_b, depth) = (a_vals[i], b_vals[i], *d);
                        break;
                    }
                    stack.pop();
                }
            }
        }
    }
}

fn eval_vm_gt(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &VmStore<'_>,
    dialect: EvalDialect,
) -> Result<ValueHandle, EngineError> {
    if dialect == EvalDialect::Jq2vl {
        let ord = cmp_values_jq(lhs, rhs, store, MAX_VARIANT_DEPTH, false, usize::MAX, None)
            .ok()
            .flatten()
            .unwrap_or(Ordering::Equal);
        return Ok(ValueHandle::from_bool(ord == Ordering::Greater));
    }
    let (va, vb) = (
        CmpVal::from_handle(lhs, store),
        CmpVal::from_handle(rhs, store),
    );
    if matches!(lhs.tag(), ValueTag::Absent) || matches!(rhs.tag(), ValueTag::Absent) {
        return match dialect {
            EvalDialect::Sql3vl => Ok(ValueHandle::NULL),
            EvalDialect::Sq => Err(EngineError::TypeMismatch("absent operand in strict Gt")),
            EvalDialect::Jq2vl => unreachable!(),
        };
    }
    let (ra, rb) = (va.jq_rank(store), vb.jq_rank(store));
    if ra == 0 || rb == 0 {
        return Ok(if dialect == EvalDialect::Sql3vl {
            ValueHandle::NULL
        } else {
            ValueHandle::from_bool(false)
        });
    }
    let ord = match (ra, rb) {
        (1 | 2, 1 | 2) => Some(ra.cmp(&rb)),
        (3, 3) => cmp_val_num(va, vb, store),
        (4, 4) | (5, 5) => Some(va.cmp_bytes(vb, store)),
        (6, 6) => match (va.to_temporal(), vb.to_temporal()) {
            (Some((ta, xa)), Some((tb, xb))) if ta == tb => Some(xa.cmp(&xb)),
            _ => return Err(EngineError::TypeMismatch("incompatible operands for VM Gt")),
        },
        _ => return Err(EngineError::TypeMismatch("incompatible operands for VM Gt")),
    };
    Ok(ValueHandle::from_bool(ord == Some(Ordering::Greater)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::TimeUnit;

    #[test]
    fn direct_vm_gt_handles_bigints_wide_decimals_timestamps_and_containers() {
        let mut store = VmStore::new(b"");
        let ten_50 = BigIntVal::from_i128(1).mul_pow10(50);
        let ten_49 = BigIntVal::from_i128(1).mul_pow10(49);
        let h50 = store.alloc_bigint(ten_50);
        let h49 = store.alloc_bigint(ten_49);
        let arr50 = store.alloc_array(alloc::vec![h50]);
        let arr49 = store.alloc_array(alloc::vec![h49]);
        assert_eq!(
            eval_vm_gt(arr50, arr49, &store, EvalDialect::Jq2vl).unwrap(),
            ValueHandle::from_bool(true)
        );
        assert_eq!(
            eval_vm_gt(arr49, arr50, &store, EvalDialect::Jq2vl).unwrap(),
            ValueHandle::from_bool(false)
        );

        // Wide negative-scale Decimal vs Int/Decimal under both Jq2vl and Sql3vl.
        let dec_big = store.alloc_decimal128(2, 38, -20); // 2 * 10^20
        let dec_small = store.alloc_decimal128(1, 38, -20); // 1 * 10^20
        assert_eq!(
            eval_vm_gt(dec_big, dec_small, &store, EvalDialect::Sql3vl).unwrap(),
            ValueHandle::from_bool(true)
        );
        assert_eq!(
            eval_vm_gt(
                dec_big,
                ValueHandle::from_i64(i64::MAX),
                &store,
                EvalDialect::Jq2vl
            )
            .unwrap(),
            ValueHandle::from_bool(true)
        );

        // Wide Timestamp64 across Second/Millisecond/Nanosecond units without i64 overflow.
        let ts_sec = ValueHandle::from_timestamp64(20_000_000_000, 0, TimeUnit::Second);
        let ts_ms = ValueHandle::from_timestamp64(19_999_999_999_000, 0, TimeUnit::Millisecond);
        assert_eq!(
            eval_vm_gt(ts_sec, ts_ms, &store, EvalDialect::Sql3vl).unwrap(),
            ValueHandle::from_bool(true)
        );
        assert_eq!(
            eval_vm_gt(ts_ms, ts_sec, &store, EvalDialect::Jq2vl).unwrap(),
            ValueHandle::from_bool(false)
        );

        // Nested object + array comparison under Jq2vl.
        let ka = ValueHandle::try_str_inline(b"a").unwrap();
        let kb = ValueHandle::try_str_inline(b"b").unwrap();
        let o1 = store.alloc_object(alloc::vec![(kb, arr50), (ka, ValueHandle::from_i64(1))]);
        let o2 = store.alloc_object(alloc::vec![(ka, ValueHandle::from_i64(1)), (kb, arr49)]);
        assert_eq!(
            eval_vm_gt(o1, o2, &store, EvalDialect::Jq2vl).unwrap(),
            ValueHandle::from_bool(true)
        );
        assert_eq!(
            eval_vm_gt(o2, o1, &store, EvalDialect::Jq2vl).unwrap(),
            ValueHandle::from_bool(false)
        );
    }

    #[test]
    fn vm_add_overflow_guard_path_depth_limit_and_zero_copy_tree_gt() {
        // 1. BigInt promotion on Int+UInt / Decimal128 overflow is restricted to JqBigInt.
        let mut store = VmStore::new(b"");
        let umax = ValueHandle::from_u64(u64::MAX);
        let one = ValueHandle::from_i64(1);
        assert!(matches!(
            eval_vm_add(one, umax, &mut store, EvalDialect::Sql3vl),
            Err(EngineError::Overflow)
        ));
        assert!(matches!(
            eval_vm_add(one, umax, &mut store, EvalDialect::Sq),
            Err(EngineError::Overflow)
        ));
        assert_eq!(
            eval_vm_add(one, umax, &mut store, EvalDialect::Jq2vl)
                .unwrap()
                .tag(),
            ValueTag::ArenaBigInt
        );

        let dmax = store.alloc_decimal128(i128::MAX, 38, 0);
        let d1 = store.alloc_decimal128(1, 38, 0);
        assert!(matches!(
            eval_vm_add(dmax, d1, &mut store, EvalDialect::Sql3vl),
            Err(EngineError::Overflow)
        ));
        assert_eq!(
            eval_vm_add(dmax, d1, &mut store, EvalDialect::Jq2vl)
                .unwrap()
                .tag(),
            ValueTag::ArenaBigInt
        );

        // 2 & 3. Zero-copy TreeNode comparison & >i128::MAX JSON integer decoding.
        #[cfg(feature = "fmt-json")]
        {
            use crate::model::{TapeSink, TreeTape};

            let j1 = br#"{"b":[1, 200000000000000000000000000000000000000000000],"a":1}"#;
            let j2 = br#"{"a":1,"b":[1, 100000000000000000000000000000000000000000000]}"#;
            let mut s1 = TapeSink::new(j1);
            let rc1 = crate::formats::json::parse(j1, &mut s1).unwrap();
            let t1: TreeTape<'_> = s1.finish(rc1).unwrap();
            let mut s2 = TapeSink::new(j2);
            let rc2 = crate::formats::json::parse(j2, &mut s2).unwrap();
            let t2: TreeTape<'_> = s2.finish(rc2).unwrap();

            let mut zc_store = VmStore::new(b"");
            let tid1 = zc_store.attach_tape(&t1);
            let tid2 = zc_store.attach_tape(&t2);
            let h1 = ValueHandle::from_tree_node(tid1, 0);
            let h2 = ValueHandle::from_tree_node(tid2, 0);
            assert_eq!(
                eval_vm_gt(h1, h2, &zc_store, EvalDialect::Jq2vl).unwrap(),
                ValueHandle::from_bool(true)
            );
            assert_eq!(
                eval_vm_gt(h2, h1, &zc_store, EvalDialect::Jq2vl).unwrap(),
                ValueHandle::from_bool(false)
            );
            assert_eq!(zc_store.arena.len(), 0);

            let big_json = b"100000000000000000000000000000000000000000000000000";
            let mut sb = TapeSink::new(big_json);
            let rcb = crate::formats::json::parse(big_json, &mut sb).unwrap();
            let tb: TreeTape<'_> = sb.finish(rcb).unwrap();
            let mut jq_st = VmStore::new(big_json);
            let bid = jq_st.attach_tape(&tb);
            let bh = jq_st.tree_node_to_handle(bid, 0);
            assert_eq!(bh.tag(), ValueTag::ArenaBigInt);

            let mut sql_st = VmStore::new(big_json);
            sql_st.num_mode = NumMode::SqlStrict;
            let bid2 = sql_st.attach_tape(&tb);
            let fh = sql_st.tree_node_to_handle(bid2, 0);
            assert_eq!(fh.tag(), ValueTag::Float);
            assert!((fh.as_f64().unwrap() - 1e50).abs() < 1e36);
        }

        // 4. Op::PathBegin bumps allocs_since_check and bounds path_marks depth.
        let one_step = alloc::vec![
            Instr::new(Op::PathBegin, 0),
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Ret, 0),
        ];
        let mut check_st = VmStore::new(b"");
        let mut check_state = VmState::new();
        let mut row_in = ValueHandle::NULL;
        let _ = run_vm_with_budget(
            &mut check_st,
            &one_step,
            &mut [],
            &[],
            &mut check_state,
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
        assert_eq!(check_st.allocs_since_check, 1);

        let code = alloc::vec![Instr::new(Op::PathBegin, 0), Instr::new(Op::Jump, 0)];
        let mut lim_st = VmStore::new(b"");
        let mut vm_state = VmState::new();
        let err = run_vm_with_budget(
            &mut lim_st,
            &code,
            &mut [],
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
        );
        assert!(matches!(err, Err(EngineError::InvalidPlan(_))));
    }
}
