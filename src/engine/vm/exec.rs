//! Fork-stack execution loop ([`EvalCtx`], [`ForkFrame`], [`StepResult`]) with bounded steps,
//! bounded stack/fork depth, checked pool indexing, and dialect-accurate `Add`/`Gt`/`Select`/`Iter`.

use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::engine::EngineError;
use crate::ir::{EvalDialect, Instr, Op, on_backtrack};
use crate::model::columnar::hash::cmp_i64_f64;
use crate::model::value::{ArenaSlotKind, ValueArena, ValueHandle, ValueTag};

use super::store::VmStore;

/// Default maximum bytecode steps executed per `run_until_yield` invocation.
pub const DEFAULT_MAX_STEPS: u64 = 10_000_000;
const MAX_STACK_DEPTH: usize = 4096;
const MAX_FORK_DEPTH: usize = 4096;

/// Fork-stack frame using **base-relative integer `saved_sp` offsets**.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForkFrame {
    /// Instruction pointer to resume on backtrack.
    pub pc: usize,
    /// Dual-mode backtrack opcode (`on_backtrack(op)`).
    pub backtrack_opcode: u8,
    /// Base-relative integer offset into the contiguous VM value stack.
    pub saved_sp: u32,
    /// Generator container or branch value preserved across backtracks.
    pub saved_val: ValueHandle,
    /// Next element index for [`Op::Iter`].
    pub next_idx: u32,
}

/// Result of stepping [`EvalCtx::run_until_yield`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepResult {
    /// `Op::Ret` yielded one value for the current row.
    Yield(ValueHandle),
    /// All backtrack branches for the current row are exhausted.
    RowDone,
}

/// Transient per-step execution context with disjoint borrows over [`VmStore`] and stacks.
pub struct EvalCtx<'a, 'src> {
    /// Persistent VM store (`BufferTable` + `ValueArena`).
    pub store: &'a mut VmStore<'src>,
    /// Flat bytecode stream.
    pub code: &'a [Instr],
    /// Lowered constant handles.
    pub consts: &'a [ValueHandle],
    /// Field-name constants.
    pub key_consts: &'a [String],
    /// Contiguous VM value stack.
    pub stack: &'a mut Vec<ValueHandle>,
    /// Backtrack fork stack.
    pub forks: &'a mut Vec<ForkFrame>,
    /// Evaluation dialect.
    pub dialect: EvalDialect,
    /// Maximum bytecode steps permitted before aborting.
    pub max_steps: u64,
}

#[inline]
fn iter_slot_elem(arena: &ValueArena, h: ValueHandle, idx: usize) -> Option<(ValueHandle, bool)> {
    match &arena.slot(h.arena_slot()?)?.kind {
        ArenaSlotKind::Array(v) => v.get(idx).map(|&e| (e, idx + 1 < v.len())),
        ArenaSlotKind::Object(v) => v.get(idx).map(|&(_, e)| (e, idx + 1 < v.len())),
    }
}

impl EvalCtx<'_, '_> {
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

    #[inline]
    fn pop_val(&mut self) -> ValueHandle {
        self.stack.pop().unwrap_or(ValueHandle::NULL)
    }

    #[inline]
    fn push_val(&mut self, v: ValueHandle) -> Result<(), EngineError> {
        Self::push_bounded(
            self.stack,
            v,
            MAX_STACK_DEPTH,
            "VM stack depth limit exceeded",
        )
    }

    #[inline]
    fn push_fork(&mut self, frame: ForkFrame) -> Result<(), EngineError> {
        Self::push_bounded(
            self.forks,
            frame,
            MAX_FORK_DEPTH,
            "VM fork depth limit exceeded",
        )
    }

    #[inline]
    fn key_bytes(&self, arg: u32) -> Result<&[u8], EngineError> {
        self.key_consts
            .get(arg as usize)
            .map(String::as_bytes)
            .ok_or(EngineError::InvalidPlan("VM key index out of bounds"))
    }

    /// Steps the VM from `(pc, backtracking)` until `Op::Ret` yields or all branches unwind.
    pub fn run_until_yield(
        &mut self,
        mut pc: usize,
        mut backtracking: bool,
        row_input: ValueHandle,
    ) -> Result<StepResult, EngineError> {
        let mut steps = 0u64;
        loop {
            if steps >= self.max_steps {
                return Err(EngineError::InvalidPlan("VM step limit exceeded"));
            }
            steps += 1;
            if backtracking {
                let Some(mut f) = self.forks.pop() else {
                    return Ok(StepResult::RowDone);
                };
                self.stack.truncate(f.saved_sp as usize);
                if f.backtrack_opcode == on_backtrack(Op::Iter) {
                    if let Some((elem, more)) =
                        iter_slot_elem(&self.store.arena, f.saved_val, f.next_idx as usize)
                    {
                        if more {
                            f.next_idx += 1;
                            self.push_fork(f)?;
                        }
                        self.push_val(elem)?;
                        (pc, backtracking) = (f.pc + 1, false);
                    }
                } else if f.backtrack_opcode == on_backtrack(Op::Comma) {
                    self.push_val(f.saved_val)?;
                    (pc, backtracking) = (f.pc, false);
                }
                continue;
            }
            let Some(&instr) = self.code.get(pc) else {
                backtracking = true;
                continue;
            };
            match instr.op {
                Op::PushConst => {
                    let &c = self
                        .consts
                        .get(instr.arg as usize)
                        .ok_or(EngineError::InvalidPlan("VM const index out of bounds"))?;
                    self.push_val(c)?;
                }
                Op::LoadInput => {
                    self.store.mark_shared(row_input);
                    self.push_val(row_input)?;
                }
                Op::Field => {
                    let top = self.pop_val();
                    let kb = self.key_bytes(instr.arg)?;
                    let missing = if self.dialect == EvalDialect::Sq {
                        ValueHandle::ABSENT
                    } else {
                        ValueHandle::NULL
                    };
                    let found = top
                        .arena_slot()
                        .and_then(|s| self.store.arena.slot(s))
                        .and_then(|s| match &s.kind {
                            ArenaSlotKind::Object(es) => es
                                .iter()
                                .find(|(k, _)| self.store.str_bytes(k) == kb)
                                .map(|&(_, v)| v),
                            _ => None,
                        })
                        .unwrap_or(missing);
                    self.push_val(found)?;
                }
                Op::Iter => {
                    let top = self.pop_val();
                    let Some((first, more)) = iter_slot_elem(&self.store.arena, top, 0) else {
                        backtracking = true;
                        continue;
                    };
                    if more {
                        self.store.mark_shared(top);
                        self.push_fork(ForkFrame {
                            pc,
                            backtrack_opcode: on_backtrack(Op::Iter),
                            saved_sp: self.stack.len() as u32,
                            saved_val: top,
                            next_idx: 1,
                        })?;
                    }
                    self.push_val(first)?;
                }
                Op::Comma => {
                    let top = self.pop_val();
                    self.store.mark_shared(top);
                    self.push_fork(ForkFrame {
                        pc: instr.arg as usize,
                        backtrack_opcode: on_backtrack(Op::Comma),
                        saved_sp: self.stack.len() as u32,
                        saved_val: top,
                        next_idx: 0,
                    })?;
                    self.push_val(top)?;
                }
                Op::Add | Op::Gt => {
                    let (rhs, lhs) = (self.pop_val(), self.pop_val());
                    let res = if instr.op == Op::Add {
                        eval_vm_add(lhs, rhs, self.store, self.dialect)?
                    } else {
                        eval_vm_gt(lhs, rhs, self.store, self.dialect)?
                    };
                    self.push_val(res)?;
                }
                Op::Select => {
                    let cond = self.pop_val();
                    let truthy = match self.dialect {
                        EvalDialect::Jq2vl => {
                            !matches!(cond.tag(), ValueTag::Null | ValueTag::Absent)
                                && cond.as_bool() != Some(false)
                        }
                        EvalDialect::Sql3vl | EvalDialect::Sq => match cond.tag() {
                            ValueTag::Null | ValueTag::Absent => false,
                            ValueTag::Bool => cond.as_bool().unwrap_or(false),
                            _ => {
                                return Err(EngineError::TypeMismatch(
                                    "VM Select condition must be Bool or nullish",
                                ));
                            }
                        },
                    };
                    if !truthy {
                        backtracking = true;
                        continue;
                    }
                }
                Op::SetField => {
                    let (new_val, obj) = (self.pop_val(), self.pop_val());
                    let kb = self.key_bytes(instr.arg)?.to_vec();
                    let key = self.store.alloc_owned_str(&kb);
                    let out = match obj.arena_slot() {
                        Some(slot) if obj.tag() == ValueTag::ArenaObj => {
                            self.store.set_object_field(slot, key, new_val)
                        }
                        _ => obj,
                    };
                    self.push_val(out)?;
                }
                Op::Dup => {
                    let top = self.stack.last().copied().unwrap_or(ValueHandle::NULL);
                    self.store.mark_shared(top);
                    self.push_val(top)?;
                }
                Op::Jump => {
                    pc = instr.arg as usize;
                    continue;
                }
                Op::Ret => return Ok(StepResult::Yield(self.pop_val())),
            }
            pc += 1;
        }
    }
}

fn eval_vm_add(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &mut VmStore<'_>,
    dialect: EvalDialect,
) -> Result<ValueHandle, EngineError> {
    let (lt, rt) = (lhs.tag(), rhs.tag());
    let (ln, rn) = (
        matches!(lt, ValueTag::Null | ValueTag::Absent),
        matches!(rt, ValueTag::Null | ValueTag::Absent),
    );
    if ln || rn {
        return match dialect {
            EvalDialect::Jq2vl => Ok(if ln {
                if rt == ValueTag::Absent {
                    ValueHandle::NULL
                } else {
                    rhs
                }
            } else {
                lhs
            }),
            EvalDialect::Sq if lt == ValueTag::Absent || rt == ValueTag::Absent => {
                Err(EngineError::TypeMismatch("absent operand in strict Add"))
            }
            _ => Ok(ValueHandle::NULL),
        };
    }
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        return match a.checked_add(b) {
            Some(s) => Ok(ValueHandle::from_i64(s)),
            None if dialect == EvalDialect::Jq2vl => Ok(ValueHandle::from_f64(a as f64 + b as f64)),
            None => Err(EngineError::TypeMismatch("VM integer addition overflow")),
        };
    }
    let to_f = |h: ValueHandle| h.as_f64().or_else(|| h.as_i64().map(|v| v as f64));
    if let (Some(a), Some(b)) = (to_f(lhs), to_f(rhs)) {
        return Ok(ValueHandle::from_f64(a + b));
    }
    if dialect == EvalDialect::Jq2vl
        && matches!(lt, ValueTag::StrInline | ValueTag::StrSpan)
        && matches!(rt, ValueTag::StrInline | ValueTag::StrSpan)
    {
        let mut combined = store.str_bytes(&lhs).to_vec();
        combined.extend_from_slice(store.str_bytes(&rhs));
        return Ok(store.alloc_owned_str(&combined));
    }
    Err(EngineError::TypeMismatch(
        "incompatible operands for VM Add",
    ))
}

const fn jq_handle_rank(h: ValueHandle) -> u8 {
    match h.tag() {
        ValueTag::Null | ValueTag::Absent => 0,
        ValueTag::Bool => 1 + matches!(h.as_bool(), Some(true)) as u8,
        ValueTag::Int | ValueTag::Float => 3,
        ValueTag::StrInline | ValueTag::StrSpan => 4,
        ValueTag::BytesInline | ValueTag::BytesSpan => 5,
        ValueTag::ArenaArr => 6,
        ValueTag::ArenaObj => 7,
    }
}

fn cmp_vm_num(lhs: ValueHandle, rhs: ValueHandle) -> Option<Ordering> {
    match (lhs.as_i64(), rhs.as_i64(), lhs.as_f64(), rhs.as_f64()) {
        (Some(a), Some(b), _, _) => Some(a.cmp(&b)),
        (_, _, Some(a), Some(b)) => a.partial_cmp(&b),
        (Some(a), _, _, Some(b)) => cmp_i64_f64(a, b),
        (_, Some(b), Some(a), _) => cmp_i64_f64(b, a).map(Ordering::reverse),
        _ => None,
    }
}

fn eval_vm_gt(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &VmStore<'_>,
    dialect: EvalDialect,
) -> Result<ValueHandle, EngineError> {
    if dialect == EvalDialect::Jq2vl {
        let (ra, rb) = (jq_handle_rank(lhs), jq_handle_rank(rhs));
        let gt = match (ra.cmp(&rb), ra) {
            (Ordering::Greater, _) => true,
            (Ordering::Less, _) => false,
            (Ordering::Equal, 3) => cmp_vm_num(lhs, rhs).map_or_else(
                || !lhs.as_f64().is_some_and(f64::is_nan) && rhs.as_f64().is_some_and(f64::is_nan),
                |o| o == Ordering::Greater,
            ),
            (Ordering::Equal, 4 | 5) => store.str_bytes(&lhs) > store.str_bytes(&rhs),
            _ => false,
        };
        return Ok(ValueHandle::from_bool(gt));
    }
    let (lt, rt) = (lhs.tag(), rhs.tag());
    if matches!(lt, ValueTag::Null | ValueTag::Absent)
        || matches!(rt, ValueTag::Null | ValueTag::Absent)
    {
        return match dialect {
            EvalDialect::Sql3vl => Ok(ValueHandle::NULL),
            EvalDialect::Sq if lt == ValueTag::Absent || rt == ValueTag::Absent => {
                Err(EngineError::TypeMismatch("absent operand in strict Gt"))
            }
            _ => Ok(ValueHandle::from_bool(false)),
        };
    }
    let res = if let Some(ord) = cmp_vm_num(lhs, rhs) {
        ord == Ordering::Greater
    } else if matches!(lt, ValueTag::Int | ValueTag::Float)
        && matches!(rt, ValueTag::Int | ValueTag::Float)
    {
        false
    } else if let (Some(a), Some(b)) = (lhs.as_bool(), rhs.as_bool()) {
        a & !b
    } else if matches!(lt, ValueTag::StrInline | ValueTag::StrSpan)
        && matches!(rt, ValueTag::StrInline | ValueTag::StrSpan)
    {
        store.str_bytes(&lhs) > store.str_bytes(&rhs)
    } else {
        return Err(EngineError::TypeMismatch("incompatible operands for VM Gt"));
    };
    Ok(ValueHandle::from_bool(res))
}
