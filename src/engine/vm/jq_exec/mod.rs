//! Full resumable fork-stack jq 1.8.2 bytecode executor (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

mod cold;
mod lens;
mod session;

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::engine::EngineError;
use crate::engine::budget::MemoryReservation;
use crate::host::{CancelToken, Clock};
use crate::ir::{
    ACC_STEP_BACKTRACK, ErrorMode, JqBinOp, JqEmbedSpec, JqProgram, LogicMode, Op, STEP_OPT,
};
use crate::model::NodeKind;

use super::exec::{DEFAULT_MAX_STEPS, STACK_EMPTY};
use super::jq::{format_json_short, is_truthy};
use super::store::{JsonParseHook, VmStore};
use super::value::{ArenaSlotKind as ASK, ValueHandle as VH, ValueHandle, ValueTag as VT};

use cold::eval_err;
use session::ForkKind;
pub use session::{JqSession, eval_jq_program};

const BUDGET_ALLOC_INTERVAL: u32 = 256;
const MAX_ACC_HEAP: usize = 65_536;
const LENS_WRITTEN: u8 = 0;
const LENS_DELETED: u8 = 1;
const LENS_NOOP: u8 = 2;

/// Result of stepping a resumable [`JqSession`] up to `max_yield` outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YieldStop {
    /// Output buffer reached `max_yield`; VM cursor and fork stack remain suspended mid-row.
    BatchFull,
    /// All backtrack branches for the current row are exhausted.
    RowDone,
}

/// Resource limits and exit-status configuration for [`eval_jq_program`].
#[derive(Debug, Clone, Copy)]
pub struct JqRunConfig {
    /// Maximum bytecode instructions executed before aborting with [`JqEvalErrorKind::Budget`].
    pub max_steps: u64,
    /// Maximum VM heap/scratch bytes (`0` disables byte ceiling).
    pub max_mem_bytes: usize,
    /// Maximum value-stack depth.
    pub max_stack_depth: usize,
    /// Maximum fork-stack depth.
    pub max_fork_depth: usize,
    /// Maximum function call depth.
    pub max_call_depth: usize,
    /// Compute jq `--exit-status` (`0` truthy, `1` false/null, `4` no output, `5` error).
    pub exit_status: bool,
}

impl Default for JqRunConfig {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            max_mem_bytes: 64 * 1024 * 1024,
            max_stack_depth: 4096,
            max_fork_depth: 8192,
            max_call_depth: 1024,
            exit_status: false,
        }
    }
}

/// Callback interface enabling jq `~lang{...}` embeds to invoke external query engines.
pub trait JqEmbedHook {
    /// Evaluates embedded query `spec` against `input` (and optional `arg2` bindings).
    fn eval_embed(
        &mut self,
        spec: &JqEmbedSpec,
        input: ValueHandle,
        arg2: Option<ValueHandle>,
        store: &mut VmStore<'_>,
    ) -> Result<Vec<ValueHandle>, String>;
}

/// Dynamic `modulemeta/0` lookup callback resolving a module name into JSON metadata text.
pub type ModuleMetaHook<'a> = &'a dyn Fn(&str) -> Result<String, String>;

/// Explicit runtime capabilities injected into jq evaluation (zero ambient OS access).
pub struct JqRuntimeHooks<'a> {
    /// Optional monotonic/wall clock backing `now/0`.
    pub clock: Option<&'a dyn Clock>,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a dyn CancelToken>,
    /// Explicit environment variable map exposed as `$ENV`.
    pub env: BTreeMap<String, String>,
    /// Explicit external variable bindings (`--arg`, `--argjson`, etc.).
    pub vars: BTreeMap<String, ValueHandle>,
    /// Additional input values consumed by `input/0` and `inputs/0`.
    pub extra_inputs: Vec<ValueHandle>,
    /// Input filename exposed as `$FILENAME` and `input_filename/0`.
    pub input_filename: Option<String>,
    /// Current 1-based input line number exposed as `input_line_number/0`.
    pub input_line_number: i64,
    /// Zero-based document index exposed as `$DOCINDEX`.
    pub doc_index: i64,
    /// Zero-based file index exposed as `$FILEINDEX`.
    pub file_index: i64,
    /// Optional `~lang{...}` embed execution hook.
    pub embed_hook: Option<&'a mut dyn JqEmbedHook>,
    /// Optional dynamic `modulemeta/0` lookup hook resolving a module name into JSON text.
    pub modulemeta_hook: Option<ModuleMetaHook<'a>>,
    /// Optional strict RFC 8259 JSON parse hook (`fromjson`, `modulemeta`, module data imports).
    pub json_parse: Option<&'a dyn JsonParseHook>,
    /// Optional `sq` host bridge for CST `doc update`, windows, PEG, and raw document metadata.
    pub sq_host: Option<&'a mut dyn super::sq::SqHostHook>,
    /// Captured `debug` / `stderr` output lines.
    pub debug_out: Vec<String>,
}

impl Default for JqRuntimeHooks<'_> {
    fn default() -> Self {
        Self {
            clock: None,
            cancel: None,
            env: BTreeMap::new(),
            vars: BTreeMap::new(),
            extra_inputs: Vec::new(),
            input_filename: None,
            input_line_number: 1,
            doc_index: 0,
            file_index: 0,
            embed_hook: None,
            modulemeta_hook: None,
            json_parse: None,
            sq_host: None,
            debug_out: Vec::new(),
        }
    }
}

/// Classification of a jq runtime error.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum JqEvalErrorKind {
    /// Catchable jq user error (`error(...)`, type error, division by zero).
    Runtime,
    /// Uncatchable step budget exhaustion.
    Budget,
    /// Uncatchable memory budget exhaustion.
    Memory,
    /// Uncatchable cooperative cancellation via [`CancelToken`].
    Cancelled,
    /// Uncatchable stack / fork / call depth overflow.
    Depth,
    /// Clean or error termination triggered by `halt` / `halt_error(n)`.
    Halt(i32),
}

/// Runtime error produced by [`eval_jq_program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JqEvalError {
    /// Error classification.
    pub kind: JqEvalErrorKind,
    /// Human-readable error message.
    pub message: String,
    /// Corresponding jq exit code (`0..=5` or explicit `halt_error(n)` code).
    pub exit_code: i32,
}

impl fmt::Display for JqEvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "jq: error: {}", self.message)
    }
}
impl core::error::Error for JqEvalError {}

impl JqEvalError {
    pub(crate) fn to_engine_error(&self) -> EngineError {
        use JqEvalErrorKind as K;
        match self.kind {
            K::Cancelled => EngineError::Cancelled,
            K::Memory => EngineError::OutOfMemory,
            K::Budget | K::Depth | K::Halt(_) => {
                EngineError::InvalidPlan("VM execution limit exceeded")
            }
            K::Runtime if self.message.contains("overflow") => EngineError::Overflow,
            K::Runtime
                if self.message.contains("division by zero")
                    || self.message.contains("divisor is zero") =>
            {
                EngineError::DivisionByZero
            }
            K::Runtime => EngineError::TypeMismatch("VM runtime error"),
        }
    }
}

/// Complete result of evaluating a [`JqProgram`] on one input value.
#[derive(Debug, Clone)]
pub struct JqRunOutcome {
    /// All output values yielded before completion or error.
    pub outputs: Vec<ValueHandle>,
    /// Classified jq exit code (`0..=5` or explicit `halt_error(n)` code).
    pub exit_code: i32,
    /// Terminal runtime error (if execution stopped with an uncaught error or resource limit).
    pub error: Option<JqEvalError>,
    /// Total bytecode steps executed.
    pub steps: u64,
    /// `true` when execution terminated via `halt` or `halt_error(n)`.
    pub halted: bool,
}

#[inline]
fn in_range_i64(cur: i64, to: i64, by: i64) -> bool {
    by != 0 && if by > 0 { cur < to } else { cur > to }
}

struct JqVm<'s, 'p, 'prog, 'h, 'src> {
    prog: &'prog JqProgram,
    s: &'s mut JqSession<'p>,
    store: &'s mut VmStore<'src>,
    cfg: JqRunConfig,
    hooks: &'s mut JqRuntimeHooks<'h>,
}

impl<'prog> JqVm<'_, '_, 'prog, '_, '_> {
    #[inline]
    fn key_str(&self, imm: u32) -> &'prog str {
        self.prog
            .key_consts
            .get(imm as usize)
            .map_or("", String::as_str)
    }

    #[inline]
    fn short(&self, h: VH) -> String {
        format_json_short(h, self.store)
    }

    #[inline]
    fn pop2(&mut self) -> (VH, VH) {
        (self.pop_val(), self.pop_val())
    }

    #[inline]
    fn push_val_prov(&mut self, v: VH, prov: u32) -> Result<(), JqEvalError> {
        let s = &mut self.s.st;
        if s.val_depth as usize >= self.cfg.max_stack_depth {
            return Err(eval_err(
                JqEvalErrorKind::Depth,
                "VM stack depth limit exceeded",
            ));
        }
        let idx = s.vals.len() as u32;
        s.vals.push((v, s.val_top, prov));
        (s.val_top, s.val_depth) = (idx, s.val_depth + 1);
        Ok(())
    }

    #[inline]
    fn push_val(&mut self, v: VH) -> Result<(), JqEvalError> {
        let p = self.next_prov();
        self.push_val_prov(v, p)
    }

    #[inline]
    fn pop_val_prov(&mut self) -> (VH, u32) {
        let s = &mut self.s.st;
        let idx = s.val_top;
        if idx == STACK_EMPTY {
            return (VH::NULL, 0);
        }
        let (v, prev, prov) = s.vals[idx as usize];
        (s.val_top, s.val_depth) = (prev, s.val_depth.saturating_sub(1));
        if idx as usize + 1 == s.vals.len() && idx >= s.forks.last().map_or(0, |f| f.1.val.2) {
            s.vals.pop();
        }
        (v, prov)
    }

    #[inline]
    fn pop_val(&mut self) -> VH {
        self.pop_val_prov().0
    }

    #[inline]
    fn peek_val_prov(&self, below: usize) -> (VH, u32) {
        let mut cur = self.s.st.val_top;
        for _ in 0..below {
            if cur == STACK_EMPTY {
                return (VH::NULL, 0);
            }
            cur = self.s.st.vals[cur as usize].1;
        }
        if cur == STACK_EMPTY {
            (VH::NULL, 0)
        } else {
            let (v, _, p) = self.s.st.vals[cur as usize];
            (v, p)
        }
    }

    #[inline]
    fn env_up(&self, hops: usize) -> u32 {
        let mut id = self.s.st.cur_env;
        for _ in 0..hops {
            match self.s.st.envs.get(id as usize) {
                Some(ef) if ef.parent != STACK_EMPTY => id = ef.parent,
                _ => break,
            }
        }
        id
    }

    #[inline]
    fn set_local(&mut self, slot: u16, val: VH, prov: u32) {
        let env = &mut self.s.st.envs[self.s.st.cur_env as usize];
        if (slot as usize) < env.locals.len() {
            env.locals[slot as usize] = val;
            env.local_provs[slot as usize] = prov;
        } else {
            self.grow_locals_and_set(slot, val, prov);
        }
    }

    #[inline]
    fn get_local_prov(&self, env_id: u32, slot: u16) -> (VH, u32) {
        self.s
            .st
            .envs
            .get(env_id as usize)
            .map_or((VH::NULL, 0), |e| {
                (
                    e.locals.get(slot as usize).copied().unwrap_or(VH::NULL),
                    e.local_provs.get(slot as usize).copied().unwrap_or(0),
                )
            })
    }

    #[inline]
    fn set_acc(&mut self, reg_a: u16, val: VH, prov: u32) -> Result<(), JqEvalError> {
        let abs = self.s.st.envs[self.s.st.cur_env as usize].acc_base as usize + reg_a as usize;
        if let Some(slot) = self.s.st.acc_heap.get_mut(abs) {
            *slot = (val, prov);
            Ok(())
        } else {
            self.grow_acc_and_set(abs, val, prov)
        }
    }

    #[inline]
    fn get_acc_prov(&self, reg_a: u16) -> (VH, u32) {
        let abs = self.s.st.envs[self.s.st.cur_env as usize].acc_base as usize + reg_a as usize;
        self.s
            .st
            .acc_heap
            .get(abs)
            .copied()
            .unwrap_or((VH::NULL, 0))
    }

    #[inline]
    fn array_slot_len(&self, slot: u32) -> usize {
        match self.store.arena.slot(slot).map(|s| &s.kind) {
            Some(ASK::Array(v)) => v.len(),
            _ => 0,
        }
    }

    #[inline]
    fn step_tree_elem(&mut self, tid: u32, cur: u32, end: u32) -> Option<(u32, VH)> {
        let fast = self.store.tape_view(tid).and_then(|tv| {
            let node = *tv.nodes.get(cur as usize).filter(|_| cur < end)?;
            let nxt = cur.saturating_add(if node.is_container() {
                node.n().max(1)
            } else {
                1
            });
            let h = if node.is_container() {
                Some(VH::from_tree_node(tid, cur))
            } else {
                tv.decode_scalar_inline(node)
            };
            Some((nxt, h))
        })?;
        Some((
            fast.0,
            fast.1
                .unwrap_or_else(|| self.store.tree_node_to_handle(tid, cur)),
        ))
    }

    #[inline]
    fn lookup_obj_field_fast(
        &mut self,
        target: VH,
        kb: &[u8],
        missing: VH,
        sq_mode: bool,
    ) -> Option<VH> {
        if let Some((tid, nidx)) = target.as_tree_node() {
            let res = if let Some(tv) = self.store.tape_view(tid) {
                match tv.nodes.get(nidx as usize).and_then(|n| n.kind()) {
                    Some(NodeKind::Object) => match tv.field_node(nidx, kb) {
                        None => return Some(missing),
                        Some(vi) if sq_mode => return Some(VH::from_tree_node(tid, vi)),
                        Some(vi) => {
                            let vn = tv.nodes[vi as usize];
                            if vn.is_container() {
                                return Some(VH::from_tree_node(tid, vi));
                            }
                            if let Some(h) = tv.decode_scalar_inline(vn) {
                                return Some(h);
                            }
                            Ok(vi)
                        }
                    },
                    Some(NodeKind::Document | NodeKind::Element) => Err(true),
                    Some(NodeKind::Null) | None => return Some(missing),
                    _ => return None,
                }
            } else {
                return Some(missing);
            };
            return match res {
                Ok(vi) => Some(self.store.tree_node_to_handle(tid, vi)),
                Err(_) => self.lookup_markup_field_slow(tid, nidx, kb, missing),
            };
        }
        if target.tag() == VT::ArenaObj {
            return Some(
                self.store
                    .get_object_field(target.arena_slot().unwrap(), kb)
                    .unwrap_or(missing),
            );
        }
        self.lookup_obj_field_slow(target, kb, missing)
    }

    #[inline]
    fn exec_field(
        &mut self,
        imm32: u32,
        opt: bool,
        missing: VH,
    ) -> Result<Option<usize>, JqEvalError> {
        let (target, target_prov) = self.pop_val_prov();
        let kb = self.key_str(imm32).as_bytes();
        if self.path_active() && !self.check_path_target(target, target_prov) {
            return Ok(Some(self.throw_invalid_path_field(imm32, kb, target)?));
        }
        let sq_mode = self.prog.dialect == crate::ir::EvalDialect::Sq;
        let val_opt = self.lookup_obj_field_fast(target, kb, missing, sq_mode);
        let Some(v) = val_opt else {
            if opt {
                if missing == VH::ABSENT {
                    self.push_val_prov(VH::ABSENT, 0)?;
                    return Ok(None);
                }
                return Ok(Some(usize::MAX));
            }
            return Ok(Some(self.throw_cannot_index_str(target, imm32, kb)?));
        };
        let child_prov = if self.s.uses_path {
            self.record_field_path(imm32, kb, target_prov, v)?
        } else {
            0
        };
        self.push_val_prov(v, child_prov)?;
        Ok(None)
    }

    #[inline(never)]
    fn exec_select_field(
        &mut self,
        instr: crate::ir::Instr,
        dcfg: crate::ir::DialectConfig,
        missing: VH,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        let target = self.peek_val_prov(0).0;
        let kb = self.key_str(instr.imm32).as_bytes();
        let Some(fv) = self.lookup_obj_field_fast(target, kb, missing, false) else {
            return Ok(Some((
                self.throw_cannot_index_str(target, instr.imm32, kb)?,
                false,
            )));
        };
        let keep = if instr.flags == 0xFF {
            is_truthy(fv, self.store)
        } else {
            let rhs = self
                .s
                .consts
                .get(instr.reg_a as usize)
                .copied()
                .unwrap_or(VH::NULL);
            let bop = JqBinOp::from_u8(instr.flags).unwrap_or(JqBinOp::Eq);
            if dcfg.logic == LogicMode::Jq2vl
                && let Some(res) = try_fast_jq_binop(bop, fv, rhs)
            {
                res.as_bool().unwrap_or(false)
            } else {
                match self.exec_select_field_slow(bop, fv, rhs, dcfg)? {
                    Ok(k) => k,
                    Err(npc) => return Ok(Some((npc, false))),
                }
            }
        };
        if !keep {
            let _ = self.pop_val();
            return Ok(Some((0, true)));
        }
        Ok(None)
    }

    fn step_yield(
        &mut self,
        row_input: &mut VH,
        outputs: &mut Vec<VH>,
        max_yield: usize,
        mut resv: Option<&mut MemoryReservation>,
        extra_gc: &mut [VH],
    ) -> Result<YieldStop, JqEvalError> {
        let dcfg = self.prog.dialect.config();
        let missing = if dcfg.err_mode == ErrorMode::ErrorOnAbsent {
            VH::ABSENT
        } else {
            VH::NULL
        };
        self.store.num_mode = dcfg.num_mode;
        let (mut pc, mut bt) = (self.s.st.pc, self.s.st.backtracking);

        if self.hooks.cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(eval_err(JqEvalErrorKind::Cancelled, "cancelled"));
        }
        let mut vm_steps = self.s.st.steps;
        let mut next_poll = vm_steps.saturating_add(256).min(self.cfg.max_steps);

        loop {
            if vm_steps >= next_poll {
                next_poll = self.poll_budget_and_mem(
                    vm_steps,
                    row_input,
                    outputs,
                    resv.as_deref_mut(),
                    extra_gc,
                )?;
            }
            vm_steps += 1;

            if bt {
                self.s.st.steps = vm_steps;
                match self.backtrack_step()? {
                    None => {
                        (self.s.st.pc, self.s.st.backtracking) = (pc, true);
                        return Ok(YieldStop::RowDone);
                    }
                    Some((npc, nbt)) => {
                        vm_steps = self.s.st.steps;
                        (pc, bt) = (npc, nbt);
                    }
                }
                continue;
            }
            let Some(&instr) = self.prog.code.get(pc) else {
                bt = true;
                continue;
            };
            let opt = (instr.flags & STEP_OPT) != 0;
            let mut need_mem = false;

            match instr.op {
                Op::PushConst | Op::LoadInput | Op::Dup | Op::Pick => {
                    let (v, p) = match instr.op {
                        Op::PushConst => (
                            self.s
                                .consts
                                .get(instr.imm32 as usize)
                                .copied()
                                .unwrap_or(VH::NULL),
                            self.next_prov(),
                        ),
                        Op::LoadInput => (*row_input, 1),
                        Op::Dup => self.peek_val_prov(0),
                        _ => self.peek_val_prov(instr.reg_a as usize),
                    };
                    self.store.mark_shared(v);
                    self.push_val_prov(v, p)?;
                }
                Op::Pop => {
                    let _ = self.pop_val();
                }
                Op::Swap => {
                    let (a, ap) = self.pop_val_prov();
                    let (b, bp) = self.pop_val_prov();
                    self.push_val_prov(a, ap)?;
                    self.push_val_prov(b, bp)?;
                }
                Op::Empty => {
                    bt = true;
                    continue;
                }
                Op::Jump => {
                    pc = instr.imm32 as usize;
                    continue;
                }
                Op::JumpIfFalse | Op::JumpIfTrue | Op::Select => {
                    let c = self.pop_val();
                    let ok = if dcfg.logic == LogicMode::Jq2vl {
                        is_truthy(c, self.store)
                    } else {
                        match self.exec_bool_dialect_cond(c, dcfg.logic)? {
                            Ok(b) => b,
                            Err(npc) => {
                                pc = npc;
                                continue;
                            }
                        }
                    };
                    if instr.op == Op::Select {
                        if !ok {
                            bt = true;
                            continue;
                        }
                    } else if ok == (instr.op == Op::JumpIfTrue) {
                        pc = instr.imm32 as usize;
                        continue;
                    }
                }
                Op::Comma => {
                    let (top, tp) = self.pop_val_prov();
                    self.store.mark_shared(top);
                    self.push_fork(ForkKind::Comma(instr.imm32 as usize, top, tp))?;
                    self.push_val_prov(top, tp)?;
                }
                Op::Ret => {
                    let v = self.pop_val();
                    self.store.mark_shared(v);
                    outputs.push(v);
                    bt = true;
                    if outputs.len() >= max_yield {
                        self.s.st.steps = vm_steps;
                        (self.s.st.pc, self.s.st.backtracking) = (pc, true);
                        return Ok(YieldStop::BatchFull);
                    }
                    continue;
                }
                Op::BinOp | Op::Add | Op::Gt => {
                    let (rhs, lhs) = self.pop2();
                    let op = match instr.op {
                        Op::Add => JqBinOp::Add,
                        Op::Gt => JqBinOp::Gt,
                        _ => JqBinOp::from_u8(instr.flags).unwrap_or(JqBinOp::Add),
                    };
                    if dcfg.logic == LogicMode::Jq2vl
                        && let Some(fast) = try_fast_jq_binop(op, lhs, rhs)
                    {
                        self.push_val(fast)?;
                        pc += 1;
                        continue;
                    }
                    self.s.st.steps = vm_steps;
                    let jumped = self.exec_binop_slow(op, lhs, rhs, dcfg)?;
                    vm_steps = self.s.st.steps;
                    if let Some(npc) = jumped {
                        pc = npc;
                        continue;
                    }
                    need_mem = true;
                }
                Op::Neg | Op::Not => {
                    let x = self.pop_val();
                    if instr.op == Op::Not && dcfg.logic == LogicMode::Jq2vl {
                        self.push_val(VH::from_bool(!is_truthy(x, self.store)))?;
                    } else if let Some(npc) =
                        self.exec_neg_or_not_slow(instr.op == Op::Neg, x, dcfg)?
                    {
                        pc = npc;
                        continue;
                    }
                }
                Op::Field => {
                    if let Some(npc) = self.exec_field(instr.imm32, opt, missing)? {
                        if npc == usize::MAX {
                            bt = true;
                        } else {
                            pc = npc;
                        }
                        continue;
                    }
                }
                Op::Index => {
                    self.s.st.steps = vm_steps;
                    let jumped = self.exec_index(pc, opt, missing)?;
                    vm_steps = self.s.st.steps;
                    if let Some((npc, nbt)) = jumped {
                        (pc, bt) = (npc, nbt);
                        continue;
                    }
                }
                Op::Iter | Op::JqIter => {
                    let (top, top_prov) = self.pop_val_prov();
                    if !self.s.uses_path
                        && let Some((tid, nidx)) = top.as_tree_node()
                        && let Some(end) = self.store.tape_view(tid).and_then(|tv| {
                            let cn = *tv.nodes.get(nidx as usize)?;
                            (cn.kind() == Some(NodeKind::Array))
                                .then(|| nidx.saturating_add(cn.n()).min(tv.nodes.len() as u32))
                        })
                    {
                        let Some((nxt, elem)) = self.step_tree_elem(tid, nidx + 1, end) else {
                            bt = true;
                            continue;
                        };
                        if nxt < end {
                            self.push_fork(ForkKind::TreeArrIter(pc, tid, nxt, end))?;
                        }
                        self.push_val_prov(elem, 0)?;
                        pc += 1;
                        continue;
                    }
                    if let Some((npc, nbt)) =
                        self.exec_iter_slow(pc, instr.op, opt, top, top_prov)?
                    {
                        (pc, bt) = (npc, nbt);
                        continue;
                    }
                }
                Op::CheckPath => {}
                Op::PathBegin => {
                    if instr.flags == 0
                        || self.s.st.path_mark_top != STACK_EMPTY
                        || self.s.st.paused_top != STACK_EMPTY
                    {
                        self.exec_path_begin(instr.flags, *row_input)?;
                    }
                }
                Op::AccInit | Op::AccStep => {
                    let (v, p) = self.pop_val_prov();
                    self.set_acc(instr.reg_a, v, p)?;
                    if instr.op == Op::AccStep && (instr.flags & ACC_STEP_BACKTRACK) != 0 {
                        bt = true;
                        continue;
                    }
                }
                Op::AccLoad => {
                    let (v, p) = self.get_acc_prov(instr.reg_a);
                    if instr.flags == 1 {
                        self.set_acc(instr.reg_a, VH::NULL, 0)?;
                    } else {
                        self.store.mark_shared(v);
                    }
                    self.push_val_prov(v, p)?;
                }
                Op::ArrayPush => {
                    if let Some(npc) = self.exec_array_push(instr.reg_a, dcfg)? {
                        pc = npc;
                        continue;
                    }
                    bt = true;
                    need_mem = true;
                }
                Op::ObjInit => {
                    self.exec_obj_init()?;
                }
                Op::ObjInsert => {
                    let (jumped, grew) = self.exec_obj_insert(dcfg)?;
                    if let Some(npc) = jumped {
                        pc = npc;
                        continue;
                    }
                    need_mem = grew;
                }
                Op::LoadLocal | Op::LoadUpLocal | Op::LoadGlobal => {
                    let (v, p) = match instr.op {
                        Op::LoadLocal => self.get_local_prov(self.s.st.cur_env, instr.reg_a),
                        Op::LoadUpLocal => {
                            self.get_local_prov(self.env_up(instr.imm32 as usize), instr.reg_a)
                        }
                        _ => (
                            self.s
                                .globals
                                .get(instr.imm32 as usize)
                                .copied()
                                .unwrap_or(VH::NULL),
                            self.next_prov(),
                        ),
                    };
                    self.store.mark_shared(v);
                    self.push_val_prov(v, p)?;
                }
                Op::StoreLocal => {
                    let (v, p) = self.pop_val_prov();
                    self.set_local(instr.reg_a, v, p);
                }
                Op::MakeClosure => {
                    let s = &mut self.s.st;
                    s.closure_env_watermark = s.closure_env_watermark.max(s.envs.len() as u32);
                    s.closure_args
                        .push(session::ClosureVal(instr.imm32, s.cur_env));
                }
                Op::CallDef | Op::TailCallDef | Op::CallClosure => {
                    pc = self.exec_call_def_or_closure(pc, instr)?;
                    continue;
                }
                Op::FuncRet => {
                    match self.exec_func_ret() {
                        Some(npc) => pc = npc,
                        None => bt = true,
                    }
                    continue;
                }
                Op::CallBuiltin => {
                    self.s.st.steps = vm_steps;
                    if let Some((npc, nbt)) =
                        self.exec_builtin(pc, instr.flags, instr.reg_a as usize, instr.imm32)?
                    {
                        vm_steps = self.s.st.steps;
                        (pc, bt) = (npc, nbt);
                        continue;
                    }
                    vm_steps = self.s.st.steps;
                    need_mem = true;
                }
                Op::MakeValClosure => {
                    let s = &mut self.s.st;
                    s.closure_env_watermark = s.closure_env_watermark.max(s.envs.len() as u32);
                    let cur = s.cur_env;
                    self.push_val(VH::from_closure(instr.imm32, cur))?;
                }
                Op::JumpIfAbsent => {
                    let v = self.pop_val();
                    let is_abs =
                        v.tag() == VT::Absent || ((instr.flags & 2) != 0 && v.tag() == VT::Null);
                    if is_abs {
                        pc = instr.imm32 as usize;
                        continue;
                    }
                    if opt {
                        self.push_val(v)?;
                    }
                }
                Op::MakeObject => {
                    self.exec_make_object(instr, dcfg)?;
                    need_mem = true;
                }
                Op::ModifyLens => {
                    if let Some(npc) = self.exec_modify_lens(instr.flags, instr.imm32)? {
                        pc = npc;
                        continue;
                    }
                    need_mem = instr.flags == 6;
                }
                Op::SelectField => {
                    self.s.st.steps = vm_steps;
                    let jumped = self.exec_select_field(instr, dcfg, missing)?;
                    vm_steps = self.s.st.steps;
                    if let Some((npc, nbt)) = jumped {
                        if nbt {
                            bt = true;
                        } else {
                            pc = npc;
                        }
                        continue;
                    }
                }
                Op::PushBigInt
                | Op::TryBegin
                | Op::TryEnd
                | Op::Label
                | Op::Break
                | Op::Throw
                | Op::Halt
                | Op::Slice
                | Op::FactStep
                | Op::SetField
                | Op::PathEnd
                | Op::GetPath
                | Op::SetPath
                | Op::DelPaths
                | Op::Format
                | Op::Embed
                | Op::CallValClosure
                | Op::WithFacts => {
                    self.s.st.steps = vm_steps;
                    let (jumped, grew) = self.exec_cold_op(pc, instr, opt, dcfg, missing)?;
                    vm_steps = self.s.st.steps;
                    if let Some((npc, nbt)) = jumped {
                        (pc, bt) = (npc, nbt);
                        continue;
                    }
                    need_mem = grew;
                }
            }

            if need_mem
                && (resv.is_some()
                    || (self.cfg.max_mem_bytes > 0
                        && self.store.estimated_owned_bytes() > self.cfg.max_mem_bytes))
            {
                self.check_mem(outputs, row_input, resv.as_deref_mut(), extra_gc)?;
            }
            if !bt {
                pc += 1;
            }
        }
    }
}

#[inline]
fn try_fast_jq_binop(op: JqBinOp, lhs: VH, rhs: VH) -> Option<VH> {
    use JqBinOp as B;
    macro_rules! cmp_arms {
        ($a:expr, $b:expr) => {
            match op {
                B::Lt => return Some(VH::from_bool($a < $b)),
                B::Le => return Some(VH::from_bool($a <= $b)),
                B::Gt => return Some(VH::from_bool($a > $b)),
                B::Ge => return Some(VH::from_bool($a >= $b)),
                B::Eq => return Some(VH::from_bool($a == $b)),
                B::Ne => return Some(VH::from_bool($a != $b)),
                _ => {}
            }
        };
    }
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        cmp_arms!(a, b);
        return match op {
            B::Add => a.checked_add(b),
            B::Sub => a.checked_sub(b),
            B::Mul => a.checked_mul(b),
            _ => None,
        }
        .map(VH::from_i64);
    }
    let to_f = |h: VH| match h.tag() {
        VT::Float => h.as_f64(),
        VT::Int => h
            .as_i64()
            .filter(|n| n.unsigned_abs() <= (1u64 << 53))
            .map(|n| n as f64),
        _ => None,
    };
    let (fa, fb) = (to_f(lhs)?, to_f(rhs)?);
    if fa.is_nan() || fb.is_nan() {
        return None;
    }
    cmp_arms!(fa, fb);
    Some(VH::from_f64(match op {
        B::Add => fa + fb,
        B::Sub => fa - fb,
        B::Mul => fa * fb,
        _ => return None,
    }))
}
