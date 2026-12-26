//! `JqSession` lifecycle, fork-stack management, stepping orchestration, and VM unit tests.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};

use crate::engine::budget::MemoryReservation;
use crate::host::CancelToken;
use crate::ir::{Instr, JqExitCode, JqProgram, Op};

use super::super::exec::{STACK_EMPTY, iter_handle_elem};
use super::super::jq::is_truthy;
use super::super::store::{VmConstWatermark, VmStore};
use super::super::value::{ValueHandle as VH, ValueHandle};
use super::cold::eval_err;
use super::{
    BUDGET_ALLOC_INTERVAL, JqEvalError, JqEvalErrorKind, JqRunConfig, JqRunOutcome, JqRuntimeHooks,
    JqVm, LENS_WRITTEN, MAX_ACC_HEAP, YieldStop, in_range_i64,
};
use crate::engine::auto::regex::{RegexCache, RegexScratch};

#[derive(Clone, Copy)]
pub(super) struct ClosureVal(pub(super) u32, pub(super) u32);

#[derive(Clone)]
pub(super) struct EnvFrame {
    pub(super) parent: u32,
    pub(super) locals: Vec<VH>,
    pub(super) local_provs: Vec<u32>,
    pub(super) closures: Vec<ClosureVal>,
    pub(super) acc_base: u32,
}

#[derive(Clone, Copy)]
pub(super) struct CallNode {
    pub(super) prev: u32,
    pub(super) ret_pc: usize,
    pub(super) saved_env: u32,
    pub(super) depth: u32,
}

#[derive(Clone, Copy)]
pub(super) struct PathMark {
    pub(super) start: u32,
    pub(super) prev: u32,
    pub(super) cur_val: VH,
    pub(super) cur_prov: u32,
}

#[derive(Clone)]
pub(super) enum ForkKind {
    Comma(usize, VH, u32),
    Iter(usize, VH, u32, u32, u32),
    TreeArrIter(usize, u32, u32, u32),
    RangeInt(usize, i64, i64, i64),
    RangeVal(Box<(usize, VH, VH, VH, bool)>),
    Try(usize, bool, bool, bool),
    TryDisarm(usize),
    Label(u64, usize),
    Inputs(usize),
    EmbedStream(Box<(usize, Vec<VH>, usize)>),
    LensEmpty(usize),
}

pub(super) enum LensIterSrc {
    Tree { tid: u32, cur: u32, end: u32 },
    Arena { slot: u32, idx: usize, len: usize },
    Vec { elems: Vec<VH>, idx: usize },
}

pub(super) enum LensFrame {
    Field {
        container: VH,
        key_id: u32,
        was_present: bool,
        is_null: bool,
    },
    Index {
        container: VH,
        raw_idx: i64,
        resolved_u: Option<usize>,
        is_null: bool,
    },
    IterArr {
        src: LensIterSrc,
        out: Vec<VH>,
    },
    IterObj {
        pairs: Vec<(VH, VH)>,
        idx: usize,
        out: Vec<(VH, VH)>,
    },
}

#[derive(Clone, Copy)]
pub(super) struct ForkSnap {
    pub(super) val: (u32, u32, u32),
    pub(super) call: (u32, u32),
    pub(super) env: (u32, u32, u32),
    pub(super) path: (u32, u32, u32),
    pub(super) paused: (u32, u32),
    pub(super) cls_len: u32,
    pub(super) lens_len: u32,
    pub(super) suppress_err_depth: u32,
    pub(super) path_cur: Option<(VH, u32)>,
}

#[derive(Clone)]
pub(super) enum CowProgram<'a> {
    Borrowed(&'a JqProgram),
    Owned(Arc<JqProgram>),
}

impl CowProgram<'_> {
    #[inline]
    pub(super) fn as_ref(&self) -> &JqProgram {
        match self {
            Self::Borrowed(p) => p,
            Self::Owned(p) => p,
        }
    }
}

pub(super) struct RowState {
    pub(super) pc: usize,
    pub(super) backtracking: bool,
    pub(super) val_top: u32,
    pub(super) val_depth: u32,
    pub(super) cur_env: u32,
    pub(super) call_top: u32,
    pub(super) path_mark_top: u32,
    pub(super) paused_top: u32,
    pub(super) closure_env_watermark: u32,
    pub(super) next_label_id: u64,
    pub(super) next_prov: u32,
    pub(super) steps: u64,
    pub(super) input_cursor: usize,
    pub(super) suppress_err_depth: u32,
    pub(super) lens_status: u8,
    pub(super) vals: Vec<(VH, u32, u32)>,
    pub(super) envs: Vec<EnvFrame>,
    pub(super) calls: Vec<CallNode>,
    pub(super) acc_heap: Vec<(VH, u32)>,
    pub(super) forks: Vec<(ForkKind, ForkSnap)>,
    pub(super) path_tape: Vec<VH>,
    pub(super) path_marks: Vec<PathMark>,
    pub(super) paused_nodes: Vec<(u32, VH, u32, u32)>,
    pub(super) closure_args: Vec<ClosureVal>,
    pub(super) lens_stack: Vec<LensFrame>,
}

impl RowState {
    fn reset_scalars(&mut self) {
        (
            self.pc,
            self.backtracking,
            self.val_top,
            self.val_depth,
            self.cur_env,
        ) = (0, false, STACK_EMPTY, 0, 0);
        (self.call_top, self.path_mark_top, self.paused_top) =
            (STACK_EMPTY, STACK_EMPTY, STACK_EMPTY);
        (
            self.closure_env_watermark,
            self.next_label_id,
            self.next_prov,
            self.steps,
            self.input_cursor,
            self.suppress_err_depth,
            self.lens_status,
        ) = (0, 0, 2, 0, 0, 0, LENS_WRITTEN);
    }
}

impl Default for RowState {
    fn default() -> Self {
        Self {
            pc: 0,
            backtracking: false,
            val_top: STACK_EMPTY,
            val_depth: 0,
            cur_env: 0,
            call_top: STACK_EMPTY,
            path_mark_top: STACK_EMPTY,
            paused_top: STACK_EMPTY,
            closure_env_watermark: 0,
            next_label_id: 0,
            next_prov: 2,
            steps: 0,
            input_cursor: 0,
            suppress_err_depth: 0,
            lens_status: LENS_WRITTEN,
            vals: Vec::new(),
            envs: Vec::new(),
            calls: Vec::new(),
            acc_heap: Vec::new(),
            forks: Vec::new(),
            path_tape: Vec::new(),
            path_marks: Vec::new(),
            paused_nodes: Vec::new(),
            closure_args: Vec::new(),
            lens_stack: Vec::new(),
        }
    }
}

/// Reusable multi-row resumable jq/sq/sql VM execution session.
pub struct JqSession<'a> {
    program: CowProgram<'a>,
    pub(super) consts: Vec<VH>,
    pub(super) key_handles: Vec<VH>,
    pub(super) globals: Vec<VH>,
    uses_globals: bool,
    pub(super) uses_path: bool,
    globals_in_wm: bool,
    inited: u8,
    consts_gen: u64,
    globals_reset_gen: u64,
    pub(super) st: RowState,
    pub(super) uuid_counter: u64,
    pub(super) regex_cache: RegexCache,
    pub(super) regex_scratch: RegexScratch,
}

impl<'a> JqSession<'a> {
    /// Creates a new reusable [`JqSession`] borrowing compiled `program`.
    #[must_use]
    pub fn new(program: &'a JqProgram) -> Self {
        Self::with_program(CowProgram::Borrowed(program))
    }

    /// Creates a new reusable `'static` [`JqSession`] owning `program`.
    #[must_use]
    pub fn from_owned(program: Arc<JqProgram>) -> JqSession<'static> {
        JqSession::with_program(CowProgram::Owned(program))
    }

    /// Returns the number of [`JqRuntimeHooks::extra_inputs`] entries consumed during the last
    /// evaluation on this session.
    #[inline]
    #[must_use]
    pub const fn inputs_consumed(&self) -> usize {
        self.st.input_cursor
    }

    fn with_program(program: CowProgram<'a>) -> Self {
        Self {
            program,
            consts: Vec::new(),
            key_handles: Vec::new(),
            globals: Vec::new(),
            uses_globals: false,
            uses_path: false,
            globals_in_wm: false,
            inited: 0,
            consts_gen: 0,
            globals_reset_gen: 0,
            st: RowState::default(),
            uuid_counter: 0,
            regex_cache: RegexCache::default(),
            regex_scratch: RegexScratch::new(),
        }
    }

    #[inline]
    pub(crate) fn init_consts(&mut self, store: &mut VmStore<'_>) {
        if (self.inited & 1) == 0 || self.consts_gen != store.consts_gen {
            let p = self.program.as_ref();
            self.consts = p.consts.iter().map(|c| store.from_scalar(c)).collect();
            self.key_handles = p
                .key_consts
                .iter()
                .map(|k| store.alloc_owned_str(k.as_bytes()))
                .collect();
            self.globals.clear();
            self.globals.resize(p.globals.len(), VH::NULL);
            self.uses_globals =
                !p.globals.is_empty() && p.code.iter().any(|ins| ins.op == Op::LoadGlobal);
            self.uses_path = p
                .code
                .iter()
                .any(|ins| ins.op == Op::PathBegin && ins.flags == 0);
            self.consts_gen = store.consts_gen;
            self.globals_in_wm = false;
            self.inited = 1;
        }
    }

    /// Interns program constants/keys into `store` once and returns a [`VmConstWatermark`] for
    /// zero-alloc per-row NDJSON execution via [`VmStore::reset_row_keeping_consts`].
    #[inline]
    pub fn prepare(&mut self, store: &mut VmStore<'_>) -> VmConstWatermark {
        self.init_consts(store);
        store.const_watermark()
    }

    /// Interns program constants, keys, and immutable session globals (`$ENV`, module data
    /// `global_inits`) into `store` once and returns a [`VmConstWatermark`] for zero-alloc
    /// per-row NDJSON execution via [`VmStore::reset_row_keeping_consts`].
    #[inline]
    pub fn prepare_with_hooks(
        &mut self,
        store: &mut VmStore<'_>,
        hooks: &JqRuntimeHooks<'_>,
    ) -> VmConstWatermark {
        self.init_consts(store);
        if self.uses_globals {
            let prog = self.program.clone();
            sync_globals(prog.as_ref(), &mut self.globals, store, hooks, true);
            self.globals_in_wm = true;
            self.globals_reset_gen = store.row_resets;
        }
        self.inited |= 2;
        store.const_watermark()
    }

    pub(crate) fn clear_row_state(&mut self) {
        let s = &mut self.st;
        s.vals.clear();
        s.envs.truncate(1);
        s.calls.clear();
        s.acc_heap.clear();
        s.forks.clear();
        s.path_tape.clear();
        s.path_marks.clear();
        s.paused_nodes.clear();
        s.closure_args.clear();
        s.lens_stack.clear();
        s.reset_scalars();
    }

    #[inline]
    pub(crate) fn reset_for_row(&mut self, store: &mut VmStore<'_>, hooks: &JqRuntimeHooks<'_>) {
        self.init_consts(store);
        if self.uses_globals {
            let init = (self.inited & 2) == 0
                || (!self.globals_in_wm && self.globals_reset_gen != store.row_resets);
            let prog = self.program.clone();
            sync_globals(prog.as_ref(), &mut self.globals, store, hooks, init);
            if init {
                self.globals_reset_gen = store.row_resets;
            }
        }
        self.inited |= 2;
        self.clear_row_state();
        let (entry_accs, entry_locals) = {
            let p = self.program.as_ref();
            (p.entry_accs as usize, p.entry_locals as usize)
        };
        if entry_accs > 0 {
            self.st.acc_heap.resize(entry_accs, (VH::NULL, 0));
        }
        if let Some(root) = self.st.envs.first_mut() {
            root.parent = STACK_EMPTY;
            root.acc_base = 0;
            if !root.closures.is_empty() {
                root.closures.clear();
            }
            if root.locals.len() != entry_locals {
                root.locals.resize(entry_locals, VH::NULL);
                root.local_provs.resize(entry_locals, 0);
            }
            if entry_locals > 0 {
                root.locals.fill(VH::NULL);
                root.local_provs.fill(0);
            }
        } else {
            self.st.envs.push(EnvFrame {
                parent: STACK_EMPTY,
                locals: vec![VH::NULL; entry_locals],
                local_provs: vec![0; entry_locals],
                closures: Vec::new(),
                acc_base: 0,
            });
        }
    }

    #[inline]
    pub(crate) fn has_live_forks(&self) -> bool {
        !self.st.forks.is_empty()
    }

    /// Visits cached constant and global [`ValueHandle`] roots (for cross-row compaction).
    pub fn visit_cached_roots(&mut self, mut visit: impl FnMut(&mut ValueHandle)) {
        self.consts.iter_mut().for_each(&mut visit);
        self.key_handles.iter_mut().for_each(&mut visit);
        self.globals.iter_mut().for_each(&mut visit);
    }

    pub(crate) fn visit_all_roots(&mut self, mut visit: impl FnMut(&mut ValueHandle)) {
        self.visit_cached_roots(&mut visit);
        let s = &mut self.st;
        s.vals.iter_mut().for_each(|(v, _, _)| visit(v));
        s.acc_heap.iter_mut().for_each(|(v, _)| visit(v));
        s.path_tape.iter_mut().for_each(&mut visit);
        s.envs
            .iter_mut()
            .for_each(|e| e.locals.iter_mut().for_each(&mut visit));
        s.path_marks.iter_mut().for_each(|m| visit(&mut m.cur_val));
        s.paused_nodes.iter_mut().for_each(|(_, v, _, _)| visit(v));
        for lf in &mut s.lens_stack {
            match lf {
                LensFrame::Field { container, .. } | LensFrame::Index { container, .. } => {
                    visit(container)
                }
                LensFrame::IterArr { src, out } => {
                    out.iter_mut().for_each(&mut visit);
                    match src {
                        LensIterSrc::Arena { slot, .. } => {
                            let mut h = VH::from_arena_array(*slot);
                            visit(&mut h);
                            if let Some(ns) = h.arena_slot() {
                                *slot = ns;
                            }
                        }
                        LensIterSrc::Vec { elems, .. } => {
                            elems.iter_mut().for_each(&mut visit);
                        }
                        LensIterSrc::Tree { .. } => {}
                    }
                }
                LensFrame::IterObj { pairs, out, .. } => {
                    for (k, v) in pairs.iter_mut().chain(out.iter_mut()) {
                        visit(k);
                        visit(v);
                    }
                }
            }
        }
        for (kind, snap) in &mut s.forks {
            if let Some((ref mut cv, _)) = snap.path_cur {
                visit(cv);
            }
            match kind {
                ForkKind::Comma(_, v, _) | ForkKind::Iter(_, v, _, _, _) => visit(v),
                ForkKind::RangeVal(rv) => {
                    visit(&mut rv.1);
                    visit(&mut rv.2);
                    visit(&mut rv.3);
                }
                ForkKind::EmbedStream(es) => es.1.iter_mut().for_each(&mut visit),
                _ => {}
            }
        }
    }

    /// Evaluates one input value in this session, appending yielded handles directly into the
    /// caller-reused `outputs` buffer (zero per-row `Vec` allocation).
    pub fn eval_row_into(
        &mut self,
        mut input: ValueHandle,
        store: &mut VmStore<'_>,
        cfg: JqRunConfig,
        hooks: &mut JqRuntimeHooks<'_>,
        outputs: &mut Vec<ValueHandle>,
    ) -> Result<(), JqEvalError> {
        outputs.clear();
        self.reset_for_row(store, hooks);
        match self.step_row(
            &mut input,
            outputs,
            usize::MAX,
            store,
            cfg,
            hooks,
            None,
            &mut [],
        ) {
            Ok(_) => Ok(()),
            Err(err) if matches!(err.kind, JqEvalErrorKind::Halt(0)) => Ok(()),
            Err(err) => Err(err),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_row(
        &mut self,
        row_input: &mut ValueHandle,
        outputs: &mut Vec<ValueHandle>,
        max_yield: usize,
        store: &mut VmStore<'_>,
        cfg: JqRunConfig,
        hooks: &mut JqRuntimeHooks<'_>,
        reservation: Option<&mut MemoryReservation>,
        extra_gc_roots: &mut [ValueHandle],
    ) -> Result<YieldStop, JqEvalError> {
        let prog = self.program.clone();
        JqVm {
            prog: prog.as_ref(),
            s: self,
            store,
            cfg,
            hooks,
        }
        .step_yield(row_input, outputs, max_yield, reservation, extra_gc_roots)
    }

    /// Evaluates one input value in this session, reusing cached constants and stack capacities.
    pub fn eval_row(
        &mut self,
        mut input: ValueHandle,
        store: &mut VmStore<'_>,
        cfg: JqRunConfig,
        hooks: &mut JqRuntimeHooks<'_>,
    ) -> JqRunOutcome {
        self.reset_for_row(store, hooks);
        let mut outputs = Vec::new();
        let res = self.step_row(
            &mut input,
            &mut outputs,
            usize::MAX,
            store,
            cfg,
            hooks,
            None,
            &mut [],
        );
        let steps = self.st.steps;
        match res {
            Ok(_) => JqRunOutcome {
                exit_code: if !cfg.exit_status {
                    JqExitCode::Ok.code()
                } else if outputs.is_empty() {
                    JqExitCode::NoOutput.code()
                } else if is_truthy(*outputs.last().unwrap(), store) {
                    JqExitCode::Ok.code()
                } else {
                    JqExitCode::FalseOrNull.code()
                },
                outputs,
                error: None,
                steps,
                halted: false,
            },
            Err(err) => JqRunOutcome {
                outputs,
                exit_code: err.exit_code,
                halted: matches!(err.kind, JqEvalErrorKind::Halt(_)),
                error: (!matches!(err.kind, JqEvalErrorKind::Halt(0))).then_some(err),
                steps,
            },
        }
    }
}

/// Evaluates a compiled [`JqProgram`] on `input` using explicit `store`, `cfg`, and `hooks`.
pub fn eval_jq_program(
    program: &JqProgram,
    input: ValueHandle,
    store: &mut VmStore<'_>,
    cfg: JqRunConfig,
    hooks: &mut JqRuntimeHooks<'_>,
) -> JqRunOutcome {
    JqSession::new(program).eval_row(input, store, cfg, hooks)
}

fn sync_globals(
    prog: &JqProgram,
    globals: &mut [VH],
    store: &mut VmStore<'_>,
    hooks: &JqRuntimeHooks<'_>,
    init: bool,
) {
    for (idx, name) in prog.globals.iter().enumerate() {
        globals[idx] = if let Some(&b) = hooks.vars.get(name) {
            b
        } else if init && let Some(Some((raw, content))) = prog.global_inits.get(idx) {
            if *raw {
                store.alloc_owned_str(content.as_bytes())
            } else {
                let vals = hooks
                    .json_parse
                    .and_then(|p| p.parse_json_stream(content.as_bytes(), store).ok())
                    .unwrap_or_default();
                store.alloc_array(vals)
            }
        } else {
            match name.as_str() {
                "ENV" if init => {
                    let es = hooks
                        .env
                        .iter()
                        .map(|(k, v)| {
                            (
                                store.alloc_owned_str(k.as_bytes()),
                                store.alloc_owned_str(v.as_bytes()),
                            )
                        })
                        .collect();
                    store.alloc_object(es)
                }
                "DOCINDEX" => VH::from_i64(hooks.doc_index),
                "FILEINDEX" => VH::from_i64(hooks.file_index),
                "FILENAME" => hooks
                    .input_filename
                    .as_deref()
                    .map_or(VH::NULL, |f| store.alloc_owned_str(f.as_bytes())),
                _ => continue,
            }
        };
    }
}

impl JqVm<'_, '_, '_, '_, '_> {
    #[inline(never)]
    pub(super) fn push_fork(&mut self, kind: ForkKind) -> Result<(), JqEvalError> {
        let s = &mut self.s.st;
        if s.forks.len() >= self.cfg.max_fork_depth {
            return Err(eval_err(
                JqEvalErrorKind::Depth,
                "VM fork depth limit exceeded",
            ));
        }
        let path_cur = (s.path_mark_top != STACK_EMPTY).then(|| {
            let m = s.path_marks[s.path_mark_top as usize];
            (m.cur_val, m.cur_prov)
        });
        s.forks.push((
            kind,
            ForkSnap {
                val: (s.val_top, s.val_depth, s.vals.len() as u32),
                call: (s.call_top, s.calls.len() as u32),
                env: (s.cur_env, s.envs.len() as u32, s.acc_heap.len() as u32),
                path: (
                    s.path_tape.len() as u32,
                    s.path_mark_top,
                    s.path_marks.len() as u32,
                ),
                paused: (s.paused_top, s.paused_nodes.len() as u32),
                cls_len: s.closure_args.len() as u32,
                lens_len: s.lens_stack.len() as u32,
                suppress_err_depth: s.suppress_err_depth,
                path_cur,
            },
        ));
        Ok(())
    }

    #[inline(always)]
    pub(super) fn restore_snap(s: &mut RowState, f: ForkSnap) {
        s.vals.truncate(f.val.2 as usize);
        (s.val_top, s.val_depth, s.call_top, s.cur_env) = (f.val.0, f.val.1, f.call.0, f.env.0);
        s.suppress_err_depth = f.suppress_err_depth;
        if s.closure_args.len() > f.cls_len as usize {
            s.closure_args.truncate(f.cls_len as usize);
        }
        if s.lens_stack.len() > f.lens_len as usize {
            s.lens_stack.truncate(f.lens_len as usize);
        }
        if s.path_mark_top != f.path.1
            || s.path_tape.len() != f.path.0 as usize
            || s.path_marks.len() != f.path.2 as usize
            || f.path_cur.is_some()
        {
            s.path_tape.truncate(f.path.0 as usize);
            s.path_marks.truncate(f.path.2 as usize);
            s.path_mark_top = f.path.1;
            if let Some((cv, cp)) = f.path_cur {
                let m = &mut s.path_marks[f.path.1 as usize];
                (m.cur_val, m.cur_prov) = (cv, cp);
            }
        }
        if s.paused_top != f.paused.0 || s.paused_nodes.len() != f.paused.1 as usize {
            s.paused_nodes.truncate(f.paused.1 as usize);
            s.paused_top = f.paused.0;
        }
    }

    #[inline(never)]
    pub(super) fn backtrack_step(&mut self) -> Result<Option<(usize, bool)>, JqEvalError> {
        match self.s.st.forks.last().map(|(k, s)| (k, *s)) {
            Some((&ForkKind::TreeArrIter(ipc, tid, cur, end), snap)) => {
                Self::restore_snap(&mut self.s.st, snap);
                if let Some((nxt, elem)) = self.step_tree_elem(tid, cur, end) {
                    if nxt < end {
                        let ForkKind::TreeArrIter(_, _, c, _) =
                            &mut self.s.st.forks.last_mut().unwrap().0
                        else {
                            unreachable!()
                        };
                        *c = nxt;
                    } else {
                        self.s.st.forks.pop();
                    }
                    self.push_val_prov(elem, 0)?;
                    return Ok(Some((ipc + 1, false)));
                }
                self.s.st.forks.pop();
                return Ok(Some((0, true)));
            }
            Some((&ForkKind::Iter(ipc, cont, cont_prov, nidx, cur), snap)) => {
                Self::restore_snap(&mut self.s.st, snap);
                if let Some(st) = iter_handle_elem(
                    self.store,
                    cont,
                    cont_prov,
                    nidx as usize,
                    cur,
                    self.path_active(),
                ) {
                    if st.more {
                        let ForkKind::Iter(_, _, _, ni, cr) =
                            &mut self.s.st.forks.last_mut().unwrap().0
                        else {
                            unreachable!()
                        };
                        (*ni, *cr) = (nidx + 1, st.next_cursor);
                    } else {
                        self.s.st.forks.pop();
                    }
                    if let Some(ps) = st.path_step {
                        self.record_path_step(ps, st.elem, st.elem_prov)?;
                    }
                    self.push_val_prov(st.elem, st.elem_prov)?;
                    return Ok(Some((ipc + 1, false)));
                }
                self.s.st.forks.pop();
                return Ok(Some((0, true)));
            }
            Some((&ForkKind::RangeInt(rpc, cur, to, by), snap)) => {
                Self::restore_snap(&mut self.s.st, snap);
                if in_range_i64(cur, to, by) {
                    if let Some(nxt) = cur.checked_add(by).filter(|&n| in_range_i64(n, to, by)) {
                        let ForkKind::RangeInt(_, c, _, _) =
                            &mut self.s.st.forks.last_mut().unwrap().0
                        else {
                            unreachable!()
                        };
                        *c = nxt;
                    } else {
                        self.s.st.forks.pop();
                    }
                    self.push_val(VH::from_i64(cur))?;
                    return Ok(Some((rpc + 1, false)));
                }
                self.s.st.forks.pop();
                return Ok(Some((0, true)));
            }
            _ => {}
        }
        let Some((kind, snap)) = self.s.st.forks.pop() else {
            return Ok(None);
        };
        if let ForkKind::Comma(tpc, v, vp) = kind {
            Self::restore_snap(&mut self.s.st, snap);
            self.store.mark_shared(v);
            self.push_val_prov(v, vp)?;
            return Ok(Some((tpc, false)));
        }
        self.backtrack_cold(kind, snap)
    }

    #[inline(never)]
    pub(super) fn enter_func(
        &mut self,
        fid: usize,
        parent: u32,
        closures: Vec<ClosureVal>,
        ret_pc: Option<usize>,
    ) -> Result<usize, JqEvalError> {
        let m = &self.prog.funcs[fid];
        let s = &mut self.s.st;
        let acc_base = s.acc_heap.len() as u32;
        if m.num_accs > 0 {
            let nl = (acc_base as usize).saturating_add(m.num_accs as usize);
            if nl > MAX_ACC_HEAP {
                return Err(eval_err(
                    JqEvalErrorKind::Memory,
                    "accumulator heap limit exceeded",
                ));
            }
            s.acc_heap.resize(nl, (VH::NULL, 0));
        }
        let new_env = s.envs.len() as u32;
        s.envs.push(EnvFrame {
            parent,
            locals: vec![VH::NULL; m.num_locals as usize],
            local_provs: vec![0; m.num_locals as usize],
            closures,
            acc_base,
        });
        if let Some(rpc) = ret_pc {
            let pd = if s.call_top == STACK_EMPTY {
                0
            } else {
                s.calls[s.call_top as usize].depth
            };
            if pd as usize >= self.cfg.max_call_depth {
                return Err(eval_err(
                    JqEvalErrorKind::Depth,
                    "call depth limit exceeded",
                ));
            }
            let cid = s.calls.len() as u32;
            s.calls.push(CallNode {
                prev: s.call_top,
                ret_pc: rpc,
                saved_env: s.cur_env,
                depth: pd + 1,
            });
            s.call_top = cid;
        }
        s.cur_env = new_env;
        Ok(m.entry_pc as usize)
    }

    #[inline(never)]
    pub(super) fn exec_call_def_or_closure(
        &mut self,
        pc: usize,
        instr: Instr,
    ) -> Result<usize, JqEvalError> {
        if instr.op == Op::CallClosure {
            let cl = self.s.st.envs[self.env_up(instr.imm32 as usize) as usize].closures
                [instr.reg_a as usize];
            return self.enter_func(cl.0 as usize, cl.1, Vec::new(), Some(pc + 1));
        }
        let start = self
            .s
            .st
            .closure_args
            .len()
            .saturating_sub(instr.reg_a as usize);
        let cls = self.s.st.closure_args.drain(start..).collect();
        let parent = self.env_up(instr.flags as usize);
        self.enter_func(
            instr.imm32 as usize,
            parent,
            cls,
            (instr.op == Op::CallDef).then_some(pc + 1),
        )
    }

    #[inline(never)]
    pub(super) fn exec_func_ret(&mut self) -> Option<usize> {
        let s = &mut self.s.st;
        if s.call_top == STACK_EMPTY {
            return None;
        }
        let (oc, oe) = (s.call_top, s.cur_env);
        let oab = s.envs[oe as usize].acc_base;
        let node = s.calls[oc as usize];
        (s.call_top, s.cur_env) = (node.prev, node.saved_env);
        let (pc_p, pe_p, pa_p) = s
            .forks
            .last()
            .map_or((0, 0, 0), |f| (f.1.call.1, f.1.env.1, f.1.env.2));
        if oc + 1 == s.calls.len() as u32 && oc >= pc_p {
            s.calls.pop();
        }
        if oe + 1 == s.envs.len() as u32
            && oe >= pe_p
            && oe >= s.closure_env_watermark
            && oe > s.cur_env
        {
            s.envs.pop();
            s.acc_heap.truncate(oab.max(pa_p) as usize);
        }
        Some(node.ret_pc)
    }

    pub(super) fn emit_stream(&mut self, pc: usize, vs: Vec<VH>) -> Result<bool, JqEvalError> {
        let Some(&first) = vs.first() else {
            return Ok(true);
        };
        if vs.len() > 1 {
            self.push_fork(ForkKind::EmbedStream(Box::new((pc, vs, 1))))?;
        }
        self.push_val(first)?;
        Ok(false)
    }

    #[inline]
    pub(super) fn live_mem_bytes(&self) -> usize {
        let s = &self.s.st;
        self.store.estimated_owned_bytes().saturating_add(
            s.envs.len() * 64 + s.vals.len() * 24 + s.forks.len() * 64 + s.acc_heap.len() * 16,
        )
    }

    #[cold]
    #[inline(never)]
    pub(super) fn compact_store(
        &mut self,
        outputs: &mut [VH],
        row_input: &mut VH,
        extra_gc: &mut [VH],
    ) {
        let s = &mut *self.s;
        let vars = &mut self.hooks.vars;
        let extra = &mut self.hooks.extra_inputs;
        self.store.compact_if_needed_with_visitor(true, |visit| {
            s.visit_all_roots(&mut *visit);
            visit(row_input);
            outputs.iter_mut().for_each(&mut *visit);
            vars.values_mut().for_each(&mut *visit);
            extra.iter_mut().for_each(&mut *visit);
            extra_gc.iter_mut().for_each(&mut *visit);
        });
    }

    #[cold]
    #[inline(never)]
    pub(super) fn check_mem(
        &mut self,
        outputs: &mut [VH],
        row_input: &mut VH,
        mut res: Option<&mut MemoryReservation>,
        extra_gc: &mut [VH],
    ) -> Result<(), JqEvalError> {
        let over = match res.as_deref_mut() {
            Some(r) => self.store.sync_reservation(r).is_err(),
            None => self.cfg.max_mem_bytes > 0 && self.live_mem_bytes() > self.cfg.max_mem_bytes,
        };
        if over {
            self.compact_store(outputs, row_input, extra_gc);
            let still = match res {
                Some(r) => self.store.sync_reservation(r).is_err(),
                None => self.live_mem_bytes() > self.cfg.max_mem_bytes,
            };
            if still {
                return Err(eval_err(JqEvalErrorKind::Memory, "memory limit exceeded"));
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(super) fn poll_budget_and_mem(
        &mut self,
        vm_steps: u64,
        row_input: &mut VH,
        outputs: &mut [VH],
        resv: Option<&mut MemoryReservation>,
        extra_gc: &mut [VH],
    ) -> Result<u64, JqEvalError> {
        self.s.st.steps = vm_steps;
        if vm_steps >= self.cfg.max_steps {
            return Err(eval_err(JqEvalErrorKind::Budget, "step budget exceeded"));
        }
        if self.hooks.cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(eval_err(JqEvalErrorKind::Cancelled, "cancelled"));
        }
        if self.store.allocs_since_check >= BUDGET_ALLOC_INTERVAL {
            self.store.allocs_since_check = 0;
        }
        if resv.is_some()
            || (self.cfg.max_mem_bytes > 0
                && self.store.estimated_owned_bytes() > self.cfg.max_mem_bytes)
        {
            self.check_mem(outputs, row_input, resv, extra_gc)?;
        }
        if self.cfg.max_mem_bytes > 0
            && self.store.scratch_bytes() >= self.store.compaction_threshold_bytes
            && self.live_mem_bytes() > self.cfg.max_mem_bytes / 2
        {
            self.compact_store(outputs, row_input, extra_gc);
        }
        Ok(vm_steps.saturating_add(256).min(self.cfg.max_steps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::vm::jq::{array_elements, eval_delpaths, handle_to_json};
    use crate::engine::vm::jq_time;
    use crate::engine::vm::value::BigIntVal;
    use crate::ir::{ACC_STEP_BACKTRACK, EvalDialect, Instr, JqBinOp, THROW_STATIC};
    use crate::model::columnar::ScalarValue;
    use alloc::string::String;

    fn run_prog(
        prog: &JqProgram,
        input: ValueHandle,
        store: &mut VmStore<'_>,
        cfg: JqRunConfig,
    ) -> (Vec<String>, JqRunOutcome) {
        let mut hooks = JqRuntimeHooks::default();
        let out = eval_jq_program(prog, input, store, cfg, &mut hooks);
        let strs = out
            .outputs
            .iter()
            .map(|&h| handle_to_json(h, store))
            .collect();
        (strs, out)
    }

    #[test]
    fn cow_shared_propagation_and_100k_reduce_linear() {
        let prog1 = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Comma, 7),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::Index, 0),
                Instr::new(Op::PushConst, 1),
                Instr::with_flags(Op::BinOp, JqBinOp::Add as u8, 0, 0),
                Instr::new(Op::Ret, 0),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::Index, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![
                ScalarValue::Int64(0),
                ScalarValue::List(vec![ScalarValue::Int64(2)]),
            ],
            vec![],
            EvalDialect::Jq2vl,
        );
        let mut store = VmStore::new(b"");
        let inner = store.alloc_array(vec![ValueHandle::from_i64(1)]);
        let outer = store.alloc_array(vec![inner]);
        let (o1, r1) = run_prog(&prog1, outer, &mut store, JqRunConfig::default());
        assert!(r1.error.is_none() && o1 == vec!["[1,2]", "[1]"]);

        let mut p2 = prog1.clone();
        p2.consts[1] = ScalarValue::Struct(vec![("b".into(), ScalarValue::Int64(2))]);
        let k_a = store.alloc_owned_str(b"a");
        let obj = store.alloc_object(vec![(k_a, ValueHandle::from_i64(1))]);
        let outer_obj = store.alloc_array(vec![obj]);
        let (o2, r2) = run_prog(&p2, outer_obj, &mut store, JqRunConfig::default());
        assert!(r2.error.is_none() && o2 == vec![r#"{"a":1,"b":2}"#, r#"{"a":1}"#]);

        let prog3 = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Comma, 3),
                Instr::new(Op::Ret, 0),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::Index, 0),
                Instr::new(Op::PushConst, 1),
                Instr::with_flags(Op::BinOp, JqBinOp::Add as u8, 0, 0),
                Instr::new(Op::Ret, 0),
            ],
            prog1.consts,
            vec![],
            EvalDialect::Jq2vl,
        );
        let inner3 = store.alloc_array(vec![ValueHandle::from_i64(1)]);
        let outer3 = store.alloc_array(vec![inner3]);
        let (o3, r3) = run_prog(&prog3, outer3, &mut store, JqRunConfig::default());
        assert!(r3.error.is_none() && o3 == vec!["[[1]]", "[1,2]"]);

        let mut store2 = VmStore::new(b"");
        let keys: Vec<ValueHandle> = (0..7)
            .map(|i| store2.alloc_owned_str(alloc::format!("{i}").as_bytes()))
            .collect();
        let mut map = store2.alloc_object(Vec::new());
        let iters = if cfg!(miri) { 700i64 } else { 100_000i64 };
        for i in 0..iters {
            let k = keys[(i % 7) as usize];
            let slot = map.arena_slot().unwrap();
            let kb = store2.str_bytes(&k).to_vec();
            let cur = store2
                .get_object_field(slot, &kb)
                .unwrap_or_else(|| store2.alloc_array(Vec::new()));
            let next = store2.array_extend(cur.arena_slot().unwrap(), &[ValueHandle::from_i64(i)]);
            map = store2.set_object_field(map.arena_slot().unwrap(), k, next);
        }
        assert!(store2.estimated_owned_bytes() < 4 * 1024 * 1024);
        let lens: Vec<usize> = keys
            .iter()
            .map(|&k| {
                let kb = store2.str_bytes(&k).to_vec();
                let arr = store2
                    .get_object_field(map.arena_slot().unwrap(), &kb)
                    .unwrap();
                array_elements(arr, &store2).unwrap().len()
            })
            .collect();
        let expected: Vec<usize> = (0..7).map(|rem| ((iters as usize) + 6 - rem) / 7).collect();
        assert_eq!(lens, expected);
    }

    #[test]
    fn break_and_halt_oracle_semantics() {
        let mut store = VmStore::new(b"");
        let mut prog_brk = JqProgram::new(
            vec![
                Instr::with_reg(Op::Label, 0, 7),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::TryBegin, 5),
                Instr::with_reg(Op::Break, 0, 0),
                Instr::new(Op::TryEnd, 0),
                Instr::new(Op::Ret, 0),
                Instr::new(Op::Empty, 0),
                Instr::new(Op::Empty, 0),
            ],
            vec![],
            vec![],
            EvalDialect::Jq2vl,
        );
        prog_brk.entry_locals = 1;
        let (ob, rb) = run_prog(
            &prog_brk,
            ValueHandle::NULL,
            &mut store,
            JqRunConfig::default(),
        );
        assert!(rb.error.is_none() && !rb.halted && ob == vec![r#"{"__jq":0}"#]);

        let prog_halt = JqProgram::new(
            vec![
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::Comma, 3),
                Instr::new(Op::Ret, 0),
                Instr::new(Op::Halt, 0),
            ],
            vec![ScalarValue::Int64(1)],
            vec![],
            EvalDialect::Jq2vl,
        );
        let (oh, rh) = run_prog(
            &prog_halt,
            ValueHandle::NULL,
            &mut store,
            JqRunConfig::default(),
        );
        assert!(rh.halted && rh.error.is_none() && rh.exit_code == 0 && oh == vec!["1"]);
    }

    #[test]
    fn try_end_flags_2_disarms_destructure_alt_try() {
        let prog = JqProgram::new(
            vec![
                Instr::with_flags(Op::TryBegin, 2, 0, 4),
                Instr::with_flags(Op::TryEnd, 2, 0, 0),
                Instr::with_flags(Op::Throw, THROW_STATIC, 0, 0),
                Instr::new(Op::Ret, 0),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![ScalarValue::Int64(99)],
            vec![String::from("boom")],
            EvalDialect::Jq2vl,
        );
        let mut store = VmStore::new(b"");
        let mut hooks = JqRuntimeHooks::default();
        let out = eval_jq_program(
            &prog,
            ValueHandle::NULL,
            &mut store,
            JqRunConfig::default(),
            &mut hooks,
        );
        assert!(out.outputs.is_empty() && out.error.unwrap().message == "boom");
    }

    #[test]
    fn memory_and_dag_bombs_and_delpaths_slice_nested() {
        let mut store = VmStore::new(b"");
        let (oom_iters, oom_limit) = if cfg!(miri) {
            (16i64, 8 * 1024usize)
        } else {
            (28i64, 4 * 1024 * 1024usize)
        };
        let mut prog_oom = JqProgram::new(
            vec![
                Instr::new(Op::PushConst, 0),
                Instr::with_reg(Op::AccInit, 0, 0),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::PushConst, 1),
                Instr::with_reg(Op::CallBuiltin, 1, 0),
                Instr::new(Op::Pop, 0),
                Instr::with_reg(Op::AccLoad, 0, 0),
                Instr::with_reg(Op::AccLoad, 0, 0),
                Instr::with_flags(Op::BinOp, JqBinOp::Add as u8, 0, 0),
                Instr::with_flags(Op::AccStep, ACC_STEP_BACKTRACK, 0, 0),
                Instr::with_reg(Op::AccLoad, 0, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![
                ScalarValue::List(vec![ScalarValue::Int64(1)]),
                ScalarValue::Int64(oom_iters),
            ],
            vec![String::from("range")],
            EvalDialect::Jq2vl,
        );
        prog_oom.entry_accs = 1;
        let (_, r_oom) = run_prog(
            &prog_oom,
            ValueHandle::NULL,
            &mut store,
            JqRunConfig {
                max_mem_bytes: oom_limit,
                ..JqRunConfig::default()
            },
        );
        assert_eq!(
            r_oom.error.as_ref().map(|e| &e.kind),
            Some(&JqEvalErrorKind::Memory)
        );

        let dag_depth = if cfg!(miri) { 14 } else { 30 };
        let mut dag = store.alloc_array(vec![ValueHandle::from_i64(1)]);
        for _ in 0..dag_depth {
            dag = store.alloc_array(vec![dag, dag]);
        }
        let prog_flat = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::PushConst, 0),
                Instr::with_reg(Op::CallBuiltin, 1, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![ScalarValue::Int64(-1)],
            vec![String::from("_flatten")],
            EvalDialect::Jq2vl,
        );
        let flat_cfg = if cfg!(miri) {
            JqRunConfig {
                max_mem_bytes: 8 * 1024,
                ..JqRunConfig::default()
            }
        } else {
            JqRunConfig::default()
        };
        assert!(
            run_prog(&prog_flat, dag, &mut store, flat_cfg)
                .1
                .error
                .is_some()
        );

        if !cfg!(miri) {
            let mut bi = BigIntVal::parse_decimal_ascii("1000000000000000000000").unwrap();
            let mut hit_cap = false;
            for _ in 0..25 {
                match bi.try_mul_exact(&bi) {
                    Ok(n) => bi = n,
                    Err(_) => {
                        hit_cap = true;
                        break;
                    }
                }
            }
            assert!(hit_cap);
        }

        let (a1, a2) = (
            store.alloc_array(vec![ValueHandle::from_i64(1)]),
            store.alloc_array(vec![ValueHandle::from_i64(2)]),
        );
        let tgt = store.alloc_array(vec![a1, a2]);
        let (ks, ke) = (
            store.alloc_owned_str(b"start"),
            store.alloc_owned_str(b"end"),
        );
        let slice = store.alloc_object(vec![
            (ks, ValueHandle::from_i64(0)),
            (ke, ValueHandle::from_i64(2)),
        ]);
        let path = store.alloc_array(vec![slice, ValueHandle::from_i64(0)]);
        let paths = store.alloc_array(vec![path]);
        assert_eq!(
            eval_delpaths(tgt, paths, &mut store).unwrap_err(),
            "Cannot delete nested path inside slice"
        );
    }

    #[test]
    fn path_taint_time_regex_and_session_reuse() {
        let mut store = VmStore::new(b"");
        for (bname, input) in [
            ("ascii_downcase", store.alloc_owned_str(b"a")),
            ("floor", ValueHandle::from_i64(1)),
        ] {
            let prog = JqProgram::new(
                vec![
                    Instr::new(Op::LoadInput, 0),
                    Instr::new(Op::PathBegin, 0),
                    Instr::with_reg(Op::CallBuiltin, 0, 0),
                    Instr::new(Op::PathEnd, 0),
                    Instr::new(Op::Ret, 0),
                ],
                vec![],
                vec![String::from(bname)],
                EvalDialect::Jq2vl,
            );
            assert!(
                run_prog(&prog, input, &mut store, JqRunConfig::default())
                    .1
                    .error
                    .is_some()
            );
        }
        let fmt_s = store.alloc_owned_str(b"%s");
        assert!(
            jq_time::eval_strftime(ValueHandle::from_f64(1e18), fmt_s, &mut store, "strftime")
                .is_ok()
        );
        let (bad_t, fmt_t) = (
            store.alloc_owned_str(b"25:00:00"),
            store.alloc_owned_str(b"%T"),
        );
        assert!(jq_time::eval_strptime(bad_t, fmt_t, &mut store).is_err());
        let bad_feb = store.alloc_owned_str(b"2024-02-31T00:00:00Z");
        assert!(jq_time::eval_fromrfc3339(bad_feb, &mut store).is_err());
        let ok_leap = store.alloc_owned_str(b"2024-02-29T00:00:00Z");
        assert_eq!(
            jq_time::eval_fromrfc3339(ok_leap, &mut store).unwrap(),
            ValueHandle::from_i64(1_709_164_800)
        );

        {
            let make_match_prog = |pat: &str, flags: &str, is_test: bool| {
                JqProgram::new(
                    vec![
                        Instr::new(Op::LoadInput, 0),
                        Instr::new(Op::PushConst, 0),
                        Instr::new(Op::PushConst, 1),
                        Instr::new(Op::PushConst, 2),
                        Instr::with_reg(Op::CallBuiltin, 3, 0),
                        Instr::new(Op::Ret, 0),
                    ],
                    vec![
                        ScalarValue::Bool(is_test),
                        ScalarValue::Utf8(String::from(flags)),
                        ScalarValue::Utf8(String::from(pat)),
                    ],
                    vec![String::from("_match_impl")],
                    EvalDialect::Jq2vl,
                )
            };
            let anb = store.alloc_owned_str(b"a\nb");
            for (pat, fl, input, exp) in [
                ("^b", "m", anb, "false"),
                ("a.b", "m", anb, "true"),
                ("a.b", "s", anb, "false"),
                (r"[a\H]", "", store.alloc_owned_str(b"z"), "false"),
                (r"[a\H]", "", store.alloc_owned_str(b"H"), "true"),
                ("[]a]", "", store.alloc_owned_str(b"]"), "true"),
            ] {
                assert_eq!(
                    run_prog(
                        &make_match_prog(pat, fl, true),
                        input,
                        &mut store,
                        JqRunConfig::default()
                    )
                    .0,
                    vec![exp]
                );
            }
            let prog = make_match_prog("^foo[0-9]+$", "", true);
            let mut session = JqSession::new(&prog);
            let mut hooks = JqRuntimeHooks::default();
            for (row, exp) in [
                ("foo1", "true"),
                ("foo22", "true"),
                ("bar3", "false"),
                ("foo999", "true"),
            ] {
                let h = store.alloc_owned_str(row.as_bytes());
                let res = session.eval_row(h, &mut store, JqRunConfig::default(), &mut hooks);
                assert!(
                    res.error.is_none()
                        && !res.halted
                        && handle_to_json(res.outputs[0], &store) == exp
                );
            }
            assert_eq!(
                (session.regex_cache.misses(), session.regex_cache.hits()),
                (1, 3)
            );
        }
    }

    #[test]
    fn filter_binary_vs_utf8_constant_does_not_compare_equal() {
        use crate::engine::filter::apply_filter_arena;
        use crate::ir::{BinaryOp, ColId, ExprArena};
        use crate::model::columnar::{
            BufferBackingList, ColumnData, ColumnVector, LogicalType, StringView, VectorBatch,
        };
        let mut batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Binary,
                ColumnData::StringView {
                    views: vec![StringView::new_inline(b"abc")],
                    buffers: BufferBackingList::Empty,
                },
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mut arena = ExprArena::new();
        let c0 = arena.col(ColId(0));
        let lit = arena.lit_expr(ScalarValue::Utf8(String::from("abc")));
        let pred = arena.binary(BinaryOp::Eq, c0, lit);
        let mut scratch = Vec::new();
        apply_filter_arena(&mut batch, &arena, pred, EvalDialect::Jq2vl, &mut scratch).unwrap();
        assert_eq!(batch.len(), 0);
    }
}
