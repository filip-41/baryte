//! Full resumable fork-stack jq 1.8.2 bytecode executor (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
use core::fmt;

use crate::engine::EngineError;
#[cfg(feature = "engine-peg")]
use crate::engine::auto::regex::{RegexCache, RegexScratch};
use crate::engine::budget::MemoryReservation;
use crate::host::{CancelToken, Clock};
use crate::ir::{
    ACC_STEP_BACKTRACK, EMBED_HAS_ARG2, ErrorMode, FACT_ATTR, HALT_WITH_VALUE, JqBinOp,
    JqEmbedSpec, JqExitCode, JqFormatKind, JqProgram, LogicMode, Op, STEP_OPT, THROW_STATIC,
};
use crate::model::NodeKind;

use super::exec::{
    DEFAULT_MAX_STEPS, STACK_EMPTY, iter_handle_elem, lookup_field_bytes, mix_prov_bytes,
    mix_prov_i64, promote_tree_object_shallow, promote_variant_object, unbox_primitive,
};
use super::jq::{
    BuiltinEnv, BuiltinOutcome, EvalLimits, MAX_BUILTIN_WORK, apply_with_facts, array_elements,
    cmp_jq_checked, eval_binop_dialect, eval_delpaths, eval_fact_step, eval_getpath, eval_jq_binop,
    eval_jq_format, eval_jq_index, eval_jq_slice, eval_native_builtin, eval_neg_dialect,
    eval_setpath, format_json_short, is_truthy, promote_container, type_name_of,
};
use super::jq_math::handle_as_f64;
use super::store::{LINE_TAPE_ID, VmConstWatermark, VmStore};
use super::value::{
    ArenaSlotKind as ASK, BigIntVal, ValueHandle as VH, ValueHandle, ValueTag as VT,
};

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
    /// Optional `sq` host bridge for CST `doc update` and raw document metadata.
    pub sq_host: Option<&'a mut dyn super::sq_builtins::SqHostHook>,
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

#[derive(Clone, Copy)]
struct ClosureVal(u32, u32);
#[derive(Clone)]
struct EnvFrame {
    parent: u32,
    locals: Vec<VH>,
    local_provs: Vec<u32>,
    closures: Vec<ClosureVal>,
    acc_base: u32,
}
#[derive(Clone, Copy)]
struct CallNode {
    prev: u32,
    ret_pc: usize,
    saved_env: u32,
    depth: u32,
}
#[derive(Clone, Copy)]
struct PathMark {
    start: u32,
    prev: u32,
    cur_val: VH,
    cur_prov: u32,
}

#[derive(Clone)]
enum ForkKind {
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

enum LensIterSrc {
    Tree { tid: u32, cur: u32, end: u32 },
    Arena { slot: u32, idx: usize, len: usize },
    Vec { elems: Vec<VH>, idx: usize },
}

enum LensFrame {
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
struct ForkSnap {
    val: (u32, u32, u32),
    call: (u32, u32),
    env: (u32, u32, u32),
    path: (u32, u32, u32),
    paused: (u32, u32),
    cls_len: u32,
    lens_len: u32,
    suppress_err_depth: u32,
    path_cur: Option<(VH, u32)>,
}

#[derive(Clone)]
enum CowProgram<'a> {
    Borrowed(&'a JqProgram),
    Owned(Arc<JqProgram>),
}
impl CowProgram<'_> {
    #[inline]
    fn as_ref(&self) -> &JqProgram {
        match self {
            Self::Borrowed(p) => p,
            Self::Owned(p) => p,
        }
    }
}

struct RowState {
    pc: usize,
    backtracking: bool,
    val_top: u32,
    val_depth: u32,
    cur_env: u32,
    call_top: u32,
    path_mark_top: u32,
    paused_top: u32,
    closure_env_watermark: u32,
    next_label_id: u64,
    next_prov: u32,
    steps: u64,
    input_cursor: usize,
    suppress_err_depth: u32,
    lens_status: u8,
    vals: Vec<(VH, u32, u32)>,
    envs: Vec<EnvFrame>,
    calls: Vec<CallNode>,
    acc_heap: Vec<(VH, u32)>,
    forks: Vec<(ForkKind, ForkSnap)>,
    path_tape: Vec<VH>,
    path_marks: Vec<PathMark>,
    paused_nodes: Vec<(u32, VH, u32, u32)>,
    closure_args: Vec<ClosureVal>,
    lens_stack: Vec<LensFrame>,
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
    consts: Vec<VH>,
    key_handles: Vec<VH>,
    globals: Vec<VH>,
    uses_globals: bool,
    uses_path: bool,
    globals_in_wm: bool,
    inited: u8,
    consts_gen: u64,
    globals_reset_gen: u64,
    st: RowState,
    uuid_counter: u64,
    #[cfg(feature = "engine-peg")]
    regex_cache: RegexCache,
    #[cfg(feature = "engine-peg")]
    regex_scratch: RegexScratch,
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
            #[cfg(feature = "engine-peg")]
            regex_cache: RegexCache::default(),
            #[cfg(feature = "engine-peg")]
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
        (s.pc, s.backtracking, s.val_top, s.val_depth, s.cur_env) = (0, false, STACK_EMPTY, 0, 0);
        (s.call_top, s.path_mark_top, s.paused_top) = (STACK_EMPTY, STACK_EMPTY, STACK_EMPTY);
        (
            s.closure_env_watermark,
            s.next_label_id,
            s.next_prov,
            s.steps,
            s.input_cursor,
            s.suppress_err_depth,
            s.lens_status,
        ) = (0, 0, 2, 0, 0, 0, LENS_WRITTEN);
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
                parse_module_data_json(content, store)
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

fn parse_module_data_json(content: &str, store: &mut VmStore<'_>) -> VH {
    #[cfg(feature = "fmt-json")]
    {
        let b = content
            .as_bytes()
            .strip_prefix(&[0xEF, 0xBB, 0xBF])
            .unwrap_or(content.as_bytes());
        let (mut vals, mut pos) = (Vec::new(), 0usize);
        let opts = crate::formats::json::ParseOptions {
            max_depth: super::store::MAX_JSON_DEPTH,
            allow_bom: false,
            allow_trailing: true,
        };
        while let Some(i) = b[pos..].iter().position(|c| !c.is_ascii_whitespace()) {
            pos += i;
            let mut sink = crate::model::TapeSink::new(&b[pos..]);
            let Ok(n) = crate::formats::json::parse_with_options(&b[pos..], &mut sink, opts) else {
                break;
            };
            let Some(val) = sink
                .finish(n)
                .ok()
                .and_then(|t| store.promote_tape_node_owned(&t, 0).ok())
            else {
                break;
            };
            vals.push(val);
            if n == 0 {
                break;
            }
            pos += n as usize;
        }
        store.alloc_array(vals)
    }
    #[cfg(not(feature = "fmt-json"))]
    {
        let _ = content;
        store.alloc_array(Vec::new())
    }
}

#[inline]
fn eval_err(kind: JqEvalErrorKind, msg: &str) -> JqEvalError {
    JqEvalError {
        kind,
        message: String::from(msg),
        exit_code: JqExitCode::Runtime.code(),
    }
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

impl JqVm<'_, '_, '_, '_, '_> {
    #[inline]
    fn key_str(&self, imm: u32) -> &str {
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
    fn path_active(&self) -> bool {
        self.s.st.path_mark_top != STACK_EMPTY
    }

    #[inline(always)]
    fn next_prov(&mut self) -> u32 {
        if !self.s.uses_path {
            return 0;
        }
        let p = self.s.st.next_prov;
        self.s.st.next_prov = p.wrapping_add(1).max(2);
        p
    }

    #[inline(always)]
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

    #[inline(always)]
    fn push_val(&mut self, v: VH) -> Result<(), JqEvalError> {
        let p = self.next_prov();
        self.push_val_prov(v, p)
    }

    #[inline(always)]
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

    #[inline(always)]
    fn pop_val(&mut self) -> VH {
        self.pop_val_prov().0
    }

    #[inline(always)]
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
    fn push_fork(&mut self, kind: ForkKind) -> Result<(), JqEvalError> {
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
    fn restore_snap(s: &mut RowState, f: ForkSnap) {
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
        if slot as usize >= env.locals.len() {
            env.locals.resize(slot as usize + 1, VH::NULL);
            env.local_provs.resize(slot as usize + 1, 0);
        }
        env.locals[slot as usize] = val;
        env.local_provs[slot as usize] = prov;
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

    fn set_acc(&mut self, reg_a: u16, val: VH, prov: u32) -> Result<(), JqEvalError> {
        let abs = self.s.st.envs[self.s.st.cur_env as usize].acc_base as usize + reg_a as usize;
        if abs >= MAX_ACC_HEAP {
            return Err(eval_err(
                JqEvalErrorKind::Memory,
                "accumulator heap limit exceeded",
            ));
        }
        if abs >= self.s.st.acc_heap.len() {
            self.s.st.acc_heap.resize(abs + 1, (VH::NULL, 0));
        }
        self.s.st.acc_heap[abs] = (val, prov);
        Ok(())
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
    fn check_path_target(&self, target: VH, target_prov: u32) -> bool {
        !self.path_active() || {
            let m = self.s.st.path_marks[self.s.st.path_mark_top as usize];
            same_path_val(target, target_prov, m.cur_val, m.cur_prov)
        }
    }

    #[inline]
    fn record_path_step(
        &mut self,
        step: VH,
        cur_val: VH,
        cur_prov: u32,
    ) -> Result<(), JqEvalError> {
        if self.path_active() {
            if self.s.st.path_tape.len() >= self.cfg.max_stack_depth {
                return Err(eval_err(
                    JqEvalErrorKind::Depth,
                    "path tape depth limit exceeded",
                ));
            }
            let top = self.s.st.path_mark_top as usize;
            self.s.st.path_tape.push(step);
            self.s.st.path_marks[top].cur_val = cur_val;
            self.s.st.path_marks[top].cur_prov = cur_prov;
            self.store.allocs_since_check = self.store.allocs_since_check.saturating_add(1);
        }
        Ok(())
    }

    #[inline]
    fn rearm_tries(forks: &mut [(ForkKind, ForkSnap)], disarmed: &[usize]) {
        let len = forks.len();
        for &ti in disarmed {
            if let Some((ForkKind::Try(_, _, _, a), _)) =
                (ti < len).then(|| forks.get_mut(ti)).flatten()
            {
                *a = true;
            }
        }
    }

    fn throw_value(&mut self, err_val: VH) -> Result<usize, JqEvalError> {
        let break_lid = extract_jq_label_id(err_val, self.store);
        let mut disarmed = Vec::new();
        while let Some((kind, snap)) = self.s.st.forks.pop() {
            let hit = match kind {
                ForkKind::TryDisarm(ti) => {
                    disarmed.push(ti);
                    continue;
                }
                ForkKind::Label(lid, break_pc) if break_lid == Some(lid) => Some((break_pc, None)),
                ForkKind::Try(handler_pc, opt_suppress, _, true) => {
                    Some((handler_pc, Some(opt_suppress)))
                }
                _ => None,
            };
            if let Some((npc, catch)) = hit {
                Self::rearm_tries(&mut self.s.st.forks, &disarmed);
                Self::restore_snap(&mut self.s.st, snap);
                if let Some(opt_sup) = catch {
                    if !opt_sup {
                        let _ = self.pop_val();
                    }
                    self.push_val(err_val)?;
                }
                return Ok(npc);
            }
        }
        let msg = self.format_val_or_short(err_val);
        Err(eval_err(JqEvalErrorKind::Runtime, &msg))
    }

    fn format_val_or_short(&self, h: VH) -> String {
        self.store.str_ref(&h).map_or_else(
            || {
                let lim = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, None);
                let mut out = String::new();
                super::jq::write_handle_json_checked(
                    h,
                    self.store,
                    &mut out,
                    lim.str_limit(),
                    lim.max_work,
                    lim.cancel,
                )
                .map_or_else(|_| self.short(h), |()| out)
            },
            String::from,
        )
    }

    #[inline(always)]
    fn is_error_suppressed(&self) -> bool {
        if self.s.st.suppress_err_depth == 0 {
            return false;
        }
        for (kind, _) in self.s.st.forks.iter().rev() {
            if let &ForkKind::Try(_, opt_sup, alt, true) = kind {
                return opt_sup || alt;
            }
        }
        false
    }

    /// Zero-alloc unwind to the innermost armed silent `?`/`try` or `?//` handler.
    #[inline]
    fn throw_suppressed(&mut self) -> Result<usize, JqEvalError> {
        let mut disarmed_inline = [0usize; 8];
        let mut disarmed_len = 0usize;
        let mut disarmed_ovf = Vec::new();
        while let Some((kind, snap)) = self.s.st.forks.pop() {
            match kind {
                ForkKind::TryDisarm(ti) => {
                    if disarmed_len < disarmed_inline.len() {
                        disarmed_inline[disarmed_len] = ti;
                        disarmed_len += 1;
                    } else {
                        disarmed_ovf.push(ti);
                    }
                }
                ForkKind::Try(handler_pc, opt_sup, _, true) => {
                    Self::rearm_tries(&mut self.s.st.forks, &disarmed_inline[..disarmed_len]);
                    if !disarmed_ovf.is_empty() {
                        Self::rearm_tries(&mut self.s.st.forks, &disarmed_ovf);
                    }
                    Self::restore_snap(&mut self.s.st, snap);
                    if !opt_sup {
                        let _ = self.pop_val();
                    }
                    self.push_val_prov(VH::NULL, 0)?;
                    return Ok(handler_pc);
                }
                _ => {}
            }
        }
        Err(eval_err(JqEvalErrorKind::Runtime, "runtime error"))
    }

    #[inline]
    fn throw_or_cancel(&mut self, msg: String) -> Result<usize, JqEvalError> {
        if let Some(err) = classify_limit_error(&msg, self.hooks.cancel) {
            return Err(err);
        }
        if self.is_error_suppressed() {
            return self.throw_suppressed();
        }
        self.throw_msg(msg)
    }

    #[inline]
    fn throw_msg(&mut self, msg: String) -> Result<usize, JqEvalError> {
        if self.is_error_suppressed() {
            return self.throw_suppressed();
        }
        let h = self.store.alloc_owned_str(msg.as_bytes());
        self.throw_value(h)
    }

    #[inline]
    fn live_mem_bytes(&self) -> usize {
        let s = &self.s.st;
        self.store.estimated_owned_bytes().saturating_add(
            s.envs.len() * 64 + s.vals.len() * 24 + s.forks.len() * 64 + s.acc_heap.len() * 16,
        )
    }

    fn compact_store(&mut self, outputs: &mut [VH], row_input: &mut VH, extra_gc: &mut [VH]) {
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

    fn enter_func(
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

    fn check_mem(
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

    #[inline(always)]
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

    #[inline(always)]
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
                Err(_) => {
                    let real_tid = if tid == LINE_TAPE_ID {
                        self.store.materialize_line_tape().unwrap_or(tid)
                    } else {
                        tid
                    };
                    super::sq_builtins::tree_markup_field(real_tid, nidx, kb, missing, self.store)
                }
            };
        }
        if target.tag() == VT::ArenaObj {
            return Some(
                self.store
                    .get_object_field(target.arena_slot().unwrap(), kb)
                    .unwrap_or(missing),
            );
        }
        let tu = unbox_primitive(target, self.store);
        match type_name_of(tu, self.store) {
            "null" | "absent" => Some(missing),
            "object" => Some(lookup_field_bytes(tu, kb, self.store).unwrap_or(missing)),
            _ => None,
        }
    }

    #[inline]
    fn array_slot_len(&self, slot: u32) -> usize {
        match self.store.arena.slot(slot).map(|s| &s.kind) {
            Some(ASK::Array(v)) => v.len(),
            _ => 0,
        }
    }

    fn backtrack_step(&mut self) -> Result<Option<(usize, bool)>, JqEvalError> {
        if let Some(&(ForkKind::TreeArrIter(ipc, tid, cur, end), snap)) = self.s.st.forks.last() {
            Self::restore_snap(&mut self.s.st, snap);
            if let Some((nxt, elem)) = self.step_tree_elem(tid, cur, end) {
                if nxt < end {
                    if let ForkKind::TreeArrIter(_, _, ref mut c, _) =
                        self.s.st.forks.last_mut().unwrap().0
                    {
                        *c = nxt;
                    }
                } else {
                    self.s.st.forks.pop();
                }
                self.push_val_prov(elem, 0)?;
                return Ok(Some((ipc + 1, false)));
            }
            self.s.st.forks.pop();
            return Ok(Some((0, true)));
        }
        if let Some((ForkKind::Iter(ipc, cont, cont_prov, nidx, cur), snap)) =
            self.s.st.forks.last().map(|(k, s)| (k, *s))
        {
            let (ipc, cont, cont_prov, nidx, cur) = (*ipc, *cont, *cont_prov, *nidx, *cur);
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
                    if let ForkKind::Iter(_, _, _, ni, cr) =
                        &mut self.s.st.forks.last_mut().unwrap().0
                    {
                        (*ni, *cr) = (nidx + 1, st.next_cursor);
                    }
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
        if let Some((ForkKind::RangeInt(rpc, cur, to, by), snap)) =
            self.s.st.forks.last().map(|(k, s)| (k, *s))
        {
            let (rpc, cur, to, by) = (*rpc, *cur, *to, *by);
            Self::restore_snap(&mut self.s.st, snap);
            if in_range_i64(cur, to, by) {
                if let Some(nxt) = cur.checked_add(by).filter(|&n| in_range_i64(n, to, by)) {
                    if let ForkKind::RangeInt(_, c, _, _) =
                        &mut self.s.st.forks.last_mut().unwrap().0
                    {
                        *c = nxt;
                    }
                } else {
                    self.s.st.forks.pop();
                }
                self.push_val(VH::from_i64(cur))?;
                return Ok(Some((rpc + 1, false)));
            }
            self.s.st.forks.pop();
            return Ok(Some((0, true)));
        }
        let Some((kind, snap)) = self.s.st.forks.pop() else {
            return Ok(None);
        };
        match kind {
            ForkKind::TryDisarm(ti) => {
                if let Some((ForkKind::Try(_, _, _, a), _)) = self.s.st.forks.get_mut(ti) {
                    *a = true;
                }
            }
            ForkKind::Try(..) | ForkKind::Label(..) => {}
            ForkKind::Comma(tpc, v, vp) => {
                Self::restore_snap(&mut self.s.st, snap);
                self.store.mark_shared(v);
                self.push_val_prov(v, vp)?;
                return Ok(Some((tpc, false)));
            }
            ForkKind::RangeVal(rv) => {
                let (rpc, cur, to, by, asc) = *rv;
                Self::restore_snap(&mut self.s.st, snap);
                let work = core::cell::Cell::new(0usize);
                let lim = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
                let add_res = eval_jq_binop(JqBinOp::Add, cur, by, self.store, lim);
                self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
                match add_res {
                    Ok(nxt) if range_val_cond(nxt, to, asc, self.store) => {
                        self.push_fork(ForkKind::RangeVal(Box::new((rpc, nxt, to, by, asc))))?;
                        self.push_val(nxt)?;
                        return Ok(Some((rpc + 1, false)));
                    }
                    Ok(_) => {}
                    Err(msg) => return Ok(Some((self.throw_or_cancel(msg)?, false))),
                }
            }
            ForkKind::Inputs(ipc) => {
                Self::restore_snap(&mut self.s.st, snap);
                if self.s.st.input_cursor < self.hooks.extra_inputs.len() {
                    let v = self.hooks.extra_inputs[self.s.st.input_cursor];
                    self.s.st.input_cursor += 1;
                    if self.s.st.input_cursor < self.hooks.extra_inputs.len() {
                        self.push_fork(ForkKind::Inputs(ipc))?;
                    }
                    self.push_val(v)?;
                    return Ok(Some((ipc + 1, false)));
                }
            }
            ForkKind::EmbedStream(mut es) => {
                Self::restore_snap(&mut self.s.st, snap);
                if es.2 < es.1.len() {
                    let (epc, v) = (es.0, es.1[es.2]);
                    es.2 += 1;
                    if es.2 < es.1.len() {
                        self.push_fork(ForkKind::EmbedStream(es))?;
                    }
                    self.push_val(v)?;
                    return Ok(Some((epc + 1, false)));
                }
            }
            ForkKind::LensEmpty(epc) => {
                Self::restore_snap(&mut self.s.st, snap);
                return Ok(Some((epc, false)));
            }
            ForkKind::Iter(..) | ForkKind::TreeArrIter(..) | ForkKind::RangeInt(..) => {
                unreachable!()
            }
        }
        Ok(Some((0, true)))
    }

    #[inline(always)]
    fn exec_field(
        &mut self,
        imm32: u32,
        opt: bool,
        missing: VH,
    ) -> Result<Option<usize>, JqEvalError> {
        let (target, target_prov) = self.pop_val_prov();
        let kb = self
            .prog
            .key_consts
            .get(imm32 as usize)
            .map_or(&b""[..], String::as_bytes);
        if self.path_active() && !self.check_path_target(target, target_prov) {
            if self.is_error_suppressed() {
                return Ok(Some(self.throw_suppressed()?));
            }
            let kh = self
                .s
                .key_handles
                .get(imm32 as usize)
                .copied()
                .unwrap_or_else(|| self.store.alloc_owned_str(kb));
            let msg = alloc::format!(
                "Invalid path expression near attempt to access element {} of {}",
                self.short(kh),
                self.short(target)
            );
            return Ok(Some(self.throw_msg(msg)?));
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
            if self.is_error_suppressed() {
                return Ok(Some(self.throw_suppressed()?));
            }
            let kh = self.lens_key_handle(imm32, kb);
            return Ok(Some(self.throw_msg(alloc::format!(
                "Cannot index {} with string ({})",
                type_name_of(target, self.store),
                self.short(kh)
            ))?));
        };
        let child_prov = if self.s.uses_path {
            let cp = mix_prov_bytes(target_prov, kb);
            if self.path_active() {
                let kh = self.lens_key_handle(imm32, kb);
                self.record_path_step(kh, v, cp)?;
            }
            cp
        } else {
            0
        };
        self.push_val_prov(v, child_prov)?;
        Ok(None)
    }

    #[inline]
    fn lens_key_handle(&mut self, key_id: u32, kb: &[u8]) -> VH {
        self.s
            .key_handles
            .get(key_id as usize)
            .copied()
            .unwrap_or_else(|| self.store.alloc_owned_str(kb))
    }

    #[inline]
    fn lens_obj_slot(&mut self, container: VH) -> u32 {
        match container.tag() {
            VT::ArenaObj => container.arena_slot().unwrap(),
            VT::TreeNode => {
                let (tid, nidx) = container.as_tree_node().unwrap();
                let real_tid = if tid == LINE_TAPE_ID {
                    self.store.materialize_line_tape().unwrap_or(tid)
                } else {
                    tid
                };
                promote_tree_object_shallow(self.store, real_tid, nidx).unwrap()
            }
            _ => promote_variant_object(container, self.store).unwrap(),
        }
    }

    fn exec_modify_lens(&mut self, flags: u8, imm32: u32) -> Result<Option<usize>, JqEvalError> {
        macro_rules! throw_sup_or {
            ($mk:expr) => {{
                if self.is_error_suppressed() {
                    return Ok(Some(self.throw_suppressed()?));
                }
                let msg = $mk;
                return Ok(Some(self.throw_msg(msg)?));
            }};
        }
        match flags {
            // 0 = EnterField(key_id)
            0 => {
                let target = unbox_primitive(self.pop_val(), self.store);
                let kb = self
                    .prog
                    .key_consts
                    .get(imm32 as usize)
                    .map_or(&b""[..], String::as_bytes);
                let entry = match target.tag() {
                    VT::Null | VT::Absent => Some((false, true, VH::NULL)),
                    VT::ArenaObj => Some(
                        match self
                            .store
                            .get_object_field(target.arena_slot().unwrap(), kb)
                        {
                            Some(v) => (true, false, v),
                            None => (false, false, VH::NULL),
                        },
                    ),
                    VT::TreeNode => {
                        let (tid, nidx) = target.as_tree_node().unwrap();
                        match self
                            .store
                            .tape_view(tid)
                            .and_then(|tv| tv.nodes.get(nidx as usize)?.kind())
                        {
                            Some(NodeKind::Null) | None => Some((false, true, VH::NULL)),
                            Some(NodeKind::Object) => {
                                let hit = self
                                    .store
                                    .tape_view(tid)
                                    .and_then(|tv| tv.field_node(nidx, kb));
                                Some(match hit {
                                    Some(vi) => {
                                        (true, false, self.store.tree_node_to_handle(tid, vi))
                                    }
                                    None => (false, false, VH::NULL),
                                })
                            }
                            _ => None,
                        }
                    }
                    VT::VariantRef => match type_name_of(target, self.store) {
                        "null" => Some((false, true, VH::NULL)),
                        "object" => Some(match lookup_field_bytes(target, kb, self.store) {
                            Some(v) => (true, false, v),
                            None => (false, false, VH::NULL),
                        }),
                        _ => None,
                    },
                    _ => None,
                };
                let Some((was_present, is_null, child)) = entry else {
                    throw_sup_or!({
                        let kh = self.lens_key_handle(imm32, kb);
                        alloc::format!(
                            "Cannot index {} with string ({})",
                            type_name_of(target, self.store),
                            self.short(kh)
                        )
                    });
                };
                self.s.st.lens_stack.push(LensFrame::Field {
                    container: target,
                    key_id: imm32,
                    was_present,
                    is_null,
                });
                self.push_val_prov(child, 0)?;
                Ok(None)
            }
            // 1 = EnterIndex(const_id)
            1 => {
                let target = unbox_primitive(self.pop_val(), self.store);
                let raw_idx = self
                    .s
                    .consts
                    .get(imm32 as usize)
                    .and_then(|h| h.as_i64())
                    .unwrap_or(0);
                let (container, is_null) = match type_name_of(target, self.store) {
                    "null" | "absent" => (target, true),
                    "array" => match promote_container(target, self.store) {
                        Ok(p) => (p, false),
                        Err(m) => return Ok(Some(self.throw_msg(m)?)),
                    },
                    ty => {
                        throw_sup_or!(alloc::format!("Cannot index {ty} with number ({raw_idx})"))
                    }
                };
                let (resolved_u, child) = if is_null {
                    (None, VH::NULL)
                } else {
                    let slot = container.arena_slot().unwrap();
                    let len = self.array_slot_len(slot);
                    let adj = if raw_idx < 0 {
                        raw_idx + len as i64
                    } else {
                        raw_idx
                    };
                    if adj >= 0 && (adj as usize) < len {
                        let u = adj as usize;
                        (
                            Some(u),
                            self.store.get_array_elem(slot, u).unwrap_or(VH::NULL),
                        )
                    } else {
                        (None, VH::NULL)
                    }
                };
                self.s.st.lens_stack.push(LensFrame::Index {
                    container,
                    raw_idx,
                    resolved_u,
                    is_null,
                });
                self.push_val_prov(child, 0)?;
                Ok(None)
            }
            // 2 = EnterIter(done_pc)
            2 => {
                let target = unbox_primitive(self.pop_val(), self.store);
                let ty = type_name_of(target, self.store);
                match ty {
                    "array" => {
                        if let Some((tid, nidx)) = target.as_tree_node()
                            && let Some((end, len)) = self.store.tape_view(tid).and_then(|tv| {
                                let an = *tv.nodes.get(nidx as usize)?;
                                Some((
                                    nidx.saturating_add(an.n()).min(tv.nodes.len() as u32),
                                    tv.container_len(nidx).unwrap_or(0) as usize,
                                ))
                            })
                        {
                            let Some((nxt, elem)) = self.step_tree_elem(tid, nidx + 1, end) else {
                                let empty = self.store.alloc_array(Vec::new());
                                self.s.st.lens_status = LENS_WRITTEN;
                                self.push_val(empty)?;
                                return Ok(Some(imm32 as usize));
                            };
                            self.s.st.lens_stack.push(LensFrame::IterArr {
                                src: LensIterSrc::Tree { tid, cur: nxt, end },
                                out: Vec::with_capacity(len),
                            });
                            self.push_val_prov(elem, 0)?;
                            return Ok(None);
                        }
                        let (src, elem, cap) = if target.tag() == VT::ArenaArr {
                            let slot = target.arena_slot().unwrap();
                            self.store.mark_shared(target);
                            let len = self.array_slot_len(slot);
                            if len == 0 {
                                let empty = self.store.alloc_array(Vec::new());
                                self.s.st.lens_status = LENS_WRITTEN;
                                self.push_val(empty)?;
                                return Ok(Some(imm32 as usize));
                            }
                            let e = self.store.get_array_elem(slot, 0).unwrap_or(VH::NULL);
                            (LensIterSrc::Arena { slot, idx: 1, len }, e, len)
                        } else {
                            let promoted = match promote_container(target, self.store) {
                                Ok(p) => p,
                                Err(m) => return Ok(Some(self.throw_msg(m)?)),
                            };
                            let elems = array_elements(promoted, self.store).unwrap_or_default();
                            if elems.is_empty() {
                                let empty = self.store.alloc_array(Vec::new());
                                self.s.st.lens_status = LENS_WRITTEN;
                                self.push_val(empty)?;
                                return Ok(Some(imm32 as usize));
                            }
                            let (e, cap) = (elems[0], elems.len());
                            (LensIterSrc::Vec { elems, idx: 1 }, e, cap)
                        };
                        self.s.st.lens_stack.push(LensFrame::IterArr {
                            src,
                            out: Vec::with_capacity(cap),
                        });
                        self.push_val_prov(elem, 0)?;
                        Ok(None)
                    }
                    "object" => {
                        let pairs: Vec<(VH, VH)> = if let Some((tid, nidx)) = target.as_tree_node()
                        {
                            let raw = self
                                .store
                                .tape_view(tid)
                                .map(|tv| tv.object_pairs(nidx as usize))
                                .unwrap_or_default();
                            raw.into_iter()
                                .map(|(ki, vi)| {
                                    (
                                        self.store.tree_node_to_handle(tid, ki),
                                        self.store.tree_node_to_handle(tid, vi),
                                    )
                                })
                                .collect()
                        } else {
                            let promoted = match promote_container(target, self.store) {
                                Ok(p) => p,
                                Err(m) => return Ok(Some(self.throw_msg(m)?)),
                            };
                            let slot = promoted.arena_slot().unwrap();
                            let shared = self.store.arena.is_shared(slot);
                            let es = match self.store.arena.slot(slot).map(|s| &s.kind) {
                                Some(ASK::Object(o)) => o.entries.clone(),
                                _ => Vec::new(),
                            };
                            if shared {
                                for &(_, v) in &es {
                                    self.store.mark_shared(v);
                                }
                            }
                            es
                        };
                        if pairs.is_empty() {
                            let empty = self.store.alloc_object(Vec::new());
                            self.s.st.lens_status = LENS_WRITTEN;
                            self.push_val(empty)?;
                            return Ok(Some(imm32 as usize));
                        }
                        let (first_v, cap) = (pairs[0].1, pairs.len());
                        self.s.st.lens_stack.push(LensFrame::IterObj {
                            pairs,
                            idx: 0,
                            out: Vec::with_capacity(cap),
                        });
                        self.push_val_prov(first_v, 0)?;
                        Ok(None)
                    }
                    _ => throw_sup_or!(alloc::format!(
                        "Cannot iterate over {ty} ({})",
                        self.short(target)
                    )),
                }
            }
            // 3 = ArmLeaf(empty_pc)
            3 => {
                self.push_fork(ForkKind::LensEmpty(imm32 as usize))?;
                Ok(None)
            }
            // 4 = CommitLeaf
            4 => {
                if let Some(pos) = self
                    .s
                    .st
                    .forks
                    .iter()
                    .rposition(|(k, _)| matches!(k, ForkKind::LensEmpty(_)))
                {
                    self.s.st.forks.truncate(pos);
                }
                self.s.st.lens_status = LENS_WRITTEN;
                Ok(None)
            }
            // 5 = EmptyLeaf
            5 => {
                let _ = self.pop_val();
                self.s.st.lens_status = LENS_DELETED;
                self.push_val_prov(VH::ABSENT, 0)?;
                Ok(None)
            }
            // 6 = Exit(loop_pc)
            _ => {
                let child = self.pop_val();
                let status = self.s.st.lens_status;
                match self.s.st.lens_stack.last_mut() {
                    Some(LensFrame::IterArr { src, out }) => {
                        if status != LENS_DELETED {
                            out.push(child);
                        }
                        let next_elem = match src {
                            LensIterSrc::Tree { tid, cur, end } if *cur < *end => {
                                let (tid, cv) = (*tid, *cur);
                                let fast = self.store.tape_view(tid).map(|tv| {
                                    let n = tv.nodes[cv as usize];
                                    *cur = cv.saturating_add(if n.is_container() {
                                        n.n().max(1)
                                    } else {
                                        1
                                    });
                                    if n.is_container() {
                                        Some(VH::from_tree_node(tid, cv))
                                    } else {
                                        tv.decode_scalar_inline(n)
                                    }
                                });
                                fast.map(|opt| {
                                    opt.unwrap_or_else(|| self.store.tree_node_to_handle(tid, cv))
                                })
                            }
                            LensIterSrc::Arena { slot, idx, len } if *idx < *len => {
                                let i = *idx;
                                *idx += 1;
                                Some(self.store.get_array_elem(*slot, i).unwrap_or(VH::NULL))
                            }
                            LensIterSrc::Vec { elems, idx } if *idx < elems.len() => {
                                let e = elems[*idx];
                                *idx += 1;
                                Some(e)
                            }
                            _ => None,
                        };
                        if let Some(ne) = next_elem {
                            self.push_val_prov(ne, 0)?;
                            return Ok(Some(imm32 as usize));
                        }
                        if let Some(LensFrame::IterArr { out, .. }) = self.s.st.lens_stack.pop() {
                            let arr = self.store.alloc_array(out);
                            self.s.st.lens_status = LENS_WRITTEN;
                            self.push_val(arr)?;
                        }
                        Ok(None)
                    }
                    Some(LensFrame::IterObj { pairs, idx, out }) => {
                        if status != LENS_DELETED {
                            out.push((pairs[*idx].0, child));
                        }
                        *idx += 1;
                        if *idx < pairs.len() {
                            let nv = pairs[*idx].1;
                            self.push_val_prov(nv, 0)?;
                            return Ok(Some(imm32 as usize));
                        }
                        if let Some(LensFrame::IterObj { out, .. }) = self.s.st.lens_stack.pop() {
                            let obj = self.store.alloc_object(out);
                            self.s.st.lens_status = LENS_WRITTEN;
                            self.push_val(obj)?;
                        }
                        Ok(None)
                    }
                    _ => {
                        let Some(frame) = self.s.st.lens_stack.pop() else {
                            return Ok(None);
                        };
                        match frame {
                            LensFrame::Field {
                                container,
                                key_id,
                                was_present,
                                is_null,
                            } => {
                                if status == LENS_NOOP
                                    || (status == LENS_DELETED && (is_null || !was_present))
                                {
                                    self.s.st.lens_status = LENS_NOOP;
                                    self.push_val(container)?;
                                    return Ok(None);
                                }
                                let kb = self
                                    .prog
                                    .key_consts
                                    .get(key_id as usize)
                                    .map_or(&b""[..], String::as_bytes);
                                let out = if status == LENS_DELETED {
                                    let slot = self.lens_obj_slot(container);
                                    self.store.remove_object_field_bytes(slot, kb)
                                } else {
                                    let kh = self.lens_key_handle(key_id, kb);
                                    if is_null {
                                        self.store.alloc_object(vec![(kh, child)])
                                    } else {
                                        let slot = self.lens_obj_slot(container);
                                        self.store.set_object_field(slot, kh, child)
                                    }
                                };
                                self.s.st.lens_status = LENS_WRITTEN;
                                self.push_val(out)?;
                                Ok(None)
                            }
                            LensFrame::Index {
                                container,
                                raw_idx,
                                resolved_u,
                                is_null,
                            } => {
                                if status == LENS_NOOP
                                    || (status == LENS_DELETED && (is_null || resolved_u.is_none()))
                                {
                                    self.s.st.lens_status = LENS_NOOP;
                                    self.push_val(container)?;
                                    return Ok(None);
                                }
                                let out = if status == LENS_DELETED {
                                    self.store.array_remove(
                                        container.arena_slot().unwrap(),
                                        resolved_u.unwrap(),
                                    )
                                } else {
                                    let len = if is_null {
                                        0
                                    } else {
                                        self.array_slot_len(container.arena_slot().unwrap())
                                    };
                                    let adj = if raw_idx < 0 {
                                        raw_idx + len as i64
                                    } else {
                                        raw_idx
                                    };
                                    if adj < 0 {
                                        return Ok(Some(self.throw_msg(String::from(
                                            "Out of bounds negative array index",
                                        ))?));
                                    }
                                    if adj > 1_000_000 {
                                        return Ok(Some(
                                            self.throw_msg(String::from("Array index too large"))?,
                                        ));
                                    }
                                    let u = adj as usize;
                                    if is_null {
                                        let mut v = vec![VH::NULL; u + 1];
                                        v[u] = child;
                                        self.store.alloc_array(v)
                                    } else {
                                        self.store.array_set(
                                            container.arena_slot().unwrap(),
                                            u,
                                            child,
                                        )
                                    }
                                };
                                self.s.st.lens_status = LENS_WRITTEN;
                                self.push_val(out)?;
                                Ok(None)
                            }
                            LensFrame::IterArr { .. } | LensFrame::IterObj { .. } => unreachable!(),
                        }
                    }
                }
            }
        }
    }

    fn exec_path_begin(&mut self, flags: u8, row_input: VH) -> Result<(), JqEvalError> {
        let s = &mut self.s.st;
        match flags {
            1 if s.path_mark_top != STACK_EMPTY || s.paused_top != STACK_EMPTY => {
                let (cv, cp) = if s.path_mark_top != STACK_EMPTY {
                    let m = s.path_marks[s.path_mark_top as usize];
                    (m.cur_val, m.cur_prov)
                } else {
                    (VH::NULL, 0)
                };
                let nid = s.paused_nodes.len() as u32;
                s.paused_nodes.push((s.path_mark_top, cv, cp, s.paused_top));
                (s.paused_top, s.path_mark_top) = (nid, STACK_EMPTY);
            }
            1 => {}
            2 if s.paused_top != STACK_EMPTY => {
                let (saved, cv, cp, prev) = s.paused_nodes[s.paused_top as usize];
                (s.paused_top, s.path_mark_top) = (prev, saved);
                if saved != STACK_EMPTY {
                    let m = &mut s.path_marks[saved as usize];
                    (m.cur_val, m.cur_prov) = (cv, cp);
                }
            }
            2 => s.path_mark_top = STACK_EMPTY,
            _ => {
                if s.path_marks.len() >= self.cfg.max_stack_depth {
                    return Err(eval_err(
                        JqEvalErrorKind::Depth,
                        "VM path mark depth limit exceeded",
                    ));
                }
                let (root, root_prov) = if s.val_top == STACK_EMPTY {
                    (row_input, 1)
                } else {
                    self.peek_val_prov(0)
                };
                let s = &mut self.s.st;
                let idx = s.path_marks.len() as u32;
                s.path_marks.push(PathMark {
                    start: s.path_tape.len() as u32,
                    prev: s.path_mark_top,
                    cur_val: root,
                    cur_prov: root_prov,
                });
                s.path_mark_top = idx;
                self.store.allocs_since_check = self.store.allocs_since_check.saturating_add(1);
            }
        }
        Ok(())
    }

    fn exec_builtin(
        &mut self,
        pc: usize,
        arity: usize,
        imm32: u32,
    ) -> Result<Option<(usize, bool)>, JqEvalError> {
        const PATH_PRESERVE: &[&str] = &[
            "arrays",
            "booleans",
            "iterables",
            "nulls",
            "numbers",
            "objects",
            "scalars",
            "strings",
            "values",
            "debug",
            "stderr",
        ];
        let bname = self
            .prog
            .key_consts
            .get(imm32 as usize)
            .map_or("", String::as_str);
        if self.prog.dialect == crate::ir::EvalDialect::Sq {
            let mut sq_args = vec![VH::NULL; arity];
            for i in (0..arity).rev() {
                sq_args[i] = self.pop_val();
            }
            let out = match super::sq_builtins::eval_sq_builtin(
                bname, &sq_args, self.prog, self.store, self.hooks,
            ) {
                Ok(o) => o,
                Err(m) => return Ok(Some((self.throw_or_cancel(m)?, false))),
            };
            return match out {
                super::sq_builtins::SqBuiltinOut::One(v) => {
                    self.push_val(v)?;
                    Ok(None)
                }
                super::sq_builtins::SqBuiltinOut::Stream(vs) => {
                    if vs.is_empty() {
                        Ok(Some((pc, true)))
                    } else {
                        let first = vs[0];
                        if vs.len() > 1 {
                            self.push_fork(ForkKind::EmbedStream(Box::new((pc, vs, 1))))?;
                        }
                        self.push_val(first)?;
                        Ok(None)
                    }
                }
            };
        }
        if matches!(bname, "input" | "inputs") && arity == 0 {
            let _ = self.pop_val();
            return if self.s.st.input_cursor < self.hooks.extra_inputs.len() {
                let v = self.hooks.extra_inputs[self.s.st.input_cursor];
                self.s.st.input_cursor += 1;
                if bname == "inputs" && self.s.st.input_cursor < self.hooks.extra_inputs.len() {
                    self.push_fork(ForkKind::Inputs(pc))?;
                }
                self.push_val(v)?;
                Ok(None)
            } else if bname == "input" {
                Ok(Some((self.throw_msg(String::from("break"))?, false)))
            } else {
                Ok(Some((pc, true)))
            };
        }
        let (mut sa, mut ha) = ([VH::NULL; 4], Vec::new());
        let args: &mut [VH] = if arity <= 4 {
            &mut sa[..arity]
        } else {
            ha.resize(arity, VH::NULL);
            &mut ha
        };
        for i in 0..arity {
            args[if bname == "range" { arity - 1 - i } else { i }] = self.pop_val();
        }
        let (input, input_prov) = self.pop_val_prov();
        if bname == "range" && (1..=3).contains(&arity) {
            let (from_h, to_h, by_h) = match arity {
                1 => (VH::from_i64(0), args[0], VH::from_i64(1)),
                2 => (args[0], args[1], VH::from_i64(1)),
                _ => (args[0], args[1], args[2]),
            };
            if let (Some(fi), Some(ti), Some(bi)) = (from_h.as_i64(), to_h.as_i64(), by_h.as_i64())
            {
                if !in_range_i64(fi, ti, bi) {
                    return Ok(Some((pc, true)));
                }
                if let Some(nxt) = fi.checked_add(bi).filter(|&n| in_range_i64(n, ti, bi)) {
                    self.push_fork(ForkKind::RangeInt(pc, nxt, ti, bi))?;
                }
                self.push_val(VH::from_i64(fi))?;
                return Ok(None);
            }
            let ord = (!matches!(by_h.tag(), VT::Null | VT::Absent))
                .then(|| {
                    cmp_jq_checked(by_h, VH::from_i64(0), self.store, self.hooks.cancel)
                        .unwrap_or(core::cmp::Ordering::Equal)
                })
                .filter(|&o| o != core::cmp::Ordering::Equal);
            let Some(asc) = ord.map(|o| o == core::cmp::Ordering::Greater) else {
                return Ok(Some((pc, true)));
            };
            if !range_val_cond(from_h, to_h, asc, self.store) {
                return Ok(Some((pc, true)));
            }
            self.push_fork(ForkKind::RangeVal(Box::new((pc, from_h, to_h, by_h, asc))))?;
            self.push_val(from_h)?;
            return Ok(None);
        }
        let work = core::cell::Cell::new(0usize);
        let limits = make_limits(self.cfg, self.s.st.steps, self.hooks.cancel, Some(&work));
        let mut benv = BuiltinEnv {
            now_secs: self.hooks.clock.map_or(0.0, |c| c.now_ns() as f64 / 1e9),
            module_meta: &self.prog.module_meta,
            modulemeta_hook: self.hooks.modulemeta_hook,
            input_filename: self.hooks.input_filename.as_deref(),
            input_line_number: self.hooks.input_line_number,
            debug_out: &mut self.hooks.debug_out,
            limits,
            uuid_counter: &mut self.s.uuid_counter,
            #[cfg(feature = "engine-peg")]
            regex_cache: &mut self.s.regex_cache,
            #[cfg(feature = "engine-peg")]
            regex_scratch: &mut self.s.regex_scratch,
        };
        let res = eval_native_builtin(bname, input, args, self.store, &mut benv);
        self.s.st.steps = self.s.st.steps.saturating_add(work.get() as u64);
        match res {
            Ok(BuiltinOutcome::Value(v)) => {
                if PATH_PRESERVE.contains(&bname) {
                    self.push_val_prov(v, input_prov)?;
                } else {
                    self.push_val(v)?;
                }
                Ok(None)
            }
            Ok(BuiltinOutcome::Backtrack) => Ok(Some((pc, true))),
            Err(msg) => Ok(Some((self.throw_or_cancel(msg)?, false))),
        }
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

        macro_rules! check_mem {
            () => {
                if resv.is_some()
                    || (self.cfg.max_mem_bytes > 0
                        && self.store.estimated_owned_bytes() > self.cfg.max_mem_bytes)
                {
                    self.check_mem(outputs, row_input, resv.as_deref_mut(), extra_gc)?;
                }
            };
        }
        macro_rules! push {
            ($v:expr) => {{
                let v = $v;
                self.push_val(v)?;
            }};
        }
        macro_rules! push_mem {
            ($v:expr) => {{
                push!($v);
                check_mem!();
            }};
        }
        macro_rules! throw {
            ($msg:expr) => {{
                pc = self.throw_msg($msg)?;
                continue;
            }};
        }
        macro_rules! try_throw {
            ($r:expr) => {
                match $r {
                    Ok(v) => v,
                    Err(m) => throw!(m),
                }
            };
        }
        macro_rules! try_opt {
            ($r:expr, $o:expr) => {
                match $r {
                    Ok(v) => v,
                    Err(m) => {
                        if let Some(err) = classify_limit_error(&m, self.hooks.cancel) {
                            return Err(err);
                        }
                        if $o {
                            bt = true;
                            continue;
                        }
                        throw!(m)
                    }
                }
            };
        }
        macro_rules! throw_lazy {
            ($($arg:tt)+) => {{
                pc = if self.is_error_suppressed() {
                    self.throw_suppressed()?
                } else {
                    self.throw_msg(alloc::format!($($arg)+))?
                };
                continue;
            }};
        }
        macro_rules! chk_path { ($t:expr, $p:expr, $($arg:tt)+) => { if self.path_active() && !self.check_path_target($t, $p) { throw_lazy!($($arg)+); } }; }

        if self.hooks.cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(eval_err(JqEvalErrorKind::Cancelled, "cancelled"));
        }
        let mut vm_steps = self.s.st.steps;
        let mut next_poll = vm_steps.saturating_add(256).min(self.cfg.max_steps);

        loop {
            if vm_steps >= next_poll {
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
                    self.check_mem(outputs, row_input, resv.as_deref_mut(), extra_gc)?;
                }
                if self.cfg.max_mem_bytes > 0
                    && self.store.scratch_bytes() >= self.store.compaction_threshold_bytes
                    && self.live_mem_bytes() > self.cfg.max_mem_bytes / 2
                {
                    self.compact_store(outputs, row_input, extra_gc);
                }
                next_poll = vm_steps.saturating_add(256).min(self.cfg.max_steps);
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
                Op::PushBigInt => {
                    let bi = try_throw!(
                        BigIntVal::parse_decimal_ascii(self.key_str(instr.imm32))
                            .ok_or_else(|| String::from("BigInt literal exceeds precision limit"))
                    );
                    push!(self.store.alloc_bigint(bi));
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
                    let ok = try_throw!(eval_bool_dialect(c, dcfg.logic, self.store, false))
                        .as_bool()
                        .unwrap_or(false);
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
                Op::TryBegin => {
                    let alt = (instr.flags & 2) != 0;
                    self.push_fork(ForkKind::Try(instr.imm32 as usize, opt, alt, true))?;
                    if opt || alt {
                        self.s.st.suppress_err_depth =
                            self.s.st.suppress_err_depth.saturating_add(1);
                    }
                }
                Op::TryEnd => {
                    let want = instr.flags == 2;
                    if let Some(ti) = self.s.st.forks.iter().rposition(
                        |(k, _)| matches!(k, ForkKind::Try(_, _, alt, true) if *alt == want),
                    ) {
                        if let ForkKind::Try(_, _, _, ref mut a) = self.s.st.forks[ti].0 {
                            *a = false;
                        }
                        self.push_fork(ForkKind::TryDisarm(ti))?;
                    }
                }
                Op::Label => {
                    let lid = self.s.st.next_label_id;
                    self.s.st.next_label_id += 1;
                    self.set_local(instr.reg_a, VH::from_u64(lid), 0);
                    self.push_fork(ForkKind::Label(lid, instr.imm32 as usize))?;
                }
                Op::Break => {
                    let lid = self
                        .get_local_prov(self.env_up(instr.imm32 as usize), instr.reg_a)
                        .0
                        .as_u64()
                        .unwrap_or(0);
                    let k = self.store.alloc_owned_str(b"__jq");
                    let obj = self.store.alloc_object(vec![(k, VH::from_i64(lid as i64))]);
                    pc = self.throw_value(obj)?;
                    continue;
                }
                Op::Throw => {
                    let ev = if (instr.flags & THROW_STATIC) != 0 {
                        let m = self
                            .prog
                            .key_consts
                            .get(instr.imm32 as usize)
                            .map_or(&b"error"[..], String::as_bytes);
                        self.store.alloc_owned_str(m)
                    } else {
                        self.pop_val()
                    };
                    pc = self.throw_value(ev)?;
                    continue;
                }
                Op::Halt => {
                    let (code, message) = if (instr.flags & HALT_WITH_VALUE) != 0 {
                        let (ch, vh) = self.pop2();
                        (
                            handle_as_f64(ch, self.store).unwrap_or(5.0) as i32,
                            self.format_val_or_short(vh),
                        )
                    } else {
                        (0, String::new())
                    };
                    return Err(JqEvalError {
                        kind: JqEvalErrorKind::Halt(code),
                        message,
                        exit_code: code,
                    });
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
                        push!(fast);
                        pc += 1;
                        continue;
                    }
                    let work = core::cell::Cell::new(0usize);
                    let lim = make_limits(self.cfg, vm_steps, self.hooks.cancel, Some(&work));
                    let res = eval_binop_dialect(op, lhs, rhs, dcfg, self.store, lim);
                    vm_steps = vm_steps.saturating_add(work.get() as u64);
                    self.s.st.steps = vm_steps;
                    let val = match res {
                        Ok(v) => v,
                        Err(m) => {
                            pc = self.throw_or_cancel(m)?;
                            continue;
                        }
                    };
                    push_mem!(val);
                }
                Op::Neg | Op::Not => {
                    let x = self.pop_val();
                    push!(try_throw!(if instr.op == Op::Neg {
                        eval_neg_dialect(x, dcfg, self.store)
                    } else {
                        eval_bool_dialect(x, dcfg.logic, self.store, true)
                    }));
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
                    let (key, _) = self.pop_val_prov();
                    let (tgt, tgt_prov) = self.pop_val_prov();
                    chk_path!(
                        tgt,
                        tgt_prov,
                        "Invalid path expression near attempt to access element {} of {}",
                        self.short(key),
                        self.short(tgt)
                    );
                    let work = core::cell::Cell::new(0usize);
                    let lim = make_limits(self.cfg, vm_steps, self.hooks.cancel, Some(&work));
                    let idx_res = if self.prog.dialect == crate::ir::EvalDialect::Sq
                        && let Some((tid, nidx)) = tgt.as_tree_node()
                        && let Some(idx_vh) = {
                            let real_tid = if tid == LINE_TAPE_ID {
                                self.store.materialize_line_tape().unwrap_or(tid)
                            } else {
                                tid
                            };
                            super::sq_builtins::tree_index_preserve(real_tid, nidx, key, self.store)
                        } {
                        Ok(idx_vh)
                    } else if (opt || self.is_error_suppressed())
                        && !matches!(
                            type_name_of(tgt, self.store),
                            "null" | "absent" | "object" | "array"
                        )
                    {
                        if opt {
                            if missing == VH::ABSENT {
                                self.push_val_prov(VH::ABSENT, 0)?;
                                pc += 1;
                                continue;
                            }
                            bt = true;
                            continue;
                        }
                        pc = self.throw_suppressed()?;
                        continue;
                    } else {
                        eval_jq_index(tgt, key, missing, self.store, lim)
                    };
                    vm_steps = vm_steps.saturating_add(work.get() as u64);
                    self.s.st.steps = vm_steps;
                    let v = match idx_res {
                        Ok(v) => v,
                        Err(m) if opt && missing == VH::ABSENT => {
                            if let Some(err) = classify_limit_error(&m, self.hooks.cancel) {
                                return Err(err);
                            }
                            VH::ABSENT
                        }
                        Err(m) => try_opt!(Err(m), opt),
                    };
                    let child_prov = if self.s.uses_path {
                        let cp = step_prov(tgt_prov, tgt, key, self.store)
                            .unwrap_or_else(|| self.next_prov());
                        if self.path_active() {
                            self.record_path_step(key, v, cp)?;
                        }
                        cp
                    } else {
                        0
                    };
                    self.push_val_prov(v, child_prov)?;
                }
                Op::Slice => {
                    let (end, start) = self.pop2();
                    let (tgt, tgt_prov) = self.pop_val_prov();
                    chk_path!(
                        tgt,
                        tgt_prov,
                        "Invalid path expression near attempt to access element {{\"start\":{},\"end\":{}}} of {}",
                        self.short(start),
                        self.short(end),
                        self.short(tgt)
                    );
                    let v = match eval_jq_slice(tgt, start, end, self.store) {
                        Ok(v) => v,
                        Err(m) if opt && missing == VH::ABSENT => {
                            if let Some(err) = classify_limit_error(&m, self.hooks.cancel) {
                                return Err(err);
                            }
                            VH::ABSENT
                        }
                        Err(m) => try_opt!(Err(m), opt),
                    };
                    let child_prov = self.next_prov();
                    if self.path_active() {
                        let (ks, ke) = (
                            self.store.alloc_owned_str(b"start"),
                            self.store.alloc_owned_str(b"end"),
                        );
                        let so = self.store.alloc_object(vec![(ks, start), (ke, end)]);
                        self.record_path_step(so, v, child_prov)?;
                    }
                    self.push_val_prov(v, child_prov)?;
                }
                Op::Iter | Op::JqIter => {
                    let (top, top_prov) = self.pop_val_prov();
                    chk_path!(
                        top,
                        top_prov,
                        "Invalid path expression near attempt to iterate through {}",
                        self.short(top)
                    );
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
                    let top_mat = self.store.materialize_line_handle(top);
                    let iter_target = if let Some((tid, nidx)) = top_mat.as_tree_node()
                        && self
                            .store
                            .tape_view(tid)
                            .and_then(|tv| tv.object_len_and_dups(nidx as usize))
                            .is_some_and(|(_, dups)| dups)
                    {
                        promote_tree_object_shallow(self.store, tid, nidx)
                            .map_or(top_mat, VH::from_arena_object)
                    } else {
                        top_mat
                    };
                    if let Some(st) = iter_handle_elem(
                        self.store,
                        iter_target,
                        top_prov,
                        0,
                        0,
                        self.path_active(),
                    ) {
                        if st.more {
                            self.store.mark_shared(iter_target);
                            self.push_fork(ForkKind::Iter(
                                pc,
                                iter_target,
                                top_prov,
                                1,
                                st.next_cursor,
                            ))?;
                        }
                        if let Some(ps) = st.path_step {
                            self.record_path_step(ps, st.elem, st.elem_prov)?;
                        }
                        self.push_val_prov(st.elem, st.elem_prov)?;
                    } else if matches!(type_name_of(top, self.store), "array" | "object")
                        || opt
                        || instr.op == Op::Iter
                    {
                        bt = true;
                        continue;
                    } else {
                        throw_lazy!(
                            "Cannot iterate over {} ({})",
                            type_name_of(top, self.store),
                            self.short(top)
                        );
                    }
                }
                Op::FactStep => {
                    let (tgt, name) = if instr.imm32 == u32::MAX {
                        let (kh, t) = self.pop2();
                        (
                            t,
                            try_opt!(
                                self.store.str_ref(&kh).map(String::from).ok_or_else(|| {
                                    String::from("fact/attribute name must be a string")
                                }),
                                opt
                            ),
                        )
                    } else {
                        (self.pop_val(), String::from(self.key_str(instr.imm32)))
                    };
                    push!(try_opt!(
                        eval_fact_step(
                            tgt,
                            &name,
                            (instr.flags & FACT_ATTR) != 0,
                            dcfg.err_mode == ErrorMode::ErrorOnAbsent,
                            self.store
                        ),
                        opt
                    ));
                }
                Op::SetField => {
                    let (nv, raw) = self.pop2();
                    let omit = dcfg.err_mode == ErrorMode::ErrorOnAbsent && nv.tag() == VT::Absent;
                    let kb = self
                        .prog
                        .key_consts
                        .get(instr.imm32 as usize)
                        .map_or(&b""[..], String::as_bytes);
                    push!(try_throw!(eval_set_field(raw, kb, nv, omit, self.store)));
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
                Op::PathEnd => {
                    let (res, res_prov) = self.pop_val_prov();
                    let mark = if self.path_active() {
                        self.s.st.path_marks[self.s.st.path_mark_top as usize]
                    } else {
                        PathMark {
                            start: 0,
                            prev: STACK_EMPTY,
                            cur_val: res,
                            cur_prov: res_prov,
                        }
                    };
                    self.s.st.path_mark_top = mark.prev;
                    let pin = self.s.st.forks.last().map_or(0, |f| f.1.path.0 as usize);
                    if !same_path_val(res, res_prov, mark.cur_val, mark.cur_prov) {
                        self.s.st.path_tape.truncate((mark.start as usize).max(pin));
                        throw!(alloc::format!(
                            "Invalid path expression with result {}",
                            self.short(res)
                        ));
                    }
                    let elems = self.s.st.path_tape[mark.start as usize..].to_vec();
                    self.s.st.path_tape.truncate((mark.start as usize).max(pin));
                    push!(self.store.alloc_array(elems));
                }
                Op::GetPath => {
                    let (ph, _) = self.pop_val_prov();
                    let (tgt, tgt_prov) = self.pop_val_prov();
                    if self.path_active() {
                        chk_path!(
                            tgt,
                            tgt_prov,
                            "Invalid path expression with result {}",
                            self.short(tgt)
                        );
                    }
                    let pp = try_throw!(promote_container(ph, self.store));
                    let steps = array_elements(pp, self.store).unwrap_or_default();
                    let work = core::cell::Cell::new(0usize);
                    let lim = make_limits(self.cfg, vm_steps, self.hooks.cancel, Some(&work));
                    let gp_res = eval_getpath(tgt, pp, self.store, lim);
                    vm_steps = vm_steps.saturating_add(work.get() as u64);
                    self.s.st.steps = vm_steps;
                    let v = match gp_res {
                        Ok(v) => v,
                        Err(m) => {
                            pc = self.throw_or_cancel(m)?;
                            continue;
                        }
                    };
                    let mut cur_p = tgt_prov;
                    let mut cur_v = tgt;
                    for st in steps {
                        cur_p = step_prov(cur_p, cur_v, st, self.store)
                            .unwrap_or_else(|| self.next_prov());
                        if self.path_active() {
                            self.record_path_step(st, v, cur_p)?;
                        }
                        cur_v = v;
                    }
                    if self.path_active() {
                        let m = &mut self.s.st.path_marks[self.s.st.path_mark_top as usize];
                        m.cur_val = v;
                        m.cur_prov = cur_p;
                    }
                    self.push_val_prov(v, cur_p)?;
                }
                Op::SetPath | Op::DelPaths => {
                    push_mem!(if instr.op == Op::SetPath {
                        let ((val, ph), tgt) = (self.pop2(), self.pop_val());
                        try_throw!(eval_setpath(tgt, ph, val, self.store))
                    } else {
                        let (ph, tgt) = self.pop2();
                        try_throw!(eval_delpaths(tgt, ph, self.store))
                    });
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
                    let (elem, (arr_h, arr_p)) = (self.pop_val(), self.get_acc_prov(instr.reg_a));
                    if dcfg.err_mode == ErrorMode::ErrorOnAbsent && elem.tag() == VT::Absent {
                        throw!(String::from("absent value in array literal"));
                    }
                    let (next, np) = if let Some(s) = arr_h.arena_slot() {
                        (self.store.array_push(s, elem), arr_p)
                    } else {
                        (self.store.alloc_array(vec![elem]), self.next_prov())
                    };
                    self.set_acc(instr.reg_a, next, np)?;
                    check_mem!();
                    bt = true;
                    continue;
                }
                Op::ObjInit => {
                    push!(self.store.alloc_object(Vec::new()));
                }
                Op::ObjInsert => {
                    let (val, key) = self.pop2();
                    let (obj_idx, (obj, obj_p)) = (self.s.st.val_top, self.pop_val_prov());
                    let ku = unbox_primitive(key, self.store);
                    if !matches!(ku.tag(), VT::StrInline | VT::StrSpan) {
                        throw_lazy!(
                            "Cannot use {} ({}) as object key",
                            type_name_of(ku, self.store),
                            self.short(ku)
                        );
                    }
                    if dcfg.err_mode == ErrorMode::ErrorOnAbsent && val.tag() == VT::Absent {
                        self.push_val_prov(obj, obj_p)?;
                    } else {
                        if self.s.st.forks.last().is_some_and(|f| obj_idx < f.1.val.2) {
                            self.store.mark_shared(obj);
                        }
                        let nv = self
                            .store
                            .set_object_field(obj.arena_slot().unwrap(), ku, val);
                        self.push_val_prov(nv, obj_p)?;
                        check_mem!();
                    }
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
                    s.closure_args.push(ClosureVal(instr.imm32, s.cur_env));
                }
                Op::CallDef | Op::TailCallDef => {
                    let start = self
                        .s
                        .st
                        .closure_args
                        .len()
                        .saturating_sub(instr.reg_a as usize);
                    let cls = self.s.st.closure_args.drain(start..).collect();
                    let parent = self.env_up(instr.flags as usize);
                    pc = self.enter_func(
                        instr.imm32 as usize,
                        parent,
                        cls,
                        (instr.op == Op::CallDef).then_some(pc + 1),
                    )?;
                    continue;
                }
                Op::CallClosure => {
                    let cl = self.s.st.envs[self.env_up(instr.imm32 as usize) as usize].closures
                        [instr.reg_a as usize];
                    pc = self.enter_func(cl.0 as usize, cl.1, Vec::new(), Some(pc + 1))?;
                    continue;
                }
                Op::FuncRet => {
                    let s = &mut self.s.st;
                    if s.call_top == STACK_EMPTY {
                        bt = true;
                        continue;
                    }
                    let (oc, oe) = (s.call_top, s.cur_env);
                    let oab = s.envs[oe as usize].acc_base;
                    let node = s.calls[oc as usize];
                    (s.call_top, s.cur_env, pc) = (node.prev, node.saved_env, node.ret_pc);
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
                    continue;
                }
                Op::Format => {
                    let v = self.pop_val();
                    let work = core::cell::Cell::new(0usize);
                    let lim = make_limits(self.cfg, vm_steps, self.hooks.cancel, Some(&work));
                    let res = eval_jq_format(
                        JqFormatKind::from_u32(instr.imm32).unwrap_or(JqFormatKind::Text),
                        v,
                        self.store,
                        lim,
                    );
                    vm_steps = vm_steps.saturating_add(work.get() as u64);
                    self.s.st.steps = vm_steps;
                    match res {
                        Ok(out_h) => push_mem!(out_h),
                        Err(m) => {
                            pc = self.throw_or_cancel(m)?;
                            continue;
                        }
                    }
                }
                Op::CallBuiltin => {
                    self.s.st.steps = vm_steps;
                    if let Some((npc, nbt)) =
                        self.exec_builtin(pc, instr.reg_a as usize, instr.imm32)?
                    {
                        vm_steps = self.s.st.steps;
                        (pc, bt) = (npc, nbt);
                        continue;
                    }
                    vm_steps = self.s.st.steps;
                    check_mem!();
                }
                Op::Embed => {
                    let arg2 = ((instr.flags & EMBED_HAS_ARG2) != 0).then(|| self.pop_val());
                    let input = self.pop_val();
                    let Some(spec) = self.prog.embeds.get(instr.imm32 as usize) else {
                        throw!(String::from("invalid embed slot"));
                    };
                    let Some(hook) = self.hooks.embed_hook.as_deref_mut() else {
                        throw!(alloc::format!(
                            "~{}{{...}} requires an EmbedRegistry/hook",
                            spec.lang
                        ));
                    };
                    let vals = match hook.eval_embed(spec, input, arg2, self.store) {
                        Ok(v) => v,
                        Err(m) => {
                            pc = self.throw_or_cancel(m)?;
                            continue;
                        }
                    };
                    if vals.is_empty() {
                        bt = true;
                        continue;
                    }
                    let first = vals[0];
                    if vals.len() > 1 {
                        self.push_fork(ForkKind::EmbedStream(Box::new((pc, vals, 1))))?;
                    }
                    push_mem!(first);
                }
                Op::MakeValClosure => {
                    let s = &mut self.s.st;
                    s.closure_env_watermark = s.closure_env_watermark.max(s.envs.len() as u32);
                    let cur = s.cur_env;
                    push!(VH::from_closure(instr.imm32, cur));
                }
                Op::CallValClosure => {
                    let arity = instr.reg_a as usize;
                    let mut args = Vec::with_capacity(arity);
                    for _ in 0..arity {
                        args.push(self.pop_val_prov());
                    }
                    args.reverse();
                    let callee = self.pop_val();
                    let Some((fid, env_id)) = callee.as_closure() else {
                        throw!(alloc::format!(
                            "cannot call non-function value of type '{}'",
                            type_name_of(callee, self.store)
                        ));
                    };
                    let Some(meta) = self.prog.funcs.get(fid as usize) else {
                        throw!(String::from("invalid closure function id"));
                    };
                    if meta.num_params as usize != arity {
                        throw!(alloc::format!(
                            "function '{}' expects {} arguments, got {arity}",
                            meta.name,
                            meta.num_params
                        ));
                    }
                    pc = self.enter_func(fid as usize, env_id, Vec::new(), Some(pc + 1))?;
                    for (idx, (v, p)) in args.into_iter().enumerate() {
                        self.set_local(idx as u16, v, p);
                    }
                    continue;
                }
                Op::WithFacts => {
                    let count = instr.reg_a as usize;
                    let mut pairs = Vec::with_capacity(count);
                    for _ in 0..count {
                        let (val, key) = self.pop2();
                        let raw_k = self.store.str_ref(&key).unwrap_or("");
                        let is_attr = raw_k.starts_with('&');
                        pairs.push((String::from(raw_k), is_attr, val));
                    }
                    pairs.reverse();
                    let base = self.pop_val();
                    let res = try_throw!(apply_with_facts(base, pairs, self.store));
                    push_mem!(res);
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
                    let n = instr.reg_a as usize;
                    let base = instr.imm32 as usize;
                    let unique = (instr.flags & 1) != 0;
                    let omit_abs = dcfg.err_mode == ErrorMode::ErrorOnAbsent;
                    let mut entries = Vec::with_capacity(n);
                    // Pop `n` values in reverse, then pop the base input beneath them.
                    let mut vals_buf = [VH::NULL; 8];
                    let mut vals_heap = Vec::new();
                    let vals_slice: &mut [VH] = if n <= vals_buf.len() {
                        &mut vals_buf[..n]
                    } else {
                        vals_heap.resize(n, VH::NULL);
                        &mut vals_heap
                    };
                    for i in (0..n).rev() {
                        vals_slice[i] = self.pop_val();
                    }
                    let _ = self.pop_val(); // discard base input
                    let khs = &self.s.key_handles[base..base + n];
                    if unique && !omit_abs {
                        for i in 0..n {
                            entries.push((khs[i], vals_slice[i]));
                        }
                        push_mem!(self.store.alloc_object(entries));
                    } else {
                        let mut obj = self.store.alloc_object(entries);
                        for i in 0..n {
                            let v = vals_slice[i];
                            if omit_abs && v.tag() == VT::Absent {
                                continue;
                            }
                            obj = self
                                .store
                                .set_object_field(obj.arena_slot().unwrap(), khs[i], v);
                        }
                        push_mem!(obj);
                    }
                }
                Op::ModifyLens => {
                    if let Some(npc) = self.exec_modify_lens(instr.flags, instr.imm32)? {
                        pc = npc;
                        continue;
                    }
                    if instr.flags == 6 {
                        check_mem!();
                    }
                }
                Op::SelectField => {
                    let target = self.peek_val_prov(0).0;
                    let kb = self
                        .prog
                        .key_consts
                        .get(instr.imm32 as usize)
                        .map_or(&b""[..], String::as_bytes);
                    let Some(fv) = self.lookup_obj_field_fast(target, kb, missing, false) else {
                        if self.is_error_suppressed() {
                            pc = self.throw_suppressed()?;
                            continue;
                        }
                        let kh = self.lens_key_handle(instr.imm32, kb);
                        let msg = alloc::format!(
                            "Cannot index {} with string ({})",
                            type_name_of(target, self.store),
                            self.short(kh)
                        );
                        pc = self.throw_msg(msg)?;
                        continue;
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
                            let work = core::cell::Cell::new(0usize);
                            let lim =
                                make_limits(self.cfg, vm_steps, self.hooks.cancel, Some(&work));
                            let res = eval_binop_dialect(bop, fv, rhs, dcfg, self.store, lim);
                            vm_steps = vm_steps.saturating_add(work.get() as u64);
                            self.s.st.steps = vm_steps;
                            match res {
                                Ok(v) => is_truthy(v, self.store),
                                Err(m) => {
                                    pc = self.throw_or_cancel(m)?;
                                    continue;
                                }
                            }
                        }
                    };
                    if !keep {
                        let _ = self.pop_val();
                        bt = true;
                        continue;
                    }
                }
            }
            pc += 1;
        }
    }
}

#[inline]
fn same_path_val(v: VH, prov: u32, cur_val: VH, cur_prov: u32) -> bool {
    v == cur_val && (prov == cur_prov || matches!(v.tag(), VT::Null | VT::Bool))
}

#[inline]
fn step_prov(base: u32, tgt: VH, key: VH, store: &mut VmStore<'_>) -> Option<u32> {
    let key = unbox_primitive(key, store);
    if let Some(s) = store.str_ref(&key) {
        return Some(mix_prov_bytes(base, s.as_bytes()));
    }
    if let Some(f) = handle_as_f64(key, store) {
        if f.is_nan() {
            return None;
        }
        let mut idx = libm::floor(f) as i64;
        if idx < 0 {
            let len = if let Some((tid, nidx)) = tgt.as_tree_node() {
                store
                    .tape_view(tid)
                    .and_then(|tv| tv.container_len(nidx))
                    .map(|n| n as usize)
            } else if let Some(slot) = tgt.arena_slot() {
                match store.arena.slot(slot).map(|s| &s.kind) {
                    Some(super::value::ArenaSlotKind::Array(v)) => Some(v.len()),
                    _ => None,
                }
            } else {
                None
            };
            if let Some(l) = len {
                let adj = idx + l as i64;
                if adj >= 0 && (adj as usize) < l {
                    idx = adj;
                }
            }
        }
        return Some(mix_prov_i64(base, idx));
    }
    None
}

#[inline]
fn classify_limit_error(msg: &str, cancel: Option<&dyn CancelToken>) -> Option<JqEvalError> {
    if cancel.is_some_and(CancelToken::is_cancelled) || msg == "cancelled" {
        return Some(eval_err(JqEvalErrorKind::Cancelled, "cancelled"));
    }
    if msg.contains("exceeds memory limit") || msg.contains("memory limit exceeded") {
        return Some(eval_err(JqEvalErrorKind::Memory, msg));
    }
    if msg.contains("work budget exceeded") || msg.contains("step budget exceeded") {
        return Some(eval_err(JqEvalErrorKind::Budget, msg));
    }
    None
}

#[inline]
fn make_limits<'a>(
    cfg: JqRunConfig,
    steps: u64,
    cancel: Option<&'a dyn CancelToken>,
    work_used: Option<&'a core::cell::Cell<usize>>,
) -> EvalLimits<'a> {
    EvalLimits {
        max_mem_bytes: cfg.max_mem_bytes,
        max_work: cfg
            .max_steps
            .saturating_sub(steps)
            .min(MAX_BUILTIN_WORK as u64) as usize,
        cancel,
        work_used,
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

#[inline]
fn eval_bool_dialect(
    val: VH,
    logic: LogicMode,
    store: &mut VmStore<'_>,
    invert: bool,
) -> Result<VH, String> {
    if logic == LogicMode::Jq2vl {
        return Ok(VH::from_bool(is_truthy(val, store) ^ invert));
    }
    let u = unbox_primitive(val, store);
    match u.tag() {
        VT::Bool => Ok(VH::from_bool(u.as_bool().unwrap_or(false) ^ invert)),
        VT::Null | VT::Absent => Ok(if !invert {
            VH::from_bool(false)
        } else if logic == LogicMode::Sq4vl {
            VH::from_bool(true)
        } else {
            VH::NULL
        }),
        _ => Err(String::from(if invert {
            "not operand must be Bool or nullish"
        } else {
            "VM condition must be Bool or nullish"
        })),
    }
}

fn eval_set_field(
    raw: VH,
    kb: &[u8],
    nv: VH,
    omit: bool,
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    let obj = unbox_primitive(raw, store);
    let slot = match obj.tag() {
        VT::ArenaObj => obj.arena_slot().unwrap(),
        VT::VariantRef => promote_variant_object(obj, store)
            .ok_or_else(|| String::from("cannot set field on non-object"))?,
        VT::TreeNode => {
            let (tid, nidx) = obj.as_tree_node().unwrap();
            promote_tree_object_shallow(store, tid, nidx)
                .ok_or_else(|| String::from("cannot set field on non-object"))?
        }
        VT::Null | VT::Absent => {
            return Ok(if omit {
                store.alloc_object(Vec::new())
            } else {
                let k = store.alloc_owned_str(kb);
                store.alloc_object(vec![(k, nv)])
            });
        }
        _ => return Err(String::from("cannot set field on non-object")),
    };
    Ok(if omit {
        store.remove_object_field_bytes(slot, kb)
    } else {
        store.set_object_field_bytes(slot, kb, nv)
    })
}

fn extract_jq_label_id(val: VH, store: &VmStore<'_>) -> Option<u64> {
    let super::value::ArenaSlotKind::Object(o) = &store.arena.slot(val.arena_slot()?)?.kind else {
        return None;
    };
    if o.entries.len() != 1 || store.str_bytes(&o.entries[0].0) != b"__jq" {
        return None;
    }
    let n = handle_as_f64(o.entries[0].1, store)?;
    (n >= 0.0 && n.is_finite()).then_some(n as u64)
}

fn range_val_cond(cur: VH, to: VH, asc: bool, store: &VmStore<'_>) -> bool {
    if let (Some(cf), Some(tf)) = (handle_as_f64(cur, store), handle_as_f64(to, store)) {
        return if asc {
            cf.partial_cmp(&tf)
                .is_none_or(|o| o == core::cmp::Ordering::Less)
        } else {
            cf > tf
        };
    }
    let ord = cmp_jq_checked(cur, to, store, None).unwrap_or(core::cmp::Ordering::Equal);
    if asc {
        ord == core::cmp::Ordering::Less
    } else {
        ord == core::cmp::Ordering::Greater
    }
}

#[cfg(test)]
mod tests {
    use super::super::jq::handle_to_json;
    use super::*;
    use crate::ir::{EvalDialect, Instr};
    use crate::model::columnar::ScalarValue;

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
        for i in 0..100_000i64 {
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
        assert_eq!(lens, vec![14286, 14286, 14286, 14286, 14286, 14285, 14285]);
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
                ScalarValue::Int64(28),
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
                max_mem_bytes: 4 * 1024 * 1024,
                ..JqRunConfig::default()
            },
        );
        assert_eq!(
            r_oom.error.as_ref().map(|e| &e.kind),
            Some(&JqEvalErrorKind::Memory)
        );

        let mut dag = store.alloc_array(vec![ValueHandle::from_i64(1)]);
        for _ in 0..30 {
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
        assert!(
            run_prog(&prog_flat, dag, &mut store, JqRunConfig::default())
                .1
                .error
                .is_some()
        );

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
            super::super::jq_time::eval_strftime(
                ValueHandle::from_f64(1e18),
                fmt_s,
                &mut store,
                "strftime"
            )
            .is_ok()
        );
        let (bad_t, fmt_t) = (
            store.alloc_owned_str(b"25:00:00"),
            store.alloc_owned_str(b"%T"),
        );
        assert!(super::super::jq_time::eval_strptime(bad_t, fmt_t, &mut store).is_err());
        let bad_feb = store.alloc_owned_str(b"2024-02-31T00:00:00Z");
        assert!(super::super::jq_time::eval_fromrfc3339(bad_feb, &mut store).is_err());
        let ok_leap = store.alloc_owned_str(b"2024-02-29T00:00:00Z");
        assert_eq!(
            super::super::jq_time::eval_fromrfc3339(ok_leap, &mut store).unwrap(),
            ValueHandle::from_i64(1_709_164_800)
        );

        #[cfg(feature = "engine-peg")]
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
        use crate::engine::filter::apply_filter;
        use crate::ir::{BinaryOp, Expr};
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
        let pred = Expr::Binary {
            op: BinaryOp::Eq,
            lhs: Box::new(Expr::Col(0)),
            rhs: Box::new(Expr::Lit(ScalarValue::Utf8(String::from("abc")))),
        };
        let mut scratch = Vec::new();
        apply_filter(&mut batch, &pred, EvalDialect::Jq2vl, &mut scratch).unwrap();
        assert_eq!(batch.len(), 0);
    }
}
