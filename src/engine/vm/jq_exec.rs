//! Full resumable fork-stack jq 1.8.2 bytecode executor (`no_std + alloc`, zero `unsafe`).
//!
//! Features reusable [`JqSession`] across NDJSON rows, arena-linked value/call/environment stacks
//! for O(1) fork snapshots, unforgeable internal `Break(u64)`, `DisarmedTry` semantics, per-frame
//! reclamation, incremental memory budgets with full-root copying compaction, cooperative
//! cancellation, semantic `.@fact` steps, `~lang{...}` embed hooks, and `0..=5` exit codes.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

#[cfg(feature = "engine-peg")]
use crate::engine::auto::regex::{RegexCache, RegexScratch};
use crate::host::{CancelToken, Clock};
use crate::ir::{
    ACC_STEP_BACKTRACK, EMBED_HAS_ARG2, FACT_ATTR, HALT_WITH_VALUE, JqBinOp, JqEmbedSpec,
    JqExitCode, JqFormatKind, JqProgram, Op, STEP_OPT, THROW_STATIC,
};

use super::exec::{
    DEFAULT_MAX_STEPS, IterStep, STACK_EMPTY, iter_handle_elem, lookup_field_bytes, unbox_primitive,
};
use super::jq_builtins::{
    BuiltinEnv, BuiltinOutcome, array_elements, cmp_jq_checked, eval_delpaths, eval_fact_step,
    eval_getpath, eval_jq_binop, eval_jq_format, eval_jq_index, eval_jq_neg, eval_jq_slice,
    eval_native_builtin, eval_setpath, format_json_short, handle_to_json, is_truthy,
    promote_container, type_name_of,
};
use super::jq_math::handle_as_f64;
use super::store::VmStore;
use super::value::{BigIntVal, ValueHandle, ValueTag};

const CANCEL_POLL_MASK: u64 = 255;
const MAX_ACC_HEAP: usize = 65_536;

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

/// Callback interface enabling jq `~lang{...}` / `~lang#{...}#` embeds to invoke external query
/// engines (`sql`, `jsonpath`, `xpath`, `css`, `peg`, nested `jq`) without upward layer imports.
pub trait JqEmbedHook {
    /// Evaluates embedded query `spec` against `input` (and optional `arg2` bindings), returning
    /// 0..N output [`ValueHandle`]s interned into `store`.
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

/// Complete result of evaluating a [`JqProgram`] on one input value.
#[derive(Debug, Clone)]
pub struct JqRunOutcome {
    /// All output values yielded before completion or error.
    pub outputs: Vec<ValueHandle>,
    /// Classified jq exit code (`0..=5` or explicit `halt_error(n)`).
    pub exit_code: i32,
    /// Terminal runtime error (if execution stopped with an uncaught error or resource limit).
    pub error: Option<JqEvalError>,
    /// Total bytecode steps executed.
    pub steps: u64,
    /// `true` when execution terminated via `halt` or `halt_error(n)`.
    pub halted: bool,
}

#[derive(Clone, Copy)]
struct ClosureVal {
    func_id: u32,
    env_id: u32,
}

#[derive(Clone)]
struct EnvFrame {
    parent: u32,
    locals: Vec<ValueHandle>,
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
    cur_val: ValueHandle,
    tainted: bool,
}

#[derive(Clone)]
enum ForkKind {
    Comma {
        pc: usize,
        saved_val: ValueHandle,
    },
    Iter {
        pc: usize,
        container: ValueHandle,
        next_idx: u32,
        cursor: u32,
    },
    RangeInt {
        pc: usize,
        cur: i64,
        to: i64,
        by: i64,
    },
    RangeVal {
        pc: usize,
        cur: ValueHandle,
        to: ValueHandle,
        by: ValueHandle,
        ascending: bool,
    },
    Try {
        handler_pc: usize,
        opt_suppress: bool,
        destructure_alt: bool,
        armed: bool,
    },
    TryDisarm {
        try_fork_idx: usize,
    },
    Label {
        label_id: u64,
        break_pc: usize,
    },
    Inputs {
        pc: usize,
    },
    EmbedStream {
        pc: usize,
        vals: Vec<ValueHandle>,
        idx: usize,
    },
}

#[derive(Clone)]
struct JqFork {
    kind: ForkKind,
    val_top: u32,
    val_depth: u32,
    val_len: u32,
    call_top: u32,
    calls_len: u32,
    env_id: u32,
    envs_len: u32,
    acc_heap_len: u32,
    path_len: u32,
    path_mark_top: u32,
    path_marks_len: u32,
    path_cur_val: ValueHandle,
    path_tainted: bool,
    paused_top: u32,
    paused_nodes_len: u32,
    closure_args_len: u32,
}

/// Reusable multi-row jq execution session pre-interning constants, `$ENV`, globals, compiled
/// regex cache, and VM scratch stacks across NDJSON / batch rows.
pub struct JqSession<'a> {
    program: &'a JqProgram,
    consts: Vec<ValueHandle>,
    globals: Vec<ValueHandle>,
    inited: bool,
    val_vals: Vec<ValueHandle>,
    val_prev: Vec<u32>,
    envs: Vec<EnvFrame>,
    calls: Vec<CallNode>,
    acc_heap: Vec<ValueHandle>,
    forks: Vec<JqFork>,
    path_tape: Vec<ValueHandle>,
    path_marks: Vec<PathMark>,
    paused_nodes: Vec<(u32, ValueHandle, bool, u32)>,
    closure_args: Vec<ClosureVal>,
    uuid_counter: u64,
    #[cfg(feature = "engine-peg")]
    regex_cache: RegexCache,
    #[cfg(feature = "engine-peg")]
    regex_scratch: RegexScratch,
}

impl<'a> JqSession<'a> {
    /// Creates a new reusable [`JqSession`] bound to compiled `program`.
    #[must_use]
    pub fn new(program: &'a JqProgram) -> Self {
        Self {
            program,
            consts: Vec::new(),
            globals: Vec::new(),
            inited: false,
            val_vals: Vec::with_capacity(64),
            val_prev: Vec::with_capacity(64),
            envs: Vec::with_capacity(8),
            calls: Vec::with_capacity(16),
            acc_heap: Vec::new(),
            forks: Vec::with_capacity(32),
            path_tape: Vec::new(),
            path_marks: Vec::new(),
            paused_nodes: Vec::new(),
            closure_args: Vec::new(),
            uuid_counter: 0,
            #[cfg(feature = "engine-peg")]
            regex_cache: RegexCache::default(),
            #[cfg(feature = "engine-peg")]
            regex_scratch: RegexScratch::new(),
        }
    }

    /// Visits cached constant and global [`ValueHandle`] roots (for cross-row compaction).
    pub fn visit_cached_roots(&mut self, mut visit: impl FnMut(&mut ValueHandle)) {
        self.consts.iter_mut().for_each(&mut visit);
        self.globals.iter_mut().for_each(&mut visit);
    }

    /// Evaluates one input value in this session, reusing cached constants, regex automata, and
    /// VM stack capacities across rows.
    pub fn eval_row(
        &mut self,
        mut input: ValueHandle,
        store: &mut VmStore<'_>,
        cfg: JqRunConfig,
        hooks: &mut JqRuntimeHooks<'_>,
    ) -> JqRunOutcome {
        if !self.inited {
            self.consts = self
                .program
                .consts
                .iter()
                .map(|c| store.from_scalar(c))
                .collect();
            self.globals
                .resize(self.program.globals.len(), ValueHandle::NULL);
        }
        sync_globals(self.program, &mut self.globals, store, hooks, !self.inited);
        self.inited = true;

        self.val_vals.clear();
        self.val_prev.clear();
        self.envs.clear();
        self.calls.clear();
        self.acc_heap.clear();
        self.forks.clear();
        self.path_tape.clear();
        self.path_marks.clear();
        self.paused_nodes.clear();
        self.closure_args.clear();

        self.acc_heap
            .resize(self.program.entry_accs as usize, ValueHandle::NULL);
        self.envs.push(EnvFrame {
            parent: STACK_EMPTY,
            locals: vec![ValueHandle::NULL; self.program.entry_locals as usize],
            closures: Vec::new(),
            acc_base: 0,
        });

        let mut outputs = Vec::new();
        let mut vm = JqVm {
            session: self,
            store,
            cfg,
            hooks,
            input_cursor: 0,
            val_top: STACK_EMPTY,
            val_depth: 0,
            cur_env: 0,
            call_top: STACK_EMPTY,
            path_mark_top: STACK_EMPTY,
            paused_top: STACK_EMPTY,
            closure_env_watermark: 0,
            next_label_id: 0,
            steps: 0,
        };
        let res = vm.run(&mut input, &mut outputs);
        let steps = vm.steps;
        match res {
            Ok(()) => {
                let exit_code = if cfg.exit_status {
                    match outputs.last() {
                        None => JqExitCode::NoOutput.code(),
                        Some(&last) if is_truthy(last, vm.store) => JqExitCode::Ok.code(),
                        Some(_) => JqExitCode::FalseOrNull.code(),
                    }
                } else {
                    JqExitCode::Ok.code()
                };
                JqRunOutcome {
                    outputs,
                    exit_code,
                    error: None,
                    steps,
                    halted: false,
                }
            }
            Err(err) => {
                let code = err.exit_code;
                let halted = matches!(err.kind, JqEvalErrorKind::Halt(_));
                let is_clean_halt = matches!(err.kind, JqEvalErrorKind::Halt(0));
                JqRunOutcome {
                    outputs,
                    exit_code: code,
                    error: if is_clean_halt { None } else { Some(err) },
                    steps,
                    halted,
                }
            }
        }
    }
}

/// Evaluates a compiled [`JqProgram`] on `input` using explicit `store`, `cfg`, and `hooks`.
pub fn eval_jq_program<'a, 'src>(
    program: &'a JqProgram,
    input: ValueHandle,
    store: &'a mut VmStore<'src>,
    cfg: JqRunConfig,
    hooks: &'a mut JqRuntimeHooks<'a>,
) -> JqRunOutcome {
    JqSession::new(program).eval_row(input, store, cfg, hooks)
}

fn sync_globals(
    program: &JqProgram,
    globals: &mut [ValueHandle],
    store: &mut VmStore<'_>,
    hooks: &JqRuntimeHooks<'_>,
    init: bool,
) {
    for (idx, name) in program.globals.iter().enumerate() {
        if let Some(&bound) = hooks.vars.get(name) {
            globals[idx] = bound;
        } else if init && let Some(Some((raw, content))) = program.global_inits.get(idx) {
            globals[idx] = if *raw {
                store.alloc_owned_str(content.as_bytes())
            } else {
                parse_module_data_json(content, store)
            };
        } else {
            match name.as_str() {
                "ENV" if init => {
                    let entries = hooks
                        .env
                        .iter()
                        .map(|(k, v)| {
                            (
                                store.alloc_owned_str(k.as_bytes()),
                                store.alloc_owned_str(v.as_bytes()),
                            )
                        })
                        .collect();
                    globals[idx] = store.alloc_object(entries);
                }
                "DOCINDEX" => globals[idx] = ValueHandle::from_i64(hooks.doc_index),
                "FILEINDEX" => globals[idx] = ValueHandle::from_i64(hooks.file_index),
                "FILENAME" => {
                    globals[idx] = hooks
                        .input_filename
                        .as_deref()
                        .map_or(ValueHandle::NULL, |f| store.alloc_owned_str(f.as_bytes()));
                }
                _ => {}
            }
        }
    }
}

/// Parses a JSON data module (`import "data" as $d;` returns an array of all JSON values in file).
fn parse_module_data_json(content: &str, store: &mut VmStore<'_>) -> ValueHandle {
    #[cfg(feature = "fmt-json")]
    {
        let mut bytes = content.as_bytes();
        bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
        let mut vals = Vec::new();
        let mut pos = 0usize;
        while pos < bytes.len() {
            while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n') {
                pos += 1;
            }
            if pos >= bytes.len() {
                break;
            }
            let slice = &bytes[pos..];
            let opts = crate::formats::json::ParseOptions {
                max_depth: super::store::MAX_JSON_DEPTH,
                allow_bom: false,
                allow_trailing: true,
            };
            let mut sink = crate::model::TapeSink::new(slice);
            let Ok(consumed) = crate::formats::json::parse_with_options(slice, &mut sink, opts)
            else {
                break;
            };
            let Ok(tape) = sink.finish(consumed) else {
                break;
            };
            let Ok(val) = store.promote_tape_node_owned(&tape, 0) else {
                break;
            };
            vals.push(val);
            if consumed == 0 {
                break;
            }
            pos += consumed as usize;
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

struct JqVm<'s, 'p, 'h, 'src> {
    session: &'s mut JqSession<'p>,
    store: &'s mut VmStore<'src>,
    cfg: JqRunConfig,
    hooks: &'s mut JqRuntimeHooks<'h>,
    input_cursor: usize,
    val_top: u32,
    val_depth: u32,
    cur_env: u32,
    call_top: u32,
    path_mark_top: u32,
    paused_top: u32,
    closure_env_watermark: u32,
    next_label_id: u64,
    steps: u64,
}

impl JqVm<'_, '_, '_, '_> {
    #[inline]
    fn push_call(&mut self, ret_pc: usize) -> Result<(), JqEvalError> {
        let prev_depth = if self.call_top == STACK_EMPTY {
            0
        } else {
            self.session.calls[self.call_top as usize].depth
        };
        if prev_depth as usize >= self.cfg.max_call_depth {
            return Err(eval_err(
                JqEvalErrorKind::Depth,
                "call depth limit exceeded",
            ));
        }
        let cid = self.session.calls.len() as u32;
        self.session.calls.push(CallNode {
            prev: self.call_top,
            ret_pc,
            saved_env: self.cur_env,
            depth: prev_depth + 1,
        });
        self.call_top = cid;
        Ok(())
    }

    #[inline]
    fn push_env_frame(
        &mut self,
        parent: u32,
        num_locals: u16,
        num_accs: u16,
        closures: Vec<ClosureVal>,
    ) -> Result<u32, JqEvalError> {
        let acc_base = self.session.acc_heap.len() as u32;
        if num_accs > 0 {
            let new_len = (acc_base as usize).saturating_add(num_accs as usize);
            if new_len > MAX_ACC_HEAP {
                return Err(eval_err(
                    JqEvalErrorKind::Memory,
                    "accumulator heap limit exceeded",
                ));
            }
            self.session.acc_heap.resize(new_len, ValueHandle::NULL);
        }
        let id = self.session.envs.len() as u32;
        self.session.envs.push(EnvFrame {
            parent,
            locals: vec![ValueHandle::NULL; num_locals as usize],
            closures,
            acc_base,
        });
        Ok(id)
    }

    #[inline]
    fn push_val(&mut self, v: ValueHandle) -> Result<(), JqEvalError> {
        if self.val_depth as usize >= self.cfg.max_stack_depth {
            return Err(eval_err(
                JqEvalErrorKind::Depth,
                "VM stack depth limit exceeded",
            ));
        }
        let idx = self.session.val_vals.len() as u32;
        self.session.val_vals.push(v);
        self.session.val_prev.push(self.val_top);
        self.val_top = idx;
        self.val_depth += 1;
        Ok(())
    }

    #[inline]
    fn pop_val(&mut self) -> ValueHandle {
        if self.val_top == STACK_EMPTY {
            return ValueHandle::NULL;
        }
        let idx = self.val_top;
        let v = self.session.val_vals[idx as usize];
        self.val_top = self.session.val_prev[idx as usize];
        self.val_depth = self.val_depth.saturating_sub(1);
        let pin = self.session.forks.last().map_or(0, |f| f.val_len);
        if idx as usize + 1 == self.session.val_vals.len() && idx >= pin {
            self.session.val_vals.pop();
            self.session.val_prev.pop();
        }
        v
    }

    #[inline]
    fn peek_val(&self, below: usize) -> ValueHandle {
        let mut cur = self.val_top;
        for _ in 0..below {
            if cur == STACK_EMPTY {
                return ValueHandle::NULL;
            }
            cur = self.session.val_prev[cur as usize];
        }
        if cur == STACK_EMPTY {
            ValueHandle::NULL
        } else {
            self.session.val_vals[cur as usize]
        }
    }

    #[inline]
    fn push_fork(&mut self, kind: ForkKind) -> Result<usize, JqEvalError> {
        if self.session.forks.len() >= self.cfg.max_fork_depth {
            return Err(eval_err(
                JqEvalErrorKind::Depth,
                "VM fork depth limit exceeded",
            ));
        }
        let idx = self.session.forks.len();
        let (path_cur_val, path_tainted) = if self.path_mark_top != STACK_EMPTY {
            let m = self.session.path_marks[self.path_mark_top as usize];
            (m.cur_val, m.tainted)
        } else {
            (ValueHandle::NULL, false)
        };
        self.session.forks.push(JqFork {
            kind,
            val_top: self.val_top,
            val_depth: self.val_depth,
            val_len: self.session.val_vals.len() as u32,
            call_top: self.call_top,
            calls_len: self.session.calls.len() as u32,
            env_id: self.cur_env,
            envs_len: self.session.envs.len() as u32,
            acc_heap_len: self.session.acc_heap.len() as u32,
            path_len: self.session.path_tape.len() as u32,
            path_mark_top: self.path_mark_top,
            path_marks_len: self.session.path_marks.len() as u32,
            path_cur_val,
            path_tainted,
            paused_top: self.paused_top,
            paused_nodes_len: self.session.paused_nodes.len() as u32,
            closure_args_len: self.session.closure_args.len() as u32,
        });
        Ok(idx)
    }

    #[inline]
    fn restore_fork_state(&mut self, f: &JqFork) {
        self.session.val_vals.truncate(f.val_len as usize);
        self.session.val_prev.truncate(f.val_len as usize);
        self.val_top = f.val_top;
        self.val_depth = f.val_depth;
        self.call_top = f.call_top;
        self.cur_env = f.env_id;
        self.session.path_tape.truncate(f.path_len as usize);
        self.session.path_marks.truncate(f.path_marks_len as usize);
        self.path_mark_top = f.path_mark_top;
        if self.path_mark_top != STACK_EMPTY {
            let m = &mut self.session.path_marks[self.path_mark_top as usize];
            m.cur_val = f.path_cur_val;
            m.tainted = f.path_tainted;
        }
        self.session
            .paused_nodes
            .truncate(f.paused_nodes_len as usize);
        self.paused_top = f.paused_top;
        self.session
            .closure_args
            .truncate(f.closure_args_len as usize);
    }

    #[inline]
    fn env_up(&self, hops: usize) -> u32 {
        let mut id = self.cur_env;
        for _ in 0..hops {
            let Some(ef) = self.session.envs.get(id as usize) else {
                break;
            };
            if ef.parent == STACK_EMPTY {
                break;
            }
            id = ef.parent;
        }
        id
    }

    #[inline]
    fn set_local(&mut self, slot: u16, val: ValueHandle) {
        let env = &mut self.session.envs[self.cur_env as usize];
        let idx = slot as usize;
        if idx >= env.locals.len() {
            env.locals.resize(idx + 1, ValueHandle::NULL);
        }
        env.locals[idx] = val;
    }

    #[inline]
    fn get_local(&self, env_id: u32, slot: u16) -> ValueHandle {
        self.session
            .envs
            .get(env_id as usize)
            .and_then(|e| e.locals.get(slot as usize))
            .copied()
            .unwrap_or(ValueHandle::NULL)
    }

    #[inline]
    fn acc_slot_abs(&self, reg_a: u16) -> usize {
        self.session.envs[self.cur_env as usize].acc_base as usize + reg_a as usize
    }

    fn set_acc(&mut self, reg_a: u16, val: ValueHandle) -> Result<(), JqEvalError> {
        let abs = self.acc_slot_abs(reg_a);
        if abs >= MAX_ACC_HEAP {
            return Err(eval_err(
                JqEvalErrorKind::Memory,
                "accumulator heap limit exceeded",
            ));
        }
        if abs >= self.session.acc_heap.len() {
            self.session.acc_heap.resize(abs + 1, ValueHandle::NULL);
        }
        self.session.acc_heap[abs] = val;
        Ok(())
    }

    #[inline]
    fn get_acc(&self, reg_a: u16) -> ValueHandle {
        let abs = self.acc_slot_abs(reg_a);
        self.session
            .acc_heap
            .get(abs)
            .copied()
            .unwrap_or(ValueHandle::NULL)
    }

    #[inline]
    fn taint_path(&mut self) {
        if self.path_mark_top != STACK_EMPTY {
            self.session.path_marks[self.path_mark_top as usize].tainted = true;
        }
    }

    #[inline]
    fn check_path_target(&self, target: ValueHandle) -> bool {
        if self.path_mark_top == STACK_EMPTY {
            return true;
        }
        let m = self.session.path_marks[self.path_mark_top as usize];
        !m.tainted && target == m.cur_val
    }

    #[inline]
    fn record_path_step(&mut self, step: ValueHandle) -> Result<(), JqEvalError> {
        if self.path_mark_top != STACK_EMPTY {
            if self.session.path_tape.len() >= self.cfg.max_stack_depth {
                return Err(eval_err(
                    JqEvalErrorKind::Depth,
                    "path tape depth limit exceeded",
                ));
            }
            self.session.path_tape.push(step);
        }
        Ok(())
    }

    #[inline]
    fn rearm_disarmed(&mut self, disarmed_above: &[usize], cur_idx: usize) {
        for &tidx in disarmed_above {
            if tidx < cur_idx
                && let Some(tf) = self.session.forks.get_mut(tidx)
                && let ForkKind::Try { ref mut armed, .. } = tf.kind
            {
                *armed = true;
            }
        }
    }

    /// Raises a catchable jq value error (`ValueHandle`), matching jq 1.8.2 & Odin `stury`
    /// semantics where `break $label` throws `{"__jq": label_id}` and unwinds to the topmost
    /// armed `Try` or matching `Label`.
    fn throw_value(&mut self, err_val: ValueHandle) -> Result<usize, JqEvalError> {
        let break_lid = extract_jq_label_id(err_val, self.store);
        let mut disarmed_above: Vec<usize> = Vec::new();
        while let Some(f) = self.session.forks.pop() {
            let cur_idx = self.session.forks.len();
            match f.kind {
                ForkKind::TryDisarm { try_fork_idx } => disarmed_above.push(try_fork_idx),
                ForkKind::Label { label_id, break_pc } if break_lid == Some(label_id) => {
                    self.rearm_disarmed(&disarmed_above, cur_idx);
                    self.restore_fork_state(&f);
                    return Ok(break_pc);
                }
                ForkKind::Try {
                    handler_pc,
                    opt_suppress,
                    armed: true,
                    ..
                } => {
                    self.rearm_disarmed(&disarmed_above, cur_idx);
                    self.restore_fork_state(&f);
                    if !opt_suppress {
                        let _ = self.pop_val();
                    }
                    self.push_val(err_val)?;
                    return Ok(handler_pc);
                }
                _ => {}
            }
        }
        let msg = self
            .store
            .str_ref(&err_val)
            .map_or_else(|| handle_to_json(err_val, self.store), String::from);
        Err(eval_err(JqEvalErrorKind::Runtime, &msg))
    }

    #[inline]
    fn throw_msg(&mut self, msg: String) -> Result<usize, JqEvalError> {
        let h = self.store.alloc_owned_str(msg.as_bytes());
        self.throw_value(h)
    }

    #[inline]
    fn live_mem_bytes(&self) -> usize {
        self.store
            .estimated_owned_bytes()
            .saturating_add(self.session.envs.len().saturating_mul(64))
            .saturating_add(self.session.val_vals.len().saturating_mul(20))
            .saturating_add(self.session.forks.len().saturating_mul(112))
            .saturating_add(self.session.acc_heap.len().saturating_mul(16))
    }

    /// Runs copying compaction on `self.store`, visiting EVERY live root across the VM & session.
    fn compact_store(&mut self, outputs: &mut [ValueHandle], row_input: &mut ValueHandle) {
        let s = &mut *self.session;
        let extra = &mut self.hooks.extra_inputs[self.input_cursor..];
        self.store.compact_if_needed_with_visitor(true, |visit| {
            visit(row_input);
            s.consts.iter_mut().for_each(&mut *visit);
            s.globals.iter_mut().for_each(&mut *visit);
            s.val_vals.iter_mut().for_each(&mut *visit);
            for env in &mut s.envs {
                env.locals.iter_mut().for_each(&mut *visit);
            }
            s.acc_heap.iter_mut().for_each(&mut *visit);
            for f in &mut s.forks {
                visit(&mut f.path_cur_val);
                match &mut f.kind {
                    ForkKind::Comma { saved_val, .. } => visit(saved_val),
                    ForkKind::Iter { container, .. } => visit(container),
                    ForkKind::RangeVal { cur, to, by, .. } => {
                        visit(cur);
                        visit(to);
                        visit(by);
                    }
                    ForkKind::EmbedStream { vals, .. } => vals.iter_mut().for_each(&mut *visit),
                    _ => {}
                }
            }
            s.path_tape.iter_mut().for_each(&mut *visit);
            for pm in &mut s.path_marks {
                visit(&mut pm.cur_val);
            }
            for (_, cv, _, _) in &mut s.paused_nodes {
                visit(cv);
            }
            outputs.iter_mut().for_each(&mut *visit);
            extra.iter_mut().for_each(&mut *visit);
        });
    }

    #[inline]
    fn enter_func(
        &mut self,
        func_id: usize,
        parent_env: u32,
        closures: Vec<ClosureVal>,
        ret_pc: Option<usize>,
    ) -> Result<usize, JqEvalError> {
        let m = &self.session.program.funcs[func_id];
        let (nl, na, entry_pc) = (m.num_locals, m.num_accs, m.entry_pc as usize);
        let new_env = self.push_env_frame(parent_env, nl, na, closures)?;
        if let Some(rpc) = ret_pc {
            self.push_call(rpc)?;
        }
        self.cur_env = new_env;
        Ok(entry_pc)
    }

    #[inline]
    fn yield_iter_step(
        &mut self,
        iter_pc: usize,
        container: ValueHandle,
        next_idx: u32,
        step: IterStep,
    ) -> Result<(), JqEvalError> {
        if step.more {
            if next_idx == 1 {
                self.store.mark_shared(container);
            }
            self.push_fork(ForkKind::Iter {
                pc: iter_pc,
                container,
                next_idx,
                cursor: step.next_cursor,
            })?;
        }
        if let Some(ps) = step.path_step {
            self.record_path_step(ps)?;
            if self.path_mark_top != STACK_EMPTY {
                self.session.path_marks[self.path_mark_top as usize].cur_val = step.elem;
            }
        }
        self.push_val(step.elem)
    }

    #[inline]
    fn yield_range_int(
        &mut self,
        rng_pc: usize,
        cur: i64,
        to: i64,
        by: i64,
    ) -> Result<bool, JqEvalError> {
        if by == 0 || (if by > 0 { cur >= to } else { cur <= to }) {
            return Ok(false);
        }
        if let Some(next) = cur.checked_add(by)
            && (if by > 0 { next < to } else { next > to })
        {
            self.push_fork(ForkKind::RangeInt {
                pc: rng_pc,
                cur: next,
                to,
                by,
            })?;
        }
        self.push_val(ValueHandle::from_i64(cur))?;
        Ok(true)
    }

    #[inline]
    fn check_mem_budget(
        &mut self,
        outputs: &mut [ValueHandle],
        row_input: &mut ValueHandle,
    ) -> Result<(), JqEvalError> {
        if self.cfg.max_mem_bytes > 0 && self.live_mem_bytes() > self.cfg.max_mem_bytes {
            self.compact_store(outputs, row_input);
            if self.live_mem_bytes() > self.cfg.max_mem_bytes {
                return Err(eval_err(JqEvalErrorKind::Memory, "memory limit exceeded"));
            }
        }
        Ok(())
    }

    fn check_limits(
        &mut self,
        outputs: &mut [ValueHandle],
        row_input: &mut ValueHandle,
    ) -> Result<(), JqEvalError> {
        if self.steps >= self.cfg.max_steps {
            return Err(eval_err(JqEvalErrorKind::Budget, "step budget exceeded"));
        }
        if (self.steps & CANCEL_POLL_MASK) == 0 {
            if self.hooks.cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(eval_err(JqEvalErrorKind::Cancelled, "cancelled"));
            }
            self.check_mem_budget(outputs, row_input)?;
            if self.cfg.max_mem_bytes > 0
                && self.store.scratch_bytes() >= self.store.compaction_threshold_bytes
                && self.live_mem_bytes() > self.cfg.max_mem_bytes / 2
            {
                self.compact_store(outputs, row_input);
            }
        }
        Ok(())
    }

    fn run(
        &mut self,
        row_input: &mut ValueHandle,
        outputs: &mut Vec<ValueHandle>,
    ) -> Result<(), JqEvalError> {
        let mut pc = 0usize;
        let mut backtracking = false;

        loop {
            self.check_limits(outputs, row_input)?;
            self.steps += 1;

            if backtracking {
                let Some(f) = self.session.forks.pop() else {
                    return Ok(());
                };
                match f.kind {
                    ForkKind::TryDisarm { try_fork_idx } => {
                        if let Some(tf) = self.session.forks.get_mut(try_fork_idx)
                            && let ForkKind::Try { ref mut armed, .. } = tf.kind
                        {
                            *armed = true;
                        }
                        continue;
                    }
                    ForkKind::Try { .. } | ForkKind::Label { .. } => continue,
                    ForkKind::Comma {
                        pc: target_pc,
                        saved_val,
                    } => {
                        self.restore_fork_state(&f);
                        self.store.mark_shared(saved_val);
                        self.push_val(saved_val)?;
                        pc = target_pc;
                        backtracking = false;
                        continue;
                    }
                    ForkKind::Iter {
                        pc: iter_pc,
                        container,
                        next_idx,
                        cursor,
                    } => {
                        self.restore_fork_state(&f);
                        let rec_path = self.path_mark_top != STACK_EMPTY;
                        if let Some(step) = iter_handle_elem(
                            self.store,
                            container,
                            next_idx as usize,
                            cursor,
                            rec_path,
                        ) {
                            self.yield_iter_step(iter_pc, container, next_idx + 1, step)?;
                            (pc, backtracking) = (iter_pc + 1, false);
                        }
                        continue;
                    }
                    ForkKind::RangeInt {
                        pc: rng_pc,
                        cur,
                        to,
                        by,
                    } => {
                        self.restore_fork_state(&f);
                        if self.yield_range_int(rng_pc, cur, to, by)? {
                            (pc, backtracking) = (rng_pc + 1, false);
                        }
                        continue;
                    }
                    ForkKind::RangeVal {
                        pc: rng_pc,
                        cur,
                        to,
                        by,
                        ascending,
                    } => {
                        self.restore_fork_state(&f);
                        match eval_jq_binop(JqBinOp::Add, cur, by, self.store, self.hooks.cancel) {
                            Ok(next) => {
                                if range_val_cond(next, to, ascending, self.store) {
                                    self.push_fork(ForkKind::RangeVal {
                                        pc: rng_pc,
                                        cur: next,
                                        to,
                                        by,
                                        ascending,
                                    })?;
                                    self.push_val(next)?;
                                    pc = rng_pc + 1;
                                    backtracking = false;
                                }
                            }
                            Err(msg) => {
                                pc = self.throw_msg(msg)?;
                                backtracking = false;
                            }
                        }
                        continue;
                    }
                    ForkKind::Inputs { pc: inp_pc } => {
                        self.restore_fork_state(&f);
                        if self.input_cursor < self.hooks.extra_inputs.len() {
                            let next_v = self.hooks.extra_inputs[self.input_cursor];
                            self.input_cursor += 1;
                            if self.input_cursor < self.hooks.extra_inputs.len() {
                                self.push_fork(ForkKind::Inputs { pc: inp_pc })?;
                            }
                            self.push_val(next_v)?;
                            pc = inp_pc + 1;
                            backtracking = false;
                        }
                        continue;
                    }
                    ForkKind::EmbedStream {
                        pc: emb_pc,
                        vals,
                        idx,
                    } => {
                        let f_snap = JqFork {
                            kind: ForkKind::Inputs { pc: 0 },
                            ..f
                        };
                        self.restore_fork_state(&f_snap);
                        if idx < vals.len() {
                            let v = vals[idx];
                            if idx + 1 < vals.len() {
                                self.push_fork(ForkKind::EmbedStream {
                                    pc: emb_pc,
                                    vals,
                                    idx: idx + 1,
                                })?;
                            }
                            self.push_val(v)?;
                            pc = emb_pc + 1;
                            backtracking = false;
                        }
                        continue;
                    }
                }
            }

            let Some(&instr) = self.session.program.code.get(pc) else {
                backtracking = true;
                continue;
            };

            macro_rules! try_or_throw {
                ($res:expr) => {
                    match $res {
                        Ok(v) => v,
                        Err(msg) => {
                            pc = self.throw_msg(msg)?;
                            continue;
                        }
                    }
                };
            }

            match instr.op {
                Op::PushConst | Op::LoadInput | Op::Dup | Op::Pick => {
                    let v = match instr.op {
                        Op::PushConst => self
                            .session
                            .consts
                            .get(instr.imm32 as usize)
                            .copied()
                            .unwrap_or(ValueHandle::NULL),
                        Op::LoadInput => *row_input,
                        Op::Dup => self.peek_val(0),
                        _ => self.peek_val(instr.reg_a as usize),
                    };
                    self.store.mark_shared(v);
                    self.push_val(v)?;
                }
                Op::PushBigInt => {
                    let s = self
                        .session
                        .program
                        .key_consts
                        .get(instr.imm32 as usize)
                        .map(String::as_str)
                        .unwrap_or("0");
                    let bi = try_or_throw!(
                        BigIntVal::parse_decimal_ascii(s)
                            .ok_or_else(|| String::from("BigInt literal exceeds precision limit"))
                    );
                    let h = self.store.alloc_bigint(bi);
                    self.push_val(h)?;
                }
                Op::Pop => {
                    let _ = self.pop_val();
                }
                Op::Swap => {
                    let (a, b) = (self.pop_val(), self.pop_val());
                    self.push_val(a)?;
                    self.push_val(b)?;
                }
                Op::Empty => {
                    backtracking = true;
                    continue;
                }
                Op::Jump | Op::JumpIfFalse | Op::JumpIfTrue | Op::Select => {
                    let take = match instr.op {
                        Op::Jump => true,
                        Op::JumpIfFalse => {
                            let c = self.pop_val();
                            !is_truthy(c, self.store)
                        }
                        Op::JumpIfTrue => {
                            let c = self.pop_val();
                            is_truthy(c, self.store)
                        }
                        _ => {
                            let c = self.pop_val();
                            if !is_truthy(c, self.store) {
                                backtracking = true;
                                continue;
                            }
                            false
                        }
                    };
                    if take {
                        pc = instr.imm32 as usize;
                        continue;
                    }
                }
                Op::Comma => {
                    let top = self.pop_val();
                    self.store.mark_shared(top);
                    self.push_fork(ForkKind::Comma {
                        pc: instr.imm32 as usize,
                        saved_val: top,
                    })?;
                    self.push_val(top)?;
                }
                Op::Ret => {
                    let v = self.pop_val();
                    self.store.mark_shared(v);
                    outputs.push(v);
                    backtracking = true;
                    continue;
                }
                Op::TryBegin => {
                    self.push_fork(ForkKind::Try {
                        handler_pc: instr.imm32 as usize,
                        opt_suppress: (instr.flags & STEP_OPT) != 0,
                        destructure_alt: (instr.flags & 2) != 0,
                        armed: true,
                    })?;
                }
                Op::TryEnd => {
                    // `flags == 2` disarms the innermost `?//` destructure-alt Try; otherwise normal Try.
                    let want_alt = instr.flags == 2;
                    if let Some(tidx) = self.session.forks.iter().rposition(|f| {
                        matches!(
                            f.kind,
                            ForkKind::Try {
                                armed: true,
                                destructure_alt,
                                ..
                            } if destructure_alt == want_alt
                        )
                    }) {
                        if let ForkKind::Try { ref mut armed, .. } = self.session.forks[tidx].kind {
                            *armed = false;
                        }
                        self.push_fork(ForkKind::TryDisarm { try_fork_idx: tidx })?;
                    }
                }
                Op::Label => {
                    let lid = self.next_label_id;
                    self.next_label_id += 1;
                    self.set_local(instr.reg_a, ValueHandle::from_u64(lid));
                    self.push_fork(ForkKind::Label {
                        label_id: lid,
                        break_pc: instr.imm32 as usize,
                    })?;
                }
                Op::Break => {
                    let env_id = self.env_up(instr.imm32 as usize);
                    let lid = self.get_local(env_id, instr.reg_a).as_u64().unwrap_or(0);
                    let k = self.store.alloc_owned_str(b"__jq");
                    let err_obj = self
                        .store
                        .alloc_object(vec![(k, ValueHandle::from_i64(lid as i64))]);
                    pc = self.throw_value(err_obj)?;
                    continue;
                }
                Op::Throw => {
                    let err_val = if (instr.flags & THROW_STATIC) != 0 {
                        let s = self
                            .session
                            .program
                            .key_consts
                            .get(instr.imm32 as usize)
                            .map(String::as_bytes)
                            .unwrap_or(b"error");
                        self.store.alloc_owned_str(s)
                    } else {
                        self.pop_val()
                    };
                    pc = self.throw_value(err_val)?;
                    continue;
                }
                Op::Halt => {
                    if (instr.flags & HALT_WITH_VALUE) != 0 {
                        let code_h = self.pop_val();
                        let val_h = self.pop_val();
                        let code = handle_as_f64(code_h, self.store).unwrap_or(5.0) as i32;
                        let msg = self
                            .store
                            .str_ref(&val_h)
                            .map_or_else(|| handle_to_json(val_h, self.store), String::from);
                        return Err(JqEvalError {
                            kind: JqEvalErrorKind::Halt(code),
                            message: msg,
                            exit_code: code,
                        });
                    }
                    return Err(JqEvalError {
                        kind: JqEvalErrorKind::Halt(0),
                        message: String::new(),
                        exit_code: 0,
                    });
                }
                Op::BinOp | Op::Add | Op::Gt => {
                    self.taint_path();
                    let (rhs, lhs) = (self.pop_val(), self.pop_val());
                    let op = match instr.op {
                        Op::Add => JqBinOp::Add,
                        Op::Gt => JqBinOp::Gt,
                        _ => JqBinOp::from_u8(instr.flags).unwrap_or(JqBinOp::Add),
                    };
                    let v =
                        try_or_throw!(eval_jq_binop(op, lhs, rhs, self.store, self.hooks.cancel));
                    self.push_val(v)?;
                    self.check_mem_budget(outputs, row_input)?;
                }
                Op::Neg => {
                    self.taint_path();
                    let x = self.pop_val();
                    let v = try_or_throw!(eval_jq_neg(x, self.store));
                    self.push_val(v)?;
                }
                Op::Not => {
                    self.taint_path();
                    let x = self.pop_val();
                    self.push_val(ValueHandle::from_bool(!is_truthy(x, self.store)))?;
                }
                Op::Field => {
                    // Zero-alloc fast path: lookup `key_consts[imm32]` bytes directly!
                    let target = self.pop_val();
                    let kb = self
                        .session
                        .program
                        .key_consts
                        .get(instr.imm32 as usize)
                        .map(String::as_bytes)
                        .unwrap_or(b"");
                    if !self.check_path_target(target) {
                        let kh = self.store.alloc_owned_str(kb);
                        let msg = alloc::format!(
                            "Invalid path expression near attempt to access element {} of {}",
                            format_json_short(kh, self.store),
                            format_json_short(target, self.store)
                        );
                        pc = self.throw_msg(msg)?;
                        continue;
                    }
                    let tu = unbox_primitive(target, self.store);
                    let v = if matches!(tu.tag(), ValueTag::Null | ValueTag::Absent) {
                        ValueHandle::NULL
                    } else if type_name_of(tu, self.store) == "object" {
                        lookup_field_bytes(tu, kb, self.store).unwrap_or(ValueHandle::NULL)
                    } else {
                        let kh = self.store.alloc_owned_str(kb);
                        let msg = alloc::format!(
                            "Cannot index {} with string ({})",
                            type_name_of(tu, self.store),
                            format_json_short(kh, self.store)
                        );
                        pc = self.throw_msg(msg)?;
                        continue;
                    };
                    if self.path_mark_top != STACK_EMPTY {
                        let kh = self.store.alloc_owned_str(kb);
                        self.record_path_step(kh)?;
                        self.session.path_marks[self.path_mark_top as usize].cur_val = v;
                    }
                    self.push_val(v)?;
                }
                Op::Index => {
                    let (key, target) = (self.pop_val(), self.pop_val());
                    let opt = (instr.flags & STEP_OPT) != 0;
                    if !self.check_path_target(target) {
                        let msg = alloc::format!(
                            "Invalid path expression near attempt to access element {} of {}",
                            format_json_short(key, self.store),
                            format_json_short(target, self.store)
                        );
                        pc = self.throw_msg(msg)?;
                        continue;
                    }
                    match eval_jq_index(target, key, self.store) {
                        Ok(v) => {
                            self.record_path_step(key)?;
                            if self.path_mark_top != STACK_EMPTY {
                                self.session.path_marks[self.path_mark_top as usize].cur_val = v;
                            }
                            self.push_val(v)?;
                        }
                        Err(_) if opt => {
                            backtracking = true;
                            continue;
                        }
                        Err(msg) => {
                            pc = self.throw_msg(msg)?;
                            continue;
                        }
                    }
                }
                Op::Slice => {
                    let (end, start, target) = (self.pop_val(), self.pop_val(), self.pop_val());
                    let opt = (instr.flags & STEP_OPT) != 0;
                    if !self.check_path_target(target) {
                        let msg = alloc::format!(
                            "Invalid path expression near attempt to access element {{\"start\":{},\"end\":{}}} of {}",
                            format_json_short(start, self.store),
                            format_json_short(end, self.store),
                            format_json_short(target, self.store)
                        );
                        pc = self.throw_msg(msg)?;
                        continue;
                    }
                    match eval_jq_slice(target, start, end, self.store) {
                        Ok(v) => {
                            if self.path_mark_top != STACK_EMPTY {
                                let ks = self.store.alloc_owned_str(b"start");
                                let ke = self.store.alloc_owned_str(b"end");
                                let step_obj =
                                    self.store.alloc_object(vec![(ks, start), (ke, end)]);
                                self.record_path_step(step_obj)?;
                                self.session.path_marks[self.path_mark_top as usize].cur_val = v;
                            }
                            self.push_val(v)?;
                        }
                        Err(_) if opt => {
                            backtracking = true;
                            continue;
                        }
                        Err(msg) => {
                            pc = self.throw_msg(msg)?;
                            continue;
                        }
                    }
                }
                Op::Iter | Op::JqIter => {
                    let top = self.pop_val();
                    let opt = (instr.flags & STEP_OPT) != 0 || instr.op == Op::Iter;
                    if !self.check_path_target(top) {
                        let msg = alloc::format!(
                            "Invalid path expression near attempt to iterate through {}",
                            format_json_short(top, self.store)
                        );
                        pc = self.throw_msg(msg)?;
                        continue;
                    }
                    if !matches!(type_name_of(top, self.store), "array" | "object") {
                        if opt {
                            backtracking = true;
                            continue;
                        }
                        let msg = alloc::format!(
                            "Cannot iterate over {} ({})",
                            type_name_of(top, self.store),
                            format_json_short(top, self.store)
                        );
                        pc = self.throw_msg(msg)?;
                        continue;
                    }
                    let rec_path = self.path_mark_top != STACK_EMPTY;
                    let Some(step) = iter_handle_elem(self.store, top, 0, 0, rec_path) else {
                        backtracking = true;
                        continue;
                    };
                    self.yield_iter_step(pc, top, 1, step)?;
                }
                Op::FactStep => {
                    let is_attr = (instr.flags & FACT_ATTR) != 0;
                    let opt = (instr.flags & STEP_OPT) != 0;
                    let (target, name_str) = if instr.imm32 == u32::MAX {
                        let (key_h, tgt) = (self.pop_val(), self.pop_val());
                        let Some(s) = self.store.str_ref(&key_h) else {
                            if opt {
                                backtracking = true;
                                continue;
                            }
                            pc = self
                                .throw_msg(String::from("fact/attribute name must be a string"))?;
                            continue;
                        };
                        (tgt, String::from(s))
                    } else {
                        let tgt = self.pop_val();
                        let s = self
                            .session
                            .program
                            .key_consts
                            .get(instr.imm32 as usize)
                            .cloned()
                            .unwrap_or_default();
                        (tgt, s)
                    };
                    match eval_fact_step(target, &name_str, is_attr, self.store) {
                        Ok(v) => self.push_val(v)?,
                        Err(_) if opt => {
                            backtracking = true;
                            continue;
                        }
                        Err(msg) => {
                            pc = self.throw_msg(msg)?;
                            continue;
                        }
                    }
                }
                Op::SetField => {
                    self.taint_path();
                    let (new_val, raw_obj) = (self.pop_val(), self.pop_val());
                    let kb = self
                        .session
                        .program
                        .key_consts
                        .get(instr.imm32 as usize)
                        .map(String::as_bytes)
                        .unwrap_or(b"");
                    let kh = self.store.alloc_owned_str(kb);
                    let path_arr = self.store.alloc_array(vec![kh]);
                    let updated =
                        try_or_throw!(eval_setpath(raw_obj, path_arr, new_val, self.store));
                    self.push_val(updated)?;
                }
                Op::CheckPath => self.taint_path(),
                Op::PathBegin => {
                    if instr.flags == 1 {
                        let (cv, tnt) = if self.path_mark_top != STACK_EMPTY {
                            let m = self.session.path_marks[self.path_mark_top as usize];
                            (m.cur_val, m.tainted)
                        } else {
                            (ValueHandle::NULL, false)
                        };
                        let nid = self.session.paused_nodes.len() as u32;
                        self.session.paused_nodes.push((
                            self.path_mark_top,
                            cv,
                            tnt,
                            self.paused_top,
                        ));
                        self.paused_top = nid;
                        self.path_mark_top = STACK_EMPTY;
                    } else if instr.flags == 2 {
                        if self.paused_top != STACK_EMPTY {
                            let (saved, cv, tnt, prev) =
                                self.session.paused_nodes[self.paused_top as usize];
                            self.paused_top = prev;
                            self.path_mark_top = saved;
                            if saved != STACK_EMPTY {
                                let m = &mut self.session.path_marks[saved as usize];
                                m.cur_val = cv;
                                m.tainted = tnt;
                            }
                        } else {
                            self.path_mark_top = STACK_EMPTY;
                        }
                    } else {
                        let root_val = self.peek_val(0);
                        let idx = self.session.path_marks.len() as u32;
                        self.session.path_marks.push(PathMark {
                            start: self.session.path_tape.len() as u32,
                            prev: self.path_mark_top,
                            cur_val: root_val,
                            tainted: false,
                        });
                        self.path_mark_top = idx;
                    }
                }
                Op::PathEnd => {
                    let res = self.pop_val();
                    let popped = self.path_mark_top;
                    let mark = if popped != STACK_EMPTY {
                        self.session.path_marks[popped as usize]
                    } else {
                        PathMark {
                            start: 0,
                            prev: STACK_EMPTY,
                            cur_val: res,
                            tainted: false,
                        }
                    };
                    self.path_mark_top = mark.prev;
                    let path_pin = self.session.forks.last().map_or(0, |f| f.path_len as usize);
                    if mark.tainted || res != mark.cur_val {
                        self.session
                            .path_tape
                            .truncate((mark.start as usize).max(path_pin));
                        let msg = alloc::format!(
                            "Invalid path expression with result {}",
                            format_json_short(res, self.store)
                        );
                        pc = self.throw_msg(msg)?;
                        continue;
                    }
                    let elems = self.session.path_tape[mark.start as usize..].to_vec();
                    self.session
                        .path_tape
                        .truncate((mark.start as usize).max(path_pin));
                    let arr = self.store.alloc_array(elems);
                    self.push_val(arr)?;
                }
                Op::GetPath => {
                    let (path_h, target) = (self.pop_val(), self.pop_val());
                    if self.path_mark_top != STACK_EMPTY {
                        if !self.check_path_target(target) {
                            let msg = alloc::format!(
                                "Invalid path expression with result {}",
                                format_json_short(target, self.store)
                            );
                            pc = self.throw_msg(msg)?;
                            continue;
                        }
                        let pp = try_or_throw!(promote_container(path_h, self.store));
                        if let Some(steps) = array_elements(pp, self.store) {
                            for st in steps {
                                self.record_path_step(st)?;
                            }
                        }
                    }
                    let v = try_or_throw!(eval_getpath(target, path_h, self.store));
                    if self.path_mark_top != STACK_EMPTY {
                        self.session.path_marks[self.path_mark_top as usize].cur_val = v;
                    }
                    self.push_val(v)?;
                }
                Op::SetPath => {
                    self.taint_path();
                    let (val, path_h, target) = (self.pop_val(), self.pop_val(), self.pop_val());
                    let v = try_or_throw!(eval_setpath(target, path_h, val, self.store));
                    self.push_val(v)?;
                    self.check_mem_budget(outputs, row_input)?;
                }
                Op::DelPaths => {
                    self.taint_path();
                    let (paths_h, target) = (self.pop_val(), self.pop_val());
                    let v = try_or_throw!(eval_delpaths(target, paths_h, self.store));
                    self.push_val(v)?;
                    self.check_mem_budget(outputs, row_input)?;
                }
                Op::AccInit => {
                    let v = self.pop_val();
                    self.set_acc(instr.reg_a, v)?;
                }
                Op::AccStep => {
                    let v = self.pop_val();
                    self.set_acc(instr.reg_a, v)?;
                    if (instr.flags & ACC_STEP_BACKTRACK) != 0 {
                        backtracking = true;
                        continue;
                    }
                }
                Op::AccLoad => {
                    let v = self.get_acc(instr.reg_a);
                    if instr.flags == 1 {
                        self.set_acc(instr.reg_a, ValueHandle::NULL)?;
                    } else if instr.flags == 0 {
                        self.store.mark_shared(v);
                    }
                    self.push_val(v)?;
                }
                Op::ArrayPush => {
                    self.taint_path();
                    let elem = self.pop_val();
                    let arr_h = self.get_acc(instr.reg_a);
                    let new_arr = if let Some(slot) = arr_h.arena_slot() {
                        self.store.array_push(slot, elem)
                    } else {
                        self.store.alloc_array(vec![elem])
                    };
                    self.set_acc(instr.reg_a, new_arr)?;
                    self.check_mem_budget(outputs, row_input)?;
                    backtracking = true;
                    continue;
                }
                Op::ObjInit => {
                    self.taint_path();
                    let obj = self.store.alloc_object(Vec::new());
                    self.push_val(obj)?;
                }
                Op::ObjInsert => {
                    self.taint_path();
                    let (val, key, obj) = (self.pop_val(), self.pop_val(), self.pop_val());
                    let key_u = unbox_primitive(key, self.store);
                    if !matches!(key_u.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
                        let msg = alloc::format!(
                            "Cannot use {} ({}) as object key",
                            type_name_of(key_u, self.store),
                            format_json_short(key_u, self.store)
                        );
                        pc = self.throw_msg(msg)?;
                        continue;
                    }
                    if !self.session.forks.is_empty() {
                        self.store.mark_shared(obj);
                    }
                    let slot = obj.arena_slot().unwrap();
                    let updated = self.store.set_object_field(slot, key_u, val);
                    self.push_val(updated)?;
                    self.check_mem_budget(outputs, row_input)?;
                }
                Op::LoadLocal | Op::LoadUpLocal | Op::LoadGlobal => {
                    let (v, check_taint) = match instr.op {
                        Op::LoadLocal => {
                            (self.get_local(self.cur_env, instr.reg_a), instr.flags != 0)
                        }
                        Op::LoadUpLocal => {
                            let eid = self.env_up(instr.imm32 as usize);
                            (self.get_local(eid, instr.reg_a), instr.flags != 0)
                        }
                        _ => (
                            self.session
                                .globals
                                .get(instr.imm32 as usize)
                                .copied()
                                .unwrap_or(ValueHandle::NULL),
                            true,
                        ),
                    };
                    self.store.mark_shared(v);
                    if check_taint && self.path_mark_top != STACK_EMPTY {
                        let m = &mut self.session.path_marks[self.path_mark_top as usize];
                        m.tainted = v != m.cur_val;
                    }
                    self.push_val(v)?;
                }
                Op::StoreLocal => {
                    let v = self.pop_val();
                    self.set_local(instr.reg_a, v);
                }
                Op::MakeClosure => {
                    self.closure_env_watermark = self
                        .closure_env_watermark
                        .max(self.session.envs.len() as u32);
                    self.session.closure_args.push(ClosureVal {
                        func_id: instr.imm32,
                        env_id: self.cur_env,
                    });
                }
                Op::CallDef | Op::TailCallDef => {
                    let arg_start = self
                        .session
                        .closure_args
                        .len()
                        .saturating_sub(instr.reg_a as usize);
                    let closures: Vec<ClosureVal> =
                        self.session.closure_args.drain(arg_start..).collect();
                    let parent = self.env_up(instr.flags as usize);
                    let ret_pc = (instr.op == Op::CallDef).then_some(pc + 1);
                    pc = self.enter_func(instr.imm32 as usize, parent, closures, ret_pc)?;
                    continue;
                }
                Op::CallClosure => {
                    let eid = self.env_up(instr.imm32 as usize);
                    let cl = self.session.envs[eid as usize].closures[instr.reg_a as usize];
                    pc =
                        self.enter_func(cl.func_id as usize, cl.env_id, Vec::new(), Some(pc + 1))?;
                    continue;
                }
                Op::FuncRet => {
                    if self.call_top == STACK_EMPTY {
                        backtracking = true;
                        continue;
                    }
                    let old_call_id = self.call_top;
                    let old_env_id = self.cur_env;
                    let old_acc_base = self.session.envs[old_env_id as usize].acc_base;
                    let node = self.session.calls[old_call_id as usize];
                    self.call_top = node.prev;
                    self.cur_env = node.saved_env;
                    pc = node.ret_pc;

                    // Reclaim unpinned call, env, and acc_heap frames when no live fork/closure holds them.
                    let (pin_calls, pin_envs, pin_acc) = self
                        .session
                        .forks
                        .last()
                        .map_or((0, 0, 0), |f| (f.calls_len, f.envs_len, f.acc_heap_len));
                    if old_call_id + 1 == self.session.calls.len() as u32
                        && old_call_id >= pin_calls
                    {
                        self.session.calls.pop();
                    }
                    if old_env_id + 1 == self.session.envs.len() as u32
                        && old_env_id >= pin_envs
                        && old_env_id >= self.closure_env_watermark
                        && old_env_id > self.cur_env
                    {
                        self.session.envs.pop();
                        let new_acc_len = old_acc_base.max(pin_acc) as usize;
                        if new_acc_len < self.session.acc_heap.len() {
                            self.session.acc_heap.truncate(new_acc_len);
                        }
                    }
                    continue;
                }
                Op::Format => {
                    self.taint_path();
                    let v = self.pop_val();
                    let fk = JqFormatKind::from_u32(instr.imm32).unwrap_or(JqFormatKind::Text);
                    let out = try_or_throw!(eval_jq_format(fk, v, self.store));
                    self.push_val(out)?;
                    self.check_mem_budget(outputs, row_input)?;
                }
                Op::CallBuiltin => {
                    let arity = instr.reg_a as usize;
                    let bname = self
                        .session
                        .program
                        .key_consts
                        .get(instr.imm32 as usize)
                        .map(String::as_str)
                        .unwrap_or("");
                    if !matches!(
                        bname,
                        "arrays"
                            | "booleans"
                            | "iterables"
                            | "nulls"
                            | "numbers"
                            | "objects"
                            | "scalars"
                            | "strings"
                            | "values"
                            | "debug"
                            | "stderr"
                            | "input"
                            | "inputs"
                    ) {
                        self.taint_path();
                    }
                    if bname == "input" && arity == 0 {
                        let _ = self.pop_val();
                        if self.input_cursor < self.hooks.extra_inputs.len() {
                            let v = self.hooks.extra_inputs[self.input_cursor];
                            self.input_cursor += 1;
                            self.push_val(v)?;
                            pc += 1;
                            continue;
                        }
                        pc = self.throw_msg(String::from("break"))?;
                        continue;
                    }
                    if bname == "inputs" && arity == 0 {
                        let _ = self.pop_val();
                        if self.input_cursor < self.hooks.extra_inputs.len() {
                            let v = self.hooks.extra_inputs[self.input_cursor];
                            self.input_cursor += 1;
                            if self.input_cursor < self.hooks.extra_inputs.len() {
                                self.push_fork(ForkKind::Inputs { pc })?;
                            }
                            self.push_val(v)?;
                            pc += 1;
                            continue;
                        }
                        backtracking = true;
                        continue;
                    }
                    // Stack-allocated args for `arity <= 4` (0 heap allocs on hot builtins!).
                    let mut stack_args = [ValueHandle::NULL; 4];
                    let mut heap_args: Vec<ValueHandle> = Vec::new();
                    let args_slice: &mut [ValueHandle] = if arity <= 4 {
                        &mut stack_args[..arity]
                    } else {
                        heap_args.resize(arity, ValueHandle::NULL);
                        &mut heap_args[..]
                    };
                    if bname == "range" {
                        for i in (0..arity).rev() {
                            args_slice[i] = self.pop_val();
                        }
                    } else {
                        for slot in args_slice.iter_mut() {
                            *slot = self.pop_val();
                        }
                    }
                    let input = self.pop_val();
                    if bname == "range" && (1..=3).contains(&arity) {
                        let (from_h, to_h, by_h) = match arity {
                            1 => (
                                ValueHandle::from_i64(0),
                                args_slice[0],
                                ValueHandle::from_i64(1),
                            ),
                            2 => (args_slice[0], args_slice[1], ValueHandle::from_i64(1)),
                            _ => (args_slice[0], args_slice[1], args_slice[2]),
                        };
                        if let (Some(fi), Some(ti), Some(bi)) =
                            (from_h.as_i64(), to_h.as_i64(), by_h.as_i64())
                        {
                            if self.yield_range_int(pc, fi, ti, bi)? {
                                pc += 1;
                            } else {
                                backtracking = true;
                            }
                            continue;
                        }
                        if matches!(by_h.tag(), ValueTag::Null | ValueTag::Absent) {
                            backtracking = true;
                            continue;
                        }
                        let ascending = match cmp_jq_checked(
                            by_h,
                            ValueHandle::from_i64(0),
                            self.store,
                            self.hooks.cancel,
                        )
                        .unwrap_or(core::cmp::Ordering::Equal)
                        {
                            core::cmp::Ordering::Greater => true,
                            core::cmp::Ordering::Less => false,
                            core::cmp::Ordering::Equal => {
                                backtracking = true;
                                continue;
                            }
                        };
                        if !range_val_cond(from_h, to_h, ascending, self.store) {
                            backtracking = true;
                            continue;
                        }
                        self.push_fork(ForkKind::RangeVal {
                            pc,
                            cur: from_h,
                            to: to_h,
                            by: by_h,
                            ascending,
                        })?;
                        self.push_val(from_h)?;
                        pc += 1;
                        continue;
                    }
                    let now_secs = self
                        .hooks
                        .clock
                        .map_or(0.0, |c| (c.now_ns() as f64) / 1_000_000_000.0);
                    let mut benv = BuiltinEnv {
                        now_secs,
                        module_meta: &self.session.program.module_meta,
                        modulemeta_hook: self.hooks.modulemeta_hook,
                        input_filename: self.hooks.input_filename.as_deref(),
                        input_line_number: self.hooks.input_line_number,
                        debug_out: &mut self.hooks.debug_out,
                        cancel: self.hooks.cancel,
                        uuid_counter: &mut self.session.uuid_counter,
                        #[cfg(feature = "engine-peg")]
                        regex_cache: &mut self.session.regex_cache,
                        #[cfg(feature = "engine-peg")]
                        regex_scratch: &mut self.session.regex_scratch,
                    };
                    match eval_native_builtin(bname, input, args_slice, self.store, &mut benv) {
                        Ok(BuiltinOutcome::Value(v)) => {
                            self.push_val(v)?;
                            self.check_mem_budget(outputs, row_input)?;
                        }
                        Ok(BuiltinOutcome::Backtrack) => {
                            backtracking = true;
                            continue;
                        }
                        Err(msg) => {
                            pc = self.throw_msg(msg)?;
                            continue;
                        }
                    }
                }
                Op::Embed => {
                    self.taint_path();
                    let arg2 = if (instr.flags & EMBED_HAS_ARG2) != 0 {
                        Some(self.pop_val())
                    } else {
                        None
                    };
                    let input = self.pop_val();
                    let Some(spec) = self.session.program.embeds.get(instr.imm32 as usize) else {
                        pc = self.throw_msg(String::from("invalid embed slot"))?;
                        continue;
                    };
                    let Some(hook) = self.hooks.embed_hook.as_deref_mut() else {
                        pc = self.throw_msg(alloc::format!(
                            "~{}{{...}} requires an EmbedRegistry/hook",
                            spec.lang
                        ))?;
                        continue;
                    };
                    let vals = try_or_throw!(hook.eval_embed(spec, input, arg2, self.store));
                    if vals.is_empty() {
                        backtracking = true;
                        continue;
                    }
                    let first = vals[0];
                    if vals.len() > 1 {
                        self.push_fork(ForkKind::EmbedStream { pc, vals, idx: 1 })?;
                    }
                    self.push_val(first)?;
                    self.check_mem_budget(outputs, row_input)?;
                }
            }
            pc += 1;
        }
    }
}

fn extract_jq_label_id(val: ValueHandle, store: &VmStore<'_>) -> Option<u64> {
    let slot = val.arena_slot()?;
    let super::value::ArenaSlotKind::Object(obj) = &store.arena.slot(slot)?.kind else {
        return None;
    };
    if obj.entries.len() != 1 || store.str_bytes(&obj.entries[0].0) != b"__jq" {
        return None;
    }
    let n = handle_as_f64(obj.entries[0].1, store)?;
    (n >= 0.0 && n.is_finite()).then_some(n as u64)
}

fn range_val_cond(cur: ValueHandle, to: ValueHandle, ascending: bool, store: &VmStore<'_>) -> bool {
    if let (Some(cf), Some(tf)) = (handle_as_f64(cur, store), handle_as_f64(to, store)) {
        return if ascending {
            cf.partial_cmp(&tf)
                .is_none_or(|o| o == core::cmp::Ordering::Less)
        } else {
            cf > tf
        };
    }
    let ord = cmp_jq_checked(cur, to, store, None).unwrap_or(core::cmp::Ordering::Equal);
    if ascending {
        ord == core::cmp::Ordering::Less
    } else {
        ord == core::cmp::Ordering::Greater
    }
}

#[cfg(test)]
mod tests {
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
        // 1. `[[1]] | (.[0] + [2]), .[0]` -> `[1,2]`, `[1]` (COW shared propagation!)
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
        assert!(r1.error.is_none());
        assert_eq!(o1, vec!["[1,2]", "[1]"]);

        // 2. `[{"a":1}] | (.[0] + {"b":2}), .[0]` -> `{"a":1,"b":2}`, `{"a":1}`
        let mut p2 = prog1.clone();
        p2.consts[1] = ScalarValue::Struct(vec![("b".into(), ScalarValue::Int64(2))]);
        let k_a = store.alloc_owned_str(b"a");
        let obj = store.alloc_object(vec![(k_a, ValueHandle::from_i64(1))]);
        let outer_obj = store.alloc_array(vec![obj]);
        let (o2, r2) = run_prog(&p2, outer_obj, &mut store, JqRunConfig::default());
        assert!(r2.error.is_none());
        assert_eq!(o2, vec![r#"{"a":1,"b":2}"#, r#"{"a":1}"#]);

        // 3. `[[1]] | ., (.[0] + [2])` -> `[[1]]`, `[1,2]`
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
        assert!(r3.error.is_none());
        assert_eq!(o3, vec!["[[1]]", "[1,2]"]);

        // 4. 100k appends across 7 buckets using `array_extend` / `set_object_field`: O(N) & < 4 MiB.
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
        assert!(
            store2.estimated_owned_bytes() < 4 * 1024 * 1024,
            "100k bucket appends used {} bytes (expected <4 MiB)",
            store2.estimated_owned_bytes()
        );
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
        assert!(rb.error.is_none() && !rb.halted);
        assert_eq!(ob, vec![r#"{"__jq":0}"#]);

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
        // Program: TryBegin(alt, handler=5) -> TryEnd(flags=2) -> Throw("boom") -> Ret -> handler: PushConst(99) -> Ret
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
        // Because `TryEnd(flags=2)` disarmed the destructure-alt Try, "boom" escapes uncaught!
        assert!(out.outputs.is_empty());
        assert_eq!(out.error.unwrap().message, "boom");
    }

    #[test]
    fn memory_and_dag_bombs_and_delpaths_slice_nested() {
        let mut store = VmStore::new(b"");

        // 1. Exponential array doubling hits `JqEvalErrorKind::Memory` cleanly via live_bytes.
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

        // 2. DAG flatten bomb hits budget cleanly without hanging.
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
        let (_, r_flat) = run_prog(&prog_flat, dag, &mut store, JqRunConfig::default());
        assert!(r_flat.error.is_some());

        // 3. BigInt limb cap prevents hang on repeated squaring.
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

        // 4. Nested path inside slice rejected in `eval_delpaths`.
        let a1 = store.alloc_array(vec![ValueHandle::from_i64(1)]);
        let a2 = store.alloc_array(vec![ValueHandle::from_i64(2)]);
        let tgt = store.alloc_array(vec![a1, a2]);
        let ks = store.alloc_owned_str(b"start");
        let ke = store.alloc_owned_str(b"end");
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

        // 1. Path taint on identity-returning value ops.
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
            let (_, r) = run_prog(&prog, input, &mut store, JqRunConfig::default());
            assert!(r.error.is_some(), "path({bname}) must error");
        }

        // 2. Time fixes: extreme `strftime("%s")` no panic, `strptime("%T")` & `fromrfc3339` validation.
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
        let bad_t = store.alloc_owned_str(b"25:00:00");
        let fmt_t = store.alloc_owned_str(b"%T");
        assert!(super::super::jq_time::eval_strptime(bad_t, fmt_t, &mut store).is_err());
        let bad_feb = store.alloc_owned_str(b"2024-02-31T00:00:00Z");
        assert!(super::super::jq_time::eval_fromrfc3339(bad_feb, &mut store).is_err());
        let ok_leap = store.alloc_owned_str(b"2024-02-29T00:00:00Z");
        assert_eq!(
            super::super::jq_time::eval_fromrfc3339(ok_leap, &mut store).unwrap(),
            ValueHandle::from_i64(1_709_164_800)
        );

        // 3. Regex fixes + `JqSession` regex cache reuse across rows.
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
                (r"[a\H]", "", store.alloc_owned_str(b"z"), "true"),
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
                assert!(res.error.is_none() && !res.halted);
                assert_eq!(handle_to_json(res.outputs[0], &store), exp);
            }
            assert_eq!(session.regex_cache.misses(), 1);
            assert_eq!(session.regex_cache.hits(), 3);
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
            lhs: alloc::boxed::Box::new(Expr::Col(0)),
            rhs: alloc::boxed::Box::new(Expr::Lit(ScalarValue::Utf8(String::from("abc")))),
        };
        let mut scratch = Vec::new();
        apply_filter(&mut batch, &pred, EvalDialect::Jq2vl, &mut scratch).unwrap();
        assert_eq!(batch.len(), 0);
    }
}
