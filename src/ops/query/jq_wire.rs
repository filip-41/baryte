//! jq execution, 3-step hybrid prefix-split streaming dispatch, and `VmPushOp`/parallel-window
//! streaming JSON emission inside [`super::QueryEngine`].

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
use core::any::Any;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::engine::vm::{
    JqEvalError, JqEvalErrorKind, JqRunConfig, JqRunOutcome, JqRuntimeHooks, JqSession,
    JsonParseHook, ValueHandle as VH, VmStore, YieldStop, eval_jq_program,
    handle_to_scalar_checked, is_truthy, write_handle_json_bytes_checked,
};
use crate::engine::{
    BatchSink, DynMorselCursor, DynMorselSource, EngineConfig, EngineError, MemoryReservation,
    PipelineGraph, PipelineSink, PipelineStage, Sink, SinkContext, StageArtifact, WorkerSink,
};
use crate::host::{ByteWrite, CancelToken, Clock, Executor, IoError, SyncLock};
use crate::ir::{
    BinaryOp, EvalDialect, ExprArena, ExprId, ExprNode, JqProgram, PlanArena, PlanOp, UnaryOp,
    try_lower_arena_conjunct_with,
};
use crate::lang::jq::{CompiledJq, JqCompileOptions, compile_jq_with_options};
use crate::model::columnar::{
    BatchSeq, BudgetAccount, BufferBacking, ColumnData, ColumnVector, LogicalType, OwnedBatch,
    ScalarValue, ScanPredicate, StringView, VectorBatch,
};
use crate::model::write::{
    JsonSink, WriteError, write_col_row_json, write_f64_json_bytes, write_i64_bytes,
    write_json_escaped_str, write_u64_bytes,
};
use crate::model::{SourceError, SourceErrorKind};

use super::embed::{EmbedRegistry, RegistryEmbedHook};
use super::exec::is_pure_jq_vm_program;
use super::sources::TableSource;
use super::{QueryEngine, QueryError, col_name, single_col_batch};

const MAX_WIRE_STR_BYTES: usize = 16 * 1024 * 1024;
const MAX_WIRE_WORK: usize = 4_000_000;
#[cfg(feature = "fmt-json")]
const MAX_JSON_DEPTH: usize = 10_000;

#[cfg(feature = "fmt-json")]
#[cold]
fn format_json_parse_err(bytes: &[u8], e: crate::model::ParseError) -> String {
    let (line, col) = crate::model::offset_to_line_col(bytes, e.offset as usize);
    if matches!(e.kind, crate::model::ParseErrorKind::DepthExceeded) {
        alloc::format!("line {line}, column {col}: Exceeds the depth limit")
    } else {
        alloc::format!("line {line}, column {col}: {}", e.kind)
    }
}

#[cfg(feature = "fmt-json")]
#[inline]
fn strict_json_opts() -> crate::formats::json::ParseOptions {
    crate::formats::json::ParseOptions {
        max_depth: MAX_JSON_DEPTH,
        ..crate::formats::json::ParseOptions::default()
    }
}

#[cfg(feature = "fmt-json")]
fn parse_json_persistent_to_handle(src: &[u8], store: &mut VmStore<'_>) -> Result<VH, String> {
    let bytes = src.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(src);
    let (opts, outer) = (strict_json_opts(), store.chunk_src());
    let (os, ss) = (outer.as_ptr() as usize, bytes.as_ptr() as usize);
    if ss >= os && ss.saturating_add(bytes.len()) <= os + outer.len() {
        let tape =
            crate::formats::json::build_with_options(&outer[ss - os..ss - os + bytes.len()], opts)
                .map_err(|e| format_json_parse_err(bytes, e))?;
        return Ok(VH::from_tree_node(store.attach_inline_tape(tape), 0));
    }
    let tape = crate::formats::json::build_with_options(bytes, opts)
        .map_err(|e| format_json_parse_err(bytes, e))?;
    store
        .promote_tape_node_owned(&tape, 0)
        .map_err(String::from)
}

#[cfg(feature = "fmt-json")]
struct StrictJsonParseHook;

#[cfg(feature = "fmt-json")]
impl JsonParseHook for StrictJsonParseHook {
    fn parse_json(&self, src: &[u8], store: &mut VmStore<'_>) -> Result<VH, String> {
        parse_json_persistent_to_handle(src, store)
    }
    fn parse_json_stream(&self, src: &[u8], store: &mut VmStore<'_>) -> Result<Vec<VH>, String> {
        let b = src.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(src);
        let (mut vals, mut pos) = (Vec::new(), 0usize);
        let opts = crate::formats::json::ParseOptions {
            max_depth: MAX_JSON_DEPTH,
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
        Ok(vals)
    }
}

#[cfg(feature = "fmt-json")]
static STRICT_JSON_PARSE_HOOK: StrictJsonParseHook = StrictJsonParseHook;

#[inline]
pub(super) fn default_json_parse_hook() -> Option<&'static dyn JsonParseHook> {
    #[cfg(feature = "fmt-json")]
    {
        Some(&STRICT_JSON_PARSE_HOOK)
    }
    #[cfg(not(feature = "fmt-json"))]
    {
        None
    }
}

#[cfg(feature = "fmt-json")]
impl QueryEngine {
    /// Returns the built-in strict RFC 8259 [`JsonParseHook`] backed by `formats::json`.
    #[inline]
    #[must_use]
    pub fn json_parse_hook() -> &'static dyn JsonParseHook {
        &STRICT_JSON_PARSE_HOOK
    }

    /// Parses one strict RFC 8259 JSON value into `store` (zero-copy when borrowing `chunk_src`).
    pub fn parse_json_strict_to_handle(src: &[u8], store: &mut VmStore<'_>) -> Result<VH, String> {
        parse_json_persistent_to_handle(src, store)
    }

    /// Parses one strict RFC 8259 JSON line into `store`'s reusable warm single-line tape buffer.
    pub fn parse_json_line_into_tape(src: &[u8], store: &mut VmStore<'_>) -> Result<VH, String> {
        let bytes = src.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(src);
        let opts = strict_json_opts();
        if let Some(h) = store.parse_warm_line_with(bytes, |chunk, lo, hi, sink| {
            crate::formats::json::parse_with_options(&chunk[lo..hi], sink, opts)
                .map_err(|e| format_json_parse_err(bytes, e))
        })? {
            return Ok(h);
        }
        parse_json_persistent_to_handle(src, store)
    }
}

#[inline]
pub(super) const fn wire_limits(cfg: JqRunConfig) -> (usize, usize, usize) {
    let bl = if cfg.max_mem_bytes == 0 {
        usize::MAX
    } else {
        cfg.max_mem_bytes
    };
    let sl = if bl < MAX_WIRE_STR_BYTES {
        bl
    } else {
        MAX_WIRE_STR_BYTES
    };
    let wl = if cfg.max_steps < MAX_WIRE_WORK as u64 {
        cfg.max_steps as usize
    } else {
        MAX_WIRE_WORK
    };
    (bl, sl, wl)
}

pub(super) fn push_checked_str(dst: &mut String, part: &str, limit: usize) -> Result<(), String> {
    if dst.len().saturating_add(part.len()) > limit {
        return Err(String::from("embed text exceeds memory limit"));
    }
    dst.push_str(part);
    Ok(())
}

pub(super) fn compile_jq_vars(body: &str, vars: &[&str]) -> Result<CompiledJq, String> {
    compile_jq_with_options(
        body,
        &JqCompileOptions {
            variables: vars,
            ..JqCompileOptions::default()
        },
    )
    .map_err(|e| alloc::format!("{e}"))
}

fn wire_limit_err(msg: String, cancel: Option<&dyn CancelToken>) -> JqEvalError {
    let kind = if cancel.is_some_and(CancelToken::is_cancelled) || msg == "cancelled" {
        JqEvalErrorKind::Cancelled
    } else if msg.contains("work budget exceeded") || msg.contains("step budget exceeded") {
        JqEvalErrorKind::Budget
    } else {
        JqEvalErrorKind::Memory
    };
    JqEvalError {
        kind,
        message: msg,
        exit_code: crate::ir::JqExitCode::Runtime.code(),
    }
}

/// Materialized jq query result with owned [`ScalarValue`] outputs and jq exit-code status.
#[derive(Debug, Clone)]
pub struct JqQueryResult {
    /// Emitted values.
    pub values: Vec<ScalarValue>,
    /// jq exit code (`0..=5` or explicit `halt_error(n)`).
    pub exit_code: i32,
    /// `true` when the 3-step compile-time hybrid columnar prefix path executed on at least one batch.
    pub used_hybrid_prefix: bool,
    /// Terminal runtime error, if any.
    pub error: Option<JqEvalError>,
}

pub(super) fn intern_col_keys(names: &[String], count: usize, store: &mut VmStore<'_>) -> Vec<VH> {
    (0..count)
        .map(|ci| store.alloc_owned_str(col_name(names, ci).as_bytes()))
        .collect()
}

fn params_to_vars(engine: Option<&QueryEngine>, store: &mut VmStore<'_>) -> BTreeMap<String, VH> {
    engine
        .map(|e| {
            e.params_map()
                .iter()
                .map(|(k, v)| (k.clone(), store.from_scalar(v)))
                .collect()
        })
        .unwrap_or_default()
}

pub(super) fn batch_row_handle(
    batch: &OwnedBatch,
    r: usize,
    as_obj: bool,
    col_keys: &[VH],
    store: &mut VmStore<'_>,
) -> VH {
    let phys = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
    if let Some(raw) = u32::try_from(phys)
        .ok()
        .and_then(|idx| batch.outlier_raw_bytes(idx))
        && let Some(h) = default_json_parse_hook().and_then(|hp| hp.parse_json(raw, store).ok())
    {
        return h;
    }
    if !as_obj {
        return store.from_column_row(&batch.columns[0], phys);
    }
    let entries = batch
        .columns
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_absent(phys))
        .map(|(ci, c)| {
            let k = col_keys
                .get(ci)
                .copied()
                .unwrap_or_else(|| store.alloc_owned_str(alloc::format!("col_{ci}").as_bytes()));
            (k, store.from_column_row(c, phys))
        })
        .collect();
    store.alloc_object(entries)
}

#[derive(Clone, Copy)]
struct JqBatchCtx<'a> {
    engine: Option<&'a QueryEngine>,
    registry: &'a EmbedRegistry,
    cfg: JqRunConfig,
    clock: Option<&'a dyn Clock>,
    cancel: Option<&'a dyn CancelToken>,
    embed_depth: usize,
    as_obj: Option<bool>,
    emit_on_empty: bool,
}

fn drive_batch_session<T>(
    program: &JqProgram,
    batches: &[OwnedBatch],
    col_names: &[String],
    ctx: JqBatchCtx<'_>,
    mut on_row: impl FnMut(
        &mut JqSession<'_>,
        VH,
        &mut VmStore<'static>,
        &mut JqRuntimeHooks<'_>,
    ) -> Option<T>,
) -> Result<Option<T>, QueryError> {
    let mut store = VmStore::new(b"");
    let vars = params_to_vars(ctx.engine, &mut store);
    let mut embed_hook = ctx
        .engine
        .map_or_else(
            || RegistryEmbedHook::new(ctx.registry),
            RegistryEmbedHook::from_engine,
        )
        .with_runtime(ctx.cfg, ctx.clock, ctx.cancel)
        .with_embed_depth(ctx.embed_depth);
    let mut session = JqSession::new(program);
    let mut hooks = JqRuntimeHooks {
        vars,
        clock: ctx.clock,
        cancel: ctx.cancel,
        embed_hook: Some(&mut embed_hook),
        json_parse: default_json_parse_hook(),
        ..JqRuntimeHooks::default()
    };
    if batches.is_empty() {
        return Ok(ctx
            .emit_on_empty
            .then(|| on_row(&mut session, VH::NULL, &mut store, &mut hooks))
            .flatten());
    }
    let (mut col_keys, mut last_compactions) = (Vec::<VH>::new(), store.compactions_run);
    for batch in batches {
        let row_as_obj = ctx.as_obj.unwrap_or(batch.columns.len() > 1);
        for r in 0..batch.len() {
            if ctx.cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(QueryError::Engine(EngineError::Cancelled));
            }
            if row_as_obj
                && (col_keys.len() != batch.columns.len()
                    || store.compactions_run != last_compactions)
            {
                col_keys = intern_col_keys(col_names, batch.columns.len(), &mut store);
                last_compactions = store.compactions_run;
            }
            let row_h = batch_row_handle(batch, r, row_as_obj, &col_keys, &mut store);
            let before = store.compactions_run;
            if let Some(done) = on_row(&mut session, row_h, &mut store, &mut hooks) {
                return Ok(Some(done));
            }
            if store.compactions_run != before {
                col_keys.clear();
            }
            if store.scratch_bytes() >= store.compaction_threshold_bytes {
                store.compact_if_needed_with_visitor(true, |visit| {
                    session.visit_cached_roots(&mut *visit);
                    hooks.vars.values_mut().for_each(&mut *visit);
                    hooks.extra_inputs.iter_mut().for_each(&mut *visit);
                    col_keys.iter_mut().for_each(&mut *visit);
                });
            }
            if !col_keys.is_empty() {
                last_compactions = store.compactions_run;
            }
        }
    }
    Ok(None)
}

fn run_session_over_batches(
    program: &JqProgram,
    batches: &[OwnedBatch],
    col_names: &[String],
    ctx: JqBatchCtx<'_>,
    out_values: &mut Vec<ScalarValue>,
) -> Result<(i32, Option<JqEvalError>), QueryError> {
    let (byte_lim, _, work_lim) = wire_limits(ctx.cfg);
    if let Some(done) = drive_batch_session(
        program,
        batches,
        col_names,
        ctx,
        |session, row_h, store, hooks| {
            let out = session.eval_row(row_h, store, ctx.cfg, hooks);
            for h in out.outputs {
                match handle_to_scalar_checked(h, store, byte_lim, work_lim, ctx.cancel) {
                    Ok(v) => out_values.push(v),
                    Err(msg) => {
                        let err = wire_limit_err(msg, ctx.cancel);
                        return Some((err.exit_code, Some(err)));
                    }
                }
            }
            if let Some(err) = out.error {
                return Some((err.exit_code, Some(err)));
            }
            out.halted.then_some((out.exit_code, None))
        },
    )? {
        return Ok(done);
    }
    Ok((compute_exit_code(out_values, ctx.cfg.exit_status), None))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_jq_program_on_batches_at_depth(
    program: &JqProgram,
    in_names: &[String],
    input: &[OwnedBatch],
    engine: Option<&QueryEngine>,
    registry: &EmbedRegistry,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
    embed_depth: usize,
    emit_on_empty: bool,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    let mut results = Vec::new();
    let ctx = JqBatchCtx {
        engine,
        registry,
        cfg: JqRunConfig::default(),
        clock,
        cancel,
        embed_depth,
        as_obj: None,
        emit_on_empty,
    };
    let (_, err) = run_session_over_batches(program, input, in_names, ctx, &mut results)?;
    if let Some(e) = err {
        return Err(QueryError::Embed(e.message));
    }
    Ok((
        vec![String::from("value")],
        single_col_batch(LogicalType::Variant, &results)?,
    ))
}

/// Outcome returned by streaming [`QueryEngine::eval_jq_stream`] and
/// [`QueryEngine::query_jq_table_into_json`].
#[derive(Debug, Clone)]
pub struct JqStreamOutcome {
    /// Total values emitted to the caller callback or writer.
    pub emitted: u64,
    /// Truthiness of the last emitted value (`None` if zero values were emitted).
    pub last_truthy: Option<bool>,
    /// Classified jq exit code (`0..=5` or explicit `halt_error(n)`).
    pub exit_code: i32,
    /// `true` when execution stopped via `halt` or `halt_error(n)`.
    pub halted: bool,
    /// `true` when the output sink reported [`IoError::BrokenPipe`] and evaluation stopped early.
    pub broken_pipe: bool,
    /// `true` when the 3-step compile-time hybrid columnar prefix path executed on this query.
    pub used_hybrid_prefix: bool,
    /// Terminal runtime or write error, if any.
    pub error: Option<JqEvalError>,
}

impl JqStreamOutcome {
    const fn base(emitted: u64, last_truthy: Option<bool>, exit_code: i32, hybrid: bool) -> Self {
        Self {
            emitted,
            last_truthy,
            exit_code,
            halted: false,
            broken_pipe: false,
            used_hybrid_prefix: hybrid,
            error: None,
        }
    }
    const fn ok(emitted: u64, last_truthy: Option<bool>, exit_status: bool, hybrid: bool) -> Self {
        Self::base(
            emitted,
            last_truthy,
            exit_code_from_last(last_truthy, exit_status),
            hybrid,
        )
    }
    fn err(emitted: u64, last_truthy: Option<bool>, error: JqEvalError, hybrid: bool) -> Self {
        let code = error.exit_code;
        Self {
            error: Some(error),
            ..Self::base(emitted, last_truthy, code, hybrid)
        }
    }
    fn from_write_err(
        err: WriteError,
        emitted: u64,
        last_truthy: Option<bool>,
        hybrid: bool,
    ) -> Self {
        if matches!(err, WriteError::Io(IoError::BrokenPipe)) {
            return Self {
                halted: true,
                broken_pipe: true,
                ..Self::base(emitted, last_truthy, 0, hybrid)
            };
        }
        Self::err(
            emitted,
            last_truthy,
            JqEvalError {
                kind: JqEvalErrorKind::Runtime,
                message: alloc::format!("{err}"),
                exit_code: crate::ir::JqExitCode::Runtime.code(),
            },
            hybrid,
        )
    }
}

fn split_jq_pushable_predicates(
    exprs: &mut ExprArena,
    filter: ExprId,
    scan_types: &[LogicalType],
    allow_pushdown: bool,
) -> (Vec<ScanPredicate>, Option<ExprId>) {
    if !allow_pushdown {
        return (Vec::new(), Some(filter));
    }
    let mut conjuncts = Vec::new();
    exprs.split_and(filter, &mut conjuncts);
    let mut pushed = Vec::new();
    let mut residual = Vec::new();
    for c in conjuncts {
        if let Some(sp) =
            try_lower_arena_conjunct_with(exprs, c, |col| scan_types.get(col), EvalDialect::Jq2vl)
        {
            pushed.push(sp);
        } else {
            residual.push(c);
        }
    }
    let rem = residual
        .into_iter()
        .reduce(|acc, rhs| exprs.binary(BinaryOp::And, acc, rhs));
    (pushed, rem)
}

fn build_json_prefixes(names: &[String]) -> Vec<Vec<u8>> {
    names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let mut p = Vec::with_capacity(name.len() + 4);
            p.push(if i == 0 { b'{' } else { b',' });
            write_json_escaped_str(name.as_bytes(), false, &mut p);
            p.push(b':');
            p
        })
        .collect()
}

enum DirectColReader<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
    U64(&'a [u64]),
    F64(&'a [f64]),
    Str(&'a [StringView], &'a [BufferBacking<'a>]),
    Bool(&'a [u8]),
    Generic(&'a ColumnVector<'a>),
}

impl<'a> DirectColReader<'a> {
    fn from_col(col: &'a ColumnVector<'a>) -> Self {
        if col.validity().is_none_or(|bm| bm.count_nulls() == 0)
            && col.absent().is_none_or(|bm| bm.count_valid() == 0)
        {
            match (&col.logical_type, &col.data) {
                (LogicalType::Int32, ColumnData::FlatI32(v)) => return Self::I32(v),
                (LogicalType::Int64, ColumnData::FlatI64(v)) => return Self::I64(v),
                (LogicalType::UInt64, ColumnData::FlatU64(v)) => return Self::U64(v),
                (LogicalType::Float64, ColumnData::FlatF64(v)) => return Self::F64(v),
                (LogicalType::Utf8, ColumnData::StringView { views, buffers }) => {
                    return Self::Str(views, buffers.as_slice());
                }
                (LogicalType::Bool, ColumnData::FlatBool(v)) => return Self::Bool(v),
                _ => {}
            }
        }
        Self::Generic(col)
    }

    #[inline(always)]
    fn write_row(&self, phys: usize, out: &mut Vec<u8>) -> Result<(), WriteError> {
        match self {
            Self::I32(v) => write_i64_bytes(i64::from(v[phys]), out),
            Self::I64(v) => write_i64_bytes(v[phys], out),
            Self::U64(v) => write_u64_bytes(v[phys], out),
            Self::F64(v) => {
                let f = v[phys];
                if f.is_finite() {
                    write_f64_json_bytes(f, out);
                } else {
                    out.extend_from_slice(b"null");
                }
            }
            Self::Str(views, bufs) => {
                write_json_escaped_str(views[phys].as_bytes(bufs), false, out);
            }
            Self::Bool(v) => out.extend_from_slice(if v[phys] != 0 { b"true" } else { b"false" }),
            Self::Generic(col) => {
                if !col.is_valid(phys) || col.is_absent(phys) {
                    out.extend_from_slice(b"null");
                } else {
                    let mut sink = JsonSink::compact_direct(out);
                    write_col_row_json(col, phys, 0, &mut sink)?;
                    sink.flush_buf()?;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn is_truthy(&self, phys: usize) -> bool {
        match self {
            Self::Bool(v) => v[phys] != 0,
            Self::Generic(col) => col_row_is_truthy(col, phys),
            _ => true,
        }
    }
}

/// Formats every row of `batch` as compact NDJSON directly into `buf`, hoisting column dispatch
/// out of the row loop; returns `Ok(None)` if there are no rows to emit, else the last row's
/// truthiness.
fn format_batch_json_into(
    batch: &VectorBatch<'_>,
    prefixes: &[Vec<u8>],
    is_obj_out: bool,
    buf: &mut Vec<u8>,
) -> Result<Option<bool>, WriteError> {
    let n = batch.len();
    if n == 0 || (!is_obj_out && batch.columns.is_empty()) {
        return Ok(None);
    }
    let readers: Vec<_> = batch
        .columns
        .iter()
        .map(DirectColReader::from_col)
        .collect();
    let sel = batch.sel.as_deref();
    let has_absent = is_obj_out
        && batch
            .columns
            .iter()
            .any(|c| c.absent().is_some_and(|bm| bm.count_valid() > 0));
    let per_row = if !is_obj_out {
        20
    } else if readers.is_empty() {
        3
    } else {
        prefixes.iter().map(Vec::len).sum::<usize>() + readers.len().saturating_mul(16) + 2
    };
    buf.reserve(n.saturating_mul(per_row));
    for r in 0..n {
        let phys = sel.map_or(r, |s| s[r] as usize);
        if !is_obj_out {
            readers[0].write_row(phys, buf)?;
            buf.push(b'\n');
        } else if readers.is_empty() {
            buf.extend_from_slice(b"{}\n");
        } else if !has_absent {
            for (ci, reader) in readers.iter().enumerate() {
                if let Some(p) = prefixes.get(ci) {
                    buf.extend_from_slice(p);
                } else {
                    buf.push(if ci == 0 { b'{' } else { b',' });
                    write_json_escaped_str(alloc::format!("col_{ci}").as_bytes(), false, buf);
                    buf.push(b':');
                }
                reader.write_row(phys, buf)?;
            }
            buf.extend_from_slice(b"}\n");
        } else {
            buf.push(b'{');
            let mut first = true;
            for (ci, (col, reader)) in batch.columns.iter().zip(&readers).enumerate() {
                if col.is_absent(phys) {
                    continue;
                }
                if !first {
                    buf.push(b',');
                }
                first = false;
                if let Some(p) = prefixes.get(ci) {
                    buf.extend_from_slice(&p[1..]);
                } else {
                    write_json_escaped_str(alloc::format!("col_{ci}").as_bytes(), false, buf);
                    buf.push(b':');
                }
                reader.write_row(phys, buf)?;
            }
            buf.extend_from_slice(b"}\n");
        }
    }
    let last_phys = sel.map_or(n - 1, |s| s[n - 1] as usize);
    Ok(Some(is_obj_out || readers[0].is_truthy(last_phys)))
}

/// Streaming columnar-to-JSON [`BatchSink`] for fixed-schema hybrid runs, fed in [`BatchSeq`]
/// order by [`PipelineGraph`]'s reorder window; stops on the first `BrokenPipe`.
struct JqJsonBatchSink<'a> {
    out: &'a mut dyn ByteWrite,
    prefixes: Vec<Vec<u8>>,
    is_obj_out: bool,
    res: MemoryReservation,
    buf: Vec<u8>,
    emitted: u64,
    last_truthy: Option<bool>,
    broken_pipe: bool,
}

impl BatchSink for JqJsonBatchSink<'_> {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        self.buf.clear();
        let Some(truthy) =
            format_batch_json_into(&batch, &self.prefixes, self.is_obj_out, &mut self.buf)?
        else {
            return Ok(());
        };
        if let Err(err) = self.out.write_all(&self.buf) {
            self.broken_pipe = matches!(err, IoError::BrokenPipe);
            return Err(EngineError::Io(err));
        }
        self.res.set_usage(self.buf.len())?;
        let _ = self.res.set_usage(0);
        self.emitted += batch.len() as u64;
        self.last_truthy = Some(truthy);
        Ok(())
    }
}

/// Parallel NDJSON formatter for drift-risk hybrid runs: each worker formats its own batches and
/// the caller writes their spans in [`BatchSeq`] order once the run finishes drift-free. The
/// output is held whole until then, charged to the query budget.
struct JqJsonParallelSink {
    prefixes: Arc<[Vec<u8>]>,
    is_obj_out: bool,
    done: SyncLock<Vec<JqJsonWorker>>,
}

struct JqJsonWorker {
    prefixes: Arc<[Vec<u8>]>,
    is_obj_out: bool,
    bytes: Vec<u8>,
    /// `(seq, start, end, last row truthy)` per formatted batch.
    spans: Vec<(BatchSeq, usize, usize, bool)>,
    rows: u64,
    res: MemoryReservation,
}

impl WorkerSink for JqJsonWorker {
    fn consume_borrowed(
        &mut self,
        batch: &VectorBatch<'_>,
        ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        if ctx.stage_cancel.is_cancelled() {
            return Ok(true);
        }
        let start = self.bytes.len();
        if let Some(truthy) =
            format_batch_json_into(batch, &self.prefixes, self.is_obj_out, &mut self.bytes)?
        {
            self.res.set_usage(self.bytes.len())?;
            self.spans
                .push((batch.seq(), start, self.bytes.len(), truthy));
            self.rows += batch.len() as u64;
        }
        Ok(false)
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

impl PipelineSink for JqJsonParallelSink {
    fn name(&self) -> &'static str {
        "JqJsonEmit"
    }

    fn new_worker(
        &self,
        _: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
        Ok(Box::new(JqJsonWorker {
            prefixes: Arc::clone(&self.prefixes),
            is_obj_out: self.is_obj_out,
            bytes: Vec::new(),
            spans: Vec::new(),
            rows: 0,
            res: ctx.budget.register_reservation(0),
        }))
    }

    fn finalize(
        &self,
        workers: Vec<Box<dyn WorkerSink>>,
        _: &[LogicalType],
        _: &SinkContext<'_>,
        _: &dyn Executor,
        _: &dyn CancelToken,
        _: &mut dyn BatchSink,
    ) -> Result<Option<StageArtifact>, EngineError> {
        let ws = workers
            .into_iter()
            .filter_map(|w| w.into_any().downcast::<JqJsonWorker>().ok());
        self.done.with(|d| d.extend(ws.map(|w| *w)));
        Ok(None)
    }
}

struct NoBatches;

impl BatchSink for NoBatches {
    fn push_batch(&mut self, _: OwnedBatch) -> Result<(), EngineError> {
        Ok(())
    }
}

type PureBatchOut = (Vec<u8>, u64, Option<bool>, Option<JqEvalError>, bool, i32);

/// Evaluates one batch through a pure per-row [`JqProgram`] and formats compact NDJSON bytes into
/// an owned buffer (used by multi-core parallel batch windows).
#[allow(clippy::too_many_arguments)]
fn eval_pure_batch_to_json(
    program: &JqProgram,
    batch: &OwnedBatch,
    col_names: &[String],
    as_obj: bool,
    cfg: JqRunConfig,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
) -> PureBatchOut {
    let mut store = VmStore::new(b"");
    let mut session = JqSession::new(program);
    let mut hooks = JqRuntimeHooks {
        clock,
        cancel,
        json_parse: default_json_parse_hook(),
        ..JqRuntimeHooks::default()
    };
    let col_keys = if as_obj {
        intern_col_keys(col_names, batch.columns.len(), &mut store)
    } else {
        Vec::new()
    };
    let (_, str_lim, work_lim) = wire_limits(cfg);
    let mut out_buf = Vec::with_capacity(batch.len().saturating_mul(32));
    let mut yield_buf = Vec::with_capacity(64);
    let (mut emitted, mut last_truthy) = (0u64, None);

    for r in 0..batch.len() {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            return (
                out_buf,
                emitted,
                last_truthy,
                Some(JqEvalError {
                    kind: JqEvalErrorKind::Cancelled,
                    message: String::from("cancelled"),
                    exit_code: crate::ir::JqExitCode::Runtime.code(),
                }),
                false,
                crate::ir::JqExitCode::Runtime.code(),
            );
        }
        let mut row_h = batch_row_handle(batch, r, as_obj, &col_keys, &mut store);
        session.reset_for_row(&mut store, &hooks);
        loop {
            yield_buf.clear();
            let step = session.step_row(
                &mut row_h,
                &mut yield_buf,
                64,
                &mut store,
                cfg,
                &mut hooks,
                None,
                &mut [],
            );
            for &vh in &yield_buf {
                emitted += 1;
                last_truthy = Some(is_truthy(vh, &store));
                if write_handle_json_bytes_checked(
                    vh,
                    &store,
                    &mut out_buf,
                    str_lim,
                    work_lim,
                    cancel,
                )
                .is_err()
                {
                    let err = wire_limit_err(String::from("output exceeds memory limit"), cancel);
                    let code = err.exit_code;
                    return (out_buf, emitted, last_truthy, Some(err), false, code);
                }
                out_buf.push(b'\n');
            }
            match step {
                Ok(YieldStop::BatchFull) if session.has_live_forks() => {}
                Ok(_) => break,
                Err(err) => {
                    if let JqEvalErrorKind::Halt(code) = err.kind {
                        let e = (code != 0 && !err.message.is_empty()).then_some(err);
                        return (out_buf, emitted, last_truthy, e, true, code);
                    }
                    let code = err.exit_code;
                    return (out_buf, emitted, last_truthy, Some(err), false, code);
                }
            }
        }
    }
    (
        out_buf,
        emitted,
        last_truthy,
        None,
        false,
        exit_code_from_last(last_truthy, cfg.exit_status),
    )
}

/// Streaming per-row VM [`BatchSink`] fed in [`BatchSeq`] order by `PipelineGraph`'s
/// `OrderedStream`. Flushes batch 0 immediately for instant `| head -n 10` early exit (`BrokenPipe`
/// -> `stage_cancel`), and evaluates bounded parallel windows across cores for pure per-row jq!
struct JqVmBatchSink<'a> {
    engine: &'a QueryEngine,
    program: &'a JqProgram,
    col_names: &'a [String],
    as_obj: bool,
    cfg: JqRunConfig,
    exec: &'a dyn Executor,
    clock: &'a dyn Clock,
    cancel: &'a dyn CancelToken,
    out: &'a mut dyn ByteWrite,
    used_hybrid: bool,
    parallel_window_cap: usize,
    window: Vec<OwnedBatch>,
    first_flushed: bool,
    store: VmStore<'static>,
    col_keys: Vec<VH>,
    last_compactions: u64,
    line_buf: Vec<u8>,
    emitted: u64,
    last_truthy: Option<bool>,
    terminal: Option<JqStreamOutcome>,
}

impl<'a> JqVmBatchSink<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        engine: &'a QueryEngine,
        program: &'a JqProgram,
        col_names: &'a [String],
        as_obj: bool,
        cfg: JqRunConfig,
        exec: &'a dyn Executor,
        clock: &'a dyn Clock,
        cancel: &'a dyn CancelToken,
        out: &'a mut dyn ByteWrite,
        used_hybrid: bool,
    ) -> Self {
        let can_parallel = exec.parallelism() > 1
            && engine.params_map().is_empty()
            && is_pure_jq_vm_program(program);
        let parallel_window_cap = if can_parallel {
            exec.parallelism().clamp(2, 8)
        } else {
            1
        };
        let store = VmStore::new(b"");
        let last_compactions = store.compactions_run;
        Self {
            engine,
            program,
            col_names,
            as_obj,
            cfg,
            exec,
            clock,
            cancel,
            out,
            used_hybrid,
            parallel_window_cap,
            window: Vec::with_capacity(parallel_window_cap),
            first_flushed: false,
            store,
            col_keys: Vec::new(),
            last_compactions,
            line_buf: Vec::with_capacity(256),
            emitted: 0,
            last_truthy: None,
            terminal: None,
        }
    }

    fn eval_serial_batch(&mut self, batch: &OwnedBatch) -> Result<(), EngineError> {
        let mut embed_hook = RegistryEmbedHook::from_engine(self.engine).with_runtime(
            self.cfg,
            Some(self.clock),
            Some(self.cancel),
        );
        let mut session = JqSession::new(self.program);
        let vars = params_to_vars(Some(self.engine), &mut self.store);
        let mut hooks = JqRuntimeHooks {
            vars,
            clock: Some(self.clock),
            cancel: Some(self.cancel),
            embed_hook: Some(&mut embed_hook),
            json_parse: default_json_parse_hook(),
            ..JqRuntimeHooks::default()
        };
        for r in 0..batch.len() {
            if self.cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            if self.as_obj
                && (self.col_keys.len() != batch.columns.len()
                    || self.store.compactions_run != self.last_compactions)
            {
                self.col_keys =
                    intern_col_keys(self.col_names, batch.columns.len(), &mut self.store);
                self.last_compactions = self.store.compactions_run;
            }
            let row_h = batch_row_handle(batch, r, self.as_obj, &self.col_keys, &mut self.store);
            let before = self.store.compactions_run;
            let step = self.engine.eval_handle_json(
                &mut session,
                row_h,
                &mut self.store,
                self.cfg,
                &mut hooks,
                self.cancel,
                &mut self.line_buf,
                self.out,
            );
            self.emitted += step.emitted;
            if step.last_truthy.is_some() {
                self.last_truthy = step.last_truthy;
            }
            if step.broken_pipe || step.halted || step.error.is_some() {
                let bp = step.broken_pipe;
                self.terminal = Some(JqStreamOutcome {
                    emitted: self.emitted,
                    last_truthy: self.last_truthy,
                    used_hybrid_prefix: self.used_hybrid,
                    ..step
                });
                return Err(if bp {
                    EngineError::Io(IoError::BrokenPipe)
                } else {
                    EngineError::Cancelled
                });
            }
            if self.store.compactions_run != before {
                self.col_keys.clear();
            }
            if self.store.scratch_bytes() >= self.store.compaction_threshold_bytes {
                self.store.compact_if_needed_with_visitor(true, |visit| {
                    session.visit_cached_roots(&mut *visit);
                    hooks.vars.values_mut().for_each(&mut *visit);
                    hooks.extra_inputs.iter_mut().for_each(&mut *visit);
                    self.col_keys.iter_mut().for_each(&mut *visit);
                });
            }
            if !self.col_keys.is_empty() {
                self.last_compactions = self.store.compactions_run;
            }
        }
        Ok(())
    }

    fn flush_parallel_window(&mut self) -> Result<(), EngineError> {
        if self.window.is_empty() {
            return Ok(());
        }
        let batches = core::mem::take(&mut self.window);
        if batches.len() == 1 {
            return self.eval_serial_batch(&batches[0]);
        }
        let n = batches.len();
        let results: SyncLock<Vec<Option<PureBatchOut>>> =
            SyncLock::new((0..n).map(|_| None).collect());
        let (prog, names, as_obj, cfg, clock, cancel) = (
            self.program,
            self.col_names,
            self.as_obj,
            self.cfg,
            self.clock,
            self.cancel,
        );
        self.exec.run_parallel(n, &|wid, active| {
            let step = active.max(1);
            for idx in (wid..n).step_by(step) {
                let r = eval_pure_batch_to_json(
                    prog,
                    &batches[idx],
                    names,
                    as_obj,
                    cfg,
                    Some(clock),
                    Some(cancel),
                );
                results.with(|slot| slot[idx] = Some(r));
            }
        });
        for item in results.into_inner().into_iter().flatten() {
            let (buf, em, lt, err, halted, code) = item;
            if !buf.is_empty()
                && let Err(io_err) = self.out.write_all(&buf)
            {
                let oc = JqStreamOutcome::from_write_err(
                    WriteError::Io(io_err),
                    self.emitted,
                    self.last_truthy,
                    self.used_hybrid,
                );
                let bp = oc.broken_pipe;
                self.terminal = Some(oc);
                return Err(if bp {
                    EngineError::Io(IoError::BrokenPipe)
                } else {
                    EngineError::Io(io_err)
                });
            }
            self.emitted += em;
            if lt.is_some() {
                self.last_truthy = lt;
            }
            if halted || err.is_some() {
                self.terminal = Some(JqStreamOutcome {
                    emitted: self.emitted,
                    last_truthy: self.last_truthy,
                    exit_code: code,
                    halted,
                    broken_pipe: false,
                    used_hybrid_prefix: self.used_hybrid,
                    error: err,
                });
                return Err(EngineError::Cancelled);
            }
        }
        Ok(())
    }

    fn into_outcome(self) -> JqStreamOutcome {
        self.terminal.unwrap_or_else(|| {
            JqStreamOutcome::ok(
                self.emitted,
                self.last_truthy,
                self.cfg.exit_status,
                self.used_hybrid,
            )
        })
    }
}

impl BatchSink for JqVmBatchSink<'_> {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        if batch.is_empty() {
            return Ok(());
        }
        // Flush the very first batch immediately so `| head -n 10` hits BrokenPipe on batch 0.
        if !self.first_flushed || self.parallel_window_cap <= 1 {
            self.first_flushed = true;
            return self.eval_serial_batch(&batch);
        }
        self.window.push(batch);
        if self.window.len() >= self.parallel_window_cap {
            self.flush_parallel_window()?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), EngineError> {
        self.flush_parallel_window()
    }
}

impl QueryEngine {
    /// Compiles a jq 1.8.2 filter string (including 3-step compile-time hybrid prefix split).
    pub fn compile_jq(&self, src: &str) -> Result<CompiledJq, QueryError> {
        self.compile_jq_with_options(src, &JqCompileOptions::default())
    }

    /// Compiles a jq 1.8.2 filter string with explicit [`JqCompileOptions`].
    pub fn compile_jq_with_options(
        &self,
        src: &str,
        opts: &JqCompileOptions<'_>,
    ) -> Result<CompiledJq, QueryError> {
        compile_jq_with_options(src, opts).map_err(|e| QueryError::Embed(alloc::format!("{e}")))
    }

    fn with_embed_hook<R>(
        &self,
        cfg: JqRunConfig,
        hooks: &mut JqRuntimeHooks<'_>,
        f: impl FnOnce(&mut JqRuntimeHooks<'_>) -> R,
    ) -> R {
        if hooks.json_parse.is_none() {
            hooks.json_parse = default_json_parse_hook();
        }
        if hooks.embed_hook.is_some() || hooks.sq_host.is_some() {
            return f(hooks);
        }
        let mut embed_hook =
            RegistryEmbedHook::from_engine(self).with_runtime(cfg, hooks.clock, hooks.cancel);
        let mut scoped = JqRuntimeHooks {
            clock: hooks.clock,
            cancel: hooks.cancel,
            env: core::mem::take(&mut hooks.env),
            vars: core::mem::take(&mut hooks.vars),
            extra_inputs: core::mem::take(&mut hooks.extra_inputs),
            input_filename: hooks.input_filename.take(),
            input_line_number: hooks.input_line_number,
            doc_index: hooks.doc_index,
            file_index: hooks.file_index,
            embed_hook: Some(&mut embed_hook),
            sq_host: None,
            modulemeta_hook: hooks.modulemeta_hook,
            json_parse: hooks.json_parse,
            debug_out: core::mem::take(&mut hooks.debug_out),
        };
        let out = f(&mut scoped);
        (
            hooks.env,
            hooks.vars,
            hooks.extra_inputs,
            hooks.input_filename,
            hooks.input_line_number,
            hooks.debug_out,
        ) = (
            scoped.env,
            scoped.vars,
            scoped.extra_inputs,
            scoped.input_filename,
            scoped.input_line_number,
            scoped.debug_out,
        );
        out
    }

    /// Evaluates a compiled jq [`JqSession`] over one input [`VH`], streaming each yielded [`VH`]
    /// to `on_emit` in bounded chunks (`chunk_yield`) and stopping immediately on `BrokenPipe`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_jq_stream<F>(
        &self,
        session: &mut JqSession<'_>,
        mut input: VH,
        store: &mut VmStore<'_>,
        cfg: JqRunConfig,
        hooks: &mut JqRuntimeHooks<'_>,
        chunk_yield: usize,
        mut on_emit: F,
    ) -> JqStreamOutcome
    where
        F: FnMut(VH, &VmStore<'_>) -> Result<(), WriteError>,
    {
        for (k, v) in self.params_map() {
            hooks
                .vars
                .entry(k.clone())
                .or_insert_with(|| store.from_scalar(v));
        }
        let (yield_cap, mut emitted, mut last_truthy) = (chunk_yield.max(1), 0u64, None);
        let mut batch = Vec::with_capacity(yield_cap.min(64));
        self.with_embed_hook(cfg, hooks, |active_hooks| {
            session.reset_for_row(store, active_hooks);
            loop {
                batch.clear();
                let step = session.step_row(
                    &mut input,
                    &mut batch,
                    yield_cap,
                    store,
                    cfg,
                    active_hooks,
                    None,
                    &mut [],
                );
                for &h in &batch {
                    emitted += 1;
                    last_truthy = Some(is_truthy(h, store));
                    if let Err(err) = on_emit(h, store) {
                        return JqStreamOutcome::from_write_err(err, emitted, last_truthy, false);
                    }
                }
                match step {
                    Ok(YieldStop::BatchFull) if session.has_live_forks() => {}
                    Ok(_) => break,
                    Err(err) => {
                        return if let JqEvalErrorKind::Halt(code) = err.kind {
                            JqStreamOutcome {
                                emitted,
                                last_truthy,
                                exit_code: code,
                                halted: true,
                                broken_pipe: false,
                                used_hybrid_prefix: false,
                                error: (code != 0 && !err.message.is_empty()).then_some(err),
                            }
                        } else {
                            JqStreamOutcome::err(emitted, last_truthy, err, false)
                        };
                    }
                }
            }
            JqStreamOutcome::ok(emitted, last_truthy, cfg.exit_status, false)
        })
    }

    /// Evaluates a compiled jq query against a single [`ScalarValue`] input.
    pub fn eval_jq_scalar(
        &self,
        compiled: &CompiledJq,
        input: &ScalarValue,
        cfg: JqRunConfig,
    ) -> JqQueryResult {
        let mut store = VmStore::new(b"");
        let in_h = store.from_scalar(input);
        self.eval_jq_handle(&compiled.program, in_h, &mut store, cfg, None, None)
    }

    /// Evaluates a jq filter string directly against raw JSON bytes using a zero-copy [`crate::model::TreeTape`].
    #[cfg(feature = "fmt-json")]
    pub fn query_jq_json(
        &self,
        filter: &str,
        json_src: &[u8],
    ) -> Result<JqQueryResult, QueryError> {
        let compiled = self.compile_jq(filter)?;
        let bytes = json_src
            .strip_prefix(&[0xEF, 0xBB, 0xBF])
            .unwrap_or(json_src);
        let tape = crate::formats::json::build_with_options(bytes, strict_json_opts())
            .map_err(|e| QueryError::Embed(alloc::format!("{e}")))?;
        let mut store = VmStore::new(bytes);
        let tid = store.attach_tape(&tape);
        Ok(self.eval_jq_handle(
            &compiled.program,
            VH::from_tree_node(tid, 0),
            &mut store,
            JqRunConfig::default(),
            None,
            None,
        ))
    }

    fn eval_jq_handle(
        &self,
        program: &JqProgram,
        in_h: VH,
        store: &mut VmStore<'_>,
        cfg: JqRunConfig,
        clock: Option<&dyn Clock>,
        cancel: Option<&dyn CancelToken>,
    ) -> JqQueryResult {
        let mut embed_hook = RegistryEmbedHook::from_engine(self).with_runtime(cfg, clock, cancel);
        let mut hooks = JqRuntimeHooks {
            vars: params_to_vars(Some(self), store),
            clock,
            cancel,
            embed_hook: Some(&mut embed_hook),
            json_parse: default_json_parse_hook(),
            ..JqRuntimeHooks::default()
        };
        outcome_to_result(
            eval_jq_program(program, in_h, store, cfg, &mut hooks),
            store,
            false,
            cfg,
            cancel,
        )
    }

    #[allow(clippy::type_complexity)]
    fn primary_source_cols(
        &self,
        msg: &'static str,
    ) -> Result<(&dyn TableSource, Vec<(String, LogicalType)>), QueryError> {
        let src = self
            .primary_source()
            .map(Arc::as_ref)
            .ok_or(QueryError::Engine(EngineError::InvalidPlan(msg)))?;
        let cols = src
            .table_schema()
            .columns
            .iter()
            .map(|c| (c.name.clone(), c.logical_type.clone()))
            .collect();
        Ok((src, cols))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_hybrid_tail_or_collect<'a>(
        &self,
        compiled: &'a CompiledJq,
        src: &dyn TableSource,
        src_cols: &[(String, LogicalType)],
        require_tail: bool,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<Option<(Vec<OwnedBatch>, Vec<String>, bool, Option<&'a JqProgram>)>, QueryError>
    {
        let Some(hybrid) = compiled
            .hybrid
            .as_ref()
            .filter(|h| !require_tail || h.residual_tail.is_some())
        else {
            return Ok(None);
        };
        let Some((plan, out_names, _, is_obj_out)) = hybrid.prefix.build_plan_arena(src_cols)
        else {
            return Ok(None);
        };
        Ok(self
            .run_hybrid_stage(
                src,
                &plan,
                &hybrid.prefix.non_null_guarded_cols,
                Sink::Collect,
                exec,
                cancel,
                |graph, guard, _| {
                    graph
                        .execute_dag(&[guard], exec, cancel, clock)
                        .map(|(b, _, _)| b)
                },
            )?
            .map(|cur| (cur, out_names, is_obj_out, hybrid.residual_tail.as_ref())))
    }

    /// Executes a compiled jq query over this engine's primary [`TableSource`], using a projected
    /// parallel [`PipelineGraph`] prefix when safe and falling back to the pure VM.
    pub fn query_jq_table(
        &self,
        compiled: &CompiledJq,
        cfg: JqRunConfig,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<JqQueryResult, QueryError> {
        let (src, src_cols) =
            self.primary_source_cols("query_jq_table requires a registered primary TableSource")?;
        let mut all_values = Vec::new();
        let ctx = |as_obj| JqBatchCtx {
            engine: Some(self),
            registry: self.embeds_ref(),
            cfg,
            clock: Some(clock),
            cancel: Some(cancel),
            embed_depth: 0,
            as_obj: Some(as_obj),
            emit_on_empty: false,
        };
        if let Some((cur, out_names, is_obj_out, tail)) =
            self.run_hybrid_tail_or_collect(compiled, src, &src_cols, false, exec, cancel, clock)?
        {
            if let Some(tail) = tail {
                let (exit_code, error) = run_session_over_batches(
                    tail,
                    &cur,
                    &out_names,
                    ctx(is_obj_out),
                    &mut all_values,
                )?;
                return Ok(JqQueryResult {
                    values: all_values,
                    exit_code,
                    used_hybrid_prefix: true,
                    error,
                });
            }
            for b in &cur {
                if cancel.is_cancelled() {
                    return Err(QueryError::Engine(EngineError::Cancelled));
                }
                for r in 0..b.len() {
                    let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    all_values.push(if is_obj_out {
                        ScalarValue::Struct(
                            b.columns
                                .iter()
                                .enumerate()
                                .filter(|(_, c)| !c.is_absent(phys))
                                .map(|(ci, c)| {
                                    (
                                        col_name(&out_names, ci).into_boxed_str(),
                                        c.slice_row_typed_scalar(phys),
                                    )
                                })
                                .collect(),
                        )
                    } else {
                        b.columns[0].slice_row_typed_scalar(phys)
                    });
                }
            }
            return Ok(JqQueryResult {
                exit_code: compute_exit_code(&all_values, cfg.exit_status),
                values: all_values,
                used_hybrid_prefix: true,
                error: None,
            });
        }
        let (batches, col_names) = scan_sorted_batches(src, src_cols, exec, cancel)?;
        if compiled
            .hybrid
            .as_ref()
            .is_some_and(|h| h.prefix.iterates_root)
        {
            let (mut store, root) = batches_to_root_array(&batches, &col_names);
            return Ok(self.eval_jq_handle(
                &compiled.program,
                root,
                &mut store,
                cfg,
                Some(clock),
                Some(cancel),
            ));
        }
        let (exit_code, error) = run_session_over_batches(
            &compiled.program,
            &batches,
            &col_names,
            ctx(true),
            &mut all_values,
        )?;
        Ok(JqQueryResult {
            values: all_values,
            exit_code,
            used_hybrid_prefix: false,
            error,
        })
    }

    /// Attempts to execute a compiled jq query over this engine's primary [`TableSource`] purely
    /// through the parallel streaming hybrid columnar-to-JSON pipeline (`OrderedStream`, O(1) RAM
    /// for fixed-schema sources, drift-safe for NDJSON/Variant).
    pub fn try_query_jq_table_hybrid_into_json(
        &self,
        compiled: &CompiledJq,
        cfg: JqRunConfig,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
        out: &mut dyn ByteWrite,
    ) -> Result<Option<JqStreamOutcome>, QueryError> {
        let (src, src_cols) = self.primary_source_cols(
            "try_query_jq_table_hybrid_into_json requires a registered primary TableSource",
        )?;
        let Some(hybrid) = compiled.hybrid.as_ref().filter(|h| {
            !h.prefix.iterates_root
                && h.residual_tail.is_none()
                && (h.prefix.has_project() || !src.may_drift_schema())
        }) else {
            return Ok(None);
        };
        let Some((plan, out_names, _, is_obj_out)) = hybrid.prefix.build_plan_arena(&src_cols)
        else {
            return Ok(None);
        };
        let non_null = &hybrid.prefix.non_null_guarded_cols;
        let prefixes = if is_obj_out {
            build_json_prefixes(&out_names)
        } else {
            Vec::new()
        };
        if hybrid_plan_has_drift_risk(src, &plan, non_null) {
            // Late drift must leave `out` untouched, so nothing streams: workers format in
            // parallel and the spans are written only after a drift-free run.
            let sink = Arc::new(JqJsonParallelSink {
                prefixes: prefixes.into(),
                is_obj_out,
                done: SyncLock::new(Vec::new()),
            });
            let ran = self.run_hybrid_stage(
                src,
                &plan,
                non_null,
                Sink::Custom(Arc::clone(&sink) as Arc<dyn PipelineSink>),
                exec,
                cancel,
                |graph, guard, _| {
                    graph.execute_dag_into_sink(&[guard], exec, cancel, clock, &mut NoBatches)
                },
            );
            match ran {
                Ok(Some(_)) => {}
                Ok(None) | Err(QueryError::Engine(EngineError::OutOfMemory)) => return Ok(None),
                Err(e) => return Err(e),
            }
            let workers = sink.done.with(core::mem::take);
            let mut spans: Vec<_> = workers
                .iter()
                .flat_map(|w| {
                    w.spans
                        .iter()
                        .map(|&(seq, s, e, t)| (seq, &w.bytes[s..e], t))
                })
                .collect();
            spans.sort_unstable_by_key(|s| s.0);
            let emitted = workers.iter().map(|w| w.rows).sum();
            let last_truthy = spans.last().map(|s| s.2);
            for (_, bytes, _) in &spans {
                if let Err(err) = out.write_all(bytes) {
                    return Ok(Some(JqStreamOutcome::from_write_err(
                        WriteError::Io(err),
                        emitted,
                        last_truthy,
                        true,
                    )));
                }
            }
            return Ok(Some(JqStreamOutcome::ok(
                emitted,
                last_truthy,
                cfg.exit_status,
                true,
            )));
        }
        let mut sink = JqJsonBatchSink {
            out,
            prefixes,
            is_obj_out,
            res: super::exec::resolve_budget(self).register_reservation(0),
            buf: Vec::new(),
            emitted: 0,
            last_truthy: None,
            broken_pipe: false,
        };
        let ran = self.run_hybrid_stage(
            src,
            &plan,
            non_null,
            Sink::Collect,
            exec,
            cancel,
            |graph, guard, _| match graph.execute_dag_into_sink(
                &[guard],
                exec,
                cancel,
                clock,
                &mut sink,
            ) {
                Ok(_) => Ok(false),
                Err(EngineError::Io(IoError::BrokenPipe)) if sink.broken_pipe => Ok(true),
                Err(e) => Err(e),
            },
        )?;
        let Some(hit_broken_pipe) = ran else {
            if sink.emitted > 0 {
                return Err(QueryError::Engine(EngineError::Overflow));
            }
            return Ok(None);
        };
        Ok(Some(if hit_broken_pipe {
            JqStreamOutcome::from_write_err(
                WriteError::Io(IoError::BrokenPipe),
                sink.emitted,
                sink.last_truthy,
                true,
            )
        } else {
            JqStreamOutcome::ok(sink.emitted, sink.last_truthy, cfg.exit_status, true)
        }))
    }

    /// Executes a compiled jq query over this engine's primary [`TableSource`] and streams
    /// compact newline-delimited JSON directly to `out` in bounded memory.
    pub fn query_jq_table_into_json(
        &self,
        compiled: &CompiledJq,
        cfg: JqRunConfig,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
        out: &mut dyn ByteWrite,
    ) -> Result<JqStreamOutcome, QueryError> {
        if let Some(o) =
            self.try_query_jq_table_hybrid_into_json(compiled, cfg, exec, cancel, clock, out)?
        {
            return Ok(o);
        }
        let (src, src_cols) = self.primary_source_cols(
            "query_jq_table_into_json requires a registered primary TableSource",
        )?;
        let iterates_root = compiled
            .hybrid
            .as_ref()
            .is_some_and(|h| h.prefix.iterates_root);
        if let Some(hybrid) = compiled
            .hybrid
            .as_ref()
            .filter(|h| !h.prefix.iterates_root && h.residual_tail.is_some())
            && let Some((plan, out_names, _, is_obj_out)) =
                hybrid.prefix.build_plan_arena(&src_cols)
        {
            let tail = hybrid.residual_tail.as_ref().unwrap();
            let drift_risk =
                hybrid_plan_has_drift_risk(src, &plan, &hybrid.prefix.non_null_guarded_cols);
            if !drift_risk {
                let mut vm_sink = JqVmBatchSink::new(
                    self, tail, &out_names, is_obj_out, cfg, exec, clock, cancel, out, true,
                );
                let ran = self.run_hybrid_stage(
                    src,
                    &plan,
                    &hybrid.prefix.non_null_guarded_cols,
                    Sink::Collect,
                    exec,
                    cancel,
                    |graph, guard, _| match graph.execute_dag_into_sink(
                        &[guard],
                        exec,
                        cancel,
                        clock,
                        &mut vm_sink,
                    ) {
                        Ok(_) => Ok(()),
                        Err(EngineError::Io(IoError::BrokenPipe) | EngineError::Cancelled)
                            if vm_sink.terminal.is_some() =>
                        {
                            Ok(())
                        }
                        Err(e) => Err(e),
                    },
                )?;
                if ran.is_some() {
                    return Ok(vm_sink.into_outcome());
                }
                if vm_sink.emitted > 0 {
                    return Err(QueryError::Engine(EngineError::Overflow));
                }
            } else {
                match self
                    .run_hybrid_tail_or_collect(compiled, src, &src_cols, true, exec, cancel, clock)
                {
                    Ok(Some((cur, names, is_obj, Some(tail)))) => {
                        let mut outcome = self.stream_program_over_batches_json(
                            tail, &cur, &names, is_obj, cfg, clock, cancel, out,
                        )?;
                        outcome.used_hybrid_prefix = true;
                        return Ok(outcome);
                    }
                    Ok(_) | Err(QueryError::Engine(EngineError::OutOfMemory)) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        if iterates_root {
            let (batches, col_names) = scan_sorted_batches(src, src_cols, exec, cancel)?;
            let (mut store, root) = batches_to_root_array(&batches, &col_names);
            let mut session = JqSession::new(&compiled.program);
            let mut hooks = JqRuntimeHooks {
                vars: params_to_vars(Some(self), &mut store),
                clock: Some(clock),
                cancel: Some(cancel),
                json_parse: default_json_parse_hook(),
                ..JqRuntimeHooks::default()
            };
            return Ok(self.eval_handle_json(
                &mut session,
                root,
                &mut store,
                cfg,
                &mut hooks,
                cancel,
                &mut Vec::with_capacity(256),
                out,
            ));
        }
        // Pure per-row jq: stream directly through `PipelineGraph`'s `OrderedStream` into
        // `JqVmBatchSink` (bounded memory, instant `BrokenPipe` early exit, parallel windows).
        let col_names: Vec<String> = src_cols.into_iter().map(|(n, _)| n).collect();
        let budget = super::exec::resolve_budget(self);
        let raw_src = src.open_source(
            None,
            &[],
            None,
            Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>),
            exec,
            cancel,
        )?;
        let mut graph = PipelineGraph::empty(EngineConfig {
            budget_pool: Some(budget),
            ..self.options_ref().engine.clone()
        });
        let sid =
            graph.add_source_stage(0, Vec::new(), PipelineStage::new().with_sink(Sink::Collect));
        let mut vm_sink = JqVmBatchSink::new(
            self,
            &compiled.program,
            &col_names,
            true,
            cfg,
            exec,
            clock,
            cancel,
            out,
            false,
        );
        match graph.with_output_stage(sid).execute_dag_into_sink(
            &[raw_src.as_ref()],
            exec,
            cancel,
            clock,
            &mut vm_sink,
        ) {
            Ok(_) => Ok(vm_sink.into_outcome()),
            Err(EngineError::Io(IoError::BrokenPipe) | EngineError::Cancelled)
                if vm_sink.terminal.is_some() =>
            {
                Ok(vm_sink.into_outcome())
            }
            Err(e) => Err(QueryError::Engine(e)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_handle_json(
        &self,
        session: &mut JqSession<'_>,
        input: VH,
        store: &mut VmStore<'_>,
        cfg: JqRunConfig,
        hooks: &mut JqRuntimeHooks<'_>,
        cancel: &dyn CancelToken,
        line_buf: &mut Vec<u8>,
        out: &mut dyn ByteWrite,
    ) -> JqStreamOutcome {
        let (_, str_lim, work_lim) = wire_limits(cfg);
        self.eval_jq_stream(session, input, store, cfg, hooks, 64, |vh, st| {
            line_buf.clear();
            write_handle_json_bytes_checked(vh, st, line_buf, str_lim, work_lim, Some(cancel))
                .map_err(|_| WriteError::OutOfMemory)?;
            line_buf.push(b'\n');
            out.write_all(line_buf)?;
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_stage<T>(
        &self,
        src: &dyn TableSource,
        plan: &PlanArena,
        non_null_guarded_cols: &[String],
        sink: Sink,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        run: impl FnOnce(PipelineGraph, &JqDriftGuardSource, &[LogicalType]) -> Result<T, EngineError>,
    ) -> Result<Option<T>, QueryError> {
        let (mut scan_proj, mut scan_types, mut non_null_cols, mut filter, mut project, mut out_ty) =
            (None, Vec::new(), Vec::new(), None, None, Vec::new());
        for node in plan.nodes() {
            match &node.op {
                PlanOp::Scan { projection, .. } => {
                    scan_proj = projection.clone();
                    scan_types = node.output_schema.clone();
                    non_null_cols = non_null_guarded_cols
                        .iter()
                        .filter_map(|name| node.output_names.iter().position(|n| n == name))
                        .collect();
                    out_ty = node.output_schema.clone();
                }
                PlanOp::Filter { predicate, .. } => {
                    filter = Some(*predicate);
                    out_ty = node.output_schema.clone();
                }
                PlanOp::Project { exprs, .. } => {
                    project = Some(exprs.clone());
                    out_ty = node.output_schema.clone();
                }
                _ => {}
            }
        }
        let mut exprs_owned = plan.exprs().clone();
        let allow_pushdown = !src.may_drift_schema() && non_null_cols.is_empty();
        let (pushed_preds, residual_filter) = match filter {
            Some(fid) => {
                split_jq_pushable_predicates(&mut exprs_owned, fid, &scan_types, allow_pushdown)
            }
            None => (Vec::new(), None),
        };
        let budget = super::exec::resolve_budget(self);
        let raw_src = src.open_source(
            scan_proj.as_deref(),
            &pushed_preds,
            None,
            Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>),
            exec,
            cancel,
        )?;
        let drift_detected = Arc::new(AtomicBool::new(false));
        let guard_src = JqDriftGuardSource {
            inner: raw_src,
            expected_types: scan_types.clone(),
            non_null_cols,
            drift_detected: Arc::clone(&drift_detected),
        };
        let exprs = Arc::new(exprs_owned);
        let mut stage = PipelineStage::new()
            .with_dialect(EvalDialect::Jq2vl)
            .with_sink(sink);
        if let Some(fid) = residual_filter {
            stage = stage.with_filter_arena(Arc::clone(&exprs), fid);
        }
        if let Some(pids) = project {
            stage = stage.with_project_arena(exprs, pids);
        }
        if !out_ty.is_empty() {
            stage = stage.with_output_schema(out_ty);
        }
        let mut graph = PipelineGraph::empty(EngineConfig {
            budget_pool: Some(budget),
            ..self.options_ref().engine.clone()
        });
        let sid = graph.add_source_stage(0, Vec::new(), stage);
        match run(graph.with_output_stage(sid), &guard_src, &scan_types) {
            Ok(v) => Ok(Some(v)),
            Err(
                EngineError::Overflow
                | EngineError::TypeMismatch(_)
                | EngineError::InvalidPlan("regex compile error"),
            ) => Ok(None),
            Err(EngineError::Cancelled)
                if drift_detected.load(Ordering::Acquire) && !cancel.is_cancelled() =>
            {
                Ok(None)
            }
            Err(e) => Err(QueryError::Engine(e)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stream_program_over_batches_json(
        &self,
        program: &JqProgram,
        batches: &[OwnedBatch],
        col_names: &[String],
        as_obj: bool,
        cfg: JqRunConfig,
        clock: &dyn Clock,
        cancel: &dyn CancelToken,
        out: &mut dyn ByteWrite,
    ) -> Result<JqStreamOutcome, QueryError> {
        let (mut line_buf, mut emitted, mut last_truthy) = (Vec::with_capacity(256), 0u64, None);
        let ctx = JqBatchCtx {
            engine: Some(self),
            registry: self.embeds_ref(),
            cfg,
            clock: Some(clock),
            cancel: Some(cancel),
            embed_depth: 0,
            as_obj: Some(as_obj),
            emit_on_empty: false,
        };
        if let Some(stop) = drive_batch_session(
            program,
            batches,
            col_names,
            ctx,
            |session, row_h, store, hooks| {
                let step = self.eval_handle_json(
                    session,
                    row_h,
                    store,
                    cfg,
                    hooks,
                    cancel,
                    &mut line_buf,
                    out,
                );
                emitted += step.emitted;
                if step.last_truthy.is_some() {
                    last_truthy = step.last_truthy;
                }
                (step.broken_pipe || step.halted || step.error.is_some()).then_some(
                    JqStreamOutcome {
                        emitted,
                        last_truthy,
                        used_hybrid_prefix: false,
                        ..step
                    },
                )
            },
        )? {
            return Ok(stop);
        }
        Ok(JqStreamOutcome::ok(
            emitted,
            last_truthy,
            cfg.exit_status,
            false,
        ))
    }
}

fn hybrid_plan_has_drift_risk(
    src: &dyn TableSource,
    plan: &PlanArena,
    non_null_guarded_cols: &[String],
) -> bool {
    if src.may_drift_schema() || !non_null_guarded_cols.is_empty() {
        return true;
    }
    let has_risky_col = plan.nodes().iter().any(|n| {
        matches!(n.op, PlanOp::Scan { .. })
            && n.output_schema
                .iter()
                .any(|t| matches!(t.unwrap_dict(), LogicalType::Variant | LogicalType::Float64))
    });
    if has_risky_col {
        return true;
    }
    plan.exprs().nodes().iter().any(|n| {
        matches!(
            n,
            ExprNode::Binary(
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod,
                _,
                _
            ) | ExprNode::Unary(UnaryOp::Neg, _)
                | ExprNode::Cast(_, _)
                | ExprNode::Call(_, _, _)
        )
    })
}

fn scan_sorted_batches(
    src: &dyn TableSource,
    src_cols: Vec<(String, LogicalType)>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(Vec<OwnedBatch>, Vec<String>), QueryError> {
    let mut batches = src.scan(None, &[], exec, cancel)?;
    batches.sort_by_key(|b| (b.batch_seq, b.batch_sub_seq));
    Ok((batches, src_cols.into_iter().map(|(n, _)| n).collect()))
}

fn batches_to_root_array(batches: &[OwnedBatch], col_names: &[String]) -> (VmStore<'static>, VH) {
    let mut store = VmStore::new(b"");
    let khs = intern_col_keys(col_names, col_names.len(), &mut store);
    let rows = batches
        .iter()
        .flat_map(|b| (0..b.len()).map(move |r| (b, r)))
        .map(|(b, r)| batch_row_handle(b, r, true, &khs, &mut store))
        .collect();
    let root = store.alloc_array(rows);
    (store, root)
}

struct JqDriftGuardSource {
    inner: Box<dyn DynMorselSource<'static>>,
    expected_types: Vec<LogicalType>,
    non_null_cols: Vec<usize>,
    drift_detected: Arc<AtomicBool>,
}

struct JqDriftGuardCursor<'a> {
    inner: Box<dyn DynMorselCursor<'static> + 'a>,
    expected_types: &'a [LogicalType],
    non_null_cols: &'a [usize],
    drift_detected: &'a AtomicBool,
}

#[inline]
fn col_has_imprecise_f64_int(col: &ColumnVector<'_>) -> bool {
    const EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
    const MIN_IMPRECISE_EXP: u64 = 1076u64 << 52;
    match &col.data {
        ColumnData::FlatF64(vals) => {
            vals.iter().fold(0u64, |hit, &f| {
                hit | u64::from((MIN_IMPRECISE_EXP..EXP_MASK).contains(&(f.to_bits() & EXP_MASK)))
            }) != 0
        }
        ColumnData::Constant {
            value: ScalarValue::Float64(f),
            ..
        } => (MIN_IMPRECISE_EXP..EXP_MASK).contains(&(f.to_bits() & EXP_MASK)),
        _ => false,
    }
}

impl DynMorselCursor<'static> for JqDriftGuardCursor<'_> {
    fn next_batch(
        &mut self,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        let drift_err =
            || SourceError::new("jq", SourceErrorKind::Cancelled, "jq schema drift detected");
        if self.drift_detected.load(Ordering::Relaxed) {
            return Err(drift_err());
        }
        if !self.inner.next_batch(out, cancel)? {
            return Ok(false);
        }
        let type_drifted = out.columns.len() != self.expected_types.len()
            || out.columns.iter().zip(self.expected_types).any(|(c, ty)| {
                c.logical_type.unwrap_dict() != ty.unwrap_dict() || col_has_imprecise_f64_int(c)
            });
        let null_viol = self.non_null_cols.iter().any(|&ci| {
            out.columns.get(ci).is_some_and(|col| {
                col.validity().is_some_and(|bm| bm.count_nulls() > 0)
                    || col.absent().is_some_and(|bm| bm.count_valid() > 0)
                    || matches!(
                        col.data,
                        ColumnData::Constant {
                            value: ScalarValue::Null,
                            ..
                        }
                    )
            })
        });
        if out.outlier_mask.is_some() || type_drifted || null_viol {
            self.drift_detected.store(true, Ordering::Release);
            return Err(drift_err());
        }
        Ok(true)
    }
}

impl DynMorselSource<'static> for JqDriftGuardSource {
    #[inline]
    fn schema(&self) -> &[LogicalType] {
        self.inner.schema()
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.inner.suggested_parallelism()
    }
    fn new_cursor<'a>(&'a self) -> Box<dyn DynMorselCursor<'static> + 'a>
    where
        'static: 'a,
    {
        Box::new(JqDriftGuardCursor {
            inner: self.inner.new_cursor(),
            expected_types: &self.expected_types,
            non_null_cols: &self.non_null_cols,
            drift_detected: &self.drift_detected,
        })
    }
}

#[inline]
fn col_row_is_truthy(col: &ColumnVector<'_>, phys: usize) -> bool {
    if !col.is_valid(phys) || col.is_absent(phys) {
        return false;
    }
    match &col.data {
        ColumnData::FlatBool(v) => v[phys] != 0,
        ColumnData::Constant { value, .. } => !matches!(
            value,
            ScalarValue::Null | ScalarValue::Absent | ScalarValue::Bool(false)
        ),
        ColumnData::Dictionary { keys, values } => col_row_is_truthy(values, keys.get(phys)),
        _ => col.logical_type != LogicalType::Null,
    }
}

const fn exit_code_from_last(last_truthy: Option<bool>, exit_status: bool) -> i32 {
    if !exit_status {
        return crate::ir::JqExitCode::Ok.code();
    }
    match last_truthy {
        None => crate::ir::JqExitCode::NoOutput.code(),
        Some(false) => crate::ir::JqExitCode::FalseOrNull.code(),
        Some(true) => crate::ir::JqExitCode::Ok.code(),
    }
}

fn compute_exit_code(values: &[ScalarValue], exit_status: bool) -> i32 {
    let last = values
        .last()
        .map(|v| !matches!(v, ScalarValue::Null | ScalarValue::Bool(false)));
    exit_code_from_last(last, exit_status)
}

fn outcome_to_result(
    out: JqRunOutcome,
    store: &VmStore<'_>,
    used_hybrid: bool,
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
) -> JqQueryResult {
    let (byte_lim, _, work_lim) = wire_limits(cfg);
    let (mut values, mut error, mut exit_code) = (
        Vec::with_capacity(out.outputs.len()),
        out.error,
        out.exit_code,
    );
    for h in out.outputs {
        match handle_to_scalar_checked(h, store, byte_lim, work_lim, cancel) {
            Ok(v) => values.push(v),
            Err(msg) => {
                if error.is_none() {
                    let e = wire_limit_err(msg, cancel);
                    (exit_code, error) = (e.exit_code, Some(e));
                }
                break;
            }
        }
    }
    JqQueryResult {
        values,
        exit_code,
        used_hybrid_prefix: used_hybrid,
        error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::stdlib::scalars_to_column;

    #[test]
    fn write_scalar_jq_handles_nested_variant_without_recursion() {
        let nested = ScalarValue::Struct(vec![
            ("a".into(), ScalarValue::Int64(1)),
            (
                "n".into(),
                ScalarValue::Struct(vec![("k".into(), ScalarValue::Int64(42))]),
            ),
            (
                "arr".into(),
                ScalarValue::List(vec![
                    ScalarValue::Int64(1),
                    ScalarValue::Utf8("two".into()),
                    ScalarValue::Struct(vec![("x".into(), ScalarValue::Bool(true))]),
                ]),
            ),
        ]);
        let col = scalars_to_column(LogicalType::Variant, &[nested]).unwrap();
        let variant_sc = col.slice_row_typed_scalar(0);
        assert!(matches!(variant_sc, ScalarValue::Variant(_)));
        let mut out = Vec::new();
        let mut sink = JsonSink::compact_direct(&mut out);
        let _ = crate::model::write::write_scalar_json(&variant_sc, 0, &mut sink);
        let _ = sink.flush_buf();
        let text = core::str::from_utf8(&out).unwrap();
        assert!(text.contains("\"a\":1"), "{text}");
        assert!(text.contains("\"n\":{\"k\":42}"), "{text}");
        assert!(text.contains("\"arr\":[1,\"two\",{\"x\":true}]"), "{text}");
    }

    #[test]
    fn filter_only_hybrid_pushes_predicates_and_streams_broken_pipe() {
        use crate::host::{InlineExecutor, NeverCancel, NoopClock};
        use crate::lang::sql::TableSchema;
        use crate::ops::query::BatchTableSource;
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct SpySource {
            inner: BatchTableSource,
            pushed_count: Arc<AtomicUsize>,
            batches_emitted: Arc<AtomicUsize>,
        }
        struct SpyCursor<'a> {
            inner: Box<dyn DynMorselCursor<'static> + 'a>,
            emitted: Arc<AtomicUsize>,
        }
        impl DynMorselCursor<'static> for SpyCursor<'_> {
            fn next_batch(
                &mut self,
                out: &mut VectorBatch<'static>,
                cancel: &dyn CancelToken,
            ) -> Result<bool, SourceError> {
                let ok = self.inner.next_batch(out, cancel)?;
                if ok {
                    self.emitted.fetch_add(1, Ordering::Relaxed);
                }
                Ok(ok)
            }
        }
        struct SpyMorsel {
            inner: Box<dyn DynMorselSource<'static>>,
            emitted: Arc<AtomicUsize>,
        }
        impl DynMorselSource<'static> for SpyMorsel {
            fn schema(&self) -> &[LogicalType] {
                self.inner.schema()
            }
            fn suggested_parallelism(&self) -> usize {
                1
            }
            fn new_cursor<'a>(&'a self) -> Box<dyn DynMorselCursor<'static> + 'a>
            where
                'static: 'a,
            {
                Box::new(SpyCursor {
                    inner: self.inner.new_cursor(),
                    emitted: Arc::clone(&self.emitted),
                })
            }
        }
        impl TableSource for SpySource {
            fn table_schema(&self) -> TableSchema {
                self.inner.table_schema()
            }
            fn open_source(
                &self,
                projection: Option<&[usize]>,
                predicates: &[ScanPredicate],
                dynamic_filter: Option<Arc<crate::model::columnar::DynamicFilterSlot>>,
                budget: Option<Arc<dyn BudgetAccount>>,
                exec: &dyn Executor,
                cancel: &dyn CancelToken,
            ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
                self.pushed_count.store(predicates.len(), Ordering::Relaxed);
                Ok(Box::new(SpyMorsel {
                    inner: self.inner.open_source(
                        projection,
                        predicates,
                        dynamic_filter,
                        budget,
                        exec,
                        cancel,
                    )?,
                    emitted: Arc::clone(&self.batches_emitted),
                }))
            }
        }
        struct PipeCapWriter {
            buf: Vec<u8>,
            cap: usize,
        }
        impl ByteWrite for PipeCapWriter {
            fn write(&mut self, data: &[u8]) -> Result<usize, IoError> {
                if self.buf.len() >= self.cap {
                    return Err(IoError::BrokenPipe);
                }
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> Result<(), IoError> {
                Ok(())
            }
        }

        let schema =
            TableSchema::from_pairs([("id", LogicalType::Int64), ("val", LogicalType::Int64)]);
        let batches: Vec<OwnedBatch> = (0..10i64)
            .map(|bi| {
                let ids: Vec<i64> = (0..32).map(|r| bi * 32 + r).collect();
                let vals: Vec<i64> = ids.iter().map(|&x| x * 10).collect();
                VectorBatch::dense(
                    vec![
                        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vals)),
                    ],
                    32,
                    bi as u64,
                )
            })
            .collect();
        let pushed = Arc::new(AtomicUsize::new(0));
        let emitted = Arc::new(AtomicUsize::new(0));
        let spy = Arc::new(SpySource {
            inner: BatchTableSource::new(schema, batches),
            pushed_count: Arc::clone(&pushed),
            batches_emitted: Arc::clone(&emitted),
        });
        let eng = QueryEngine::new().with_primary(spy);

        // Filter-only `select(.val > 100)` runs vectorized AND pushes predicate to scan!
        let c = eng.compile_jq("select(.val > 100)").unwrap();
        let mut out = PipeCapWriter {
            buf: Vec::new(),
            cap: 1 << 20,
        };
        let oc = eng
            .try_query_jq_table_hybrid_into_json(
                &c,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut out,
            )
            .unwrap()
            .expect("filter-only select must run vectorized on fixed-schema source");
        assert!(oc.used_hybrid_prefix);
        assert!(
            pushed.load(Ordering::Relaxed) >= 1,
            "expected pushed Jq2vl predicate"
        );
        assert_eq!(oc.emitted, 320 - 11);

        // BrokenPipe stops early without scanning all 10 batches!
        emitted.store(0, Ordering::Relaxed);
        let mut head = PipeCapWriter {
            buf: Vec::new(),
            cap: 10,
        };
        let bp_oc = eng
            .query_jq_table_into_json(
                &c,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut head,
            )
            .unwrap();
        assert!(bp_oc.broken_pipe && bp_oc.halted && bp_oc.exit_code == 0);
        assert!(
            emitted.load(Ordering::Relaxed) < 10,
            "expected early exit on BrokenPipe, scanned {} batches",
            emitted.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn hybrid_jq_late_f64_imprecise_overflow_and_drift_buf_oom_never_corrupt_output() {
        use crate::host::{InlineExecutor, NeverCancel, NoopClock};
        use crate::lang::sql::TableSchema;
        use crate::ops::query::{BatchTableSource, QueryOptions};

        // 1. Fixed-schema multi-batch Float64 source where batch 0 is normal and batch 1 has
        //    an imprecise integer float (`1e18`): must NOT emit partial output or return Overflow.
        let f_schema = TableSchema::from_pairs([("x", LogicalType::Float64)]);
        let f_batches = vec![
            VectorBatch::dense(
                vec![ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(vec![1.5, 2.5]),
                )],
                2,
                0,
            ),
            VectorBatch::dense(
                vec![ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(vec![1e18]),
                )],
                1,
                1,
            ),
        ];
        let f_eng =
            QueryEngine::new().with_primary(Arc::new(BatchTableSource::new(f_schema, f_batches)));
        let c_f = f_eng.compile_jq(".x").unwrap();
        let mut f_out = Vec::new();
        let f_oc = f_eng
            .query_jq_table_into_json(
                &c_f,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut f_out,
            )
            .unwrap();
        assert_eq!(f_oc.emitted, 3);
        let f_lines: Vec<&str> = core::str::from_utf8(&f_out).unwrap().lines().collect();
        assert_eq!(
            f_lines.len(),
            3,
            "must emit exactly 3 lines without partial duplicates: {f_lines:?}"
        );
        assert_eq!(f_lines[0], "1.5");
        assert_eq!(f_lines[1], "2.5");

        // 2. Fixed-schema multi-batch Int64 source where batch 1 triggers arithmetic Overflow
        //    (`i64::MAX + 1`): must fall back cleanly with zero partial bytes written to `out`.
        let i_schema = TableSchema::from_pairs([("a", LogicalType::Int64)]);
        let i_batches = vec![
            VectorBatch::dense(
                vec![ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![10, 20]),
                )],
                2,
                0,
            ),
            VectorBatch::dense(
                vec![ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![i64::MAX]),
                )],
                1,
                1,
            ),
        ];
        let i_eng =
            QueryEngine::new().with_primary(Arc::new(BatchTableSource::new(i_schema, i_batches)));
        let c_add = i_eng.compile_jq(".a + 1").unwrap();
        let mut i_out = Vec::new();
        let i_oc = i_eng
            .query_jq_table_into_json(
                &c_add,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut i_out,
            )
            .unwrap();
        assert_eq!(i_oc.emitted, 3);
        let i_lines: Vec<&str> = core::str::from_utf8(&i_out).unwrap().lines().collect();
        assert_eq!(i_lines.len(), 3, "got {i_lines:?}");
        assert_eq!(i_lines[0], "11");
        assert_eq!(i_lines[1], "21");

        // 3. Tiny `BudgetPool` causing `drift_buf` OOM must fall back cleanly to streaming VM.
        struct DriftingSrc(BatchTableSource);
        impl TableSource for DriftingSrc {
            fn table_schema(&self) -> TableSchema {
                self.0.table_schema()
            }
            fn may_drift_schema(&self) -> bool {
                true
            }
            fn open_source(
                &self,
                projection: Option<&[usize]>,
                predicates: &[ScanPredicate],
                dynamic_filter: Option<Arc<crate::model::columnar::DynamicFilterSlot>>,
                budget: Option<Arc<dyn BudgetAccount>>,
                exec: &dyn Executor,
                cancel: &dyn CancelToken,
            ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
                self.0
                    .open_source(projection, predicates, dynamic_filter, budget, exec, cancel)
            }
        }
        let d_schema = TableSchema::from_pairs([("s", LogicalType::Utf8)]);
        let rows: Vec<Vec<ScalarValue>> = (0..32)
            .map(|i| {
                vec![ScalarValue::Utf8(alloc::format!(
                    "payload_value_{i:04}_padding"
                ))]
            })
            .collect();
        let mut opts = QueryOptions::default();
        opts.engine.memory_limit = 64; // smaller than serialized drift_buf!
        let d_eng = QueryEngine::new()
            .with_options(opts)
            .with_primary(Arc::new(DriftingSrc(
                BatchTableSource::from_rows(d_schema, &rows).unwrap(),
            )));
        let c_s = d_eng.compile_jq(".s").unwrap();
        let mut d_out = Vec::new();
        let d_oc = d_eng
            .query_jq_table_into_json(
                &c_s,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut d_out,
            )
            .unwrap();
        assert_eq!(d_oc.emitted, 32);
        assert_eq!(core::str::from_utf8(&d_out).unwrap().lines().count(), 32);
    }

    #[test]
    fn jq_vm_parallel_window_active_one_fallback_preserves_all_batches_in_order() {
        use crate::host::{Executor, NeverCancel, NoopClock};

        /// Advertises `parallelism() == 4` so `JqVmBatchSink` accumulates parallel windows,
        /// while `run_parallel` falls back to `active == 1` (permitted by `Executor` on
        /// nested/contended pool execution).
        struct FallbackActiveOneExec;
        impl Executor for FallbackActiveOneExec {
            fn parallelism(&self) -> usize {
                4
            }
            fn run_parallel(&self, _workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
                task(0, 1);
            }
        }

        let eng = QueryEngine::new();
        let mut program = eng.compile_jq(".id * 10 + 1").unwrap().program;
        // `compile_jq` interns 4 built-in globals (`ENV`, `DOCINDEX`, `FILEINDEX`, `FILENAME`);
        // this pure expression never executes `Op::LoadGlobal`, so clearing `globals` enables
        // `JqVmBatchSink`'s parallel window path for testing `flush_parallel_window`.
        program.globals.clear();
        let col_names = vec![String::from("id")];
        let mut out = Vec::new();
        let mut sink = JqVmBatchSink::new(
            &eng,
            &program,
            &col_names,
            true,
            JqRunConfig::default(),
            &FallbackActiveOneExec,
            &NoopClock,
            &NeverCancel,
            &mut out,
            false,
        );
        assert!(
            sink.parallel_window_cap >= 2,
            "test must exercise flush_parallel_window"
        );

        // Batch 0 flushes serially; batches 1..=7 exercise both a full parallel window
        // flush (4 batches) and a partial trailing window flush on `finish()` (3 batches).
        for bi in 0..8i64 {
            let batch = VectorBatch::dense(
                vec![ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![bi * 2, bi * 2 + 1]),
                )],
                2,
                bi as u64,
            );
            sink.push_batch(batch).unwrap();
        }
        sink.finish().unwrap();
        let oc = sink.into_outcome();

        assert_eq!(oc.emitted, 16);
        let lines: Vec<&str> = core::str::from_utf8(&out).unwrap().lines().collect();
        let expected: Vec<String> = (0..16i64)
            .map(|i| alloc::format!("{}", i * 10 + 1))
            .collect();
        assert_eq!(lines, expected);
    }

    #[test]
    fn hybrid_parallel_json_sink_active_lt_workers_preserves_order_and_absent() {
        use crate::host::{Executor, NeverCancel, NoopClock};
        use crate::lang::sql::TableSchema;
        use crate::ops::query::BatchTableSource;

        struct ActiveOneExec;
        impl Executor for ActiveOneExec {
            fn parallelism(&self) -> usize {
                4
            }
            fn run_parallel(&self, _workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
                task(0, 1);
            }
        }
        struct DriftWrap(BatchTableSource);
        impl TableSource for DriftWrap {
            fn table_schema(&self) -> TableSchema {
                self.0.table_schema()
            }
            fn may_drift_schema(&self) -> bool {
                true
            }
            fn open_source(
                &self,
                projection: Option<&[usize]>,
                predicates: &[ScanPredicate],
                dynamic_filter: Option<Arc<crate::model::columnar::DynamicFilterSlot>>,
                budget: Option<Arc<dyn BudgetAccount>>,
                exec: &dyn Executor,
                cancel: &dyn CancelToken,
            ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
                self.0
                    .open_source(projection, predicates, dynamic_filter, budget, exec, cancel)
            }
        }

        let schema =
            TableSchema::from_pairs([("id", LogicalType::Int64), ("opt", LogicalType::Int64)]);
        let mut batches = Vec::new();
        for seq in [2u64, 0, 1] {
            let mut opt = ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![seq as i64 * 10, seq as i64 * 10 + 1]),
            );
            // Row 1 has `opt` absent.
            opt.set_absent(1);
            batches.push(VectorBatch::dense(
                vec![
                    ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(vec![seq as i64 * 2, seq as i64 * 2 + 1]),
                    ),
                    opt,
                ],
                2,
                seq,
            ));
        }
        let eng = QueryEngine::new()
            .with_primary(Arc::new(DriftWrap(BatchTableSource::new(schema, batches))));
        let compiled = eng.compile_jq("{id: .id, opt: .opt}").unwrap();
        let mut out = Vec::new();
        let oc = eng
            .try_query_jq_table_hybrid_into_json(
                &compiled,
                JqRunConfig::default(),
                &ActiveOneExec,
                &NeverCancel,
                &NoopClock,
                &mut out,
            )
            .unwrap()
            .expect("hybrid path should run");
        assert!(oc.used_hybrid_prefix);
        assert_eq!(oc.emitted, 6);
        let lines: Vec<&str> = core::str::from_utf8(&out).unwrap().lines().collect();
        assert_eq!(
            lines,
            vec![
                r#"{"id":0,"opt":0}"#,
                r#"{"id":1}"#,
                r#"{"id":2,"opt":10}"#,
                r#"{"id":3}"#,
                r#"{"id":4,"opt":20}"#,
                r#"{"id":5}"#,
            ]
        );
    }
}
