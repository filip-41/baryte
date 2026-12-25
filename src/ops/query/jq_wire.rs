//! jq execution, 3-step hybrid prefix-split dispatch, and 3-mode `~lang{...}` / `~lang#{...}#`
//! embed bridge inside [`super::QueryEngine`].

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
use core::any::Any;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::engine::stdlib::scalars_to_column;
use crate::engine::vm::{
    JqEmbedHook, JqEvalError, JqEvalErrorKind, JqRunConfig, JqRuntimeHooks, JqSession,
    JsonParseHook, ValueHandle as VH, ValueTag as VT, VmStore, eval_jq_program,
    handle_to_scalar_checked, write_handle_json_checked,
};
use crate::engine::vm::{JqRunOutcome, YieldStop, is_truthy, write_handle_json_bytes_checked};
use crate::engine::{
    BatchSink, DynMorselCursor, DynMorselSource, EngineConfig, EngineError, MemoryReservation,
    PipelineGraph, PipelineSink, PipelineStage, Sink, SinkContext, StageArtifact, WorkerSink,
};
use crate::host::{
    ByteWrite, CancelToken, Clock, Executor, InlineExecutor, IoError, NeverCancel, NoopClock,
    SyncLock,
};
use crate::ir::{EmbedMode, JqEmbedSpec, JqProgram};
use crate::ir::{EvalDialect, PlanArena, PlanOp};
use crate::lang::is_format_tag;
use crate::model::columnar::{
    BatchSeq, BudgetAccount, BufferBacking, ColumnData, ColumnVector, StringView, VectorBatch,
};
use crate::model::columnar::{LogicalType, OwnedBatch, ScalarValue};
use crate::model::write::{
    JsonSink, WriteError, write_col_row_json, write_f64_json_bytes as write_f64_jq,
    write_i64_bytes as write_i64_fast, write_json_escaped_str, write_u64_bytes as write_u64_fast,
};
use crate::model::{SourceError, SourceErrorKind};

use super::{BatchTableSource, EmbedProvider, EmbedRegistry, QueryEngine, QueryError, make_batch};

use crate::lang::jq::{CompiledJq, JqCompileOptions, compile_jq_with_options};

use super::MAX_EMBED_DEPTH;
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
        alloc::format!("line {line}, column {col}: {:?}", e.kind)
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
const fn wire_limits(cfg: JqRunConfig) -> (usize, usize, usize) {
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

fn push_checked_str(dst: &mut String, part: &str, limit: usize) -> Result<(), String> {
    if dst.len().saturating_add(part.len()) > limit {
        return Err(String::from("embed text exceeds memory limit"));
    }
    dst.push_str(part);
    Ok(())
}

fn compile_jq_vars(body: &str, vars: &[&str]) -> Result<CompiledJq, String> {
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

/// Checks whether `lang` (stripping optional `:mode` suffix) is a data format tag rather than an
/// embedded query language.
pub fn validate_embed_tag(raw_lang: &str) -> Result<(String, Option<EmbedMode>), QueryError> {
    let (base, mode) = match raw_lang.split_once(':') {
        Some((l, m)) => {
            let pm = match m.to_ascii_lowercase().as_str() {
                "scalar" => EmbedMode::Scalar,
                "table" => EmbedMode::Table,
                "text" => EmbedMode::Text,
                other => {
                    return Err(QueryError::Embed(alloc::format!(
                        "unknown embed mode ':{other}'; expected :scalar, :table, or :text"
                    )));
                }
            };
            (l.to_ascii_lowercase(), Some(pm))
        }
        None => (raw_lang.to_ascii_lowercase(), None),
    };
    if is_format_tag(&base) {
        return Err(QueryError::Embed(alloc::format!(
            "~{base}{{...}} is a data format, not a query language; supported embedded query languages are ~sq, ~jq, ~sql, ~jsonpath, ~xpath, ~css, ~peg"
        )));
    }
    Ok((base, mode))
}

fn col_name(names: &[String], ci: usize) -> String {
    names
        .get(ci)
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| alloc::format!("col_{ci}"))
}

fn intern_col_keys(names: &[String], count: usize, store: &mut VmStore<'_>) -> Vec<VH> {
    (0..count)
        .map(|ci| store.alloc_owned_str(col_name(names, ci).as_bytes()))
        .collect()
}

pub(super) fn scalars_to_variant_batches(
    results: &[ScalarValue],
) -> Result<Vec<OwnedBatch>, QueryError> {
    Ok(if results.is_empty() {
        Vec::new()
    } else {
        vec![make_batch(
            vec![scalars_to_column(LogicalType::Variant, results)?],
            results.len(),
        )]
    })
}

fn params_to_vars(engine: Option<&QueryEngine>, store: &mut VmStore<'_>) -> BTreeMap<String, VH> {
    engine
        .map(|e| {
            e.params
                .iter()
                .map(|(k, v)| (k.clone(), store.from_scalar(v)))
                .collect()
        })
        .unwrap_or_default()
}

fn batch_row_handle(
    batch: &OwnedBatch,
    r: usize,
    as_obj: bool,
    col_keys: &[VH],
    store: &mut VmStore<'static>,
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

#[allow(clippy::too_many_arguments)]
fn drive_batch_session<T>(
    program: &JqProgram,
    batches: &[OwnedBatch],
    col_names: &[String],
    as_obj: Option<bool>,
    engine: Option<&QueryEngine>,
    registry: &EmbedRegistry,
    cfg: JqRunConfig,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
    embed_depth: usize,
    emit_on_empty: bool,
    mut on_row: impl FnMut(
        &mut JqSession<'_>,
        VH,
        &mut VmStore<'static>,
        &mut JqRuntimeHooks<'_>,
    ) -> Option<T>,
) -> Result<Option<T>, QueryError> {
    let mut store = VmStore::new(b"");
    let vars = params_to_vars(engine, &mut store);
    let mut embed_hook = engine
        .map_or_else(
            || RegistryEmbedHook::new(registry),
            RegistryEmbedHook::from_engine,
        )
        .with_runtime(cfg, clock, cancel)
        .with_embed_depth(embed_depth);
    let mut session = JqSession::new(program);
    let mut hooks = JqRuntimeHooks {
        vars,
        clock,
        cancel,
        embed_hook: Some(&mut embed_hook),
        json_parse: default_json_parse_hook(),
        ..JqRuntimeHooks::default()
    };
    if batches.is_empty() {
        return Ok(emit_on_empty
            .then(|| on_row(&mut session, VH::NULL, &mut store, &mut hooks))
            .flatten());
    }
    let (mut col_keys, mut last_compactions) = (Vec::<VH>::new(), store.compactions_run);
    for batch in batches {
        let row_as_obj = as_obj.unwrap_or(batch.columns.len() > 1);
        for r in 0..batch.len() {
            if cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(QueryError::Engine(crate::engine::EngineError::Cancelled));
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

#[allow(clippy::too_many_arguments)]
fn run_session_over_batches(
    program: &JqProgram,
    batches: &[OwnedBatch],
    col_names: &[String],
    as_obj: Option<bool>,
    engine: Option<&QueryEngine>,
    registry: &EmbedRegistry,
    cfg: JqRunConfig,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
    embed_depth: usize,
    emit_on_empty: bool,
    out_values: &mut Vec<ScalarValue>,
) -> Result<(i32, Option<JqEvalError>), QueryError> {
    let (byte_lim, _, work_lim) = wire_limits(cfg);
    if let Some(done) = drive_batch_session(
        program,
        batches,
        col_names,
        as_obj,
        engine,
        registry,
        cfg,
        clock,
        cancel,
        embed_depth,
        emit_on_empty,
        |session, row_h, store, hooks| {
            let out = session.eval_row(row_h, store, cfg, hooks);
            for h in out.outputs {
                match handle_to_scalar_checked(h, store, byte_lim, work_lim, cancel) {
                    Ok(v) => out_values.push(v),
                    Err(msg) => {
                        let err = wire_limit_err(msg, cancel);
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
    Ok((compute_exit_code(out_values, cfg.exit_status), None))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_jq_program_on_batches(
    program: &JqProgram,
    in_names: &[String],
    input: &[OwnedBatch],
    engine: Option<&QueryEngine>,
    registry: &EmbedRegistry,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
    emit_on_empty: bool,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    eval_jq_program_on_batches_at_depth(
        program,
        in_names,
        input,
        engine,
        registry,
        clock,
        cancel,
        0,
        emit_on_empty,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_jq_program_on_batches_at_depth(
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
    let (_, err) = run_session_over_batches(
        program,
        input,
        in_names,
        None,
        engine,
        registry,
        JqRunConfig::default(),
        clock,
        cancel,
        embed_depth,
        emit_on_empty,
        &mut results,
    )?;
    if let Some(e) = err {
        return Err(QueryError::Embed(e.message));
    }
    Ok((
        vec![String::from("value")],
        scalars_to_variant_batches(&results)?,
    ))
}

pub(super) struct JqEmbedProvider;

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_jq_embed_batches_at_depth(
    body: &str,
    in_names: &[String],
    input: &[OwnedBatch],
    engine: Option<&QueryEngine>,
    registry: &EmbedRegistry,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
    embed_depth: usize,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    let vars: Vec<&str> = engine
        .map(|e| e.params.keys().map(String::as_str).collect())
        .unwrap_or_default();
    let compiled = compile_jq_vars(body, &vars).map_err(QueryError::Embed)?;
    eval_jq_program_on_batches_at_depth(
        &compiled.program,
        in_names,
        input,
        engine,
        registry,
        clock,
        cancel,
        embed_depth,
        true,
    )
}

impl EmbedProvider for JqEmbedProvider {
    fn eval_embed(
        &self,
        _: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        eval_jq_embed_batches_at_depth(
            body,
            &[],
            input,
            None,
            &EmbedRegistry::with_builtins(),
            None,
            None,
            1,
        )
    }
}

pub(super) struct SqlEmbedProvider;
impl EmbedProvider for SqlEmbedProvider {
    fn eval_embed(
        &self,
        _: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        let mut eng = QueryEngine::new();
        if let Some(first) = input.first() {
            let schema = crate::lang::sql::TableSchema {
                columns: first
                    .columns
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        crate::lang::sql::ColumnDef::new(
                            alloc::format!("col_{i}"),
                            c.logical_type.clone(),
                        )
                    })
                    .collect(),
            };
            eng = eng.with_primary(Arc::new(BatchTableSource::new(schema, input.to_vec())));
        }
        let res = eng.query_sql_serial(body)?;
        Ok((res.column_names, res.batches))
    }
}

pub(super) struct PegEmbedProvider;
impl EmbedProvider for PegEmbedProvider {
    fn eval_embed(
        &self,
        _: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        let prog = crate::lang::peg::compile(body)
            .map_err(|e| QueryError::Embed(alloc::format!("{e}")))?;
        let eng = crate::engine::auto::PegEngine::new(prog)
            .map_err(|e| QueryError::Embed(alloc::format!("{e}")))?;
        let (mut results, lim, mut sc) = (
            Vec::new(),
            crate::engine::auto::PegLimits::default(),
            crate::engine::auto::PegScratch::new(),
        );
        let mut eval_str = |s: &str, out: &mut Vec<ScalarValue>| -> Result<(), QueryError> {
            match eng.parse_to_tape(s.as_bytes(), true, &lim, &mut sc) {
                Ok(tr) if !tr.tape.nodes().is_empty() => out.push(tr.tape.to_scalar(0)),
                Ok(tr) => out.push(ScalarValue::Utf8(String::from(&s[..tr.end_pos]))),
                Err(crate::engine::auto::PegError::NoMatch(_)) => {}
                Err(e) => return Err(QueryError::Embed(alloc::format!("{e}"))),
            }
            Ok(())
        };
        if input.is_empty() {
            eval_str("", &mut results)?;
        } else {
            for b in input.iter().filter(|b| !b.columns.is_empty()) {
                for r in 0..b.len() {
                    let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    if let ScalarValue::Utf8(s) = b.columns[0].slice_row_typed_scalar(phys) {
                        eval_str(&s, &mut results)?;
                    }
                }
            }
        }
        Ok((
            vec![String::from("match")],
            scalars_to_variant_batches(&results)?,
        ))
    }
}

/// Bridges `JqEmbedHook` inside `engine::vm` to [`EmbedRegistry`] with 3-mode materialization.
pub struct RegistryEmbedHook<'a> {
    registry: &'a EmbedRegistry,
    engine: Option<&'a QueryEngine>,
    embed_depth: usize,
    cfg: JqRunConfig,
    clock: Option<&'a dyn Clock>,
    cancel: Option<&'a dyn CancelToken>,
}

const DEFAULT_WIRE_CFG: JqRunConfig = JqRunConfig {
    max_steps: crate::engine::vm::DEFAULT_MAX_STEPS,
    max_mem_bytes: 64 * 1024 * 1024,
    max_stack_depth: 4096,
    max_fork_depth: 8192,
    max_call_depth: 1024,
    exit_status: false,
};

impl<'a> RegistryEmbedHook<'a> {
    const fn init(registry: &'a EmbedRegistry, engine: Option<&'a QueryEngine>) -> Self {
        Self {
            registry,
            engine,
            embed_depth: 0,
            cfg: DEFAULT_WIRE_CFG,
            clock: None,
            cancel: None,
        }
    }
    /// Creates a new [`RegistryEmbedHook`] backed by `registry`.
    #[must_use]
    pub const fn new(registry: &'a EmbedRegistry) -> Self {
        Self::init(registry, None)
    }
    pub(super) const fn from_engine(engine: &'a QueryEngine) -> Self {
        Self::init(&engine.embeds, Some(engine))
    }
    pub(super) const fn with_runtime(
        mut self,
        cfg: JqRunConfig,
        clock: Option<&'a dyn Clock>,
        cancel: Option<&'a dyn CancelToken>,
    ) -> Self {
        (self.cfg, self.clock, self.cancel) = (cfg, clock, cancel);
        self
    }
    pub(super) const fn with_embed_depth(mut self, embed_depth: usize) -> Self {
        self.embed_depth = embed_depth;
        self
    }
}

fn handle_as_embed_text(
    h: VH,
    store: &mut VmStore<'_>,
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
) -> Result<String, String> {
    let (hu, (_, str_lim, work_lim)) = (store.unbox_tree_scalar(h), wire_limits(cfg));
    if matches!(hu.tag(), VT::StrInline | VT::StrSpan) {
        let bytes = store.str_bytes(&hu);
        if bytes.len() > str_lim {
            return Err(String::from("embed text exceeds memory limit"));
        }
        Ok(String::from_utf8_lossy(bytes).into_owned())
    } else {
        let mut out = String::new();
        write_handle_json_checked(hu, store, &mut out, str_lim, work_lim, cancel)?;
        Ok(out)
    }
}

pub(super) fn project_embed_handles(
    mode: EmbedMode,
    outs: Vec<VH>,
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
    store: &mut VmStore<'_>,
) -> Result<Vec<VH>, String> {
    Ok(match mode {
        EmbedMode::Scalar => outs,
        EmbedMode::Table => vec![store.alloc_array(outs)],
        EmbedMode::Text => {
            let (_, str_lim, _) = wire_limits(cfg);
            let mut joined = String::new();
            for (i, h) in outs.into_iter().enumerate() {
                if i > 0 {
                    joined.push('\n');
                }
                push_checked_str(
                    &mut joined,
                    &handle_as_embed_text(h, store, cfg, cancel)?,
                    str_lim,
                )?;
            }
            vec![store.alloc_owned_str(joined.as_bytes())]
        }
    })
}

impl JqEmbedHook for RegistryEmbedHook<'_> {
    fn eval_embed(
        &mut self,
        spec: &JqEmbedSpec,
        input: VH,
        arg2: Option<VH>,
        store: &mut VmStore<'_>,
    ) -> Result<Vec<VH>, String> {
        if self.embed_depth >= MAX_EMBED_DEPTH {
            return Err(String::from("embedded query nesting depth limit exceeded"));
        }
        if self.cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(String::from("cancelled"));
        }
        let (lang, _) = validate_embed_tag(&spec.lang).map_err(|e| alloc::format!("{e}"))?;
        let (byte_lim, _, work_lim) = wire_limits(self.cfg);
        let mut params = self.engine.map(|e| e.params.clone()).unwrap_or_default();
        if let Some(bh) = arg2 {
            match handle_to_scalar_checked(bh, store, byte_lim, work_lim, self.cancel)? {
                ScalarValue::Struct(fs) => fs.into_iter().for_each(|(k, v)| {
                    params.insert(String::from(k.as_ref()), v);
                }),
                ScalarValue::Null => {}
                _ => return Err(String::from("embed bindings argument must be an object")),
            }
        }
        if lang == "sql" && !self.registry.is_custom("sql") {
            let res = eval_sql_on_jq_input(
                &spec.body,
                input,
                &params,
                self.engine,
                self.registry,
                self.cfg,
                self.clock,
                self.cancel,
                self.embed_depth + 1,
                store,
            )?;
            return project_embed_mode(
                spec.mode,
                &res.column_names,
                &res.batches,
                self.cfg,
                self.cancel,
                store,
            );
        }
        if lang == "sq" && !self.registry.is_custom("sq") {
            let in_sv = handle_to_scalar_checked(input, store, byte_lim, work_lim, self.cancel)?;
            let sub_eng = QueryEngine {
                primary: None,
                tables: self.engine.map(|e| e.tables.clone()).unwrap_or_default(),
                params,
                embeds: self
                    .engine
                    .map_or_else(|| self.registry.clone(), |e| e.embeds.clone()),
                options: self.engine.map(|e| e.options.clone()).unwrap_or_default(),
            };
            let sq_opts = super::SqRunOptions {
                max_steps: self.cfg.max_steps,
                max_mem_bytes: self.cfg.max_mem_bytes,
                extra_inputs: vec![in_sv.clone()],
                clock: self.clock,
                cancel: self.cancel,
                ..super::SqRunOptions::default()
            };
            let compiled = sub_eng
                .compile_sq_with_options(&spec.body, &sq_opts.compile)
                .map_err(|e| alloc::format!("{e}"))?;
            let res = sub_eng
                .eval_compiled_sq_scalar_at_depth(&compiled, in_sv, &sq_opts, self.embed_depth + 1)
                .map_err(|e| alloc::format!("{e}"))?;
            let outs: Vec<VH> = res.values.iter().map(|v| store.from_scalar(v)).collect();
            return project_embed_handles(spec.mode, outs, self.cfg, self.cancel, store);
        }
        if lang == "jq" && !self.registry.is_custom("jq") {
            let vnames: Vec<&str> = params.keys().map(String::as_str).collect();
            let compiled = compile_jq_vars(&spec.body, &vnames)?;
            let mut nested = RegistryEmbedHook {
                embed_depth: self.embed_depth + 1,
                ..*self
            };
            let mut hooks = JqRuntimeHooks {
                vars: params
                    .iter()
                    .map(|(k, v)| (k.clone(), store.from_scalar(v)))
                    .collect(),
                clock: self.clock,
                cancel: self.cancel,
                embed_hook: Some(&mut nested),
                json_parse: default_json_parse_hook(),
                ..JqRuntimeHooks::default()
            };
            let out = eval_jq_program(&compiled.program, input, store, self.cfg, &mut hooks);
            if let Some(err) = out.error {
                return Err(err.message);
            }
            return project_embed_handles(spec.mode, out.outputs, self.cfg, self.cancel, store);
        }
        let provider = self
            .registry
            .get(&lang)
            .ok_or_else(|| alloc::format!("no embed provider registered for '~{lang}{{...}}'"))?;
        let in_col = scalars_to_column(
            LogicalType::Utf8,
            &[ScalarValue::Utf8(handle_as_embed_text(
                input,
                store,
                self.cfg,
                self.cancel,
            )?)],
        )
        .map_err(|e| alloc::format!("{e}"))?;
        let (names, out_batches) = provider
            .eval_embed(&lang, &spec.body, &[make_batch(vec![in_col], 1)])
            .map_err(|e| alloc::format!("{e}"))?;
        project_embed_mode(
            spec.mode,
            &names,
            &out_batches,
            self.cfg,
            self.cancel,
            store,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_sql_on_jq_input(
    sql: &str,
    input: VH,
    params: &BTreeMap<String, ScalarValue>,
    parent: Option<&QueryEngine>,
    registry: &EmbedRegistry,
    cfg: JqRunConfig,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
    embed_depth: usize,
    store: &VmStore<'_>,
) -> Result<super::QueryResult, String> {
    let (byte_lim, _, work_lim) = wire_limits(cfg);
    let sc = handle_to_scalar_checked(input, store, byte_lim, work_lim, cancel)?;
    let eng = QueryEngine {
        primary: None,
        tables: parent.map(|p| p.tables.clone()).unwrap_or_default(),
        params: params.clone(),
        embeds: parent.map_or_else(|| registry.clone(), |p| p.embeds.clone()),
        options: parent.map(|p| p.options.clone()).unwrap_or_default(),
    };
    let to_obj = |fs: Vec<(alloc::boxed::Box<str>, ScalarValue)>| {
        fs.into_iter()
            .map(|(k, v)| (String::from(k.as_ref()), v))
            .collect()
    };
    let src = match sc {
        ScalarValue::List(items) if items.is_empty() => BatchTableSource::from_rows(
            crate::lang::sql::TableSchema::from_pairs([("value", LogicalType::Variant)]),
            &[],
        ),
        ScalarValue::List(items) if items.iter().all(|v| matches!(v, ScalarValue::Struct(_))) => {
            BatchTableSource::from_object_entries(items.into_iter().map(|it| match it {
                ScalarValue::Struct(fs) => to_obj(fs),
                _ => Vec::new(),
            }))
        }
        ScalarValue::Struct(fs) if !fs.is_empty() => {
            BatchTableSource::from_object_entries([to_obj(fs)])
        }
        other => BatchTableSource::from_rows(
            crate::lang::sql::TableSchema::from_pairs([("value", other.logical_type())]),
            &[vec![other]],
        ),
    }
    .map_err(|e| alloc::format!("{e}"))?;
    let eng = eng.with_primary(Arc::new(src));
    let plan = eng.compile_sql(sql).map_err(|e| alloc::format!("{e}"))?;
    super::exec::execute_plan_at_depth(
        &eng,
        &plan,
        &InlineExecutor,
        cancel.unwrap_or(&NeverCancel),
        clock.unwrap_or(&NoopClock),
        embed_depth,
    )
    .map_err(|e| alloc::format!("{e}"))
}

fn scalar_to_jq_handle(v: &ScalarValue, store: &mut VmStore<'_>) -> VH {
    match *v {
        ScalarValue::Decimal128 {
            value, scale: 0, ..
        } => i64::try_from(value).map_or_else(
            |_| store.alloc_bigint(crate::engine::vm::BigIntVal::from_i128(value)),
            VH::from_i64,
        ),
        _ => store.from_scalar(v),
    }
}

fn row_to_jq_object(row: Vec<ScalarValue>, names: &[String], store: &mut VmStore<'_>) -> VH {
    let es = row
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            (
                store.alloc_owned_str(col_name(names, i).as_bytes()),
                scalar_to_jq_handle(&v, store),
            )
        })
        .collect();
    store.alloc_object(es)
}

fn format_rows_as_text_checked(
    rows: &[Vec<ScalarValue>],
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
    store: &mut VmStore<'_>,
) -> Result<String, String> {
    let (_, str_lim, work_lim) = wire_limits(cfg);
    let mut text = String::new();
    for (ri, row) in rows.iter().enumerate() {
        if ri > 0 {
            text.push('\n');
        }
        for (ci, val) in row.iter().enumerate() {
            if ci > 0 {
                text.push('\t');
            }
            match val {
                ScalarValue::Utf8(s) => push_checked_str(&mut text, s, str_lim)?,
                other => {
                    let h = store.from_scalar(other);
                    write_handle_json_checked(h, store, &mut text, str_lim, work_lim, cancel)?;
                }
            }
        }
    }
    Ok(text)
}

pub(super) fn format_rows_as_text(rows: &[Vec<ScalarValue>], store: &mut VmStore<'_>) -> String {
    format_rows_as_text_checked(rows, JqRunConfig::default(), None, store).unwrap_or_default()
}

fn project_embed_mode(
    mode: EmbedMode,
    names: &[String],
    batches: &[OwnedBatch],
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
    store: &mut VmStore<'_>,
) -> Result<Vec<VH>, String> {
    let rows = super::exec::batches_to_rows(batches);
    Ok(match mode {
        EmbedMode::Scalar => rows
            .into_iter()
            .map(|r| {
                if r.len() == 1 {
                    scalar_to_jq_handle(&r[0], store)
                } else {
                    row_to_jq_object(r, names, store)
                }
            })
            .collect(),
        EmbedMode::Table => {
            let objs = rows
                .into_iter()
                .map(|r| row_to_jq_object(r, names, store))
                .collect();
            vec![store.alloc_array(objs)]
        }
        EmbedMode::Text => {
            let text = format_rows_as_text_checked(&rows, cfg, cancel, store)?;
            vec![store.alloc_owned_str(text.as_bytes())]
        }
    })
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
        for (k, v) in &self.params {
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
            .map_err(|e| QueryError::Embed(alloc::format!("{e:?}")))?;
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
    ) -> Result<(&dyn super::TableSource, Vec<(String, LogicalType)>), QueryError> {
        let src = self
            .primary
            .as_deref()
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
        src: &dyn super::TableSource,
        src_cols: &[(String, LogicalType)],
        require_tail: bool,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<Option<(Vec<OwnedBatch>, Vec<String>, bool, Option<&'a JqProgram>)>, QueryError>
    {
        let Some(hybrid) = compiled.hybrid.as_ref() else {
            return Ok(None);
        };
        if require_tail && hybrid.residual_tail.is_none() {
            return Ok(None);
        }
        let Some((plan, out_names, _, is_obj_out)) = hybrid.prefix.build_plan_arena(src_cols)
        else {
            return Ok(None);
        };
        Ok(self
            .run_hybrid_collect(
                src,
                &plan,
                &hybrid.prefix.non_null_guarded_cols,
                exec,
                cancel,
                clock,
            )?
            .map(|cur| (cur, out_names, is_obj_out, hybrid.residual_tail.as_ref())))
    }

    /// Executes a compiled jq query over this engine's primary [`super::TableSource`], using a
    /// projected parallel [`PipelineGraph`] prefix when safe and falling back to the pure VM.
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
        if let Some((cur, out_names, is_obj_out, tail)) =
            self.run_hybrid_tail_or_collect(compiled, src, &src_cols, false, exec, cancel, clock)?
        {
            if let Some(tail) = tail {
                let (exit_code, error) = run_session_over_batches(
                    tail,
                    &cur,
                    &out_names,
                    Some(is_obj_out),
                    Some(self),
                    &self.embeds,
                    cfg,
                    Some(clock),
                    Some(cancel),
                    0,
                    false,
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
            Some(true),
            Some(self),
            &self.embeds,
            cfg,
            Some(clock),
            Some(cancel),
            0,
            false,
            &mut all_values,
        )?;
        Ok(JqQueryResult {
            values: all_values,
            exit_code,
            used_hybrid_prefix: false,
            error,
        })
    }

    /// Attempts to execute a compiled jq query over this engine's primary [`super::TableSource`]
    /// purely through the parallel projected hybrid columnar-to-JSON pipeline.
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
            !h.prefix.iterates_root && h.residual_tail.is_none() && h.prefix.has_project()
        }) else {
            return Ok(None);
        };
        let Some((plan, out_names, _, is_obj_out)) = hybrid.prefix.build_plan_arena(&src_cols)
        else {
            return Ok(None);
        };
        Ok(self
            .run_hybrid_json(
                src,
                &plan,
                &hybrid.prefix.non_null_guarded_cols,
                &out_names,
                is_obj_out,
                exec,
                cancel,
                clock,
            )?
            .map(|p| write_hybrid_payload(p, cfg.exit_status, out)))
    }

    /// Executes a compiled jq query over this engine's primary [`super::TableSource`] and streams
    /// compact newline-delimited JSON directly to `out`.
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
        if let Some((cur, out_names, is_obj_out, Some(tail))) =
            self.run_hybrid_tail_or_collect(compiled, src, &src_cols, true, exec, cancel, clock)?
        {
            let mut outcome = self.stream_program_over_batches_json(
                tail, &cur, &out_names, is_obj_out, cfg, clock, cancel, out,
            )?;
            outcome.used_hybrid_prefix = true;
            return Ok(outcome);
        }
        let (batches, col_names) = scan_sorted_batches(src, src_cols, exec, cancel)?;
        if compiled
            .hybrid
            .as_ref()
            .is_some_and(|h| h.prefix.iterates_root)
        {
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
        self.stream_program_over_batches_json(
            &compiled.program,
            &batches,
            &col_names,
            true,
            cfg,
            clock,
            cancel,
            out,
        )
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
        src: &dyn super::TableSource,
        plan: &PlanArena,
        non_null_guarded_cols: &[String],
        sink: Arc<dyn PipelineSink>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        run: impl FnOnce(PipelineGraph, &JqDriftGuardSource) -> Result<T, EngineError>,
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
        let budget = super::exec::resolve_budget(self);
        let raw_src = src.open_source(
            scan_proj.as_deref(),
            &[],
            None,
            Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>),
            exec,
            cancel,
        )?;
        let drift_detected = Arc::new(AtomicBool::new(false));
        let guard_src = JqDriftGuardSource {
            inner: raw_src,
            expected_types: scan_types,
            non_null_cols,
            drift_detected: Arc::clone(&drift_detected),
        };
        let exprs = Arc::new(plan.exprs().clone());
        let mut stage = PipelineStage::new()
            .with_dialect(EvalDialect::Jq2vl)
            .with_pipeline_sink(sink);
        if let Some(fid) = filter {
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
            ..self.options.engine.clone()
        });
        let sid = graph.add_source_stage(0, Vec::new(), stage);
        let graph = graph.with_output_stage(sid);
        match run(graph, &guard_src) {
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

    fn run_hybrid_collect(
        &self,
        src: &dyn super::TableSource,
        plan: &PlanArena,
        non_null_guarded_cols: &[String],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<Option<Vec<OwnedBatch>>, QueryError> {
        self.run_hybrid_stage(
            src,
            plan,
            non_null_guarded_cols,
            Arc::new(Sink::Collect),
            exec,
            cancel,
            |graph, guard| {
                graph
                    .execute_dag(&[guard], exec, cancel, clock)
                    .map(|(b, _, _)| b)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_json(
        &self,
        src: &dyn super::TableSource,
        plan: &PlanArena,
        non_null_guarded_cols: &[String],
        out_names: &[String],
        is_obj_out: bool,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<Option<FormattedJsonPayload>, QueryError> {
        let prefixes: Arc<[Vec<u8>]> = if is_obj_out {
            Arc::from(
                out_names
                    .iter()
                    .enumerate()
                    .map(|(i, name)| {
                        let mut p = Vec::with_capacity(name.len() + 4);
                        p.push(if i == 0 { b'{' } else { b',' });
                        write_json_escaped_str(name.as_bytes(), false, &mut p);
                        p.push(b':');
                        p
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            Arc::from(Vec::new())
        };
        let sink = Arc::new(JsonEmitPipelineSink {
            prefixes,
            is_obj_out,
            payload: SyncLock::new(None),
        });
        self.run_hybrid_stage(
            src,
            plan,
            non_null_guarded_cols,
            Arc::clone(&sink) as Arc<dyn PipelineSink>,
            exec,
            cancel,
            |graph, guard| {
                struct Discard;
                impl BatchSink for Discard {
                    fn push_batch(&mut self, _: OwnedBatch) -> Result<(), EngineError> {
                        Ok(())
                    }
                }
                graph.execute_dag_into_sink(&[guard], exec, cancel, clock, &mut Discard)?;
                Ok(sink.payload.with(Option::take).unwrap_or_default())
            },
        )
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
        if let Some(stop) = drive_batch_session(
            program,
            batches,
            col_names,
            Some(as_obj),
            Some(self),
            &self.embeds,
            cfg,
            Some(clock),
            Some(cancel),
            0,
            false,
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

fn scan_sorted_batches(
    src: &dyn super::TableSource,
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

fn write_hybrid_payload(
    payload: FormattedJsonPayload,
    exit_status: bool,
    out: &mut dyn ByteWrite,
) -> JqStreamOutcome {
    for (wi, start, end) in payload.spans {
        if let Err(err) = out.write_all(&payload.bufs[wi][start..end]) {
            return JqStreamOutcome::from_write_err(
                WriteError::Io(err),
                payload.emitted,
                payload.last_truthy,
                true,
            );
        }
    }
    JqStreamOutcome::ok(payload.emitted, payload.last_truthy, exit_status, true)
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
            || out
                .columns
                .iter()
                .zip(self.expected_types)
                .any(|(c, ty)| &c.logical_type != ty || col_has_imprecise_f64_int(c));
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

#[derive(Default)]
struct FormattedJsonPayload {
    bufs: Vec<Vec<u8>>,
    spans: Vec<(usize, usize, usize)>,
    emitted: u64,
    last_truthy: Option<bool>,
    _reservations: Vec<MemoryReservation>,
}

struct JsonEmitPipelineSink {
    prefixes: Arc<[Vec<u8>]>,
    is_obj_out: bool,
    payload: SyncLock<Option<FormattedJsonPayload>>,
}

struct JsonEmitWorker {
    prefixes: Arc<[Vec<u8>]>,
    is_obj_out: bool,
    buf: Vec<u8>,
    spans: Vec<(BatchSeq, usize, usize)>,
    emitted: u64,
    last_row: Option<(BatchSeq, bool)>,
    res: MemoryReservation,
}

impl WorkerSink for JsonEmitWorker {
    fn consume_borrowed(
        &mut self,
        batch: &VectorBatch<'_>,
        _: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        if batch.is_empty() {
            return Ok(false);
        }
        let start = self.buf.len();
        let (matched, last_t) =
            format_batch_json_into(batch, &self.prefixes, self.is_obj_out, &mut self.buf);
        if matched == 0 {
            return Ok(false);
        }
        let end = self.buf.len();
        self.res.track_add(end - start)?;
        let seq = batch.seq();
        self.spans.push((seq, start, end));
        self.emitted += matched;
        if let Some(t) = last_t
            && self.last_row.is_none_or(|(prev, _)| seq >= prev)
        {
            self.last_row = Some((seq, t));
        }
        Ok(false)
    }
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

impl PipelineSink for JsonEmitPipelineSink {
    fn name(&self) -> &'static str {
        "JsonEmit"
    }
    fn new_worker(
        &self,
        _: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
        Ok(Box::new(JsonEmitWorker {
            prefixes: Arc::clone(&self.prefixes),
            is_obj_out: self.is_obj_out,
            buf: Vec::with_capacity(64 * 1024),
            spans: Vec::new(),
            emitted: 0,
            last_row: None,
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
        let (mut bufs, mut tagged, mut reservations, mut emitted, mut best_last) = (
            Vec::with_capacity(workers.len()),
            Vec::new(),
            Vec::with_capacity(workers.len()),
            0u64,
            None::<(BatchSeq, bool)>,
        );
        for w in workers {
            if let Ok(jw) = w.into_any().downcast::<JsonEmitWorker>() {
                let wi = bufs.len();
                emitted += jw.emitted;
                if let Some((seq, t)) = jw.last_row
                    && best_last.is_none_or(|(prev, _)| seq >= prev)
                {
                    best_last = Some((seq, t));
                }
                tagged.extend(jw.spans.into_iter().map(|(seq, s, e)| (seq, wi, s, e)));
                bufs.push(jw.buf);
                reservations.push(jw.res);
            }
        }
        tagged.sort_unstable_by_key(|&(seq, _, _, _)| seq);
        let spans = tagged.into_iter().map(|(_, wi, s, e)| (wi, s, e)).collect();
        self.payload.with(|slot| {
            *slot = Some(FormattedJsonPayload {
                bufs,
                spans,
                emitted,
                last_truthy: best_last.map(|(_, t)| t),
                _reservations: reservations,
            });
        });
        Ok(None)
    }
}

enum DirectColReader<'a> {
    I64(&'a [i64]),
    F64(&'a [f64]),
    Str(&'a [StringView], &'a [BufferBacking<'a>]),
    Bool(&'a [u8]),
    Generic(&'a ColumnVector<'a>),
}

impl<'a> DirectColReader<'a> {
    fn from_col(col: &'a ColumnVector<'a>) -> Self {
        if col.validity().is_none() && col.absent().is_none() {
            match (&col.logical_type, &col.data) {
                (LogicalType::Int64, ColumnData::FlatI64(v)) => return Self::I64(v),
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
    fn write_row(&self, phys: usize, out: &mut Vec<u8>) {
        match self {
            Self::I64(v) => write_i64_fast(v[phys], out),
            Self::F64(v) => write_f64_jq(v[phys], out),
            Self::Str(views, bufs) => {
                write_json_escaped_str(views[phys].as_bytes(bufs), false, out)
            }
            Self::Bool(v) => out.extend_from_slice(if v[phys] != 0 { b"true" } else { b"false" }),
            Self::Generic(col) => {
                if !col.is_valid(phys) || col.is_absent(phys) {
                    out.extend_from_slice(b"null");
                } else if let (LogicalType::UInt64, ColumnData::FlatU64(v)) =
                    (&col.logical_type, &col.data)
                {
                    write_u64_fast(v[phys], out);
                } else {
                    let mut sink = JsonSink::compact_direct(out);
                    let _ = write_col_row_json(col, phys, 0, &mut sink);
                    let _ = sink.flush_buf();
                }
            }
        }
    }

    fn is_truthy(&self, phys: usize) -> bool {
        match self {
            Self::Bool(v) => v[phys] != 0,
            Self::Generic(col) => col_row_is_truthy(col, phys),
            _ => true,
        }
    }
}

fn format_batch_json_into(
    batch: &VectorBatch<'_>,
    prefixes: &[Vec<u8>],
    is_obj_out: bool,
    buf: &mut Vec<u8>,
) -> (u64, Option<bool>) {
    let n = batch.len();
    let readers: Vec<_> = batch
        .columns
        .iter()
        .map(DirectColReader::from_col)
        .collect();
    if n == 0 || (!is_obj_out && readers.is_empty()) {
        return (0, None);
    }
    let sel = batch.sel.as_deref();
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
            readers[0].write_row(phys, buf);
            buf.push(b'\n');
        } else if readers.is_empty() {
            buf.extend_from_slice(b"{}\n");
        } else {
            for (ci, reader) in readers.iter().enumerate() {
                if let Some(p) = prefixes.get(ci) {
                    buf.extend_from_slice(p);
                } else {
                    buf.push(if ci == 0 { b'{' } else { b',' });
                    write_json_escaped_str(alloc::format!("col_{ci}").as_bytes(), false, buf);
                    buf.push(b':');
                }
                reader.write_row(phys, buf);
            }
            buf.extend_from_slice(b"}\n");
        }
    }
    let last_phys = sel.map_or(n - 1, |s| s[n - 1] as usize);
    (
        n as u64,
        Some(is_obj_out || readers[0].is_truthy(last_phys)),
    )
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
}
