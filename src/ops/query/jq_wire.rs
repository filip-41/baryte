//! jq execution, 3-step hybrid prefix-split dispatch, and 3-mode `~lang{...}` / `~lang#{...}#`
//! embed bridge inside [`super::QueryEngine`].

#![forbid(unsafe_code)]

#[cfg(feature = "lang-jq")]
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
#[cfg(feature = "lang-jq")]
use core::any::Any;
#[cfg(feature = "lang-jq")]
use core::sync::atomic::{AtomicBool, Ordering};

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
use crate::engine::auto::regex::{CompiledRegex, RegexOptions, RegexScratch};
use crate::engine::stdlib::scalars_to_column;
use crate::engine::vm::{
    JqEmbedHook, JqEvalError, JqEvalErrorKind, JqRunConfig, JqRuntimeHooks, JqSession,
    ValueHandle as VH, ValueTag as VT, VmStore, eval_jq_program, handle_to_scalar_checked,
    write_handle_json_checked,
};
#[cfg(feature = "lang-jq")]
use crate::engine::vm::{JqRunOutcome, YieldStop, is_truthy};
#[cfg(feature = "lang-jq")]
use crate::engine::{
    BatchSink, BudgetPool, DynMorselCursor, DynMorselSource, EngineConfig, EngineError,
    MemoryReservation, PipelineGraph, PipelineSink, PipelineStage, Sink, SinkContext,
    StageArtifact, WorkerSink,
};
#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
use crate::engine::{OpStatus, ProjectOp, PushOperator};
#[cfg(feature = "lang-jq")]
use crate::host::{ByteWrite, Executor, IoError, SyncLock};
use crate::host::{CancelToken, Clock};
#[cfg(feature = "lang-jq")]
use crate::ir::{BinaryOp, EvalDialect, ExprArena, ExprId, ExprNode, PlanArena, PlanOp};
use crate::ir::{EmbedMode, JqEmbedSpec, JqProgram};
use crate::lang::is_format_tag;
#[cfg(feature = "lang-jq")]
use crate::model::columnar::{
    BatchSeq, BudgetAccount, BufferBacking, ColumnData, ColumnVector, StringView, VectorBatch,
};
use crate::model::columnar::{LogicalType, OwnedBatch, ScalarValue};
#[cfg(feature = "lang-jq")]
use crate::model::write::{
    WriteError, encode_base64_std, format_date32, format_decimal128, format_timestamp64,
};
#[cfg(feature = "lang-jq")]
use crate::model::{SourceError, SourceErrorKind};

use super::{BatchTableSource, EmbedProvider, EmbedRegistry, QueryEngine, QueryError, make_batch};

#[cfg(feature = "lang-jq")]
use crate::lang::jq::{CompiledJq, JqCompileOptions, compile_jq_with_options};

const MAX_EMBED_DEPTH: usize = 16;
const MAX_WIRE_STR_BYTES: usize = 16 * 1024 * 1024;
const MAX_WIRE_WORK: usize = 4_000_000;

#[inline]
const fn wire_byte_limit(cfg: JqRunConfig) -> usize {
    if cfg.max_mem_bytes == 0 {
        usize::MAX
    } else {
        cfg.max_mem_bytes
    }
}
#[inline]
const fn wire_str_limit(cfg: JqRunConfig) -> usize {
    if cfg.max_mem_bytes == 0 || cfg.max_mem_bytes >= MAX_WIRE_STR_BYTES {
        MAX_WIRE_STR_BYTES
    } else {
        cfg.max_mem_bytes
    }
}
#[inline]
const fn wire_work_limit(cfg: JqRunConfig) -> usize {
    if cfg.max_steps >= MAX_WIRE_WORK as u64 {
        MAX_WIRE_WORK
    } else {
        cfg.max_steps as usize
    }
}

fn push_checked_str(dst: &mut String, part: &str, limit: usize) -> Result<(), String> {
    if dst.len().saturating_add(part.len()) > limit {
        return Err(String::from("embed text exceeds memory limit"));
    }
    dst.push_str(part);
    Ok(())
}

#[cfg(feature = "lang-jq")]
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
            "~{base}{{...}} is a data format, not a query language; supported embedded query languages are ~jq, ~sql, ~jsonpath, ~xpath, ~css, ~peg"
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

fn batch_row_to_handle_obj(
    b: &OwnedBatch,
    phys: usize,
    keys: &[VH],
    store: &mut VmStore<'static>,
) -> VH {
    let entries =
        b.columns
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_absent(phys))
            .map(|(ci, c)| {
                let k = keys.get(ci).copied().unwrap_or_else(|| {
                    store.alloc_owned_str(alloc::format!("col_{ci}").as_bytes())
                });
                (k, store.from_column_row(c, phys))
            })
            .collect();
    store.alloc_object(entries)
}

fn scalars_to_variant_batches(results: &[ScalarValue]) -> Result<Vec<OwnedBatch>, QueryError> {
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

fn compact_session_store(
    store: &mut VmStore<'_>,
    session: &mut JqSession<'_>,
    vars: &mut BTreeMap<String, VH>,
    col_keys: &mut [VH],
) {
    if store.scratch_bytes() >= store.compaction_threshold_bytes {
        store.compact_if_needed_with_visitor(true, |visit| {
            session.visit_cached_roots(&mut *visit);
            vars.values_mut().for_each(&mut *visit);
            col_keys.iter_mut().for_each(&mut *visit);
        });
    }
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
        && let Ok(h) = crate::engine::vm::parse_json_strict_to_handle(raw, store)
    {
        return h;
    }
    if as_obj {
        batch_row_to_handle_obj(batch, phys, col_keys, store)
    } else {
        store.from_column_row(&batch.columns[0], phys)
    }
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
        .with_runtime(cfg, clock, cancel);
    let mut session = JqSession::new(program);
    let mut hooks = JqRuntimeHooks {
        vars,
        clock,
        cancel,
        embed_hook: Some(&mut embed_hook),
        ..JqRuntimeHooks::default()
    };
    let mut col_keys: Vec<VH> = Vec::new();
    if batches.is_empty() {
        if emit_on_empty && let Some(done) = on_row(&mut session, VH::NULL, &mut store, &mut hooks)
        {
            return Ok(Some(done));
        }
        return Ok(None);
    }
    for batch in batches {
        let row_as_obj = as_obj.unwrap_or(batch.columns.len() > 1);
        if row_as_obj && col_keys.len() != batch.columns.len() {
            col_keys = intern_col_keys(col_names, batch.columns.len(), &mut store);
        }
        for r in 0..batch.len() {
            if cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(QueryError::Engine(crate::engine::EngineError::Cancelled));
            }
            let row_h = batch_row_handle(batch, r, row_as_obj, &col_keys, &mut store);
            if let Some(done) = on_row(&mut session, row_h, &mut store, &mut hooks) {
                return Ok(Some(done));
            }
            compact_session_store(&mut store, &mut session, &mut hooks.vars, &mut col_keys);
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
    emit_on_empty: bool,
    out_values: &mut Vec<ScalarValue>,
) -> Result<(i32, Option<JqEvalError>), QueryError> {
    let (byte_lim, work_lim) = (wire_byte_limit(cfg), wire_work_limit(cfg));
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

#[cfg(feature = "lang-jq")]
pub(super) struct JqEmbedProvider;

#[cfg(feature = "lang-jq")]
pub(super) fn eval_jq_embed_batches(
    body: &str,
    in_names: &[String],
    input: &[OwnedBatch],
    engine: Option<&QueryEngine>,
    registry: &EmbedRegistry,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    let vars: Vec<&str> = engine
        .map(|e| e.params.keys().map(String::as_str).collect())
        .unwrap_or_default();
    let compiled = compile_jq_vars(body, &vars).map_err(QueryError::Embed)?;
    eval_jq_program_on_batches(
        &compiled.program,
        in_names,
        input,
        engine,
        registry,
        clock,
        cancel,
        true,
    )
}

#[cfg(feature = "lang-jq")]
impl EmbedProvider for JqEmbedProvider {
    fn eval_embed(
        &self,
        _: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        eval_jq_embed_batches(
            body,
            &[],
            input,
            None,
            &EmbedRegistry::with_builtins(),
            None,
            None,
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

#[cfg(all(feature = "engine-peg", feature = "lang-peg"))]
pub(super) struct PegEmbedProvider;

#[cfg(all(feature = "engine-peg", feature = "lang-peg"))]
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
                Ok(_) => {
                    if let Ok(m) = eng.parse(s.as_bytes(), true, &lim, &mut sc) {
                        out.push(ScalarValue::Utf8(String::from(&s[..m.end_pos])));
                    }
                }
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
        self.cfg = cfg;
        self.clock = clock;
        self.cancel = cancel;
        self
    }
}

fn handle_as_embed_text(
    h: VH,
    store: &mut VmStore<'_>,
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
) -> Result<String, String> {
    let hu = store.unbox_tree_scalar(h);
    let str_lim = wire_str_limit(cfg);
    if matches!(hu.tag(), VT::StrInline | VT::StrSpan) {
        let bytes = store.str_bytes(&hu);
        if bytes.len() > str_lim {
            return Err(String::from("embed text exceeds memory limit"));
        }
        Ok(String::from_utf8_lossy(bytes).into_owned())
    } else {
        let mut out = String::new();
        write_handle_json_checked(hu, store, &mut out, str_lim, wire_work_limit(cfg), cancel)?;
        Ok(out)
    }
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
        let mut params = self.engine.map(|e| e.params.clone()).unwrap_or_default();
        if let Some(bh) = arg2 {
            match handle_to_scalar_checked(
                bh,
                store,
                wire_byte_limit(self.cfg),
                wire_work_limit(self.cfg),
                self.cancel,
            )? {
                ScalarValue::Struct(fields) => fields.into_iter().for_each(|(k, v)| {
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
                self.cancel,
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
        #[cfg(feature = "lang-jq")]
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
                ..JqRuntimeHooks::default()
            };
            let out = eval_jq_program(&compiled.program, input, store, self.cfg, &mut hooks);
            if let Some(err) = out.error {
                return Err(err.message);
            }
            return Ok(match spec.mode {
                EmbedMode::Scalar => out.outputs,
                EmbedMode::Table => vec![store.alloc_array(out.outputs)],
                EmbedMode::Text => {
                    let str_lim = wire_str_limit(self.cfg);
                    let mut joined = String::new();
                    for (i, h) in out.outputs.into_iter().enumerate() {
                        if i > 0 {
                            joined.push('\n');
                        }
                        let part = handle_as_embed_text(h, store, self.cfg, self.cancel)?;
                        push_checked_str(&mut joined, &part, str_lim)?;
                    }
                    vec![store.alloc_owned_str(joined.as_bytes())]
                }
            });
        }
        let Some(provider) = self.registry.get(&lang) else {
            return Err(alloc::format!(
                "no embed provider registered for '~{lang}{{...}}'"
            ));
        };
        let in_text = handle_as_embed_text(input, store, self.cfg, self.cancel)?;
        let in_col = scalars_to_column(LogicalType::Utf8, &[ScalarValue::Utf8(in_text)])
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
    cancel: Option<&dyn CancelToken>,
    store: &VmStore<'_>,
) -> Result<super::QueryResult, String> {
    let sc = handle_to_scalar_checked(
        input,
        store,
        wire_byte_limit(cfg),
        wire_work_limit(cfg),
        cancel,
    )?;
    let eng = QueryEngine {
        primary: None,
        tables: parent.map(|p| p.tables.clone()).unwrap_or_default(),
        params: params.clone(),
        embeds: parent
            .map(|p| p.embeds.clone())
            .unwrap_or_else(|| registry.clone()),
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
        other => {
            let schema = crate::lang::sql::TableSchema::from_pairs([(
                "value",
                crate::engine::stdlib::scalar_type_of(&other),
            )]);
            BatchTableSource::from_rows(schema, &[vec![other]])
        }
    }
    .map_err(|e| alloc::format!("{e}"))?;
    eng.with_primary(Arc::new(src))
        .query_sql_serial(sql)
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
    let (str_lim, work_lim) = (wire_str_limit(cfg), wire_work_limit(cfg));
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
#[cfg(feature = "lang-jq")]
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

#[cfg(feature = "lang-jq")]
impl JqStreamOutcome {
    const fn new(
        emitted: u64,
        last_truthy: Option<bool>,
        exit_code: i32,
        halted: bool,
        broken_pipe: bool,
        used_hybrid_prefix: bool,
        error: Option<JqEvalError>,
    ) -> Self {
        Self {
            emitted,
            last_truthy,
            exit_code,
            halted,
            broken_pipe,
            used_hybrid_prefix,
            error,
        }
    }

    const fn ok(emitted: u64, last_truthy: Option<bool>, exit_status: bool, hybrid: bool) -> Self {
        Self::new(
            emitted,
            last_truthy,
            exit_code_from_last(last_truthy, exit_status),
            false,
            false,
            hybrid,
            None,
        )
    }

    const fn halted(
        emitted: u64,
        last_truthy: Option<bool>,
        exit_code: i32,
        error: Option<JqEvalError>,
    ) -> Self {
        Self::new(emitted, last_truthy, exit_code, true, false, false, error)
    }

    const fn err(
        emitted: u64,
        last_truthy: Option<bool>,
        error: JqEvalError,
        hybrid: bool,
    ) -> Self {
        let code = error.exit_code;
        Self::new(
            emitted,
            last_truthy,
            code,
            false,
            false,
            hybrid,
            Some(error),
        )
    }

    fn from_write_err(
        err: WriteError,
        emitted: u64,
        last_truthy: Option<bool>,
        hybrid: bool,
    ) -> Self {
        if matches!(err, WriteError::Io(IoError::BrokenPipe)) {
            return Self::new(emitted, last_truthy, 0, true, true, hybrid, None);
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

#[cfg(feature = "lang-jq")]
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
        if hooks.embed_hook.is_some() {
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
            sq_host: hooks
                .sq_host
                .as_mut()
                .map(|h| h as &mut dyn crate::engine::vm::SqHostHook),
            modulemeta_hook: hooks.modulemeta_hook,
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

    /// Evaluates a compiled jq [`JqSession`] over one input [`VH`], streaming each yielded
    /// [`VH`] directly to `on_emit` in bounded chunks (`chunk_yield`) and stopping immediately on
    /// [`IoError::BrokenPipe`] without materializing all outputs in RAM.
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
        let yield_cap = chunk_yield.max(1);
        let mut emitted = 0u64;
        let mut last_truthy = None;
        let mut batch: Vec<VH> = Vec::with_capacity(yield_cap.min(64));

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
                            JqStreamOutcome::halted(
                                emitted,
                                last_truthy,
                                code,
                                (code != 0 && !err.message.is_empty()).then_some(err),
                            )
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

    /// Evaluates a jq filter string directly against raw JSON bytes using a zero-copy attached [`crate::model::TreeTape`].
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
        let opts = crate::formats::json::ParseOptions {
            max_depth: 10_000,
            ..crate::formats::json::ParseOptions::default()
        };
        let tape = crate::formats::json::build_with_options(bytes, opts)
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

    /// Executes a compiled jq query over this engine's primary [`super::TableSource`], using a
    /// projected parallel [`PipelineGraph`] prefix when safe and falling back transparently to the
    /// pure VM on schema drift, null-guard violation, or integer overflow.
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
        let mut all_values: Vec<ScalarValue> = Vec::new();
        if let Some((hybrid, (plan, out_names, _, is_obj_out))) = compiled
            .hybrid
            .as_ref()
            .and_then(|h| h.prefix.build_plan_arena(&src_cols).map(|p| (h, p)))
            && let Some(cur) = self.run_hybrid_collect(
                src,
                &plan,
                &hybrid.prefix.non_null_guarded_cols,
                exec,
                cancel,
                clock,
            )?
        {
            if let Some(ref tail) = hybrid.residual_tail {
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
                        batch_row_to_struct(b, phys, &out_names)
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
    ///
    /// Returns `Ok(None)` with **zero bytes written to `out`** whenever the query lacks an
    /// explicit projection, references a column absent from the source's schema, or triggers any
    /// runtime drift guard (non-object row, type promotion/mismatch, `> 2^53` float-promoted
    /// integer, null-intolerant arithmetic, or integer overflow), allowing callers such as the
    /// NDJSON CLI dispatcher to fall back cleanly to lossless streaming VM evaluation.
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
        let Some(hybrid) = compiled.hybrid.as_ref() else {
            return Ok(None);
        };
        if hybrid.prefix.iterates_root
            || hybrid.residual_tail.is_some()
            || !hybrid.prefix.has_project()
        {
            return Ok(None);
        }
        let Some((plan, out_names, _, is_obj_out)) = hybrid.prefix.build_plan_arena(&src_cols)
        else {
            return Ok(None);
        };
        let Some(payload) = self.run_hybrid_json(
            src,
            &plan,
            &hybrid.prefix.non_null_guarded_cols,
            &out_names,
            is_obj_out,
            exec,
            cancel,
            clock,
        )?
        else {
            return Ok(None);
        };
        for (wi, start, end) in payload.spans {
            if let Err(err) = out.write_all(&payload.bufs[wi][start..end]) {
                return Ok(Some(JqStreamOutcome::from_write_err(
                    WriteError::Io(err),
                    payload.emitted,
                    payload.last_truthy,
                    true,
                )));
            }
        }
        Ok(Some(JqStreamOutcome::ok(
            payload.emitted,
            payload.last_truthy,
            cfg.exit_status,
            true,
        )))
    }

    /// Executes a compiled jq query over this engine's primary [`super::TableSource`] and streams
    /// compact newline-delimited JSON directly to `out` without materializing intermediate
    /// [`ScalarValue`] rows.
    ///
    /// When the 3-step compile-time hybrid prefix covers the full query with an explicit
    /// projection, scanning, filtering, projection, and compact JSON serialization run in
    /// parallel across `exec` into per-worker byte slabs drained in deterministic `BatchSeq`
    /// order. Any schema drift, null-guard violation, or integer overflow aborts before writing
    /// to `out` and transparently falls back to pure jq VM execution.
    pub fn query_jq_table_into_json(
        &self,
        compiled: &CompiledJq,
        cfg: JqRunConfig,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
        out: &mut dyn ByteWrite,
    ) -> Result<JqStreamOutcome, QueryError> {
        let (src, src_cols) = self.primary_source_cols(
            "query_jq_table_into_json requires a registered primary TableSource",
        )?;

        if let Some((hybrid, (plan, out_names, _, is_obj_out))) = compiled
            .hybrid
            .as_ref()
            .and_then(|h| h.prefix.build_plan_arena(&src_cols).map(|p| (h, p)))
        {
            if hybrid.residual_tail.is_none() && hybrid.prefix.has_project() {
                if let Some(payload) = self.run_hybrid_json(
                    src,
                    &plan,
                    &hybrid.prefix.non_null_guarded_cols,
                    &out_names,
                    is_obj_out,
                    exec,
                    cancel,
                    clock,
                )? {
                    for (wi, start, end) in payload.spans {
                        if let Err(err) = out.write_all(&payload.bufs[wi][start..end]) {
                            return Ok(JqStreamOutcome::from_write_err(
                                WriteError::Io(err),
                                payload.emitted,
                                payload.last_truthy,
                                true,
                            ));
                        }
                    }
                    return Ok(JqStreamOutcome::ok(
                        payload.emitted,
                        payload.last_truthy,
                        cfg.exit_status,
                        true,
                    ));
                }
            } else if let Some(ref tail) = hybrid.residual_tail
                && let Some(cur) = self.run_hybrid_collect(
                    src,
                    &plan,
                    &hybrid.prefix.non_null_guarded_cols,
                    exec,
                    cancel,
                    clock,
                )?
            {
                let mut outcome = self.stream_program_over_batches_json(
                    tail, &cur, &out_names, is_obj_out, cfg, clock, cancel, out,
                )?;
                outcome.used_hybrid_prefix = true;
                return Ok(outcome);
            }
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
                ..JqRuntimeHooks::default()
            };
            let mut line_buf = String::with_capacity(256);
            return Ok(self.eval_handle_json(
                &mut session,
                root,
                &mut store,
                cfg,
                &mut hooks,
                cancel,
                &mut line_buf,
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
        line_buf: &mut String,
        out: &mut dyn ByteWrite,
    ) -> JqStreamOutcome {
        let (str_lim, work_lim) = (wire_str_limit(cfg), wire_work_limit(cfg));
        self.eval_jq_stream(session, input, store, cfg, hooks, 64, |vh, st| {
            line_buf.clear();
            write_handle_json_checked(vh, st, line_buf, str_lim, work_lim, Some(cancel))
                .map_err(|_| WriteError::OutOfMemory)?;
            line_buf.push('\n');
            out.write_all(line_buf.as_bytes())?;
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_stage<T>(
        &self,
        src: &dyn super::TableSource,
        extracted: &ExtractedHybridPlan,
        filter_exprs: Arc<ExprArena>,
        filter: Option<ExprId>,
        project: Option<Vec<ExprId>>,
        #[cfg(feature = "engine-peg")] pre_ops: Vec<crate::engine::OpFactory>,
        schema: Vec<LogicalType>,
        sink: Arc<dyn PipelineSink>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        run: impl FnOnce(PipelineGraph, &JqDriftGuardSource) -> Result<T, EngineError>,
    ) -> Result<Option<T>, QueryError> {
        let budget = super::exec::resolve_budget(self);
        let budget_acct: Arc<dyn BudgetAccount> = Arc::clone(&budget) as Arc<dyn BudgetAccount>;
        let raw_src = src.open_source(
            extracted.scan_projection.as_deref(),
            &[],
            None,
            Some(budget_acct),
            exec,
            cancel,
        )?;
        let drift_detected = Arc::new(AtomicBool::new(false));
        let guard_src = JqDriftGuardSource {
            inner: raw_src,
            expected_types: extracted.scan_types.clone(),
            non_null_cols: extracted.non_null_scan_cols.clone(),
            drift_detected: Arc::clone(&drift_detected),
        };
        let graph = build_hybrid_graph(
            &self.options.engine,
            budget,
            filter_exprs,
            filter,
            project,
            #[cfg(feature = "engine-peg")]
            pre_ops,
            schema,
            sink,
        );
        match run(graph, &guard_src) {
            Ok(v) => Ok(Some(v)),
            Err(EngineError::Overflow | EngineError::TypeMismatch(_)) => Ok(None),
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
        let extracted = extract_hybrid_plan(plan, non_null_guarded_cols);
        let Some(prepared) = prepare_hybrid_filter(&extracted.exprs, extracted.filter) else {
            return Ok(None);
        };
        #[cfg(feature = "engine-peg")]
        let (stage_project, pre_ops) = if !prepared.regexes.is_empty() {
            let mut ops: Vec<crate::engine::OpFactory> = Vec::with_capacity(2);
            let regs = Arc::clone(&prepared.regexes);
            ops.push(Arc::new(move || {
                Box::new(RegexFilterOp::new(Arc::clone(&regs)))
            }));
            if let Some(pids) = extracted.project.clone() {
                let pa = Arc::clone(&extracted.exprs);
                ops.push(Arc::new(move || {
                    Box::new(ProjectOp::from_arena(
                        (*pa).clone(),
                        pids.clone(),
                        EvalDialect::Jq2vl,
                    ))
                }));
            }
            (None, ops)
        } else {
            (extracted.project.clone(), Vec::new())
        };
        #[cfg(not(feature = "engine-peg"))]
        let stage_project = extracted.project.clone();
        self.run_hybrid_stage(
            src,
            &extracted,
            prepared.exprs,
            prepared.residual_filter,
            stage_project,
            #[cfg(feature = "engine-peg")]
            pre_ops,
            extracted.out_types.clone(),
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
        let extracted = extract_hybrid_plan(plan, non_null_guarded_cols);
        let Some(prepared) = prepare_hybrid_filter(&extracted.exprs, extracted.filter) else {
            return Ok(None);
        };
        let prefixes: Arc<[Vec<u8>]> = if is_obj_out {
            Arc::from(build_json_key_prefixes(out_names))
        } else {
            Arc::from(Vec::new())
        };
        // Fuse simple projections (`Col`, `Lit`, `Col (+|-|*) Lit`) directly into `JsonEmitWorker`
        // to eliminate temporary projected `VectorBatch` allocations and column clones.
        let fused_fields = extracted
            .project
            .as_deref()
            .and_then(|pids| try_lower_direct_proj(&extracted.exprs, pids));
        #[cfg(feature = "engine-peg")]
        let (stage_project, stage_schema, direct_fields, sink_regexes, pre_ops) =
            if let Some(fields) = fused_fields {
                (
                    None,
                    extracted.scan_types.clone(),
                    Some(Arc::from(fields)),
                    Arc::clone(&prepared.regexes),
                    Vec::new(),
                )
            } else if !prepared.regexes.is_empty() {
                let mut ops: Vec<crate::engine::OpFactory> = Vec::with_capacity(2);
                let regs = Arc::clone(&prepared.regexes);
                ops.push(Arc::new(move || {
                    Box::new(RegexFilterOp::new(Arc::clone(&regs)))
                }));
                if let Some(pids) = extracted.project.clone() {
                    let pa = Arc::clone(&extracted.exprs);
                    ops.push(Arc::new(move || {
                        Box::new(ProjectOp::from_arena(
                            (*pa).clone(),
                            pids.clone(),
                            EvalDialect::Jq2vl,
                        ))
                    }));
                }
                (None, extracted.out_types.clone(), None, Arc::from([]), ops)
            } else {
                (
                    extracted.project.clone(),
                    extracted.out_types.clone(),
                    None,
                    Arc::from([]),
                    Vec::new(),
                )
            };
        #[cfg(not(feature = "engine-peg"))]
        let (stage_project, stage_schema, direct_fields) = if let Some(fields) = fused_fields {
            (None, extracted.scan_types.clone(), Some(Arc::from(fields)))
        } else {
            (extracted.project.clone(), extracted.out_types.clone(), None)
        };
        let sink = Arc::new(JsonEmitPipelineSink::new(
            prefixes,
            direct_fields,
            #[cfg(feature = "engine-peg")]
            sink_regexes,
            is_obj_out,
        ));
        self.run_hybrid_stage(
            src,
            &extracted,
            prepared.exprs,
            prepared.residual_filter,
            stage_project,
            #[cfg(feature = "engine-peg")]
            pre_ops,
            stage_schema,
            Arc::clone(&sink) as Arc<dyn PipelineSink>,
            exec,
            cancel,
            |graph, guard| {
                let mut discard = DiscardBatchSink;
                graph.execute_dag_into_sink(&[guard], exec, cancel, clock, &mut discard)?;
                Ok(sink.take_payload())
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
        let mut line_buf = String::with_capacity(256);
        let (mut emitted, mut last_truthy) = (0u64, None);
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

#[cfg(feature = "lang-jq")]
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

#[cfg(feature = "lang-jq")]
fn batches_to_root_array(batches: &[OwnedBatch], col_names: &[String]) -> (VmStore<'static>, VH) {
    let mut store = VmStore::new(b"");
    let khs = intern_col_keys(col_names, col_names.len(), &mut store);
    let rows = batches
        .iter()
        .flat_map(|b| (0..b.len()).map(move |r| (b, b.sel.as_ref().map_or(r, |s| s[r] as usize))))
        .map(|(b, phys)| {
            if let Some(raw) = u32::try_from(phys)
                .ok()
                .and_then(|idx| b.outlier_raw_bytes(idx))
                && let Ok(h) = crate::engine::vm::parse_json_strict_to_handle(raw, &mut store)
            {
                h
            } else {
                batch_row_to_handle_obj(b, phys, &khs, &mut store)
            }
        })
        .collect();
    let root = store.alloc_array(rows);
    (store, root)
}

#[cfg(feature = "lang-jq")]
struct ExtractedHybridPlan {
    scan_projection: Option<Vec<usize>>,
    scan_types: Vec<LogicalType>,
    non_null_scan_cols: Vec<usize>,
    exprs: Arc<ExprArena>,
    filter: Option<ExprId>,
    project: Option<Vec<ExprId>>,
    out_types: Vec<LogicalType>,
}

#[cfg(feature = "lang-jq")]
fn extract_hybrid_plan(plan: &PlanArena, non_null_guarded_cols: &[String]) -> ExtractedHybridPlan {
    let mut scan_projection = None;
    let mut scan_types = Vec::new();
    let mut non_null_scan_cols = Vec::new();
    let mut filter = None;
    let mut project = None;
    let mut out_types = Vec::new();
    for node in plan.nodes() {
        match &node.op {
            PlanOp::Scan { projection, .. } => {
                scan_projection = projection.clone();
                scan_types = node.output_schema.clone();
                non_null_scan_cols = non_null_guarded_cols
                    .iter()
                    .filter_map(|name| node.output_names.iter().position(|n| n == name))
                    .collect();
                out_types = node.output_schema.clone();
            }
            PlanOp::Filter { predicate, .. } => {
                filter = Some(*predicate);
                out_types = node.output_schema.clone();
            }
            PlanOp::Project { exprs, .. } => {
                project = Some(exprs.clone());
                out_types = node.output_schema.clone();
            }
            _ => {}
        }
    }
    ExtractedHybridPlan {
        scan_projection,
        scan_types,
        non_null_scan_cols,
        exprs: Arc::new(plan.exprs().clone()),
        filter,
        project,
        out_types,
    }
}

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
struct CompiledHybridRegex {
    regex: Arc<CompiledRegex>,
    lit: Option<Arc<[u8]>>,
}

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
impl Clone for CompiledHybridRegex {
    fn clone(&self) -> Self {
        Self {
            regex: Arc::clone(&self.regex),
            lit: self.lit.clone(),
        }
    }
}

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
impl CompiledHybridRegex {
    #[inline]
    fn finder(&self) -> Option<memchr::memmem::Finder<'_>> {
        self.lit.as_deref().map(memchr::memmem::Finder::new)
    }

    #[inline(always)]
    fn is_match_with(
        &self,
        finder: Option<&memchr::memmem::Finder<'_>>,
        hay: &[u8],
        scratch: &mut RegexScratch,
    ) -> bool {
        if let Some(f) = finder
            && f.find(hay).is_none()
        {
            return false;
        }
        self.regex.is_match(hay, scratch)
    }
}

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
fn extract_safe_leading_literal(pat: &str, ci: bool) -> Option<&[u8]> {
    if ci || pat.contains("(?") {
        return None;
    }
    // Decline if any unescaped top-level `|` alternation exists.
    let b = pat.as_bytes();
    let (mut i, mut paren, mut in_class) = (0usize, 0usize, false);
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'[' if !in_class => {
                in_class = true;
                i += 1;
            }
            b']' if in_class => {
                in_class = false;
                i += 1;
            }
            b'(' if !in_class => {
                paren += 1;
                i += 1;
            }
            b')' if !in_class => {
                paren = paren.saturating_sub(1);
                i += 1;
            }
            b'|' if !in_class && paren == 0 => return None,
            _ => i += 1,
        }
    }
    let start = if b.starts_with(b"^") {
        1
    } else if b.starts_with(b"\\A") {
        2
    } else {
        0
    };
    let mut end = start;
    while end < b.len() {
        let c = b[end];
        if !c.is_ascii()
            || matches!(
                c,
                b'.' | b'^'
                    | b'$'
                    | b'*'
                    | b'+'
                    | b'?'
                    | b'('
                    | b')'
                    | b'['
                    | b']'
                    | b'{'
                    | b'}'
                    | b'|'
                    | b'\\'
            )
        {
            break;
        }
        end += 1;
    }
    // If immediately followed by an optional quantifier (`?`, `*`, `{0`), exclude the last byte.
    if end > start
        && matches!(b.get(end), Some(b'?' | b'*'))
            | (b.get(end) == Some(&b'{') && b.get(end + 1) == Some(&b'0'))
    {
        end -= 1;
    }
    (end.saturating_sub(start) >= 2).then(|| &b[start..end])
}

#[cfg(feature = "lang-jq")]
struct PreparedHybridFilter {
    exprs: Arc<ExprArena>,
    residual_filter: Option<ExprId>,
    #[cfg(feature = "engine-peg")]
    regexes: Arc<[(usize, CompiledHybridRegex)]>,
}

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
fn compile_hybrid_regex(spec: &str) -> Option<CompiledHybridRegex> {
    let (flags, pat) = BinaryOp::decode_regex_spec(spec)?;
    let ci = (flags & BinaryOp::REGEX_FLAG_CI) != 0;
    let opts = RegexOptions {
        unicode: (flags & BinaryOp::REGEX_FLAG_UNICODE) != 0,
        case_insensitive: ci,
        multi_line: false,
        dot_matches_new_line: (flags & BinaryOp::REGEX_FLAG_DOT_ALL) != 0,
        ..RegexOptions::default()
    };
    let regex = Arc::new(CompiledRegex::compile(pat, &opts).ok()?);
    let lit = extract_safe_leading_literal(pat, ci).map(Arc::<[u8]>::from);
    Some(CompiledHybridRegex { regex, lit })
}

#[cfg(feature = "lang-jq")]
fn prepare_hybrid_filter(
    exprs: &Arc<ExprArena>,
    filter: Option<ExprId>,
) -> Option<PreparedHybridFilter> {
    let Some(fid) = filter else {
        return Some(PreparedHybridFilter {
            exprs: Arc::clone(exprs),
            residual_filter: None,
            #[cfg(feature = "engine-peg")]
            regexes: Arc::from([]),
        });
    };
    let mut valid = true;
    exprs.visit_expr(fid, &mut |_, node| {
        if let ExprNode::Binary(BinaryOp::RegexMatch, _, r) = node {
            #[cfg(not(feature = "engine-peg"))]
            {
                let _ = r;
                valid = false;
            }
            #[cfg(feature = "engine-peg")]
            {
                let ok = match exprs.node(r) {
                    Some(ExprNode::Lit(li)) => match exprs.lit(li) {
                        Some(ScalarValue::Utf8(s)) => compile_hybrid_regex(s).is_some(),
                        _ => false,
                    },
                    _ => false,
                };
                if !ok {
                    valid = false;
                }
            }
        }
    });
    if !valid {
        return None;
    }
    #[cfg(not(feature = "engine-peg"))]
    {
        Some(PreparedHybridFilter {
            exprs: Arc::clone(exprs),
            residual_filter: Some(fid),
        })
    }
    #[cfg(feature = "engine-peg")]
    {
        let mut conjuncts = Vec::new();
        exprs.split_and(fid, &mut conjuncts);
        let mut regexes = Vec::new();
        let mut residuals = Vec::new();
        for cid in conjuncts {
            if let Some(ExprNode::Binary(BinaryOp::RegexMatch, l, r)) = exprs.node(cid)
                && let (Some(ExprNode::Col(col)), Some(ExprNode::Lit(li))) =
                    (exprs.node(l), exprs.node(r))
                && let Some(ScalarValue::Utf8(spec)) = exprs.lit(li)
            {
                let compiled = compile_hybrid_regex(spec)?;
                regexes.push((col.0 as usize, compiled));
            } else {
                residuals.push(cid);
            }
        }
        if regexes.is_empty() {
            return Some(PreparedHybridFilter {
                exprs: Arc::clone(exprs),
                residual_filter: Some(fid),
                regexes: Arc::from([]),
            });
        }
        let (out_exprs, residual_filter) = if residuals.is_empty() {
            (Arc::clone(exprs), None)
        } else if residuals.len() == 1 {
            (Arc::clone(exprs), Some(residuals[0]))
        } else {
            let mut cloned = (**exprs).clone();
            let mut acc = residuals[0];
            for &next in &residuals[1..] {
                acc = cloned.binary(BinaryOp::And, acc, next);
            }
            (Arc::new(cloned), Some(acc))
        };
        Some(PreparedHybridFilter {
            exprs: out_exprs,
            residual_filter,
            regexes: Arc::from(regexes),
        })
    }
}

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
struct RegexFilterOp {
    filters: Vec<(usize, CompiledHybridRegex, RegexScratch)>,
    sel_scratch: Vec<u32>,
}

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
impl RegexFilterOp {
    fn new(compiled: Arc<[(usize, CompiledHybridRegex)]>) -> Self {
        let filters = compiled
            .iter()
            .map(|(col, re)| (*col, re.clone(), re.regex.new_scratch()))
            .collect();
        Self {
            filters,
            sel_scratch: Vec::with_capacity(crate::model::columnar::BATCH_SIZE),
        }
    }
}

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
impl PushOperator for RegexFilterOp {
    #[inline]
    fn name(&self) -> &'static str {
        "RegexFilter"
    }

    fn try_filter_in_place(
        &mut self,
        batch: &mut VectorBatch<'_>,
    ) -> Option<Result<(), EngineError>> {
        if batch.is_empty() {
            return Some(Ok(()));
        }
        for (col_idx, re, scratch) in &mut self.filters {
            let Some(col) = batch.columns.get(*col_idx) else {
                return Some(Err(EngineError::ColumnOutOfBounds {
                    index: *col_idx,
                    num_columns: batch.columns.len(),
                }));
            };
            if col.logical_type != LogicalType::Utf8 || !col.is_fast_all_valid() {
                return Some(Err(EngineError::TypeMismatch(
                    "cannot be matched, as it is not a string",
                )));
            }
            let ColumnData::StringView { views, buffers } = &col.data else {
                return Some(Err(EngineError::TypeMismatch(
                    "cannot be matched, as it is not a string",
                )));
            };
            let bufs = buffers.as_slice();
            let n = batch.len();
            let finder = re.finder();
            self.sel_scratch.clear();
            self.sel_scratch.reserve(n);
            match batch.sel.as_deref() {
                None => {
                    for (i, sv) in views.iter().take(n).enumerate() {
                        if re.is_match_with(finder.as_ref(), sv.as_bytes(bufs), scratch) {
                            self.sel_scratch.push(i as u32);
                        }
                    }
                }
                Some(s) => {
                    for &phys in s {
                        if re.is_match_with(
                            finder.as_ref(),
                            views[phys as usize].as_bytes(bufs),
                            scratch,
                        ) {
                            self.sel_scratch.push(phys);
                        }
                    }
                }
            }
            match &mut batch.sel {
                Some(dst) => core::mem::swap(dst, &mut self.sel_scratch),
                None => batch.apply_selection(core::mem::take(&mut self.sel_scratch)),
            }
            if batch.is_empty() {
                return Some(Ok(()));
            }
        }
        Some(Ok(()))
    }

    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(mut batch) = input {
            if let Some(res) = self.try_filter_in_place(&mut batch) {
                res?;
            }
            if !batch.is_empty() {
                *output = Some(batch);
            }
        }
        Ok(OpStatus::NeedMoreInput)
    }
}

#[cfg(feature = "lang-jq")]
#[allow(clippy::too_many_arguments)]
fn build_hybrid_graph(
    base_cfg: &EngineConfig,
    budget: Arc<BudgetPool>,
    exprs: Arc<crate::ir::ExprArena>,
    filter: Option<ExprId>,
    project: Option<Vec<ExprId>>,
    #[cfg(feature = "engine-peg")] pre_ops: Vec<crate::engine::OpFactory>,
    out_types: Vec<LogicalType>,
    sink: Arc<dyn PipelineSink>,
) -> PipelineGraph {
    let mut stage = PipelineStage::new()
        .with_dialect(EvalDialect::Jq2vl)
        .with_pipeline_sink(sink);
    if let Some(fid) = filter {
        stage = stage.with_filter_arena(Arc::clone(&exprs), fid);
    }
    if let Some(pids) = project {
        stage = stage.with_project_arena(exprs, pids);
    }
    #[cfg(feature = "engine-peg")]
    for factory in pre_ops {
        stage = stage.with_operator_factory(factory);
    }
    if !out_types.is_empty() {
        stage = stage.with_output_schema(out_types);
    }
    let cfg = EngineConfig {
        budget_pool: Some(budget),
        ..base_cfg.clone()
    };
    let mut graph = PipelineGraph::empty(cfg);
    let sid = graph.add_source_stage(0, Vec::new(), stage);
    graph.with_output_stage(sid)
}

#[cfg(feature = "lang-jq")]
struct JqDriftGuardSource {
    inner: Box<dyn DynMorselSource<'static>>,
    expected_types: Vec<LogicalType>,
    non_null_cols: Vec<usize>,
    drift_detected: Arc<AtomicBool>,
}

#[cfg(feature = "lang-jq")]
struct JqDriftGuardCursor<'a> {
    inner: Box<dyn DynMorselCursor<'static> + 'a>,
    expected_types: &'a [LogicalType],
    non_null_cols: &'a [usize],
    drift_detected: &'a AtomicBool,
}

#[cfg(feature = "lang-jq")]
#[inline]
fn col_has_imprecise_f64_int(col: &ColumnVector<'_>) -> bool {
    const EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
    const MIN_IMPRECISE_EXP: u64 = 1076u64 << 52; // 2^53 (IEEE-754 exact-int ceiling)
    match &col.data {
        ColumnData::FlatF64(vals) => {
            let mut hit = 0u64;
            for &f in vals {
                let exp = f.to_bits() & EXP_MASK;
                hit |= u64::from((MIN_IMPRECISE_EXP..EXP_MASK).contains(&exp));
            }
            hit != 0
        }
        ColumnData::Constant {
            value: ScalarValue::Float64(f),
            ..
        } => {
            let exp = f.to_bits() & EXP_MASK;
            (MIN_IMPRECISE_EXP..EXP_MASK).contains(&exp)
        }
        _ => false,
    }
}

#[cfg(feature = "lang-jq")]
impl DynMorselCursor<'static> for JqDriftGuardCursor<'_> {
    fn next_batch(
        &mut self,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        if self.drift_detected.load(Ordering::Relaxed) {
            return Err(SourceError::new(
                "jq",
                SourceErrorKind::Cancelled,
                "jq schema drift detected",
            ));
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
        if out.outlier_mask.is_some()
            || type_drifted
            || self
                .non_null_cols
                .iter()
                .any(|&ci| out.columns.get(ci).is_some_and(col_has_any_null))
        {
            self.drift_detected.store(true, Ordering::Release);
            return Err(SourceError::new(
                "jq",
                SourceErrorKind::Cancelled,
                "jq schema drift detected",
            ));
        }
        Ok(true)
    }
}

#[cfg(feature = "lang-jq")]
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

#[cfg(feature = "lang-jq")]
struct DiscardBatchSink;

#[cfg(feature = "lang-jq")]
impl BatchSink for DiscardBatchSink {
    fn push_batch(&mut self, _batch: OwnedBatch) -> Result<(), EngineError> {
        Ok(())
    }
}

#[cfg(feature = "lang-jq")]
struct FormattedJsonPayload {
    bufs: Vec<Vec<u8>>,
    spans: Vec<(usize, usize, usize)>,
    emitted: u64,
    last_truthy: Option<bool>,
    _reservations: Vec<MemoryReservation>,
}

#[cfg(feature = "lang-jq")]
#[derive(Clone, Copy)]
enum DirectArith {
    Add,
    Sub,
    Mul,
}

#[cfg(feature = "lang-jq")]
impl DirectArith {
    #[inline(always)]
    fn apply_i64(self, a: i64, b: i64) -> Option<i64> {
        match self {
            Self::Add => a.checked_add(b),
            Self::Sub => a.checked_sub(b),
            Self::Mul => a.checked_mul(b),
        }
    }

    #[inline(always)]
    fn apply_f64(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
            Self::Mul => a * b,
        }
    }
}

#[cfg(feature = "lang-jq")]
#[derive(Clone, Copy)]
enum DirectNum {
    I64(i64),
    F64(f64),
}

#[cfg(feature = "lang-jq")]
#[derive(Clone)]
enum DirectProjExpr {
    Col(usize),
    LitBytes {
        bytes: Vec<u8>,
        truthy: bool,
    },
    Arith {
        col: usize,
        op: DirectArith,
        k: DirectNum,
    },
}

#[cfg(feature = "lang-jq")]
fn try_lower_direct_proj(arena: &ExprArena, exprs: &[ExprId]) -> Option<Vec<DirectProjExpr>> {
    let mut out = Vec::with_capacity(exprs.len());
    for &id in exprs {
        let direct = match arena.node(id)? {
            ExprNode::Col(cid) => DirectProjExpr::Col(cid.0 as usize),
            ExprNode::Lit(li) => {
                let v = arena.lit(li)?;
                let mut bytes = Vec::new();
                write_scalar_jq(v, &mut bytes);
                let truthy = !matches!(
                    v,
                    ScalarValue::Null | ScalarValue::Absent | ScalarValue::Bool(false)
                );
                DirectProjExpr::LitBytes { bytes, truthy }
            }
            ExprNode::Binary(bop @ (BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul), lhs, rhs) => {
                let op = match bop {
                    BinaryOp::Add => DirectArith::Add,
                    BinaryOp::Sub => DirectArith::Sub,
                    BinaryOp::Mul => DirectArith::Mul,
                    _ => return None,
                };
                let (c, l) = match (bop, arena.node(lhs)?, arena.node(rhs)?) {
                    (_, ExprNode::Col(c), ExprNode::Lit(l)) => (c, l),
                    (BinaryOp::Add | BinaryOp::Mul, ExprNode::Lit(l), ExprNode::Col(c)) => (c, l),
                    _ => return None,
                };
                let k = match arena.lit(l)? {
                    ScalarValue::Int64(v) => DirectNum::I64(*v),
                    ScalarValue::Float64(v) => DirectNum::F64(*v),
                    _ => return None,
                };
                DirectProjExpr::Arith {
                    col: c.0 as usize,
                    op,
                    k,
                }
            }
            _ => return None,
        };
        out.push(direct);
    }
    Some(out)
}

#[cfg(feature = "lang-jq")]
struct JsonEmitPipelineSink {
    prefixes: Arc<[Vec<u8>]>,
    direct_fields: Option<Arc<[DirectProjExpr]>>,
    #[cfg(feature = "engine-peg")]
    regex_filters: Arc<[(usize, CompiledHybridRegex)]>,
    is_obj_out: bool,
    payload: SyncLock<Option<FormattedJsonPayload>>,
}

#[cfg(feature = "lang-jq")]
impl JsonEmitPipelineSink {
    fn new(
        prefixes: Arc<[Vec<u8>]>,
        direct_fields: Option<Arc<[DirectProjExpr]>>,
        #[cfg(feature = "engine-peg")] regex_filters: Arc<[(usize, CompiledHybridRegex)]>,
        is_obj_out: bool,
    ) -> Self {
        Self {
            prefixes,
            direct_fields,
            #[cfg(feature = "engine-peg")]
            regex_filters,
            is_obj_out,
            payload: SyncLock::new(None),
        }
    }

    fn take_payload(&self) -> FormattedJsonPayload {
        self.payload
            .with(Option::take)
            .unwrap_or(FormattedJsonPayload {
                bufs: Vec::new(),
                spans: Vec::new(),
                emitted: 0,
                last_truthy: None,
                _reservations: Vec::new(),
            })
    }
}

#[cfg(feature = "lang-jq")]
struct JsonEmitWorker {
    prefixes: Arc<[Vec<u8>]>,
    direct_fields: Option<Arc<[DirectProjExpr]>>,
    #[cfg(feature = "engine-peg")]
    regex_filters: Vec<(usize, CompiledHybridRegex, RegexScratch)>,
    is_obj_out: bool,
    buf: Vec<u8>,
    spans: Vec<(BatchSeq, usize, usize)>,
    emitted: u64,
    last_row: Option<(BatchSeq, bool)>,
    res: MemoryReservation,
}

#[cfg(feature = "lang-jq")]
impl WorkerSink for JsonEmitWorker {
    fn consume_borrowed(
        &mut self,
        batch: &VectorBatch<'_>,
        _ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        if batch.is_empty() {
            return Ok(false);
        }
        let start = self.buf.len();
        #[cfg(feature = "engine-peg")]
        let (matched, last_t) = if !self.regex_filters.is_empty() {
            format_batch_json_regex_into(
                batch,
                &mut self.regex_filters,
                &self.prefixes,
                self.direct_fields.as_deref(),
                self.is_obj_out,
                &mut self.buf,
            )?
        } else {
            (
                batch.len() as u64,
                format_batch_json_into(
                    batch,
                    &self.prefixes,
                    self.direct_fields.as_deref(),
                    self.is_obj_out,
                    &mut self.buf,
                )?,
            )
        };
        #[cfg(not(feature = "engine-peg"))]
        let (matched, last_t) = (
            batch.len() as u64,
            format_batch_json_into(
                batch,
                &self.prefixes,
                self.direct_fields.as_deref(),
                self.is_obj_out,
                &mut self.buf,
            )?,
        );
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

#[cfg(feature = "lang-jq")]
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
            direct_fields: self.direct_fields.clone(),
            #[cfg(feature = "engine-peg")]
            regex_filters: self
                .regex_filters
                .iter()
                .map(|(c, re)| (*c, re.clone(), re.regex.new_scratch()))
                .collect(),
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
        let mut bufs = Vec::with_capacity(workers.len());
        let mut tagged: Vec<(BatchSeq, usize, usize, usize)> = Vec::new();
        let mut reservations = Vec::with_capacity(workers.len());
        let mut total_emitted = 0u64;
        let mut best_last: Option<(BatchSeq, bool)> = None;

        for w in workers {
            if let Ok(jw) = w.into_any().downcast::<JsonEmitWorker>() {
                let wi = bufs.len();
                total_emitted += jw.emitted;
                if let Some((seq, t)) = jw.last_row
                    && best_last.is_none_or(|(prev, _)| seq >= prev)
                {
                    best_last = Some((seq, t));
                }
                for (seq, s, e) in jw.spans {
                    tagged.push((seq, wi, s, e));
                }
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
                emitted: total_emitted,
                last_truthy: best_last.map(|(_, t)| t),
                _reservations: reservations,
            });
        });
        Ok(None)
    }
}

#[cfg(feature = "lang-jq")]
enum DirectColReader<'a> {
    I64(&'a [i64]),
    F64(&'a [f64]),
    Str(&'a [StringView], &'a [BufferBacking<'a>]),
    Bool(&'a [u8]),
    F64Arith(&'a [f64], DirectArith, f64),
    I64Arith(&'a [i64], DirectArith, i64),
    Lit(&'a [u8], bool),
    GenericCol(&'a ColumnVector<'a>),
    GenericArith(&'a ColumnVector<'a>, DirectArith, DirectNum),
}

#[cfg(feature = "lang-jq")]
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
        Self::GenericCol(col)
    }

    fn from_expr(
        batch: &'a VectorBatch<'a>,
        expr: &'a DirectProjExpr,
    ) -> Result<Self, EngineError> {
        let get_col = |ci: usize| {
            batch.columns.get(ci).ok_or(EngineError::ColumnOutOfBounds {
                index: ci,
                num_columns: batch.columns.len(),
            })
        };
        match expr {
            DirectProjExpr::Col(ci) => Ok(Self::from_col(get_col(*ci)?)),
            DirectProjExpr::LitBytes { bytes, truthy } => Ok(Self::Lit(bytes, *truthy)),
            DirectProjExpr::Arith { col: ci, op, k } => {
                let col = get_col(*ci)?;
                if col.validity().is_none() && col.absent().is_none() {
                    match (&col.data, *k) {
                        (ColumnData::FlatF64(v), DirectNum::I64(kv)) => {
                            return Ok(Self::F64Arith(v, *op, kv as f64));
                        }
                        (ColumnData::FlatF64(v), DirectNum::F64(kv)) => {
                            return Ok(Self::F64Arith(v, *op, kv));
                        }
                        (ColumnData::FlatI64(v), DirectNum::I64(kv)) => {
                            return Ok(Self::I64Arith(v, *op, kv));
                        }
                        _ => {}
                    }
                }
                Ok(Self::GenericArith(col, *op, *k))
            }
        }
    }

    #[inline(always)]
    fn write_row(&self, phys: usize, out: &mut Vec<u8>) -> Result<(), EngineError> {
        match self {
            Self::I64(v) => write_i64_fast(v[phys], out),
            Self::F64(v) => write_f64_jq(v[phys], out),
            Self::Str(views, bufs) => write_json_escaped_str_fast(views[phys].as_bytes(bufs), out),
            Self::Bool(v) => out.extend_from_slice(if v[phys] != 0 { b"true" } else { b"false" }),
            Self::F64Arith(v, op, k) => write_f64_jq(op.apply_f64(v[phys], *k), out),
            Self::I64Arith(v, op, k) => {
                write_i64_fast(op.apply_i64(v[phys], *k).ok_or(EngineError::Overflow)?, out);
            }
            Self::Lit(bytes, _) => out.extend_from_slice(bytes),
            Self::GenericCol(col) => write_col_value_jq(col, phys, out),
            Self::GenericArith(col, op, k) => write_direct_arith_fallback(col, *op, *k, phys, out)?,
        }
        Ok(())
    }

    fn is_truthy(&self, phys: usize) -> bool {
        match self {
            Self::Bool(v) => v[phys] != 0,
            Self::Lit(_, truthy) => *truthy,
            Self::GenericCol(col) => col_row_is_truthy(col, phys),
            _ => true,
        }
    }
}

#[cfg(feature = "lang-jq")]
fn write_direct_arith_fallback(
    col: &ColumnVector<'_>,
    op: DirectArith,
    k: DirectNum,
    phys: usize,
    out: &mut Vec<u8>,
) -> Result<(), EngineError> {
    let sc = if !col.is_valid(phys) || col.is_absent(phys) {
        ScalarValue::Null
    } else {
        col.slice_row_typed_scalar(phys)
    };
    let lhs = match sc {
        ScalarValue::Null | ScalarValue::Absent if matches!(op, DirectArith::Add) => {
            match k {
                DirectNum::I64(kv) => write_i64_fast(kv, out),
                DirectNum::F64(kv) => write_f64_jq(kv, out),
            }
            return Ok(());
        }
        ScalarValue::Int64(v) => DirectNum::I64(v),
        ScalarValue::Int32(v) => DirectNum::I64(i64::from(v)),
        ScalarValue::Float64(v) => DirectNum::F64(v),
        _ => return Err(EngineError::Overflow),
    };
    match (lhs, k) {
        (DirectNum::I64(a), DirectNum::I64(b)) => {
            write_i64_fast(op.apply_i64(a, b).ok_or(EngineError::Overflow)?, out);
        }
        (DirectNum::F64(a), DirectNum::F64(b)) => write_f64_jq(op.apply_f64(a, b), out),
        (DirectNum::F64(a), DirectNum::I64(b)) => write_f64_jq(op.apply_f64(a, b as f64), out),
        (DirectNum::I64(a), DirectNum::F64(b)) => write_f64_jq(op.apply_f64(a as f64, b), out),
    }
    Ok(())
}

#[cfg(feature = "lang-jq")]
fn build_json_key_prefixes(names: &[String]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        let mut p = Vec::with_capacity(name.len() + 4);
        p.push(if i == 0 { b'{' } else { b',' });
        write_json_escaped_str_fast(name.as_bytes(), &mut p);
        p.push(b':');
        out.push(p);
    }
    out
}

#[cfg(all(feature = "lang-jq", feature = "engine-peg"))]
fn format_batch_json_regex_into(
    batch: &VectorBatch<'_>,
    regex_filters: &mut [(usize, CompiledHybridRegex, RegexScratch)],
    prefixes: &[Vec<u8>],
    direct_fields: Option<&[DirectProjExpr]>,
    is_obj_out: bool,
    buf: &mut Vec<u8>,
) -> Result<(u64, Option<bool>), EngineError> {
    let n = batch.len();
    if n == 0 {
        return Ok((0, None));
    }
    let mut str_cols: Vec<(&[StringView], &[BufferBacking<'_>])> =
        Vec::with_capacity(regex_filters.len());
    for (col_idx, _, _) in regex_filters.iter() {
        let col = batch
            .columns
            .get(*col_idx)
            .ok_or(EngineError::ColumnOutOfBounds {
                index: *col_idx,
                num_columns: batch.columns.len(),
            })?;
        if col.logical_type != LogicalType::Utf8 || !col.is_fast_all_valid() {
            return Err(EngineError::TypeMismatch(
                "cannot be matched, as it is not a string",
            ));
        }
        let ColumnData::StringView { views, buffers } = &col.data else {
            return Err(EngineError::TypeMismatch(
                "cannot be matched, as it is not a string",
            ));
        };
        str_cols.push((views.as_slice(), buffers.as_slice()));
    }
    let readers: Vec<DirectColReader<'_>> = match direct_fields {
        Some(fields) => fields
            .iter()
            .map(|e| DirectColReader::from_expr(batch, e))
            .collect::<Result<Vec<_>, _>>()?,
        None => batch
            .columns
            .iter()
            .map(DirectColReader::from_col)
            .collect(),
    };
    let sel = batch.sel.as_deref();
    let mut matched = 0u64;
    let mut last_phys = 0usize;

    if !is_obj_out {
        let Some(reader) = readers.first() else {
            return Ok((0, None));
        };
        if regex_filters.len() == 1 {
            let (views, bufs) = str_cols[0];
            let (_, ref re, ref mut scratch) = regex_filters[0];
            let finder = re.finder();
            match sel {
                None => {
                    for (phys, sv) in views.iter().take(n).enumerate() {
                        if re.is_match_with(finder.as_ref(), sv.as_bytes(bufs), scratch) {
                            reader.write_row(phys, buf)?;
                            buf.push(b'\n');
                            matched += 1;
                            last_phys = phys;
                        }
                    }
                }
                Some(s) => {
                    for &p in s {
                        let phys = p as usize;
                        if re.is_match_with(finder.as_ref(), views[phys].as_bytes(bufs), scratch) {
                            reader.write_row(phys, buf)?;
                            buf.push(b'\n');
                            matched += 1;
                            last_phys = phys;
                        }
                    }
                }
            }
        } else {
            for r in 0..n {
                let phys = sel.map_or(r, |s| s[r] as usize);
                let mut ok = true;
                for ((views, bufs), (_, re, scratch)) in
                    str_cols.iter().zip(regex_filters.iter_mut())
                {
                    let finder = re.finder();
                    if !re.is_match_with(finder.as_ref(), views[phys].as_bytes(bufs), scratch) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    reader.write_row(phys, buf)?;
                    buf.push(b'\n');
                    matched += 1;
                    last_phys = phys;
                }
            }
        }
        return Ok((matched, (matched > 0).then(|| reader.is_truthy(last_phys))));
    }

    let ncols = readers.len();
    for r in 0..n {
        let phys = sel.map_or(r, |s| s[r] as usize);
        let mut ok = true;
        for ((views, bufs), (_, re, scratch)) in str_cols.iter().zip(regex_filters.iter_mut()) {
            let finder = re.finder();
            if !re.is_match_with(finder.as_ref(), views[phys].as_bytes(bufs), scratch) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        if ncols == 0 {
            buf.extend_from_slice(b"{}\n");
        } else if prefixes.len() == ncols {
            for (p, reader) in prefixes.iter().zip(&readers) {
                buf.extend_from_slice(p);
                reader.write_row(phys, buf)?;
            }
            buf.extend_from_slice(b"}\n");
        } else {
            for (ci, reader) in readers.iter().enumerate() {
                if let Some(p) = prefixes.get(ci) {
                    buf.extend_from_slice(p);
                } else {
                    buf.push(if ci == 0 { b'{' } else { b',' });
                    let fallback = alloc::format!("col_{ci}");
                    write_json_escaped_str_fast(fallback.as_bytes(), buf);
                    buf.push(b':');
                }
                reader.write_row(phys, buf)?;
            }
            buf.extend_from_slice(b"}\n");
        }
        matched += 1;
    }
    Ok((matched, (matched > 0).then_some(true)))
}

#[cfg(feature = "lang-jq")]
fn format_batch_json_into(
    batch: &VectorBatch<'_>,
    prefixes: &[Vec<u8>],
    direct_fields: Option<&[DirectProjExpr]>,
    is_obj_out: bool,
    buf: &mut Vec<u8>,
) -> Result<Option<bool>, EngineError> {
    let n = batch.len();
    if n == 0 {
        return Ok(None);
    }
    let readers: Vec<DirectColReader<'_>> = match direct_fields {
        Some(fields) => fields
            .iter()
            .map(|e| DirectColReader::from_expr(batch, e))
            .collect::<Result<Vec<_>, _>>()?,
        None => batch
            .columns
            .iter()
            .map(DirectColReader::from_col)
            .collect(),
    };
    let ncols = readers.len();
    let sel = batch.sel.as_deref();
    if !is_obj_out {
        buf.reserve(n.saturating_mul(20));
        let Some(reader) = readers.first() else {
            return Ok(None);
        };
        for r in 0..n {
            let phys = sel.map_or(r, |s| s[r] as usize);
            reader.write_row(phys, buf)?;
            buf.push(b'\n');
        }
        let last_phys = sel.map_or(n - 1, |s| s[n - 1] as usize);
        return Ok(Some(reader.is_truthy(last_phys)));
    }

    if ncols == 0 {
        buf.reserve(n.saturating_mul(3));
        for _ in 0..n {
            buf.extend_from_slice(b"{}\n");
        }
        return Ok(Some(true));
    }

    let prefix_sum: usize = prefixes.iter().map(Vec::len).sum();
    buf.reserve(n.saturating_mul(prefix_sum + ncols.saturating_mul(16) + 2));

    if prefixes.len() == ncols {
        for r in 0..n {
            let phys = sel.map_or(r, |s| s[r] as usize);
            for (p, reader) in prefixes.iter().zip(&readers) {
                buf.extend_from_slice(p);
                reader.write_row(phys, buf)?;
            }
            buf.extend_from_slice(b"}\n");
        }
    } else {
        for r in 0..n {
            let phys = sel.map_or(r, |s| s[r] as usize);
            for (ci, reader) in readers.iter().enumerate() {
                if let Some(p) = prefixes.get(ci) {
                    buf.extend_from_slice(p);
                } else {
                    buf.push(if ci == 0 { b'{' } else { b',' });
                    let fallback = alloc::format!("col_{ci}");
                    write_json_escaped_str_fast(fallback.as_bytes(), buf);
                    buf.push(b':');
                }
                reader.write_row(phys, buf)?;
            }
            buf.extend_from_slice(b"}\n");
        }
    }
    Ok(Some(true))
}

#[cfg(feature = "lang-jq")]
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

#[cfg(feature = "lang-jq")]
#[inline]
fn write_col_value_jq(col: &ColumnVector<'_>, phys: usize, out: &mut Vec<u8>) {
    if !col.is_valid(phys) || col.is_absent(phys) {
        out.extend_from_slice(b"null");
        return;
    }
    match (&col.logical_type, &col.data) {
        (LogicalType::Int64, ColumnData::FlatI64(v)) => write_i64_fast(v[phys], out),
        (LogicalType::Int32, ColumnData::FlatI32(v)) => write_i64_fast(i64::from(v[phys]), out),
        (LogicalType::Float64, ColumnData::FlatF64(v)) => write_f64_jq(v[phys], out),
        (LogicalType::Bool, ColumnData::FlatBool(v)) => {
            out.extend_from_slice(if v[phys] != 0 { b"true" } else { b"false" });
        }
        (LogicalType::Utf8, ColumnData::StringView { views, buffers }) => {
            write_json_escaped_str_fast(views[phys].as_bytes(buffers.as_slice()), out);
        }
        (LogicalType::Null, _) => out.extend_from_slice(b"null"),
        (_, ColumnData::Constant { value, .. }) => write_scalar_jq(value, out),
        (_, ColumnData::Dictionary { keys, values }) => {
            write_col_value_jq(values, keys.get(phys), out);
        }
        _ => write_scalar_jq(&col.slice_row_typed_scalar(phys), out),
    }
}

#[cfg(feature = "lang-jq")]
const MAX_JQ_WRITE_DEPTH: usize = 512;

#[cfg(feature = "lang-jq")]
fn write_scalar_jq(val: &ScalarValue, out: &mut Vec<u8>) {
    write_scalar_jq_depth(val, out, 0);
}

#[cfg(feature = "lang-jq")]
fn write_scalar_jq_depth(val: &ScalarValue, out: &mut Vec<u8>, depth: usize) {
    if depth >= MAX_JQ_WRITE_DEPTH {
        out.extend_from_slice(b"null");
        return;
    }
    match val {
        ScalarValue::Null | ScalarValue::Absent => out.extend_from_slice(b"null"),
        ScalarValue::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        ScalarValue::Int32(v) => write_i64_fast(i64::from(*v), out),
        ScalarValue::Int64(v) => write_i64_fast(*v, out),
        ScalarValue::UInt64(v) => write_u64_fast(*v, out),
        ScalarValue::Int128(v) => {
            let _ = core::fmt::Write::write_fmt(&mut ByteBufFmt(out), format_args!("{v}"));
        }
        ScalarValue::Float64(f) => write_f64_jq(*f, out),
        ScalarValue::Utf8(s) => write_json_escaped_str_fast(s.as_bytes(), out),
        ScalarValue::Binary(_) | ScalarValue::Date32(_) | ScalarValue::Timestamp64 { .. } => {
            let mut s = String::new();
            match val {
                ScalarValue::Binary(b) => encode_base64_std(b, &mut s),
                ScalarValue::Date32(d) => format_date32(*d, &mut s),
                ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
                    format_timestamp64(*ticks, *unit, *tz_id, &mut s);
                }
                _ => unreachable!(),
            }
            write_json_escaped_str_fast(s.as_bytes(), out);
        }
        ScalarValue::Decimal128 { value, scale, .. } => {
            let mut s = String::new();
            format_decimal128(*value, *scale, &mut s);
            out.extend_from_slice(s.as_bytes());
        }
        ScalarValue::List(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_scalar_jq_depth(item, out, depth + 1);
            }
            out.push(b']');
        }
        ScalarValue::Struct(fields) => {
            out.push(b'{');
            for (i, (k, v)) in fields.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_json_escaped_str_fast(k.as_bytes(), out);
                out.push(b':');
                write_scalar_jq_depth(v, out, depth + 1);
            }
            out.push(b'}');
        }
        ScalarValue::Variant(raw) => {
            if let Some((meta, val_bytes)) = crate::model::columnar::decode_variant_framed(raw)
                && let Some(vref) = crate::model::columnar::VariantRef::decode(meta, val_bytes)
            {
                write_variant_ref_jq(vref, out, depth + 1);
            } else {
                out.extend_from_slice(b"null");
            }
        }
    }
}

#[cfg(feature = "lang-jq")]
fn write_variant_ref_jq(
    vref: crate::model::columnar::VariantRef<'_>,
    out: &mut Vec<u8>,
    depth: usize,
) {
    use crate::model::columnar::VariantRef;
    if depth >= MAX_JQ_WRITE_DEPTH {
        out.extend_from_slice(b"null");
        return;
    }
    match vref {
        VariantRef::Null => out.extend_from_slice(b"null"),
        VariantRef::Bool(b) => out.extend_from_slice(if b { b"true" } else { b"false" }),
        VariantRef::Int8(v) => write_i64_fast(i64::from(v), out),
        VariantRef::Int16(v) => write_i64_fast(i64::from(v), out),
        VariantRef::Int32(v) => write_i64_fast(i64::from(v), out),
        VariantRef::Int64(v) => write_i64_fast(v, out),
        VariantRef::Float64(f) => write_f64_jq(f, out),
        VariantRef::Decimal4 { value, scale } => {
            let mut s = String::new();
            format_decimal128(i128::from(value), scale, &mut s);
            out.extend_from_slice(s.as_bytes());
        }
        VariantRef::Decimal8 { value, scale } => {
            let mut s = String::new();
            format_decimal128(i128::from(value), scale, &mut s);
            out.extend_from_slice(s.as_bytes());
        }
        VariantRef::Decimal16 { value, scale } => {
            let mut s = String::new();
            format_decimal128(value, scale, &mut s);
            out.extend_from_slice(s.as_bytes());
        }
        VariantRef::Date32(d) => {
            let mut s = String::new();
            format_date32(d, &mut s);
            write_json_escaped_str_fast(s.as_bytes(), out);
        }
        VariantRef::Timestamp64 { ticks, tz_id, unit } => {
            let mut s = String::new();
            format_timestamp64(ticks, unit, tz_id, &mut s);
            write_json_escaped_str_fast(s.as_bytes(), out);
        }
        VariantRef::Str(bytes) => write_json_escaped_str_fast(bytes, out),
        VariantRef::Binary(bytes) => {
            let mut s = String::new();
            encode_base64_std(bytes, &mut s);
            write_json_escaped_str_fast(s.as_bytes(), out);
        }
        VariantRef::Array(arr) => {
            out.push(b'[');
            for i in 0..arr.len() {
                if i > 0 {
                    out.push(b',');
                }
                if let Some(elem) = arr.get(i) {
                    write_variant_ref_jq(elem, out, depth + 1);
                } else {
                    out.extend_from_slice(b"null");
                }
            }
            out.push(b']');
        }
        VariantRef::Object(obj) => {
            out.push(b'{');
            let mut wrote = false;
            for i in 0..obj.len() {
                if let Some((k, v)) = obj.get_at(i) {
                    if wrote {
                        out.push(b',');
                    }
                    wrote = true;
                    write_json_escaped_str_fast(k, out);
                    out.push(b':');
                    write_variant_ref_jq(v, out, depth + 1);
                }
            }
            out.push(b'}');
        }
    }
}

#[cfg(feature = "lang-jq")]
struct ByteBufFmt<'a>(&'a mut Vec<u8>);

#[cfg(feature = "lang-jq")]
impl core::fmt::Write for ByteBufFmt<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

#[cfg(feature = "lang-jq")]
#[inline]
fn write_u64_fast(mut n: u64, out: &mut Vec<u8>) {
    const DIGITS: &[u8; 200] = b"\
        0001020304050607080910111213141516171819\
        2021222324252627282930313233343536373839\
        4041424344454647484950515253545556575859\
        6061626364656667686970717273747576777879\
        8081828384858687888990919293949596979899";
    let mut tmp = [0u8; 20];
    let mut pos = 20usize;
    while n >= 100 {
        let d = ((n % 100) as usize) * 2;
        n /= 100;
        pos -= 2;
        tmp[pos] = DIGITS[d];
        tmp[pos + 1] = DIGITS[d + 1];
    }
    if n < 10 {
        pos -= 1;
        tmp[pos] = b'0' + (n as u8);
    } else {
        let d = (n as usize) * 2;
        pos -= 2;
        tmp[pos] = DIGITS[d];
        tmp[pos + 1] = DIGITS[d + 1];
    }
    out.extend_from_slice(&tmp[pos..]);
}

#[cfg(feature = "lang-jq")]
#[inline]
fn write_i64_fast(v: i64, out: &mut Vec<u8>) {
    if v < 0 {
        out.push(b'-');
    }
    write_u64_fast(v.unsigned_abs(), out);
}

#[cfg(feature = "lang-jq")]
#[inline]
fn write_f64_jq(f: f64, out: &mut Vec<u8>) {
    if !f.is_finite() {
        out.extend_from_slice(b"null");
    } else if f == 0.0 {
        out.push(b'0');
    } else {
        let abs = libm::fabs(f);
        if abs < 9_007_199_254_740_992.0 && libm::trunc(f) == f {
            write_i64_fast(f as i64, out);
        } else if !(1e-4..1e21).contains(&abs) {
            let start = out.len();
            let _ = core::fmt::Write::write_fmt(&mut ByteBufFmt(out), format_args!("{f:e}"));
            if let Some(rel) = out[start..].iter().position(|&b| b == b'e') {
                let e_idx = start + rel;
                if out.get(e_idx + 1).is_some_and(|&b| b != b'-') {
                    out.insert(e_idx + 1, b'+');
                }
            }
        } else {
            let _ = core::fmt::Write::write_fmt(&mut ByteBufFmt(out), format_args!("{f}"));
        }
    }
}

#[cfg(feature = "lang-jq")]
#[inline]
fn write_json_escaped_str_fast(s: &[u8], out: &mut Vec<u8>) {
    out.push(b'"');
    let mut start = 0usize;
    let mut i = 0usize;
    while i < s.len() {
        let c = s[i];
        if c >= 0x20 && c != b'"' && c != b'\\' {
            i += 1;
            continue;
        }
        if start < i {
            out.extend_from_slice(&s[start..i]);
        }
        match c {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            _ => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(c >> 4) as usize],
                    HEX[(c & 0xF) as usize],
                ]);
            }
        }
        i += 1;
        start = i;
    }
    if start < s.len() {
        out.extend_from_slice(&s[start..]);
    }
    out.push(b'"');
}

#[cfg(feature = "lang-jq")]
fn batch_row_to_struct(b: &OwnedBatch, phys: usize, names: &[String]) -> ScalarValue {
    ScalarValue::Struct(
        b.columns
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_absent(phys))
            .map(|(ci, c)| {
                (
                    col_name(names, ci).into_boxed_str(),
                    c.slice_row_typed_scalar(phys),
                )
            })
            .collect(),
    )
}

#[cfg(feature = "lang-jq")]
fn col_has_any_null(col: &ColumnVector<'_>) -> bool {
    col.validity().is_some_and(|bm| bm.count_nulls() > 0)
        || col.absent().is_some_and(|bm| bm.count_valid() > 0)
        || matches!(
            col.data,
            ColumnData::Constant {
                value: ScalarValue::Null,
                ..
            }
        )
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

#[cfg(feature = "lang-jq")]
fn outcome_to_result(
    out: JqRunOutcome,
    store: &VmStore<'_>,
    used_hybrid: bool,
    cfg: JqRunConfig,
    cancel: Option<&dyn CancelToken>,
) -> JqQueryResult {
    let (byte_lim, work_lim) = (wire_byte_limit(cfg), wire_work_limit(cfg));
    let mut values = Vec::with_capacity(out.outputs.len());
    let mut error = out.error;
    let mut exit_code = out.exit_code;
    for h in out.outputs {
        match handle_to_scalar_checked(h, store, byte_lim, work_lim, cancel) {
            Ok(v) => values.push(v),
            Err(msg) => {
                if error.is_none() {
                    let e = wire_limit_err(msg, cancel);
                    exit_code = e.exit_code;
                    error = Some(e);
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

#[cfg(all(test, feature = "lang-jq"))]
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
        write_scalar_jq(&variant_sc, &mut out);
        let text = core::str::from_utf8(&out).unwrap();
        assert!(text.contains("\"a\":1"), "{text}");
        assert!(text.contains("\"n\":{\"k\":42}"), "{text}");
        assert!(text.contains("\"arr\":[1,\"two\",{\"x\":true}]"), "{text}");
    }
}
