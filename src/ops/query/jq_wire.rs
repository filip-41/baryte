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
    let (byte_lim, work_lim) = (wire_byte_limit(cfg), wire_work_limit(cfg));
    macro_rules! step_row {
        ($row_h:expr) => {{
            let out = session.eval_row($row_h, &mut store, cfg, &mut hooks);
            for h in out.outputs {
                match handle_to_scalar_checked(h, &store, byte_lim, work_lim, cancel) {
                    Ok(v) => out_values.push(v),
                    Err(msg) => {
                        let err = wire_limit_err(msg, cancel);
                        return Ok((err.exit_code, Some(err)));
                    }
                }
            }
            if let Some(err) = out.error {
                return Ok((err.exit_code, Some(err)));
            }
            if out.halted {
                return Ok((out.exit_code, None));
            }
            if store.scratch_bytes() >= store.compaction_threshold_bytes {
                store.compact_if_needed_with_visitor(true, |visit| {
                    session.visit_cached_roots(&mut *visit);
                    hooks.vars.values_mut().for_each(&mut *visit);
                    col_keys.iter_mut().for_each(&mut *visit);
                });
            }
        }};
    }
    if batches.is_empty() {
        if emit_on_empty {
            step_row!(VH::NULL);
        }
    } else {
        for batch in batches {
            let row_as_obj = as_obj.unwrap_or(batch.columns.len() > 1);
            if row_as_obj && col_keys.len() != batch.columns.len() {
                col_keys = intern_col_keys(col_names, batch.columns.len(), &mut store);
            }
            for r in 0..batch.len() {
                if cancel.is_some_and(CancelToken::is_cancelled) {
                    return Err(QueryError::Engine(crate::engine::EngineError::Cancelled));
                }
                let phys = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                let row_h = if row_as_obj {
                    batch_row_to_handle_obj(batch, phys, &col_keys, &mut store)
                } else {
                    store.from_column_row(&batch.columns[0], phys)
                };
                step_row!(row_h);
            }
        }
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
    let compiled = compile_jq_with_options(
        body,
        &JqCompileOptions {
            variables: &vars,
            ..JqCompileOptions::default()
        },
    )
    .map_err(|e| QueryError::Embed(alloc::format!("{e}")))?;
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
    /// Creates a new [`RegistryEmbedHook`] backed by `registry`.
    #[must_use]
    pub const fn new(registry: &'a EmbedRegistry) -> Self {
        Self {
            registry,
            engine: None,
            embed_depth: 0,
            cfg: DEFAULT_WIRE_CFG,
            clock: None,
            cancel: None,
        }
    }

    pub(super) const fn from_engine(engine: &'a QueryEngine) -> Self {
        Self {
            registry: &engine.embeds,
            engine: Some(engine),
            embed_depth: 0,
            cfg: DEFAULT_WIRE_CFG,
            clock: None,
            cancel: None,
        }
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
            let compiled = compile_jq_with_options(
                &spec.body,
                &JqCompileOptions {
                    variables: &vnames,
                    ..JqCompileOptions::default()
                },
            )
            .map_err(|e| alloc::format!("{e}"))?;
            let mut nested = RegistryEmbedHook {
                registry: self.registry,
                engine: self.engine,
                embed_depth: self.embed_depth + 1,
                cfg: self.cfg,
                clock: self.clock,
                cancel: self.cancel,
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
                        if joined.len().saturating_add(part.len()) > str_lim {
                            return Err(String::from("embed text exceeds memory limit"));
                        }
                        joined.push_str(&part);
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
                ScalarValue::Utf8(s) => {
                    if text.len().saturating_add(s.len()) > str_lim {
                        return Err(String::from("embed text exceeds memory limit"));
                    }
                    text.push_str(s);
                }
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

        let mut run_loop = |active_hooks: &mut JqRuntimeHooks<'_>| -> JqStreamOutcome {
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
                        if matches!(err, WriteError::Io(IoError::BrokenPipe)) {
                            return JqStreamOutcome {
                                emitted,
                                last_truthy,
                                exit_code: 0,
                                halted: true,
                                broken_pipe: true,
                                used_hybrid_prefix: false,
                                error: None,
                            };
                        }
                        let msg = alloc::format!("{err}");
                        return JqStreamOutcome {
                            emitted,
                            last_truthy,
                            exit_code: crate::ir::JqExitCode::Runtime.code(),
                            halted: false,
                            broken_pipe: false,
                            used_hybrid_prefix: false,
                            error: Some(JqEvalError {
                                kind: JqEvalErrorKind::Runtime,
                                message: msg,
                                exit_code: crate::ir::JqExitCode::Runtime.code(),
                            }),
                        };
                    }
                }
                match step {
                    Ok(YieldStop::BatchFull) => {
                        if !session.has_live_forks() {
                            break;
                        }
                    }
                    Ok(YieldStop::RowDone) => break,
                    Err(err) => {
                        if let JqEvalErrorKind::Halt(code) = err.kind {
                            let report_err = (code != 0 && !err.message.is_empty()).then_some(err);
                            return JqStreamOutcome {
                                emitted,
                                last_truthy,
                                exit_code: code,
                                halted: true,
                                broken_pipe: false,
                                used_hybrid_prefix: false,
                                error: report_err,
                            };
                        }
                        let code = err.exit_code;
                        return JqStreamOutcome {
                            emitted,
                            last_truthy,
                            exit_code: code,
                            halted: false,
                            broken_pipe: false,
                            used_hybrid_prefix: false,
                            error: Some(err),
                        };
                    }
                }
            }
            let exit_code = if cfg.exit_status {
                match last_truthy {
                    None => crate::ir::JqExitCode::NoOutput.code(),
                    Some(false) => crate::ir::JqExitCode::FalseOrNull.code(),
                    Some(true) => crate::ir::JqExitCode::Ok.code(),
                }
            } else {
                crate::ir::JqExitCode::Ok.code()
            };
            JqStreamOutcome {
                emitted,
                last_truthy,
                exit_code,
                halted: false,
                broken_pipe: false,
                used_hybrid_prefix: false,
                error: None,
            }
        };

        if hooks.embed_hook.is_none() {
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
                modulemeta_hook: hooks.modulemeta_hook,
                debug_out: core::mem::take(&mut hooks.debug_out),
            };
            let out = run_loop(&mut scoped);
            hooks.env = scoped.env;
            hooks.vars = scoped.vars;
            hooks.extra_inputs = scoped.extra_inputs;
            hooks.input_filename = scoped.input_filename;
            hooks.input_line_number = scoped.input_line_number;
            hooks.debug_out = scoped.debug_out;
            out
        } else {
            run_loop(hooks)
        }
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
        let src = self
            .primary
            .as_ref()
            .ok_or(QueryError::Engine(EngineError::InvalidPlan(
                "query_jq_table requires a registered primary TableSource",
            )))?;
        let src_cols: Vec<_> = src
            .table_schema()
            .columns
            .iter()
            .map(|c| (c.name.clone(), c.logical_type.clone()))
            .collect();

        let mut all_values: Vec<ScalarValue> = Vec::new();
        if let Some((hybrid, (plan, out_names, _, is_obj_out))) = compiled
            .hybrid
            .as_ref()
            .and_then(|h| h.prefix.build_plan_arena(&src_cols).map(|p| (h, p)))
            && let Some(cur) = self.run_hybrid_collect(
                src.as_ref(),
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

        let mut batches = src.scan(None, &[], exec, cancel)?;
        batches.sort_by_key(|b| (b.batch_seq, b.batch_sub_seq));
        let col_names: Vec<String> = src_cols.into_iter().map(|(n, _)| n).collect();
        if compiled
            .hybrid
            .as_ref()
            .is_some_and(|h| h.prefix.iterates_root)
        {
            let mut store = VmStore::new(b"");
            let khs = intern_col_keys(&col_names, col_names.len(), &mut store);
            let rows = batches
                .iter()
                .flat_map(|b| {
                    (0..b.len()).map(move |r| (b, b.sel.as_ref().map_or(r, |s| s[r] as usize)))
                })
                .map(|(b, phys)| batch_row_to_handle_obj(b, phys, &khs, &mut store))
                .collect();
            let root = store.alloc_array(rows);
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

    /// Executes a compiled jq query over this engine's primary [`super::TableSource`] and streams
    /// compact newline-delimited JSON directly to `out` without materializing intermediate
    /// [`ScalarValue`] rows.
    ///
    /// When the 3-step compile-time hybrid prefix covers the full query, scanning, filtering,
    /// projection, and compact JSON serialization run in parallel across `exec` into per-worker
    /// byte slabs drained in deterministic `BatchSeq` order. Any schema drift, null-guard
    /// violation, or integer overflow aborts before writing to `out` and transparently falls back
    /// to pure jq VM execution.
    pub fn query_jq_table_into_json(
        &self,
        compiled: &CompiledJq,
        cfg: JqRunConfig,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
        out: &mut dyn ByteWrite,
    ) -> Result<JqStreamOutcome, QueryError> {
        let src = self
            .primary
            .as_ref()
            .ok_or(QueryError::Engine(EngineError::InvalidPlan(
                "query_jq_table_into_json requires a registered primary TableSource",
            )))?;
        let src_cols: Vec<_> = src
            .table_schema()
            .columns
            .iter()
            .map(|c| (c.name.clone(), c.logical_type.clone()))
            .collect();

        if let Some((hybrid, (plan, out_names, _, is_obj_out))) = compiled
            .hybrid
            .as_ref()
            .and_then(|h| h.prefix.build_plan_arena(&src_cols).map(|p| (h, p)))
        {
            if hybrid.residual_tail.is_none() {
                if let Some(payload) = self.run_hybrid_json(
                    src.as_ref(),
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
                            return Ok(write_io_err_outcome(
                                err,
                                payload.emitted,
                                payload.last_truthy,
                                true,
                            ));
                        }
                    }
                    let exit_code = compute_stream_exit_code(
                        payload.emitted,
                        payload.last_truthy,
                        cfg.exit_status,
                    );
                    return Ok(JqStreamOutcome {
                        emitted: payload.emitted,
                        last_truthy: payload.last_truthy,
                        exit_code,
                        halted: false,
                        broken_pipe: false,
                        used_hybrid_prefix: true,
                        error: None,
                    });
                }
            } else if let Some(ref tail) = hybrid.residual_tail
                && let Some(cur) = self.run_hybrid_collect(
                    src.as_ref(),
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

        let mut batches = src.scan(None, &[], exec, cancel)?;
        batches.sort_by_key(|b| (b.batch_seq, b.batch_sub_seq));
        let col_names: Vec<String> = src_cols.into_iter().map(|(n, _)| n).collect();
        if compiled
            .hybrid
            .as_ref()
            .is_some_and(|h| h.prefix.iterates_root)
        {
            let mut store = VmStore::new(b"");
            let khs = intern_col_keys(&col_names, col_names.len(), &mut store);
            let rows = batches
                .iter()
                .flat_map(|b| {
                    (0..b.len()).map(move |r| (b, b.sel.as_ref().map_or(r, |s| s[r] as usize)))
                })
                .map(|(b, phys)| batch_row_to_handle_obj(b, phys, &khs, &mut store))
                .collect();
            let root = store.alloc_array(rows);
            let mut session = JqSession::new(&compiled.program);
            let mut hooks = JqRuntimeHooks {
                vars: params_to_vars(Some(self), &mut store),
                clock: Some(clock),
                cancel: Some(cancel),
                ..JqRuntimeHooks::default()
            };
            let (str_lim, work_lim) = (wire_str_limit(cfg), wire_work_limit(cfg));
            let mut line_buf = String::with_capacity(256);
            return Ok(self.eval_jq_stream(
                &mut session,
                root,
                &mut store,
                cfg,
                &mut hooks,
                64,
                |vh, st| {
                    emit_handle_json_line(
                        vh,
                        st,
                        str_lim,
                        work_lim,
                        Some(cancel),
                        &mut line_buf,
                        out,
                    )
                },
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

    fn open_hybrid_guard_source(
        &self,
        src: &dyn super::TableSource,
        extracted: &ExtractedHybridPlan,
        budget: &Arc<BudgetPool>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<(JqDriftGuardSource, Arc<AtomicBool>), QueryError> {
        let budget_acct: Arc<dyn BudgetAccount> = Arc::clone(budget) as Arc<dyn BudgetAccount>;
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
            non_null_cols: extracted.non_null_scan_cols.clone(),
            drift_detected: Arc::clone(&drift_detected),
        };
        Ok((guard_src, drift_detected))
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
        let budget = self.hybrid_budget();
        let (guard_src, drift_detected) =
            self.open_hybrid_guard_source(src, &extracted, &budget, exec, cancel)?;
        let graph = build_hybrid_graph(
            &self.options.engine,
            budget,
            extracted.exprs,
            extracted.filter,
            extracted.project,
            extracted.out_types,
            Arc::new(Sink::Collect),
        );
        match graph.execute_dag(&[&guard_src], exec, cancel, clock) {
            Ok((batches, _, _)) => Ok(Some(batches)),
            Err(EngineError::Overflow) => Ok(None),
            Err(EngineError::Cancelled)
                if drift_detected.load(Ordering::Acquire) && !cancel.is_cancelled() =>
            {
                Ok(None)
            }
            Err(e) => Err(QueryError::Engine(e)),
        }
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
        let budget = self.hybrid_budget();
        let (guard_src, drift_detected) =
            self.open_hybrid_guard_source(src, &extracted, &budget, exec, cancel)?;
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
        let (stage_project, stage_schema, direct_fields) = if let Some(fields) = fused_fields {
            (None, extracted.scan_types, Some(Arc::from(fields)))
        } else {
            (extracted.project, extracted.out_types, None)
        };
        let sink = Arc::new(JsonEmitPipelineSink::new(
            prefixes,
            direct_fields,
            is_obj_out,
        ));
        let graph = build_hybrid_graph(
            &self.options.engine,
            budget,
            extracted.exprs,
            extracted.filter,
            stage_project,
            stage_schema,
            Arc::clone(&sink) as Arc<dyn PipelineSink>,
        );
        let mut discard = DiscardBatchSink;
        match graph.execute_dag_into_sink(&[&guard_src], exec, cancel, clock, &mut discard) {
            Ok(_) => Ok(Some(sink.take_payload())),
            Err(EngineError::Overflow) => Ok(None),
            Err(EngineError::Cancelled)
                if drift_detected.load(Ordering::Acquire) && !cancel.is_cancelled() =>
            {
                Ok(None)
            }
            Err(e) => Err(QueryError::Engine(e)),
        }
    }

    fn hybrid_budget(&self) -> Arc<BudgetPool> {
        self.options.engine.budget_pool.clone().unwrap_or_else(|| {
            Arc::new(BudgetPool::new(
                self.options.engine.memory_limit,
                self.options.engine.spill_io.clone(),
            ))
        })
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
        let mut store = VmStore::new(b"");
        let vars = params_to_vars(Some(self), &mut store);
        let mut embed_hook =
            RegistryEmbedHook::from_engine(self).with_runtime(cfg, Some(clock), Some(cancel));
        let mut session = JqSession::new(program);
        let mut hooks = JqRuntimeHooks {
            vars,
            clock: Some(clock),
            cancel: Some(cancel),
            embed_hook: Some(&mut embed_hook),
            ..JqRuntimeHooks::default()
        };
        let mut col_keys: Vec<VH> = Vec::new();
        let (str_lim, work_lim) = (wire_str_limit(cfg), wire_work_limit(cfg));
        let mut line_buf = String::with_capacity(256);
        let mut emitted = 0u64;
        let mut last_truthy = None;

        for batch in batches {
            if as_obj && col_keys.len() != batch.columns.len() {
                col_keys = intern_col_keys(col_names, batch.columns.len(), &mut store);
            }
            for r in 0..batch.len() {
                if cancel.is_cancelled() {
                    return Err(QueryError::Engine(EngineError::Cancelled));
                }
                let phys = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                let row_h = if as_obj {
                    batch_row_to_handle_obj(batch, phys, &col_keys, &mut store)
                } else {
                    store.from_column_row(&batch.columns[0], phys)
                };
                let step = self.eval_jq_stream(
                    &mut session,
                    row_h,
                    &mut store,
                    cfg,
                    &mut hooks,
                    64,
                    |vh, st| {
                        emit_handle_json_line(
                            vh,
                            st,
                            str_lim,
                            work_lim,
                            Some(cancel),
                            &mut line_buf,
                            out,
                        )
                    },
                );
                emitted += step.emitted;
                if step.last_truthy.is_some() {
                    last_truthy = step.last_truthy;
                }
                if step.broken_pipe || step.halted || step.error.is_some() {
                    return Ok(JqStreamOutcome {
                        emitted,
                        last_truthy,
                        exit_code: step.exit_code,
                        halted: step.halted,
                        broken_pipe: step.broken_pipe,
                        used_hybrid_prefix: false,
                        error: step.error,
                    });
                }
                if store.scratch_bytes() >= store.compaction_threshold_bytes {
                    store.compact_if_needed_with_visitor(true, |visit| {
                        session.visit_cached_roots(&mut *visit);
                        hooks.vars.values_mut().for_each(&mut *visit);
                        col_keys.iter_mut().for_each(&mut *visit);
                    });
                }
            }
        }
        Ok(JqStreamOutcome {
            emitted,
            last_truthy,
            exit_code: compute_stream_exit_code(emitted, last_truthy, cfg.exit_status),
            halted: false,
            broken_pipe: false,
            used_hybrid_prefix: false,
            error: None,
        })
    }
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

#[cfg(feature = "lang-jq")]
fn build_hybrid_graph(
    base_cfg: &EngineConfig,
    budget: Arc<BudgetPool>,
    exprs: Arc<crate::ir::ExprArena>,
    filter: Option<ExprId>,
    project: Option<Vec<ExprId>>,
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
    non_null_cols: Vec<usize>,
    drift_detected: Arc<AtomicBool>,
}

#[cfg(feature = "lang-jq")]
struct JqDriftGuardCursor<'a> {
    inner: Box<dyn DynMorselCursor<'static> + 'a>,
    non_null_cols: &'a [usize],
    drift_detected: &'a AtomicBool,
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
        if out.outlier_mask.is_some()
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
    is_obj_out: bool,
    payload: SyncLock<Option<FormattedJsonPayload>>,
}

#[cfg(feature = "lang-jq")]
impl JsonEmitPipelineSink {
    fn new(
        prefixes: Arc<[Vec<u8>]>,
        direct_fields: Option<Arc<[DirectProjExpr]>>,
        is_obj_out: bool,
    ) -> Self {
        Self {
            prefixes,
            direct_fields,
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
        let last_t = format_batch_json_into(
            batch,
            &self.prefixes,
            self.direct_fields.as_deref(),
            self.is_obj_out,
            &mut self.buf,
        )?;
        let end = self.buf.len();
        self.res.track_add(end - start)?;
        let seq = batch.seq();
        self.spans.push((seq, start, end));
        self.emitted += batch.len() as u64;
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
        match expr {
            DirectProjExpr::Col(ci) => {
                let col = batch
                    .columns
                    .get(*ci)
                    .ok_or(EngineError::ColumnOutOfBounds {
                        index: *ci,
                        num_columns: batch.columns.len(),
                    })?;
                Ok(Self::from_col(col))
            }
            DirectProjExpr::LitBytes { bytes, truthy } => Ok(Self::Lit(bytes, *truthy)),
            DirectProjExpr::Arith { col: ci, op, k } => {
                let col = batch
                    .columns
                    .get(*ci)
                    .ok_or(EngineError::ColumnOutOfBounds {
                        index: *ci,
                        num_columns: batch.columns.len(),
                    })?;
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
    match (sc, k) {
        (ScalarValue::Null | ScalarValue::Absent, DirectNum::I64(kv))
            if matches!(op, DirectArith::Add) =>
        {
            write_i64_fast(kv, out);
        }
        (ScalarValue::Null | ScalarValue::Absent, DirectNum::F64(kv))
            if matches!(op, DirectArith::Add) =>
        {
            write_f64_jq(kv, out);
        }
        (ScalarValue::Int64(v), DirectNum::I64(kv)) => {
            write_i64_fast(op.apply_i64(v, kv).ok_or(EngineError::Overflow)?, out);
        }
        (ScalarValue::Int32(v), DirectNum::I64(kv)) => {
            write_i64_fast(
                op.apply_i64(i64::from(v), kv)
                    .ok_or(EngineError::Overflow)?,
                out,
            );
        }
        (ScalarValue::Float64(v), DirectNum::I64(kv)) => {
            write_f64_jq(op.apply_f64(v, kv as f64), out);
        }
        (ScalarValue::Float64(v), DirectNum::F64(kv)) => write_f64_jq(op.apply_f64(v, kv), out),
        (ScalarValue::Int64(v), DirectNum::F64(kv)) => {
            write_f64_jq(op.apply_f64(v as f64, kv), out);
        }
        (ScalarValue::Int32(v), DirectNum::F64(kv)) => {
            write_f64_jq(op.apply_f64(f64::from(v), kv), out);
        }
        _ => return Err(EngineError::Overflow),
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
fn write_scalar_jq(val: &ScalarValue, out: &mut Vec<u8>) {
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
        ScalarValue::Binary(b) => {
            let mut s = String::new();
            encode_base64_std(b, &mut s);
            write_json_escaped_str_fast(s.as_bytes(), out);
        }
        ScalarValue::Date32(d) => {
            let mut s = String::new();
            format_date32(*d, &mut s);
            write_json_escaped_str_fast(s.as_bytes(), out);
        }
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            let mut s = String::new();
            format_timestamp64(*ticks, *unit, *tz_id, &mut s);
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
                write_scalar_jq(item, out);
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
                write_scalar_jq(v, out);
            }
            out.push(b'}');
        }
        ScalarValue::Variant(raw) => {
            if let Some((meta, val_bytes)) = crate::model::columnar::decode_variant_framed(raw)
                && let Some(vref) = crate::model::columnar::VariantRef::decode(meta, val_bytes)
            {
                let sc = vref.to_scalar(val_bytes, true);
                write_scalar_jq(&sc, out);
            } else {
                out.extend_from_slice(b"null");
            }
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
fn emit_handle_json_line(
    vh: VH,
    st: &VmStore<'_>,
    str_lim: usize,
    work_lim: usize,
    cancel: Option<&dyn CancelToken>,
    line_buf: &mut String,
    out: &mut dyn ByteWrite,
) -> Result<(), WriteError> {
    line_buf.clear();
    write_handle_json_checked(vh, st, line_buf, str_lim, work_lim, cancel)
        .map_err(|_| WriteError::OutOfMemory)?;
    line_buf.push('\n');
    out.write_all(line_buf.as_bytes())?;
    Ok(())
}

#[cfg(feature = "lang-jq")]
fn write_io_err_outcome(
    err: IoError,
    emitted: u64,
    last_truthy: Option<bool>,
    used_hybrid_prefix: bool,
) -> JqStreamOutcome {
    if err == IoError::BrokenPipe {
        return JqStreamOutcome {
            emitted,
            last_truthy,
            exit_code: 0,
            halted: true,
            broken_pipe: true,
            used_hybrid_prefix,
            error: None,
        };
    }
    JqStreamOutcome {
        emitted,
        last_truthy,
        exit_code: crate::ir::JqExitCode::Runtime.code(),
        halted: false,
        broken_pipe: false,
        used_hybrid_prefix,
        error: Some(JqEvalError {
            kind: JqEvalErrorKind::Runtime,
            message: alloc::format!("{err}"),
            exit_code: crate::ir::JqExitCode::Runtime.code(),
        }),
    }
}

#[cfg(feature = "lang-jq")]
const fn compute_stream_exit_code(
    emitted: u64,
    last_truthy: Option<bool>,
    exit_status: bool,
) -> i32 {
    if !exit_status {
        return crate::ir::JqExitCode::Ok.code();
    }
    match last_truthy {
        None if emitted == 0 => crate::ir::JqExitCode::NoOutput.code(),
        Some(false) => crate::ir::JqExitCode::FalseOrNull.code(),
        _ => crate::ir::JqExitCode::Ok.code(),
    }
}

#[cfg(feature = "lang-jq")]
fn batch_row_to_struct(b: &OwnedBatch, phys: usize, names: &[String]) -> ScalarValue {
    ScalarValue::Struct(
        b.columns
            .iter()
            .enumerate()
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

fn compute_exit_code(values: &[ScalarValue], exit_status: bool) -> i32 {
    if !exit_status {
        return crate::ir::JqExitCode::Ok.code();
    }
    match values.last() {
        None => crate::ir::JqExitCode::NoOutput.code(),
        Some(ScalarValue::Null | ScalarValue::Bool(false)) => {
            crate::ir::JqExitCode::FalseOrNull.code()
        }
        Some(_) => crate::ir::JqExitCode::Ok.code(),
    }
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
