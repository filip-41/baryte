//! jq execution, 3-step hybrid prefix-split dispatch, and 3-mode `~lang{...}` / `~lang#{...}#`
//! embed bridge inside [`super::QueryEngine`].

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};

use crate::engine::stdlib::scalars_to_column;
use crate::engine::vm::{
    JqEmbedHook, JqEvalError, JqEvalErrorKind, JqRunConfig, JqRuntimeHooks, JqSession,
    ValueHandle as VH, ValueTag as VT, VmStore, eval_jq_program, handle_to_scalar_checked,
    write_handle_json_checked,
};
#[cfg(feature = "lang-jq")]
use crate::engine::vm::{JqRunOutcome, YieldStop, is_truthy};
#[cfg(feature = "lang-jq")]
use crate::engine::{EngineError, apply_filter_arena, apply_project_arena};
use crate::host::{CancelToken, Clock};
#[cfg(feature = "lang-jq")]
use crate::host::{Executor, IoError};
#[cfg(feature = "lang-jq")]
use crate::ir::PlanOp;
use crate::ir::{EmbedMode, JqEmbedSpec, JqProgram};
use crate::lang::is_format_tag;
#[cfg(feature = "lang-jq")]
use crate::model::columnar::{ColumnData, ColumnVector};
use crate::model::columnar::{LogicalType, OwnedBatch, ScalarValue};
#[cfg(feature = "lang-jq")]
use crate::model::write::WriteError;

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

/// Outcome returned by streaming [`QueryEngine::eval_jq_stream`].
#[cfg(feature = "lang-jq")]
#[derive(Debug, Clone)]
pub struct JqStreamOutcome {
    /// Total values emitted to the caller callback.
    pub emitted: u64,
    /// Truthiness of the last emitted value (`None` if zero values were emitted).
    pub last_truthy: Option<bool>,
    /// Classified jq exit code (`0..=5` or explicit `halt_error(n)`).
    pub exit_code: i32,
    /// `true` when execution stopped via `halt` or `halt_error(n)`.
    pub halted: bool,
    /// `true` when the output sink reported [`IoError::BrokenPipe`] and evaluation stopped early.
    pub broken_pipe: bool,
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

    /// Executes a compiled jq query over this engine's primary [`super::TableSource`].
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
        let mut batches = src.scan(None, &[], exec, cancel)?;
        batches.sort_by_key(|b| (b.batch_seq, b.batch_sub_seq));

        let mut all_values: Vec<ScalarValue> = Vec::new();
        if let Some((hybrid, (plan, out_names, _, is_obj_out))) = compiled
            .hybrid
            .as_ref()
            .and_then(|h| h.prefix.build_plan_arena(&src_cols).map(|p| (h, p)))
            && {
                let nn: Vec<_> = hybrid
                    .prefix
                    .non_null_guarded_cols
                    .iter()
                    .filter_map(|n| src_cols.iter().position(|(c, _)| c == n))
                    .collect();
                batches.iter().all(|b| {
                    b.outlier_mask.is_none()
                        && nn
                            .iter()
                            .all(|&ci| b.columns.get(ci).is_none_or(|c| !col_has_any_null(c)))
                })
            }
            && let Some(cur) = run_hybrid_prefix(
                &plan,
                if hybrid.prefix.numeric_guarded_cols.is_empty() {
                    core::mem::take(&mut batches)
                } else {
                    batches.clone()
                },
                cancel,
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
                    all_values.push(if is_obj_out {
                        batch_row_to_struct(b, r, &out_names)
                    } else {
                        b.columns[0].slice_row_typed_scalar(r)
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
}

#[cfg(feature = "lang-jq")]
fn run_hybrid_prefix(
    plan: &crate::ir::PlanArena,
    mut cur: Vec<OwnedBatch>,
    cancel: &dyn CancelToken,
) -> Result<Option<Vec<OwnedBatch>>, QueryError> {
    let mut scratch = Vec::new();
    for node in plan.nodes() {
        let mut next = Vec::with_capacity(cur.len());
        match &node.op {
            PlanOp::Filter { predicate, .. } => {
                for mut b in cur {
                    if cancel.is_cancelled() {
                        return Err(QueryError::Engine(EngineError::Cancelled));
                    }
                    match apply_filter_arena(
                        &mut b,
                        plan.exprs(),
                        *predicate,
                        node.dialect,
                        &mut scratch,
                    ) {
                        Ok(()) if !b.is_empty() => {
                            if b.sel.is_some() {
                                b.compact();
                            }
                            next.push(b);
                        }
                        Ok(()) => {}
                        Err(EngineError::Overflow) => return Ok(None),
                        Err(e) => return Err(QueryError::Engine(e)),
                    }
                }
            }
            PlanOp::Project { exprs, .. } => {
                for b in &cur {
                    if cancel.is_cancelled() {
                        return Err(QueryError::Engine(EngineError::Cancelled));
                    }
                    match apply_project_arena(b, plan.exprs(), exprs, node.dialect) {
                        Ok(p) if !p.is_empty() => next.push(p),
                        Ok(_) => {}
                        Err(EngineError::Overflow) => return Ok(None),
                        Err(e) => return Err(QueryError::Engine(e)),
                    }
                }
            }
            _ => continue,
        }
        cur = next;
    }
    Ok(Some(cur))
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
