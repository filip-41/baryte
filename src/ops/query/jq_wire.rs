//! jq execution, 3-step hybrid prefix-split dispatch, and 3-mode `~lang{...}` / `~lang#{...}#`
//! embed bridge inside [`super::QueryEngine`].

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::engine::stdlib::scalars_to_column;
#[cfg(feature = "lang-jq")]
use crate::engine::vm::JqRunOutcome;
#[cfg(all(feature = "lang-jq", feature = "fmt-json"))]
use crate::engine::vm::parse_json_strict_to_handle;
use crate::engine::vm::{
    JqEmbedHook, JqEvalError, JqRunConfig, JqRuntimeHooks, ValueHandle, VmStore, eval_jq_program,
    handle_to_json, handle_to_scalar,
};
#[cfg(feature = "lang-jq")]
use crate::engine::{EngineError, apply_filter_arena, apply_project_arena};
#[cfg(feature = "lang-jq")]
use crate::host::Executor;
use crate::host::{CancelToken, Clock};
#[cfg(feature = "lang-jq")]
use crate::ir::PlanOp;
use crate::ir::{EmbedMode, JqEmbedSpec, JqProgram};
use crate::lang::is_format_tag;
#[cfg(feature = "lang-jq")]
use crate::model::columnar::{ColumnData, ColumnVector};
use crate::model::columnar::{LogicalType, OwnedBatch, ScalarValue};

use super::{BatchTableSource, EmbedProvider, EmbedRegistry, QueryEngine, QueryError, make_batch};

#[cfg(feature = "lang-jq")]
use crate::lang::jq::{CompiledJq, JqCompileOptions, compile_jq_with_options};

/// Maximum nested cross-language embed depth (`~jq{ ~sql{ ... } }`).
const MAX_EMBED_DEPTH: usize = 16;

/// Materialized jq query result with owned [`ScalarValue`] outputs and jq exit-code status.
#[derive(Debug, Clone)]
pub struct JqQueryResult {
    /// Emitted values.
    pub values: Vec<ScalarValue>,
    /// jq exit code (`0..=5` or explicit `halt_error(n)`).
    pub exit_code: i32,
    /// `true` when the 3-step compile-time hybrid columnar prefix path executed on at least one
    /// batch (rather than pure VM fallback).
    pub used_hybrid_prefix: bool,
    /// Terminal runtime error, if any.
    pub error: Option<JqEvalError>,
}

/// Checks whether `lang` (stripping optional `:mode` suffix) is a data format tag rather than an
/// embedded query language, returning a clear [`QueryError::Embed`] guardrail error if so.
pub fn validate_embed_tag(raw_lang: &str) -> Result<(String, Option<EmbedMode>), QueryError> {
    let (base, mode) = match raw_lang.split_once(':') {
        Some((l, m)) => {
            let parsed_mode = match m.to_ascii_lowercase().as_str() {
                "scalar" => EmbedMode::Scalar,
                "table" => EmbedMode::Table,
                "text" => EmbedMode::Text,
                other => {
                    return Err(QueryError::Embed(alloc::format!(
                        "unknown embed mode ':{other}'; expected :scalar, :table, or :text"
                    )));
                }
            };
            (l.to_ascii_lowercase(), Some(parsed_mode))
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

/// Evaluates a compiled [`JqProgram`] across columnar input batches (or a single `null` when
/// `input` is empty), preserving column names, engine `$params`, and nested embed hooks.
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
    let mut results: Vec<ScalarValue> = Vec::new();
    let mut store = VmStore::new(b"");
    let cfg = JqRunConfig::default();
    let mut param_vars = BTreeMap::new();
    if let Some(eng) = engine {
        for (k, v) in &eng.params {
            param_vars.insert(k.clone(), store.from_scalar(v));
        }
    }
    let mut embed_hook = match engine {
        Some(eng) => RegistryEmbedHook::from_engine(eng),
        None => RegistryEmbedHook::new(registry),
    };
    let mut run_one = |row_val: ValueHandle, store: &mut VmStore<'_>| -> Result<(), QueryError> {
        let mut hooks = JqRuntimeHooks {
            vars: param_vars.clone(),
            clock,
            cancel,
            embed_hook: Some(&mut embed_hook),
            ..JqRuntimeHooks::default()
        };
        let out = eval_jq_program(program, row_val, store, cfg, &mut hooks);
        if let Some(err) = out.error {
            return Err(QueryError::Embed(err.message));
        }
        for h in out.outputs {
            results.push(handle_to_scalar(h, store));
        }
        Ok(())
    };
    if input.is_empty() {
        if emit_on_empty {
            run_one(ValueHandle::NULL, &mut store)?;
        }
    } else {
        for batch in input {
            for r in 0..batch.len() {
                let phys = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                let row_val = if batch.columns.len() == 1 {
                    let s = batch.columns[0].slice_row_typed_scalar(phys);
                    store.from_scalar(&s)
                } else {
                    let entries = batch
                        .columns
                        .iter()
                        .enumerate()
                        .map(|(ci, col)| {
                            let cname = in_names.get(ci).map(String::as_str).unwrap_or("");
                            let k = if cname.is_empty() {
                                store.alloc_owned_str(alloc::format!("col_{ci}").as_bytes())
                            } else {
                                store.alloc_owned_str(cname.as_bytes())
                            };
                            (k, store.from_column_row(col, phys))
                        })
                        .collect();
                    store.alloc_object(entries)
                };
                run_one(row_val, &mut store)?;
            }
        }
    }
    let out_batches = if results.is_empty() {
        Vec::new()
    } else {
        vec![make_batch(
            vec![scalars_to_column(LogicalType::Variant, &results)?],
            results.len(),
        )]
    };
    Ok((vec![String::from("value")], out_batches))
}

/// Built-in `~jq{...}` embed provider (callable from SQL `SELECT ... FROM ~jq{...}` or nested jq).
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
    let var_names: Vec<&str> = engine
        .map(|e| e.params.keys().map(String::as_str).collect())
        .unwrap_or_default();
    let opts = JqCompileOptions {
        variables: &var_names,
        ..JqCompileOptions::default()
    };
    let compiled = compile_jq_with_options(body, &opts)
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
        _lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        let builtins = EmbedRegistry::with_builtins();
        eval_jq_embed_batches(body, &[], input, None, &builtins, None, None)
    }
}

/// Built-in `~sql{...}` embed provider (callable from jq `~sql{SELECT ...}`).
pub(super) struct SqlEmbedProvider;

impl EmbedProvider for SqlEmbedProvider {
    fn eval_embed(
        &self,
        _lang: &str,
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

/// Built-in `~peg{...}` embed provider (callable from jq/SQL when `engine-peg` + `lang-peg` are on).
#[cfg(all(feature = "engine-peg", feature = "lang-peg"))]
pub(super) struct PegEmbedProvider;

#[cfg(all(feature = "engine-peg", feature = "lang-peg"))]
impl EmbedProvider for PegEmbedProvider {
    fn eval_embed(
        &self,
        _lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        let prog = crate::lang::peg::compile(body)
            .map_err(|e| QueryError::Embed(alloc::format!("{e}")))?;
        let eng = crate::engine::auto::PegEngine::new(prog)
            .map_err(|e| QueryError::Embed(alloc::format!("{e}")))?;
        let mut results = Vec::new();
        let lim = crate::engine::auto::PegLimits::default();
        let mut sc = crate::engine::auto::PegScratch::new();
        let mut eval_str = |s: &str, out: &mut Vec<ScalarValue>| -> Result<(), QueryError> {
            match eng.parse_to_tape(s.as_bytes(), true, &lim, &mut sc) {
                Ok(tr) => {
                    if !tr.tape.nodes().is_empty() {
                        out.push(super::tape_node_to_scalar(&tr.tape, 0));
                    } else if let Ok(m) = eng.parse(s.as_bytes(), true, &lim, &mut sc) {
                        out.push(ScalarValue::Utf8(String::from(&s[..m.end_pos])));
                    }
                    Ok(())
                }
                Err(crate::engine::auto::PegError::NoMatch(_)) => Ok(()),
                Err(e) => Err(QueryError::Embed(alloc::format!("{e}"))),
            }
        };
        if input.is_empty() {
            eval_str("", &mut results)?;
        } else {
            for b in input {
                if b.columns.is_empty() {
                    continue;
                }
                for r in 0..b.len() {
                    let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    if let ScalarValue::Utf8(s) = b.columns[0].slice_row_typed_scalar(phys) {
                        eval_str(&s, &mut results)?;
                    }
                }
            }
        }
        let batches = if results.is_empty() {
            Vec::new()
        } else {
            vec![make_batch(
                vec![scalars_to_column(LogicalType::Variant, &results)?],
                results.len(),
            )]
        };
        Ok((vec![String::from("match")], batches))
    }
}

/// Bridges `JqEmbedHook` inside `engine::vm` to [`EmbedRegistry`] with full 3-mode
/// (`Scalar` / `Table` / `Text`) materialization and `~format` guardrail enforcement.
pub struct RegistryEmbedHook<'a> {
    registry: &'a EmbedRegistry,
    engine: Option<&'a QueryEngine>,
    embed_depth: usize,
}

impl<'a> RegistryEmbedHook<'a> {
    /// Creates a new [`RegistryEmbedHook`] backed by `registry`.
    #[must_use]
    pub const fn new(registry: &'a EmbedRegistry) -> Self {
        Self {
            registry,
            engine: None,
            embed_depth: 0,
        }
    }

    pub(super) const fn from_engine(engine: &'a QueryEngine) -> Self {
        Self {
            registry: &engine.embeds,
            engine: Some(engine),
            embed_depth: 0,
        }
    }

    #[cfg(feature = "lang-jq")]
    const fn nested(&self) -> Self {
        Self {
            registry: self.registry,
            engine: self.engine,
            embed_depth: self.embed_depth + 1,
        }
    }
}

impl JqEmbedHook for RegistryEmbedHook<'_> {
    fn eval_embed(
        &mut self,
        spec: &JqEmbedSpec,
        input: ValueHandle,
        arg2: Option<ValueHandle>,
        store: &mut VmStore<'_>,
    ) -> Result<Vec<ValueHandle>, String> {
        if self.embed_depth >= MAX_EMBED_DEPTH {
            return Err(String::from("embedded query nesting depth limit exceeded"));
        }
        let (lang, _) = validate_embed_tag(&spec.lang).map_err(|e| alloc::format!("{e}"))?;

        let mut merged_params: BTreeMap<String, ScalarValue> =
            self.engine.map(|e| e.params.clone()).unwrap_or_default();
        if let Some(b_handle) = arg2 {
            match handle_to_scalar(b_handle, store) {
                ScalarValue::Struct(fields) => {
                    for (k, v) in fields {
                        merged_params.insert(String::from(k.as_ref()), v);
                    }
                }
                ScalarValue::Null => {}
                _ => return Err(String::from("embed bindings argument must be an object")),
            }
        }

        // Built-in `~sql{...}`: preserve input column names, empty-array 0-row semantics, parent
        // QueryEngine context (tables, params, options, embeds), and `arg2` bindings.
        if lang == "sql" && !self.registry.is_custom("sql") {
            let res = eval_sql_on_jq_input(
                &spec.body,
                input,
                &merged_params,
                self.engine,
                self.registry,
                store,
            )?;
            return Ok(project_embed_mode(
                spec.mode,
                &res.column_names,
                &res.batches,
                store,
            ));
        }

        // Built-in `~jq{...}`: pass exact `ValueHandle` directly (avoiding JSON injection on raw
        // string inputs like `"123" | ~jq{ type }`), propagate `arg2` bindings + nested embeds.
        #[cfg(feature = "lang-jq")]
        if lang == "jq" && !self.registry.is_custom("jq") {
            let var_names: Vec<&str> = merged_params.keys().map(String::as_str).collect();
            let opts = JqCompileOptions {
                variables: &var_names,
                ..JqCompileOptions::default()
            };
            let compiled =
                compile_jq_with_options(&spec.body, &opts).map_err(|e| alloc::format!("{e}"))?;
            let mut nested_hook = self.nested();
            let mut hooks = JqRuntimeHooks {
                embed_hook: Some(&mut nested_hook),
                ..JqRuntimeHooks::default()
            };
            for (k, v) in &merged_params {
                hooks.vars.insert(k.clone(), store.from_scalar(v));
            }
            let out = eval_jq_program(
                &compiled.program,
                input,
                store,
                JqRunConfig::default(),
                &mut hooks,
            );
            if let Some(err) = out.error {
                return Err(err.message);
            }
            return Ok(match spec.mode {
                EmbedMode::Scalar => out.outputs,
                EmbedMode::Table => vec![store.alloc_array(out.outputs)],
                EmbedMode::Text => {
                    let mut text = String::new();
                    for (idx, h) in out.outputs.into_iter().enumerate() {
                        if idx > 0 {
                            text.push('\n');
                        }
                        if matches!(
                            h.tag(),
                            crate::engine::vm::ValueTag::StrInline
                                | crate::engine::vm::ValueTag::StrSpan
                        ) {
                            text.push_str(&String::from_utf8_lossy(store.str_bytes(&h)));
                        } else {
                            text.push_str(&handle_to_json(h, store));
                        }
                    }
                    vec![store.alloc_owned_str(text.as_bytes())]
                }
            });
        }

        let Some(provider) = self.registry.get(&lang) else {
            return Err(alloc::format!(
                "no embed provider registered for '~{lang}{{...}}'"
            ));
        };

        // Feed input as a 1-row UTF-8 batch (JSON text for structured values, raw text for strings).
        let input_text = if matches!(
            input.tag(),
            crate::engine::vm::ValueTag::StrInline | crate::engine::vm::ValueTag::StrSpan
        ) {
            String::from_utf8_lossy(store.str_bytes(&input)).into_owned()
        } else {
            handle_to_json(input, store)
        };
        let in_col = scalars_to_column(LogicalType::Utf8, &[ScalarValue::Utf8(input_text)])
            .map_err(|e| alloc::format!("{e}"))?;
        let in_batch = make_batch(vec![in_col], 1);

        let (names, out_batches) = provider
            .eval_embed(&lang, &spec.body, &[in_batch])
            .map_err(|e| alloc::format!("{e}"))?;
        Ok(project_embed_mode(spec.mode, &names, &out_batches, store))
    }
}

fn eval_sql_on_jq_input(
    sql: &str,
    input: ValueHandle,
    params: &BTreeMap<String, ScalarValue>,
    parent: Option<&QueryEngine>,
    registry: &EmbedRegistry,
    store: &VmStore<'_>,
) -> Result<super::QueryResult, String> {
    let sc = handle_to_scalar(input, store);
    let mut eng = match parent {
        Some(pe) => QueryEngine {
            primary: None,
            tables: pe.tables.clone(),
            params: params.clone(),
            embeds: pe.embeds.clone(),
            options: pe.options.clone(),
        },
        None => QueryEngine {
            primary: None,
            tables: BTreeMap::new(),
            params: params.clone(),
            embeds: registry.clone(),
            options: super::QueryOptions::default(),
        },
    };
    match sc {
        ScalarValue::List(items) if items.is_empty() => {
            let schema =
                crate::lang::sql::TableSchema::from_pairs([("value", LogicalType::Variant)]);
            let src =
                BatchTableSource::from_rows(schema, &[]).map_err(|e| alloc::format!("{e}"))?;
            eng = eng.with_primary(Arc::new(src));
        }
        ScalarValue::List(items) if items.iter().all(|v| matches!(v, ScalarValue::Struct(_))) => {
            let objects = items.into_iter().map(|item| match item {
                ScalarValue::Struct(fields) => fields
                    .into_iter()
                    .map(|(k, v)| (String::from(k.as_ref()), v))
                    .collect::<Vec<_>>(),
                _ => Vec::new(),
            });
            let src = BatchTableSource::from_object_entries(objects)
                .map_err(|e| alloc::format!("{e}"))?;
            eng = eng.with_primary(Arc::new(src));
        }
        ScalarValue::Struct(fields) if !fields.is_empty() => {
            let obj = fields
                .into_iter()
                .map(|(k, v)| (String::from(k.as_ref()), v))
                .collect::<Vec<_>>();
            let src =
                BatchTableSource::from_object_entries([obj]).map_err(|e| alloc::format!("{e}"))?;
            eng = eng.with_primary(Arc::new(src));
        }
        other => {
            let schema = crate::lang::sql::TableSchema::from_pairs([(
                "value",
                crate::engine::stdlib::scalar_type_of(&other),
            )]);
            let src = BatchTableSource::from_rows(schema, &[vec![other]])
                .map_err(|e| alloc::format!("{e}"))?;
            eng = eng.with_primary(Arc::new(src));
        }
    }
    eng.query_sql_serial(sql).map_err(|e| alloc::format!("{e}"))
}

fn scalar_to_jq_handle(v: &ScalarValue, store: &mut VmStore<'_>) -> ValueHandle {
    match *v {
        ScalarValue::Decimal128 {
            value, scale: 0, ..
        } => {
            if let Ok(iv) = i64::try_from(value) {
                ValueHandle::from_i64(iv)
            } else {
                store.alloc_bigint(crate::engine::vm::BigIntVal::from_i128(value))
            }
        }
        _ => store.from_scalar(v),
    }
}

fn row_to_jq_object(
    row: Vec<ScalarValue>,
    names: &[String],
    store: &mut VmStore<'_>,
) -> ValueHandle {
    let entries = row
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            let k = names
                .get(i)
                .cloned()
                .unwrap_or_else(|| alloc::format!("col_{i}"));
            (
                store.alloc_owned_str(k.as_bytes()),
                scalar_to_jq_handle(&v, store),
            )
        })
        .collect();
    store.alloc_object(entries)
}

pub(super) fn format_rows_as_text(rows: &[Vec<ScalarValue>], store: &mut VmStore<'_>) -> String {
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
                ScalarValue::Utf8(s) => text.push_str(s),
                other => {
                    let h = store.from_scalar(other);
                    text.push_str(&handle_to_json(h, store));
                }
            }
        }
    }
    text
}

fn project_embed_mode(
    mode: EmbedMode,
    names: &[String],
    batches: &[OwnedBatch],
    store: &mut VmStore<'_>,
) -> Vec<ValueHandle> {
    let rows = super::exec::batches_to_rows(batches);
    match mode {
        EmbedMode::Scalar => rows
            .into_iter()
            .map(|row| {
                if row.len() == 1 {
                    scalar_to_jq_handle(&row[0], store)
                } else {
                    row_to_jq_object(row, names, store)
                }
            })
            .collect(),
        EmbedMode::Table => {
            let objs = rows
                .into_iter()
                .map(|row| row_to_jq_object(row, names, store))
                .collect();
            vec![store.alloc_array(objs)]
        }
        EmbedMode::Text => {
            let text = format_rows_as_text(&rows, store);
            vec![store.alloc_owned_str(text.as_bytes())]
        }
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

    /// Evaluates a compiled jq query against a single [`ScalarValue`] input with full 3-mode
    /// `~lang{...}` embed support wired to this engine's [`EmbedRegistry`].
    pub fn eval_jq_scalar(
        &self,
        compiled: &CompiledJq,
        input: &ScalarValue,
        cfg: JqRunConfig,
    ) -> JqQueryResult {
        let mut store = VmStore::new(b"");
        let in_h = store.from_scalar(input);
        self.eval_jq_handle(&compiled.program, in_h, &mut store, cfg)
    }

    /// Evaluates a jq filter string directly against raw JSON bytes (convenience wrapper).
    #[cfg(feature = "fmt-json")]
    pub fn query_jq_json(
        &self,
        filter: &str,
        json_src: &[u8],
    ) -> Result<JqQueryResult, QueryError> {
        let compiled = self.compile_jq(filter)?;
        let mut store = VmStore::new(json_src);
        let in_h = parse_json_strict_to_handle(json_src, &mut store).map_err(QueryError::Embed)?;
        Ok(self.eval_jq_handle(&compiled.program, in_h, &mut store, JqRunConfig::default()))
    }

    fn eval_jq_handle(
        &self,
        program: &JqProgram,
        in_h: ValueHandle,
        store: &mut VmStore<'_>,
        cfg: JqRunConfig,
    ) -> JqQueryResult {
        let mut embed_hook = RegistryEmbedHook::from_engine(self);
        let mut hooks = JqRuntimeHooks {
            vars: build_param_vars(&self.params, store),
            embed_hook: Some(&mut embed_hook),
            ..JqRuntimeHooks::default()
        };
        let outcome = eval_jq_program(program, in_h, store, cfg, &mut hooks);
        outcome_to_result(outcome, store, false)
    }

    /// Executes a compiled jq query over this engine's primary [`super::TableSource`], automatically
    /// running the 3-step compile-time hybrid columnar prefix (`Scan`/`Filter`/`Project`) on clean
    /// batches (zero `outlier_mask`, compatible types, no null drift, no i64 overflow) and falling
    /// back seamlessly to pure VM execution otherwise.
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
        let tschema = src.table_schema();
        let src_cols: Vec<(String, LogicalType)> = tschema
            .columns
            .iter()
            .map(|c| (c.name.clone(), c.logical_type.clone()))
            .collect();
        let mut batches = src.scan(None, &[], exec, cancel)?;
        batches.sort_by_key(|b| (b.batch_seq, b.batch_sub_seq));

        let split_plan = compiled
            .hybrid
            .as_ref()
            .and_then(|h| h.prefix.build_plan_arena(&src_cols).map(|p| (h, p)));

        let mut all_values: Vec<ScalarValue> = Vec::new();

        if let Some((hybrid, (plan, out_names, _out_types, is_obj_out))) = split_plan {
            let non_null_indices: Vec<usize> = hybrid
                .prefix
                .non_null_guarded_cols
                .iter()
                .filter_map(|name| src_cols.iter().position(|(n, _)| n == name))
                .collect();
            let clean_all = batches.iter().all(|b| {
                b.outlier_mask.is_none()
                    && non_null_indices
                        .iter()
                        .all(|&ci| b.columns.get(ci).is_none_or(|c| !col_has_any_null(c)))
            });
            if clean_all {
                // Run columnar prefix stages; fall back transparently to pure VM on integer
                // overflow so BigInt promotion matches pure VM 100%.
                let mut overflowed = false;
                let mut cur_batches = if hybrid.prefix.numeric_guarded_cols.is_empty() {
                    core::mem::take(&mut batches)
                } else {
                    batches.clone()
                };
                let mut scratch = Vec::new();
                for node in plan.nodes() {
                    if cancel.is_cancelled() {
                        return Err(QueryError::Engine(EngineError::Cancelled));
                    }
                    match &node.op {
                        PlanOp::Scan { .. } => {}
                        PlanOp::Filter { predicate, .. } => {
                            let mut next = Vec::with_capacity(cur_batches.len());
                            for mut b in core::mem::take(&mut cur_batches) {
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
                                    Ok(()) => {
                                        if !b.is_empty() {
                                            if b.sel.is_some() {
                                                b.compact();
                                            }
                                            next.push(b);
                                        }
                                    }
                                    Err(EngineError::Overflow) => {
                                        overflowed = true;
                                        break;
                                    }
                                    Err(e) => return Err(QueryError::Engine(e)),
                                }
                            }
                            if overflowed {
                                break;
                            }
                            cur_batches = next;
                        }
                        PlanOp::Project { exprs, .. } => {
                            let mut next = Vec::with_capacity(cur_batches.len());
                            for b in &cur_batches {
                                if cancel.is_cancelled() {
                                    return Err(QueryError::Engine(EngineError::Cancelled));
                                }
                                match apply_project_arena(b, plan.exprs(), exprs, node.dialect) {
                                    Ok(p) => {
                                        if !p.is_empty() {
                                            next.push(p);
                                        }
                                    }
                                    Err(EngineError::Overflow) => {
                                        overflowed = true;
                                        break;
                                    }
                                    Err(e) => return Err(QueryError::Engine(e)),
                                }
                            }
                            if overflowed {
                                break;
                            }
                            cur_batches = next;
                        }
                        _ => {}
                    }
                }

                if !overflowed {
                    // Materialize surviving rows and feed into `residual_tail` VM if present.
                    let mut store = VmStore::new(b"");
                    let param_vars = build_param_vars(&self.params, &mut store);
                    let mut embed_hook = RegistryEmbedHook::from_engine(self);
                    for b in &cur_batches {
                        if cancel.is_cancelled() {
                            return Err(QueryError::Engine(EngineError::Cancelled));
                        }
                        for r in 0..b.len() {
                            let row_scalar = if is_obj_out {
                                batch_row_to_struct(b, r, &out_names)
                            } else {
                                b.columns[0].slice_row_typed_scalar(r)
                            };
                            if let Some(ref tail) = hybrid.residual_tail {
                                if let Some(err) = eval_jq_row_into(
                                    tail,
                                    &row_scalar,
                                    &mut store,
                                    cfg,
                                    &param_vars,
                                    clock,
                                    cancel,
                                    &mut embed_hook,
                                    &mut all_values,
                                ) {
                                    return Ok(JqQueryResult {
                                        values: all_values,
                                        exit_code: err.exit_code,
                                        used_hybrid_prefix: true,
                                        error: Some(err),
                                    });
                                }
                            } else {
                                all_values.push(row_scalar);
                            }
                        }
                    }
                    return Ok(JqQueryResult {
                        exit_code: compute_exit_code(&all_values, cfg.exit_status),
                        values: all_values,
                        used_hybrid_prefix: true,
                        error: None,
                    });
                }
            }
        }

        // Pure VM fallback path (handles `outlier_mask`, nulls in strict arithmetic, i64 overflow,
        // non-allowlisted column types, and non-splittable queries).
        let iterates_root = compiled
            .hybrid
            .as_ref()
            .is_some_and(|h| h.prefix.iterates_root);
        let mut store = VmStore::new(b"");
        let param_vars = build_param_vars(&self.params, &mut store);
        let mut embed_hook = RegistryEmbedHook::from_engine(self);
        let col_names: Vec<String> = src_cols.iter().map(|(n, _)| n.clone()).collect();
        let row_structs: Vec<ScalarValue> = batches
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| {
                    let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    batch_row_to_struct(b, phys, &col_names)
                })
            })
            .collect();

        if iterates_root {
            let root_arr = store.from_scalar(&ScalarValue::List(row_structs));
            let mut hooks = JqRuntimeHooks {
                vars: param_vars,
                clock: Some(clock),
                cancel: Some(cancel),
                embed_hook: Some(&mut embed_hook),
                ..JqRuntimeHooks::default()
            };
            let out = eval_jq_program(&compiled.program, root_arr, &mut store, cfg, &mut hooks);
            return Ok(outcome_to_result(out, &store, false));
        }

        for row in row_structs {
            if cancel.is_cancelled() {
                return Err(QueryError::Engine(EngineError::Cancelled));
            }
            if let Some(err) = eval_jq_row_into(
                &compiled.program,
                &row,
                &mut store,
                cfg,
                &param_vars,
                clock,
                cancel,
                &mut embed_hook,
                &mut all_values,
            ) {
                return Ok(JqQueryResult {
                    values: all_values,
                    exit_code: err.exit_code,
                    used_hybrid_prefix: false,
                    error: Some(err),
                });
            }
        }
        Ok(JqQueryResult {
            exit_code: compute_exit_code(&all_values, cfg.exit_status),
            values: all_values,
            used_hybrid_prefix: false,
            error: None,
        })
    }
}

#[cfg(feature = "lang-jq")]
fn build_param_vars(
    params: &BTreeMap<String, ScalarValue>,
    store: &mut VmStore<'_>,
) -> BTreeMap<String, ValueHandle> {
    params
        .iter()
        .map(|(k, v)| (k.clone(), store.from_scalar(v)))
        .collect()
}

#[cfg(feature = "lang-jq")]
fn batch_row_to_struct(b: &OwnedBatch, phys: usize, names: &[String]) -> ScalarValue {
    ScalarValue::Struct(
        b.columns
            .iter()
            .enumerate()
            .map(|(ci, c)| {
                (
                    names
                        .get(ci)
                        .cloned()
                        .unwrap_or_else(|| alloc::format!("col_{ci}"))
                        .into_boxed_str(),
                    c.slice_row_typed_scalar(phys),
                )
            })
            .collect(),
    )
}

#[cfg(feature = "lang-jq")]
#[allow(clippy::too_many_arguments)]
fn eval_jq_row_into(
    program: &JqProgram,
    row: &ScalarValue,
    store: &mut VmStore<'_>,
    cfg: JqRunConfig,
    param_vars: &BTreeMap<String, ValueHandle>,
    clock: &dyn Clock,
    cancel: &dyn CancelToken,
    embed_hook: &mut RegistryEmbedHook<'_>,
    out_vals: &mut Vec<ScalarValue>,
) -> Option<JqEvalError> {
    let h = store.from_scalar(row);
    let mut hooks = JqRuntimeHooks {
        vars: param_vars.clone(),
        clock: Some(clock),
        cancel: Some(cancel),
        embed_hook: Some(embed_hook),
        ..JqRuntimeHooks::default()
    };
    let out = eval_jq_program(program, h, store, cfg, &mut hooks);
    if let Some(err) = out.error {
        return Some(err);
    }
    for oh in out.outputs {
        out_vals.push(handle_to_scalar(oh, store));
    }
    None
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

#[cfg(feature = "lang-jq")]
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
fn outcome_to_result(out: JqRunOutcome, store: &VmStore<'_>, used_hybrid: bool) -> JqQueryResult {
    let values = out
        .outputs
        .into_iter()
        .map(|h| handle_to_scalar(h, store))
        .collect();
    JqQueryResult {
        values,
        exit_code: out.exit_code,
        used_hybrid_prefix: used_hybrid,
        error: out.error,
    }
}
