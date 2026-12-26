//! Thin `sq` engine bridge wiring [`CompiledSq`] onto the unified vectorized [`PlanArena`]
//! (`PipelineGraph`), unified `JqSession` VM (`EvalDialect::Sq`, zero-copy `TreeTape` +
//! `TreeFacts`, multi-doc YAML iteration, streaming batch-driven input & output), and lossless
//! CST [`EditSession`] (delegated to [`super::sq_update`]).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::engine::auto::RegexCache;
use crate::engine::vm::{
    DEFAULT_MAX_STEPS, JqRunConfig, JqRuntimeHooks, JqSession, SqHostHook, ValueHandle, ValueTag,
    VmConstWatermark, VmStore, YieldStop, eval_jq_program, handle_to_scalar,
    handle_to_scalar_checked,
};
use crate::engine::{BatchSink, EngineError, PipelineGraph, QueryProfile};
use crate::host::{CancelToken, Clock, Executor, InlineExecutor, NeverCancel, NoopClock};
use crate::ir::{
    CmpMode, FrameBound, FrameExclude, FrameKind, NullTreatment, SortKey, WindowFrame, WindowOp,
    WindowSpec,
};
use crate::lang::sq::update::{UpdateIntent, validate_and_order_intents};
use crate::lang::sq::{
    CompiledSq, SqCompileOptions, SqTableSchema, SqWarning, compile_sq_with_options,
};
#[cfg(feature = "cst")]
use crate::lang::sq::{SqProgramMode, SqWrapMode};
#[cfg(feature = "cst")]
use crate::model::LineIndex;
use crate::model::columnar::{BATCH_SIZE, ColumnVector, LogicalType, OwnedBatch, ScalarValue};
use crate::model::{TreeTape, format::FormatId};
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use crate::ops::edit::fast_json::{
    SurgicalJsonTapeEdit, decode_json_utf8, format_verified_json_scalar,
    try_apply_surgical_json_tape_edits,
};
#[cfg(feature = "cst")]
use crate::ops::edit::{CommitResult, EditOptions, EditSession};

use super::embed::RegistryEmbedHook;
use super::jq_wire::{batch_row_handle, default_json_parse_hook, intern_col_keys};
use super::sources::TableSource;
use super::sq_update::{apply_intent_in_memory, collect_existing_keys_scalar, record_intent};
#[cfg(feature = "cst")]
use super::sq_update::{apply_validated_intents, collect_existing_keys_for_intents};
use super::{
    QueryEngine, QueryError, QueryPlan, QueryStreamResult, scalars_to_column, single_col_batch,
};

/// Result of executing a `sq` query on [`QueryEngine`].
#[derive(Debug, Clone)]
pub struct SqQueryResult {
    /// Emitted values (top-level `absent` emits nothing).
    pub values: Vec<ScalarValue>,
    /// `true` when execution ran through the vectorized [`crate::ir::PlanArena`] pipeline.
    pub used_relational_plan: bool,
    /// `true` when execution ran directly on `JqVm` bytecode.
    pub used_vm_bytecode: bool,
    /// Non-fatal compiler warnings.
    pub warnings: Vec<SqWarning>,
}

/// Severity of a declarative `check { ... }` finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SqSeverity {
    /// `assert` or `shape` validation error.
    Error,
    /// `warn` advisory finding.
    Warning,
}

/// Source provenance location attached to a finding or returned by `loc()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqLoc {
    /// Byte offset in the source document.
    pub offset: usize,
    /// Byte length of the source span.
    pub length: usize,
    /// Optional 1-based line number (text formats).
    pub line: Option<usize>,
    /// Optional 1-based column number (text formats).
    pub column: Option<usize>,
    /// Format label (`"json"`, `"yaml"`, `"xml"`, `"peg"`, etc.).
    pub format: Option<String>,
    /// Source filename if known.
    pub file: Option<String>,
}

/// Structured finding emitted by `check { assert/warn }` or `shape` validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqFinding {
    /// Finding severity.
    pub severity: SqSeverity,
    /// Human-readable message.
    pub message: String,
    /// Optional source location provenance.
    pub loc: Option<SqLoc>,
}

/// Aggregated result of running `check_sq_doc` / `check { ... }`.
#[derive(Debug, Clone, Default)]
pub struct SqCheckResult {
    /// All emitted findings in evaluation order.
    pub findings: Vec<SqFinding>,
    /// Count of `Error`-severity findings.
    pub error_count: usize,
    /// Count of `Warning`-severity findings.
    pub warning_count: usize,
}

/// Execution options for `sq` queries, checks, and document updates.
#[derive(Clone)]
pub struct SqRunOptions<'a> {
    /// Compiler options (module loader, search paths, shadowing policy, wrap mode).
    pub compile: SqCompileOptions<'a>,
    /// Maximum evaluation steps (default `10_000_000`).
    pub max_steps: u64,
    /// Maximum function/closure recursion depth (default `256`).
    pub max_call_depth: usize,
    /// Maximum memory footprint in bytes (default `64 MiB`).
    pub max_mem_bytes: usize,
    /// Streamed sequence items exposed via `inputs` (without requiring `-s`).
    pub extra_inputs: Vec<ScalarValue>,
    /// Optional explicit clock for `uuid_v7` / timestamps.
    pub clock: Option<&'a dyn Clock>,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a dyn CancelToken>,
    /// Optional parallel [`Executor`] used for vectorized [`crate::ir::PlanArena`] fast paths.
    pub executor: Option<&'a dyn Executor>,
}

impl<'a> SqRunOptions<'a> {
    /// Sets the [`Executor`] used for vectorized relational plan execution.
    #[must_use]
    pub fn with_executor(mut self, executor: &'a dyn Executor) -> Self {
        self.executor = Some(executor);
        self
    }
}

impl Default for SqRunOptions<'_> {
    fn default() -> Self {
        Self {
            compile: SqCompileOptions::default(),
            max_steps: DEFAULT_MAX_STEPS,
            max_call_depth: 256,
            max_mem_bytes: 64 * 1024 * 1024,
            extra_inputs: Vec::new(),
            clock: None,
            cancel: None,
            executor: None,
        }
    }
}

pub(super) fn batches_to_scalars(
    batches: &[OwnedBatch],
    col_names: Option<&[String]>,
    omit_absent: bool,
    force_struct: bool,
) -> Vec<ScalarValue> {
    let mut out = Vec::new();
    for b in batches {
        let single_val = !force_struct
            && b.columns.len() == 1
            && col_names.is_none_or(|ns| ns.first().map(String::as_str) == Some("value"));
        for r in 0..b.len() {
            let p = b.sel.as_ref().map_or(r, |s| s[r] as usize);
            if single_val {
                let sv = b.columns[0].slice_row_typed_scalar(p);
                if !(omit_absent && matches!(sv, ScalarValue::Absent)) {
                    out.push(sv);
                }
                continue;
            }
            out.push(ScalarValue::Struct(
                b.columns
                    .iter()
                    .enumerate()
                    .filter_map(|(ci, c)| {
                        let sv = c.slice_row_typed_scalar(p);
                        (!(omit_absent && matches!(sv, ScalarValue::Absent))).then(|| {
                            let k = col_names
                                .and_then(|ns| ns.get(ci))
                                .cloned()
                                .unwrap_or_else(|| alloc::format!("col_{ci}"));
                            (k.into_boxed_str(), sv)
                        })
                    })
                    .collect(),
            ));
        }
    }
    out
}

/// Streams batches from `src` directly into `store` as an array of row objects without
/// materializing intermediate `Vec<OwnedBatch>` + `Vec<ScalarValue>` copies.
fn stream_table_source_to_handle(
    src: &dyn TableSource,
    store: &mut VmStore<'static>,
    max_mem_bytes: usize,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<ValueHandle, QueryError> {
    let names: Vec<String> = src
        .table_schema()
        .columns
        .iter()
        .map(|c| c.name.clone())
        .collect();
    let col_keys = intern_col_keys(&names, names.len(), store);
    let ms = src.open_source(None, &[], None, None, exec, cancel)?;

    struct StoreRowSink<'a> {
        store: &'a mut VmStore<'static>,
        col_keys: &'a [ValueHandle],
        rows: Vec<ValueHandle>,
        max_mem_bytes: usize,
    }
    impl BatchSink for StoreRowSink<'_> {
        fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
            self.rows.reserve(batch.len());
            for r in 0..batch.len() {
                let h = batch_row_handle(&batch, r, true, self.col_keys, self.store);
                self.rows.push(h);
            }
            if self.max_mem_bytes > 0 && self.store.scratch_bytes() > self.max_mem_bytes {
                return Err(EngineError::OutOfMemory);
            }
            Ok(())
        }
    }

    let mut sink = StoreRowSink {
        store,
        col_keys: &col_keys,
        rows: Vec::with_capacity(src.row_count_hint().unwrap_or(0).min(65_536)),
        max_mem_bytes,
    };
    PipelineGraph::new().execute_dag_into_sink(
        &[ms.as_ref()],
        exec,
        cancel,
        &NoopClock,
        &mut sink,
    )?;
    let rows = sink.rows;
    Ok(store.alloc_array(rows))
}

// ---------------------------------------------------------------------------
// Thin QueryEngine `sq` entry points
// ---------------------------------------------------------------------------

impl QueryEngine {
    /// Compiles a `sq` program against the tables currently registered on this [`QueryEngine`].
    pub fn compile_sq(&self, src: &str) -> Result<CompiledSq, QueryError> {
        self.compile_sq_with_options(src, &SqCompileOptions::default())
    }

    /// Compiles a `sq` program with explicit [`SqCompileOptions`], automatically populating
    /// relational `table_schemas` from this engine's registered sources.
    pub fn compile_sq_with_options(
        &self,
        src: &str,
        opts: &SqCompileOptions<'_>,
    ) -> Result<CompiledSq, QueryError> {
        let mut eff = opts.clone();
        let to_sq = |tbl: &dyn TableSource| {
            SqTableSchema::from_pairs(
                tbl.table_schema()
                    .columns
                    .iter()
                    .map(|c| (c.name.clone(), c.logical_type.clone())),
            )
        };
        if let Some(prim) = &self.primary {
            let sc = to_sq(prim.as_ref());
            for alias in ["input", "inputs"] {
                eff.table_schemas
                    .entry(String::from(alias))
                    .or_insert_with(|| sc.clone());
            }
        }
        for (name, tbl) in &self.tables {
            eff.table_schemas
                .entry(name.clone())
                .or_insert_with(|| to_sq(tbl.as_ref()));
        }
        compile_sq_with_options(src, &eff).map_err(QueryError::Sq)
    }

    fn build_sq_query_plan(&self, plan: crate::ir::PlanArena) -> Result<QueryPlan, QueryError> {
        let (output_names, output_schema) = plan
            .root()
            .and_then(|rid| plan.node(rid))
            .map(|n| (n.output_names.clone(), n.output_schema.clone()))
            .unwrap_or_default();
        let (_, opt_cfg) = self.build_catalog_and_opt_cfg();
        let optimized = crate::engine::opt::optimize_plan(plan.clone(), &opt_cfg)?;
        Ok(QueryPlan {
            logical_plan: plan,
            optimized,
            output_names,
            output_schema,
            param_names: Vec::new(),
        })
    }

    /// Compiles and executes a `sq` query over this [`QueryEngine`]'s registered sources.
    pub fn query_sq(&self, src: &str) -> Result<SqQueryResult, QueryError> {
        self.query_sq_with_options(src, &SqRunOptions::default())
    }

    /// Compiles and executes a `sq` query with explicit [`SqRunOptions`].
    pub fn query_sq_with_options(
        &self,
        src: &str,
        opts: &SqRunOptions<'_>,
    ) -> Result<SqQueryResult, QueryError> {
        let compiled = self.compile_sq_with_options(src, &opts.compile)?;
        let (exec, cancel) = (
            opts.executor.unwrap_or(&InlineExecutor),
            opts.cancel.unwrap_or(&NeverCancel),
        );
        if let Some(plan) = compiled.plan.clone()
            && (self.primary.is_some() || !self.tables.is_empty())
        {
            let qp = self.build_sq_query_plan(plan)?;
            let output_names = qp.output_names.clone();
            let res = self.execute(&qp, exec, cancel, opts.clock.unwrap_or(&NoopClock))?;
            return Ok(SqQueryResult {
                values: batches_to_scalars(
                    &res.batches,
                    Some(&output_names),
                    true,
                    !compiled.is_scalar_yield,
                ),
                used_relational_plan: true,
                used_vm_bytecode: false,
                warnings: compiled.warnings,
            });
        }
        let mut store = Box::new(VmStore::new(b""));
        let input_h = match &self.primary {
            Some(p) => stream_table_source_to_handle(
                p.as_ref(),
                &mut store,
                opts.max_mem_bytes,
                exec,
                cancel,
            )?,
            None => ValueHandle::NULL,
        };
        let mut host = Box::new(SqHostBridge::new(
            #[cfg(feature = "cst")]
            None,
            opts.max_steps,
            #[cfg(feature = "cst")]
            false,
        ));
        self.run_vm_sq(&compiled, input_h, &mut store, &mut host, opts, 0, 0)
    }

    /// Compiles and executes a `sq` query over this [`QueryEngine`]'s registered sources,
    /// streaming output batches directly into `sink` without buffering the full result in RAM.
    pub fn query_sq_into_sink(
        &self,
        src: &str,
        opts: &SqRunOptions<'_>,
        sink: &mut dyn BatchSink,
    ) -> Result<QueryStreamResult, QueryError> {
        let compiled = self.compile_sq_with_options(src, &opts.compile)?;
        let (exec, cancel, clock) = (
            opts.executor.unwrap_or(&InlineExecutor),
            opts.cancel.unwrap_or(&NeverCancel),
            opts.clock.unwrap_or(&NoopClock),
        );
        if let Some(plan) = compiled.plan.clone()
            && (self.primary.is_some() || !self.tables.is_empty())
        {
            let qp = self.build_sq_query_plan(plan)?;
            return self.execute_into_sink(&qp, exec, cancel, clock, sink);
        }
        let t0 = clock.now_ns();
        let Some(prog) = &compiled.bytecode else {
            return Err(QueryError::SqRuntime(String::from(
                "sq program did not lower to bytecode",
            )));
        };
        let mut store = Box::new(VmStore::new(b""));
        let mut input_h = match &self.primary {
            Some(p) => stream_table_source_to_handle(
                p.as_ref(),
                &mut store,
                opts.max_mem_bytes,
                exec,
                cancel,
            )?,
            None => ValueHandle::NULL,
        };
        let mut host = Box::new(SqHostBridge::new(
            #[cfg(feature = "cst")]
            None,
            opts.max_steps,
            #[cfg(feature = "cst")]
            false,
        ));
        let vars = self.build_sq_vm_vars(prog, &mut store, opts)?;
        let extra_inputs = if opts.extra_inputs.is_empty() {
            vec![input_h]
        } else {
            opts.extra_inputs
                .iter()
                .map(|sv| store.from_scalar(sv))
                .collect()
        };
        let cfg = JqRunConfig {
            max_steps: opts.max_steps.max(1),
            max_mem_bytes: opts.max_mem_bytes,
            max_call_depth: opts.max_call_depth.max(4),
            ..JqRunConfig::default()
        };
        let mut embed_hook = RegistryEmbedHook::from_engine(self)
            .with_runtime(cfg, opts.clock, opts.cancel)
            .with_sq_opts(opts);
        let mut hooks = JqRuntimeHooks {
            vars,
            extra_inputs,
            clock: opts.clock,
            cancel: opts.cancel,
            embed_hook: Some(&mut embed_hook),
            json_parse: default_json_parse_hook(),
            sq_host: Some(&mut *host),
            ..JqRuntimeHooks::default()
        };
        let (mem_lim, work_lim) = (
            opts.max_mem_bytes.max(1024 * 1024),
            opts.max_steps.min(4_000_000) as usize,
        );
        let mut session = JqSession::new(prog);
        session.reset_for_row(&mut store, &hooks);
        let mut handle_chunk = Vec::with_capacity(BATCH_SIZE.min(256));
        let mut scalar_chunk = Vec::with_capacity(BATCH_SIZE.min(256));
        let mut seq = 0u64;
        loop {
            handle_chunk.clear();
            let step = session.step_row(
                &mut input_h,
                &mut handle_chunk,
                BATCH_SIZE,
                &mut store,
                cfg,
                &mut hooks,
                None,
                &mut [],
            );
            scalar_chunk.clear();
            for &h in &handle_chunk {
                if h.tag() == ValueTag::Absent {
                    continue;
                }
                scalar_chunk.push(
                    handle_to_scalar_checked(h, &store, mem_lim, work_lim, opts.cancel)
                        .map_err(QueryError::SqRuntime)?,
                );
            }
            if !scalar_chunk.is_empty() {
                for mut b in single_col_batch(LogicalType::Variant, &scalar_chunk)? {
                    b.batch_seq = seq;
                    seq += 1;
                    sink.push_batch(b)?;
                }
            }
            match step {
                Ok(YieldStop::BatchFull) if session.has_live_forks() => {}
                Ok(_) => break,
                Err(err) => return Err(QueryError::SqRuntime(err.message)),
            }
        }
        sink.finish()?;
        Ok(QueryStreamResult {
            column_names: vec![String::from("value")],
            schema: vec![LogicalType::Variant],
            profile: QueryProfile {
                ops: Vec::new(),
                total_ns: clock.now_ns().saturating_sub(t0),
            },
        })
    }

    /// Evaluates a `sq` query directly against an in-memory [`ScalarValue`] document.
    pub fn query_sq_value(
        &self,
        src: &str,
        input: ScalarValue,
        opts: &SqRunOptions<'_>,
    ) -> Result<SqQueryResult, QueryError> {
        let compiled = self.compile_sq_with_options(src, &opts.compile)?;
        self.eval_compiled_sq_value(&compiled, input, opts)
    }

    /// Evaluates a pre-compiled [`CompiledSq`] against an in-memory [`ScalarValue`] document.
    pub fn eval_compiled_sq_value(
        &self,
        compiled: &CompiledSq,
        input: ScalarValue,
        opts: &SqRunOptions<'_>,
    ) -> Result<SqQueryResult, QueryError> {
        self.eval_compiled_sq_scalar_at_depth(compiled, input, opts, 0)
    }

    /// Evaluates a pre-compiled [`CompiledSq`] directly against a borrowed [`TreeTape`] and its
    /// underlying UTF-8 source bytes without reparsing or materializing the document.
    pub fn eval_compiled_sq_tape(
        &self,
        compiled: &CompiledSq,
        src: &[u8],
        tape: &TreeTape<'_>,
        format: FormatId,
        opts: &SqRunOptions<'_>,
    ) -> Result<SqQueryResult, QueryError> {
        #[cfg(feature = "cst")]
        {
            Ok(self
                .eval_tape_with_facts(compiled, (src, format), tape, None, opts, false, 0)?
                .0)
        }
        #[cfg(not(feature = "cst"))]
        {
            let _ = format;
            let mut store = VmStore::new(src);
            let tid = store.attach_tape(tape);
            let mut host = SqHostBridge::new(opts.max_steps);
            self.run_vm_sq(
                compiled,
                ValueHandle::from_tree_node(tid, 0),
                &mut store,
                &mut host,
                opts,
                0,
                0,
            )
        }
    }

    #[cfg(feature = "cst")]
    #[allow(clippy::too_many_arguments)]
    fn eval_tape_with_facts(
        &self,
        compiled: &CompiledSq,
        (bytes, format): (&[u8], FormatId),
        tape: &TreeTape<'_>,
        facts: Option<&crate::model::facts::TreeFacts>,
        opts: &SqRunOptions<'_>,
        collect_findings: bool,
        doc_index: i64,
    ) -> Result<(SqQueryResult, Vec<SqFinding>, Vec<UpdateIntent>), QueryError> {
        let mut store = VmStore::new(bytes);
        let tid = store.attach_tape_with_facts(tape, facts);
        let file = (!opts.compile.file_name.is_empty()).then_some(opts.compile.file_name);
        let mut host = SqHostBridge::new(
            Some((bytes, format, file)),
            opts.max_steps,
            collect_findings,
        );
        let res = self.run_vm_sq(
            compiled,
            ValueHandle::from_tree_node(tid, 0),
            &mut store,
            &mut host,
            opts,
            0,
            doc_index,
        )?;
        Ok((
            res,
            host.findings.take().unwrap_or_default(),
            core::mem::take(&mut host.intents),
        ))
    }

    #[cfg(feature = "cst")]
    fn eval_doc_with_facts(
        &self,
        compiled: &CompiledSq,
        bytes: &[u8],
        format: FormatId,
        opts: &SqRunOptions<'_>,
        collect_findings: bool,
    ) -> Result<(SqQueryResult, Vec<SqFinding>), QueryError> {
        let pe = |e: &dyn core::fmt::Display| {
            QueryError::SqRuntime(alloc::format!("document parse error: {e}"))
        };
        #[cfg(feature = "fmt-json")]
        if format == FormatId::Json {
            let (src_utf8, _) = decode_json_utf8(bytes).map_err(|e| pe(&e))?;
            let tape = crate::formats::json::build(src_utf8.as_ref()).map_err(|e| pe(&e))?;
            let (res, findings, _) = self.eval_tape_with_facts(
                compiled,
                (src_utf8.as_ref(), format),
                &tape,
                None,
                opts,
                collect_findings,
                0,
            )?;
            return Ok((res, findings));
        }
        let session = EditSession::parse_encoded(bytes, None, format).map_err(|e| pe(&e))?;
        #[cfg(feature = "fmt-yaml")]
        if format == FormatId::Yaml {
            let tree = session.tree();
            let doc_count = crate::formats::yaml::cst::document_nodes(tree).len();
            if doc_count > 1 {
                let src_bytes = tree.source().as_bytes();
                let mut all_values = Vec::new();
                let mut all_findings = Vec::new();
                for doc_idx in 0..doc_count {
                    if opts.cancel.is_some_and(CancelToken::is_cancelled) {
                        return Err(QueryError::Engine(EngineError::Cancelled));
                    }
                    let (tape, facts, _) = crate::formats::yaml::cst::project_yaml_document_tape(
                        tree,
                        doc_idx,
                        crate::formats::yaml::cst::DuplicateKeyPolicy::Last,
                    )
                    .map_err(|e| {
                        QueryError::SqRuntime(alloc::format!("tape projection error: {e}"))
                    })?;
                    let (res, findings, _) = self.eval_tape_with_facts(
                        compiled,
                        (src_bytes, format),
                        &tape,
                        facts.as_ref(),
                        opts,
                        collect_findings,
                        doc_idx as i64,
                    )?;
                    all_values.extend(res.values);
                    all_findings.extend(findings);
                }
                return Ok((
                    SqQueryResult {
                        values: all_values,
                        used_relational_plan: false,
                        used_vm_bytecode: true,
                        warnings: compiled.warnings.clone(),
                    },
                    all_findings,
                ));
            }
        }
        let (tape, facts, _) = session
            .project_tape()
            .map_err(|e| QueryError::SqRuntime(alloc::format!("tape projection error: {e}")))?;
        let (res, findings, _) = self.eval_tape_with_facts(
            compiled,
            (session.tree().source().as_bytes(), format),
            &tape,
            facts.as_ref(),
            opts,
            collect_findings,
            0,
        )?;
        Ok((res, findings))
    }

    /// Evaluates a `sq` query over a parsed document preserving zero-copy CST/tape provenance.
    #[cfg(feature = "cst")]
    pub fn query_sq_doc(
        &self,
        src: &str,
        bytes: &[u8],
        format: FormatId,
        opts: &SqRunOptions<'_>,
    ) -> Result<SqQueryResult, QueryError> {
        let compiled = self.compile_sq_with_options(src, &opts.compile)?;
        self.eval_compiled_sq_doc(&compiled, bytes, format, opts)
    }

    /// Evaluates a pre-compiled [`CompiledSq`] over a parsed document preserving zero-copy
    /// CST/tape provenance (auto-detecting UTF-8 BOM and UTF-16 encodings).
    #[cfg(feature = "cst")]
    pub fn eval_compiled_sq_doc(
        &self,
        compiled: &CompiledSq,
        bytes: &[u8],
        format: FormatId,
        opts: &SqRunOptions<'_>,
    ) -> Result<SqQueryResult, QueryError> {
        Ok(self
            .eval_doc_with_facts(compiled, bytes, format, opts, false)?
            .0)
    }

    /// Evaluates a `sq` `check { ... }` or `shape` validation program against a document.
    #[cfg(feature = "cst")]
    pub fn check_sq_doc(
        &self,
        src: &str,
        bytes: &[u8],
        format: FormatId,
        opts: &SqRunOptions<'_>,
    ) -> Result<SqCheckResult, QueryError> {
        let mut eff = opts.clone();
        eff.compile.wrap_mode = SqWrapMode::Check;
        let compiled = self.compile_sq_with_options(src, &eff.compile)?;
        self.check_compiled_sq_doc(&compiled, bytes, format, &eff)
    }

    /// Evaluates a pre-compiled [`CompiledSq`] validation program against a document.
    #[cfg(feature = "cst")]
    pub fn check_compiled_sq_doc(
        &self,
        compiled: &CompiledSq,
        bytes: &[u8],
        format: FormatId,
        opts: &SqRunOptions<'_>,
    ) -> Result<SqCheckResult, QueryError> {
        let (res, mut findings) = self.eval_doc_with_facts(compiled, bytes, format, opts, true)?;
        findings.extend(res.values.into_iter().filter_map(scalar_to_finding));
        let error_count = findings
            .iter()
            .filter(|f| f.severity == SqSeverity::Error)
            .count();
        Ok(SqCheckResult {
            warning_count: findings.len() - error_count,
            findings,
            error_count,
        })
    }

    #[cfg(feature = "cst")]
    fn eval_and_order_update_intents(
        &self,
        compiled: &CompiledSq,
        src: (&[u8], FormatId),
        tape: &TreeTape<'_>,
        facts: Option<&crate::model::facts::TreeFacts>,
        opts: &SqRunOptions<'_>,
    ) -> Result<Vec<UpdateIntent>, QueryError> {
        let (res, _, recorded) =
            self.eval_tape_with_facts(compiled, src, tape, facts, opts, false, 0)?;
        let intents = if res.values.is_empty() {
            Vec::new()
        } else {
            recorded
        };
        let eks = collect_existing_keys_for_intents(tape, &intents);
        validate_and_order_intents(intents, &eks).map_err(QueryError::SqRuntime)
    }

    /// Evaluates a `sq` `update { ... }` (or unwrapped edit statements) against a document via
    /// lossless CST [`EditSession`].
    #[cfg(feature = "cst")]
    pub fn update_doc_sq(
        &self,
        src: &str,
        bytes: &[u8],
        format: FormatId,
        edit_opts: EditOptions,
        opts: &SqRunOptions<'_>,
    ) -> Result<CommitResult, QueryError> {
        let mut eff = opts.clone();
        eff.compile.wrap_mode = SqWrapMode::Edit;
        let compiled = self.compile_sq_with_options(src, &eff.compile)?;
        self.update_compiled_doc_sq(&compiled, bytes, format, edit_opts, &eff)
    }

    /// Evaluates a pre-compiled [`CompiledSq`] `update { ... }` program against a document via
    /// lossless CST [`EditSession`].
    #[cfg(feature = "cst")]
    pub fn update_compiled_doc_sq(
        &self,
        compiled: &CompiledSq,
        bytes: &[u8],
        format: FormatId,
        edit_opts: EditOptions,
        opts: &SqRunOptions<'_>,
    ) -> Result<CommitResult, QueryError> {
        if !matches!(compiled.mode, SqProgramMode::Update) {
            return Err(QueryError::SqRuntime(String::from(
                "update_doc_sq requires an `update { ... }` program",
            )));
        }
        let pe = |e: &dyn core::fmt::Display| {
            QueryError::SqRuntime(alloc::format!("document parse error: {e}"))
        };

        #[cfg(any(feature = "fmt-json", feature = "fmt-config"))]
        if let Some(c) = super::sq_update::try_static_root_fast_commit(
            compiled,
            bytes,
            format,
            edit_opts,
            opts.cancel,
        )? {
            return Ok(c);
        }

        #[cfg(feature = "fmt-json")]
        let precomputed = if format == FormatId::Json {
            let (src_utf8, enc) = decode_json_utf8(bytes).map_err(|e| pe(&e))?;
            let src = src_utf8.as_ref();
            let tape = crate::formats::json::build(src).map_err(|e| pe(&e))?;
            let ordered =
                self.eval_and_order_update_intents(compiled, (src, format), &tape, None, opts)?;
            let edits: Option<Vec<_>> = ordered
                .iter()
                .map(|it| match it {
                    UpdateIntent::SetValue {
                        node_idx: Some(nidx),
                        value,
                        ..
                    } => Some(SurgicalJsonTapeEdit::SetScalar {
                        node_idx: *nidx,
                        raw_json: format_verified_json_scalar(value, edit_opts.verify)?,
                    }),
                    UpdateIntent::Rename {
                        node_idx, new_key, ..
                    } => Some(SurgicalJsonTapeEdit::RenameKey {
                        node_idx: *node_idx,
                        new_key: new_key.as_str(),
                    }),
                    _ => None,
                })
                .collect();
            if let Some(ref e) = edits
                && let Some(c) = try_apply_surgical_json_tape_edits(src, &tape, e, enc, edit_opts)
            {
                return Ok(c);
            }
            Some(ordered)
        } else {
            None
        };
        #[cfg(not(feature = "fmt-json"))]
        let precomputed: Option<Vec<UpdateIntent>> = None;

        let mut session = EditSession::parse_encoded(bytes, None, format).map_err(|e| pe(&e))?;
        session.set_edit_anchors(edit_opts.edit_anchors);
        let (ordered, prov) = {
            let src_utf8 = session.tree().source().as_bytes();
            let (tape, facts, prov) = session
                .project_tape()
                .map_err(|e| QueryError::SqRuntime(alloc::format!("tape projection error: {e}")))?;
            let ordered = match precomputed {
                Some(ord) => ord,
                None => self.eval_and_order_update_intents(
                    compiled,
                    (src_utf8, format),
                    &tape,
                    facts.as_ref(),
                    opts,
                )?,
            };
            (ordered, prov)
        };
        apply_validated_intents(&mut session, &ordered, &prov, format)?;
        session
            .commit(edit_opts)
            .map_err(|e| QueryError::SqRuntime(alloc::format!("CST commit failed: {e}")))
    }

    pub(super) fn eval_compiled_sq_scalar_at_depth(
        &self,
        compiled: &CompiledSq,
        input_sv: ScalarValue,
        opts: &SqRunOptions<'_>,
        embed_depth: usize,
    ) -> Result<SqQueryResult, QueryError> {
        let mut store = Box::new(VmStore::new(b""));
        let wm = store.const_watermark();
        self.eval_compiled_sq_scalar_with_store(
            compiled,
            &input_sv,
            &mut store,
            wm,
            opts,
            embed_depth,
        )
    }

    pub(super) fn eval_compiled_sq_scalar_with_store(
        &self,
        compiled: &CompiledSq,
        input_sv: &ScalarValue,
        store: &mut VmStore<'static>,
        wm: VmConstWatermark,
        opts: &SqRunOptions<'_>,
        embed_depth: usize,
    ) -> Result<SqQueryResult, QueryError> {
        let input_h = store.from_scalar(input_sv);
        let mut host = Box::new(SqHostBridge::new(
            #[cfg(feature = "cst")]
            None,
            opts.max_steps,
            #[cfg(feature = "cst")]
            false,
        ));
        let res = self.run_vm_sq(compiled, input_h, store, &mut host, opts, embed_depth, 0);
        if !store.reset_row_keeping_consts(wm) {
            *store = VmStore::new(b"");
        }
        res
    }

    fn build_sq_vm_vars(
        &self,
        prog: &crate::ir::JqProgram,
        store: &mut VmStore<'static>,
        opts: &SqRunOptions<'_>,
    ) -> Result<BTreeMap<String, ValueHandle>, QueryError> {
        let mut vars = BTreeMap::new();
        if prog.globals.iter().any(|g| g == "args") {
            let fs = self
                .params
                .iter()
                .map(|(k, v)| (k.clone().into_boxed_str(), v.clone()))
                .collect();
            vars.insert(
                String::from("args"),
                store.from_scalar(&ScalarValue::Struct(fs)),
            );
        }
        if prog.globals.iter().any(|g| g == "sources") {
            let (cancel, exec) = (
                opts.cancel.unwrap_or(&NeverCancel),
                opts.executor.unwrap_or(&InlineExecutor),
            );
            let mut entries = Vec::with_capacity(self.tables.len());
            for (n, s) in &self.tables {
                let kh = store.alloc_owned_str(n.as_bytes());
                let vh = stream_table_source_to_handle(
                    s.as_ref(),
                    store,
                    opts.max_mem_bytes,
                    exec,
                    cancel,
                )?;
                entries.push((kh, vh));
            }
            vars.insert(String::from("sources"), store.alloc_object(entries));
        }
        Ok(vars)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_vm_sq<'src>(
        &self,
        compiled: &CompiledSq,
        input_h: ValueHandle,
        store: &mut VmStore<'src>,
        sq_host: &mut SqHostBridge<'_>,
        opts: &SqRunOptions<'_>,
        embed_depth: usize,
        doc_index: i64,
    ) -> Result<SqQueryResult, QueryError> {
        let Some(prog) = &compiled.bytecode else {
            return Err(QueryError::SqRuntime(String::from(
                "sq program did not lower to bytecode",
            )));
        };
        let mut vars = BTreeMap::new();
        if prog.globals.iter().any(|g| g == "args") {
            let fs = self
                .params
                .iter()
                .map(|(k, v)| (k.clone().into_boxed_str(), v.clone()))
                .collect();
            vars.insert(
                String::from("args"),
                store.from_scalar(&ScalarValue::Struct(fs)),
            );
        }
        if prog.globals.iter().any(|g| g == "sources") {
            let (cancel, exec) = (
                opts.cancel.unwrap_or(&NeverCancel),
                opts.executor.unwrap_or(&InlineExecutor),
            );
            let mut entries = Vec::with_capacity(self.tables.len());
            for (n, s) in &self.tables {
                let mut tmp = VmStore::new(b"");
                let h = stream_table_source_to_handle(
                    s.as_ref(),
                    &mut tmp,
                    opts.max_mem_bytes,
                    exec,
                    cancel,
                )?;
                let sv = handle_to_scalar(h, &tmp);
                entries.push((n.clone().into_boxed_str(), sv));
            }
            vars.insert(
                String::from("sources"),
                store.from_scalar(&ScalarValue::Struct(entries)),
            );
        }
        let extra_inputs = if opts.extra_inputs.is_empty() {
            vec![input_h]
        } else {
            opts.extra_inputs
                .iter()
                .map(|sv| store.from_scalar(sv))
                .collect()
        };
        let cfg = JqRunConfig {
            max_steps: opts.max_steps.max(1),
            max_mem_bytes: opts.max_mem_bytes,
            max_call_depth: opts.max_call_depth.max(4),
            ..JqRunConfig::default()
        };
        let mut embed_hook = RegistryEmbedHook::from_engine(self)
            .with_runtime(cfg, opts.clock, opts.cancel)
            .with_embed_depth(embed_depth)
            .with_sq_opts(opts);
        let mut hooks = JqRuntimeHooks {
            vars,
            extra_inputs,
            doc_index,
            clock: opts.clock,
            cancel: opts.cancel,
            embed_hook: Some(&mut embed_hook),
            json_parse: default_json_parse_hook(),
            sq_host: Some(sq_host),
            ..JqRuntimeHooks::default()
        };
        let outcome = eval_jq_program(prog, input_h, store, cfg, &mut hooks);
        if let Some(err) = outcome.error {
            return Err(QueryError::SqRuntime(err.message));
        }
        let (mem_lim, work_lim) = (
            opts.max_mem_bytes.max(1024 * 1024),
            opts.max_steps.min(4_000_000) as usize,
        );
        let values = outcome
            .outputs
            .into_iter()
            .filter(|h| h.tag() != ValueTag::Absent)
            .map(|h| {
                handle_to_scalar_checked(h, store, mem_lim, work_lim, opts.cancel)
                    .map_err(QueryError::SqRuntime)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(SqQueryResult {
            values,
            used_relational_plan: false,
            used_vm_bytecode: true,
            warnings: compiled.warnings.clone(),
        })
    }
}

// ---------------------------------------------------------------------------
// Host bridge
// ---------------------------------------------------------------------------

struct SqHostBridge<'a> {
    #[cfg(feature = "cst")]
    raw: Option<(&'a [u8], FormatId, Option<&'a str>)>,
    #[cfg(feature = "cst")]
    line_index: Option<LineIndex>,
    #[cfg(feature = "cst")]
    findings: Option<Vec<SqFinding>>,
    #[cfg(not(feature = "cst"))]
    _phantom: core::marker::PhantomData<&'a ()>,
    intents: Vec<UpdateIntent>,
    max_steps: u64,
    regex_cache: RegexCache,
    peg_cache: BTreeMap<String, crate::engine::auto::PegEngine>,
    peg_scratch: crate::engine::auto::PegScratch,
}

impl<'a> SqHostBridge<'a> {
    fn new(
        #[cfg(feature = "cst")] raw: Option<(&'a [u8], FormatId, Option<&'a str>)>,
        max_steps: u64,
        #[cfg(feature = "cst")] collect_findings: bool,
    ) -> Self {
        Self {
            #[cfg(feature = "cst")]
            raw,
            #[cfg(feature = "cst")]
            line_index: None,
            #[cfg(feature = "cst")]
            findings: collect_findings.then(Vec::new),
            #[cfg(not(feature = "cst"))]
            _phantom: core::marker::PhantomData,
            intents: Vec::new(),
            max_steps: max_steps.max(1),
            regex_cache: RegexCache::new(32),
            peg_cache: BTreeMap::new(),
            peg_scratch: crate::engine::auto::PegScratch::new(),
        }
    }
}

impl SqHostHook for SqHostBridge<'_> {
    fn record_update_intent(
        &mut self,
        op_code: u8,
        path_h: ValueHandle,
        node_idx: Option<u32>,
        facet_raw: Option<&str>,
        value_h: ValueHandle,
        extra: Option<&str>,
        src_path_h: ValueHandle,
        src_node_idx: Option<u32>,
        store: &mut VmStore<'_>,
    ) -> Result<(), String> {
        record_intent(
            &mut self.intents,
            op_code,
            path_h,
            node_idx,
            facet_raw,
            value_h,
            extra,
            src_path_h,
            src_node_idx,
            store,
        )
    }

    fn begin_doc_update(&mut self) -> usize {
        self.intents.len()
    }

    fn finish_doc_update(
        &mut self,
        target: ValueHandle,
        mark: usize,
        store: &mut VmStore<'_>,
    ) -> Result<ValueHandle, String> {
        let intents = self.intents.split_off(mark.min(self.intents.len()));
        #[cfg(feature = "cst")]
        if let Some((raw_bytes, format, _)) = self.raw
            && target.as_tree_node() == Some((0, 0))
        {
            let e_str = |e: &dyn core::fmt::Display| alloc::format!("{e}");
            let mut session = EditSession::parse(raw_bytes, format).map_err(|e| e_str(&e))?;
            let (prov, eks) = {
                let (tape, _, prov) = session.project_tape().map_err(|e| e_str(&e))?;
                (prov, collect_existing_keys_for_intents(&tape, &intents))
            };
            let ordered = validate_and_order_intents(intents, &eks)?;
            apply_validated_intents(&mut session, &ordered, &prov, format)
                .map_err(|e| e_str(&e))?;
            let commit = session
                .commit(EditOptions::default())
                .map_err(|e| e_str(&e))?;
            let re = EditSession::parse(&commit.bytes, format).map_err(|e| e_str(&e))?;
            let (ntape, _, _) = re.project_tape().map_err(|e| e_str(&e))?;
            return Ok(store.from_scalar(&ntape.to_scalar(0)));
        }
        let (mut root_sv, mut eks) = (handle_to_scalar(target, store), BTreeMap::new());
        collect_existing_keys_scalar(&root_sv, &mut Vec::new(), &mut eks);
        for it in &validate_and_order_intents(intents, &eks)? {
            apply_intent_in_memory(&mut root_sv, it)?;
        }
        Ok(store.from_scalar(&root_sv))
    }

    fn eval_window(
        &mut self,
        func: &str,
        dirs: &[(bool, Option<bool>)],
        ignore_nulls: bool,
        frame: Option<WindowFrame>,
        part_rows: &[ValueHandle],
        order_rows: &[ValueHandle],
        arg0_vals: &[ValueHandle],
        extra_vals: &[ValueHandle],
        store: &mut VmStore<'_>,
        cancel: Option<&dyn CancelToken>,
    ) -> Result<Vec<ValueHandle>, String> {
        eval_window_via_engine(
            func,
            dirs,
            ignore_nulls,
            frame,
            part_rows,
            order_rows,
            arg0_vals,
            extra_vals,
            store,
            cancel,
        )
    }

    fn max_steps(&self) -> u64 {
        self.max_steps
    }
    fn regex_cache(&mut self) -> Option<&mut RegexCache> {
        Some(&mut self.regex_cache)
    }

    #[cfg(feature = "cst")]
    fn doc_meta(&self) -> Option<(&[u8], &str, Option<&str>)> {
        self.raw.map(|(b, f, file)| (b, f.name(), file))
    }

    #[cfg(feature = "cst")]
    fn line_col(&mut self, src: &[u8], offset: usize) -> Option<(usize, usize)> {
        let (raw, _, _) = self.raw?;
        (src.as_ptr() == raw.as_ptr() && src.len() == raw.len()).then(|| {
            self.line_index
                .get_or_insert_with(|| LineIndex::new(raw))
                .line_col(raw, offset)
        })
    }

    #[cfg(feature = "cst")]
    fn has_finding_sink(&self) -> bool {
        self.findings.is_some()
    }

    #[cfg(feature = "cst")]
    fn record_finding(
        &mut self,
        is_warning: bool,
        message: &str,
        loc: Option<(usize, usize, Option<usize>, Option<usize>)>,
        loc_format: Option<&str>,
        loc_file: Option<&str>,
    ) -> bool {
        let Some(ref mut findings) = self.findings else {
            return false;
        };
        let (format, file) = if loc_format.is_some() || loc_file.is_some() {
            (loc_format.map(String::from), loc_file.map(String::from))
        } else {
            self.raw.map_or((None, None), |(_, f, fl)| {
                (Some(String::from(f.name())), fl.map(String::from))
            })
        };
        findings.push(SqFinding {
            severity: if is_warning {
                SqSeverity::Warning
            } else {
                SqSeverity::Error
            },
            message: String::from(message),
            loc: loc.map(|(offset, length, line, column)| SqLoc {
                offset,
                length,
                line,
                column,
                format,
                file,
            }),
        });
        true
    }

    fn eval_peg(
        &mut self,
        src: &str,
        input: &[u8],
        rule: Option<&str>,
        partial: bool,
        store: &mut VmStore<'_>,
    ) -> Result<Option<(ValueHandle, usize)>, String> {
        use crate::engine::auto::{PegEngine, PegLimits};
        if !self.peg_cache.contains_key(src) {
            if self.peg_cache.len() >= 16 {
                self.peg_cache.clear();
            }
            let pprog = crate::lang::peg::compile(src)
                .map_err(|e| alloc::format!("PEG compile error: {e}"))?;
            let eng = PegEngine::new(pprog).map_err(|e| alloc::format!("PEG engine error: {e}"))?;
            self.peg_cache.insert(String::from(src), eng);
        }
        let (eng, lim) = (&self.peg_cache[src], PegLimits::default());
        let tr = match rule {
            Some(r) => eng.parse_to_tape_with_rule(input, r, partial, &lim, &mut self.peg_scratch),
            None => eng.parse_to_tape(input, partial, &lim, &mut self.peg_scratch),
        };
        let Ok(tr) = tr else {
            return Ok(None);
        };
        let vh = if !tr.tape.nodes().is_empty() {
            store.from_scalar(&tr.tape.to_scalar(0))
        } else {
            store.alloc_owned_str(&input[..tr.end_pos])
        };
        Ok(Some((vh, tr.end_pos)))
    }
}

// ---------------------------------------------------------------------------
// Vectorized `engine::window::eval_window` host bridge
// ---------------------------------------------------------------------------

fn push_win_col(
    scs: &[ScalarValue],
    cols: &mut Vec<ColumnVector<'static>>,
) -> Result<usize, String> {
    let mask = scs.iter().fold(0u8, |m, sv| {
        m | match sv {
            ScalarValue::Null | ScalarValue::Absent => 0,
            ScalarValue::Int64(_) | ScalarValue::Int32(_) => 1,
            ScalarValue::Float64(_) => 2,
            ScalarValue::Utf8(_) => 4,
            ScalarValue::Bool(_) => 8,
            _ => 16,
        }
    });
    let ltype = match mask {
        0 | 1 => LogicalType::Int64,
        2 | 3 => LogicalType::Float64,
        4 => LogicalType::Utf8,
        8 => LogicalType::Bool,
        _ => LogicalType::Variant,
    };
    let ci = cols.len();
    cols.push(scalars_to_column(ltype, scs).map_err(|e| alloc::format!("window col: {e}"))?);
    Ok(ci)
}

#[allow(clippy::too_many_arguments)]
fn eval_window_via_engine(
    func: &str,
    dirs: &[(bool, Option<bool>)],
    ignore_nulls: bool,
    frame: Option<WindowFrame>,
    part_rows: &[ValueHandle],
    order_rows: &[ValueHandle],
    arg0_vals: &[ValueHandle],
    extra_vals: &[ValueHandle],
    st: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<Vec<ValueHandle>, String> {
    let n = part_rows.len().max(order_rows.len()).max(arg0_vals.len());
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut cols = Vec::new();
    let push_tuples = |rows: &[ValueHandle], cols: &mut Vec<ColumnVector<'static>>| {
        let lists: Vec<Vec<ScalarValue>> = rows
            .iter()
            .map(|&r| match handle_to_scalar(r, st) {
                ScalarValue::List(xs) => xs,
                _ => Vec::new(),
            })
            .collect();
        (0..lists.first().map_or(0, Vec::len))
            .map(|ci| {
                let scs: Vec<_> = lists
                    .iter()
                    .map(|row| row.get(ci).cloned().unwrap_or(ScalarValue::Null))
                    .collect();
                push_win_col(&scs, cols)
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let part_idxs = push_tuples(part_rows, &mut cols)?;
    let order_keys: Vec<_> = push_tuples(order_rows, &mut cols)?
        .into_iter()
        .enumerate()
        .map(|(oi, col)| {
            let &(descending, nf) = dirs.get(oi).unwrap_or(&(false, None));
            SortKey {
                col,
                descending,
                nulls_first: nf.unwrap_or(false),
            }
        })
        .collect();
    let orig_col = push_win_col(
        &(0..n)
            .map(|i| ScalarValue::Int64(i as i64))
            .collect::<Vec<_>>(),
        &mut cols,
    )?;
    let arg0_col = (!arg0_vals.is_empty())
        .then(|| {
            push_win_col(
                &arg0_vals
                    .iter()
                    .map(|&h| handle_to_scalar(h, st))
                    .collect::<Vec<_>>(),
                &mut cols,
            )
        })
        .transpose()?;
    let nt = if ignore_nulls {
        NullTreatment::IgnoreNulls
    } else {
        NullTreatment::RespectNulls
    };
    let off = extra_vals
        .first()
        .and_then(|&v| match handle_to_scalar(v, st) {
            ScalarValue::Int64(i) => Some(i),
            ScalarValue::UInt64(u) => i64::try_from(u).ok(),
            _ => None,
        })
        .unwrap_or(1)
        .max(0) as usize;
    let default = extra_vals.get(1).map(|&v| handle_to_scalar(v, st));
    let col = || arg0_col.ok_or_else(|| alloc::format!("{func}() requires arg"));
    let win_op = match func {
        "row_number" => WindowOp::RowNumber,
        "rank" => WindowOp::Rank,
        "dense_rank" => WindowOp::DenseRank,
        "percent_rank" => WindowOp::PercentRank,
        "cume_dist" => WindowOp::CumeDist,
        "count" => arg0_col.map_or(WindowOp::CountStar, WindowOp::Count),
        "sum" => WindowOp::Sum(col()?),
        "avg" | "mean" => WindowOp::Avg(col()?),
        "min" => WindowOp::Min(col()?),
        "max" => WindowOp::Max(col()?),
        "lag" => WindowOp::Lag {
            col: col()?,
            offset: off,
            default,
            null_treatment: nt,
        },
        "lead" => WindowOp::Lead {
            col: col()?,
            offset: off,
            default,
            null_treatment: nt,
        },
        "first_value" => WindowOp::FirstValue {
            col: col()?,
            null_treatment: nt,
        },
        "last_value" => WindowOp::LastValue {
            col: col()?,
            null_treatment: nt,
        },
        "nth_value" => WindowOp::NthValue {
            col: col()?,
            n: off.max(1),
            null_treatment: nt,
        },
        other => return Err(alloc::format!("unsupported window function '{other}'")),
    };
    let has_ord = !order_keys.is_empty();
    let spec = WindowSpec {
        partition_by: part_idxs,
        order_by: order_keys,
        funcs: vec![win_op],
        frame: frame.unwrap_or(WindowFrame {
            kind: if has_ord {
                FrameKind::Range
            } else {
                FrameKind::Rows
            },
            start: FrameBound::UnboundedPreceding,
            end: if has_ord {
                FrameBound::CurrentRow
            } else {
                FrameBound::UnboundedFollowing
            },
            exclude: FrameExclude::NoOthers,
        }),
    };
    let out_batches = crate::engine::eval_window(
        &[super::make_batch(cols, n)],
        &spec,
        CmpMode::Sql3vl,
        &InlineExecutor,
        cancel.unwrap_or(&NeverCancel),
    )
    .map_err(|e| alloc::format!("window execution error: {e}"))?;
    let mut result = vec![ValueHandle::NULL; n];
    for ob in out_batches {
        let vc = ob.columns.len().saturating_sub(1);
        for r in 0..ob.len() {
            let p = ob.sel.as_ref().map_or(r, |s| s[r] as usize);
            if let ScalarValue::Int64(orig) = ob.columns[orig_col].slice_row_typed_scalar(p)
                && (orig as usize) < n
            {
                result[orig as usize] = st.from_scalar(&ob.columns[vc].slice_row_typed_scalar(p));
            }
        }
    }
    Ok(result)
}

#[cfg(feature = "cst")]
fn scalar_to_finding(sv: ScalarValue) -> Option<SqFinding> {
    let ScalarValue::Struct(fs) = sv else {
        return None;
    };
    fn sget<'a>(es: &'a [(Box<str>, ScalarValue)], k: &str) -> Option<&'a ScalarValue> {
        es.iter().rfind(|(fk, _)| fk.as_ref() == k).map(|(_, v)| v)
    }
    fn sstr<'a>(es: &'a [(Box<str>, ScalarValue)], k: &str) -> Option<&'a str> {
        match sget(es, k) {
            Some(ScalarValue::Utf8(s)) => Some(s.as_str()),
            _ => None,
        }
    }
    let su = |es: &[(Box<str>, ScalarValue)], k: &str| match sget(es, k) {
        Some(ScalarValue::Int64(i)) if *i >= 0 => Some(*i as usize),
        _ => None,
    };
    Some(SqFinding {
        severity: if sstr(&fs, "severity") == Some("warning") {
            SqSeverity::Warning
        } else {
            SqSeverity::Error
        },
        message: String::from(sstr(&fs, "message").unwrap_or("")),
        loc: match sget(&fs, "loc") {
            Some(ScalarValue::Struct(lfs)) => Some(SqLoc {
                offset: su(lfs, "offset").unwrap_or(0),
                length: su(lfs, "length").unwrap_or(0),
                line: su(lfs, "line"),
                column: su(lfs, "column"),
                format: sstr(lfs, "format").map(String::from),
                file: sstr(lfs, "file").map(String::from),
            }),
            _ => None,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sq_builtin_table_100_percent_runtime_parity() {
        let eng = QueryEngine::new();
        let opts = SqRunOptions::default();
        let all: Vec<&'static str> = crate::lang::sq::check::all_builtin_names().collect();
        for &name in &all {
            assert!(
                crate::lang::sq::check::lookup_builtin_sig(name).is_some(),
                "missing sig for '{name}'"
            );
        }
        let step = if cfg!(miri) { 10 } else { 1 };
        for &name in all.iter().step_by(step) {
            let sig = crate::lang::sq::check::lookup_builtin_sig(name).unwrap();
            let args: Vec<&str> = (0..sig.min)
                .map(|i| {
                    if (sig.seq_mask & (1u32 << i.min(30))) != 0 || sig.seq_mask == (1u32 << 31) {
                        "[1][*]"
                    } else {
                        "null"
                    }
                })
                .collect();
            let call = alloc::format!("{name}({})", args.join(", "));
            let src = if sig.returns_seq {
                alloc::format!("[{call}]")
            } else {
                call
            };
            if let Err(QueryError::SqRuntime(msg)) =
                eng.query_sq_value(&src, ScalarValue::Null, &opts)
            {
                assert!(
                    !msg.starts_with("unknown sq builtin"),
                    "phantom builtin '{name}' in BUILTIN_TABLE failed with: {msg}"
                );
            }
        }
        for name in crate::lang::sq::check::all_std_builtin_names() {
            assert!(
                crate::lang::sq::check::lookup_builtin_sig(name).is_some(),
                "std builtin '{name}' missing from BUILTIN_TABLE"
            );
        }
    }

    #[cfg(all(feature = "cst", feature = "fmt-yaml"))]
    #[test]
    fn sq_multidoc_yaml_iterates_all_documents() {
        let eng = QueryEngine::new();
        let yaml = b"---\na: 10\n---\na: 20\n---\na: 30\n";
        let res = eng
            .query_sq_doc("input.a", yaml, FormatId::Yaml, &SqRunOptions::default())
            .unwrap();
        assert_eq!(
            res.values,
            vec![
                ScalarValue::Int64(10),
                ScalarValue::Int64(20),
                ScalarValue::Int64(30),
            ]
        );
    }

    #[test]
    fn query_sq_into_sink_streams_relational_and_vm_paths() {
        use crate::engine::CollectBatchSink;
        use crate::lang::sql::TableSchema;
        use crate::ops::query::BatchTableSource;
        use alloc::sync::Arc;

        let schema =
            TableSchema::from_pairs([("id", LogicalType::Int64), ("v", LogicalType::Int64)]);
        let src = Arc::new(
            BatchTableSource::from_rows(
                schema,
                &[
                    vec![ScalarValue::Int64(1), ScalarValue::Int64(10)],
                    vec![ScalarValue::Int64(2), ScalarValue::Int64(25)],
                ],
            )
            .unwrap(),
        );
        let eng = QueryEngine::new().with_primary(src);

        // Relational fast path
        let mut rel_sink = CollectBatchSink::new();
        let rel_meta = eng
            .query_sq_into_sink(
                "for r in input { where r.v >= 10; yield r.id }",
                &SqRunOptions::default(),
                &mut rel_sink,
            )
            .unwrap();
        assert_eq!(rel_meta.column_names.len(), 1);
        assert_eq!(
            super::super::exec::batches_to_rows(&rel_sink.into_batches()),
            vec![vec![ScalarValue::Int64(1)], vec![ScalarValue::Int64(2)]]
        );

        // VM fallback path (count(input) does not lower to relational plan)
        let mut vm_sink = CollectBatchSink::new();
        let _ = eng
            .query_sq_into_sink("count(input)", &SqRunOptions::default(), &mut vm_sink)
            .unwrap();
        assert_eq!(
            super::super::exec::batches_to_rows(&vm_sink.into_batches()),
            vec![vec![ScalarValue::Int64(2)]]
        );
    }
}
