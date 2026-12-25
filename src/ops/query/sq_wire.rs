//! Thin `sq` engine bridge wiring [`CompiledSq`] onto the unified vectorized [`PlanArena`]
//! (`PipelineGraph`), unified `JqSession` VM (`EvalDialect::Sq`, zero-copy `TreeTape` +
//! `TreeFacts`), lossless CST [`EditSession`], and [`SqEmbedProvider`].

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::engine::auto::RegexCache;
use crate::engine::vm::{
    DEFAULT_MAX_STEPS, JqEmbedHook, JqRunConfig, JqRuntimeHooks, SqHostHook, ValueHandle, ValueTag,
    VmStore, eval_jq_program, handle_to_scalar, handle_to_scalar_checked,
};
use crate::host::{CancelToken, Clock, Executor, InlineExecutor, NeverCancel, NoopClock};
use crate::ir::{
    CmpMode, FrameBound, FrameExclude, FrameKind, JqEmbedSpec, NullTreatment, SortKey, WindowFrame,
    WindowOp, WindowSpec,
};
#[cfg(feature = "cst")]
use crate::ir::{JqProgram, Op};
use crate::lang::sq::ast::RelPos;
use crate::lang::sq::update::{
    UpdateFacet, UpdateIntent, UpdatePathStep, validate_and_order_intents,
};
use crate::lang::sq::{
    CompiledSq, SqCompileOptions, SqTableSchema, SqWarning, compile_sq_with_options,
};
#[cfg(feature = "cst")]
use crate::lang::sq::{SqProgramMode, SqWrapMode};
use crate::model::columnar::{ColumnVector, LogicalType, OwnedBatch, ScalarValue};
#[cfg(feature = "cst")]
use crate::model::{LineIndex, NodeKind};
use crate::model::{TreeTape, format::FormatId};
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use crate::ops::edit::BatchEditOp;
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use crate::ops::edit::fast_json::{
    SurgicalJsonTapeEdit, decode_json_utf8, format_verified_json_scalar,
    try_apply_surgical_json_tape_edits,
};
#[cfg(feature = "cst")]
use crate::ops::edit::{
    CommitResult, EditOptions, EditSession, EditStep, EditTarget, FactEdit, FactSelector,
    InsertSpec, Position, ValueSpec, resolve_tape_path,
};

use super::jq_wire::{
    RegistryEmbedHook, default_json_parse_hook, project_embed_handles, scalars_to_variant_batches,
    validate_embed_tag,
};
use super::{EmbedProvider, QueryEngine, QueryError, QueryPlan, TableSource, scalars_to_column};

use super::MAX_EMBED_DEPTH;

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

/// Built-in [`EmbedProvider`] executing `~sq{ ... }` from SQL and `jq`.
pub(super) struct SqEmbedProvider;
impl EmbedProvider for SqEmbedProvider {
    fn eval_embed(
        &self,
        _: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        eval_sq_embed_at_depth(body, input, 1)
    }
}

fn eval_sq_embed_at_depth(
    body: &str,
    input: &[OwnedBatch],
    embed_depth: usize,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    if embed_depth > MAX_EMBED_DEPTH {
        return Err(QueryError::Embed(String::from(
            "embedded query nesting depth limit exceeded",
        )));
    }
    let eng = QueryEngine::new();
    let vals = batches_to_scalars(input, None, false, false);
    let opts = SqRunOptions {
        extra_inputs: vals.clone(),
        ..SqRunOptions::default()
    };
    let doc = match vals.len() {
        0 => ScalarValue::Null,
        1 => {
            let single = vals.into_iter().next().unwrap();
            #[cfg(feature = "fmt-json")]
            if let ScalarValue::Utf8(ref s) = single
                && matches!(s.trim().as_bytes().first(), Some(b'{' | b'['))
                && let Ok(tape) = crate::formats::json::build(s.trim().as_bytes())
                && !tape.nodes().is_empty()
            {
                tape.to_scalar(0)
            } else {
                single
            }
            #[cfg(not(feature = "fmt-json"))]
            single
        }
        _ => ScalarValue::List(vals),
    };
    let compiled = eng.compile_sq_with_options(body, &opts.compile)?;
    let out = eng.eval_compiled_sq_scalar_at_depth(&compiled, doc, &opts, embed_depth)?;
    Ok((
        vec![String::from("value")],
        scalars_to_variant_batches(&out.values)?,
    ))
}

/// Executes a `~sq{ ... }` embed per row over SQL batches while preserving input column names.
pub(super) fn eval_sq_embed_batches_at_depth(
    body: &str,
    col_names: &[String],
    batches: &[OwnedBatch],
    engine: Option<&QueryEngine>,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
    embed_depth: usize,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    if embed_depth > MAX_EMBED_DEPTH {
        return Err(QueryError::Embed(String::from(
            "embedded query nesting depth limit exceeded",
        )));
    }
    let owned = engine.is_none().then(QueryEngine::new);
    let eng = engine.unwrap_or_else(|| owned.as_ref().unwrap());
    let opts = SqRunOptions {
        clock,
        cancel,
        ..SqRunOptions::default()
    };
    let compiled = eng.compile_sq_with_options(body, &opts.compile)?;
    let mut out = Vec::new();
    let rows = if batches.is_empty() {
        vec![ScalarValue::Null]
    } else {
        batches_to_scalars(batches, Some(col_names), false, false)
    };
    for row_sv in rows {
        out.extend(
            eng.eval_compiled_sq_scalar_at_depth(&compiled, row_sv, &opts, embed_depth)?
                .values,
        );
    }
    Ok((
        vec![String::from("value")],
        scalars_to_variant_batches(&out)?,
    ))
}

fn batches_to_scalars(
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

fn table_source_to_scalar(
    src: &dyn TableSource,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<ScalarValue, QueryError> {
    let names: Vec<String> = src
        .table_schema()
        .columns
        .iter()
        .map(|c| c.name.clone())
        .collect();
    let batches = src.scan(None, &[], exec, cancel)?;
    Ok(ScalarValue::List(batches_to_scalars(
        &batches,
        Some(&names),
        false,
        true,
    )))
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
            let root = plan.root().and_then(|rid| plan.node(rid));
            let (output_names, output_schema) = root
                .map(|n| (n.output_names.clone(), n.output_schema.clone()))
                .unwrap_or_default();
            let (_, opt_cfg) = self.build_catalog_and_opt_cfg();
            let optimized = crate::engine::opt::optimize_plan(plan.clone(), &opt_cfg)?;
            let qp = QueryPlan {
                logical_plan: plan,
                optimized,
                output_names: output_names.clone(),
                output_schema,
                param_names: Vec::new(),
            };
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
        let input_sv = match &self.primary {
            Some(p) => table_source_to_scalar(p.as_ref(), exec, cancel)?,
            None => ScalarValue::Null,
        };
        self.eval_compiled_sq_scalar_at_depth(&compiled, input_sv, opts, 0)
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
                .eval_tape_with_facts(compiled, (src, format), tape, None, opts, false)?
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
            )
        }
    }

    #[cfg(feature = "cst")]
    fn eval_tape_with_facts(
        &self,
        compiled: &CompiledSq,
        src: (&[u8], FormatId),
        tape: &TreeTape<'_>,
        facts: Option<&crate::model::facts::TreeFacts>,
        opts: &SqRunOptions<'_>,
        collect_findings: bool,
    ) -> Result<(SqQueryResult, Vec<SqFinding>, Vec<UpdateIntent>), QueryError> {
        let (bytes, format) = src;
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
        let parse_err = |e: &dyn core::fmt::Display| {
            QueryError::SqRuntime(alloc::format!("document parse error: {e}"))
        };
        #[cfg(feature = "fmt-json")]
        if format == FormatId::Json {
            let (src_utf8, _) = decode_json_utf8(bytes).map_err(|e| parse_err(&e))?;
            let tape = crate::formats::json::build(src_utf8.as_ref()).map_err(|e| parse_err(&e))?;
            let (res, findings, _) = self.eval_tape_with_facts(
                compiled,
                (src_utf8.as_ref(), format),
                &tape,
                None,
                opts,
                collect_findings,
            )?;
            return Ok((res, findings));
        }
        let session = EditSession::parse_encoded(bytes, None, format).map_err(|e| parse_err(&e))?;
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
            self.eval_tape_with_facts(compiled, src, tape, facts, opts, false)?;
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

        #[cfg(feature = "fmt-config")]
        if format == FormatId::Hcl
            && let Some(sets) = compiled
                .bytecode
                .as_ref()
                .and_then(extract_static_root_sets)
        {
            if opts.cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(QueryError::SqRuntime(String::from("cancelled")));
            }
            let steps: Vec<_> = sets
                .iter()
                .map(|(k, _)| [EditStep::Key(k.as_str())])
                .collect();
            let ops: Vec<_> = steps
                .iter()
                .zip(&sets)
                .map(|(p, (_, v))| BatchEditOp::Set {
                    path: p.as_slice(),
                    value: v.clone(),
                })
                .collect();
            if let Some(c) = EditSession::try_fast_hcl_commit(bytes, &ops, edit_opts)
                .map_err(|e| QueryError::SqRuntime(alloc::format!("document parse error: {e}")))?
            {
                return Ok(c);
            }
        }

        #[cfg(feature = "fmt-json")]
        let precomputed = if format == FormatId::Json {
            if let Some(sets) = compiled
                .bytecode
                .as_ref()
                .and_then(extract_static_root_sets)
            {
                if opts.cancel.is_some_and(CancelToken::is_cancelled) {
                    return Err(QueryError::SqRuntime(String::from("cancelled")));
                }
                let steps: Vec<_> = sets
                    .iter()
                    .map(|(k, _)| [EditStep::Key(k.as_str())])
                    .collect();
                let ops: Vec<_> = steps
                    .iter()
                    .zip(&sets)
                    .map(|(p, (_, v))| BatchEditOp::Set {
                        path: p.as_slice(),
                        value: v.clone(),
                    })
                    .collect();
                if let Some(c) =
                    EditSession::try_fast_json_commit(bytes, &ops, edit_opts).map_err(|e| {
                        QueryError::SqRuntime(alloc::format!("document parse error: {e}"))
                    })?
                {
                    return Ok(c);
                }
            }
            let (src_utf8, enc) = decode_json_utf8(bytes)
                .map_err(|e| QueryError::SqRuntime(alloc::format!("document parse error: {e}")))?;
            let src = src_utf8.as_ref();
            let tape = crate::formats::json::build(src)
                .map_err(|e| QueryError::SqRuntime(alloc::format!("document parse error: {e}")))?;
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

        let mut session = EditSession::parse_encoded(bytes, None, format)
            .map_err(|e| QueryError::SqRuntime(alloc::format!("document parse error: {e}")))?;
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
        let input_h = store.from_scalar(&input_sv);
        let mut host = Box::new(SqHostBridge::new(
            #[cfg(feature = "cst")]
            None,
            opts.max_steps,
            #[cfg(feature = "cst")]
            false,
        ));
        self.run_vm_sq(compiled, input_h, &mut store, &mut host, opts, embed_depth)
    }

    fn run_vm_sq<'src>(
        &self,
        compiled: &CompiledSq,
        input_h: ValueHandle,
        store: &mut VmStore<'src>,
        sq_host: &mut SqHostBridge<'_>,
        opts: &SqRunOptions<'_>,
        embed_depth: usize,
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
            let fs = self
                .tables
                .iter()
                .map(|(n, s)| {
                    Ok((
                        n.clone().into_boxed_str(),
                        table_source_to_scalar(s.as_ref(), exec, cancel)?,
                    ))
                })
                .collect::<Result<Vec<_>, QueryError>>()?;
            vars.insert(
                String::from("sources"),
                store.from_scalar(&ScalarValue::Struct(fs)),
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
        let mut embed_hook = SqDepthEmbedHook {
            engine: self,
            cfg,
            opts,
            embed_depth,
        };
        let mut hooks = JqRuntimeHooks {
            vars,
            extra_inputs,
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
// Depth-tracked embed hook & host bridge
// ---------------------------------------------------------------------------

struct SqDepthEmbedHook<'a> {
    engine: &'a QueryEngine,
    cfg: JqRunConfig,
    opts: &'a SqRunOptions<'a>,
    embed_depth: usize,
}

impl JqEmbedHook for SqDepthEmbedHook<'_> {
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
        if self.opts.cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(String::from("cancelled"));
        }
        let (lang, _) = validate_embed_tag(&spec.lang).map_err(|e| alloc::format!("{e}"))?;
        if lang == "sq" && !self.engine.embeds.is_custom("sq") {
            let compiled = Box::new(
                self.engine
                    .compile_sq_with_options(&spec.body, &self.opts.compile)
                    .map_err(|e| alloc::format!("{e}"))?,
            );
            let in_sv = handle_to_scalar_checked(
                input,
                store,
                self.opts.max_mem_bytes.max(1024 * 1024),
                self.opts.max_steps.min(4_000_000) as usize,
                self.opts.cancel,
            )?;
            let mut sub_opts = self.opts.clone();
            sub_opts.extra_inputs = vec![in_sv.clone()];
            let res = self
                .engine
                .eval_compiled_sq_scalar_at_depth(&compiled, in_sv, &sub_opts, self.embed_depth + 1)
                .map_err(|e| alloc::format!("{e}"))?;
            let outs: Vec<ValueHandle> = res.values.iter().map(|v| store.from_scalar(v)).collect();
            return project_embed_handles(spec.mode, outs, self.cfg, self.opts.cancel, store);
        }
        RegistryEmbedHook::from_engine(self.engine)
            .with_runtime(self.cfg, self.opts.clock, self.opts.cancel)
            .with_embed_depth(self.embed_depth)
            .eval_embed(spec, input, arg2, store)
    }
}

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

fn decode_path_handle(h: ValueHandle, store: &VmStore<'_>) -> Result<Vec<UpdatePathStep>, String> {
    let ScalarValue::List(xs) = handle_to_scalar(h, store) else {
        return Ok(Vec::new());
    };
    xs.into_iter()
        .map(|x| match x {
            ScalarValue::Utf8(s) => Ok(UpdatePathStep::Key(s)),
            ScalarValue::Int64(i) if i >= 0 => Ok(UpdatePathStep::Index(i as usize)),
            _ => Err(String::from("invalid path step in update lvalue")),
        })
        .collect()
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
        let (order, path, absent) = (
            self.intents.len(),
            decode_path_handle(path_h, store)?,
            value_h.tag() == ValueTag::Absent,
        );
        let facet = facet_raw.and_then(|s| {
            s.strip_prefix('&')
                .map(|a| UpdateFacet::Attr(String::from(a)))
                .or_else(|| {
                    s.strip_prefix('@')
                        .map(|f| UpdateFacet::Fact(String::from(f)))
                })
        });
        let val = || handle_to_scalar(value_h, store);
        let parent = || path[..path.len().saturating_sub(1)].to_vec();
        let rel = |after: bool| if after { RelPos::After } else { RelPos::Before };
        let intent = match op_code {
            0 if absent => {
                return Err(String::from(
                    "cannot assign 'absent' with 'set' (use 'set?' to skip absent values or 'drop' to delete)",
                ));
            }
            0 | 1 if !absent => match facet {
                Some(facet) => UpdateIntent::SetFacet {
                    path,
                    node_idx,
                    facet,
                    value: val(),
                },
                None => UpdateIntent::SetValue {
                    path,
                    node_idx,
                    value: val(),
                    autovivify: true,
                },
            },
            2 => match facet {
                Some(facet) => UpdateIntent::DeleteFacet {
                    path,
                    node_idx,
                    facet,
                },
                None if node_idx.is_some() || !path.is_empty() => UpdateIntent::Drop {
                    path,
                    node_idx: node_idx.unwrap_or(0),
                },
                None => return Ok(()),
            },
            3 => UpdateIntent::Rename {
                path,
                node_idx: node_idx.unwrap_or(0),
                new_key: String::from(extra.ok_or_else(|| String::from("rename missing new_key"))?),
            },
            4 | 5 if !absent => UpdateIntent::Insert {
                container_path: parent(),
                anchor_path: path,
                anchor_node_idx: node_idx.unwrap_or(0),
                pos: rel(op_code == 5),
                key: extra.map(String::from),
                value: val(),
                order,
            },
            6 | 7 => UpdateIntent::Move {
                container_path: parent(),
                target_path: decode_path_handle(src_path_h, store)?,
                target_node_idx: src_node_idx.unwrap_or(0),
                anchor_path: path,
                anchor_node_idx: node_idx.unwrap_or(0),
                pos: rel(op_code == 7),
                order,
            },
            8 if !absent => UpdateIntent::Append {
                container_path: path,
                container_node_idx: node_idx,
                value: val(),
                order,
            },
            9 if !absent => UpdateIntent::Prepend {
                container_path: path,
                container_node_idx: node_idx,
                value: val(),
                order,
            },
            10 => {
                let ScalarValue::Struct(es) = val() else {
                    return Err(String::from(
                        "merge requires an object on the right-hand side",
                    ));
                };
                UpdateIntent::Merge {
                    path,
                    node_idx,
                    entries: es
                        .into_iter()
                        .map(|(k, v)| (String::from(k.as_ref()), v))
                        .collect(),
                }
            }
            _ => return Ok(()),
        };
        self.intents.push(intent);
        Ok(())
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

#[cfg(all(feature = "cst", feature = "fmt-json"))]
fn extract_static_root_sets(prog: &JqProgram) -> Option<Vec<(String, ValueSpec)>> {
    #[rustfmt::skip]
    const PAT: [Op; 23] = [
        Op::PushConst, Op::Comma, Op::Pop, Op::PushConst, Op::StoreLocal, Op::LoadInput,
        Op::StoreLocal, Op::LoadLocal, Op::Field, Op::StoreLocal, Op::LoadLocal, Op::CallBuiltin,
        Op::StoreLocal, Op::PushConst, Op::LoadLocal, Op::LoadLocal, Op::PushConst, Op::PushConst,
        Op::PushConst, Op::PushConst, Op::PushConst, Op::CallBuiltin, Op::Pop,
    ];
    let code = &prog.code;
    if !prog.funcs.is_empty()
        || !prog.globals.is_empty()
        || !prog.embeds.is_empty()
        || !prog.patterns.is_empty()
        || code.len() < 26
        || code[0].op != Op::Jump
        || code[0].imm32 != 1
        || code[code.len() - 1].op != Op::Ret
        || code[code.len() - 2].op != Op::PushConst
    {
        return None;
    }
    let body = &code[1..code.len() - 2];
    if !body.len().is_multiple_of(23) {
        return None;
    }
    let is_null = |imm: u32| matches!(prog.consts.get(imm as usize), Some(ScalarValue::Null));
    let is_bi = |ins: crate::ir::Instr, id: u16| {
        (ins.flags & Op::BUILTIN_BY_ID) != 0 && ins.imm32 == u32::from(id)
    };
    body.as_chunks::<23>()
        .0
        .iter()
        .enumerate()
        .map(|(ci, b)| {
            if !b.iter().zip(PAT).all(|(ins, op)| ins.op == op)
                || b[1].imm32 as usize != 1 + ci * 23 + 22
                || !is_bi(b[11], Op::SQ_BI_TREE_NODE_IDX)
                || !is_bi(b[21], Op::SQ_BI_EMIT_INTENT)
                || !matches!(
                    prog.consts.get(b[13].imm32 as usize),
                    Some(ScalarValue::Int64(0))
                )
                || b[14].reg_a != b[4].reg_a
                || b[15].reg_a != b[12].reg_a
                || ![b[0], b[16], b[18], b[19], b[20]]
                    .into_iter()
                    .all(|x| is_null(x.imm32))
            {
                return None;
            }
            let Some(ScalarValue::List(ks)) = prog.consts.get(b[3].imm32 as usize) else {
                return None;
            };
            let [ScalarValue::Utf8(key)] = ks.as_slice() else {
                return None;
            };
            let val = prog.consts.get(b[17].imm32 as usize)?;
            if prog.key_consts.get(b[8].imm32 as usize).map(String::as_str) != Some(key.as_str())
                || matches!(val, ScalarValue::Absent)
                || matches!(val, ScalarValue::Float64(f) if !f.is_finite())
            {
                return None;
            }
            Some((key.clone(), ValueSpec::from_scalar(val)))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Finding decoding + lossless CST / in-memory update application
// ---------------------------------------------------------------------------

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

fn collect_existing_keys_scalar(
    v: &ScalarValue,
    path: &mut Vec<UpdatePathStep>,
    out: &mut BTreeMap<Vec<UpdatePathStep>, BTreeSet<String>>,
) {
    match v {
        ScalarValue::Struct(entries) => {
            out.insert(
                path.clone(),
                entries
                    .iter()
                    .map(|(k, _)| String::from(k.as_ref()))
                    .collect(),
            );
            for (k, child) in entries {
                path.push(UpdatePathStep::Key(String::from(k.as_ref())));
                collect_existing_keys_scalar(child, path, out);
                path.pop();
            }
        }
        ScalarValue::List(elems) => {
            for (i, child) in elems.iter().enumerate() {
                path.push(UpdatePathStep::Index(i));
                collect_existing_keys_scalar(child, path, out);
                path.pop();
            }
        }
        _ => {}
    }
}

#[cfg(feature = "cst")]
fn collect_existing_keys_for_intents(
    tape: &TreeTape<'_>,
    intents: &[UpdateIntent],
) -> BTreeMap<Vec<UpdatePathStep>, BTreeSet<String>> {
    let mut out = BTreeMap::new();
    if !intents.iter().any(|it| {
        matches!(
            it,
            UpdateIntent::Rename { .. } | UpdateIntent::Insert { key: Some(_), .. }
        )
    }) {
        return out;
    }
    if tape
        .nodes()
        .first()
        .and_then(|n| n.kind())
        .is_some_and(NodeKind::is_markup)
    {
        collect_existing_keys_scalar(&tape.to_scalar(0), &mut Vec::new(), &mut out);
        return out;
    }
    let (mut buf, nodes) = (Vec::new(), tape.nodes());
    for it in intents {
        let parent_path = match it {
            UpdateIntent::Rename { path, .. } if !path.is_empty() => &path[..path.len() - 1],
            UpdateIntent::Insert {
                container_path,
                key: Some(_),
                ..
            } => container_path.as_slice(),
            _ => continue,
        };
        if out.contains_key(parent_path) {
            continue;
        }
        let Some(cidx) = resolve_tape_path(tape, &as_edit_steps(parent_path), false) else {
            continue;
        };
        if nodes[cidx].kind() != Some(NodeKind::Object) {
            continue;
        }
        let end = cidx
            .saturating_add(nodes[cidx].n() as usize)
            .min(nodes.len());
        let (mut keys, mut p) = (BTreeSet::new(), cidx + 1);
        while p + 1 < end {
            keys.insert(tape.decode_string_lossy(nodes[p], &mut buf));
            p = tape.next_sibling(p + 1);
        }
        out.insert(parent_path.to_vec(), keys);
    }
    out
}

#[cfg(feature = "cst")]
fn apply_validated_intents(
    session: &mut EditSession,
    ordered: &[UpdateIntent],
    prov: &[crate::model::cst::editor::TapeProvenance],
    format: FormatId,
) -> Result<(), QueryError> {
    if ordered.is_empty() {
        return Ok(());
    }
    let rcid = |n: u32, s: &mut EditSession| {
        prov.get(n as usize)
            .and_then(|&p| s.resolve_provenance_for_edit(p).ok())
    };
    let rel = |p: RelPos, a| {
        if p == RelPos::Before {
            Position::Before(a)
        } else {
            Position::After(a)
        }
    };
    let me = |e: crate::ops::edit::EditError| {
        QueryError::SqRuntime(alloc::format!("CST update failed: {e}"))
    };
    let anc = |n: u32, ap: &[UpdatePathStep], s: &mut EditSession| {
        rcid(n, s).map_or_else(
            || s.resolve(EditTarget::Path(&as_edit_steps(ap))).map_err(me),
            Ok,
        )
    };
    macro_rules! on_tgt {
        ($s:expr, $cid:expr, $path:expr, |$t:ident| $body:expr) => {{
            let steps = as_edit_steps($path);
            let $t = $cid.map_or(EditTarget::Path(&steps), EditTarget::Node);
            $body.map_err(me)?;
        }};
    }
    session.transaction(|s| {
        for it in ordered {
            match it {
                UpdateIntent::SetValue {
                    path,
                    node_idx,
                    value,
                    autovivify,
                } => {
                    let v = ValueSpec::from_scalar(value);
                    match node_idx.and_then(|n| rcid(n, s)) {
                        Some(cid) => s.set(EditTarget::Node(cid), v).map_err(me)?,
                        None => s
                            .set_path(&as_edit_steps(path), v, *autovivify)
                            .map_err(me)?,
                    }
                }
                UpdateIntent::Merge { path, entries, .. } => {
                    let mut steps = as_edit_steps(path);
                    for (k, val) in entries {
                        steps.push(EditStep::Key(k));
                        s.set_path(&steps, ValueSpec::from_scalar(val), true)
                            .map_err(me)?;
                        steps.pop();
                    }
                }
                UpdateIntent::SetFacet {
                    path,
                    node_idx,
                    facet,
                    value,
                } => {
                    let edit = build_fact_edit(facet, value, format)?;
                    let sel = edit
                        .is_none()
                        .then(|| build_fact_selector(facet))
                        .transpose()?;
                    let cid = node_idx.and_then(|n| rcid(n, s));
                    on_tgt!(s, cid, path, |t| match edit {
                        Some(f) => s.set_fact(t, f),
                        None => s.delete_fact(t, sel.unwrap()),
                    });
                }
                UpdateIntent::DeleteFacet {
                    path,
                    node_idx,
                    facet,
                } => {
                    let (sel, cid) = (
                        build_fact_selector(facet)?,
                        node_idx.and_then(|n| rcid(n, s)),
                    );
                    on_tgt!(s, cid, path, |t| s.delete_fact(t, sel));
                }
                UpdateIntent::Rename {
                    path,
                    node_idx,
                    new_key,
                } => {
                    let cid = rcid(*node_idx, s);
                    on_tgt!(s, cid, path, |t| s.rename(t, new_key));
                }
                UpdateIntent::Drop { path, node_idx } => {
                    let cid = rcid(*node_idx, s);
                    on_tgt!(s, cid, path, |t| s.delete(t));
                }
                UpdateIntent::Move {
                    container_path,
                    target_path,
                    target_node_idx,
                    anchor_path,
                    anchor_node_idx,
                    pos,
                    ..
                } => {
                    let (a, cid, dp) = (
                        anc(*anchor_node_idx, anchor_path, s)?,
                        rcid(*target_node_idx, s),
                        as_edit_steps(container_path),
                    );
                    on_tgt!(s, cid, target_path, |t| s.move_node(
                        t,
                        EditTarget::Path(&dp),
                        rel(*pos, a)
                    ));
                }
                UpdateIntent::Append {
                    container_path,
                    container_node_idx,
                    value,
                    ..
                }
                | UpdateIntent::Prepend {
                    container_path,
                    container_node_idx,
                    value,
                    ..
                } => {
                    let pos = if matches!(it, UpdateIntent::Append { .. }) {
                        Position::Last
                    } else {
                        Position::First
                    };
                    let cid = container_node_idx.and_then(|n| rcid(n, s));
                    on_tgt!(s, cid, container_path, |t| s.insert(
                        t,
                        pos,
                        InsertSpec::Item(ValueSpec::from_scalar(value))
                    ));
                }
                UpdateIntent::Insert {
                    container_path,
                    anchor_path,
                    anchor_node_idx,
                    pos,
                    key,
                    value,
                    ..
                } => {
                    let (a, v) = (
                        anc(*anchor_node_idx, anchor_path, s)?,
                        ValueSpec::from_scalar(value),
                    );
                    let spec = match key {
                        Some(k) => InsertSpec::Member {
                            key: k.clone(),
                            value: v,
                        },
                        None => InsertSpec::Item(v),
                    };
                    s.insert(
                        EditTarget::Path(&as_edit_steps(container_path)),
                        rel(*pos, a),
                        spec,
                    )
                    .map_err(me)?;
                }
            }
        }
        Ok(())
    })
}

#[cfg(feature = "cst")]
fn build_fact_selector(facet: &UpdateFacet) -> Result<FactSelector, QueryError> {
    match facet {
        UpdateFacet::Attr(name) => Ok(FactSelector::XmlAttr(name.clone())),
        UpdateFacet::Fact(raw) => match crate::engine::vm::canonical_fact_name(raw) {
            "comment" => Ok(FactSelector::HeadComment),
            "comment_inline" => Ok(FactSelector::InlineComment),
            "comment_foot" => Ok(FactSelector::FooterComment),
            "tag" => Ok(FactSelector::YamlTag),
            "anchor" => Ok(FactSelector::YamlAnchor),
            other => Err(QueryError::SqRuntime(alloc::format!(
                "unsupported fact selector '@{other}'"
            ))),
        },
    }
}

#[cfg(feature = "cst")]
fn build_fact_edit(
    facet: &UpdateFacet,
    val: &ScalarValue,
    format: FormatId,
) -> Result<Option<FactEdit>, QueryError> {
    let req_str = |msg: &str| match val {
        ScalarValue::Utf8(s) => Ok(s.clone()),
        _ => Err(QueryError::SqRuntime(String::from(msg))),
    };
    let err = |m: String| Err(QueryError::SqRuntime(m));
    match facet {
        UpdateFacet::Attr(name) if format != FormatId::Xml => err(alloc::format!(
            "format '{}' does not support XML attribute '&{name}'",
            format.name()
        )),
        UpdateFacet::Attr(name) => Ok(Some(FactEdit::XmlAttr {
            name: name.clone(),
            value: req_str("attribute value must be a string")?,
        })),
        UpdateFacet::Fact(raw) => match crate::engine::vm::canonical_fact_name(raw) {
            c @ ("name" | "namespace" | "content" | "pi" | "doctype" | "directives" | "merge") => {
                err(alloc::format!("fact '@{c}' is read-only"))
            }
            c @ ("comment" | "comment_inline" | "comment_foot") => {
                if format == FormatId::Json {
                    return err(String::from("plain JSON does not support comments"));
                }
                let text = match val {
                    ScalarValue::List(xs) if xs.is_empty() => return Ok(None),
                    ScalarValue::List(xs) => xs
                        .iter()
                        .map(|x| match x {
                            ScalarValue::Utf8(s) => Ok(s.as_str()),
                            _ => Err(QueryError::SqRuntime(String::from(
                                "comment array elements must be strings",
                            ))),
                        })
                        .collect::<Result<Vec<_>, _>>()?
                        .join("\n"),
                    ScalarValue::Utf8(s) => s.clone(),
                    _ => {
                        return err(String::from(
                            "comment fact must be a string or array of strings",
                        ));
                    }
                };
                Ok(Some(match c {
                    "comment" => FactEdit::HeadComment(text),
                    "comment_inline" => FactEdit::InlineComment(text),
                    _ => FactEdit::FooterComment(text),
                }))
            }
            c @ ("tag" | "anchor") if format != FormatId::Yaml => err(alloc::format!(
                "format '{}' does not support YAML {c}s",
                format.name()
            )),
            c @ ("tag" | "anchor") => {
                let s = req_str(&alloc::format!("{c} must be a string"))?;
                Ok(Some(if c == "tag" {
                    FactEdit::YamlTag(s)
                } else {
                    FactEdit::YamlAnchor(s)
                }))
            }
            c => err(alloc::format!(
                "unsupported writable fact '@{c}' for format '{}'",
                format.name()
            )),
        },
    }
}

#[cfg(feature = "cst")]
fn as_edit_steps(p: &[UpdatePathStep]) -> Vec<EditStep<'_>> {
    p.iter()
        .map(|s| match s {
            UpdatePathStep::Key(k) => EditStep::Key(k.as_str()),
            UpdatePathStep::Index(i) => EditStep::Index(*i),
        })
        .collect()
}

fn walk_mut<'a>(
    mut cur: &'a mut ScalarValue,
    path: &[UpdatePathStep],
    autovivify: bool,
) -> Option<&'a mut ScalarValue> {
    for step in path {
        cur = match (cur, step) {
            (ScalarValue::Struct(es), UpdatePathStep::Key(k)) => {
                if let Some(p) = es.iter().position(|(ek, _)| ek.as_ref() == k.as_str()) {
                    &mut es[p].1
                } else if autovivify {
                    es.push((k.clone().into_boxed_str(), ScalarValue::Struct(Vec::new())));
                    &mut es.last_mut().unwrap().1
                } else {
                    return None;
                }
            }
            (ScalarValue::List(xs), UpdatePathStep::Index(i)) if *i < xs.len() => &mut xs[*i],
            _ => return None,
        };
    }
    Some(cur)
}

fn eval_intent_steps(
    root: &mut ScalarValue,
    parent: &[UpdatePathStep],
    step: &UpdatePathStep,
    insert: Option<(RelPos, Option<Box<str>>, ScalarValue)>,
) -> Result<(Option<Box<str>>, ScalarValue), String> {
    let cont = walk_mut(root, parent, false).ok_or_else(|| String::from("container not found"))?;
    if let Some((pos, key, value)) = insert {
        let adj = |i: usize| i + usize::from(pos != RelPos::Before);
        match (cont, step, key) {
            (ScalarValue::List(xs), UpdatePathStep::Index(i), None) if *i < xs.len() => {
                xs.insert(adj(*i), value)
            }
            (ScalarValue::Struct(es), UpdatePathStep::Key(ak), Some(k)) => {
                let p = es
                    .iter()
                    .position(|(ek, _)| ek.as_ref() == ak.as_str())
                    .ok_or_else(|| String::from("anchor key not found"))?;
                es.insert(adj(p), (k, value));
            }
            _ => return Err(String::from("invalid insert/move target or anchor")),
        }
        return Ok((None, ScalarValue::Null));
    }
    match (cont, step) {
        (ScalarValue::List(xs), UpdatePathStep::Index(i)) if *i < xs.len() => {
            Ok((None, xs.remove(*i)))
        }
        (ScalarValue::Struct(es), UpdatePathStep::Key(k)) => {
            let p = es
                .iter()
                .position(|(ek, _)| ek.as_ref() == k.as_str())
                .ok_or_else(|| String::from("target key not found"))?;
            let (ek, v) = es.remove(p);
            Ok((Some(ek), v))
        }
        _ => Err(String::from("invalid target step")),
    }
}

fn upsert_struct_field(es: &mut Vec<(Box<str>, ScalarValue)>, k: &str, v: ScalarValue) {
    if let Some(p) = es.iter().position(|(ek, _)| ek.as_ref() == k) {
        es[p].1 = v;
    } else {
        es.push((Box::from(k), v));
    }
}

fn apply_intent_in_memory(root: &mut ScalarValue, intent: &UpdateIntent) -> Result<(), String> {
    match intent {
        UpdateIntent::SetValue { path, value, .. } => {
            let Some((last, par)) = path.split_last() else {
                *root = value.clone();
                return Ok(());
            };
            match (
                walk_mut(root, par, true)
                    .ok_or_else(|| String::from("cannot traverse update path"))?,
                last,
            ) {
                (ScalarValue::Struct(es), UpdatePathStep::Key(k)) => {
                    upsert_struct_field(es, k, value.clone())
                }
                (ScalarValue::List(xs), UpdatePathStep::Index(i)) if *i < xs.len() => {
                    xs[*i] = value.clone()
                }
                _ => return Err(String::from("cannot assign update target")),
            }
        }
        UpdateIntent::Drop { path, .. } => {
            if let Some((last, par)) = path.split_last() {
                let _ = eval_intent_steps(root, par, last, None);
            }
        }
        UpdateIntent::Rename { path, new_key, .. } => {
            if let Some((UpdatePathStep::Key(old_k), par)) = path.split_last()
                && let Some(ScalarValue::Struct(es)) = walk_mut(root, par, false)
                && let Some(p) = es.iter().position(|(ek, _)| ek.as_ref() == old_k.as_str())
            {
                es[p].0 = new_key.clone().into_boxed_str();
            }
        }
        UpdateIntent::Append {
            container_path,
            value,
            ..
        }
        | UpdateIntent::Prepend {
            container_path,
            value,
            ..
        } => {
            let Some(ScalarValue::List(xs)) = walk_mut(root, container_path, false) else {
                return Err(String::from("target container not found"));
            };
            if matches!(intent, UpdateIntent::Append { .. }) {
                xs.push(value.clone());
            } else {
                xs.insert(0, value.clone());
            }
        }
        UpdateIntent::Merge { path, entries, .. } => {
            let Some(ScalarValue::Struct(es)) = walk_mut(root, path, false) else {
                return Err(String::from("merge target not found"));
            };
            for (k, v) in entries {
                upsert_struct_field(es, k, v.clone());
            }
        }
        UpdateIntent::Insert {
            container_path,
            anchor_path,
            pos,
            key,
            value,
            ..
        } => {
            let a = anchor_path
                .last()
                .ok_or_else(|| String::from("insert anchor missing"))?;
            eval_intent_steps(
                root,
                container_path,
                a,
                Some((
                    *pos,
                    key.as_ref().map(|k| k.clone().into_boxed_str()),
                    value.clone(),
                )),
            )?;
        }
        UpdateIntent::Move {
            container_path,
            target_path,
            anchor_path,
            pos,
            ..
        } => {
            let (Some((tl, tp)), Some(al)) = (target_path.split_last(), anchor_path.last()) else {
                return Err(String::from("invalid move path"));
            };
            let (rk, rv) = eval_intent_steps(root, tp, tl, None)?;
            let adj_a = match (tp == container_path.as_slice(), tl, al) {
                (true, UpdatePathStep::Index(ti), UpdatePathStep::Index(ai)) if ti < ai => {
                    UpdatePathStep::Index(ai - 1)
                }
                _ => al.clone(),
            };
            eval_intent_steps(root, container_path, &adj_a, Some((*pos, rk, rv)))?;
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sq_builtin_table_100_percent_runtime_parity() {
        let eng = QueryEngine::new();
        let opts = SqRunOptions::default();
        for name in crate::lang::sq::check::all_builtin_names() {
            let sig = crate::lang::sq::check::lookup_builtin_sig(name)
                .unwrap_or_else(|| panic!("missing sig for '{name}'"));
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
}
