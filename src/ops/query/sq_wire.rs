//! Thin `sq` engine bridge wiring [`CompiledSq`] onto the unified vectorized [`PlanArena`]
//! (`PipelineGraph`), unified `JqSession` VM (`EvalDialect::Sq`, zero-copy `TreeTape` +
//! `TreeFacts`), lossless CST [`EditSession`], and [`SqEmbedProvider`].

#![forbid(unsafe_code)]

#[cfg(all(feature = "cst", feature = "fmt-json"))]
use alloc::borrow::Cow;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};

#[cfg(feature = "engine-peg")]
use crate::engine::auto::RegexCache;
use crate::engine::vm::{
    DEFAULT_MAX_STEPS, JqEmbedHook, JqRunConfig, JqRuntimeHooks, SqHostHook, ValueHandle, ValueTag,
    VmStore, eval_jq_program, handle_to_json, handle_to_scalar, handle_to_scalar_checked,
};
use crate::host::{CancelToken, Clock, Executor, InlineExecutor, NeverCancel, NoopClock};
use crate::ir::{EmbedMode, JqEmbedSpec};
use crate::lang::sq::ast::RelPos;
use crate::lang::sq::update::{
    UpdateFacet, UpdateIntent, UpdatePathStep, validate_and_order_intents,
};
use crate::lang::sq::{
    CompiledSq, SqCompileOptions, SqTableSchema, SqWarning, compile_sq_with_options,
};
#[cfg(feature = "cst")]
use crate::lang::sq::{SqProgramMode, SqWrapMode};
use crate::model::columnar::{LogicalType, OwnedBatch, ScalarValue};
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use crate::model::cst::editor::{TextEdit, apply_edits};
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use crate::model::cst::helpers::format_quoted_string;
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use crate::model::cst::layout::QuoteStyle;
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use crate::model::cst::source::{SourceBuf, SourceEncoding};
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use crate::model::facts::FactMask;
#[cfg(feature = "cst")]
use crate::model::{LineIndex, NodeKind};
#[cfg(all(feature = "cst", feature = "fmt-json"))]
use crate::model::{NodeRole, SPAN_OFFSET_MASK, node_flags};
use crate::model::{TreeTape, format::FormatId};
#[cfg(feature = "cst")]
use crate::ops::edit::{
    CommitResult, EditOptions, EditSession, EditStep, EditTarget, FactEdit, FactSelector,
    InsertSpec, Position, TargetedEditOp, ValueSpec,
};

use super::jq_wire::{RegistryEmbedHook, validate_embed_tag};
use super::{EmbedProvider, QueryEngine, QueryError, QueryPlan, TableSource, scalars_to_column};

const MAX_EMBED_DEPTH: usize = 8;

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
    /// Optional parallel [`Executor`] used for vectorized [`crate::ir::PlanArena`] fast paths
    /// (defaults to [`InlineExecutor`] when `None`).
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
        _lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        eval_sq_embed_at_depth(body, input, 1)
    }
}

struct DepthSqEmbedProvider {
    depth: usize,
}

impl EmbedProvider for DepthSqEmbedProvider {
    fn eval_embed(
        &self,
        _lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        if self.depth >= MAX_EMBED_DEPTH {
            return Err(QueryError::Embed(String::from(
                "embedded query nesting depth limit exceeded",
            )));
        }
        eval_sq_embed_at_depth(body, input, self.depth + 1)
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
    scalars_to_embed_out(
        eng.eval_compiled_sq_scalar_at_depth(&compiled, doc, &opts, embed_depth)?
            .values,
    )
}

/// Executes a `~sq{ ... }` embed per row over SQL batches while preserving input column names.
pub(super) fn eval_sq_embed_batches(
    body: &str,
    col_names: &[String],
    batches: &[OwnedBatch],
    engine: Option<&QueryEngine>,
    clock: Option<&dyn Clock>,
    cancel: Option<&dyn CancelToken>,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    let owned;
    let eng = match engine {
        Some(e) => e,
        None => {
            owned = QueryEngine::new();
            &owned
        }
    };
    let opts = SqRunOptions {
        clock,
        cancel,
        ..SqRunOptions::default()
    };
    let compiled = compile_sq_with_options(body, &opts.compile).map_err(QueryError::Sq)?;
    let mut out = Vec::new();
    for row_sv in batches_to_scalars(batches, Some(col_names), false, false) {
        out.extend(
            eng.eval_compiled_sq_scalar_at_depth(&compiled, row_sv, &opts, 1)?
                .values,
        );
    }
    scalars_to_embed_out(out)
}

fn scalars_to_embed_out(
    values: Vec<ScalarValue>,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    let batches = if values.is_empty() {
        Vec::new()
    } else {
        vec![super::make_batch(
            vec![scalars_to_column(LogicalType::Variant, &values)?],
            values.len(),
        )]
    };
    Ok((vec![String::from("value")], batches))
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
            let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
            if single_val {
                let sv = b.columns[0].slice_row_typed_scalar(phys);
                if !(omit_absent && matches!(sv, ScalarValue::Absent)) {
                    out.push(sv);
                }
            } else {
                let fields = b
                    .columns
                    .iter()
                    .enumerate()
                    .filter_map(|(ci, c)| {
                        let sv = c.slice_row_typed_scalar(phys);
                        if omit_absent && matches!(sv, ScalarValue::Absent) {
                            return None;
                        }
                        let k = col_names
                            .and_then(|ns| ns.get(ci))
                            .cloned()
                            .unwrap_or_else(|| alloc::format!("col_{ci}"));
                        Some((k.into_boxed_str(), sv))
                    })
                    .collect();
                out.push(ScalarValue::Struct(fields));
            }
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
            eff.table_schemas
                .entry(String::from("input"))
                .or_insert_with(|| sc.clone());
            eff.table_schemas
                .entry(String::from("inputs"))
                .or_insert(sc);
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

        // Fast path: vectorized relational `PlanArena` -> `optimize_plan` -> `PipelineGraph`.
        if let Some(plan) = compiled.plan.clone()
            && self.primary.is_some()
        {
            let root = plan.root().and_then(|rid| plan.node(rid));
            let output_names = root.map(|n| n.output_names.clone()).unwrap_or_default();
            let output_schema = root.map(|n| n.output_schema.clone()).unwrap_or_default();
            let optimized = crate::engine::opt::optimize_plan(
                plan.clone(),
                &crate::engine::opt::OptimizerConfig::default(),
            )?;
            let qp = QueryPlan {
                logical_plan: plan,
                optimized,
                output_names: output_names.clone(),
                output_schema,
                param_names: Vec::new(),
            };
            let res = self.execute(
                &qp,
                opts.executor.unwrap_or(&InlineExecutor),
                opts.cancel.unwrap_or(&NeverCancel),
                opts.clock.unwrap_or(&NoopClock),
            )?;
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
            Some(p) => table_source_to_scalar(
                p.as_ref(),
                opts.executor.unwrap_or(&InlineExecutor),
                opts.cancel.unwrap_or(&NeverCancel),
            )?,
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
    ) -> Result<(SqQueryResult, Vec<SqFinding>), QueryError> {
        let (bytes, format) = src;
        let mut store = VmStore::new(bytes);
        let tid = store.attach_tape_with_facts(tape, facts);
        let file = (!opts.compile.file_name.is_empty()).then_some(opts.compile.file_name);
        let mut host = SqHostBridge::new(Some((bytes, format, file)), opts.max_steps);
        if collect_findings {
            host = host.with_finding_sink();
        }
        let res = self.run_vm_sq(
            compiled,
            ValueHandle::from_tree_node(tid, 0),
            &mut store,
            &mut host,
            opts,
            0,
        )?;
        Ok((res, host.findings.take().unwrap_or_default()))
    }

    #[cfg(feature = "cst")]
    fn eval_session_doc(
        &self,
        compiled: &CompiledSq,
        bytes: &[u8],
        format: FormatId,
        opts: &SqRunOptions<'_>,
        collect_findings: bool,
    ) -> Result<(SqQueryResult, Vec<SqFinding>), QueryError> {
        let session = EditSession::parse_encoded(bytes, None, format)
            .map_err(|e| QueryError::SqRuntime(alloc::format!("document parse error: {e}")))?;
        let src_utf8 = session.tree().source().as_bytes();
        let (tape, facts, _) = session
            .project_tape()
            .map_err(|e| QueryError::SqRuntime(alloc::format!("tape projection error: {e}")))?;
        self.eval_tape_with_facts(
            compiled,
            (src_utf8, format),
            &tape,
            facts.as_ref(),
            opts,
            collect_findings,
        )
    }

    /// Evaluates a `sq` query over a parsed document preserving zero-copy CST/tape provenance
    /// (`is`, `raw()`, `loc()`, `text()`, `.@fact`, `.&attr`, `same`, `search(raw(input), ...)`).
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
        #[cfg(feature = "fmt-json")]
        if format == FormatId::Json {
            let (src_utf8, _) = decode_json_utf8(bytes)?;
            let src = src_utf8.as_ref();
            let tape = crate::formats::json::build(src)
                .map_err(|e| QueryError::SqRuntime(alloc::format!("document parse error: {e}")))?;
            return self.eval_compiled_sq_tape(compiled, src, &tape, format, opts);
        }
        Ok(self
            .eval_session_doc(compiled, bytes, format, opts, false)?
            .0)
    }

    /// Evaluates a `sq` `check { ... }` or `shape` validation program against a document, returning
    /// structured findings with source `loc` provenance.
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

    /// Evaluates a pre-compiled [`CompiledSq`] validation program against a document
    /// (auto-detecting UTF-8 BOM and UTF-16 encodings).
    #[cfg(feature = "cst")]
    pub fn check_compiled_sq_doc(
        &self,
        compiled: &CompiledSq,
        bytes: &[u8],
        format: FormatId,
        opts: &SqRunOptions<'_>,
    ) -> Result<SqCheckResult, QueryError> {
        let (res, mut findings) = {
            #[cfg(feature = "fmt-json")]
            if format == FormatId::Json {
                let (src_utf8, _) = decode_json_utf8(bytes)?;
                let src = src_utf8.as_ref();
                let tape = crate::formats::json::build(src).map_err(|e| {
                    QueryError::SqRuntime(alloc::format!("document parse error: {e}"))
                })?;
                self.eval_tape_with_facts(compiled, (src, format), &tape, None, opts, true)?
            } else {
                self.eval_session_doc(compiled, bytes, format, opts, true)?
            }
            #[cfg(not(feature = "fmt-json"))]
            {
                self.eval_session_doc(compiled, bytes, format, opts, true)?
            }
        };
        findings.extend(res.values.into_iter().filter_map(scalar_to_finding));
        let error_count = findings
            .iter()
            .filter(|f| f.severity == SqSeverity::Error)
            .count();
        let warning_count = findings.len() - error_count;
        Ok(SqCheckResult {
            findings,
            error_count,
            warning_count,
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
        let (res, _) = self.eval_tape_with_facts(compiled, src, tape, facts, opts, false)?;
        let sv = res
            .values
            .into_iter()
            .next()
            .unwrap_or(ScalarValue::List(Vec::new()));
        let intents = decode_intents_scalar(&sv)?;
        let eks = collect_existing_keys_for_intents(tape, &intents);
        validate_and_order_intents(intents, &eks).map_err(QueryError::SqRuntime)
    }

    /// Evaluates a `sq` `update { ... }` (or unwrapped edit statements) against a document via
    /// lossless CST [`EditSession`], enforcing snapshot evaluation, `set` vs `set?`, and 3-pass
    /// conflict validation with atomic rollback.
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
    /// lossless CST [`EditSession`] (auto-detecting UTF-8 BOM and UTF-16 encodings).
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

        // Fast path for strict RFC 8259 JSON: parse directly with SIMD `json::build`, run the VM
        // and 3-pass conflict validator, and apply clean scalar/key span splices in one O(N) pass
        // without constructing a full CST (validating with SIMD `json::validate` when `verify` is
        // set, and falling back to CST for structural, reflow, or cross-format edits).
        #[cfg(feature = "fmt-json")]
        let precomputed_ordered = if format == FormatId::Json {
            let (src_utf8, encoding) = decode_json_utf8(bytes)?;
            let src = src_utf8.as_ref();
            let tape = crate::formats::json::build(src)
                .map_err(|e| QueryError::SqRuntime(alloc::format!("document parse error: {e}")))?;
            let ordered =
                self.eval_and_order_update_intents(compiled, (src, format), &tape, None, opts)?;
            if let Some(res) =
                try_apply_surgical_json_edits(src, &tape, &ordered, encoding, edit_opts)
            {
                return res;
            }
            Some(ordered)
        } else {
            None
        };
        #[cfg(not(feature = "fmt-json"))]
        let precomputed_ordered: Option<Vec<UpdateIntent>> = None;

        let mut session = EditSession::parse_encoded(bytes, None, format)
            .map_err(|e| QueryError::SqRuntime(alloc::format!("document parse error: {e}")))?;
        session.set_edit_anchors(edit_opts.edit_anchors);
        let (ordered, prov) = {
            let src_utf8 = session.tree().source().as_bytes();
            let (tape, facts, prov) = session
                .project_tape()
                .map_err(|e| QueryError::SqRuntime(alloc::format!("tape projection error: {e}")))?;
            let ordered = match precomputed_ordered {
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

    fn eval_compiled_sq_scalar_at_depth(
        &self,
        compiled: &CompiledSq,
        input_sv: ScalarValue,
        opts: &SqRunOptions<'_>,
        embed_depth: usize,
    ) -> Result<SqQueryResult, QueryError> {
        let mut store = alloc::boxed::Box::new(VmStore::new(b""));
        let input_h = store.from_scalar(&input_sv);
        let mut host = alloc::boxed::Box::new(SqHostBridge::new(
            #[cfg(feature = "cst")]
            None,
            opts.max_steps,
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
        let args_map = self
            .params
            .iter()
            .map(|(k, v)| (k.clone().into_boxed_str(), v.clone()))
            .collect();
        vars.insert(
            String::from("args"),
            store.from_scalar(&ScalarValue::Struct(args_map)),
        );
        let cancel = opts.cancel.unwrap_or(&NeverCancel);
        let exec = opts.executor.unwrap_or(&InlineExecutor);
        let mut src_fields = Vec::with_capacity(self.tables.len());
        for (tname, tsrc) in &self.tables {
            src_fields.push((
                tname.clone().into_boxed_str(),
                table_source_to_scalar(tsrc.as_ref(), exec, cancel)?,
            ));
        }
        vars.insert(
            String::from("sources"),
            store.from_scalar(&ScalarValue::Struct(src_fields)),
        );
        let extra_inputs = if !opts.extra_inputs.is_empty() {
            opts.extra_inputs
                .iter()
                .map(|sv| store.from_scalar(sv))
                .collect()
        } else {
            vec![input_h]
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
            sq_host: Some(sq_host),
            ..JqRuntimeHooks::default()
        };
        let outcome = eval_jq_program(prog, input_h, store, cfg, &mut hooks);
        if let Some(err) = outcome.error {
            return Err(QueryError::SqRuntime(err.message));
        }
        let mut values = Vec::with_capacity(outcome.outputs.len());
        for h in outcome.outputs {
            if h.tag() != ValueTag::Absent {
                values.push(
                    handle_to_scalar_checked(
                        h,
                        store,
                        opts.max_mem_bytes.max(1024 * 1024),
                        opts.max_steps.min(4_000_000) as usize,
                        opts.cancel,
                    )
                    .map_err(QueryError::SqRuntime)?,
                );
            }
        }
        Ok(SqQueryResult {
            values,
            used_relational_plan: false,
            used_vm_bytecode: true,
            warnings: compiled.warnings.clone(),
        })
    }
}

// ---------------------------------------------------------------------------
// Depth-tracked embed hook & host bridge for `doc update` / raw provenance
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
            let compiled = alloc::boxed::Box::new(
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
            return Ok(match spec.mode {
                EmbedMode::Scalar => outs,
                EmbedMode::Table => vec![store.alloc_array(outs)],
                EmbedMode::Text => {
                    let joined: Vec<String> = outs
                        .into_iter()
                        .map(|h| {
                            store
                                .str_ref(&h)
                                .map_or_else(|| handle_to_json(h, store), String::from)
                        })
                        .collect();
                    vec![store.alloc_owned_str(joined.join("\n").as_bytes())]
                }
            });
        }
        let mut nested_embeds = self.engine.embeds.clone();
        if !nested_embeds.is_custom("sq") {
            nested_embeds.register(
                "sq",
                Arc::new(DepthSqEmbedProvider {
                    depth: self.embed_depth + 1,
                }),
            );
        }
        let nested_eng = QueryEngine {
            primary: self.engine.primary.clone(),
            tables: self.engine.tables.clone(),
            params: self.engine.params.clone(),
            embeds: nested_embeds,
            options: self.engine.options.clone(),
        };
        let mut inner = RegistryEmbedHook::from_engine(&nested_eng).with_runtime(
            self.cfg,
            self.opts.clock,
            self.opts.cancel,
        );
        inner.eval_embed(spec, input, arg2, store)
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
    max_steps: u64,
    #[cfg(feature = "engine-peg")]
    regex_cache: RegexCache,
}

impl<'a> SqHostBridge<'a> {
    fn new(
        #[cfg(feature = "cst")] raw: Option<(&'a [u8], FormatId, Option<&'a str>)>,
        max_steps: u64,
    ) -> Self {
        Self {
            #[cfg(feature = "cst")]
            raw,
            #[cfg(feature = "cst")]
            line_index: None,
            #[cfg(feature = "cst")]
            findings: None,
            #[cfg(not(feature = "cst"))]
            _phantom: core::marker::PhantomData,
            max_steps: max_steps.max(1),
            #[cfg(feature = "engine-peg")]
            regex_cache: RegexCache::new(32),
        }
    }

    #[cfg(feature = "cst")]
    fn with_finding_sink(mut self) -> Self {
        self.findings = Some(Vec::new());
        self
    }
}

impl SqHostHook for SqHostBridge<'_> {
    fn eval_doc_update(
        &mut self,
        target: ValueHandle,
        intents_h: ValueHandle,
        store: &mut VmStore<'_>,
    ) -> Result<ValueHandle, String> {
        let intents = decode_intents_scalar(&handle_to_scalar(intents_h, store))
            .map_err(|e| alloc::format!("{e}"))?;

        #[cfg(feature = "cst")]
        if let Some((raw_bytes, format, _)) = self.raw
            && target.as_tree_node() == Some((0, 0))
        {
            let mut session =
                EditSession::parse(raw_bytes, format).map_err(|e| alloc::format!("{e}"))?;
            let (prov, eks) = {
                let (tape, _, prov) = session.project_tape().map_err(|e| alloc::format!("{e}"))?;
                let eks = collect_existing_keys_for_intents(&tape, &intents);
                (prov, eks)
            };
            let ordered = validate_and_order_intents(intents, &eks)?;
            apply_validated_intents(&mut session, &ordered, &prov, format)
                .map_err(|e| alloc::format!("{e}"))?;
            let commit = session
                .commit(EditOptions::default())
                .map_err(|e| alloc::format!("{e}"))?;
            let re =
                EditSession::parse(&commit.bytes, format).map_err(|e| alloc::format!("{e}"))?;
            let (ntape, _, _) = re.project_tape().map_err(|e| alloc::format!("{e}"))?;
            return Ok(store.from_scalar(&ntape.to_scalar(0)));
        }

        let mut root_sv = handle_to_scalar(target, store);
        let mut eks = BTreeMap::new();
        collect_existing_keys_scalar(&root_sv, &mut Vec::new(), &mut eks);
        let ordered = validate_and_order_intents(intents, &eks)?;
        for it in &ordered {
            apply_intent_in_memory(&mut root_sv, it)?;
        }
        Ok(store.from_scalar(&root_sv))
    }

    fn doc_meta(&self) -> Option<(&[u8], &str, Option<&str>)> {
        #[cfg(feature = "cst")]
        {
            self.raw.map(|(b, f, file)| (b, f.name(), file))
        }
        #[cfg(not(feature = "cst"))]
        {
            None
        }
    }

    fn max_steps(&self) -> u64 {
        self.max_steps
    }

    #[cfg(feature = "engine-peg")]
    fn regex_cache(&mut self) -> Option<&mut RegexCache> {
        Some(&mut self.regex_cache)
    }

    fn line_col(&mut self, src: &[u8], offset: usize) -> Option<(usize, usize)> {
        #[cfg(feature = "cst")]
        {
            let (raw, _, _) = self.raw?;
            if src.as_ptr() == raw.as_ptr() && src.len() == raw.len() {
                let idx = self.line_index.get_or_insert_with(|| LineIndex::new(raw));
                return Some(idx.line_col(raw, offset));
            }
            None
        }
        #[cfg(not(feature = "cst"))]
        {
            let _ = (src, offset);
            None
        }
    }

    fn has_finding_sink(&self) -> bool {
        #[cfg(feature = "cst")]
        {
            self.findings.is_some()
        }
        #[cfg(not(feature = "cst"))]
        {
            false
        }
    }

    fn record_finding(
        &mut self,
        is_warning: bool,
        message: &str,
        loc: Option<(usize, usize, Option<usize>, Option<usize>)>,
        loc_format: Option<&str>,
        loc_file: Option<&str>,
    ) -> bool {
        #[cfg(feature = "cst")]
        {
            let Some(ref mut findings) = self.findings else {
                return false;
            };
            let loc = loc.map(|(offset, length, line, column)| {
                let (fmt, file) = if loc_format.is_some() || loc_file.is_some() {
                    (loc_format.map(String::from), loc_file.map(String::from))
                } else if let Some((_, f, fl)) = self.raw {
                    (Some(String::from(f.name())), fl.map(String::from))
                } else {
                    (None, None)
                };
                SqLoc {
                    offset,
                    length,
                    line,
                    column,
                    format: fmt,
                    file,
                }
            });
            findings.push(SqFinding {
                severity: if is_warning {
                    SqSeverity::Warning
                } else {
                    SqSeverity::Error
                },
                message: String::from(message),
                loc,
            });
            true
        }
        #[cfg(not(feature = "cst"))]
        {
            let _ = (is_warning, message, loc, loc_format, loc_file);
            false
        }
    }

    fn eval_peg(
        &mut self,
        src: &str,
        input: &[u8],
        rule: Option<&str>,
        partial: bool,
        store: &mut VmStore<'_>,
    ) -> Result<Option<(ValueHandle, usize)>, String> {
        #[cfg(all(feature = "engine-peg", feature = "lang-peg"))]
        {
            use crate::engine::auto::{PegEngine, PegLimits, PegScratch};
            let pprog = crate::lang::peg::compile(src)
                .map_err(|e| alloc::format!("PEG compile error: {e}"))?;
            let eng = PegEngine::new(pprog).map_err(|e| alloc::format!("PEG engine error: {e}"))?;
            let (mut sc, lim) = (PegScratch::new(), PegLimits::default());
            let parsed = match rule {
                Some(r) => eng.parse_with_rule(input, r, partial, &lim, &mut sc),
                None => eng.parse(input, partial, &lim, &mut sc),
            };
            let Ok(m) = parsed else { return Ok(None) };
            let slice = &input[..m.end_pos];
            let tape_res = if let Some(r) = rule {
                let wrapped = alloc::format!("__sq_entry__ <- {r}\n{src}");
                crate::lang::peg::compile(&wrapped)
                    .ok()
                    .and_then(|p| PegEngine::new(p).ok())
                    .and_then(|we| {
                        we.parse_to_tape(slice, true, &lim, &mut PegScratch::new())
                            .ok()
                    })
            } else {
                eng.parse_to_tape(slice, true, &lim, &mut sc).ok()
            };
            let vh = if let Some(tr) = tape_res
                && !tr.tape.nodes().is_empty()
            {
                store.from_scalar(&tr.tape.to_scalar(0))
            } else {
                store.alloc_owned_str(slice)
            };
            Ok(Some((vh, m.end_pos)))
        }
        #[cfg(not(all(feature = "engine-peg", feature = "lang-peg")))]
        {
            let _ = (src, input, rule, partial, store);
            Err(String::from("PEG parsing requires engine-peg and lang-peg"))
        }
    }
}

// ---------------------------------------------------------------------------
// Finding & UpdateIntent decoding + lossless CST / in-memory application
// ---------------------------------------------------------------------------

type StructFields = [(alloc::boxed::Box<str>, ScalarValue)];

fn fget<'a>(fs: &'a StructFields, k: &str) -> Option<&'a ScalarValue> {
    fs.iter().rfind(|(fk, _)| fk.as_ref() == k).map(|(_, v)| v)
}

fn fstr<'a>(fs: &'a StructFields, k: &str) -> Option<&'a str> {
    match fget(fs, k) {
        Some(ScalarValue::Utf8(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn fu32(fs: &StructFields, k: &str) -> Option<u32> {
    match fget(fs, k) {
        Some(ScalarValue::Int64(i)) if *i >= 0 => Some(*i as u32),
        _ => None,
    }
}

#[cfg(feature = "cst")]
fn scalar_to_finding(sv: ScalarValue) -> Option<SqFinding> {
    let ScalarValue::Struct(fs) = sv else {
        return None;
    };
    let severity = if fstr(&fs, "severity") == Some("warning") {
        SqSeverity::Warning
    } else {
        SqSeverity::Error
    };
    let message = String::from(fstr(&fs, "message").unwrap_or(""));
    let loc = match fget(&fs, "loc") {
        Some(ScalarValue::Struct(lfs)) => Some(SqLoc {
            offset: fu32(lfs, "offset").unwrap_or(0) as usize,
            length: fu32(lfs, "length").unwrap_or(0) as usize,
            line: fu32(lfs, "line").map(|v| v as usize),
            column: fu32(lfs, "column").map(|v| v as usize),
            format: fstr(lfs, "format").map(String::from),
            file: fstr(lfs, "file").map(String::from),
        }),
        _ => None,
    };
    Some(SqFinding {
        severity,
        message,
        loc,
    })
}

fn decode_intents_scalar(sv: &ScalarValue) -> Result<Vec<UpdateIntent>, QueryError> {
    let ScalarValue::List(items) = sv else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for (order, it) in items.iter().enumerate() {
        let ScalarValue::Struct(fs) = it else {
            continue;
        };
        let Some(op) = fstr(fs, "op") else {
            continue;
        };
        let path = decode_path_steps(fget(fs, "path"))?;
        let nidx = fu32(fs, "node_idx");
        let facet = fstr(fs, "facet").and_then(|s| {
            s.strip_prefix('&')
                .map(|a| UpdateFacet::Attr(String::from(a)))
                .or_else(|| {
                    s.strip_prefix('@')
                        .map(|f| UpdateFacet::Fact(String::from(f)))
                })
        });
        let val = fget(fs, "value").cloned().unwrap_or(ScalarValue::Absent);
        let is_absent = matches!(fget(fs, "rhs_absent"), Some(ScalarValue::Bool(true)))
            || matches!(val, ScalarValue::Absent);
        let pos = if fstr(fs, "pos") == Some("after") {
            RelPos::After
        } else {
            RelPos::Before
        };
        let parent = || path[..path.len().saturating_sub(1)].to_vec();
        match op {
            "set" => {
                if is_absent {
                    if matches!(fget(fs, "optional"), Some(ScalarValue::Bool(true))) {
                        continue;
                    }
                    return Err(QueryError::SqRuntime(String::from(
                        "cannot assign 'absent' with 'set' (use 'set?' to skip absent values or 'drop' to delete)",
                    )));
                }
                out.push(match facet {
                    Some(f) => UpdateIntent::SetFacet {
                        path,
                        node_idx: nidx,
                        facet: f,
                        value: val,
                    },
                    None => UpdateIntent::SetValue {
                        path,
                        node_idx: nidx,
                        value: val,
                        autovivify: true,
                    },
                });
            }
            "drop" => {
                if let Some(f) = facet {
                    out.push(UpdateIntent::DeleteFacet {
                        path,
                        node_idx: nidx,
                        facet: f,
                    });
                } else if nidx.is_some() || !path.is_empty() {
                    out.push(UpdateIntent::Drop {
                        path,
                        node_idx: nidx.unwrap_or(0),
                    });
                }
            }
            "rename" => {
                let new_key = fstr(fs, "new_key")
                    .ok_or_else(|| QueryError::SqRuntime(String::from("rename missing new_key")))?;
                out.push(UpdateIntent::Rename {
                    path,
                    node_idx: nidx.unwrap_or(0),
                    new_key: String::from(new_key),
                });
            }
            "insert" if !is_absent => out.push(UpdateIntent::Insert {
                container_path: parent(),
                anchor_path: path,
                anchor_node_idx: nidx.unwrap_or(0),
                pos,
                key: fstr(fs, "key").map(String::from),
                value: val,
                order,
            }),
            "move" => out.push(UpdateIntent::Move {
                container_path: parent(),
                target_path: decode_path_steps(fget(fs, "src_path"))?,
                target_node_idx: fu32(fs, "src_node_idx").unwrap_or(0),
                anchor_path: path,
                anchor_node_idx: nidx.unwrap_or(0),
                pos,
                order,
            }),
            "append" if !is_absent => out.push(UpdateIntent::Append {
                container_path: path,
                container_node_idx: nidx,
                value: val,
                order,
            }),
            "prepend" if !is_absent => out.push(UpdateIntent::Prepend {
                container_path: path,
                container_node_idx: nidx,
                value: val,
                order,
            }),
            "merge" => {
                let ScalarValue::Struct(entries) = val else {
                    return Err(QueryError::SqRuntime(String::from(
                        "merge requires an object on the right-hand side",
                    )));
                };
                out.push(UpdateIntent::Merge {
                    path,
                    node_idx: nidx,
                    entries: entries
                        .into_iter()
                        .map(|(k, v)| (String::from(k.as_ref()), v))
                        .collect(),
                });
            }
            _ => {}
        }
    }
    Ok(out)
}

fn decode_path_steps(v: Option<&ScalarValue>) -> Result<Vec<UpdatePathStep>, QueryError> {
    let Some(ScalarValue::List(xs)) = v else {
        return Ok(Vec::new());
    };
    xs.iter()
        .map(|x| match x {
            ScalarValue::Utf8(s) => Ok(UpdatePathStep::Key(s.clone())),
            ScalarValue::Int64(i) if *i >= 0 => Ok(UpdatePathStep::Index(*i as usize)),
            _ => Err(QueryError::SqRuntime(String::from(
                "invalid path step in update lvalue",
            ))),
        })
        .collect()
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

/// Decodes raw bytes into UTF-8 for strict JSON, borrowing directly without copying when plain
/// UTF-8 without BOM, and decoding UTF-8 BOM / UTF-16 LE/BE via [`SourceBuf`] otherwise.
#[cfg(all(feature = "cst", feature = "fmt-json"))]
fn decode_json_utf8<'a>(bytes: &'a [u8]) -> Result<(Cow<'a, [u8]>, SourceEncoding), QueryError> {
    let enc = SourceBuf::detect_encoding(bytes);
    match enc {
        SourceEncoding::Utf8 { has_bom: false } => Ok((Cow::Borrowed(bytes), enc)),
        _ => {
            let sbuf = SourceBuf::from_encoded(bytes, enc)
                .map_err(|e| QueryError::SqRuntime(alloc::format!("document parse error: {e}")))?;
            let actual_enc = sbuf.encoding();
            Ok((Cow::Owned(sbuf.as_bytes().to_vec()), actual_enc))
        }
    }
}

/// Walks a [`TreeTape`] to resolve a logical [`UpdatePathStep`] sequence to its tape node index.
#[cfg(feature = "cst")]
fn resolve_tape_node_by_path(tape: &TreeTape<'_>, path: &[UpdatePathStep]) -> Option<usize> {
    let nodes = tape.nodes();
    if nodes.is_empty() {
        return None;
    }
    let mut cur = 0usize;
    let mut buf = Vec::new();
    for step in path {
        let node = *nodes.get(cur)?;
        let end = cur.saturating_add(node.n() as usize).min(nodes.len());
        match (node.kind()?, step) {
            (NodeKind::Object, UpdatePathStep::Key(want)) => {
                let mut p = cur + 1;
                let mut found = None;
                while p + 1 < end {
                    let k = tape.decode_string_lossy(nodes[p], &mut buf);
                    let vi = p + 1;
                    if k == *want {
                        found = Some(vi);
                    }
                    p = tape.next_sibling(vi);
                }
                cur = found?;
            }
            (NodeKind::Array, UpdatePathStep::Index(idx)) => {
                let mut p = cur + 1;
                let mut i = 0usize;
                let mut found = None;
                while p < end {
                    if i == *idx {
                        found = Some(p);
                        break;
                    }
                    i += 1;
                    p = tape.next_sibling(p);
                }
                cur = found?;
            }
            _ => return None,
        }
    }
    Some(cur)
}

/// Collects existing object keys ONLY for container paths referenced by `Rename` or keyed `Insert`
/// intents, avoiding full-document `ScalarValue` materialization.
#[cfg(feature = "cst")]
fn collect_existing_keys_for_intents(
    tape: &TreeTape<'_>,
    intents: &[UpdateIntent],
) -> BTreeMap<Vec<UpdatePathStep>, BTreeSet<String>> {
    let needs_keys = intents.iter().any(|it| {
        matches!(
            it,
            UpdateIntent::Rename { .. } | UpdateIntent::Insert { key: Some(_), .. }
        )
    });
    if !needs_keys {
        return BTreeMap::new();
    }
    if tape
        .nodes()
        .first()
        .and_then(|n| n.kind())
        .is_some_and(NodeKind::is_markup)
    {
        let mut eks = BTreeMap::new();
        collect_existing_keys_scalar(&tape.to_scalar(0), &mut Vec::new(), &mut eks);
        return eks;
    }
    let mut out: BTreeMap<Vec<UpdatePathStep>, BTreeSet<String>> = BTreeMap::new();
    let mut buf = Vec::new();
    for it in intents {
        let parent_path: &[UpdatePathStep] = match it {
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
        let Some(cidx) = resolve_tape_node_by_path(tape, parent_path) else {
            continue;
        };
        let nodes = tape.nodes();
        let node = nodes[cidx];
        if node.kind() != Some(NodeKind::Object) {
            continue;
        }
        let end = cidx.saturating_add(node.n() as usize).min(nodes.len());
        let mut keys = BTreeSet::new();
        let mut p = cidx + 1;
        while p + 1 < end {
            keys.insert(tape.decode_string_lossy(nodes[p], &mut buf));
            p = tape.next_sibling(p + 1);
        }
        out.insert(parent_path.to_vec(), keys);
    }
    out
}

/// Fast surgical byte-span patcher for strict RFC 8259 JSON updates when every validated intent
/// replaces an existing scalar value or renames an existing object key in place.
///
/// Produces byte-for-byte identical output and minimal sorted [`TextEdit`]s to CST [`EditSession`]
/// while avoiding CST construction. When `edit_opts.verify` is enabled, validates the spliced
/// UTF-8 JSON bytes with SIMD [`crate::formats::json::validate`] before returning. Returns `None`
/// to fall back to CST for structural edits, layout reflow, cross-spec conversion, or validation
/// failure.
#[cfg(all(feature = "cst", feature = "fmt-json"))]
fn try_apply_surgical_json_edits(
    src_utf8: &[u8],
    tape: &TreeTape<'_>,
    ordered: &[UpdateIntent],
    encoding: SourceEncoding,
    edit_opts: EditOptions,
) -> Option<Result<CommitResult, QueryError>> {
    if (edit_opts.reflow && (edit_opts.indent.is_some() || edit_opts.tab))
        || edit_opts
            .target_format
            .is_some_and(|tf| tf != FormatId::Json)
    {
        return None;
    }
    if ordered.is_empty() {
        return Some(Ok(CommitResult {
            bytes: src_utf8.to_vec(),
            edits: Vec::new(),
            dropped: FactMask::NONE,
            unshared: Vec::new(),
            encoding,
        }));
    }

    let nodes = tape.nodes();
    let mut raw_edits: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(ordered.len());
    for intent in ordered {
        match intent {
            UpdateIntent::SetValue {
                node_idx: Some(nidx),
                value,
                ..
            } => {
                let idx = *nidx as usize;
                if idx == 0 {
                    return None;
                }
                let node = *nodes.get(idx)?;
                if (node.flags() & node_flags::IN_ARENA) != 0 {
                    return None;
                }
                let (start, end) = match node.kind()? {
                    NodeKind::Null | NodeKind::False | NodeKind::True | NodeKind::Number => {
                        let s = (node.lo() & SPAN_OFFSET_MASK) as usize;
                        let e = s.checked_add(node.n() as usize)?;
                        if e > src_utf8.len() {
                            return None;
                        }
                        (s, e)
                    }
                    NodeKind::String => {
                        let inner_s = (node.lo() & SPAN_OFFSET_MASK) as usize;
                        let inner_e = inner_s.checked_add(node.n() as usize)?;
                        if inner_s == 0
                            || inner_e >= src_utf8.len()
                            || src_utf8[inner_s - 1] != b'"'
                            || src_utf8[inner_e] != b'"'
                        {
                            return None;
                        }
                        (inner_s - 1, inner_e + 1)
                    }
                    _ => return None,
                };
                let repl = format_strict_json_scalar(value)?;
                raw_edits.push((start, end, repl));
            }
            UpdateIntent::Rename {
                node_idx, new_key, ..
            } => {
                let kidx = (*node_idx as usize).checked_sub(1)?;
                let knode = *nodes.get(kidx)?;
                if knode.kind() != Some(NodeKind::String)
                    || knode.role() != Some(NodeRole::Key)
                    || (knode.flags() & node_flags::IN_ARENA) != 0
                {
                    return None;
                }
                let inner_s = (knode.lo() & SPAN_OFFSET_MASK) as usize;
                let inner_e = inner_s.checked_add(knode.n() as usize)?;
                if inner_s == 0
                    || inner_e >= src_utf8.len()
                    || src_utf8[inner_s - 1] != b'"'
                    || src_utf8[inner_e] != b'"'
                {
                    return None;
                }
                let mut repl = Vec::with_capacity(new_key.len() + 2);
                format_quoted_string(new_key, QuoteStyle::Double, &mut repl);
                raw_edits.push((inner_s - 1, inner_e + 1, repl));
            }
            _ => return None,
        }
    }

    raw_edits.sort_by_key(|(start, _, _)| *start);
    for w in raw_edits.windows(2) {
        if w[0].1 > w[1].0 {
            return None;
        }
    }

    let mut edits = Vec::with_capacity(raw_edits.len());
    for (mut start, mut end, mut replacement) in raw_edits {
        if let Some(orig) = src_utf8.get(start..end) {
            let is_cont = |b: Option<&u8>| b.is_some_and(|&x| (x & 0xC0) == 0x80);
            let mut pfx = orig
                .iter()
                .zip(&replacement)
                .take_while(|(a, b)| a == b)
                .count();
            while pfx > 0 && (is_cont(orig.get(pfx)) || is_cont(replacement.get(pfx))) {
                pfx -= 1;
            }
            if pfx > 0 {
                start += pfx;
                replacement.drain(..pfx);
            }
            let orig = &src_utf8[start..end];
            let mut sfx = orig
                .iter()
                .rev()
                .zip(replacement.iter().rev())
                .take_while(|(a, b)| a == b)
                .count();
            while sfx > 0
                && (is_cont(orig.get(orig.len() - sfx))
                    || is_cont(replacement.get(replacement.len() - sfx)))
            {
                sfx -= 1;
            }
            if sfx > 0 {
                end -= sfx;
                replacement.truncate(replacement.len() - sfx);
            }
        }
        if start != end || !replacement.is_empty() {
            edits.push(TextEdit {
                start,
                end,
                replacement,
            });
        }
    }

    let bytes = apply_edits(src_utf8, &edits);
    if edit_opts.verify && crate::formats::json::validate(&bytes).is_err() {
        return None;
    }
    Some(Ok(CommitResult {
        bytes,
        edits,
        dropped: FactMask::NONE,
        unshared: Vec::new(),
        encoding,
    }))
}

#[cfg(all(feature = "cst", feature = "fmt-json"))]
fn format_strict_json_scalar(value: &ScalarValue) -> Option<Vec<u8>> {
    match value {
        ScalarValue::Null | ScalarValue::Absent => Some(b"null".to_vec()),
        ScalarValue::Bool(b) => Some(if *b { b"true".as_slice() } else { b"false" }.to_vec()),
        ScalarValue::Int32(i) => Some(i.to_string().into_bytes()),
        ScalarValue::Int64(i) => Some(i.to_string().into_bytes()),
        ScalarValue::UInt64(u) => Some((*u as i64).to_string().into_bytes()),
        ScalarValue::Float64(f) if f.is_finite() => Some(alloc::format!("{f}").into_bytes()),
        ScalarValue::Utf8(s) => {
            let mut out = Vec::with_capacity(s.len() + 2);
            format_quoted_string(s, QuoteStyle::Double, &mut out);
            Some(out)
        }
        _ => None,
    }
}

#[cfg(feature = "cst")]
fn apply_validated_intents(
    session: &mut EditSession,
    ordered: &[UpdateIntent],
    prov: &[crate::model::cst::editor::TapeProvenance],
    format: FormatId,
) -> Result<(), QueryError> {
    let rcid = |nidx: u32, s: &mut EditSession| {
        prov.get(nidx as usize)
            .and_then(|&p| s.resolve_provenance_for_edit(p).ok())
    };
    let rel = |p: RelPos, a| {
        if p == RelPos::Before {
            Position::Before(a)
        } else {
            Position::After(a)
        }
    };
    let resolve_anc = |nidx: u32, ap: &[EditStep<'_>], s: &mut EditSession, lbl: &str| {
        rcid(nidx, s).map_or_else(
            || {
                s.resolve(EditTarget::Path(ap))
                    .map_err(|e| QueryError::SqRuntime(alloc::format!("{lbl} anchor: {e}")))
            },
            Ok,
        )
    };
    let merge_paths: Vec<Vec<UpdatePathStep>> = ordered
        .iter()
        .filter_map(|it| match it {
            UpdateIntent::Merge { path, entries, .. } => Some((path, entries)),
            _ => None,
        })
        .flat_map(|(path, entries)| {
            entries.iter().map(|(k, _)| {
                let mut cp = path.clone();
                cp.push(UpdatePathStep::Key(k.clone()));
                cp
            })
        })
        .collect();
    let step_bufs: Vec<Vec<EditStep<'_>>> = ordered
        .iter()
        .flat_map(|it| match it {
            UpdateIntent::SetValue { path: p, .. }
            | UpdateIntent::SetFacet { path: p, .. }
            | UpdateIntent::DeleteFacet { path: p, .. }
            | UpdateIntent::Rename { path: p, .. }
            | UpdateIntent::Drop { path: p, .. }
            | UpdateIntent::Append {
                container_path: p, ..
            }
            | UpdateIntent::Prepend {
                container_path: p, ..
            } => vec![as_edit_steps(p)],
            UpdateIntent::Move {
                target_path,
                container_path,
                anchor_path,
                ..
            } => vec![
                as_edit_steps(target_path),
                as_edit_steps(container_path),
                as_edit_steps(anchor_path),
            ],
            UpdateIntent::Insert {
                container_path,
                anchor_path,
                ..
            } => vec![as_edit_steps(container_path), as_edit_steps(anchor_path)],
            UpdateIntent::Merge { .. } => Vec::new(),
        })
        .chain(merge_paths.iter().map(|p| as_edit_steps(p)))
        .collect();
    let (mut targeted, mut bi, mut mi) = (
        Vec::with_capacity(ordered.len()),
        0usize,
        step_bufs.len() - merge_paths.len(),
    );
    let mut np = || {
        let p = step_bufs[bi].as_slice();
        bi += 1;
        p
    };
    let to_tgt = |n: Option<u32>, p, s: &mut EditSession| {
        n.and_then(|i| rcid(i, s))
            .map_or(EditTarget::Path(p), EditTarget::Node)
    };
    for it in ordered {
        match it {
            UpdateIntent::SetValue {
                node_idx,
                value,
                autovivify,
                ..
            } => {
                let (p, value) = (np(), scalar_to_value_spec(value)?);
                targeted.push(match node_idx.and_then(|n| rcid(n, session)) {
                    Some(cid) => TargetedEditOp::Set {
                        target: EditTarget::Node(cid),
                        value,
                    },
                    None => TargetedEditOp::SetPath {
                        path: p,
                        value,
                        autovivify: *autovivify,
                    },
                });
            }
            UpdateIntent::Merge { entries, .. } => {
                for (_, val) in entries {
                    let p = step_bufs[mi].as_slice();
                    mi += 1;
                    targeted.push(TargetedEditOp::SetPath {
                        path: p,
                        value: scalar_to_value_spec(val)?,
                        autovivify: true,
                    });
                }
            }
            UpdateIntent::SetFacet {
                node_idx,
                facet,
                value,
                ..
            } => {
                let target = to_tgt(*node_idx, np(), session);
                match build_fact_edit(facet, value, format)? {
                    (None, true) => targeted.push(TargetedEditOp::DeleteFact {
                        target,
                        selector: build_fact_selector(facet)?,
                    }),
                    (Some(fact), false) => targeted.push(TargetedEditOp::SetFact { target, fact }),
                    _ => {}
                }
            }
            UpdateIntent::DeleteFacet {
                node_idx, facet, ..
            } => targeted.push(TargetedEditOp::DeleteFact {
                target: to_tgt(*node_idx, np(), session),
                selector: build_fact_selector(facet)?,
            }),
            UpdateIntent::Rename {
                node_idx, new_key, ..
            } => targeted.push(TargetedEditOp::Rename {
                target: to_tgt(Some(*node_idx), np(), session),
                new_key: new_key.as_str(),
            }),
            UpdateIntent::Drop { node_idx, .. } => targeted.push(TargetedEditOp::Delete {
                target: to_tgt(Some(*node_idx), np(), session),
            }),
            UpdateIntent::Move {
                target_node_idx,
                anchor_node_idx,
                pos,
                ..
            } => {
                let (sp, dp, ap) = (np(), np(), np());
                let anc = resolve_anc(*anchor_node_idx, ap, session, "move")?;
                targeted.push(TargetedEditOp::Move {
                    src: to_tgt(Some(*target_node_idx), sp, session),
                    dst_container: EditTarget::Path(dp),
                    pos: rel(*pos, anc),
                });
            }
            UpdateIntent::Append {
                container_node_idx,
                value,
                ..
            }
            | UpdateIntent::Prepend {
                container_node_idx,
                value,
                ..
            } => targeted.push(TargetedEditOp::Insert {
                container: to_tgt(*container_node_idx, np(), session),
                pos: if matches!(it, UpdateIntent::Append { .. }) {
                    Position::Last
                } else {
                    Position::First
                },
                spec: InsertSpec::Item(scalar_to_value_spec(value)?),
            }),
            UpdateIntent::Insert {
                anchor_node_idx,
                pos,
                key,
                value,
                ..
            } => {
                let (cp, ap) = (np(), np());
                let anc = resolve_anc(*anchor_node_idx, ap, session, "insert")?;
                let vspec = scalar_to_value_spec(value)?;
                let spec = key.as_ref().map_or_else(
                    || InsertSpec::Item(vspec.clone()),
                    |k| InsertSpec::Member {
                        key: k.clone(),
                        value: vspec.clone(),
                    },
                );
                targeted.push(TargetedEditOp::Insert {
                    container: EditTarget::Path(cp),
                    pos: rel(*pos, anc),
                    spec,
                });
            }
        }
    }
    session
        .apply_targeted_batch(&targeted)
        .map_err(|e| QueryError::SqRuntime(alloc::format!("CST update failed: {e}")))
}

#[cfg(feature = "cst")]
fn build_fact_selector(facet: &UpdateFacet) -> Result<FactSelector, QueryError> {
    match facet {
        UpdateFacet::Attr(name) => Ok(FactSelector::XmlAttr(name.clone())),
        UpdateFacet::Fact(raw) => match canonical_fact(raw) {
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
) -> Result<(Option<FactEdit>, bool), QueryError> {
    let err = |m: String| Err(QueryError::SqRuntime(m));
    match facet {
        UpdateFacet::Attr(name) => {
            if format != FormatId::Xml {
                return err(alloc::format!(
                    "format '{}' does not support XML attribute '&{name}'",
                    format.name()
                ));
            }
            let ScalarValue::Utf8(value) = val else {
                return err(String::from("attribute value must be a string"));
            };
            Ok((
                Some(FactEdit::XmlAttr {
                    name: name.clone(),
                    value: value.clone(),
                }),
                false,
            ))
        }
        UpdateFacet::Fact(raw) => {
            let cname = canonical_fact(raw);
            if matches!(
                cname,
                "name" | "namespace" | "content" | "pi" | "doctype" | "directives" | "merge"
            ) {
                return err(alloc::format!("fact '@{cname}' is read-only"));
            }
            if matches!(cname, "comment" | "comment_inline" | "comment_foot") {
                if format == FormatId::Json {
                    return err(String::from("plain JSON does not support comments"));
                }
                let text = match val {
                    ScalarValue::List(xs) if xs.is_empty() => return Ok((None, true)),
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
                let fe = match cname {
                    "comment" => FactEdit::HeadComment(text),
                    "comment_inline" => FactEdit::InlineComment(text),
                    _ => FactEdit::FooterComment(text),
                };
                return Ok((Some(fe), false));
            }
            if matches!(cname, "tag" | "anchor") {
                if format != FormatId::Yaml {
                    return err(alloc::format!(
                        "format '{}' does not support YAML {cname}s",
                        format.name()
                    ));
                }
                let ScalarValue::Utf8(s) = val else {
                    return err(alloc::format!("{cname} must be a string"));
                };
                let fe = if cname == "tag" {
                    FactEdit::YamlTag(s.clone())
                } else {
                    FactEdit::YamlAnchor(s.clone())
                };
                return Ok((Some(fe), false));
            }
            err(alloc::format!(
                "unsupported writable fact '@{cname}' for format '{}'",
                format.name()
            ))
        }
    }
}

#[cfg(feature = "cst")]
fn canonical_fact(raw: &str) -> &str {
    match raw.strip_prefix('@').unwrap_or(raw) {
        "comment_head" | "head_comment" => "comment",
        "inline_comment" => "comment_inline",
        "foot_comment" | "footer_comment" => "comment_foot",
        other => other,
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

#[cfg(feature = "cst")]
fn scalar_to_value_spec(v: &ScalarValue) -> Result<ValueSpec, QueryError> {
    Ok(match v {
        ScalarValue::Null | ScalarValue::Absent => ValueSpec::Null,
        ScalarValue::Bool(b) => ValueSpec::Bool(*b),
        ScalarValue::Int32(i) => ValueSpec::Int(i64::from(*i)),
        ScalarValue::Int64(i) => ValueSpec::Int(*i),
        ScalarValue::UInt64(u) => ValueSpec::Int(*u as i64),
        ScalarValue::Float64(f) => ValueSpec::Float(*f),
        ScalarValue::Utf8(s) => ValueSpec::String(s.clone()),
        ScalarValue::List(xs) => ValueSpec::Array(
            xs.iter()
                .map(scalar_to_value_spec)
                .collect::<Result<Vec<_>, _>>()?,
        ),
        ScalarValue::Struct(fs) => ValueSpec::Object(
            fs.iter()
                .map(|(k, val)| Ok((String::from(k.as_ref()), scalar_to_value_spec(val)?)))
                .collect::<Result<Vec<_>, QueryError>>()?,
        ),
        other => ValueSpec::String(alloc::format!("{other:?}")),
    })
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

fn remove_at(
    root: &mut ScalarValue,
    parent: &[UpdatePathStep],
    step: &UpdatePathStep,
) -> Result<(Option<alloc::boxed::Box<str>>, ScalarValue), String> {
    let container =
        walk_mut(root, parent, false).ok_or_else(|| String::from("source container not found"))?;
    match (container, step) {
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

fn insert_rel(
    root: &mut ScalarValue,
    container_path: &[UpdatePathStep],
    anchor: &UpdatePathStep,
    pos: RelPos,
    key: Option<alloc::boxed::Box<str>>,
    value: ScalarValue,
) -> Result<(), String> {
    let container = walk_mut(root, container_path, false)
        .ok_or_else(|| String::from("target container not found"))?;
    let adj = |i: usize| if pos == RelPos::Before { i } else { i + 1 };
    match (container, anchor, key) {
        (ScalarValue::List(xs), UpdatePathStep::Index(i), None) if *i < xs.len() => {
            xs.insert(adj(*i), value);
            Ok(())
        }
        (ScalarValue::Struct(es), UpdatePathStep::Key(ak), Some(k)) => {
            let p = es
                .iter()
                .position(|(ek, _)| ek.as_ref() == ak.as_str())
                .ok_or_else(|| String::from("anchor key not found"))?;
            es.insert(adj(p), (k, value));
            Ok(())
        }
        _ => Err(String::from("invalid insert/move target or anchor")),
    }
}

fn apply_intent_in_memory(root: &mut ScalarValue, intent: &UpdateIntent) -> Result<(), String> {
    match intent {
        UpdateIntent::SetValue { path, value, .. } => {
            let Some((last, parent_p)) = path.split_last() else {
                *root = value.clone();
                return Ok(());
            };
            let parent = walk_mut(root, parent_p, true)
                .ok_or_else(|| String::from("cannot traverse update path"))?;
            match (parent, last) {
                (ScalarValue::Struct(es), UpdatePathStep::Key(k)) => {
                    if let Some(p) = es.iter().position(|(ek, _)| ek.as_ref() == k.as_str()) {
                        es[p].1 = value.clone();
                    } else {
                        es.push((k.clone().into_boxed_str(), value.clone()));
                    }
                }
                (ScalarValue::List(xs), UpdatePathStep::Index(i)) if *i < xs.len() => {
                    xs[*i] = value.clone();
                }
                _ => return Err(String::from("cannot assign update target")),
            }
        }
        UpdateIntent::Drop { path, .. } => {
            if let Some((last, par)) = path.split_last() {
                let _ = remove_at(root, par, last);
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
                if let Some(p) = es.iter().position(|(ek, _)| ek.as_ref() == k.as_str()) {
                    es[p].1 = v.clone();
                } else {
                    es.push((k.clone().into_boxed_str(), v.clone()));
                }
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
            let anchor = anchor_path
                .last()
                .ok_or_else(|| String::from("insert anchor missing"))?;
            insert_rel(
                root,
                container_path,
                anchor,
                *pos,
                key.as_ref().map(|k| k.clone().into_boxed_str()),
                value.clone(),
            )?;
        }
        UpdateIntent::Move {
            container_path,
            target_path,
            anchor_path,
            pos,
            ..
        } => {
            let (Some((t_last, t_par)), Some(a_last)) =
                (target_path.split_last(), anchor_path.last())
            else {
                return Err(String::from("invalid move path"));
            };
            let same_c = t_par == container_path.as_slice();
            let (rk, rv) = remove_at(root, t_par, t_last)?;
            let adj_a = match (same_c, t_last, a_last) {
                (true, UpdatePathStep::Index(ti), UpdatePathStep::Index(ai)) if ti < ai => {
                    UpdatePathStep::Index(ai - 1)
                }
                _ => a_last.clone(),
            };
            insert_rel(root, container_path, &adj_a, *pos, rk, rv)?;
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
