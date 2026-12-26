//! Pure `no_std + alloc` compiler for `sq` — Stury's default query, validation (`shape` +
//! `check`), and lossless document-update (`doc update { ... }`) language.
//!
//! Lowers relational queries directly onto [`crate::ir::PlanArena`] (`EvalDialect::Sq`) and
//! dynamic/tree expressions onto [`crate::ir::JqProgram`] (`EvalDialect::Sq`) with zero duplicate
//! execution engine.

#![forbid(unsafe_code)]

/// Constructs a multi-field AST/struct variant cleanly without vertical boilerplate.
macro_rules! mk {
    ($($p:ident)::+, $($f:ident $(: $v:expr)?),* $(,)?) => {
        $($p)::+ { $($f $(: $v)?),* }
    };
    ($($p:ident)::+, $($f:ident $(: $v:expr)?);* $(;)?) => {
        $($p)::+ { $($f $(: $v)?),* }
    };
}

pub(crate) mod ast;
pub(crate) mod check;
pub(crate) mod lex;
pub(crate) mod lower_plan;
pub(crate) mod lower_vm;
pub(crate) mod parse;
pub(crate) mod update;

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::ir::{JqProgram, PlanArena};
use crate::lang::{DEFAULT_MAX_QUERY_DEPTH, ModuleLoader};

pub use lower_plan::SqTableSchema;

/// Classification of a `sq` compilation error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SqErrorKind {
    /// Lexical or grammatical syntax error (including explicit `|>` pipe rejection).
    Syntax,
    /// Static semantic, category (Value vs Sequence), arity, or closed-shape field error.
    Semantic,
    /// Module import / include resolution, cycle, or path-security error.
    Module,
    /// Expression or module nesting depth limit exceeded.
    Depth,
    /// Embedded query language tag or mode error.
    Embed,
}

/// Compilation diagnostic returned by [`compile_sq`] and [`compile_sq_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqError {
    /// Zero-based byte offset in the source file.
    pub offset: usize,
    /// One-based line number.
    pub line: usize,
    /// One-based column number.
    pub col: usize,
    /// Source filename (`"<inline>"` when omitted).
    pub file: String,
    /// Error classification.
    pub kind: SqErrorKind,
    /// Human-readable error message.
    pub message: String,
}

impl SqError {
    /// Constructs a [`SqError`] computing 1-based `(line, col)` from `src` and `offset`.
    #[must_use]
    pub fn at(
        src: &str,
        file: &str,
        offset: usize,
        kind: SqErrorKind,
        message: impl Into<String>,
    ) -> Self {
        let (line, col) = line_col(src, offset);
        Self {
            offset,
            line,
            col,
            file: String::from(file),
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for SqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}:{}: {:?} error: {}",
            self.file, self.line, self.col, self.kind, self.message
        )
    }
}

impl core::error::Error for SqError {}

/// Non-fatal compiler warning (e.g. builtin shadowing, outer-join bare yield, match binding shadow).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqWarning {
    /// Zero-based byte offset.
    pub offset: usize,
    /// One-based line number.
    pub line: usize,
    /// One-based column number.
    pub col: usize,
    /// Warning message.
    pub message: String,
}

/// Policy governing local bindings that shadow prelude builtins or contextual keywords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShadowingPolicy {
    /// Warn on builtin shadows and match-arm pattern shadows; silent on contextual keywords.
    #[default]
    Warn,
    /// Suppress all shadowing warnings.
    Disabled,
    /// Compile-time error on builtin shadows; silent on contextual keywords.
    Enforce,
    /// Compile-time error on both builtin and contextual keyword shadows.
    StrictEnforce,
}

/// Top-level implicit wrapping mode (`stury --sq`, `stury edit --sq`, `stury check --sq`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SqWrapMode {
    /// Standard query mode (explicit `update { ... }` and `check { ... }` still recognized).
    #[default]
    Query,
    /// Edit mode: unwrapped top-level update verbs wrap implicitly into `update { ... }`.
    Edit,
    /// Check mode: shape-only, unwrapped `assert`/`warn`/`for`, or plain bool expressions wrap
    /// implicitly into `check { ... }`.
    Check,
}

/// Top-level execution mode of a compiled `sq` program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqProgramMode {
    /// Standard query returning zero, one, or many values.
    Query,
    /// Lossless document update (`update { ... }`).
    Update,
    /// Declarative validation (`check { ... }` or shape-only).
    Check,
}

/// Options controlling [`compile_sq_with_options`].
#[derive(Clone, Default)]
pub struct SqCompileOptions<'a> {
    /// Logical source filename used in diagnostics (`"<inline>"` if empty).
    pub file_name: &'a str,
    /// Relative search directories consulted when resolving `import` / `include` modules.
    pub search_paths: &'a [&'a str],
    /// Explicit capability-driven module loader (zero ambient `std::fs`).
    pub loader: Option<&'a dyn ModuleLoader>,
    /// Maximum expression/pattern nesting depth (0 uses [`DEFAULT_MAX_QUERY_DEPTH`]).
    pub max_depth: usize,
    /// Builtin / contextual-keyword shadowing policy.
    pub shadowing_policy: ShadowingPolicy,
    /// Implicit top-level wrapper mode (`Query`, `Edit`, or `Check`).
    pub wrap_mode: SqWrapMode,
    /// Optional relational table schemas keyed by source name (`"input"`, `"inputs"`, source names)
    /// enabling direct [`PlanArena`] vectorized lowering.
    pub table_schemas: BTreeMap<String, SqTableSchema>,
}

/// Output of compiling a `sq` program.
#[derive(Debug, Clone)]
pub struct CompiledSq {
    /// Program execution mode (`Query`, `Update`, or `Check`).
    pub mode: SqProgramMode,
    /// Lowered vectorized relational [`PlanArena`] (`EvalDialect::Sq`) when the query is
    /// eligible for columnar execution (scan predicate pushdown, `HashJoin`, `HashAggregate`,
    /// `Window`, `TopK`).
    pub plan: Option<PlanArena>,
    /// Concise reason relational [`PlanArena`] lowering was declined when [`Self::plan`] is `None`.
    pub plan_decline_reason: Option<&'static str>,
    /// Lowered [`JqProgram`] (`EvalDialect::Sq`) bytecode for `JqSession` / `JqVm`.
    pub bytecode: Option<JqProgram>,
    /// Non-fatal compiler warnings.
    pub warnings: Vec<SqWarning>,
    /// Resolved transitive module paths / `std/*` imports.
    pub imports: Vec<String>,
    /// `true` iff the program inspects or mutates semantic facts/attributes (`.@`, `.&`, `with`,
    /// `same`, `facts()`, `fact()`, `attr()`, `copy_facts()`). Plain `==`/`!=` NEVER sets this!
    pub uses_facts: bool,
    /// `true` when the lowered relational [`Self::plan`] yields a single scalar expression
    /// (`yield r.id`) rather than an object record (`yield { value: r.value }`).
    pub is_scalar_yield: bool,
}

impl CompiledSq {
    /// Returns `true` when the lowered relational plan yields a single bare scalar expression
    /// rather than an object record.
    #[inline]
    #[must_use]
    pub const fn is_scalar_yield(&self) -> bool {
        self.is_scalar_yield
    }
}

/// Compiles a `sq` source string using default [`SqCompileOptions`].
pub fn compile_sq(src: &str) -> Result<CompiledSq, SqError> {
    compile_sq_with_options(src, &SqCompileOptions::default())
}

/// Compiles a `sq` source string with explicit [`SqCompileOptions`].
pub fn compile_sq_with_options(
    src: &str,
    opts: &SqCompileOptions<'_>,
) -> Result<CompiledSq, SqError> {
    let file = if opts.file_name.is_empty() {
        "<inline>"
    } else {
        opts.file_name
    };
    let max_depth = if opts.max_depth == 0 {
        DEFAULT_MAX_QUERY_DEPTH
    } else {
        opts.max_depth
    };
    let eff_opts = SqCompileOptions {
        file_name: file,
        max_depth,
        ..opts.clone()
    };

    let parsed = parse::parse_program(src, file, max_depth, eff_opts.wrap_mode)?;
    let checked = check::check_and_link(parsed, src, &eff_opts)?;

    let mode = match &checked.program.body {
        ast::ProgramBody::Expr(_) => SqProgramMode::Query,
        ast::ProgramBody::Update(_) => SqProgramMode::Update,
        ast::ProgramBody::Check(_) | ast::ProgramBody::ShapeOnly => SqProgramMode::Check,
    };

    let (plan, is_scalar_yield, plan_decline_reason) = if mode == SqProgramMode::Query {
        match lower_plan::try_lower_to_plan(&checked.program, &eff_opts.table_schemas) {
            Ok((p, scalar)) => (Some(p), scalar, None),
            Err(why) => (None, false, Some(why)),
        }
    } else {
        (None, false, Some("non-query-mode"))
    };

    let bytecode = lower_vm::try_lower_to_vm(
        &checked.program,
        &checked.shapes,
        checked.input_type.as_ref(),
        &checked.std_aliases,
    );

    Ok(CompiledSq {
        mode,
        plan,
        plan_decline_reason,
        bytecode,
        warnings: checked.warnings,
        imports: checked.imports,
        uses_facts: checked.uses_facts,
        is_scalar_yield,
    })
}

pub(crate) fn line_col(src: &str, offset: usize) -> (usize, usize) {
    crate::model::offset_to_line_col(src.as_bytes(), offset)
}
