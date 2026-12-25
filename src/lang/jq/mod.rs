//! Full jq 1.8.2 compiler, lazy prelude, module linker, and 3-step compile-time hybrid prefix
//! splitter (`no_std + alloc`, zero `unsafe`, zero ambient OS I/O).

#![forbid(unsafe_code)]

mod ast;
mod compile;
mod lex;
mod modules;
mod parse;
mod prelude;
pub mod split;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::ir::JqProgram;

pub use crate::lang::is_format_tag as is_format_embed_tag;
pub use modules::{ModuleLoader, inspect_module_meta};
pub use prelude::is_known_builtin;
pub use split::{ColumnarPrefix, HybridSplit, PrefixOp};

/// Default maximum parser / AST / compiler recursion depth.
pub const DEFAULT_MAX_JQ_DEPTH: usize = 96;

/// Classification of a jq compilation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum JqErrorKind {
    /// Lexical or syntactic grammar error.
    Syntax,
    /// Undefined variable, undefined function, duplicate definition, or static semantic error.
    Semantic,
    /// Parser or compiler recursion depth exceeded.
    Depth,
    /// Module lookup, validation, or circular import error.
    Module,
    /// Invalid or unsupported `~lang{...}` embed directive (including format-tag guardrail).
    Embed,
}

/// Compile error returned by [`compile_jq`] or [`compile_jq_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JqError {
    /// Zero-based byte offset in the source file where the error occurred.
    pub offset: usize,
    /// One-based line number in the source file.
    pub line: usize,
    /// One-based column number in the source file.
    pub col: usize,
    /// Source file label (`"<top-level>"` for inline filters).
    pub file: String,
    /// Classification of the error.
    pub kind: JqErrorKind,
    /// Human-readable jq diagnostic message.
    pub message: String,
}

impl JqError {
    /// Constructs a [`JqError`] computing `(line, col)` from `src` and `offset`.
    #[must_use]
    pub fn at(
        src: &str,
        file: &str,
        offset: usize,
        kind: JqErrorKind,
        message: impl Into<String>,
    ) -> Self {
        let clamped = offset.min(src.len());
        let (line, col) = line_col_of(src, clamped);
        Self {
            offset: clamped,
            line,
            col,
            file: String::from(if file.is_empty() { "<top-level>" } else { file }),
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for JqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "jq: error: {} at {}, line {}, column {}",
            self.message, self.file, self.line, self.col
        )
    }
}

impl core::error::Error for JqError {}

pub(crate) fn line_col_of(src: &str, offset: usize) -> (usize, usize) {
    let mut line = 1usize;
    let mut col = 1usize;
    for &b in &src.as_bytes()[..offset.min(src.len())] {
        if b == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

/// Options controlling jq compilation, module resolution, and pre-bound external variables.
#[derive(Clone)]
pub struct JqCompileOptions<'a> {
    /// Source file name used for `$__loc__` and diagnostics (`"<top-level>"` if empty).
    pub file_name: &'a str,
    /// Maximum parser / compiler recursion depth (default [`DEFAULT_MAX_JQ_DEPTH`]).
    pub max_depth: usize,
    /// Pre-declared external variable names (e.g. from `--arg` / `--argjson` / `--slurpfile`).
    pub variables: &'a [&'a str],
    /// Module search paths for `import` / `include`.
    pub search_paths: &'a [&'a str],
    /// Optional explicit [`ModuleLoader`] (no ambient filesystem access).
    pub loader: Option<&'a dyn ModuleLoader>,
    /// Whether to attempt the 3-step compile-time hybrid prefix split.
    pub enable_hybrid_split: bool,
}

impl Default for JqCompileOptions<'_> {
    fn default() -> Self {
        Self {
            file_name: "<top-level>",
            max_depth: DEFAULT_MAX_JQ_DEPTH,
            variables: &[],
            search_paths: &[],
            loader: None,
            enable_hybrid_split: true,
        }
    }
}

/// Output of compiling a jq 1.8.2 filter string: the executable [`JqProgram`] bytecode plus an
/// optional compile-time [`HybridSplit`] columnar prefix.
#[derive(Debug, Clone)]
pub struct CompiledJq {
    /// Complete executable VM bytecode for the full jq query (always runnable without split).
    pub program: JqProgram,
    /// Optional compile-time hybrid prefix split (columnar `PlanArena` prefix + residual VM tail).
    pub hybrid: Option<HybridSplit>,
    /// Module metadata JSON strings extracted from `module {...};` header, if present.
    pub module_meta: Option<String>,
    /// Names of prelude definitions lazily pulled in during compilation.
    pub used_prelude: Vec<String>,
}

/// Compiles a jq 1.8.2 filter string with default options.
pub fn compile_jq(src: &str) -> Result<CompiledJq, JqError> {
    compile_jq_with_options(src, &JqCompileOptions::default())
}

/// Compiles a jq 1.8.2 filter string with explicit [`JqCompileOptions`].
pub fn compile_jq_with_options(
    src: &str,
    opts: &JqCompileOptions<'_>,
) -> Result<CompiledJq, JqError> {
    let max_depth = opts.max_depth.max(8);
    let file = if opts.file_name.is_empty() {
        "<top-level>"
    } else {
        opts.file_name
    };
    let parsed = parse::parse_program(src, file, max_depth)?;
    let linked = modules::link_modules(&parsed, src, file, opts, max_depth)?;
    let hybrid = if opts.enable_hybrid_split && linked.imports.is_empty() {
        split::try_split_jq_prefix(&parsed.body, src, opts)?
    } else {
        None
    };
    let (program, used_prelude) =
        compile::compile_program(&parsed, &linked, src, file, opts, max_depth)?;
    Ok(CompiledJq {
        program,
        hybrid,
        module_meta: parsed.module_meta_json,
        used_prelude,
    })
}

/// Valid semantic fact names for `.@fact` steps.
pub(crate) const KNOWN_FACTS: &[&str] = &[
    "comment",
    "comment_head",
    "head_comment",
    "comment_inline",
    "inline_comment",
    "comment_foot",
    "foot_comment",
    "tag",
    "style",
    "anchor",
    "alias",
    "attrs",
    "name",
    "namespace",
    "content",
    "pi",
    "doctype",
    "cdata",
];

pub(crate) fn is_known_fact(name: &str) -> bool {
    KNOWN_FACTS.contains(&name)
}
