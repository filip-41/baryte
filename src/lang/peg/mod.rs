//! Pure `no_std + alloc` compiler for cut-bounded `~peg` grammars.
//!
//! Parses `~peg` grammars (supporting syntax rules `<-`, lexical rules `:=`,
//! `%skip`, typed captures `:int`/`:float`/`:bool`/`:date`/`:timestamp`/`:null`/`:str`,
//! inline `(?<name:type> ...)` groups, Grok `%{FRAG:name:type}` atoms, explicit local cuts
//! `^`/`~`, anchored regex atoms `/.../` and `~r/.../`), enforces Ford's static left-recursion
//! and nullable-repetition safety checks, synthesizes LL(1) `FIRST`-set `Cut`s, and lowers to
//! compact LPEG bytecode ([`crate::ir::auto::PegProgram`]).

#![forbid(unsafe_code)]

mod compiler;
mod parser;

use alloc::collections::BTreeMap;
use alloc::string::String;

use crate::ir::auto::{DEFAULT_GROK_MAX_DEPTH, DEFAULT_GROK_MAX_OUTPUT_BYTES, PegProgram};
use crate::lang::CompileError;

/// Options controlling `~peg` grammar compilation.
#[derive(Debug, Clone)]
pub struct PegCompileOptions {
    /// Optional caller-supplied custom Grok fragment definitions (`name -> pattern`) overriding or
    /// extending built-in fragments.
    pub custom_grok: BTreeMap<String, String>,
    /// Maximum Grok fragment expansion depth.
    pub max_grok_depth: usize,
    /// Maximum expanded Grok pattern byte length.
    pub max_grok_bytes: usize,
    /// When `true`, automatically inserts LL(1) [`crate::ir::auto::PegInstr::Cut`] instructions
    /// on choices with disjoint `FIRST` sets.
    pub auto_ll1_cuts: bool,
}

impl Default for PegCompileOptions {
    #[inline]
    fn default() -> Self {
        Self {
            custom_grok: BTreeMap::new(),
            max_grok_depth: DEFAULT_GROK_MAX_DEPTH,
            max_grok_bytes: DEFAULT_GROK_MAX_OUTPUT_BYTES,
            auto_ll1_cuts: true,
        }
    }
}

/// Compiles a `~peg` grammar string into an immutable [`PegProgram`] using default options.
pub fn compile(src: &str) -> Result<PegProgram, CompileError> {
    compile_with_options(src, &PegCompileOptions::default())
}

/// Compiles a `~peg` grammar string into an immutable [`PegProgram`] with custom options.
pub fn compile_with_options(
    src: &str,
    opts: &PegCompileOptions,
) -> Result<PegProgram, CompileError> {
    let ast = parser::parse_grammar(src, opts)?;
    compiler::compile_ast(ast, opts)
}
