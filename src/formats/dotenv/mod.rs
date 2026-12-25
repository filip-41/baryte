//! Lossless Dotenv (`.env`) CST parser, `TreeTape`/`TreeFacts` projector,
//! byte-preserving edit driver, and streaming `DotenvWriter`.

#![forbid(unsafe_code)]

mod edit;
mod parse;
/// Streaming Dotenv [`crate::model::write::FormatWriter`] implementation.
pub mod write;

use crate::model::cst::driver::{CstEditDriver, define_kv_format_adapter};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::format::Duplicates;

pub use parse::{
    decode_dotenv_value, expand_dotenv_vars, parse_dotenv_cst, parse_dotenv_cst_with_options,
    project_dotenv_tape, project_dotenv_tape_with_options,
};
pub use write::DotenvWriter;

/// Options controlling Dotenv parsing, variable expansion, and tape projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DotenvOptions {
    /// Duplicate key resolution policy (default: [`Duplicates::Last`]).
    pub duplicates: Duplicates,
    /// Expand `$VAR`, `${VAR}`, `${VAR:-default}`, `${VAR-default}`, and `${VAR:+alt}` references
    /// in bare and double-quoted values using previously defined keys (default: `false`).
    pub expand: bool,
    /// Optional upper bound on total parsed entries (`0` = unlimited).
    pub max_nodes: usize,
}

impl Default for DotenvOptions {
    fn default() -> Self {
        Self {
            duplicates: Duplicates::Last,
            expand: false,
            max_nodes: 0,
        }
    }
}

define_kv_format_adapter!(
    DotenvCstAdapter,
    DotenvOptions,
    DOTENV_DRIVER,
    dotenv_driver,
    DotenvOptions {
        duplicates: Duplicates::Last,
        expand: false,
        max_nodes: 0
    },
    parse_dotenv_cst_with_options,
    project_dotenv_tape_with_options,
    root_value_node
);
