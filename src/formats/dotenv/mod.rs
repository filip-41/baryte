//! Lossless Dotenv (`.env`) CST parser, `TreeTape`/`TreeFacts` projector,
//! byte-preserving edit driver, and streaming `DotenvWriter`.

#![forbid(unsafe_code)]

mod edit;
mod parse;
/// Streaming Dotenv [`crate::model::write::FormatWriter`] implementation.
pub mod write;

use crate::model::cst::driver::CstEditDriver;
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

/// Validates `src` as strict UTF-8 Dotenv using default [`DotenvOptions`].
pub fn validate(src: &[u8]) -> Result<(), EditError> {
    validate_with_options(src, DotenvOptions::default())
}

/// Validates `src` as strict UTF-8 Dotenv under `opts`.
pub fn validate_with_options(src: &[u8], opts: DotenvOptions) -> Result<(), EditError> {
    let tree = parse_dotenv_cst_with_options(SourceBuf::from_utf8(src.to_vec())?, opts)?;
    project_dotenv_tape_with_options(&tree, opts).map(|_| ())
}

/// Returns the root object [`NodeId`] inside a Dotenv CST.
#[must_use]
pub fn root_value_node(tree: &CstTree) -> Option<NodeId> {
    tree.children_of(tree.root())
        .iter()
        .find_map(|c| c.as_node())
}

/// Dotenv format CST adapter implementing byte-preserving edits and tape projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DotenvCstAdapter {
    options: DotenvOptions,
}

const DOTENV_DRIVER: DotenvCstAdapter = DotenvCstAdapter::new(DotenvOptions {
    duplicates: Duplicates::Last,
    expand: false,
    max_nodes: 0,
});

#[allow(dead_code)]
pub(crate) fn dotenv_driver() -> &'static dyn CstEditDriver {
    &DOTENV_DRIVER
}

impl DotenvCstAdapter {
    /// Creates a Dotenv CST adapter configured with `options`.
    #[must_use]
    pub const fn new(options: DotenvOptions) -> Self {
        Self { options }
    }
    /// Returns this adapter's [`DotenvOptions`].
    #[must_use]
    pub const fn options(self) -> DotenvOptions {
        self.options
    }
}
