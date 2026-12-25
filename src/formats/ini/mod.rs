//! Lossless INI CST parser, `TreeTape`/`TreeFacts` projector, edit driver, and `IniWriter`.

#![forbid(unsafe_code)]

mod edit;
mod parse;
/// Streaming INI [`crate::model::write::FormatWriter`] implementation.
pub mod write;

use crate::model::cst::driver::CstEditDriver;
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::format::Duplicates;

pub use parse::{
    decode_ini_value, parse_ini_cst, parse_ini_cst_with_options, project_ini_tape,
    project_ini_tape_with_options,
};
pub use write::IniWriter;

/// Options controlling INI parsing, validation, and tape projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IniOptions {
    /// Duplicate key resolution policy (default: [`Duplicates::Last`]).
    pub duplicates: Duplicates,
    /// Optional upper bound on total parsed entries/sections (`0` = unlimited).
    pub max_nodes: usize,
}

impl Default for IniOptions {
    fn default() -> Self {
        Self {
            duplicates: Duplicates::Last,
            max_nodes: 0,
        }
    }
}

/// Validates `src` as strict UTF-8 INI using default [`IniOptions`].
pub fn validate(src: &[u8]) -> Result<(), EditError> {
    validate_with_options(src, IniOptions::default())
}

/// Validates `src` as strict UTF-8 INI under `opts`.
pub fn validate_with_options(src: &[u8], opts: IniOptions) -> Result<(), EditError> {
    let tree = parse_ini_cst_with_options(SourceBuf::from_utf8(src.to_vec())?, opts)?;
    project_ini_tape_with_options(&tree, opts).map(|_| ())
}

/// Returns the root object [`NodeId`] inside an INI CST.
#[must_use]
pub fn root_value_node(tree: &CstTree) -> Option<NodeId> {
    tree.children_of(tree.root())
        .iter()
        .find_map(|c| c.as_node())
}

/// INI format CST adapter implementing byte-preserving edits and tape projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IniCstAdapter {
    options: IniOptions,
}

const INI_DRIVER: IniCstAdapter = IniCstAdapter::new(IniOptions {
    duplicates: Duplicates::Last,
    max_nodes: 0,
});

#[allow(dead_code)]
pub(crate) fn ini_driver() -> &'static dyn CstEditDriver {
    &INI_DRIVER
}

impl IniCstAdapter {
    /// Creates an INI CST adapter configured with `options`.
    #[must_use]
    pub const fn new(options: IniOptions) -> Self {
        Self { options }
    }
    /// Returns this adapter's [`IniOptions`].
    #[must_use]
    pub const fn options(self) -> IniOptions {
        self.options
    }
}
