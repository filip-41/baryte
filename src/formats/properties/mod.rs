//! Lossless Java `.properties` CST parser, `TreeTape`/`TreeFacts` projector,
//! byte-preserving edit driver, and streaming `PropertiesWriter`.

#![forbid(unsafe_code)]

mod edit;
mod parse;
/// Streaming Java `.properties` [`crate::model::write::FormatWriter`] implementation.
pub mod write;

use alloc::vec::Vec;

use crate::model::TreeTape;
use crate::model::cst::driver::CstEditDriver;
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::facts::TreeFacts;
use crate::model::format::Duplicates;

pub use parse::{
    decode_properties_text, parse_properties_cst, parse_properties_cst_with_options,
    project_properties_tape, project_properties_tape_with_options,
};
pub use write::PropertiesWriter;

/// Options controlling Java `.properties` parsing, validation, and tape projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PropertiesOptions {
    /// Duplicate key resolution policy (default: [`Duplicates::Last`]).
    pub duplicates: Duplicates,
    /// Optional upper bound on total parsed entries (`0` = unlimited).
    pub max_nodes: usize,
}

impl Default for PropertiesOptions {
    #[inline]
    fn default() -> Self {
        Self {
            duplicates: Duplicates::Last,
            max_nodes: 0,
        }
    }
}

/// Validates `src` as strict UTF-8 Java `.properties` using default [`PropertiesOptions`].
pub fn validate(src: &[u8]) -> Result<(), EditError> {
    validate_with_options(src, PropertiesOptions::default())
}

/// Validates `src` as strict UTF-8 Java `.properties` under `opts`.
pub fn validate_with_options(src: &[u8], opts: PropertiesOptions) -> Result<(), EditError> {
    let tree = parse_properties_cst_with_options(SourceBuf::from_utf8(src.to_vec())?, opts)?;
    let _ = project_properties_tape_with_options(&tree, opts)?;
    Ok(())
}

/// Returns the root object [`NodeId`] inside a `.properties` CST.
#[must_use]
pub fn root_value_node(tree: &CstTree) -> Option<NodeId> {
    tree.children_of(tree.root())
        .iter()
        .find_map(|c| c.as_node())
}

/// Java `.properties` format CST adapter implementing byte-preserving edits and tape projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PropertiesCstAdapter {
    options: PropertiesOptions,
}

const PROPERTIES_DRIVER: PropertiesCstAdapter = PropertiesCstAdapter::new(PropertiesOptions {
    duplicates: Duplicates::Last,
    max_nodes: 0,
});

#[inline]
#[allow(dead_code)]
pub(crate) fn properties_driver() -> &'static dyn CstEditDriver {
    &PROPERTIES_DRIVER
}

impl PropertiesCstAdapter {
    /// Creates a `.properties` CST adapter configured with `options`.
    #[inline]
    #[must_use]
    pub const fn new(options: PropertiesOptions) -> Self {
        Self { options }
    }
    /// Returns this adapter's [`PropertiesOptions`].
    #[inline]
    #[must_use]
    pub const fn options(self) -> PropertiesOptions {
        self.options
    }
    /// Parses `src` into a lossless `.properties` [`CstTree`].
    pub fn parse(self, src: SourceBuf) -> Result<CstTree, EditError> {
        parse_properties_cst_with_options(src, self.options)
    }
    /// Validates raw `.properties` bytes under this adapter's options.
    pub fn validate_bytes(self, bytes: &[u8]) -> Result<(), EditError> {
        validate_with_options(bytes, self.options)
    }
    /// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from `tree`.
    pub fn project_tape<'t>(
        self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        project_properties_tape_with_options(tree, self.options)
    }
}
