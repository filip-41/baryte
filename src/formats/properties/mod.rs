//! Lossless Java `.properties` CST parser, `TreeTape`/`TreeFacts` projector,
//! byte-preserving edit driver, and streaming `PropertiesWriter`.

#![forbid(unsafe_code)]

mod edit;
mod parse;
/// Streaming Java `.properties` [`crate::model::write::FormatWriter`] implementation.
pub mod write;

use crate::model::cst::driver::{CstEditDriver, define_kv_format_adapter};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{CstTree, NodeId};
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

define_kv_format_adapter!(
    PropertiesCstAdapter,
    PropertiesOptions,
    PROPERTIES_DRIVER,
    properties_driver,
    PropertiesOptions {
        duplicates: Duplicates::Last,
        max_nodes: 0
    },
    parse_properties_cst_with_options,
    project_properties_tape_with_options,
    root_value_node
);
