//! Lossless INI CST parser, `TreeTape`/`TreeFacts` projector, edit driver, and `IniWriter`.

#![forbid(unsafe_code)]

mod edit;
mod parse;
pub(crate) mod write;

use crate::model::cst::driver::{CstEditDriver, define_kv_format_adapter};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::format::Duplicates;

#[doc(hidden)]
pub use parse::decode_ini_value;
pub use parse::{
    parse_ini_cst, parse_ini_cst_with_options, project_ini_tape, project_ini_tape_with_options,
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

define_kv_format_adapter!(
    IniCstAdapter,
    IniOptions,
    INI_DRIVER,
    ini_driver,
    IniOptions {
        duplicates: Duplicates::Last,
        max_nodes: 0
    },
    parse_ini_cst_with_options,
    project_ini_tape_with_options,
    root_value_node
);
