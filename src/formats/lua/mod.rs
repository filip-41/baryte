//! Lossless Lua 5.4 data-table CST parser, `TreeTape`/`TreeFacts` projector,
//! byte-preserving edit driver, and streaming `LuaWriter`.

#![forbid(unsafe_code)]

mod edit;
mod parse;
/// Streaming Lua [`crate::model::write::FormatWriter`] implementation.
pub mod write;

use crate::model::DEFAULT_MAX_DEPTH;
use crate::model::cst::SyntaxKind as SK;
use crate::model::cst::driver::{CstEditDriver, define_kv_format_adapter};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::format::Duplicates;

pub use parse::{
    LuaNumber, decode_lua_string, parse_lua_cst, parse_lua_cst_with_options, parse_lua_number,
    project_lua_tape, project_lua_tape_with_options,
};
pub use write::LuaWriter;

/// Options controlling Lua table parsing, DoS budgets, and tape projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LuaOptions {
    /// Duplicate table-key resolution policy (default: [`Duplicates::Last`]).
    pub duplicates: Duplicates,
    /// Maximum nested table depth (default: [`DEFAULT_MAX_DEPTH`]).
    pub max_depth: usize,
    /// Optional upper bound on total parsed entries/values (`0` = unlimited).
    pub max_nodes: usize,
}

impl Default for LuaOptions {
    #[inline]
    fn default() -> Self {
        Self {
            duplicates: Duplicates::Last,
            max_depth: DEFAULT_MAX_DEPTH,
            max_nodes: 0,
        }
    }
}

/// Returns the root value [`NodeId`] inside a Lua CST (`SK::OBJECT` or `SK::SCALAR` under `ROOT`).
#[must_use]
pub fn root_value_node(tree: &CstTree) -> Option<NodeId> {
    tree.children_of(tree.root()).iter().rev().find_map(|c| {
        let nid = c.as_node()?;
        matches!(tree.kind_of(nid), Some(SK::OBJECT | SK::SCALAR)).then_some(nid)
    })
}

define_kv_format_adapter!(
    LuaCstAdapter,
    LuaOptions,
    LUA_DRIVER,
    lua_driver,
    LuaOptions {
        duplicates: Duplicates::Last,
        max_depth: DEFAULT_MAX_DEPTH,
        max_nodes: 0
    },
    parse_lua_cst_with_options,
    project_lua_tape_with_options
);
