//! Lossless Lua 5.4 data-table CST parser, `TreeTape`/`TreeFacts` projector,
//! byte-preserving edit driver, and streaming `LuaWriter`.

#![forbid(unsafe_code)]

mod edit;
mod parse;
/// Streaming Lua [`crate::model::write::FormatWriter`] implementation.
pub mod write;

use crate::model::DEFAULT_MAX_DEPTH;
use crate::model::cst::SyntaxKind as SK;
use crate::model::cst::driver::CstEditDriver;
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

/// Validates `src` as strict UTF-8 data-only Lua using default [`LuaOptions`].
pub fn validate(src: &[u8]) -> Result<(), EditError> {
    validate_with_options(src, LuaOptions::default())
}

/// Validates `src` as strict UTF-8 data-only Lua under `opts`.
pub fn validate_with_options(src: &[u8], opts: LuaOptions) -> Result<(), EditError> {
    let tree = parse_lua_cst_with_options(SourceBuf::from_utf8(src.to_vec())?, opts)?;
    let _ = project_lua_tape_with_options(&tree, opts)?;
    Ok(())
}

/// Returns the root value [`NodeId`] inside a Lua CST (`SK::OBJECT` or `SK::SCALAR` under `ROOT`).
#[must_use]
pub fn root_value_node(tree: &CstTree) -> Option<NodeId> {
    tree.children_of(tree.root()).iter().rev().find_map(|c| {
        let nid = c.as_node()?;
        matches!(tree.kind_of(nid), Some(SK::OBJECT | SK::SCALAR)).then_some(nid)
    })
}

/// Lua format CST adapter implementing byte-preserving edits and tape projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LuaCstAdapter {
    options: LuaOptions,
}

const LUA_DRIVER: LuaCstAdapter = LuaCstAdapter::new(LuaOptions {
    duplicates: Duplicates::Last,
    max_depth: DEFAULT_MAX_DEPTH,
    max_nodes: 0,
});

#[inline]
#[allow(dead_code)]
pub(crate) fn lua_driver() -> &'static dyn CstEditDriver {
    &LUA_DRIVER
}

impl LuaCstAdapter {
    /// Creates a Lua CST adapter configured with `options`.
    #[must_use]
    pub const fn new(options: LuaOptions) -> Self {
        Self { options }
    }
    /// Returns this adapter's [`LuaOptions`].
    #[must_use]
    pub const fn options(self) -> LuaOptions {
        self.options
    }
}
