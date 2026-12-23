//! Unified [`EditTarget`] path, live CST node, and tape-provenance resolution.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::model::cst::driver::{CstEditDriver, UnshareEvent};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{ChildId, CstTree, NodeId};

pub use crate::model::cst::driver::EditStep;

/// Identifies a target node or token inside an [`crate::ops::edit::EditSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditTarget<'a> {
    /// Direct CST child reference (branch node or leaf token).
    Node(ChildId),
    /// Logical path from the document root value.
    Path(&'a [EditStep<'a>]),
    /// Preorder node index into the projected [`crate::model::TreeTape`].
    TapeNode(u32),
}

/// Returns `true` if `nid` is live and reachable from `tree.root()` via parent links and active
/// child slices.
#[inline]
#[must_use]
pub fn is_node_reachable_from_root(tree: &CstTree, nid: NodeId) -> bool {
    tree.is_node_reachable_from_root(nid)
}

pub(crate) enum ResolveMode<'a> {
    Read,
    Mutate {
        allow_unshare: bool,
        unshared: &'a mut Vec<UnshareEvent>,
    },
}

pub(crate) fn resolve_target_with_driver(
    tree: &mut CstTree,
    driver: &dyn CstEditDriver,
    cached_prov: &mut Option<Vec<TapeProvenance>>,
    target: EditTarget<'_>,
    mut mode: ResolveMode<'_>,
) -> Result<ChildId, EditError> {
    match target {
        EditTarget::Node(cid) => {
            if !tree.is_child_reachable_from_root(cid) {
                return Err(EditError::NotFound);
            }
            Ok(cid)
        }
        EditTarget::TapeNode(idx) => {
            let prov = match cached_prov {
                Some(p) => p.as_slice(),
                None => {
                    let (_, _, p) = driver.project_tape(tree)?;
                    cached_prov.insert(p).as_slice()
                }
            };
            let entry = prov.get(idx as usize).copied().ok_or(EditError::NotFound)?;
            match mode {
                ResolveMode::Read => match entry {
                    TapeProvenance::Direct(cid) => {
                        if !tree.is_child_reachable_from_root(cid) {
                            return Err(EditError::NotFound);
                        }
                        Ok(cid)
                    }
                    TapeProvenance::XmlVirtualArray { parent, first_elem } => {
                        if !tree.is_node_reachable_from_root(parent)
                            || !tree.is_node_reachable_from_root(first_elem)
                        {
                            return Err(EditError::NotFound);
                        }
                        Ok(ChildId::node(first_elem)?)
                    }
                    TapeProvenance::YamlAlias { .. } | TapeProvenance::YamlInherited { .. } => {
                        Err(EditError::AliasUnshare)
                    }
                },
                ResolveMode::Mutate {
                    allow_unshare,
                    unshared,
                } => driver.resolve_provenance_mut(tree, entry, allow_unshare, unshared),
            }
        }
        EditTarget::Path(steps) => {
            let mut cur = driver
                .root_value_node(tree)
                .ok_or(EditError::InvalidTarget)?;
            for &step in steps {
                cur = match &mut mode {
                    ResolveMode::Read => driver.resolve_step(tree, cur, step)?,
                    ResolveMode::Mutate {
                        allow_unshare,
                        unshared,
                    } => driver.resolve_step_mut(tree, cur, step, *allow_unshare, unshared)?,
                };
            }
            Ok(ChildId::node(cur)?)
        }
    }
}
