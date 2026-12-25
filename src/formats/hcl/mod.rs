//! HCL2 lossless Concrete Syntax Tree (CST) parser, `TreeTape`/`TreeFacts` projector,
//! byte-preserving edit driver, and streaming writer (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

mod edit;
mod parse;
mod project;
mod scalar;
/// Streaming HCL2 writer implementing [`crate::model::write::FormatWriter`].
pub mod write;

use crate::model::DEFAULT_MAX_DEPTH;
use crate::model::cst::SyntaxKind;
use crate::model::cst::driver::CstEditDriver;

pub use edit::{HclAlignmentPolicy, HclCstAdapter};
pub use parse::{parse_hcl_cst, parse_hcl_cst_with_limits, validate};
pub use project::project_hcl_tape;
pub use scalar::{decode_hcl_heredoc, decode_hcl_string, is_hcl_ident};
pub use write::{HclWriter, write_hcl};

/// HCL2 CST syntax node kind for a body attribute (`name = expr`).
pub const SK_ATTR: SyntaxKind = SyntaxKind(201);
/// HCL2 CST syntax node kind for a block (`type "lbl1" lbl2 { ... }`).
pub const SK_BLOCK: SyntaxKind = SyntaxKind(202);
/// HCL2 CST syntax node kind for a heredoc literal (`<<EOF ... EOF` or `<<-EOF ... EOF`).
pub const SK_HEREDOC: SyntaxKind = SyntaxKind(204);
/// HCL2 CST syntax node kind for a general HCL2 expression (traversal, call, operator, `for`).
pub const SK_EXPR: SyntaxKind = SyntaxKind(205);
/// HCL2 CST syntax node kind wrapping a block type or label segment (`meta` = segment index).
pub(crate) const SK_BLOCK_SEG: SyntaxKind = SyntaxKind(206);

/// Token flag marking an indented (`<<-DELIM`) heredoc token.
pub(crate) const TF_HEREDOC_INDENTED: u8 = 1 << 6;
/// Token flag marking a string or heredoc containing live `${...}` / `%{...}` templates.
pub(crate) const TF_TEMPLATE: u8 = 1 << 7;

/// Private `TreeTape` scalar flag marking a native HCL2 expression string (`SK_EXPR`).
pub(crate) const TAPE_FLAG_HCL_EXPR: u16 = 1 << 14;
/// Private `TreeTape` scalar flag marking a native HCL2 string/heredoc containing live templates.
pub(crate) const TAPE_FLAG_HCL_TEMPLATE: u16 = 1 << 15;

/// Resource limits enforced during HCL2 CST parsing and projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HclLimits {
    /// Maximum nesting depth of blocks, objects, tuples, expressions, and templates.
    pub max_depth: usize,
    /// Maximum logical nodes created during parsing/projection (`0` = unlimited).
    pub max_nodes: usize,
}

impl Default for HclLimits {
    #[inline]
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_DEPTH,
            max_nodes: 0,
        }
    }
}

const HCL_DRIVER: HclCstAdapter = HclCstAdapter::new(HclAlignmentPolicy::MinimalDiff);

/// Returns the default HCL2 [`CstEditDriver`] for `ops::edit::EditSession`.
#[allow(dead_code)]
#[inline]
pub(crate) fn hcl_driver() -> &'static dyn CstEditDriver {
    &HCL_DRIVER
}
