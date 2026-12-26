//! Lossless Dotenv (`.env`) CST parser, `TreeTape`/`TreeFacts` projector,
//! byte-preserving edit driver, and streaming `DotenvWriter`.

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
pub use parse::{decode_dotenv_value, expand_dotenv_vars};
pub use parse::{
    parse_dotenv_cst, parse_dotenv_cst_with_options, project_dotenv_tape,
    project_dotenv_tape_with_options,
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

/// Creates a Dotenv [`DotenvCstAdapter`] (implementing `CstEditDriver`) configured with
/// `options` (for example `DotenvOptions { expand: true, ..Default::default() }`).
#[inline]
#[must_use]
pub const fn dotenv_driver_with_options(options: DotenvOptions) -> DotenvCstAdapter {
    DotenvCstAdapter::new(options)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotenv_driver_with_options_enables_variable_expansion() {
        let src = b"HOST=localhost\nURL=https://$HOST/api\n";
        let drv = dotenv_driver_with_options(DotenvOptions {
            expand: true,
            ..DotenvOptions::default()
        });
        let tree = drv
            .parse(SourceBuf::from_utf8(src.to_vec()).unwrap())
            .unwrap();
        let (tape, _, _) = drv.project_tape(&tree).unwrap();
        let mut buf = alloc::vec::Vec::new();
        let url_node = tape.nodes()[4];
        let _ = tape.decode_string(url_node, &mut buf);
        assert_eq!(buf, b"https://localhost/api");
    }
}
