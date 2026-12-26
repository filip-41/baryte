//! TOML 1.0/1.1 lossless Concrete Syntax Tree (CST) parser, `TreeTape`/`TreeFacts` projector,
//! byte-preserving edit driver, and streaming writer (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

mod edit;
mod parse;
mod project;
mod scalar;
mod tape;
pub(crate) mod write;

use crate::model::DEFAULT_MAX_DEPTH;
use crate::model::cst::driver::CstEditDriver;
use crate::model::cst::{SyntaxKind, TokenKind};

pub use edit::TomlCstAdapter;
pub use parse::{
    parse_toml_cst, parse_toml_cst_with_limits, parse_toml_cst_with_spec, validate,
    validate_with_spec,
};
pub use project::project_toml_tape;
#[doc(hidden)]
pub use scalar::{
    TomlDateTime, TomlDateTimeKind, TomlNumber, parse_toml_datetime, parse_toml_number,
};
pub use tape::{parse_toml_tape, parse_toml_tape_with_options, validate_with_options};
pub use write::{TomlWriter, write_toml};

/// TOML-specific CST syntax node kind for a standard `[table]` header and its owned entries.
pub(crate) const SK_TABLE_SECTION: SyntaxKind = SyntaxKind(100);
/// TOML-specific CST syntax node kind for an `[[array.of.tables]]` header and its owned entries.
pub(crate) const SK_ARRAY_TABLE_SECTION: SyntaxKind = SyntaxKind(101);
/// TOML-specific CST syntax node kind for a `[a.b]` or `[[a.b]]` header wrapper.
pub(crate) const SK_HEADER: SyntaxKind = SyntaxKind(102);
/// TOML-specific CST syntax node kind for a simple or dotted key path (`a.b."c"`).
pub(crate) const SK_KEY_PATH: SyntaxKind = SyntaxKind(103);
/// TOML-specific CST syntax node kind wrapping one segment inside [`SK_KEY_PATH`] (`meta` = segment index).
pub(crate) const SK_KEY_SEG: SyntaxKind = SyntaxKind(104);

/// TOML-specific token flag for multiline double-quoted (`"""..."""`) or single-quoted (`'''...'''`).
pub(crate) const TF_MULTILINE: u8 = 1 << 6;
/// TOML-specific token flag for date/time/datetime temporal literals.
pub(crate) const TF_TEMPORAL: u8 = 1 << 7;

/// Token kind used for TOML bare/quoted keys and temporal values (mapped onto core [`TokenKind`]).
pub(crate) const TK_DATETIME: TokenKind = TokenKind::SCALAR;

/// TOML specification version governing 1.0 vs 1.1 syntax rules and emitter output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TomlSpec {
    /// Strict TOML 1.0 (single-line inline tables without trailing commas, mandatory datetime seconds,
    /// no `\e`/`\xHH` escapes).
    V1_0,
    /// TOML 1.1 (multiline inline tables with trailing commas, optional datetime seconds,
    /// `\e` and `\xHH` escapes).
    #[default]
    V1_1,
}

impl TomlSpec {
    /// Returns `true` for [`TomlSpec::V1_1`].
    #[inline]
    #[must_use]
    pub const fn is_v11(self) -> bool {
        matches!(self, Self::V1_1)
    }
}

/// Resource limits enforced during TOML CST parsing and semantic projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TomlLimits {
    /// Maximum nesting depth of tables, arrays, and inline tables.
    pub max_depth: usize,
    /// Maximum logical DOM nodes created during parsing/projection (`0` = unlimited).
    pub max_nodes: usize,
}

impl Default for TomlLimits {
    #[inline]
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_DEPTH,
            max_nodes: 0,
        }
    }
}

/// Options governing direct TOML tape parsing and validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TomlParseOptions {
    /// TOML specification version (`V1_0` or `V1_1`).
    pub spec: TomlSpec,
    /// Depth and node budget limits.
    pub limits: TomlLimits,
}

const TOML_DRIVER_V10: TomlCstAdapter = TomlCstAdapter::new(TomlSpec::V1_0);
const TOML_DRIVER_V11: TomlCstAdapter = TomlCstAdapter::new(TomlSpec::V1_1);

/// Returns the default TOML 1.1 [`CstEditDriver`] for `ops::edit::EditSession`.
#[allow(dead_code)]
#[inline]
pub(crate) fn toml_driver() -> &'static dyn CstEditDriver {
    &TOML_DRIVER_V11
}

/// Returns a static [`CstEditDriver`] enforcing `spec` ([`TomlSpec::V1_0`] or [`TomlSpec::V1_1`]).
#[allow(dead_code)]
#[inline]
#[must_use]
pub(crate) fn toml_driver_with_spec(spec: TomlSpec) -> &'static dyn CstEditDriver {
    match spec {
        TomlSpec::V1_0 => &TOML_DRIVER_V10,
        TomlSpec::V1_1 => &TOML_DRIVER_V11,
    }
}

/// Parses a TOML document directly into a zero-copy [`crate::model::TreeTape`] enforcing `spec`.
pub fn parse_toml_tape_with_spec(
    src: &[u8],
    spec: TomlSpec,
) -> Result<crate::model::TreeTape<'_>, crate::model::cst::layout::EditError> {
    parse_toml_tape_with_options(
        src,
        &TomlParseOptions {
            spec,
            limits: TomlLimits::default(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cst::source::SourceBuf;

    #[test]
    fn toml_v10_rejects_v11_only_constructs_and_v11_accepts() {
        let v11_cases: &[&[u8]] = &[
            b"t = {\n  a = 1,\n}\n", // multiline inline table + trailing comma
            b"t = { a = 1, }\n",     // trailing comma in inline table
            b"tm = 12:30\n",         // datetime/time omitting seconds
            b"esc = \"\\e\"\n",      // \e escape
            b"hex = \"\\x41\"\n",    // \xHH escape
        ];
        for &src in v11_cases {
            assert!(
                validate_with_spec(src, TomlSpec::V1_0).is_err(),
                "V1_0 must reject {:?}",
                core::str::from_utf8(src)
            );
            assert!(
                parse_toml_tape_with_spec(src, TomlSpec::V1_0).is_err(),
                "tape V1_0 must reject {:?}",
                core::str::from_utf8(src)
            );
            assert!(
                toml_driver_with_spec(TomlSpec::V1_0)
                    .parse(SourceBuf::from_utf8(src.to_vec()).unwrap())
                    .is_err(),
                "driver V1_0 must reject {:?}",
                core::str::from_utf8(src)
            );
            assert!(
                validate_with_spec(src, TomlSpec::V1_1).is_ok(),
                "V1_1 must accept {:?}",
                core::str::from_utf8(src)
            );
            assert!(
                parse_toml_tape_with_spec(src, TomlSpec::V1_1).is_ok(),
                "tape V1_1 must accept {:?}",
                core::str::from_utf8(src)
            );
        }
    }
}
