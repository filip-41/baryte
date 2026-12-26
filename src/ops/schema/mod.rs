//! Unified multi-format Schema Engine IR and parsers (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Lowers JSON Schema (Draft-04, Draft-07, Draft 2019-09, Draft 2020-12), SQL DDL (`CREATE TABLE`
//! / `ALTER TABLE`), native `.sty` columnar metadata, and XSD 1.0 schemas into a single frozen
//! cache-aligned arena IR ([`SchemaDoc`]) with Tarjan SCC execution-tier classification and
//! cross-dialect regex normalization.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Multi-target type and schema code generator (Rust, TypeScript, Python, SQL DDL, JSON Schema 2020-12).
#[cfg(feature = "schema-tools")]
pub mod codegen;
/// Schema evolution impact analyzer and phased SQL migration planner.
#[cfg(all(feature = "schema-tools", feature = "cst"))]
pub mod impact;
/// Streaming MDL schema inferrer over JSON bytes, `TreeTape`, and columnar `VectorBatch`.
#[cfg(feature = "schema-tools")]
pub mod infer;
/// Frozen arena-indexed schema IR, Tarjan SCC tier classifier, peephole fusion, and regex normalizer.
pub mod ir;
// SQL DDL (`CREATE TABLE` / `ALTER TABLE`) and `.sty` columnar schema loaders.
pub(crate) mod parse_ddl;
// JSON Schema Draft-04, Draft-07, Draft 2019-09, and Draft 2020-12 loader.
pub(crate) mod parse_json;
// W3C XML Schema (XSD) 1.0 loader with Counting Glushkov automata and compile-time UPA checking.
#[cfg(feature = "fmt-xml")]
pub(crate) mod parse_xsd;
/// 0%-FP refutational bounded-DNF schema subsumption engine.
#[cfg(feature = "schema-tools")]
pub mod subsumption;
/// 3-tier schema validator (Tier 1 streaming JSON, Tier 2 `TreeTape`/XSD/`VectorBatch`, Tier 3 dynamic/annotations).
pub mod validate;
#[cfg(feature = "schema-tools")]
pub use codegen::{
    CodegenDecl, CodegenField, CodegenIr, CodegenOptions, CodegenTarget, CodegenType,
    CodegenVariant, PythonStyle, emit as codegen_emit, lower as codegen_lower,
};
#[cfg(all(feature = "schema-tools", feature = "cst"))]
pub use impact::{
    CompatMode, CompatVerdict, ImpactFinding, ImpactReport, MigrationPhase, MigrationPlan,
    analyze_impact, analyze_json_schema_impact, plan_migration,
};
#[cfg(all(feature = "schema-tools", feature = "__columnar"))]
pub use infer::infer_batches;
#[cfg(feature = "schema-tools")]
pub use infer::{
    DEFAULT_INFER_SEED, DEFAULT_MAX_ACTIVE_PATHS, DEFAULT_MAX_BYTES, InferOptions, PathStats,
    SchemaInferrer, infer_json, infer_json_two_pass, infer_ndjson_two_pass, infer_tape,
};
pub use ir::{
    ArrSpec, ArraySpec, BinSpec, BinaryEncoding, CondSpec, Constraint, CounterBound, CounterOp,
    CountingAutomaton, Decimal128, DepRequiredEntry, DepSchemaEntry, DynRefSpec, ExecTier,
    GlushkovMatch, GlushkovTransition, NodeKind, NodeMeta, NormalizedPattern, NumSpec, ObjSpec,
    ObjectSpec, PatternPropEntry, PropEntry, QNameId, RegexCapability, RegexDialect, ResourceScope,
    SchemaDoc, SchemaLiteral, SchemaNode, SchemaNodeId, SchemaType, StrSpec, StringFormat,
    SymbolId, SymbolPool, ValidationTier, WhiteSpaceMode, XsdAttrUse, XsdAttrUseKind,
    XsdComplexSpec, XsdContentModel, XsdElemSpec, XsdProcessContents, XsdSimpleSpec,
    XsdSimpleVariety, XsdWildcard, XsdWildcardNs, node_flags, normalize_pattern,
};
#[cfg(feature = "fmt-sty")]
pub use parse_ddl::from_logical_columns;
pub use parse_ddl::{
    parse_ddl_schema, parse_ddl_schema_with_options, parse_ddl_tables,
    parse_ddl_tables_with_options,
};
pub use parse_json::parse_json_schema;
#[cfg(feature = "fmt-xml")]
pub use parse_xsd::{XSD_NS, parse_xsd_schema};
#[cfg(feature = "schema-tools")]
pub use subsumption::{
    Counterexample, SubsumptionOptions, SubsumptionVerdict, UnknownReason, is_subschema,
};
#[cfg(feature = "fmt-xml")]
pub use validate::validate_xml_bytes;
pub use validate::{
    ValidateOptions, ValidateScratch, ValidationDetail, ValidationReport, ValidationStats,
    validate_json_bytes, validate_tape,
};
#[cfg(feature = "__columnar")]
pub use validate::{validate_batch, validate_batch_named};
/// Source schema language / specification dialect.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
#[repr(u8)]
pub enum SchemaDialect {
    /// JSON Schema Draft-04 (`http://json-schema.org/draft-04/schema#`).
    JsonDraft04 = 0,
    /// JSON Schema Draft-07 (`http://json-schema.org/draft-07/schema#`).
    JsonDraft07 = 1,
    /// JSON Schema Draft 2019-09 (`https://json-schema.org/draft/2019-09/schema`).
    JsonDraft201909 = 2,
    /// JSON Schema Draft 2020-12 (`https://json-schema.org/draft/2020-12/schema`).
    #[default]
    JsonDraft202012 = 3,
    /// W3C XML Schema (XSD) 1.0.
    Xsd10 = 4,
    /// SQL DDL (`CREATE TABLE` / `ALTER TABLE`).
    SqlDdl = 5,
    /// Native `.sty` (`STYF v1.0`) columnar schema metadata.
    StyMeta = 6,
}

impl SchemaDialect {
    /// Returns `true` for any JSON Schema draft dialect.
    #[inline]
    #[must_use]
    pub const fn is_json(self) -> bool {
        matches!(
            self,
            Self::JsonDraft04 | Self::JsonDraft07 | Self::JsonDraft201909 | Self::JsonDraft202012
        )
    }
    /// Canonical lowercase dialect identifier.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::JsonDraft04 => "json-draft-04",
            Self::JsonDraft07 => "json-draft-07",
            Self::JsonDraft201909 => "json-draft-2019-09",
            Self::JsonDraft202012 => "json-draft-2020-12",
            Self::Xsd10 => "xsd-1.0",
            Self::SqlDdl => "sql-ddl",
            Self::StyMeta => "sty",
        }
    }
    /// Identifies a JSON Schema draft from a `$schema` meta-schema URI.
    #[must_use]
    pub fn from_json_schema_uri(uri: &str) -> Option<Self> {
        let rest = uri
            .trim()
            .trim_end_matches('#')
            .strip_prefix("https://")
            .or_else(|| uri.trim().trim_end_matches('#').strip_prefix("http://"))?
            .strip_prefix("json-schema.org/")?;
        if rest.starts_with("draft-04/schema") {
            Some(Self::JsonDraft04)
        } else if rest.starts_with("draft-07/schema") {
            Some(Self::JsonDraft07)
        } else if rest.starts_with("draft/2019-09/schema") {
            Some(Self::JsonDraft201909)
        } else if rest.starts_with("draft/2020-12/schema") {
            Some(Self::JsonDraft202012)
        } else {
            None
        }
    }
}

impl fmt::Display for SchemaDialect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
/// Error returned while parsing, resolving, or compiling a schema document.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SchemaError {
    /// Lexical or syntactic error in the source schema text.
    Syntax {
        /// Dialect being parsed.
        dialect: SchemaDialect,
        /// Approximate byte offset in the source input.
        offset: usize,
        /// Human-readable error detail.
        message: String,
    },
    /// Structurally invalid schema keyword, facet, or type derivation.
    InvalidSchema {
        /// Schema path or declaration name where the error occurred.
        path: String,
        /// Human-readable error detail.
        message: String,
    },
    /// External or internal reference URI/QName could not be resolved.
    UnresolvedRef {
        /// Unresolved URI, pointer, anchor, or QName.
        uri: String,
    },
    /// Circular schema include/import/redefine cycle detected.
    CyclicInclude {
        /// URI or schema location forming the cycle.
        uri: String,
    },
    /// Pattern failed dialect regex normalization or compilation.
    InvalidRegex {
        /// Raw pattern text from the schema.
        pattern: String,
        /// Human-readable normalization or syntax error.
        message: String,
    },
    /// Schema uses a dialect feature explicitly unsupported by this engine (e.g. XSD 1.1 constructs).
    UnsupportedDialectFeature {
        /// Dialect being parsed.
        dialect: SchemaDialect,
        /// Short feature identifier (e.g. `"xs:assert"`, `"xs:alternative"`).
        feature: &'static str,
        /// Additional context.
        detail: String,
    },
    /// W3C XSD 1.0 Unique Particle Attribution (UPA) ambiguity violation in a content model.
    UpaViolation {
        /// Enclosing complex type or element name.
        element: String,
        /// Conflicting particle detail.
        detail: String,
    },
    /// Compile-time structural, recursion, counter, or state ceiling exceeded.
    LimitExceeded {
        /// Name of the exceeded ceiling.
        limit: &'static str,
    },
    /// Memory allocation failure while constructing the schema arena.
    OutOfMemory,
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax {
                dialect,
                offset,
                message,
            } => write!(f, "{dialect} syntax error at byte {offset}: {message}"),
            Self::InvalidSchema { path, message } => {
                write!(f, "invalid schema at `{path}`: {message}")
            }
            Self::UnresolvedRef { uri } => write!(f, "unresolved schema reference `{uri}`"),
            Self::CyclicInclude { uri } => write!(f, "cyclic schema include/import `{uri}`"),
            Self::InvalidRegex { pattern, message } => {
                write!(f, "invalid schema regex `{pattern}`: {message}")
            }
            Self::UnsupportedDialectFeature {
                dialect,
                feature,
                detail,
            } => {
                write!(f, "unsupported {dialect} feature `{feature}`: {detail}")
            }
            Self::UpaViolation { element, detail } => {
                write!(f, "XSD UPA violation in `{element}`: {detail}")
            }
            Self::LimitExceeded { limit } => write!(f, "schema limit exceeded: {limit}"),
            Self::OutOfMemory => f.write_str("schema engine out of memory"),
        }
    }
}

impl core::error::Error for SchemaError {}
/// Offline-by-default resolver for external schema URIs (`$ref`, `xs:include`, `xs:import`, `xs:redefine`).
pub trait SchemaResolver {
    /// Resolves `uri` to raw schema document bytes, or returns `None` if unavailable.
    fn resolve(&self, uri: &str) -> Option<Cow<'_, [u8]>>;
}
/// Resolver that rejects all external URI lookups (strict offline single-document mode).
#[derive(Debug, Clone, Copy, Default)]
pub struct EmptyResolver;

impl SchemaResolver for EmptyResolver {
    #[inline]
    fn resolve(&self, _uri: &str) -> Option<Cow<'_, [u8]>> {
        None
    }
}
/// Deterministic in-memory URI-to-bytes [`SchemaResolver`] backed by a [`BTreeMap`].
#[derive(Debug, Clone, Default)]
pub struct MapResolver {
    entries: BTreeMap<String, Vec<u8>>,
}

impl MapResolver {
    /// Creates an empty in-memory schema resolver.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }
    /// Registers `bytes` under canonical `uri`.
    pub fn insert(&mut self, uri: impl Into<String>, bytes: impl Into<Vec<u8>>) {
        self.entries.insert(uri.into(), bytes.into());
    }
    /// Returns the number of registered schema documents.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    /// Returns `true` if no schema documents are registered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl SchemaResolver for MapResolver {
    fn resolve(&self, uri: &str) -> Option<Cow<'_, [u8]>> {
        self.entries.get(uri).map(|v| Cow::Borrowed(v.as_slice()))
    }
}
/// Configuration options shared across schema frontend loaders.
#[derive(Debug, Clone)]
pub struct SchemaLoadOptions {
    /// Optional explicit dialect override (when `None`, JSON Schema auto-detects from `$schema`).
    pub dialect: Option<SchemaDialect>,
    /// Optional retrieval base URI used to resolve relative `$id`, `$ref`, or `schemaLocation` URIs.
    pub base_uri: Option<String>,
    /// Override whether JSON Schema `format` keywords act as assertions (`None` uses dialect default).
    pub assert_format: Option<bool>,
    /// Maximum nesting / include recursion depth (default `128`).
    pub max_depth: usize,
    /// Maximum arena node count permitted during loading (default `131_072`).
    pub max_nodes: usize,
}

impl Default for SchemaLoadOptions {
    #[inline]
    fn default() -> Self {
        Self {
            dialect: None,
            base_uri: None,
            assert_format: None,
            max_depth: 128,
            max_nodes: 131_072,
        }
    }
}
/// Parses and compiles a JSON Schema document (Draft-04, Draft-07, Draft 2019-09, or Draft 2020-12).
pub fn load_json_schema(
    src: &[u8],
    opts: &SchemaLoadOptions,
    resolver: &dyn SchemaResolver,
) -> Result<SchemaDoc, SchemaError> {
    parse_json::parse_json_schema(src, opts, resolver)
}
/// Parses and compiles a SQL DDL schema (`CREATE TABLE` with folded `ALTER TABLE` statements).
pub fn load_ddl_schema(sql: &str) -> Result<SchemaDoc, SchemaError> {
    parse_ddl::parse_ddl_schema(sql)
}
/// Converts native `.sty` file metadata into a compiled [`SchemaDoc`].
#[cfg(feature = "fmt-sty")]
pub fn from_sty_meta(meta: &crate::formats::sty::StyFileMeta) -> Result<SchemaDoc, SchemaError> {
    parse_ddl::from_sty_meta(meta)
}
/// Parses and compiles a W3C XSD 1.0 schema document.
#[cfg(feature = "fmt-xml")]
pub fn load_xsd_schema(
    src: &[u8],
    opts: &SchemaLoadOptions,
    resolver: &dyn SchemaResolver,
) -> Result<SchemaDoc, SchemaError> {
    parse_xsd::parse_xsd_schema(src, opts, resolver)
}
/// Parses and compiles a schema document using an explicit [`SchemaDialect`].
pub fn load_schema(
    src: &[u8],
    dialect: SchemaDialect,
    opts: &SchemaLoadOptions,
    resolver: &dyn SchemaResolver,
) -> Result<SchemaDoc, SchemaError> {
    match dialect {
        d if d.is_json() => {
            let mut merged = opts.clone();
            merged.dialect.get_or_insert(d);
            parse_json::parse_json_schema(src, &merged, resolver)
        }
        SchemaDialect::SqlDdl => {
            let text = core::str::from_utf8(src).map_err(|_| SchemaError::Syntax {
                dialect: SchemaDialect::SqlDdl,
                offset: 0,
                message: String::from("SQL DDL input is not valid UTF-8"),
            })?;
            parse_ddl::parse_ddl_schema(text)
        }
        #[cfg(feature = "fmt-xml")]
        SchemaDialect::Xsd10 => parse_xsd::parse_xsd_schema(src, opts, resolver),
        #[cfg(not(feature = "fmt-xml"))]
        SchemaDialect::Xsd10 => Err(SchemaError::UnsupportedDialectFeature {
            dialect: SchemaDialect::Xsd10,
            feature: "fmt-xml",
            detail: String::from("enable crate feature `fmt-xml` to load XSD 1.0 schemas"),
        }),
        _ => Err(SchemaError::UnsupportedDialectFeature {
            dialect,
            feature: "from_sty_meta",
            detail: String::from("use `from_sty_meta(&StyFileMeta)` for `.sty` schemas"),
        }),
    }
}
