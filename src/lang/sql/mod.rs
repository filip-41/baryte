//! Pure `no_std + alloc` analytical SQL compiler targeting the dialect-neutral
//! [`crate::ir::PlanArena`] + [`crate::ir::ExprArena`] IR (zero `engine`, `formats`, or `host`
//! dependencies).

#![forbid(unsafe_code)]

mod ast;
mod bind;
mod lex;
mod parse;

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::ir::{EvalDialect, PlanArena};
use crate::lang::{CompileErrorKind, DEFAULT_MAX_QUERY_DEPTH};
use crate::model::columnar::LogicalType;

/// Options controlling SQL parsing, resolution, and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlOptions {
    /// When `true`, unresolved column references evaluate to `NULL` instead of returning a
    /// strict missing-column error (corresponds to CLI `--null-missing-columns`).
    pub null_missing_columns: bool,
    /// When `true`, comparing or performing arithmetic between a statically known `Utf8` column/
    /// literal and a numeric column/literal raises a loud semantic type error advising explicit
    /// `CAST`.
    pub strict_string_number_cmp: bool,
    /// Maximum AST/subquery nesting depth.
    pub max_depth: usize,
    /// Target evaluation dialect attached to generated plan nodes (defaults to
    /// [`EvalDialect::Sql3vl`]).
    pub dialect: EvalDialect,
}

impl Default for SqlOptions {
    #[inline]
    fn default() -> Self {
        Self {
            null_missing_columns: false,
            strict_string_number_cmp: true,
            max_depth: DEFAULT_MAX_QUERY_DEPTH,
            dialect: EvalDialect::Sql3vl,
        }
    }
}

/// Column definition inside a [`TableSchema`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnDef {
    /// Column name.
    pub name: String,
    /// Logical columnar type.
    pub logical_type: LogicalType,
}

impl ColumnDef {
    /// Creates a new [`ColumnDef`].
    #[inline]
    #[must_use]
    pub fn new(name: impl Into<String>, logical_type: LogicalType) -> Self {
        Self {
            name: name.into(),
            logical_type,
        }
    }
}

/// Named table schema registered in a [`SqlCatalog`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TableSchema {
    /// Ordered column definitions.
    pub columns: Vec<ColumnDef>,
}

impl TableSchema {
    /// Creates a [`TableSchema`] from `(name, LogicalType)` pairs.
    #[must_use]
    pub fn from_pairs<I, S>(iter: I) -> Self
    where
        I: IntoIterator<Item = (S, LogicalType)>,
        S: Into<String>,
    {
        Self {
            columns: iter
                .into_iter()
                .map(|(n, ty)| ColumnDef::new(n, ty))
                .collect(),
        }
    }

    /// Returns column names in schema order.
    #[must_use]
    pub fn column_names(&self) -> Vec<String> {
        self.columns.iter().map(|c| c.name.clone()).collect()
    }

    /// Returns logical types in schema order.
    #[must_use]
    pub fn logical_types(&self) -> Vec<LogicalType> {
        self.columns
            .iter()
            .map(|c| c.logical_type.clone())
            .collect()
    }
}

/// Pure metadata catalog mapping relation names and the default primary input (`input` / `_` /
/// `$` / `self`) to their [`TableSchema`].
#[derive(Debug, Clone, Default)]
pub struct SqlCatalog {
    primary: Option<TableSchema>,
    tables: BTreeMap<String, TableSchema>,
    virtual_columns: Vec<ColumnDef>,
}

impl SqlCatalog {
    /// Creates an empty [`SqlCatalog`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            primary: None,
            tables: BTreeMap::new(),
            virtual_columns: Vec::new(),
        }
    }

    /// Registers the primary input relation (addressed as `input`, `_`, `$`, or `self`).
    pub fn with_primary(mut self, schema: TableSchema) -> Self {
        self.primary = Some(schema);
        self
    }

    /// Registers a named table or `--with` binding (matched case-insensitively).
    pub fn with_table(mut self, name: impl Into<String>, schema: TableSchema) -> Self {
        self.tables.insert(name.into().to_ascii_lowercase(), schema);
        self
    }

    /// Registers a named table in place.
    pub fn add_table(&mut self, name: impl Into<String>, schema: TableSchema) {
        self.tables.insert(name.into().to_ascii_lowercase(), schema);
    }

    /// Registers optional virtual columns (such as `_path`, `_sheet`, `_line`) exposed on scans.
    pub fn with_virtual_columns(mut self, cols: Vec<ColumnDef>) -> Self {
        self.virtual_columns = cols;
        self
    }

    /// Resolves a table name (or primary input placeholder) to its [`TableSchema`].
    #[must_use]
    pub fn resolve_table(&self, name: &str) -> Option<&TableSchema> {
        if is_primary_placeholder(name) {
            return self.primary.as_ref().or_else(|| self.tables.get("input"));
        }
        let lower = name.to_ascii_lowercase();
        self.tables.get(&lower)
    }

    /// Returns registered virtual columns (`_path`, `_sheet`, `_line`, ...).
    #[inline]
    #[must_use]
    pub fn virtual_columns(&self) -> &[ColumnDef] {
        &self.virtual_columns
    }
}

/// Returns `true` when `name` is one of the primary input placeholders (`_`, `$`, `input`, `self`).
#[inline]
#[must_use]
pub fn is_primary_placeholder(name: &str) -> bool {
    name == "_"
        || name == "$"
        || name.eq_ignore_ascii_case("input")
        || name.eq_ignore_ascii_case("self")
}

/// Detailed SQL compilation error carrying byte offset, category, and human-readable message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlError {
    /// Zero-based byte offset in the SQL source text.
    pub offset: usize,
    /// Classification (`Syntax`, `Semantic`, `Depth`).
    pub kind: CompileErrorKind,
    /// Human-readable diagnostic message.
    pub message: String,
}

impl SqlError {
    /// Constructs a new [`SqlError`].
    #[inline]
    #[must_use]
    pub fn new(offset: usize, kind: CompileErrorKind, message: impl Into<String>) -> Self {
        Self {
            offset,
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for SqlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SQL {:?} error at byte {}: {}",
            self.kind, self.offset, self.message
        )
    }
}

impl core::error::Error for SqlError {}

/// Output of compiling a SQL query string into the dialect-neutral [`PlanArena`].
#[derive(Debug, Clone)]
pub struct CompiledSql {
    /// Logical query plan DAG paired with its companion [`crate::ir::ExprArena`].
    pub plan: PlanArena,
    /// Ordered output column names.
    pub output_names: Vec<String>,
    /// Ordered output logical types.
    pub output_schema: Vec<LogicalType>,
    /// Distinct `$param` parameter names referenced by the query.
    pub param_names: Vec<String>,
}

/// Compiles `query` against `catalog` using default [`SqlOptions`].
pub fn compile_sql(query: &str, catalog: &SqlCatalog) -> Result<CompiledSql, SqlError> {
    compile_sql_with_options(query, catalog, &SqlOptions::default())
}

/// Compiles `query` against `catalog` using explicit `options`.
pub fn compile_sql_with_options(
    query: &str,
    catalog: &SqlCatalog,
    options: &SqlOptions,
) -> Result<CompiledSql, SqlError> {
    let tokens = lex::tokenize(query)?;
    let stmt = parse::parse_statement(&tokens, options.max_depth)?;
    bind::bind_statement(&stmt, catalog, options)
}
