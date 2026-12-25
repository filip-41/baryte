//! Capability-driven unified query router and executor (`ops::query`).
//!
//! Compiles SQL via [`crate::lang::sql`], optimizes plans via the 4-stage multi-dialect optimizer
//! [`crate::engine::opt`], and executes over any [`TableSource`] (in-memory `VectorBatch`es,
//! CSV, Parquet, NDJSON, or [`crate::model::TreeTape`]) without branching on format identity or
//! query language.

#![forbid(unsafe_code)]

mod exec;
mod jq_wire;
pub mod stream;

pub use crate::lang::is_format_tag;
pub use jq_wire::{JqQueryResult, RegistryEmbedHook, validate_embed_tag};
pub use stream::{FusedFromStream, JsonStreamConfig, StreamEvent, StreamPathStep};
#[cfg(feature = "fmt-json")]
pub use stream::{fromstream_json_truncated, stream_json_zero_dom};

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

#[cfg(any(feature = "fmt-csv", feature = "fmt-parquet", feature = "fmt-json"))]
use crate::engine::PipelineGraph;
use crate::engine::opt::{OptimizedPlan, OptimizerConfig, format_plan_tree, optimize_plan};
use crate::engine::stdlib::scalars_to_column;
use crate::engine::{EngineConfig, EngineError, QueryProfile};
use crate::host::{CancelToken, Clock, Executor, InlineExecutor, NeverCancel, NoopClock};
use crate::ir::PlanArena;
use crate::lang::sql::{
    ColumnDef, CompiledSql, SqlCatalog, SqlError, SqlOptions, TableSchema, compile_sql_with_options,
};
use crate::model::columnar::{
    LogicalType, OwnedBatch, ScalarValue, ScanPredicate, VectorBatch, eval_column_predicate,
};
use crate::model::{Node, NodeKind, TreeTape};

/// Unified error returned by [`QueryEngine`] compilation or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum QueryError {
    /// SQL lexical, syntax, or semantic compilation error.
    Sql(SqlError),
    /// Vectorized planning or execution error.
    Engine(EngineError),
    /// Embedded language provider was missing or returned an error.
    Embed(String),
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sql(e) => fmt::Display::fmt(e, f),
            Self::Engine(e) => fmt::Display::fmt(e, f),
            Self::Embed(m) => write!(f, "embed error: {m}"),
        }
    }
}

impl core::error::Error for QueryError {}

impl From<SqlError> for QueryError {
    #[inline]
    fn from(e: SqlError) -> Self {
        Self::Sql(e)
    }
}

impl From<EngineError> for QueryError {
    #[inline]
    fn from(e: EngineError) -> Self {
        Self::Engine(e)
    }
}

/// Format-agnostic capability trait backing any queryable relation (in-memory batches, CSV,
/// Parquet, NDJSON, or `TreeTape`) without branching on format identity.
pub trait TableSource: Send + Sync {
    /// Returns the column names and logical types exposed by this source.
    fn table_schema(&self) -> TableSchema;

    /// Optional row count hint used by cost-based join ordering and dynamic-filter selection.
    fn row_count_hint(&self) -> Option<usize> {
        None
    }

    /// Scans this source with optional zero-based column `projection` and pushed `predicates`.
    fn scan(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, EngineError>;
}

pub(super) fn make_batch(
    columns: Vec<crate::model::columnar::ColumnVector<'static>>,
    raw_len: usize,
) -> OwnedBatch {
    OwnedBatch {
        columns,
        sel: None,
        raw_len,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

pub(super) fn rows_to_batch(
    schema: &[LogicalType],
    rows: &[Vec<ScalarValue>],
) -> Result<Vec<OwnedBatch>, EngineError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let mut columns = Vec::with_capacity(schema.len());
    for (c, ty) in schema.iter().enumerate() {
        let vals: Vec<ScalarValue> = rows
            .iter()
            .map(|r| r.get(c).cloned().unwrap_or(ScalarValue::Null))
            .collect();
        columns.push(scalars_to_column(ty.clone(), &vals)?);
    }
    Ok(vec![make_batch(columns, rows.len())])
}

fn filter_batch_predicates(
    b: &mut OwnedBatch,
    predicates: &[ScanPredicate],
    col_map: Option<&[usize]>,
    sel: &mut Vec<u32>,
) {
    for pred in predicates {
        let idx = match col_map {
            Some(proj) => proj.get(pred.col).copied(),
            None => Some(pred.col),
        };
        if let Some(i) = idx
            && let Some(col) = b.columns.get(i)
        {
            eval_column_predicate(col, &pred.op, b.sel.as_deref(), b.raw_len, sel);
            b.apply_selection(sel.clone());
            if b.is_empty() {
                break;
            }
        }
    }
}

/// In-memory [`TableSource`] backed by named [`OwnedBatch`]es.
#[derive(Debug, Clone)]
pub struct BatchTableSource {
    schema: TableSchema,
    batches: Vec<OwnedBatch>,
}

impl BatchTableSource {
    /// Creates an in-memory [`BatchTableSource`] from `schema` and `batches`.
    #[must_use]
    pub fn new(schema: TableSchema, batches: Vec<OwnedBatch>) -> Self {
        Self { schema, batches }
    }

    /// Builds a [`BatchTableSource`] directly from column definitions and row-major `ScalarValue`s.
    pub fn from_rows(schema: TableSchema, rows: &[Vec<ScalarValue>]) -> Result<Self, EngineError> {
        let tys: Vec<LogicalType> = schema
            .columns
            .iter()
            .map(|c| c.logical_type.clone())
            .collect();
        Ok(Self {
            batches: rows_to_batch(&tys, rows)?,
            schema,
        })
    }

    /// Builds a [`BatchTableSource`] by inferring a unified column schema across an iterator of
    /// object field lists (`(key, value)` pairs per row).
    pub(super) fn from_object_entries<I, F>(objects: I) -> Result<Self, EngineError>
    where
        I: IntoIterator<Item = F>,
        F: IntoIterator<Item = (String, ScalarValue)>,
    {
        let (mut col_names, mut col_types): (Vec<String>, Vec<LogicalType>) =
            (Vec::new(), Vec::new());
        let mut rows: Vec<Vec<ScalarValue>> = Vec::new();
        for fields in objects {
            let mut row = vec![ScalarValue::Null; col_names.len()];
            for (key, val) in fields {
                let vty = crate::engine::stdlib::scalar_type_of(&val);
                let cpos = if let Some(p) = col_names.iter().position(|n| n == &key) {
                    if col_types[p] == LogicalType::Null {
                        col_types[p] = vty;
                    } else if vty != LogicalType::Null && col_types[p] != vty {
                        col_types[p] = LogicalType::Variant;
                    }
                    p
                } else {
                    let p = col_names.len();
                    col_names.push(key);
                    col_types.push(vty);
                    for prev in &mut rows {
                        prev.push(ScalarValue::Null);
                    }
                    row.push(ScalarValue::Null);
                    p
                };
                row[cpos] = val;
            }
            rows.push(row);
        }
        let schema = TableSchema {
            columns: col_names
                .into_iter()
                .zip(col_types)
                .map(|(n, ty)| ColumnDef::new(n, ty))
                .collect(),
        };
        Self::from_rows(schema, &rows)
    }

    /// Tabularizes a [`TreeTape`] (root array of objects or single object) into a
    /// [`BatchTableSource`] without inspecting source format identity.
    pub fn from_tree_tape(tape: &TreeTape<'_>) -> Result<Self, EngineError> {
        let nodes = tape.nodes();
        if nodes.is_empty() {
            return Ok(Self::new(TableSchema::default(), Vec::new()));
        }
        let mut obj_roots = Vec::new();
        match nodes[0].kind() {
            Some(NodeKind::Array) => {
                let end = nodes[0].n() as usize;
                let mut idx = 1usize;
                while idx < end && idx < nodes.len() {
                    if nodes[idx].kind() == Some(NodeKind::Object) {
                        obj_roots.push(idx);
                    }
                    idx = tape_next_sibling(nodes, idx);
                }
            }
            Some(NodeKind::Object) => obj_roots.push(0),
            _ => {
                return Self::from_rows(
                    TableSchema::from_pairs([("value", LogicalType::Variant)]),
                    &[vec![tape_node_to_scalar(tape, 0)]],
                );
            }
        }
        let mut key_buf = Vec::new();
        let objects: Vec<Vec<(String, ScalarValue)>> = obj_roots
            .iter()
            .map(|&obj_idx| {
                let mut fields = Vec::new();
                let end = obj_idx + nodes[obj_idx].n() as usize;
                let mut kidx = obj_idx + 1;
                while kidx < end && kidx < nodes.len() {
                    let key = decode_tape_str(tape, nodes[kidx], &mut key_buf);
                    let vidx = tape_next_sibling(nodes, kidx);
                    if vidx >= end || vidx >= nodes.len() {
                        break;
                    }
                    fields.push((key, tape_node_to_scalar(tape, vidx)));
                    kidx = tape_next_sibling(nodes, vidx);
                }
                fields
            })
            .collect();
        Self::from_object_entries(objects)
    }
}

fn decode_tape_str(tape: &TreeTape<'_>, node: Node, buf: &mut Vec<u8>) -> String {
    if matches!(tape.decode_string(node, buf), Some(Ok(()))) {
        String::from_utf8_lossy(buf).into_owned()
    } else {
        tape.raw_bytes(node)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default()
    }
}

fn tape_next_sibling(nodes: &[Node], idx: usize) -> usize {
    match nodes[idx].kind() {
        Some(NodeKind::Object | NodeKind::Array | NodeKind::Element) => {
            idx + (nodes[idx].n() as usize).max(1)
        }
        _ => idx + 1,
    }
}

fn tape_node_to_scalar(tape: &TreeTape<'_>, idx: usize) -> ScalarValue {
    let nodes = tape.nodes();
    let n = nodes[idx];
    let mut buf = Vec::new();
    match n.kind() {
        Some(NodeKind::Null) => ScalarValue::Null,
        Some(NodeKind::False) => ScalarValue::Bool(false),
        Some(NodeKind::True) => ScalarValue::Bool(true),
        Some(NodeKind::Int) => ScalarValue::Int64(n.lo() as i64),
        Some(NodeKind::Uint) => ScalarValue::UInt64(n.lo()),
        Some(NodeKind::Float) => ScalarValue::Float64(f64::from_bits(n.lo())),
        Some(NodeKind::Number) => tape
            .raw_bytes(n)
            .and_then(|b| core::str::from_utf8(b).ok())
            .and_then(|s| {
                s.parse::<i64>()
                    .ok()
                    .map(ScalarValue::Int64)
                    .or_else(|| s.parse::<f64>().ok().map(ScalarValue::Float64))
            })
            .unwrap_or(ScalarValue::Null),
        Some(NodeKind::String) => ScalarValue::Utf8(decode_tape_str(tape, n, &mut buf)),
        Some(NodeKind::Array) => {
            let (end, mut items, mut ci) = (idx + n.n() as usize, Vec::new(), idx + 1);
            while ci < end && ci < nodes.len() {
                items.push(tape_node_to_scalar(tape, ci));
                ci = tape_next_sibling(nodes, ci);
            }
            ScalarValue::List(items)
        }
        Some(NodeKind::Object) => {
            let (end, mut fields, mut ki) = (idx + n.n() as usize, Vec::new(), idx + 1);
            while ki < end && ki < nodes.len() {
                let k = decode_tape_str(tape, nodes[ki], &mut buf).into_boxed_str();
                let vi = tape_next_sibling(nodes, ki);
                if vi >= end || vi >= nodes.len() {
                    break;
                }
                fields.push((k, tape_node_to_scalar(tape, vi)));
                ki = tape_next_sibling(nodes, vi);
            }
            ScalarValue::Struct(fields)
        }
        Some(NodeKind::Text) => ScalarValue::Utf8(
            tape.raw_bytes(n)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default(),
        ),
        Some(NodeKind::Element) => {
            let end = (idx + n.n() as usize).min(nodes.len());
            let mut text = String::new();
            for &child in &nodes[idx + 1..end] {
                if child.kind() == Some(NodeKind::Text)
                    && let Some(b) = tape.raw_bytes(child)
                {
                    text.push_str(&String::from_utf8_lossy(b));
                }
            }
            ScalarValue::Utf8(text)
        }
        _ => ScalarValue::Null,
    }
}

impl TableSource for BatchTableSource {
    fn table_schema(&self) -> TableSchema {
        self.schema.clone()
    }
    fn row_count_hint(&self) -> Option<usize> {
        Some(self.batches.iter().map(VectorBatch::len).sum())
    }
    fn scan(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        _exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let (mut out, mut sel) = (Vec::with_capacity(self.batches.len()), Vec::new());
        for batch in &self.batches {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            let mut b = batch.clone();
            filter_batch_predicates(&mut b, predicates, projection, &mut sel);
            if b.is_empty() {
                continue;
            }
            if let Some(proj) = projection {
                let mut cols = Vec::with_capacity(proj.len());
                for &idx in proj {
                    let mut c = b
                        .columns
                        .get(idx)
                        .ok_or(EngineError::ColumnOutOfBounds {
                            index: idx,
                            num_columns: b.columns.len(),
                        })?
                        .clone();
                    if let Some(s) = &b.sel {
                        c.compact_by_sel(s);
                    }
                    cols.push(c);
                }
                b = make_batch(cols, b.len());
            } else if b.sel.is_some() {
                b.compact();
            }
            out.push(b);
        }
        Ok(out)
    }
}

/// CSV [`TableSource`] backed by owned CSV bytes, executing parallel projection & filter pushdown
/// through [`crate::engine::CsvMorselSource`] and [`PipelineGraph`].
#[cfg(feature = "fmt-csv")]
pub struct CsvTableSource {
    bytes: Vec<u8>,
    csv_schema: crate::formats::csv::CsvSchema,
    table_schema: TableSchema,
    opts: crate::formats::csv::CsvOptions,
}

#[cfg(feature = "fmt-csv")]
impl CsvTableSource {
    /// Sniffs `bytes` and constructs a [`CsvTableSource`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, EngineError> {
        let opts = crate::formats::csv::CsvOptions::default();
        let csv_schema = crate::formats::csv::sniff_csv(&bytes, &opts)?;
        let table_schema = TableSchema {
            columns: csv_schema
                .columns
                .iter()
                .map(|c| ColumnDef::new(c.name.clone(), c.logical_type.clone()))
                .collect(),
        };
        Ok(Self {
            bytes,
            csv_schema,
            table_schema,
            opts,
        })
    }
}

#[cfg(feature = "fmt-csv")]
impl TableSource for CsvTableSource {
    fn table_schema(&self) -> TableSchema {
        self.table_schema.clone()
    }
    fn scan(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let src = crate::formats::csv::CsvSource::new(
            &self.bytes,
            self.csv_schema.clone(),
            self.opts.clone(),
            projection,
            predicates.to_vec(),
            exec,
            cancel,
        )?;
        Ok(PipelineGraph::new()
            .execute(
                &crate::engine::CsvMorselSource::new(src),
                exec,
                cancel,
                &NoopClock,
            )?
            .0)
    }
}

/// Parquet [`TableSource`] backed by a [`crate::host::ReadAt`] reader, pushing column projection
/// and RowGroup/Page-Index predicates natively into [`crate::engine::ParquetMorselSource`].
#[cfg(feature = "fmt-parquet")]
pub struct ParquetTableSource {
    reader: Arc<dyn crate::host::ReadAt>,
    table_schema: TableSchema,
    row_count: usize,
}

#[cfg(feature = "fmt-parquet")]
impl ParquetTableSource {
    /// Opens a Parquet reader by inspecting its footer once and building a [`ParquetTableSource`].
    pub fn from_read_at(reader: Arc<dyn crate::host::ReadAt>) -> Result<Self, EngineError> {
        let probe = crate::formats::parquet::ParquetSource::new(
            Arc::clone(&reader),
            None,
            Vec::new(),
            None,
        )?;
        let table_schema = TableSchema {
            columns: probe
                .file_schema()
                .iter()
                .zip(probe.logical_schema())
                .map(|(m, ty)| ColumnDef::new(m.name.clone(), ty))
                .collect(),
        };
        Ok(Self {
            reader,
            table_schema,
            row_count: probe.num_rows() as usize,
        })
    }
}

#[cfg(feature = "fmt-parquet")]
impl TableSource for ParquetTableSource {
    fn table_schema(&self) -> TableSchema {
        self.table_schema.clone()
    }
    fn row_count_hint(&self) -> Option<usize> {
        Some(self.row_count)
    }
    fn scan(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let src = crate::formats::parquet::ParquetSource::new(
            Arc::clone(&self.reader),
            projection,
            predicates.to_vec(),
            None,
        )?;
        Ok(PipelineGraph::new()
            .execute(
                &crate::engine::ParquetMorselSource::new(src),
                exec,
                cancel,
                &NoopClock,
            )?
            .0)
    }
}

/// NDJSON [`TableSource`] backed by owned NDJSON bytes, executing through
/// [`crate::engine::NdjsonMorselSource`].
#[cfg(feature = "fmt-json")]
pub struct NdjsonTableSource {
    bytes: Vec<u8>,
    table_schema: TableSchema,
}

#[cfg(feature = "fmt-json")]
impl NdjsonTableSource {
    /// Constructs an [`NdjsonTableSource`] with an explicit [`TableSchema`].
    #[must_use]
    pub fn new(bytes: Vec<u8>, table_schema: TableSchema) -> Self {
        Self {
            bytes,
            table_schema,
        }
    }

    /// Infers a [`TableSchema`] from the first valid JSON object line in `bytes`.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, EngineError> {
        let first = bytes
            .split(|&b| b == b'\n')
            .find(|l| !l.iter().all(u8::is_ascii_whitespace))
            .unwrap_or(&[]);
        if first.is_empty() {
            return Ok(Self::new(bytes, TableSchema::default()));
        }
        let tape = crate::formats::json::build(first)
            .map_err(|e| EngineError::Source(crate::model::SourceError::from(e)))?;
        let sample = BatchTableSource::from_tree_tape(&tape)?;
        Ok(Self::new(bytes, sample.table_schema()))
    }
}

#[cfg(feature = "fmt-json")]
impl TableSource for NdjsonTableSource {
    fn table_schema(&self) -> TableSchema {
        self.table_schema.clone()
    }
    fn scan(
        &self,
        projection: Option<&[usize]>,
        predicates: &[ScanPredicate],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        use crate::model::columnar::{ColSpec, Duplicates, NumericDriftMode, ProjectionPlan};
        let cols: Vec<usize> = projection.map_or_else(
            || (0..self.table_schema.columns.len()).collect(),
            |p| p.to_vec(),
        );
        let owned_paths: Vec<[&str; 1]> = cols
            .iter()
            .map(|&c| [self.table_schema.columns[c].name.as_str()])
            .collect();
        let pairs: Vec<(&[&str], ColSpec)> = owned_paths
            .iter()
            .zip(&cols)
            .map(|(p, &c)| {
                let s = match self.table_schema.columns[c].logical_type {
                    LogicalType::Bool => ColSpec::Bool,
                    LogicalType::Int32 | LogicalType::Int64 => ColSpec::Int64,
                    LogicalType::Float64 => ColSpec::Float64,
                    LogicalType::Utf8 => ColSpec::Utf8,
                    _ => ColSpec::Dynamic,
                };
                (p.as_slice(), s)
            })
            .collect();
        let plan = ProjectionPlan::compile(&pairs, Duplicates::Last, NumericDriftMode::Sql3vl)
            .map_err(|_| EngineError::InvalidPlan("failed to compile NDJSON projection plan"))?;
        let src = crate::formats::json::NdjsonSource::new(
            &self.bytes,
            plan,
            crate::formats::json::NdjsonScanOptions::default(),
        )?;
        let (mut batches, _) = PipelineGraph::new().execute(
            &crate::engine::NdjsonMorselSource::new(src),
            exec,
            cancel,
            &NoopClock,
        )?;
        if !predicates.is_empty() {
            let mut sel = Vec::new();
            for b in &mut batches {
                filter_batch_predicates(b, predicates, None, &mut sel);
                if b.sel.is_some() {
                    b.compact();
                }
            }
            batches.retain(|b| !b.is_empty());
        }
        Ok(batches)
    }
}

/// Extension hook allowing cross-language `~lang{...}` embeds (`jsonpath`, `xpath`, `css`,
/// `jq`, `sq`, `peg`) to register cleanly without coupling `ops::query` to any specific language.
pub trait EmbedProvider: Send + Sync {
    /// Evaluates an embedded `body` query against optional `input` batches, returning output rows.
    fn eval_embed(
        &self,
        lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError>;
}

/// Registry mapping embedded language names (`"jsonpath"`, `"xpath"`, `"css"`, ...) to their
/// [`EmbedProvider`].
#[derive(Clone, Default)]
pub struct EmbedRegistry {
    providers: BTreeMap<String, Arc<dyn EmbedProvider>>,
    custom_langs: BTreeSet<String>,
}

impl fmt::Debug for EmbedRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbedRegistry")
            .field("langs", &self.providers.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl EmbedRegistry {
    /// Creates an empty [`EmbedRegistry`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            providers: BTreeMap::new(),
            custom_langs: BTreeSet::new(),
        }
    }

    /// Creates a registry pre-populated with all built-in enabled language providers (`jsonpath`,
    /// `xpath`, `css`, `sql`, `jq`, `peg` according to enabled crate features).
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        reg.register_builtin("sql", Arc::new(jq_wire::SqlEmbedProvider));
        #[cfg(feature = "lang-jq")]
        reg.register_builtin("jq", Arc::new(jq_wire::JqEmbedProvider));
        #[cfg(all(feature = "engine-peg", feature = "lang-peg"))]
        reg.register_builtin("peg", Arc::new(jq_wire::PegEmbedProvider));
        #[cfg(all(feature = "engine-nav", feature = "lang-nav", feature = "fmt-json"))]
        {
            let nav: Arc<dyn EmbedProvider> = Arc::new(NavEmbedProvider);
            reg.register_builtin("jsonpath", Arc::clone(&nav));
            reg.register_builtin("xpath", Arc::clone(&nav));
            reg.register_builtin("css", nav);
        }
        reg
    }

    fn register_builtin(&mut self, lang: &str, provider: Arc<dyn EmbedProvider>) {
        self.providers.insert(lang.to_ascii_lowercase(), provider);
    }

    /// Registers `provider` under case-insensitive language key `lang`.
    pub fn register(&mut self, lang: &str, provider: Arc<dyn EmbedProvider>) {
        let key = lang.to_ascii_lowercase();
        self.custom_langs.insert(key.clone());
        self.providers.insert(key, provider);
    }

    /// Returns `true` when `lang` was explicitly overridden via [`Self::register`].
    pub(super) fn is_custom(&self, lang: &str) -> bool {
        self.custom_langs.contains(&lang.to_ascii_lowercase())
    }

    /// Resolves a registered provider by case-insensitive language name.
    #[must_use]
    pub fn get(&self, lang: &str) -> Option<&Arc<dyn EmbedProvider>> {
        self.providers.get(&lang.to_ascii_lowercase())
    }
}

#[cfg(all(feature = "engine-nav", feature = "lang-nav", feature = "fmt-json"))]
struct NavEmbedProvider;

#[cfg(all(feature = "engine-nav", feature = "lang-nav", feature = "fmt-json"))]
impl EmbedProvider for NavEmbedProvider {
    fn eval_embed(
        &self,
        lang: &str,
        body: &str,
        input: &[OwnedBatch],
    ) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
        let lang_lc = lang.to_ascii_lowercase();
        let is_markup = matches!(lang_lc.as_str(), "xpath" | "css");
        let plan = match lang_lc.as_str() {
            "jsonpath" => crate::lang::jsonpath::compile(body),
            "xpath" => crate::lang::xpath::compile(body),
            "css" => crate::lang::css::compile(body),
            other => {
                return Err(QueryError::Embed(alloc::format!(
                    "unsupported embed '{other}'"
                )));
            }
        }
        .map_err(|e| QueryError::Embed(alloc::format!("{e}")))?;
        let (mut results, opts) = (Vec::new(), crate::engine::nav::NavOptions::default());
        let eval_tape =
            |tape: &TreeTape<'_>, out: &mut Vec<ScalarValue>| -> Result<(), QueryError> {
                let res = crate::engine::nav::eval_plan(tape, &plan, &opts)
                    .map_err(|e| QueryError::Embed(alloc::format!("{e:?}")))?;
                match res.value {
                    crate::engine::nav::NavValue::NodeSet(ns) => {
                        for h in ns {
                            if (h as usize) < tape.nodes().len() {
                                out.push(tape_node_to_scalar(tape, h as usize));
                            }
                        }
                    }
                    crate::engine::nav::NavValue::Boolean(b) => out.push(ScalarValue::Bool(b)),
                    crate::engine::nav::NavValue::Number(n) => out.push(ScalarValue::Float64(n)),
                    crate::engine::nav::NavValue::String(s) => out.push(ScalarValue::Utf8(s)),
                }
                Ok(())
            };
        let eval_doc = |bytes: &[u8], out: &mut Vec<ScalarValue>| -> Result<(), QueryError> {
            #[cfg(feature = "fmt-xml")]
            if is_markup
                && let Ok(src) = crate::model::cst::source::SourceBuf::from_utf8(bytes.to_vec())
                && let Ok(tree) = crate::formats::xml::cst::parse_xml_cst(src)
                && let Ok((tape, _, _)) = crate::formats::xml::cst::project_xml_tape(&tree)
            {
                return eval_tape(&tape, out);
            }
            let _ = is_markup;
            let Ok(tape) = crate::formats::json::build(bytes) else {
                return Ok(());
            };
            eval_tape(&tape, out)
        };
        if input.is_empty() {
            eval_doc(if is_markup { b"<root/>" } else { b"{}" }, &mut results)?;
        } else {
            for b in input {
                if b.columns.is_empty() {
                    continue;
                }
                for row in 0..b.len() {
                    let phys = b.sel.as_ref().map_or(row, |s| s[row] as usize);
                    if let ScalarValue::Utf8(s) = b.columns[0].slice_row_typed_scalar(phys) {
                        eval_doc(s.as_bytes(), &mut results)?;
                    }
                }
            }
        }
        let out = if results.is_empty() {
            Vec::new()
        } else {
            vec![make_batch(
                vec![scalars_to_column(LogicalType::Variant, &results)?],
                results.len(),
            )]
        };
        Ok((vec![String::from("value")], out))
    }
}

/// Configuration for [`QueryEngine`] compilation, optimization, and execution.
#[derive(Debug, Clone, Default)]
pub struct QueryOptions {
    /// SQL frontend options (`null_missing_columns`, `strict_string_number_cmp`, `max_depth`).
    pub sql: SqlOptions,
    /// 4-stage optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Vectorized execution engine configuration (memory limit, spill I/O, hash seed).
    pub engine: EngineConfig,
}

/// Compiled and 4-stage optimized query plan ready for execution or `--explain` rendering.
#[derive(Debug, Clone)]
pub struct QueryPlan {
    /// Unoptimized logical plan produced by the frontend.
    pub logical_plan: PlanArena,
    /// Optimized physical plan + Stage 4 tier assignment.
    pub optimized: OptimizedPlan,
    /// Output column names.
    pub output_names: Vec<String>,
    /// Output logical schema.
    pub output_schema: Vec<LogicalType>,
    /// Referenced `$param` parameter names.
    pub param_names: Vec<String>,
}

impl QueryPlan {
    /// Formats a clean `--explain` representation showing both logical and optimized plans.
    #[must_use]
    pub fn format_explain(&self) -> String {
        alloc::format!(
            "== Logical Plan ==\n{}\n== Optimized Physical Plan ==\n{}",
            format_plan_tree(&self.logical_plan),
            format_plan_tree(&self.optimized.plan)
        )
    }
}

/// Materialized output of executing a [`QueryPlan`].
#[derive(Debug, Clone)]
pub struct QueryResult {
    /// Output column names.
    pub column_names: Vec<String>,
    /// Output logical column types.
    pub schema: Vec<LogicalType>,
    /// Emitted columnar batches.
    pub batches: Vec<OwnedBatch>,
    /// Per-operator execution profile for `--explain-analyze`.
    pub profile: QueryProfile,
}

impl QueryResult {
    /// Returns the total number of output rows across all batches.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.batches.iter().map(VectorBatch::len).sum()
    }

    /// Extracts all output rows as owned `Vec<Vec<ScalarValue>>`.
    #[must_use]
    pub fn rows(&self) -> Vec<Vec<ScalarValue>> {
        exec::batches_to_rows(&self.batches)
    }

    /// Formats a clean `--explain-analyze` report combining the optimized plan and `QueryProfile`.
    #[must_use]
    pub fn format_explain_analyze(&self, plan: &QueryPlan) -> String {
        alloc::format!(
            "== Optimized Physical Plan ==\n{}\n== Execution Profile ==\n{}",
            format_plan_tree(&plan.optimized.plan),
            self.profile.format_explain_analyze()
        )
    }
}

/// Capability-driven unified query engine binding named [`TableSource`]s, scalar `$param` values,
/// and [`EmbedRegistry`] providers.
pub struct QueryEngine {
    primary: Option<Arc<dyn TableSource>>,
    tables: BTreeMap<String, Arc<dyn TableSource>>,
    params: BTreeMap<String, ScalarValue>,
    embeds: EmbedRegistry,
    options: QueryOptions,
}

impl Default for QueryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryEngine {
    /// Creates a new [`QueryEngine`] with built-in embed providers and default [`QueryOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            primary: None,
            tables: BTreeMap::new(),
            params: BTreeMap::new(),
            embeds: EmbedRegistry::with_builtins(),
            options: QueryOptions::default(),
        }
    }

    /// Sets [`QueryOptions`].
    #[must_use]
    pub fn with_options(mut self, options: QueryOptions) -> Self {
        self.options = options;
        self
    }

    /// Registers the primary input source (addressed via `input`, `_`, `$`, or `self`).
    #[must_use]
    pub fn with_primary(mut self, source: Arc<dyn TableSource>) -> Self {
        self.primary = Some(source);
        self
    }

    /// Registers a named relation / `--with` binding (case-insensitive).
    #[must_use]
    pub fn with_table(mut self, name: &str, source: Arc<dyn TableSource>) -> Self {
        self.tables.insert(name.to_ascii_lowercase(), source);
        self
    }

    /// Registers a scalar `$param` binding.
    #[must_use]
    pub fn with_param(mut self, name: &str, value: ScalarValue) -> Self {
        self.params.insert(String::from(name), value);
        self
    }

    /// Registers a custom [`EmbedProvider`] for `~lang{...}`.
    #[must_use]
    pub fn with_embed_provider(mut self, lang: &str, provider: Arc<dyn EmbedProvider>) -> Self {
        self.embeds.register(lang, provider);
        self
    }

    fn build_catalog_and_opt_cfg(&self) -> (SqlCatalog, OptimizerConfig) {
        let (mut cat, mut opt) = (SqlCatalog::new(), self.options.optimizer.clone());
        if let Some(p) = &self.primary {
            cat = cat.with_primary(p.table_schema());
            if let Some(rc) = p.row_count_hint() {
                opt.source_row_estimates.insert(String::from("input"), rc);
            }
        }
        for (name, src) in &self.tables {
            cat.add_table(name.clone(), src.table_schema());
            if let Some(rc) = src.row_count_hint() {
                opt.source_row_estimates.insert(name.clone(), rc);
            }
        }
        (cat, opt)
    }

    /// Compiles and optimizes a SQL query string into a [`QueryPlan`].
    pub fn compile_sql(&self, sql: &str) -> Result<QueryPlan, QueryError> {
        let (catalog, opt_cfg) = self.build_catalog_and_opt_cfg();
        let CompiledSql {
            plan: logical_plan,
            output_names,
            output_schema,
            param_names,
        } = compile_sql_with_options(sql, &catalog, &self.options.sql)?;
        let optimized = optimize_plan(logical_plan.clone(), &opt_cfg)?;
        Ok(QueryPlan {
            logical_plan,
            optimized,
            output_names,
            output_schema,
            param_names,
        })
    }

    /// Executes a compiled [`QueryPlan`] using explicit [`Executor`], [`CancelToken`], and [`Clock`].
    pub fn execute(
        &self,
        plan: &QueryPlan,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<QueryResult, QueryError> {
        exec::execute_plan(self, plan, exec, cancel, clock)
    }

    /// Convenience helper compiling and executing a SQL query string in one call.
    pub fn query_sql(
        &self,
        sql: &str,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<QueryResult, QueryError> {
        let plan = self.compile_sql(sql)?;
        self.execute(&plan, exec, cancel, clock)
    }

    /// Single-threaded convenience wrapper using [`crate::host::InlineExecutor`], [`NeverCancel`],
    /// and [`NoopClock`].
    pub fn query_sql_serial(&self, sql: &str) -> Result<QueryResult, QueryError> {
        self.query_sql(sql, &InlineExecutor, &NeverCancel, &NoopClock)
    }

    pub(super) fn resolve_source(
        &self,
        id: &crate::ir::ScanSourceId,
    ) -> Option<&Arc<dyn TableSource>> {
        match id {
            crate::ir::ScanSourceId::Input(_) => {
                self.primary.as_ref().or_else(|| self.tables.get("input"))
            }
            crate::ir::ScanSourceId::Named(name) => {
                if crate::lang::sql::is_primary_placeholder(name) {
                    self.primary.as_ref().or_else(|| self.tables.get("input"))
                } else {
                    self.tables.get(&name.to_ascii_lowercase())
                }
            }
        }
    }
}
