//! Capability-driven unified query router and executor (`ops::query`).
//!
//! Compiles SQL via [`crate::lang::sql`], optimizes plans via the 3-stage multi-dialect optimizer
//! [`crate::engine::opt`], and executes over any [`TableSource`] (in-memory `VectorBatch`es,
//! CSV, Parquet, NDJSON, Arrow, `.sty`, spreadsheets, multi-file [`UnionTableSource`], or
//! [`crate::model::TreeTape`]) without branching on format identity or query language.

#![forbid(unsafe_code)]

mod embed;
mod exec;
mod jq_wire;
mod sources;
mod sq_update;
mod sq_wire;

#[cfg(feature = "fmt-json")]
pub use crate::formats::json::stream::{fromstream_json_truncated, stream_json_zero_dom};
pub use crate::model::columnar::{
    StreamSchemaPolicy, align_batch_to_schema, resolve_stream_schema,
};
pub use crate::model::stream::{FusedFromStream, JsonStreamConfig, StreamEvent, StreamPathStep};
pub use embed::{EmbedProvider, EmbedRegistry};
#[doc(hidden)]
pub use embed::{RegistryEmbedHook, validate_embed_tag};
pub use jq_wire::{JqQueryResult, JqStreamOutcome};
#[cfg(feature = "fmt-arrow")]
pub use sources::ArrowTableSource;
#[cfg(feature = "fmt-csv")]
pub use sources::CsvTableSource;
#[cfg(feature = "fmt-json")]
pub use sources::NdjsonTableSource;
#[cfg(feature = "fmt-parquet")]
pub use sources::ParquetTableSource;
#[cfg(any(feature = "fmt-parquet", feature = "fmt-sty"))]
pub(crate) use sources::RowCountMorselSource;
#[cfg(feature = "fmt-sheet")]
pub use sources::SheetTableSource;
#[cfg(feature = "fmt-sty")]
pub use sources::StyTableSource;
pub use sources::{
    BatchTableSource, RowLookup, ScanHint, TableSource, TextSearchHint, UnionTableSource,
};
pub use sq_wire::{SqCheckResult, SqFinding, SqLoc, SqQueryResult, SqRunOptions, SqSeverity};

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::engine::opt::{
    OptimizedPlan, OptimizerConfig, format_opt_stats, format_plan_tree, optimize_plan,
};
use crate::engine::stdlib::scalars_to_column;
use crate::engine::{
    BatchSink, BudgetPool, CollectBatchSink, EngineConfig, EngineError, QueryProfile,
};
use crate::host::{CancelToken, Clock, Executor, InlineExecutor, NeverCancel, NoopClock};
use crate::ir::PlanArena;
use crate::lang::sql::{CompiledSql, SqlCatalog, SqlError, SqlOptions, compile_sql_with_options};
use crate::model::columnar::{LogicalType, OwnedBatch, ScalarValue, VectorBatch};

/// Unified error returned by [`QueryEngine`] compilation or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum QueryError {
    /// SQL lexical, syntax, or semantic compilation error.
    Sql(SqlError),
    /// `sq` lexical, syntax, semantic, or module compilation error.
    Sq(crate::lang::sq::SqError),
    /// `sq` runtime evaluation, validation, or update error.
    SqRuntime(String),
    /// Vectorized planning or execution error.
    Engine(EngineError),
    /// Navigation (`jsonpath` / `xpath` / `css`) evaluation error.
    Nav(crate::engine::nav::NavError),
    /// Embedded language provider was missing or returned an error.
    Embed(String),
    /// Referenced `$param` query parameter was not bound on [`QueryEngine`].
    MissingParam(String),
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sql(e) => fmt::Display::fmt(e, f),
            Self::Sq(e) => fmt::Display::fmt(e, f),
            Self::SqRuntime(m) => write!(f, "sq runtime error: {m}"),
            Self::Engine(e) => fmt::Display::fmt(e, f),
            Self::Nav(e) => fmt::Display::fmt(e, f),
            Self::Embed(m) => write!(f, "embed error: {m}"),
            Self::MissingParam(name) => write!(f, "missing query parameter binding: '${name}'"),
        }
    }
}

impl core::error::Error for QueryError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Sql(e) => Some(e),
            Self::Sq(e) => Some(e),
            Self::Engine(e) => Some(e),
            Self::Nav(e) => Some(e),
            _ => None,
        }
    }
}

macro_rules! impl_from_err {
    ($($ty:ty => $var:ident),+ $(,)?) => {$(
        impl From<$ty> for QueryError {
            #[inline]
            fn from(e: $ty) -> Self { Self::$var(e) }
        }
    )+};
}
impl_from_err!(crate::engine::nav::NavError => Nav, SqlError => Sql, EngineError => Engine);

#[inline]
pub(super) fn col_name(names: &[String], idx: usize) -> String {
    names
        .get(idx)
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| alloc::format!("col_{idx}"))
}

#[inline]
pub(super) fn make_collect_sink(budget: &BudgetPool) -> CollectBatchSink {
    if budget.spill_io().is_none() {
        CollectBatchSink::with_reservation(budget.register_reservation(0))
    } else {
        CollectBatchSink::new()
    }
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

pub(super) fn single_col_batch(
    ty: LogicalType,
    vals: &[ScalarValue],
) -> Result<Vec<OwnedBatch>, EngineError> {
    Ok(if vals.is_empty() {
        Vec::new()
    } else {
        vec![make_batch(vec![scalars_to_column(ty, vals)?], vals.len())]
    })
}

pub(super) fn format_explain_analyze_text(plan: &PlanArena, profile: &QueryProfile) -> String {
    alloc::format!(
        "== Optimized Physical Plan ==\n{}\n== Execution Profile ==\n{}",
        format_plan_tree(plan),
        profile.format_explain_analyze()
    )
}

pub(super) fn rows_to_batch(
    schema: &[LogicalType],
    rows: &[Vec<ScalarValue>],
) -> Result<Vec<OwnedBatch>, EngineError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let columns = schema
        .iter()
        .enumerate()
        .map(|(c, ty)| {
            let vals: Vec<_> = rows
                .iter()
                .map(|r| r.get(c).cloned().unwrap_or(ScalarValue::Null))
                .collect();
            scalars_to_column(ty.clone(), &vals)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(vec![make_batch(columns, rows.len())])
}

/// Configuration for [`QueryEngine`] compilation, optimization, and execution.
#[derive(Debug, Clone, Default)]
pub struct QueryOptions {
    /// SQL frontend options (`null_missing_columns`, `strict_string_number_cmp`, `max_depth`).
    pub sql: SqlOptions,
    /// 3-stage optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Vectorized execution engine configuration (memory limit, spill I/O, hash seed).
    pub engine: EngineConfig,
    /// Static `(prefix, namespace_uri)` bindings forwarded to embedded `~xpath{...}` queries.
    pub xpath_ns: Vec<(String, String)>,
}

/// Compiled and 3-stage optimized query plan ready for execution or `--explain` rendering.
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
    /// Formats a clean `--explain` representation showing logical plan, optimized plan, and
    /// optimizer statistics.
    #[must_use]
    pub fn format_explain(&self) -> String {
        alloc::format!(
            "== Logical Plan ==\n{}\n== Optimized Physical Plan ==\n{}\n== Optimizer Stats ==\n{}",
            format_plan_tree(&self.logical_plan),
            format_plan_tree(&self.optimized.plan),
            format_opt_stats(&self.optimized.stats)
        )
    }

    /// Resolves fixed `(column_name, LogicalType)` stream fields from [`Self::output_names`] and
    /// [`Self::output_schema`] according to `policy`, ready for fixed-schema exporters such as
    /// Arrow C-Data `ArrowArrayStream::get_schema`.
    pub fn resolve_stream_schema(
        &self,
        first_batch: Option<&VectorBatch<'_>>,
        may_drift: bool,
        policy: StreamSchemaPolicy,
    ) -> Result<Vec<(String, LogicalType)>, crate::model::SourceError> {
        let types = resolve_stream_schema(&self.output_schema, first_batch, may_drift, policy)?;
        Ok(types
            .into_iter()
            .enumerate()
            .map(|(i, ty)| (col_name(&self.output_names, i), ty))
            .collect())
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
        format_explain_analyze_text(&plan.optimized.plan, &self.profile)
    }
}

/// Metadata and profile returned by streaming [`QueryEngine::execute_into_sink`] and
/// [`QueryEngine::query_sq_into_sink`].
#[derive(Debug, Clone)]
pub struct QueryStreamResult {
    /// Output column names.
    pub column_names: Vec<String>,
    /// Output logical column types.
    pub schema: Vec<LogicalType>,
    /// Per-operator execution profile for `--explain-analyze`.
    pub profile: QueryProfile,
}

impl QueryStreamResult {
    /// Formats a clean `--explain-analyze` report combining the optimized plan and `QueryProfile`.
    #[must_use]
    pub fn format_explain_analyze(&self, plan: &QueryPlan) -> String {
        format_explain_analyze_text(&plan.optimized.plan, &self.profile)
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

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<QueryEngine>();
    assert_send_sync::<QueryPlan>();
    assert_send_sync::<QueryError>();
};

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

    pub(super) const fn from_parts(
        primary: Option<Arc<dyn TableSource>>,
        tables: BTreeMap<String, Arc<dyn TableSource>>,
        params: BTreeMap<String, ScalarValue>,
        embeds: EmbedRegistry,
        options: QueryOptions,
    ) -> Self {
        Self {
            primary,
            tables,
            params,
            embeds,
            options,
        }
    }

    #[inline]
    pub(super) const fn primary_source(&self) -> Option<&Arc<dyn TableSource>> {
        self.primary.as_ref()
    }
    #[inline]
    pub(super) const fn tables_map(&self) -> &BTreeMap<String, Arc<dyn TableSource>> {
        &self.tables
    }
    #[inline]
    pub(super) const fn params_map(&self) -> &BTreeMap<String, ScalarValue> {
        &self.params
    }
    #[inline]
    pub(super) const fn embeds_ref(&self) -> &EmbedRegistry {
        &self.embeds
    }
    #[inline]
    pub(super) const fn options_ref(&self) -> &QueryOptions {
        &self.options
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

    pub(super) fn build_catalog_and_opt_cfg(&self) -> (SqlCatalog, OptimizerConfig) {
        let (mut cat, mut opt) = (SqlCatalog::new(), self.options.optimizer.clone());
        let mut register = |name: &str, src: &dyn TableSource| {
            if let Some(rc) = src.row_count_hint() {
                opt.source_row_estimates
                    .entry(String::from(name))
                    .or_insert(rc);
            }
            if let Some(ts) = src.table_stats() {
                opt.table_stats.entry(String::from(name)).or_insert(ts);
            }
        };
        if let Some(p) = &self.primary {
            cat = cat.with_primary(p.table_schema());
            register("input", p.as_ref());
        }
        for (name, src) in &self.tables {
            cat.add_table(name.clone(), src.table_schema());
            register(name, src.as_ref());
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

    /// Executes a compiled [`QueryPlan`], streaming output batches directly into `sink` without
    /// buffering the full query result in memory.
    pub fn execute_into_sink(
        &self,
        plan: &QueryPlan,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
        sink: &mut dyn BatchSink,
    ) -> Result<QueryStreamResult, QueryError> {
        exec::execute_plan_into_sink(self, plan, exec, cancel, clock, sink)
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
            crate::ir::ScanSourceId::Named(name)
                if !crate::lang::sql::is_primary_placeholder(name) =>
            {
                self.tables.get(&name.to_ascii_lowercase())
            }
            _ => self.primary.as_ref().or_else(|| self.tables.get("input")),
        }
    }
}

#[cfg(all(test, feature = "fmt-sty"))]
mod sty_tests {
    use super::*;
    use crate::formats::sty::{StyWriteOptions, write_sty_batches};
    use crate::model::columnar::{ColumnData, ColumnVector};

    #[test]
    fn sty_table_source_sql_and_table_stats() {
        let n = 500usize;
        let ids: Vec<i64> = (0..n as i64).collect();
        let vals: Vec<i64> = (0..n as i64).map(|i| i % 25).collect();
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vals)),
            ],
            n,
            0,
        );
        let bytes = write_sty_batches(
            &["id", "grp"],
            &[LogicalType::Int64, LogicalType::Int64],
            &[batch],
            StyWriteOptions {
                stripe_row_limit: 100,
                ..StyWriteOptions::default()
            },
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let src = Arc::new(StyTableSource::from_bytes(bytes).unwrap());
        assert_eq!(src.exact_row_count(), Some(500));

        let stats = src.table_stats().unwrap();
        assert_eq!(stats.row_count, 500);
        assert_eq!(stats.columns.len(), 2);
        assert_eq!(stats.columns[0].min, Some(ScalarValue::Int64(0)));
        assert_eq!(stats.columns[0].max, Some(ScalarValue::Int64(499)));
        assert_eq!(stats.columns[0].null_count, Some(0));
        let ndv0 = stats.columns[0].ndv.unwrap();
        assert!(
            (450..=550).contains(&ndv0),
            "ULL NDV estimate for 500 distinct: {ndv0}"
        );
        let ndv1 = stats.columns[1].ndv.unwrap();
        assert!(
            (20..=30).contains(&ndv1),
            "ULL NDV estimate for 25 distinct: {ndv1}"
        );

        let eng = QueryEngine::new().with_table("t", src);
        let cnt_res = eng.query_sql_serial("SELECT COUNT(*) FROM t").unwrap();
        assert_eq!(
            cnt_res.batches[0].columns[0].slice_row_typed_scalar(0),
            ScalarValue::Int64(500)
        );

        let filt_res = eng
            .query_sql_serial("SELECT COUNT(*), SUM(id) FROM t WHERE id >= 400 AND grp = 0")
            .unwrap();
        assert_eq!(
            filt_res.batches[0].columns[0].slice_row_typed_scalar(0),
            ScalarValue::Int64(4)
        );
        assert_eq!(
            filt_res.batches[0].columns[1].slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: 1750,
                precision: 38,
                scale: 0,
            }
        );
    }
}

#[cfg(test)]
mod stream_schema_tests {
    use super::*;
    use crate::lang::sql::TableSchema;
    use crate::model::columnar::{ColumnData, ColumnVector};

    #[test]
    fn query_plan_stream_schema_and_heterogeneous_batch_alignment() {
        let src = BatchTableSource::new(
            TableSchema::from_pairs([("id", LogicalType::Int64), ("val", LogicalType::Float64)]),
            Vec::new(),
        );
        let eng = QueryEngine::new().with_primary(Arc::new(src));
        let plan = eng.compile_sql("SELECT id, val FROM input").unwrap();

        let b_i32 = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int32, ColumnData::FlatI32(vec![1, 2])),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20])),
            ],
            2,
            0,
        );
        let b_drift = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![3])),
                ColumnVector::try_from_scalars(
                    LogicalType::Utf8,
                    &[ScalarValue::Utf8(String::from("nan_text"))],
                )
                .unwrap(),
            ],
            1,
            1,
        );

        // PinFromPlan keeps plan names & types and widens numeric batches, rejecting Utf8 drift.
        let plan_fields = plan
            .resolve_stream_schema(None, false, StreamSchemaPolicy::PinFromPlan)
            .unwrap();
        assert_eq!(
            plan_fields,
            vec![
                (String::from("id"), LogicalType::Int64),
                (String::from("val"), LogicalType::Float64),
            ]
        );
        let target: Vec<LogicalType> = plan_fields.iter().map(|(_, t)| t.clone()).collect();
        let aligned =
            align_batch_to_schema(b_i32.clone(), &target, StreamSchemaPolicy::PinFromPlan).unwrap();
        assert_eq!(aligned.columns[0].logical_type, LogicalType::Int64);
        assert_eq!(aligned.columns[1].logical_type, LogicalType::Float64);
        assert_eq!(
            aligned.columns[1].slice_row_typed_scalar(1),
            ScalarValue::Float64(20.0)
        );
        assert!(
            align_batch_to_schema(b_drift.clone(), &target, StreamSchemaPolicy::PinFromPlan)
                .is_err()
        );

        // PinFromFirstBatch derives types from first batch while keeping QueryPlan::output_names.
        let first_fields = plan
            .resolve_stream_schema(Some(&b_i32), true, StreamSchemaPolicy::PinFromFirstBatch)
            .unwrap();
        assert_eq!(
            first_fields,
            vec![
                (String::from("id"), LogicalType::Int32),
                (String::from("val"), LogicalType::Int64),
            ]
        );

        // PromoteToVariant pins drifting sources to Variant upfront so heterogeneous batches fit.
        let var_fields = plan
            .resolve_stream_schema(Some(&b_i32), true, StreamSchemaPolicy::PromoteToVariant)
            .unwrap();
        assert_eq!(
            var_fields,
            vec![
                (String::from("id"), LogicalType::Variant),
                (String::from("val"), LogicalType::Variant),
            ]
        );
        let var_target: Vec<LogicalType> = var_fields.iter().map(|(_, t)| t.clone()).collect();
        let v0 = align_batch_to_schema(
            b_i32.clone(),
            &var_target,
            StreamSchemaPolicy::PromoteToVariant,
        )
        .unwrap();
        let v1 = align_batch_to_schema(b_drift, &var_target, StreamSchemaPolicy::PromoteToVariant)
            .unwrap();
        assert_eq!(v0.columns[1].logical_type, LogicalType::Variant);
        assert_eq!(v1.columns[1].logical_type, LogicalType::Variant);

        // StrictError rejects non-identical batch schemas.
        assert!(
            plan.resolve_stream_schema(Some(&b_i32), false, StreamSchemaPolicy::StrictError)
                .is_err()
        );
        assert!(align_batch_to_schema(b_i32, &target, StreamSchemaPolicy::StrictError).is_err());
    }

    #[cfg(feature = "fmt-json")]
    #[test]
    fn ndjson_may_drift_promotes_cleanly_to_fixed_stream_schema() {
        let ndjson = b"{\"k\":1,\"v\":10}\n{\"k\":2,\"v\":\"drifted\"}\n".to_vec();
        let src = Arc::new(NdjsonTableSource::from_bytes(ndjson).unwrap());
        assert!(src.may_drift_schema());
        let eng = QueryEngine::new().with_primary(Arc::clone(&src) as Arc<dyn TableSource>);
        let plan = eng.compile_sql("SELECT k, v FROM input").unwrap();
        let res = eng
            .execute(&plan, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert!(!res.batches.is_empty());

        let fields = plan
            .resolve_stream_schema(
                res.batches.first(),
                src.may_drift_schema(),
                StreamSchemaPolicy::PromoteToVariant,
            )
            .unwrap();
        assert_eq!(fields[0].0, "k");
        assert_eq!(fields[1].0, "v");
        assert_eq!(fields[0].1, LogicalType::Variant);
        assert_eq!(fields[1].1, LogicalType::Variant);
        let target: Vec<LogicalType> = fields.iter().map(|(_, t)| t.clone()).collect();
        for batch in res.batches {
            let aligned =
                align_batch_to_schema(batch, &target, StreamSchemaPolicy::PromoteToVariant)
                    .unwrap();
            aligned.ensure_no_outliers().unwrap();
            assert_eq!(aligned.columns[0].logical_type, LogicalType::Variant);
            assert_eq!(aligned.columns[1].logical_type, LogicalType::Variant);
        }
    }
}
