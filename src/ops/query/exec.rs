//! Vectorized execution driver mapping every physical [`crate::ir::PlanOp`] onto
//! [`crate::engine`] operators, including streaming Grace `HashJoin` over [`BatchSpool`],
//! multi-`DynamicFilterSlot` scan pushdown, DAG-lowered `DelimJoin`, and vectorized `UnnestOp`.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::engine::stdlib::{scalar_to_string, scalars_to_column};
use crate::engine::{
    ArtifactStore, BatchSink, BudgetPool, DynMorselCursor, DynMorselSource, EngineConfig,
    EngineError, FilterOp, HashJoinBuildSink, HashJoinProbeOp, HashJoinRightEmitSource,
    JoinBuildArtifact, LimitSink, MemoryReservation, OpFactory, OpStatus, OperatorProfile,
    OrdScalar, PipelineGraph, PipelineSink, PipelineStage, ProjectOp, PushOperator, QueryProfile,
    RadixBucket, RadixPartitionStore, RowBlockStore, RowId, RowLayout, Sink, SinkContext,
    StageArtifact, StageId, VmPushOp, WorkerSink, aggregate_batches, eval_expr_arena,
    hash_batch_key_cols, hash_join_batches, hash_join_batches_into_sink,
};
use crate::host::{CancelToken, Clock, Executor, InlineExecutor, SyncLock};
use crate::ir::{
    AggOp, AggregateSpec, BinaryOp, BuiltinId, ColId, EvalDialect, ExprArena, ExprId, ExprNode,
    JoinKind, JoinSpec, JqProgram, Op, PlanArena, PlanId, PlanOp, SetOpKind, UnaryOp,
};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, CmpOp, ColumnData, ColumnVector, DynamicFilterSlot, LogicalType,
    OwnedBatch, PredicateOp, ScalarValue, ValidityBitmap, VectorBatch, cmp_decimal_vs_f64,
    cmp_decimal128_exact, timestamp_to_nanos,
};
use crate::model::{SourceError, SourceErrorKind};

use super::sources::{
    OwnedBatchMorselSource, ScanHint, TextSearchHint, wrap_extra_dynamic_filters,
};
use super::{
    QueryEngine, QueryError, QueryPlan, QueryResult, QueryStreamResult, col_name, make_batch,
    make_collect_sink, rows_to_batch, single_col_batch,
};

const MAX_RECURSIVE_ITERS: usize = 10_000;
const GRACE_PARTITIONS: usize = 16;

type EvalOut = (Vec<String>, Vec<LogicalType>, Vec<OwnedBatch>);
type ExecArtifactOpFactory = Arc<
    dyn Fn(&ArtifactStore, &Arc<dyn BudgetAccount>) -> Result<Box<dyn PushOperator>, EngineError>
        + Send
        + Sync,
>;

#[inline]
fn invalid_plan(msg: &'static str) -> QueryError {
    QueryError::Engine(EngineError::InvalidPlan(msg))
}
#[inline]
fn check_cancel(cancel: &dyn CancelToken) -> Result<(), QueryError> {
    if cancel.is_cancelled() {
        Err(QueryError::Engine(EngineError::Cancelled))
    } else {
        Ok(())
    }
}
#[inline]
fn check_cancel_every(
    cancel: &dyn CancelToken,
    idx: usize,
    mask: usize,
) -> Result<(), EngineError> {
    if (idx & mask) == 0 && cancel.is_cancelled() {
        Err(EngineError::Cancelled)
    } else {
        Ok(())
    }
}

pub(super) fn resolve_budget(engine: &QueryEngine) -> Arc<BudgetPool> {
    engine
        .options_ref()
        .engine
        .budget_pool
        .clone()
        .unwrap_or_else(|| {
            Arc::new(BudgetPool::new(
                engine.options_ref().engine.memory_limit,
                engine.options_ref().engine.spill_io.clone(),
            ))
        })
}

#[inline]
fn pick_names(preferred: &[String], fallback: &[String], expected_len: usize) -> Vec<String> {
    if !preferred.is_empty() && preferred.len() == expected_len {
        preferred.to_vec()
    } else {
        fallback.to_vec()
    }
}

#[inline]
fn project_schema(schema: &[LogicalType], cols: &[usize]) -> Vec<LogicalType> {
    cols.iter()
        .map(|&c| schema.get(c).cloned().unwrap_or(LogicalType::Variant))
        .collect()
}

#[inline]
fn join_artifact(
    arts: &ArtifactStore,
    build_sid: StageId,
) -> Result<Arc<JoinBuildArtifact>, EngineError> {
    arts.custom::<JoinBuildArtifact>(build_sid)
        .ok_or(EngineError::InvalidPlan("missing join build artifact"))
}

type ExecArtifactSourceFactory = Arc<
    dyn Fn(
            &ArtifactStore,
            &Arc<dyn BudgetAccount>,
        ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError>
        + Send
        + Sync,
>;

enum OpenInput {
    External(usize),
    UpstreamBatches(Vec<StageId>),
    ArtifactSource(Vec<StageId>, ExecArtifactSourceFactory),
}

enum OpenOp {
    Plain(OpFactory),
    Artifact(ExecArtifactOpFactory),
}

struct OpenStage {
    input: OpenInput,
    deps: Vec<StageId>,
    dialect: EvalDialect,
    filter: Option<(Arc<ExprArena>, ExprId)>,
    project: Option<(Arc<ExprArena>, Vec<ExprId>)>,
    ops: Vec<OpenOp>,
    names: Vec<String>,
    schema: Vec<LogicalType>,
}

impl OpenStage {
    const fn new(
        input: OpenInput,
        deps: Vec<StageId>,
        dialect: EvalDialect,
        names: Vec<String>,
        schema: Vec<LogicalType>,
    ) -> Self {
        Self {
            input,
            deps,
            dialect,
            filter: None,
            project: None,
            ops: Vec::new(),
            names,
            schema,
        }
    }
}

enum Lowered {
    Stage {
        id: StageId,
        names: Vec<String>,
        schema: Vec<LogicalType>,
    },
    Open(OpenStage),
}

impl Lowered {
    fn into_open(self, dialect: EvalDialect) -> OpenStage {
        match self {
            Self::Open(st) => st,
            Self::Stage { id, names, schema } => OpenStage::new(
                OpenInput::UpstreamBatches(vec![id]),
                Vec::new(),
                dialect,
                names,
                schema,
            ),
        }
    }
    fn schema(&self) -> &[LogicalType] {
        match self {
            Self::Stage { schema, .. } => schema,
            Self::Open(st) => &st.schema,
        }
    }
}

#[derive(Clone)]
struct PendingDynFilter {
    slot: Arc<DynamicFilterSlot>,
    build_sid: StageId,
    probe_col: usize,
}

struct DagBuilder {
    graph: PipelineGraph,
    sources: Vec<Box<dyn DynMorselSource<'static>>>,
    exprs: Arc<ExprArena>,
    delim_stages: BTreeMap<u32, (StageId, Vec<LogicalType>)>,
}

impl DagBuilder {
    fn new(config: EngineConfig, exprs: Arc<ExprArena>) -> Self {
        Self {
            graph: PipelineGraph::empty(config),
            sources: Vec::new(),
            exprs,
            delim_stages: BTreeMap::new(),
        }
    }
    fn push_source(&mut self, src: Box<dyn DynMorselSource<'static>>) -> usize {
        self.sources.push(src);
        self.sources.len() - 1
    }
    fn open_batches(
        &mut self,
        batches: Vec<OwnedBatch>,
        dialect: EvalDialect,
        names: Vec<String>,
        schema: Vec<LogicalType>,
    ) -> Lowered {
        let src_idx = self.push_source(Box::new(OwnedBatchMorselSource::new(
            Arc::from(batches),
            schema.clone(),
            None,
        )));
        Lowered::Open(OpenStage::new(
            OpenInput::External(src_idx),
            Vec::new(),
            dialect,
            names,
            schema,
        ))
    }
    fn commit_open(&mut self, st: OpenStage, sink: Sink) -> StageId {
        let mut ps = PipelineStage::new().with_dialect(st.dialect);
        if let Some((fa, fid)) = st.filter {
            ps = ps.with_filter_arena(fa, fid);
        }
        if let Some((pa, pids)) = st.project {
            ps = ps.with_project_arena(pa, pids);
        }
        for op in st.ops {
            ps = match op {
                OpenOp::Plain(f) => ps.with_operator_factory(f),
                OpenOp::Artifact(f) => ps.with_artifact_operator_factory(f),
            };
        }
        if !st.schema.is_empty() {
            ps = ps.with_output_schema(st.schema);
        }
        ps = ps.with_sink(sink);
        match st.input {
            OpenInput::External(src_idx) => self.graph.add_source_stage(src_idx, st.deps, ps),
            OpenInput::UpstreamBatches(up_ids) => {
                self.graph.add_stage_with_deps(up_ids, st.deps, ps)
            }
            OpenInput::ArtifactSource(mut art_deps, make_src) => {
                for d in st.deps {
                    if !art_deps.contains(&d) {
                        art_deps.push(d);
                    }
                }
                self.graph.add_artifact_source_stage(art_deps, make_src, ps)
            }
        }
    }
    fn commit_lowered(&mut self, lowered: Lowered) -> (StageId, Vec<String>, Vec<LogicalType>) {
        match lowered {
            Lowered::Stage { id, names, schema } => (id, names, schema),
            Lowered::Open(st) => {
                let (names, schema) = (st.names.clone(), st.schema.clone());
                let id = self.commit_open(st, Sink::Collect);
                (id, names, schema)
            }
        }
    }
}

struct ExecState<'a> {
    engine: &'a QueryEngine,
    plan_ref: &'a QueryPlan,
    exec: &'a dyn Executor,
    cancel: &'a dyn CancelToken,
    clock: &'a dyn Clock,
    budget: Arc<BudgetPool>,
    delim_tables: BTreeMap<u32, (Vec<LogicalType>, Vec<OwnedBatch>)>,
    cte_tables: BTreeMap<String, (Vec<LogicalType>, Vec<OwnedBatch>)>,
    profile_ops: Vec<OperatorProfile>,
    force_grace_join: bool,
    embed_depth: usize,
}

fn extract_text_hints(
    arena: &ExprArena,
    pred: ExprId,
    proj: Option<&[usize]>,
    out: &mut Vec<(usize, TextSearchHint)>,
) {
    let col_str = |a: ExprId, b: ExprId| -> Option<(usize, &str)> {
        let (ExprNode::Col(c), ExprNode::Lit(li)) = (arena.node(a)?, arena.node(b)?) else {
            return None;
        };
        let ScalarValue::Utf8(s) = arena.lit(li)? else {
            return None;
        };
        let i = c.0 as usize;
        Some((proj.map_or(Some(i), |p| p.get(i).copied())?, s.as_str()))
    };
    let mut stack = vec![pred];
    while let Some(id) = stack.pop() {
        match arena.node(id) {
            Some(ExprNode::Binary(BinaryOp::And, l, r)) => stack.extend([r, l]),
            Some(ExprNode::Binary(BinaryOp::RegexMatch, l, r)) => {
                if let Some((col, spec)) = col_str(l, r)
                    && let Some((fl, pat)) = BinaryOp::decode_regex_spec(spec)
                {
                    let re = if (fl & BinaryOp::REGEX_FLAG_CI) != 0 {
                        alloc::format!("(?i){pat}")
                    } else {
                        String::from(pat)
                    };
                    out.push((col, TextSearchHint::Regex(re)));
                }
            }
            Some(ExprNode::Call(bi, s, 2)) => {
                let args = arena.args(s, 2);
                if let Some((col, pat)) = col_str(args[0], args[1]) {
                    let p = String::from(pat);
                    let h = match bi {
                        BuiltinId::Like => TextSearchHint::Like {
                            pattern: p,
                            case_insensitive: false,
                        },
                        BuiltinId::ILike => TextSearchHint::Like {
                            pattern: p,
                            case_insensitive: true,
                        },
                        BuiltinId::Contains => TextSearchHint::Contains(p),
                        BuiltinId::Search => TextSearchHint::FullText(p),
                        _ => continue,
                    };
                    out.push((col, h));
                }
            }
            _ => {}
        }
    }
}

pub(super) fn execute_plan_into_sink(
    engine: &QueryEngine,
    plan: &QueryPlan,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    sink: &mut dyn BatchSink,
) -> Result<QueryStreamResult, QueryError> {
    execute_plan_with_budget_at_depth(
        engine,
        plan,
        resolve_budget(engine),
        exec,
        cancel,
        clock,
        sink,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_plan_with_budget_at_depth(
    engine: &QueryEngine,
    plan: &QueryPlan,
    budget: Arc<BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    sink: &mut dyn BatchSink,
    embed_depth: usize,
) -> Result<QueryStreamResult, QueryError> {
    let t0 = clock.now_ns();
    let mut run_plan = plan.optimized.plan.clone();
    substitute_params(run_plan.exprs_mut(), engine.params_map())?;
    let mut state = ExecState {
        engine,
        plan_ref: plan,
        exec,
        cancel,
        clock,
        budget,
        delim_tables: BTreeMap::new(),
        cte_tables: BTreeMap::new(),
        profile_ops: Vec::new(),
        force_grace_join: false,
        embed_depth,
    };
    let root = run_plan.root().ok_or_else(|| invalid_plan("empty plan"))?;
    let (names, schema) = state.exec_node_into_sink(&run_plan, root, sink)?;
    Ok(QueryStreamResult {
        column_names: if names.is_empty() {
            plan.output_names.clone()
        } else {
            names
        },
        schema: if schema.is_empty() {
            plan.output_schema.clone()
        } else {
            schema
        },
        profile: QueryProfile {
            ops: state.profile_ops,
            total_ns: clock.now_ns().saturating_sub(t0),
        },
    })
}

pub(super) fn execute_plan(
    engine: &QueryEngine,
    plan: &QueryPlan,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
) -> Result<QueryResult, QueryError> {
    execute_plan_at_depth(engine, plan, exec, cancel, clock, 0)
}

pub(super) fn execute_plan_at_depth(
    engine: &QueryEngine,
    plan: &QueryPlan,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    embed_depth: usize,
) -> Result<QueryResult, QueryError> {
    let budget = resolve_budget(engine);
    let mut sink = make_collect_sink(&budget);
    let res = execute_plan_with_budget_at_depth(
        engine,
        plan,
        budget,
        exec,
        cancel,
        clock,
        &mut sink,
        embed_depth,
    )?;
    let batches = sink.into_batches();
    Ok(QueryResult {
        column_names: res.column_names,
        schema: infer_batch_schema(&batches, &res.schema),
        batches,
        profile: res.profile,
    })
}

fn substitute_params(
    arena: &mut ExprArena,
    params: &BTreeMap<String, ScalarValue>,
) -> Result<(), QueryError> {
    for i in 0..arena.len() {
        let id = ExprId(i as u32);
        if let Some(ExprNode::Param(pidx)) = arena.node(id) {
            let name = arena.param_name(pidx).unwrap_or("");
            let val = params
                .get(name)
                .cloned()
                .ok_or_else(|| QueryError::MissingParam(String::from(name)))?;
            let lit_id = arena.lit_expr(val);
            if let Some(n) = arena.node(lit_id) {
                arena.set_node(id, n);
            }
        }
    }
    Ok(())
}

#[inline]
fn count_rows(batches: &[OwnedBatch]) -> u64 {
    batches.iter().map(|b| b.len() as u64).sum()
}

fn infer_batch_schema(batches: &[OwnedBatch], fallback: &[LogicalType]) -> Vec<LogicalType> {
    batches
        .first()
        .map(|b| b.columns.iter().map(|c| c.logical_type.clone()).collect())
        .unwrap_or_else(|| fallback.to_vec())
}

fn single_distinct_agg_col(spec: &AggregateSpec) -> Option<usize> {
    if !spec.grouping_sets.is_empty() {
        return None;
    }
    let mut dist_col = None;
    for agg in &spec.aggs {
        if let AggOp::CountDistinct(c) | AggOp::SumDistinct(c) | AggOp::AvgDistinct(c) = *agg {
            if dist_col.is_some_and(|d| d != c) {
                return None;
            }
            dist_col = Some(c);
        }
    }
    let d = dist_col?;
    spec.aggs
        .iter()
        .all(|a| matches!(*a, AggOp::CountDistinct(c) | AggOp::SumDistinct(c) | AggOp::AvgDistinct(c) | AggOp::Min(c) | AggOp::Max(c) if c == d))
        .then_some(d)
}

pub(super) fn is_pure_jq_vm_program(program: &JqProgram) -> bool {
    program.embeds.is_empty()
        && program.module_meta.is_empty()
        && program.patterns.is_empty()
        && !program
            .code
            .iter()
            .any(|ins| matches!(ins.op, Op::Embed | Op::LoadGlobal | Op::Halt))
        && !program.key_consts.iter().any(|k| {
            matches!(
                k.as_str(),
                "env"
                    | "now"
                    | "modulemeta"
                    | "fromjson"
                    | "debug"
                    | "stderr"
                    | "input"
                    | "inputs"
                    | "input_filename"
                    | "input_line_number"
            )
        })
}

// ---------------------------------------------------------------------------
// Columnar gather & vectorized `UnnestOp` + streaming `NullDefaultsOp`
// ---------------------------------------------------------------------------

/// Gathers `sel` (which may repeat indices) from `col` into a dense owned [`ColumnVector`].
fn gather_col_by_sel(col: &ColumnVector<'_>, sel: &[u32]) -> ColumnVector<'static> {
    let mut c = col.clone();
    c.compact_by_sel(sel);
    c.into_owned()
}

fn gather_batch_by_sel(batch: &VectorBatch<'_>, sel: &[u32]) -> OwnedBatch {
    let cols = batch
        .columns
        .iter()
        .map(|c| gather_col_by_sel(c, sel))
        .collect();
    make_batch(cols, sel.len())
}

struct UnnestOp {
    col: usize,
    with_ordinality: bool,
    outer: bool,
    standalone: bool,
    out_schema: Vec<LogicalType>,
    cur_batch: Option<OwnedBatch>,
    cur_row: usize,
    cur_item: usize,
    next_sub_seq: u32,
}

impl UnnestOp {
    fn build_ord_col(ord_vals: Vec<i64>, null_rows: &[usize]) -> ColumnVector<'static> {
        let val = (!null_rows.is_empty()).then(|| {
            let mut bm = ValidityBitmap::all_valid(ord_vals.len());
            for &r in null_rows {
                bm.set_null(r);
            }
            bm
        });
        ColumnVector::with_validity(LogicalType::Int64, ColumnData::FlatI64(ord_vals), val)
    }

    fn elem_type(&self, batch: &OwnedBatch, fallback: LogicalType) -> LogicalType {
        self.out_schema
            .get(if self.standalone {
                0
            } else {
                batch.columns.len()
            })
            .cloned()
            .unwrap_or(fallback)
    }

    fn finish_batch(
        &mut self,
        batch: &OwnedBatch,
        parent_sel: &[u32],
        elem_col: ColumnVector<'static>,
        ord_vals: Vec<i64>,
        ord_nulls: &[usize],
        emitted: usize,
    ) -> OwnedBatch {
        let parent_n = if self.standalone {
            0
        } else {
            batch.columns.len()
        };
        let mut out_cols = Vec::with_capacity(parent_n + 1 + usize::from(self.with_ordinality));
        if !self.standalone {
            out_cols.extend(
                batch
                    .columns
                    .iter()
                    .map(|c| gather_col_by_sel(c, parent_sel)),
            );
        }
        out_cols.push(elem_col);
        if self.with_ordinality {
            out_cols.push(Self::build_ord_col(ord_vals, ord_nulls));
        }
        let mut out = make_batch(out_cols, emitted);
        out.batch_seq = batch.batch_seq;
        out.batch_sub_seq = self.next_sub_seq;
        self.next_sub_seq = self.next_sub_seq.saturating_add(1);
        out
    }

    fn execute_list_fast(
        &mut self,
        batch: &OwnedBatch,
        offsets: &[u32],
        values: &ColumnVector<'static>,
    ) -> Result<(Option<OwnedBatch>, bool), EngineError> {
        let (in_len, sel, list_col) = (batch.len(), batch.sel.as_deref(), &batch.columns[self.col]);
        let mut parent_sel = Vec::with_capacity(if self.standalone { 0 } else { 256 });
        let mut elem_sel = Vec::with_capacity(256);
        let mut elem_nulls = Vec::new();
        let mut ord_vals = Vec::with_capacity(if self.with_ordinality { 256 } else { 0 });
        let mut ord_nulls = Vec::new();
        let mut emitted = 0usize;

        while self.cur_row < in_len && emitted < BATCH_SIZE {
            let phys = sel.map_or(self.cur_row, |s| s[self.cur_row] as usize);
            let (start, end) = if !list_col.is_valid(phys) || list_col.is_absent(phys) {
                (0usize, 0usize)
            } else {
                (offsets[phys] as usize, offsets[phys + 1] as usize)
            };
            let len = end.saturating_sub(start);
            if len == 0 {
                if self.outer {
                    if !self.standalone {
                        parent_sel.push(phys as u32);
                    }
                    elem_sel.push(0);
                    elem_nulls.push(emitted);
                    if self.with_ordinality {
                        ord_vals.push(0);
                        ord_nulls.push(emitted);
                    }
                    emitted += 1;
                }
                self.cur_row += 1;
                self.cur_item = 0;
            } else {
                let take = (len - self.cur_item).min(BATCH_SIZE - emitted);
                if !self.standalone {
                    parent_sel.resize(parent_sel.len() + take, phys as u32);
                }
                let base_idx = start + self.cur_item;
                for k in 0..take {
                    elem_sel.push((base_idx + k) as u32);
                    if self.with_ordinality {
                        ord_vals.push((self.cur_item + k + 1) as i64);
                    }
                }
                emitted += take;
                self.cur_item += take;
                if self.cur_item >= len {
                    self.cur_row += 1;
                    self.cur_item = 0;
                }
            }
        }
        let done = self.cur_row >= in_len;
        if emitted == 0 {
            return Ok((None, done));
        }

        let elem_ty = self.elem_type(batch, values.logical_type.clone());
        let elem_col = if values.is_empty() {
            ColumnVector::with_validity(
                elem_ty,
                ColumnData::Constant {
                    value: ScalarValue::Null,
                    len: emitted,
                },
                Some(ValidityBitmap::all_null(emitted)),
            )
        } else {
            let mut gathered = gather_col_by_sel(values, &elem_sel);
            if !elem_nulls.is_empty() {
                let mut bm = gathered
                    .validity()
                    .cloned()
                    .unwrap_or_else(|| ValidityBitmap::all_valid(emitted));
                let mut abs = gathered.absent().cloned();
                for &r in &elem_nulls {
                    bm.set_null(r);
                    if let Some(ab) = &mut abs {
                        ab.set_null(r);
                    }
                }
                gathered.set_validity_and_absent(Some(bm), abs.map(Box::new));
            }
            gathered
        };
        Ok((
            Some(self.finish_batch(batch, &parent_sel, elem_col, ord_vals, &ord_nulls, emitted)),
            done,
        ))
    }

    fn execute_generic(
        &mut self,
        batch: &OwnedBatch,
    ) -> Result<(Option<OwnedBatch>, bool), EngineError> {
        let (in_len, sel) = (batch.len(), batch.sel.as_deref());
        let (mut parent_sel, mut out_items, mut ord_vals, mut ord_nulls) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());

        while self.cur_row < in_len && out_items.len() < BATCH_SIZE {
            let phys = sel.map_or(self.cur_row, |s| s[self.cur_row] as usize);
            let items = match batch
                .columns
                .get(self.col)
                .map(|c| c.slice_row_typed_scalar(phys))
            {
                Some(ScalarValue::List(xs)) => xs,
                _ => Vec::new(),
            };
            if items.is_empty() {
                if self.outer {
                    if !self.standalone {
                        parent_sel.push(phys as u32);
                    }
                    if self.with_ordinality {
                        ord_nulls.push(out_items.len());
                        ord_vals.push(0);
                    }
                    out_items.push(ScalarValue::Null);
                }
                self.cur_row += 1;
                self.cur_item = 0;
            } else {
                let list_len = items.len();
                let take = (list_len - self.cur_item).min(BATCH_SIZE - out_items.len());
                if !self.standalone {
                    parent_sel.resize(parent_sel.len() + take, phys as u32);
                }
                for (k, item) in items.into_iter().skip(self.cur_item).take(take).enumerate() {
                    if self.with_ordinality {
                        ord_vals.push((self.cur_item + k + 1) as i64);
                    }
                    out_items.push(item);
                }
                self.cur_item += take;
                if self.cur_item >= list_len {
                    self.cur_row += 1;
                    self.cur_item = 0;
                }
            }
        }
        let done = self.cur_row >= in_len;
        if out_items.is_empty() {
            return Ok((None, done));
        }
        let emitted = out_items.len();
        let elem_col = scalars_to_column(self.elem_type(batch, LogicalType::Variant), &out_items)?;
        Ok((
            Some(self.finish_batch(batch, &parent_sel, elem_col, ord_vals, &ord_nulls, emitted)),
            done,
        ))
    }
}

impl PushOperator for UnnestOp {
    fn name(&self) -> &'static str {
        "Unnest"
    }
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(batch) = input {
            (
                self.cur_batch,
                self.cur_row,
                self.cur_item,
                self.next_sub_seq,
            ) = (Some(batch), 0, 0, 0);
        }
        let Some(batch) = self.cur_batch.take() else {
            return Ok(OpStatus::NeedMoreInput);
        };
        let (out_batch, done) = match batch.columns.get(self.col).map(|c| &c.data) {
            Some(ColumnData::List { offsets, values }) => {
                self.execute_list_fast(&batch, offsets, values)?
            }
            _ => self.execute_generic(&batch)?,
        };
        if !done {
            self.cur_batch = Some(batch);
        }
        if let Some(b) = out_batch {
            *output = Some(b);
            return Ok(if done {
                OpStatus::NeedMoreInput
            } else {
                OpStatus::HaveMoreOutput
            });
        }
        Ok(OpStatus::NeedMoreInput)
    }
}

struct NullDefaultsOp {
    defaults: Vec<(usize, ScalarValue)>,
    match_col: Option<usize>,
}

impl PushOperator for NullDefaultsOp {
    fn name(&self) -> &'static str {
        "NullDefaults"
    }
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(mut batch) = input
            && !batch.is_empty()
        {
            apply_null_defaults(
                core::slice::from_mut(&mut batch),
                &self.defaults,
                self.match_col,
            )?;
            *output = Some(batch);
        }
        Ok(OpStatus::NeedMoreInput)
    }
}

// ---------------------------------------------------------------------------
// Streaming Grace `HashJoin` backed by shared `RadixPartitionStore`
// ---------------------------------------------------------------------------

struct GracePartitionArtifact {
    schema: Vec<LogicalType>,
    parts: SyncLock<Vec<Vec<RadixBucket>>>,
    first_null_row: Option<OwnedBatch>,
    first_any_row: Option<OwnedBatch>,
    in_mem_reservations: SyncLock<Vec<MemoryReservation>>,
}

struct GracePartitionSink {
    key_cols: Vec<usize>,
    null_eq: Vec<bool>,
    seed: u64,
    record_mark_rows: bool,
    single_partition: bool,
}

struct GracePartitionWorker {
    key_cols: Vec<usize>,
    null_eq: Vec<bool>,
    seed: u64,
    record_mark_rows: bool,
    single_partition: bool,
    store: RadixPartitionStore,
    hashes_buf: Vec<u64>,
    first_null_row: Option<OwnedBatch>,
    first_any_row: Option<OwnedBatch>,
}

impl WorkerSink for GracePartitionWorker {
    fn consume_borrowed(
        &mut self,
        batch: &VectorBatch<'_>,
        ctx: &SinkContext<'_>,
    ) -> Result<bool, EngineError> {
        let active = batch.len();
        if active == 0 {
            return Ok(false);
        }
        let sel = batch.sel.as_deref();
        self.hashes_buf.clear();
        self.hashes_buf.reserve(active);
        if self.single_partition {
            if self.record_mark_rows && self.first_any_row.is_none() {
                let phys0 = sel.map_or(0, |s| s[0] as usize);
                self.first_any_row = Some(gather_batch_by_sel(batch, &[phys0 as u32]));
            }
            self.hashes_buf.resize(active, 0);
        } else {
            for r in 0..active {
                let phys = sel.map_or(r, |s| s[r] as usize);
                if self.record_mark_rows && self.first_any_row.is_none() {
                    self.first_any_row = Some(gather_batch_by_sel(batch, &[phys as u32]));
                }
                let any_null = self.key_cols.iter().enumerate().any(|(ki, &kc)| {
                    !self.null_eq.get(ki).copied().unwrap_or(false) && {
                        let col = &batch.columns[kc];
                        !col.is_valid(phys) || col.is_absent(phys)
                    }
                });
                if any_null {
                    if self.record_mark_rows && self.first_null_row.is_none() {
                        self.first_null_row = Some(gather_batch_by_sel(batch, &[phys as u32]));
                    }
                    self.hashes_buf.push(0);
                } else {
                    self.hashes_buf.push(hash_batch_key_cols(
                        batch,
                        phys,
                        &self.key_cols,
                        self.seed,
                    ));
                }
            }
        }
        self.store
            .push_batch_with_hashes(batch, &self.hashes_buf, Some(ctx.spilled_bytes))?;
        Ok(false)
    }

    fn into_any(self: Box<Self>) -> Box<dyn core::any::Any + Send> {
        self
    }
}

impl PipelineSink for GracePartitionSink {
    fn name(&self) -> &'static str {
        "GracePartition"
    }
    fn new_worker(
        &self,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
    ) -> Result<Box<dyn WorkerSink>, EngineError> {
        Ok(Box::new(GracePartitionWorker {
            key_cols: self.key_cols.clone(),
            null_eq: self.null_eq.clone(),
            seed: self.seed,
            record_mark_rows: self.record_mark_rows,
            single_partition: self.single_partition,
            store: RadixPartitionStore::new(
                schema,
                GRACE_PARTITIONS,
                ctx.budget.register_default_reservation(),
            ),
            hashes_buf: Vec::with_capacity(BATCH_SIZE),
            first_null_row: None,
            first_any_row: None,
        }))
    }
    fn finalize(
        &self,
        workers: Vec<Box<dyn WorkerSink>>,
        schema: &[LogicalType],
        ctx: &SinkContext<'_>,
        _: &dyn Executor,
        _: &dyn CancelToken,
        _: &mut dyn BatchSink,
    ) -> Result<Option<StageArtifact>, EngineError> {
        let mut merged: Vec<Vec<RadixBucket>> = (0..GRACE_PARTITIONS).map(|_| Vec::new()).collect();
        let (mut first_null, mut first_any) = (None, None);
        let mut in_mem_reservations = Vec::new();
        let mut flat_schema = schema.to_vec();
        let has_spill = ctx.budget.spill_io().is_some();
        for w in workers {
            if let Ok(mut gw) = w.into_any().downcast::<GracePartitionWorker>() {
                if has_spill {
                    gw.store.flush_in_memory_to_spill(Some(ctx.spilled_bytes))?;
                }
                if first_null.is_none() {
                    first_null = gw.first_null_row;
                }
                if first_any.is_none() {
                    first_any = gw.first_any_row;
                }
                flat_schema = gw.store.schema().to_vec();
                let (buckets, res) = gw.store.into_parts();
                for (dst, b) in merged.iter_mut().zip(buckets) {
                    if b.total_rows() > 0 {
                        dst.push(b);
                    }
                }
                if res.used() > 0 {
                    in_mem_reservations.push(res);
                }
            }
        }
        Ok(Some(StageArtifact::Custom(Arc::new(
            GracePartitionArtifact {
                schema: flat_schema,
                parts: SyncLock::new(merged),
                first_null_row: first_null,
                first_any_row: first_any,
                in_mem_reservations: SyncLock::new(in_mem_reservations),
            },
        ))))
    }
}

struct VecBatchSink<'a>(&'a mut VecDeque<OwnedBatch>);
impl BatchSink for VecBatchSink<'_> {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        if !batch.is_empty() {
            self.0.push_back(batch);
        }
        Ok(())
    }
}

struct GraceJoinState {
    left_parts: Vec<Vec<RadixBucket>>,
    right_parts: Vec<Vec<RadixBucket>>,
    mark_extra_null: Option<OwnedBatch>,
    mark_extra_p0_any: Option<OwnedBatch>,
    _in_mem_reservations: Vec<MemoryReservation>,
    next_part: usize,
    ready: VecDeque<OwnedBatch>,
    next_seq: u64,
}

struct GraceHashJoinSource {
    spec: JoinSpec,
    left_schema: Vec<LogicalType>,
    right_schema: Vec<LogicalType>,
    out_schema: Vec<LogicalType>,
    seed: u64,
    budget: Arc<BudgetPool>,
    budget_acct: Arc<dyn BudgetAccount>,
    state: SyncLock<GraceJoinState>,
}

fn drain_buckets(
    buckets: Vec<RadixBucket>,
    schema: &[LogicalType],
    acct: &Arc<dyn BudgetAccount>,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let mut out = Vec::new();
    for b in buckets {
        b.drain_batches_into(schema, Some(acct), |batch| {
            out.push(batch);
            Ok(())
        })?;
    }
    Ok(out)
}

fn drain_probe(
    mut step: impl FnMut(&mut Option<OwnedBatch>) -> Result<OpStatus, EngineError>,
    out: &mut VecDeque<OwnedBatch>,
) -> Result<(), EngineError> {
    loop {
        let mut produced = None;
        let st = step(&mut produced)?;
        if let Some(b) = produced
            && !b.is_empty()
        {
            out.push_back(b);
        }
        if st != OpStatus::HaveMoreOutput {
            return Ok(());
        }
    }
}

impl GraceHashJoinSource {
    fn drain_one_partition(
        &self,
        lp: Vec<RadixBucket>,
        rp: Vec<RadixBucket>,
        extra_right: Option<OwnedBatch>,
        out: &mut VecDeque<OwnedBatch>,
        cancel: &dyn CancelToken,
    ) -> Result<(), EngineError> {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let mut spec_no_df = self.spec.clone();
        spec_no_df.dynamic_filter.enabled = false;
        if rp.is_empty()
            && extra_right.is_none()
            && matches!(
                spec_no_df.kind,
                JoinKind::Inner | JoinKind::Semi | JoinKind::Right | JoinKind::RightDelim
            )
        {
            return Ok(());
        }
        let mut rp_batches = drain_buckets(rp, &self.right_schema, &self.budget_acct)?;
        if let Some(extra) = extra_right {
            rp_batches.push(extra);
        }
        if spec_no_df.kind != JoinKind::Mark {
            match JoinBuildArtifact::build_from_batches(
                &rp_batches,
                &self.right_schema,
                &spec_no_df,
                self.seed,
                &self.budget,
                None,
            ) {
                Ok(art) => {
                    drop(rp_batches);
                    let art = Arc::new(art);
                    let mut probe = HashJoinProbeOp::new(Arc::clone(&art))
                        .with_budget(Arc::clone(&self.budget_acct));
                    for b in lp {
                        b.drain_batches_into(&self.left_schema, Some(&self.budget_acct), |lb| {
                            if cancel.is_cancelled() {
                                return Err(EngineError::Cancelled);
                            }
                            let mut cur_in = Some(lb);
                            drain_probe(
                                |p| probe.execute_with_cancel(cur_in.take(), p, cancel),
                                out,
                            )
                        })?;
                    }
                    drain_probe(|p| probe.finish(p), out)?;
                    if matches!(spec_no_df.kind, JoinKind::Right | JoinKind::Full) {
                        let emit_src = HashJoinRightEmitSource::new(art, self.left_schema.clone())
                            .with_budget(Arc::clone(&self.budget_acct));
                        let mut cur = emit_src.new_cursor();
                        let mut b = VectorBatch::new_with_schema(&self.out_schema, 0);
                        while cur.next_batch(&mut b, cancel).map_err(EngineError::from)? {
                            if !b.is_empty() {
                                out.push_back(core::mem::replace(
                                    &mut b,
                                    VectorBatch::new_with_schema(&self.out_schema, 0),
                                ));
                            }
                        }
                    }
                    return Ok(());
                }
                Err(EngineError::OutOfMemory) => {}
                Err(e) => return Err(e),
            }
        }
        // Skewed or Mark partition: fall back to engine's horizontal chunk-sliced Grace join.
        let lp_batches = drain_buckets(lp, &self.left_schema, &self.budget_acct)?;
        let mut sink = VecBatchSink(out);
        let _ = hash_join_batches_into_sink(
            &lp_batches,
            &self.left_schema,
            &rp_batches,
            &self.right_schema,
            &spec_no_df,
            &self.budget,
            self.seed,
            &InlineExecutor,
            cancel,
            &mut sink,
        )?;
        Ok(())
    }
}

struct GraceHashJoinCursor<'a> {
    parent: &'a GraceHashJoinSource,
}

impl DynMorselCursor<'static> for GraceHashJoinCursor<'_> {
    fn next_batch(
        &mut self,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        if cancel.is_cancelled() {
            return Err(SourceError::new(
                "grace_join",
                SourceErrorKind::Cancelled,
                "join cancelled",
            ));
        }
        enum Next {
            Batch(OwnedBatch),
            Drain(Vec<RadixBucket>, Vec<RadixBucket>, Option<OwnedBatch>),
            Done,
        }
        loop {
            let next_work = self.parent.state.with(|st| {
                if let Some(mut b) = st.ready.pop_front() {
                    b.batch_seq = st.next_seq;
                    b.batch_sub_seq = 0;
                    st.next_seq += 1;
                    return Next::Batch(b);
                }
                while st.next_part < GRACE_PARTITIONS {
                    let p = st.next_part;
                    st.next_part += 1;
                    let lp = core::mem::take(&mut st.left_parts[p]);
                    let rp = core::mem::take(&mut st.right_parts[p]);
                    let extra_r = if p == 0 {
                        st.mark_extra_p0_any.take()
                    } else {
                        st.mark_extra_null.clone()
                    };
                    if !lp.is_empty() || !rp.is_empty() || extra_r.is_some() {
                        return Next::Drain(lp, rp, extra_r);
                    }
                }
                Next::Done
            });
            match next_work {
                Next::Batch(b) => {
                    *out = b;
                    return Ok(true);
                }
                Next::Done => return Ok(false),
                Next::Drain(lp, rp, extra_r) => {
                    let mut produced = VecDeque::new();
                    self.parent
                        .drain_one_partition(lp, rp, extra_r, &mut produced, cancel)
                        .map_err(|e| match e {
                            EngineError::Cancelled => SourceError::new(
                                "grace_join",
                                SourceErrorKind::Cancelled,
                                "join cancelled",
                            ),
                            EngineError::OutOfMemory => SourceError::new(
                                "grace_join",
                                SourceErrorKind::OutOfMemory,
                                "grace join memory budget exceeded",
                            ),
                            other => SourceError::new(
                                "grace_join",
                                SourceErrorKind::InvalidArgument,
                                alloc::format!("{other}"),
                            ),
                        })?;
                    if !produced.is_empty() {
                        self.parent.state.with(|st| st.ready.extend(produced));
                    }
                }
            }
        }
    }
}

impl DynMorselSource<'static> for GraceHashJoinSource {
    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &self.out_schema
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        1
    }
    fn new_cursor<'a>(&'a self) -> Box<dyn DynMorselCursor<'static> + 'a>
    where
        'static: 'a,
    {
        Box::new(GraceHashJoinCursor { parent: self })
    }
}

// ---------------------------------------------------------------------------
// DAG eligibility & multi-DF pushdown analysis
// ---------------------------------------------------------------------------

fn subtree_has_delim_get(plan: &PlanArena, id: PlanId, target_delim: u32) -> bool {
    let Some(node) = plan.node(id) else {
        return false;
    };
    if matches!(node.op, PlanOp::DelimGet { delim_id, .. } if delim_id == target_delim) {
        return true;
    }
    let mut found = false;
    node.op
        .for_each_child(|c| found |= subtree_has_delim_get(plan, c, target_delim));
    found
}

fn subtree_delim_gets_in_dag(
    plan: &PlanArena,
    id: PlanId,
    target_delim: u32,
    force_grace_join: bool,
) -> bool {
    let Some(node) = plan.node(id) else {
        return false;
    };
    if matches!(node.op, PlanOp::DelimGet { delim_id, .. } if delim_id == target_delim) {
        return true;
    }
    if !subtree_has_delim_get(plan, id, target_delim) {
        return true;
    }
    if !can_lower_to_dag(plan, id, force_grace_join) {
        return false;
    }
    let mut ok = true;
    node.op.for_each_child(|c| {
        ok &= subtree_delim_gets_in_dag(plan, c, target_delim, force_grace_join)
    });
    ok
}

fn can_lower_to_dag(plan: &PlanArena, id: PlanId, force_grace_join: bool) -> bool {
    let Some(node) = plan.node(id) else {
        return false;
    };
    match &node.op {
        PlanOp::Scan { .. }
        | PlanOp::Values { .. }
        | PlanOp::Filter { .. }
        | PlanOp::Project { .. }
        | PlanOp::Sort { .. }
        | PlanOp::TopK { .. }
        | PlanOp::Window { .. }
        | PlanOp::Limit { .. }
        | PlanOp::Unnest { .. }
        | PlanOp::Describe { .. }
        | PlanOp::Unpivot { .. } => true,
        PlanOp::HashAggregate { spec, .. } => {
            !spec.aggs.iter().any(|a| {
                matches!(
                    a,
                    AggOp::CountDistinct(_) | AggOp::SumDistinct(_) | AggOp::AvgDistinct(_)
                )
            }) || single_distinct_agg_col(spec).is_some()
        }
        PlanOp::Distinct { on_cols, .. } => on_cols.is_empty() && !node.output_schema.is_empty(),
        PlanOp::HashJoin { spec, .. } => !spec.left_keys.is_empty(),
        PlanOp::DelimJoin {
            right,
            spec,
            delim_id,
            ..
        } => {
            !spec.left_keys.is_empty()
                && subtree_delim_gets_in_dag(plan, *right, *delim_id, force_grace_join)
        }
        PlanOp::SetOp {
            kind: SetOpKind::Union,
            left,
            right,
            ..
        } => {
            let (Some(ln), Some(rn)) = (plan.node(*left), plan.node(*right)) else {
                return false;
            };
            !ln.output_schema.is_empty()
                && ln.output_schema == rn.output_schema
                && (node.output_schema.is_empty() || ln.output_schema == node.output_schema)
        }
        PlanOp::JqVm {
            input,
            program,
            passthrough_cols,
            input_col,
        } => {
            let in_cols = plan.node(*input).map_or(0, |n| n.output_schema.len());
            *input_col < in_cols
                && (in_cols == 1 || !passthrough_cols.is_empty())
                && (!passthrough_cols.is_empty() || node.output_schema.len() == 1)
                && is_pure_jq_vm_program(program)
        }
        _ => false,
    }
}

fn can_push_df(plan: &PlanArena, left: PlanId, spec: &JoinSpec, force_grace: bool) -> bool {
    !force_grace
        && spec.dynamic_filter.enabled
        && matches!(spec.kind, JoinKind::Inner | JoinKind::Semi)
        && !spec.key_null_eq(0)
        && find_df_scan_col(plan, left, spec.left_keys[0], force_grace) == Some(spec.left_keys[0])
}

fn find_df_scan_col(
    plan: &PlanArena,
    id: PlanId,
    probe_col: usize,
    force_grace: bool,
) -> Option<usize> {
    let node = plan.node(id)?;
    match &node.op {
        PlanOp::Scan { limit: None, .. } => {
            (probe_col < node.output_schema.len()).then_some(probe_col)
        }
        PlanOp::Filter { input, .. } => find_df_scan_col(plan, *input, probe_col, force_grace),
        PlanOp::Project { input, exprs } => {
            let ExprNode::Col(ColId(c)) = plan.exprs().node(*exprs.get(probe_col)?)? else {
                return None;
            };
            find_df_scan_col(plan, *input, c as usize, force_grace)
        }
        PlanOp::HashJoin { left, spec, .. } if !force_grace && !spec.left_keys.is_empty() => {
            if plan
                .node(*left)
                .is_none_or(|ln| probe_col >= ln.output_schema.len())
            {
                return None;
            }
            find_df_scan_col(plan, *left, probe_col, force_grace)
        }
        _ => None,
    }
}

fn subtree_has_hash_join(plan: &PlanArena, id: PlanId) -> bool {
    let Some(node) = plan.node(id) else {
        return false;
    };
    if matches!(node.op, PlanOp::HashJoin { .. } | PlanOp::DelimJoin { .. }) {
        return true;
    }
    let mut found = false;
    node.op
        .for_each_child(|c| found |= subtree_has_hash_join(plan, c));
    found
}

fn is_embed_passthrough_project(
    plan: &PlanArena,
    input: PlanId,
    exprs: &[ExprId],
    out_names: &[String],
) -> bool {
    exprs.len() == 1
        && matches!(plan.exprs().node(exprs[0]), Some(ExprNode::Col(ColId(0))))
        && out_names.len() == 1
        && out_names[0] == "value"
        && matches!(plan.node(input).map(|n| &n.op), Some(PlanOp::Embed { .. }))
}

fn is_count_star_only(spec: &AggregateSpec) -> bool {
    spec.group_by.is_empty()
        && spec.grouping_sets.is_empty()
        && !spec.aggs.is_empty()
        && spec.aggs.iter().all(|a| matches!(a, AggOp::CountStar))
}

impl ExecState<'_> {
    fn record_op_with_spill(
        &mut self,
        name: &'static str,
        rows_in: u64,
        out: &[OwnedBatch],
        t0: u64,
        spilled_bytes: u64,
    ) {
        self.profile_ops.push(OperatorProfile {
            name,
            rows_in,
            rows_out: count_rows(out),
            batches: out.len() as u64,
            time_ns: self.clock.now_ns().saturating_sub(t0),
            peak_mem_bytes: self.budget.peak(),
            spilled_bytes,
        });
    }

    fn exec_node_into_sink(
        &mut self,
        plan: &PlanArena,
        id: PlanId,
        sink: &mut dyn BatchSink,
    ) -> Result<(Vec<String>, Vec<LogicalType>), QueryError> {
        struct EmitTrackSink<'a> {
            inner: &'a mut dyn BatchSink,
            emitted_any: bool,
        }
        impl BatchSink for EmitTrackSink<'_> {
            fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
                if !batch.is_empty() {
                    self.emitted_any = true;
                }
                self.inner.push_batch(batch)
            }
            fn finish(&mut self) -> Result<(), EngineError> {
                self.inner.finish()
            }
        }
        check_cancel(self.cancel)?;
        let prev = self.force_grace_join;
        let mut use_dag = can_lower_to_dag(plan, id, self.force_grace_join);
        let mut tracked = EmitTrackSink {
            inner: sink,
            emitted_any: false,
        };
        let res = loop {
            if use_dag {
                match self.exec_dag_into_sink(plan, id, &mut tracked) {
                    Ok(meta) => break Ok(meta),
                    Err(QueryError::Engine(EngineError::OutOfMemory))
                        if !tracked.emitted_any
                            && !self.force_grace_join
                            && self.budget.spill_io().is_some()
                            && subtree_has_hash_join(plan, id) =>
                    {
                        self.force_grace_join = true;
                        use_dag = can_lower_to_dag(plan, id, true);
                        continue;
                    }
                    Err(e) => break Err(e),
                }
            }
            let (names, schema, batches) = self.eval_node_recursive(plan, id)?;
            for b in batches {
                tracked.push_batch(b)?;
            }
            tracked.finish()?;
            break Ok((names, schema));
        };
        self.force_grace_join = prev;
        res
    }

    fn eval_node(&mut self, plan: &PlanArena, id: PlanId) -> Result<EvalOut, QueryError> {
        check_cancel(self.cancel)?;
        if can_lower_to_dag(plan, id, self.force_grace_join) {
            let mut collect = make_collect_sink(&self.budget);
            let (names, expected_schema) = self.exec_node_into_sink(plan, id, &mut collect)?;
            let batches = collect.into_batches();
            return Ok((
                names,
                infer_batch_schema(&batches, &expected_schema),
                batches,
            ));
        }
        self.eval_node_recursive(plan, id)
    }

    fn exec_dag_into_sink(
        &mut self,
        plan: &PlanArena,
        id: PlanId,
        sink: &mut dyn BatchSink,
    ) -> Result<(Vec<String>, Vec<LogicalType>), QueryError> {
        let cfg = EngineConfig {
            budget_pool: Some(Arc::clone(&self.budget)),
            ..self.engine.options_ref().engine.clone()
        };
        let mut dag = DagBuilder::new(cfg, Arc::new(plan.exprs().clone()));
        let lowered = self.lower_dag_node(plan, id, &mut dag, Vec::new(), false)?;
        let (out_sid, names, expected_schema) = dag.commit_lowered(lowered);
        let graph = dag.graph.with_output_stage(out_sid);
        let src_refs: Vec<&dyn DynMorselSource<'static>> =
            dag.sources.iter().map(Box::as_ref).collect();
        let (_, prof) =
            graph.execute_dag_into_sink(&src_refs, self.exec, self.cancel, self.clock, sink)?;
        self.profile_ops.extend(prof.ops);
        Ok((names, expected_schema))
    }

    fn lower_open(
        &mut self,
        plan: &PlanArena,
        child: PlanId,
        dag: &mut DagBuilder,
        dialect: EvalDialect,
        zero_col: bool,
    ) -> Result<OpenStage, QueryError> {
        let st = self
            .lower_dag_node(plan, child, dag, Vec::new(), zero_col)?
            .into_open(dialect);
        if st.dialect == dialect {
            return Ok(st);
        }
        let (id, names, schema) = dag.commit_lowered(Lowered::Open(st));
        Ok(Lowered::Stage { id, names, schema }.into_open(dialect))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_hash_join_stage(
        dag: &mut DagBuilder,
        mut probe_st: OpenStage,
        build_sid: StageId,
        left_schema: Vec<LogicalType>,
        kind: JoinKind,
        dialect: EvalDialect,
        out_names: Vec<String>,
        out_schema: Vec<LogicalType>,
    ) -> OpenStage {
        if !probe_st.deps.contains(&build_sid) {
            probe_st.deps.push(build_sid);
        }
        probe_st
            .ops
            .push(OpenOp::Artifact(Arc::new(move |arts, bud| {
                Ok(Box::new(
                    HashJoinProbeOp::new(join_artifact(arts, build_sid)?)
                        .with_budget(Arc::clone(bud)),
                ))
            })));
        (probe_st.names, probe_st.schema) = (out_names.clone(), out_schema.clone());
        if !matches!(kind, JoinKind::Right | JoinKind::Full) {
            return probe_st;
        }
        let probe_sid = dag.commit_open(probe_st, Sink::Collect);
        let right_emit_sid = dag.graph.add_artifact_source_stage(
            vec![build_sid, probe_sid],
            Arc::new(move |arts, bud| {
                Ok(Box::new(
                    HashJoinRightEmitSource::new(
                        join_artifact(arts, build_sid)?,
                        left_schema.clone(),
                    )
                    .with_budget(Arc::clone(bud)),
                ))
            }),
            PipelineStage::new()
                .with_dialect(dialect)
                .with_output_schema(out_schema.clone()),
        );
        OpenStage::new(
            OpenInput::UpstreamBatches(vec![probe_sid, right_emit_sid]),
            Vec::new(),
            dialect,
            out_names,
            out_schema,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_grace_join_stage(
        &self,
        dag: &mut DagBuilder,
        left_open: OpenStage,
        right_open: OpenStage,
        spec: &JoinSpec,
        dialect: EvalDialect,
        out_names: Vec<String>,
        out_schema: Vec<LogicalType>,
    ) -> Lowered {
        let left_schema = left_open.schema.clone();
        let right_schema = right_open.schema.clone();
        let seed = self.seed();
        // Multi-key or residual `Mark` joins need cross-partition 3VL evaluation over full build
        // state (e.g. `(1, NULL) IN ((1, 2))` -> NULL); spill all rows to partition 0 instead of
        // hash-splitting partial NULLs across partitions.
        let single_partition =
            spec.kind == JoinKind::Mark && (spec.left_keys.len() > 1 || spec.has_residual());
        let l_sink = Arc::new(GracePartitionSink {
            key_cols: spec.left_keys.clone(),
            null_eq: spec.null_eq.clone(),
            seed,
            record_mark_rows: false,
            single_partition,
        });
        let r_sink = Arc::new(GracePartitionSink {
            key_cols: spec.right_keys.clone(),
            null_eq: spec.null_eq.clone(),
            seed,
            record_mark_rows: spec.kind == JoinKind::Mark,
            single_partition,
        });
        let left_sid = dag.commit_open(left_open, Sink::Custom(l_sink));
        let right_sid = dag.commit_open(right_open, Sink::Custom(r_sink));
        let spec_c = spec.clone();
        let out_sc_c = out_schema.clone();
        let budget = Arc::clone(&self.budget);
        let make_src: ExecArtifactSourceFactory = Arc::new(move |arts, acct| {
            let la = arts
                .custom::<GracePartitionArtifact>(left_sid)
                .ok_or(EngineError::InvalidPlan("missing grace join left artifact"))?;
            let ra = arts.custom::<GracePartitionArtifact>(right_sid).ok_or(
                EngineError::InvalidPlan("missing grace join right artifact"),
            )?;
            let left_parts = la.parts.with(core::mem::take);
            let right_parts = ra.parts.with(core::mem::take);
            let mut in_mem_reservations = la.in_mem_reservations.with(core::mem::take);
            in_mem_reservations.extend(ra.in_mem_reservations.with(core::mem::take));
            let mark_split = spec_c.kind == JoinKind::Mark && !single_partition;
            let mark_extra_null = mark_split.then(|| ra.first_null_row.clone()).flatten();
            // Propagate `global_build_non_empty` into partition 0 so `NULL IN (non-empty)`
            // evaluates to `NULL` even when all build keys hashed to partitions `1..15`.
            let mark_extra_p0_any = (mark_split
                && mark_extra_null.is_none()
                && right_parts.first().is_some_and(Vec::is_empty))
            .then(|| ra.first_any_row.clone())
            .flatten();
            Ok(Box::new(GraceHashJoinSource {
                spec: spec_c.clone(),
                left_schema: if la.schema.is_empty() {
                    left_schema.clone()
                } else {
                    la.schema.clone()
                },
                right_schema: if ra.schema.is_empty() {
                    right_schema.clone()
                } else {
                    ra.schema.clone()
                },
                out_schema: out_sc_c.clone(),
                seed,
                budget: Arc::clone(&budget),
                budget_acct: Arc::clone(acct),
                state: SyncLock::new(GraceJoinState {
                    left_parts,
                    right_parts,
                    mark_extra_null,
                    mark_extra_p0_any,
                    _in_mem_reservations: in_mem_reservations,
                    next_part: 0,
                    ready: VecDeque::new(),
                    next_seq: 0,
                }),
            }))
        });
        Lowered::Open(OpenStage::new(
            OpenInput::ArtifactSource(vec![left_sid, right_sid], make_src),
            Vec::new(),
            dialect,
            out_names,
            out_schema,
        ))
    }

    fn lower_scan_node(
        &mut self,
        plan: &PlanArena,
        id: PlanId,
        dag: &mut DagBuilder,
        pending_dfs: Vec<PendingDynFilter>,
        zero_col_scan: bool,
        text_hints: Vec<(usize, TextSearchHint)>,
    ) -> Result<Lowered, QueryError> {
        check_cancel(self.cancel)?;
        let node = plan
            .node(id)
            .ok_or_else(|| invalid_plan("PlanId out of bounds"))?;
        let dialect = node.dialect;
        let PlanOp::Scan {
            source,
            projection,
            pushed_predicates,
            limit,
        } = &node.op
        else {
            return Err(invalid_plan("expected PlanOp::Scan"));
        };
        let src = self
            .engine
            .resolve_source(source)
            .ok_or_else(|| invalid_plan("scan source not registered"))?;
        let active_dfs: Vec<PendingDynFilter> = if limit.is_none() {
            pending_dfs
                .into_iter()
                .filter(|pdf| pdf.probe_col < node.output_schema.len())
                .collect()
        } else {
            Vec::new()
        };
        let eff_proj: Option<&[usize]> = if zero_col_scan
            && pushed_predicates.is_empty()
            && active_dfs.is_empty()
            && text_hints.is_empty()
        {
            Some(&[])
        } else {
            projection.as_deref()
        };
        let mut deps = Vec::with_capacity(active_dfs.len());
        let mut slots = Vec::with_capacity(active_dfs.len());
        for pdf in active_dfs {
            if !deps.contains(&pdf.build_sid) {
                deps.push(pdf.build_sid);
            }
            slots.push(pdf.slot);
        }
        let mut slot_iter = slots.into_iter();
        let first_slot = slot_iter.next();
        let extra_slots: Vec<Arc<DynamicFilterSlot>> = slot_iter.collect();
        let point_lookup = pushed_predicates.iter().find_map(|sp| match &sp.op {
            PredicateOp::Cmp(CmpOp::Eq, val) if !val.is_null_or_absent() => {
                let orig_col = eff_proj.map_or(Some(sp.col), |p| p.get(sp.col).copied())?;
                Some((orig_col, val.clone()))
            }
            _ => None,
        });
        let hint = ScanHint {
            limit: *limit,
            point_lookup,
            text_hints: if limit.is_none() {
                text_hints
            } else {
                Vec::new()
            },
        };
        let morsel_src = src.open_source_with_hint(
            eff_proj,
            pushed_predicates,
            first_slot,
            Some(Arc::clone(&self.budget) as Arc<dyn BudgetAccount>),
            &hint,
            self.exec,
            self.cancel,
        )?;
        let morsel_src = wrap_extra_dynamic_filters(morsel_src, extra_slots);
        let schema = if eff_proj == Some(&[]) {
            Vec::new()
        } else {
            node.output_schema.clone()
        };
        let src_idx = dag.push_source(morsel_src);
        let open = OpenStage::new(
            OpenInput::External(src_idx),
            deps,
            dialect,
            node.output_names.clone(),
            schema.clone(),
        );
        if let Some(lim) = *limit {
            let id = dag.commit_open(open, Sink::Custom(Arc::new(LimitSink::new(lim))));
            Ok(Lowered::Stage {
                id,
                names: node.output_names.clone(),
                schema,
            })
        } else {
            Ok(Lowered::Open(open))
        }
    }

    fn lower_dag_node(
        &mut self,
        plan: &PlanArena,
        id: PlanId,
        dag: &mut DagBuilder,
        pending_dfs: Vec<PendingDynFilter>,
        zero_col_scan: bool,
    ) -> Result<Lowered, QueryError> {
        check_cancel(self.cancel)?;
        let node = plan
            .node(id)
            .ok_or_else(|| invalid_plan("PlanId out of bounds"))?;
        let dialect = node.dialect;

        if let PlanOp::DelimGet { delim_id, .. } = &node.op
            && let Some((dsid, dschema)) = dag.delim_stages.get(delim_id).cloned()
        {
            return Ok(Lowered::Stage {
                id: dsid,
                names: node.output_names.clone(),
                schema: if node.output_schema.is_empty() {
                    dschema
                } else {
                    node.output_schema.clone()
                },
            });
        }

        if !can_lower_to_dag(plan, id, self.force_grace_join) {
            let (names, schema, batches) = self.eval_node_recursive(plan, id)?;
            return Ok(dag.open_batches(batches, dialect, names, schema));
        }

        match &node.op {
            PlanOp::Values { rows } => {
                let dummy = make_batch(Vec::new(), 1);
                let mut eval_rows = Vec::with_capacity(rows.len());
                for r in rows {
                    check_cancel(self.cancel)?;
                    let vals = r
                        .iter()
                        .map(|&eid| {
                            Ok::<_, EngineError>(
                                eval_expr_arena(&dummy, plan.exprs(), eid, dialect)?
                                    .slice_row_typed_scalar(0),
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    eval_rows.push(vals);
                }
                let batches = rows_to_batch(&node.output_schema, &eval_rows)?;
                Ok(dag.open_batches(
                    batches,
                    dialect,
                    node.output_names.clone(),
                    node.output_schema.clone(),
                ))
            }
            PlanOp::Describe { input } => {
                let in_node = plan
                    .node(*input)
                    .ok_or_else(|| invalid_plan("missing DESCRIBE input"))?;
                let rows: Vec<_> = in_node
                    .output_schema
                    .iter()
                    .enumerate()
                    .map(|(i, ty)| {
                        vec![
                            ScalarValue::Utf8(col_name(&in_node.output_names, i)),
                            ScalarValue::Utf8(format_logical_type(ty)),
                            ScalarValue::Utf8(String::from("YES")),
                        ]
                    })
                    .collect();
                let batches = rows_to_batch(&node.output_schema, &rows)?;
                Ok(dag.open_batches(
                    batches,
                    dialect,
                    node.output_names.clone(),
                    node.output_schema.clone(),
                ))
            }
            PlanOp::Unpivot {
                input,
                value_cols,
                value_col_names,
                name_col,
                value_col,
                include_nulls,
            } => {
                let in_low = self.lower_dag_node(plan, *input, dag, Vec::new(), false)?;
                let (in_sid, in_names, in_schema) = dag.commit_lowered(in_low);
                let keep: Vec<usize> = (0..in_schema.len())
                    .filter(|i| !value_cols.contains(i))
                    .collect();
                let mut comp_names: Vec<_> = keep.iter().map(|&i| col_name(&in_names, i)).collect();
                comp_names.extend([name_col.clone(), value_col.clone()]);
                let mut out_schema = project_schema(&in_schema, &keep);
                out_schema.push(LogicalType::Utf8);
                let val_ty = node
                    .output_schema
                    .last()
                    .cloned()
                    .or_else(|| value_cols.first().and_then(|&c| in_schema.get(c)).cloned())
                    .unwrap_or(LogicalType::Variant);
                out_schema.push(val_ty.clone());
                let out_names = pick_names(&node.output_names, &comp_names, out_schema.len());
                if value_cols.is_empty() {
                    return Ok(dag.open_batches(Vec::new(), dialect, out_names, out_schema));
                }
                let mut branches = Vec::with_capacity(value_cols.len());
                for (vi, &vc) in value_cols.iter().enumerate() {
                    let mut ba = ExprArena::new();
                    let filt = (!include_nulls).then(|| {
                        let c = ba.col(ColId(vc as u32));
                        ba.unary(UnaryOp::IsNotNull, c)
                    });
                    let mut proj: Vec<ExprId> =
                        keep.iter().map(|&k| ba.col(ColId(k as u32))).collect();
                    proj.push(ba.lit_expr(ScalarValue::Utf8(value_col_names[vi].clone())));
                    let vcol = ba.col(ColId(vc as u32));
                    proj.push(if in_schema.get(vc) != Some(&val_ty) {
                        ba.cast(vcol, val_ty.clone())
                    } else {
                        vcol
                    });
                    let ba = Arc::new(ba);
                    let mut st = OpenStage::new(
                        OpenInput::UpstreamBatches(vec![in_sid]),
                        Vec::new(),
                        dialect,
                        out_names.clone(),
                        out_schema.clone(),
                    );
                    if let Some(fid) = filt {
                        st.filter = Some((Arc::clone(&ba), fid));
                    }
                    st.project = Some((ba, proj));
                    branches.push(dag.commit_open(st, Sink::Collect));
                }
                Ok(Lowered::Open(OpenStage::new(
                    OpenInput::UpstreamBatches(branches),
                    Vec::new(),
                    dialect,
                    out_names,
                    out_schema,
                )))
            }
            PlanOp::Scan { .. } => {
                self.lower_scan_node(plan, id, dag, pending_dfs, zero_col_scan, Vec::new())
            }
            PlanOp::Filter { input, predicate } => {
                let mut st = if let Some(in_node) = plan.node(*input)
                    && let PlanOp::Scan {
                        projection,
                        limit: None,
                        ..
                    } = &in_node.op
                {
                    let mut text_hints = Vec::new();
                    extract_text_hints(
                        plan.exprs(),
                        *predicate,
                        projection.as_deref(),
                        &mut text_hints,
                    );
                    self.lower_scan_node(plan, *input, dag, pending_dfs, false, text_hints)?
                        .into_open(dialect)
                } else {
                    self.lower_dag_node(plan, *input, dag, pending_dfs, false)?
                        .into_open(dialect)
                };
                if st.filter.is_none()
                    && st.project.is_none()
                    && st.ops.is_empty()
                    && st.dialect == dialect
                {
                    st.filter = Some((Arc::clone(&dag.exprs), *predicate));
                } else {
                    let (arena, pred) = (Arc::clone(&dag.exprs), *predicate);
                    st.ops.push(OpenOp::Plain(Arc::new(move || {
                        Box::new(FilterOp::from_arena((*arena).clone(), pred, dialect))
                    })));
                }
                st.names = pick_names(&node.output_names, &st.names, st.schema.len());
                Ok(Lowered::Open(st))
            }
            PlanOp::Project { input, exprs } => {
                if is_embed_passthrough_project(plan, *input, exprs, &node.output_names) {
                    return self.lower_dag_node(plan, *input, dag, Vec::new(), false);
                }
                let child_dfs: Vec<PendingDynFilter> = pending_dfs
                    .into_iter()
                    .filter_map(|mut pdf| {
                        let ExprNode::Col(ColId(c)) =
                            plan.exprs().node(*exprs.get(pdf.probe_col)?)?
                        else {
                            return None;
                        };
                        pdf.probe_col = c as usize;
                        Some(pdf)
                    })
                    .collect();
                let mut st = self
                    .lower_dag_node(plan, *input, dag, child_dfs, false)?
                    .into_open(dialect);
                if st.project.is_none() && st.ops.is_empty() && st.dialect == dialect {
                    st.project = Some((Arc::clone(&dag.exprs), exprs.clone()));
                } else {
                    let (arena, ex) = (Arc::clone(&dag.exprs), exprs.clone());
                    st.ops.push(OpenOp::Plain(Arc::new(move || {
                        Box::new(ProjectOp::from_arena((*arena).clone(), ex.clone(), dialect))
                    })));
                }
                (st.names, st.schema) = (node.output_names.clone(), node.output_schema.clone());
                Ok(Lowered::Open(st))
            }
            PlanOp::HashAggregate { input, spec } if single_distinct_agg_col(spec).is_some() => {
                let d_col = single_distinct_agg_col(spec).unwrap();
                let st = self.lower_open(plan, *input, dag, dialect, false)?;
                let mut gb1 = spec.group_by.clone();
                gb1.push(d_col);
                let dedup_schema = project_schema(&st.schema, &gb1);
                let s1_id =
                    dag.commit_open(st, Sink::HashAggregate(AggregateSpec::new(gb1, Vec::new())));
                let g_len = spec.group_by.len();
                let aggs2 = spec
                    .aggs
                    .iter()
                    .map(|a| match *a {
                        AggOp::CountDistinct(_) => AggOp::Count(g_len),
                        AggOp::SumDistinct(_) => AggOp::Sum(g_len),
                        AggOp::AvgDistinct(_) => AggOp::Avg(g_len),
                        AggOp::Min(_) => AggOp::Min(g_len),
                        AggOp::Max(_) => AggOp::Max(g_len),
                        other => other,
                    })
                    .collect();
                let s2_open = Lowered::Stage {
                    id: s1_id,
                    names: Vec::new(),
                    schema: dedup_schema,
                }
                .into_open(dialect);
                let id = dag.commit_open(
                    s2_open,
                    Sink::HashAggregate(AggregateSpec::new((0..g_len).collect(), aggs2)),
                );
                Ok(Lowered::Stage {
                    id,
                    names: node.output_names.clone(),
                    schema: node.output_schema.clone(),
                })
            }
            PlanOp::HashAggregate { input, .. }
            | PlanOp::Distinct { input, .. }
            | PlanOp::Sort { input, .. }
            | PlanOp::TopK { input, .. }
            | PlanOp::Window { input, .. }
            | PlanOp::Limit { input, .. } => {
                let mut zero_col = false;
                if let PlanOp::HashAggregate { spec, .. } = &node.op
                    && is_count_star_only(spec)
                    && let Some(PlanOp::Scan {
                        source,
                        pushed_predicates,
                        limit,
                        ..
                    }) = plan.node(*input).map(|n| &n.op)
                    && pushed_predicates.is_empty()
                {
                    if let Some(cnt) = self
                        .engine
                        .resolve_source(source)
                        .and_then(|s| s.exact_row_count())
                        .map(|c| limit.map_or(c, |l| c.min(l as u64)))
                        .and_then(|c| i64::try_from(c).ok())
                    {
                        let cols = (0..spec.aggs.len())
                            .map(|_| {
                                ColumnVector::new(
                                    LogicalType::Int64,
                                    ColumnData::FlatI64(vec![cnt]),
                                )
                            })
                            .collect();
                        return Ok(dag.open_batches(
                            vec![make_batch(cols, 1)],
                            dialect,
                            node.output_names.clone(),
                            node.output_schema.clone(),
                        ));
                    }
                    zero_col = true;
                }
                let st = self.lower_open(plan, *input, dag, dialect, zero_col)?;
                let (names, schema) = if matches!(
                    node.op,
                    PlanOp::HashAggregate { .. } | PlanOp::Window { .. }
                ) {
                    (node.output_names.clone(), node.output_schema.clone())
                } else {
                    (
                        pick_names(&node.output_names, &st.names, st.schema.len()),
                        st.schema.clone(),
                    )
                };
                let sink = match &node.op {
                    PlanOp::HashAggregate { spec, .. } => Sink::HashAggregate(spec.clone()),
                    PlanOp::Distinct { .. } => Sink::HashAggregate(AggregateSpec::new(
                        (0..st.schema.len()).collect(),
                        Vec::new(),
                    )),
                    PlanOp::Sort { keys, .. } => Sink::Sort(keys.clone()),
                    PlanOp::TopK { keys, limit, .. } => Sink::TopK {
                        keys: keys.clone(),
                        limit: *limit,
                    },
                    PlanOp::Window { spec, .. } => Sink::Window(spec.clone()),
                    PlanOp::Limit { limit, offset, .. } => {
                        Sink::Custom(Arc::new(LimitSink::with_offset(*limit, *offset)))
                    }
                    _ => unreachable!(),
                };
                let id = dag.commit_open(st, sink);
                Ok(Lowered::Stage { id, names, schema })
            }
            PlanOp::HashJoin { left, right, spec } => {
                if self.force_grace_join {
                    let l_open = self.lower_open(plan, *left, dag, dialect, false)?;
                    let r_open = self.lower_open(plan, *right, dag, dialect, false)?;
                    return Ok(self.lower_grace_join_stage(
                        dag,
                        l_open,
                        r_open,
                        spec,
                        dialect,
                        node.output_names.clone(),
                        node.output_schema.clone(),
                    ));
                }
                let df_slot = can_push_df(plan, *left, spec, self.force_grace_join)
                    .then(|| Arc::new(DynamicFilterSlot::new()));
                let r_st = self.lower_open(plan, *right, dag, dialect, false)?;
                let mut build_sink = HashJoinBuildSink::new(spec.clone());
                if let Some(slot) = &df_slot {
                    build_sink = build_sink.with_dynamic_filter_slot(Arc::clone(slot));
                }
                let build_sid = dag.commit_open(r_st, Sink::Custom(Arc::new(build_sink)));
                let mut left_dfs: Vec<PendingDynFilter> = pending_dfs
                    .into_iter()
                    .filter(|pdf| {
                        plan.node(*left)
                            .is_some_and(|ln| pdf.probe_col < ln.output_schema.len())
                    })
                    .collect();
                if let Some(slot) = df_slot {
                    left_dfs.push(PendingDynFilter {
                        slot,
                        build_sid,
                        probe_col: spec.left_keys[0],
                    });
                }
                let l_low = self.lower_dag_node(plan, *left, dag, left_dfs, false)?;
                let left_schema = l_low.schema().to_vec();
                let probe_st = l_low.into_open(dialect);
                Ok(Lowered::Open(Self::finish_hash_join_stage(
                    dag,
                    probe_st,
                    build_sid,
                    left_schema,
                    spec.kind,
                    dialect,
                    node.output_names.clone(),
                    node.output_schema.clone(),
                )))
            }
            PlanOp::DelimJoin {
                left,
                right,
                spec,
                delim_id,
                delim_cols,
                agg_null_defaults,
            } => {
                // Stage 1: Materialize `left` into a spillable `BatchSpool` shared by both the
                // distinct-delim aggregate and the final join probe.
                let l_low = self.lower_dag_node(plan, *left, dag, Vec::new(), false)?;
                let (left_sid, _, left_schema) = dag.commit_lowered(l_low);

                // Stage 2: Distinct `delim_cols` from `left_sid` into a spillable `BatchSpool`.
                let d_schema = project_schema(&left_schema, delim_cols);
                let delim_sid = if delim_cols.is_empty() {
                    let empty = dag.open_batches(Vec::new(), dialect, Vec::new(), d_schema.clone());
                    dag.commit_lowered(empty).0
                } else {
                    let d_open = OpenStage::new(
                        OpenInput::UpstreamBatches(vec![left_sid]),
                        Vec::new(),
                        dialect,
                        Vec::new(),
                        left_schema.clone(),
                    );
                    dag.commit_open(
                        d_open,
                        Sink::HashAggregate(AggregateSpec::new(delim_cols.clone(), Vec::new())),
                    )
                };

                // Stage 3: Lower `right` with `DelimGet { delim_id }` bound to `delim_sid`.
                let prev_delim = dag.delim_stages.insert(*delim_id, (delim_sid, d_schema));
                let r_low_res = self.lower_dag_node(plan, *right, dag, Vec::new(), false);
                match prev_delim {
                    Some(old) => {
                        dag.delim_stages.insert(*delim_id, old);
                    }
                    None => {
                        dag.delim_stages.remove(delim_id);
                    }
                }
                let r_low = r_low_res?;

                // Stage 4: Join `left_sid` (probe) with `right` (build).
                let l_open = OpenStage::new(
                    OpenInput::UpstreamBatches(vec![left_sid]),
                    Vec::new(),
                    dialect,
                    Vec::new(),
                    left_schema.clone(),
                );
                let r_open = r_low.into_open(dialect);
                let mut out_stage = if self.force_grace_join {
                    self.lower_grace_join_stage(
                        dag,
                        l_open,
                        r_open,
                        spec,
                        dialect,
                        node.output_names.clone(),
                        node.output_schema.clone(),
                    )
                    .into_open(dialect)
                } else {
                    let build_sid = dag.commit_open(
                        r_open,
                        Sink::Custom(Arc::new(HashJoinBuildSink::new(spec.clone()))),
                    );
                    Self::finish_hash_join_stage(
                        dag,
                        l_open,
                        build_sid,
                        left_schema.clone(),
                        spec.kind,
                        dialect,
                        node.output_names.clone(),
                        node.output_schema.clone(),
                    )
                };

                // Stage 5: Optional streaming `agg_null_defaults` replacement for unmatched groups.
                if !agg_null_defaults.is_empty() {
                    let match_col = node
                        .output_names
                        .get(left_schema.len()..)
                        .and_then(|rn| rn.iter().rposition(|n| n == "_delim_match"))
                        .map(|p| left_schema.len() + p);
                    let defs = agg_null_defaults.clone();
                    out_stage.ops.push(OpenOp::Plain(Arc::new(move || {
                        Box::new(NullDefaultsOp {
                            defaults: defs.clone(),
                            match_col,
                        })
                    })));
                }
                Ok(Lowered::Open(out_stage))
            }
            PlanOp::SetOp {
                kind: SetOpKind::Union,
                all,
                left,
                right,
            } => {
                let (l_sid, l_names, l_schema) = {
                    let l = self.lower_dag_node(plan, *left, dag, Vec::new(), false)?;
                    dag.commit_lowered(l)
                };
                let r_low = self.lower_dag_node(plan, *right, dag, Vec::new(), false)?;
                let (r_sid, _, _) = dag.commit_lowered(r_low);
                let names = if node.output_names.is_empty() {
                    l_names
                } else {
                    node.output_names.clone()
                };
                let schema = if node.output_schema.len() == l_schema.len() {
                    node.output_schema.clone()
                } else {
                    l_schema
                };
                let open = OpenStage::new(
                    OpenInput::UpstreamBatches(vec![l_sid, r_sid]),
                    Vec::new(),
                    dialect,
                    names.clone(),
                    schema.clone(),
                );
                if *all {
                    Ok(Lowered::Open(open))
                } else {
                    let id = dag.commit_open(
                        open,
                        Sink::HashAggregate(AggregateSpec::new(
                            (0..schema.len()).collect(),
                            Vec::new(),
                        )),
                    );
                    Ok(Lowered::Stage { id, names, schema })
                }
            }
            PlanOp::Unnest {
                input,
                col,
                with_ordinality,
                outer,
            } => {
                let mut st = self.lower_open(plan, *input, dag, dialect, false)?;
                let standalone = node.output_schema.len() == 1 + usize::from(*with_ordinality)
                    && st.schema.len() == 1;
                let (c, wo, out_f, os) =
                    (*col, *with_ordinality, *outer, node.output_schema.clone());
                st.ops.push(OpenOp::Plain(Arc::new(move || {
                    Box::new(UnnestOp {
                        col: c,
                        with_ordinality: wo,
                        outer: out_f,
                        standalone,
                        out_schema: os.clone(),
                        cur_batch: None,
                        cur_row: 0,
                        cur_item: 0,
                        next_sub_seq: 0,
                    })
                })));
                (st.names, st.schema) = (node.output_names.clone(), node.output_schema.clone());
                Ok(Lowered::Open(st))
            }
            PlanOp::JqVm {
                input,
                program,
                passthrough_cols,
                input_col,
            } => {
                let mut st = self.lower_open(plan, *input, dag, dialect, false)?;
                let in_cols = st.schema.len();
                let mut prog = program.clone();
                prog.passthrough_cols = passthrough_cols.clone();
                if prog.output_type.is_none()
                    && let Some(out_ty) = node.output_schema.last()
                {
                    prog.output_type = Some(out_ty.clone());
                }
                let (prog_arc, in_col, budget) =
                    (Arc::new(prog), *input_col, Arc::clone(&self.budget));
                st.ops.push(OpenOp::Plain(Arc::new(move || {
                    Box::new(VmPushOp::new(&prog_arc, in_col).with_budget(Arc::clone(&budget)))
                })));
                let single_out = passthrough_cols.is_empty() && node.output_schema.len() == 1;
                if single_out {
                    let mut pa = ExprArena::new();
                    let out_col = pa.col(ColId(in_cols as u32));
                    st.ops.push(OpenOp::Plain(Arc::new(move || {
                        Box::new(ProjectOp::from_arena(pa.clone(), vec![out_col], dialect))
                    })));
                }
                st.names = if node.output_names.is_empty() {
                    let mut ns = if single_out {
                        Vec::new()
                    } else if passthrough_cols.is_empty() {
                        st.names.clone()
                    } else {
                        passthrough_cols
                            .iter()
                            .map(|&c| col_name(&st.names, c))
                            .collect()
                    };
                    ns.push(String::from("value"));
                    ns
                } else {
                    node.output_names.clone()
                };
                st.schema = if !node.output_schema.is_empty() {
                    node.output_schema.clone()
                } else {
                    let mut sc = if passthrough_cols.is_empty() {
                        st.schema.clone()
                    } else {
                        project_schema(&st.schema, passthrough_cols)
                    };
                    sc.push(program.output_type.clone().unwrap_or(LogicalType::Variant));
                    sc
                };
                Ok(Lowered::Open(st))
            }
            _ => unreachable!("can_lower_to_dag guarded"),
        }
    }

    #[inline]
    fn seed(&self) -> u64 {
        self.engine.options_ref().engine.hash_seed
    }

    fn run_aggregate(
        &self,
        batches: &[OwnedBatch],
        schema: &[LogicalType],
        spec: &AggregateSpec,
    ) -> Result<(Vec<OwnedBatch>, u64), EngineError> {
        aggregate_batches(
            batches,
            schema,
            spec,
            &self.budget,
            self.seed(),
            self.exec,
            self.cancel,
        )
    }

    fn run_hash_join(
        &self,
        lb: &[OwnedBatch],
        ls: &[LogicalType],
        rb: &[OwnedBatch],
        rs: &[LogicalType],
        spec: &JoinSpec,
    ) -> Result<(Vec<OwnedBatch>, u64), EngineError> {
        let (out, stats) = hash_join_batches(
            lb,
            ls,
            rb,
            rs,
            spec,
            &self.budget,
            self.seed(),
            self.exec,
            self.cancel,
        )?;
        Ok((out, stats.spilled_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_op(
        &mut self,
        name: &'static str,
        rows_in: u64,
        out: Vec<OwnedBatch>,
        t0: u64,
        spilled_bytes: u64,
        names: Vec<String>,
        schema: Vec<LogicalType>,
    ) -> Result<EvalOut, QueryError> {
        self.record_op_with_spill(name, rows_in, &out, t0, spilled_bytes);
        Ok((names, schema, out))
    }

    fn eval_node_recursive(&mut self, plan: &PlanArena, id: PlanId) -> Result<EvalOut, QueryError> {
        check_cancel(self.cancel)?;
        let node = plan
            .node(id)
            .ok_or_else(|| invalid_plan("PlanId out of bounds"))?;
        let t0 = self.clock.now_ns();
        macro_rules! done_inferred {
            ($name:literal, $rin:expr, $out:expr, $sp:expr) => {{
                let s = infer_batch_schema(&$out, &node.output_schema);
                self.finish_op($name, $rin, $out, t0, $sp, node.output_names.clone(), s)
            }};
        }

        match &node.op {
            PlanOp::HashAggregate { input, spec } => {
                let (_, in_schema, batches) = self.eval_node(plan, *input)?;
                let (out, spilled) = self.run_aggregate(&batches, &in_schema, spec)?;
                done_inferred!("HashAggregate", count_rows(&batches), out, spilled)
            }
            PlanOp::HashJoin { left, right, spec } => {
                let (_, l_schema, l_batches) = self.eval_node(plan, *left)?;
                let (_, r_schema, r_batches) = self.eval_node(plan, *right)?;
                let (out, spilled) = self
                    .exec_hash_join_any_keys(&l_batches, &l_schema, &r_batches, &r_schema, spec)?;
                done_inferred!(
                    "HashJoin",
                    count_rows(&l_batches) + count_rows(&r_batches),
                    out,
                    spilled
                )
            }
            PlanOp::DelimJoin {
                left,
                right,
                spec,
                delim_id,
                delim_cols,
                agg_null_defaults,
            } => {
                let (_, l_schema, l_batches) = self.eval_node(plan, *left)?;
                let d_schema = project_schema(&l_schema, delim_cols);
                let d_batches = if delim_cols.is_empty() || l_batches.is_empty() {
                    Vec::new()
                } else {
                    self.run_aggregate(
                        &l_batches,
                        &l_schema,
                        &AggregateSpec::new(delim_cols.clone(), Vec::new()),
                    )?
                    .0
                };
                self.delim_tables.insert(*delim_id, (d_schema, d_batches));
                let r_res = self.eval_node(plan, *right);
                self.delim_tables.remove(delim_id);
                let (_, r_schema, r_batches) = r_res?;
                let (mut out, spilled) = self
                    .exec_hash_join_any_keys(&l_batches, &l_schema, &r_batches, &r_schema, spec)?;
                if !agg_null_defaults.is_empty() {
                    let match_col = node
                        .output_names
                        .get(l_schema.len()..)
                        .and_then(|rn| rn.iter().rposition(|n| n == "_delim_match"))
                        .map(|p| l_schema.len() + p);
                    apply_null_defaults(&mut out, agg_null_defaults, match_col)?;
                }
                done_inferred!("DelimJoin", count_rows(&l_batches), out, spilled)
            }
            PlanOp::DelimGet { delim_id, .. } => {
                let (schema, batches) = self
                    .delim_tables
                    .get(delim_id)
                    .cloned()
                    .ok_or_else(|| invalid_plan("DelimGet referenced unbound delim_id"))?;
                Ok((node.output_names.clone(), schema, batches))
            }
            PlanOp::RecursiveCte {
                name,
                anchor,
                step,
                union_all,
                using_key,
            } => {
                let (names, anchor_schema, anchor_batches) = self.eval_node(plan, *anchor)?;
                let rec_schema = if node.output_schema.len() == anchor_schema.len() {
                    node.output_schema.clone()
                } else {
                    anchor_schema
                };
                let out = self.exec_recursive_cte(
                    plan,
                    name,
                    &rec_schema,
                    anchor_batches,
                    *step,
                    *union_all,
                    using_key,
                )?;
                let out_names = pick_names(&node.output_names, &names, rec_schema.len());
                self.finish_op("RecursiveCte", 0, out, t0, 0, out_names, rec_schema)
            }
            PlanOp::CteRef { name } => {
                let (schema, batches) = self
                    .cte_tables
                    .get(&name.to_ascii_lowercase())
                    .cloned()
                    .ok_or_else(|| invalid_plan("unbound recursive CTE reference"))?;
                Ok((node.output_names.clone(), schema, batches))
            }
            PlanOp::Pivot {
                input,
                on_col,
                in_values,
                group_by,
                aggs,
                ..
            } => {
                let (in_names, in_schema, batches) = self.eval_node(plan, *input)?;
                let (on, os, out) = self.exec_dynamic_pivot(
                    &batches, &in_names, &in_schema, *on_col, in_values, group_by, aggs,
                )?;
                let out_names = pick_names(&node.output_names, &on, os.len());
                self.finish_op("Pivot", count_rows(&batches), out, t0, 0, out_names, os)
            }
            PlanOp::Summarize { input } => {
                let (in_names, in_schema, batches) = self.eval_node(plan, *input)?;
                let out = self.exec_summarize_via_agg(
                    &in_names,
                    &in_schema,
                    &batches,
                    &node.output_schema,
                )?;
                Ok((node.output_names.clone(), node.output_schema.clone(), out))
            }
            PlanOp::Explain { input, analyze } => {
                let fmt = crate::engine::opt::format_plan_subtree;
                let text = if *analyze {
                    let t_sub = self.clock.now_ns();
                    let _ = self.eval_node(plan, *input)?;
                    let prof = QueryProfile {
                        ops: self.profile_ops.clone(),
                        total_ns: self.clock.now_ns().saturating_sub(t_sub),
                    };
                    alloc::format!(
                        "== Optimized Physical Plan ==\n{}\n== Execution Profile ==\n{}",
                        fmt(plan, *input),
                        prof.format_explain_analyze()
                    )
                } else {
                    let lp = &self.plan_ref.logical_plan;
                    let lr = lp.root().map(|r| match lp.node(r).map(|n| &n.op) {
                        Some(PlanOp::Explain { input: i, .. }) => *i,
                        _ => r,
                    });
                    alloc::format!(
                        "== Logical Plan ==\n{}\n== Optimized Physical Plan ==\n{}\n== Optimizer Stats ==\n{}",
                        lr.map_or_else(String::new, |r| fmt(lp, r)),
                        fmt(plan, *input),
                        crate::engine::opt::format_opt_stats(&self.plan_ref.optimized.stats)
                    )
                };
                Ok((
                    node.output_names.clone(),
                    node.output_schema.clone(),
                    single_col_batch(LogicalType::Utf8, &[ScalarValue::Utf8(text)])?,
                ))
            }
            PlanOp::Embed { input, lang, body } => {
                let (in_names, in_schema, in_batches) = match input {
                    Some(inp) => self.eval_node(plan, *inp)?,
                    None => (Vec::new(), Vec::new(), Vec::new()),
                };
                let (out_names, out_batches) = super::embed::eval_plan_embed(
                    self.engine,
                    lang,
                    body,
                    &in_names,
                    &in_schema,
                    in_batches,
                    input.is_some(),
                    self.exec,
                    self.cancel,
                    self.clock,
                    self.embed_depth,
                )?;
                Ok((
                    out_names,
                    infer_batch_schema(&out_batches, &[LogicalType::Variant]),
                    out_batches,
                ))
            }
            PlanOp::DependentJoin { .. } => Err(invalid_plan(
                "DependentJoin must be decorrelated before execution",
            )),
            PlanOp::JqVm { input, program, .. } => {
                let (in_names, _, in_batches) = self.eval_node(plan, *input)?;
                let (names, out) = super::jq_wire::eval_jq_program_on_batches_at_depth(
                    program,
                    &in_names,
                    &in_batches,
                    Some(self.engine),
                    self.engine.embeds_ref(),
                    Some(self.clock),
                    Some(self.cancel),
                    0,
                    false,
                )?;
                Ok((names, vec![LogicalType::Variant], out))
            }
            _ => Err(invalid_plan("operator must be lowered to PipelineGraph")),
        }
    }

    fn exec_summarize_via_agg(
        &self,
        in_names: &[String],
        in_schema: &[LogicalType],
        batches: &[OwnedBatch],
        out_schema: &[LogicalType],
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        if in_schema.is_empty() {
            return Ok(Vec::new());
        }
        let mut aggs = vec![AggOp::CountStar];
        let mut slots = Vec::with_capacity(in_schema.len());
        for (ci, ty) in in_schema.iter().enumerate() {
            let base = aggs.len();
            aggs.extend([
                AggOp::Count(ci),
                AggOp::CountDistinct(ci),
                AggOp::Min(ci),
                AggOp::Max(ci),
            ]);
            let avg_idx = matches!(
                ty.unwrap_dict(),
                LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::UInt64
                    | LogicalType::Float64
                    | LogicalType::Decimal { .. }
                    | LogicalType::Variant
            )
            .then(|| {
                let i = aggs.len();
                aggs.push(AggOp::Avg(ci));
                i
            });
            slots.push((base, avg_idx));
        }
        let (agg_b, _) =
            self.run_aggregate(batches, in_schema, &AggregateSpec::new(Vec::new(), aggs))?;
        let row = agg_b
            .first()
            .map(|b| batch_row_scalars(b, 0))
            .unwrap_or_default();
        let total = match row.first() {
            Some(ScalarValue::Int64(n)) => *n,
            _ => 0,
        };
        let fmt_opt = |v: Option<&ScalarValue>| match v {
            Some(x) if !x.is_null_or_absent() => ScalarValue::Utf8(scalar_to_string(x)),
            _ => ScalarValue::Null,
        };
        let out: Vec<_> = in_schema
            .iter()
            .enumerate()
            .map(|(ci, ty)| {
                let (base, avg_idx) = slots[ci];
                let non_null = match row.get(base) {
                    Some(ScalarValue::Int64(n)) => *n,
                    _ => 0,
                };
                let distinct = row.get(base + 1).cloned().unwrap_or(ScalarValue::Int64(0));
                let avg = avg_idx
                    .and_then(|ai| match row.get(ai) {
                        Some(ScalarValue::Float64(f)) => {
                            Some(ScalarValue::Utf8(alloc::format!("{f:.4}")))
                        }
                        _ => None,
                    })
                    .unwrap_or(ScalarValue::Null);
                let null_pct = if total == 0 {
                    0.0
                } else {
                    ((total - non_null) as f64 * 100.0) / (total as f64)
                };
                vec![
                    ScalarValue::Utf8(col_name(in_names, ci)),
                    ScalarValue::Utf8(format_logical_type(ty)),
                    fmt_opt(row.get(base + 2)),
                    fmt_opt(row.get(base + 3)),
                    distinct,
                    avg,
                    ScalarValue::Int64(total),
                    ScalarValue::Float64(null_pct),
                ]
            })
            .collect();
        rows_to_batch(out_schema, &out)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_recursive_cte(
        &mut self,
        plan: &PlanArena,
        name: &str,
        schema: &[LogicalType],
        anchor_batches: Vec<OwnedBatch>,
        step: PlanId,
        union_all: bool,
        using_key: &[usize],
    ) -> Result<Vec<OwnedBatch>, QueryError> {
        let key_name = name.to_ascii_lowercase();
        let mut res = self.budget.register_pinned_reservation();
        let (mut retained, mut work_bytes) = (0usize, 0usize);
        let mut state_map: BTreeMap<Vec<OrdScalar>, Vec<ScalarValue>> = BTreeMap::new();
        let mut seen: BTreeSet<Vec<OrdScalar>> = BTreeSet::new();
        let (mut all_rows, mut working) = (Vec::new(), Vec::new());
        let row_floor = core::mem::size_of::<Vec<ScalarValue>>().saturating_add(
            schema
                .len()
                .saturating_mul(core::mem::size_of::<ScalarValue>()),
        );

        let mut next_batches = Some(anchor_batches);
        for iter in 0..=MAX_RECURSIVE_ITERS {
            let batches = match next_batches.take() {
                Some(b) => b,
                None => {
                    check_cancel(self.cancel)?;
                    if working.is_empty() {
                        break;
                    }
                    if iter == MAX_RECURSIVE_ITERS {
                        return Err(invalid_plan("recursive CTE exceeded maximum iterations"));
                    }
                    let wb = rows_to_batch(schema, &working)?;
                    let prev = self
                        .cte_tables
                        .insert(key_name.clone(), (schema.to_vec(), wb));
                    let step_res = self.eval_node(plan, step);
                    match prev {
                        Some(old) => {
                            self.cte_tables.insert(key_name.clone(), old);
                        }
                        None => {
                            self.cte_tables.remove(&key_name);
                        }
                    }
                    step_res?.2
                }
            };
            let est = (count_rows(&batches) as usize).saturating_mul(row_floor);
            res.set_usage(retained.saturating_add(work_bytes).saturating_add(est))?;
            let rows = batches_to_rows(&batches);
            drop(batches);
            working.clear();
            work_bytes = 0;
            for (idx, r) in rows.into_iter().enumerate() {
                if (idx & 1023) == 0 {
                    check_cancel(self.cancel)?;
                }
                let rb = estimate_row_bytes(&r);
                if !using_key.is_empty() {
                    let k: Vec<OrdScalar> =
                        using_key.iter().map(|&c| OrdScalar(r[c].clone())).collect();
                    if state_map
                        .get(&k)
                        .is_none_or(|prev| ord_row(prev) != ord_row(&r))
                    {
                        let kb = core::mem::size_of::<Vec<OrdScalar>>().saturating_add(
                            k.iter().map(|o| estimate_scalar_bytes(&o.0)).sum::<usize>(),
                        );
                        if let Some(old) = state_map.insert(k, r.clone()) {
                            retained = retained
                                .saturating_sub(estimate_row_bytes(&old))
                                .saturating_add(rb);
                        } else {
                            retained = retained
                                .saturating_add(kb)
                                .saturating_add(rb)
                                .saturating_add(64);
                        }
                        work_bytes = work_bytes.saturating_add(rb);
                        working.push(r);
                    }
                } else if union_all || seen.insert(ord_row(&r)) {
                    let (mult, ovh) = if union_all { (1, 0) } else { (2, 64) };
                    retained = retained
                        .saturating_add(rb.saturating_mul(mult))
                        .saturating_add(ovh);
                    work_bytes = work_bytes.saturating_add(rb);
                    working.push(r.clone());
                    all_rows.push(r);
                }
                res.set_usage(retained.saturating_add(work_bytes))?;
            }
            res.set_usage(retained.saturating_add(work_bytes))?;
        }
        let final_rows = if using_key.is_empty() {
            all_rows
        } else {
            state_map.into_values().collect()
        };
        let out = rows_to_batch(schema, &final_rows)?;
        drop(res);
        Ok(out)
    }

    fn exec_hash_join_any_keys(
        &self,
        l_batches: &[OwnedBatch],
        l_schema: &[LogicalType],
        r_batches: &[OwnedBatch],
        r_schema: &[LogicalType],
        spec: &JoinSpec,
    ) -> Result<(Vec<OwnedBatch>, u64), EngineError> {
        if !spec.left_keys.is_empty() {
            return self.run_hash_join(l_batches, l_schema, r_batches, r_schema, spec);
        }
        if let Some(out) = self.exec_range_join(l_batches, l_schema, r_batches, r_schema, spec)? {
            return Ok((out, 0));
        }
        let (l_len, r_len) = (l_schema.len(), r_schema.len());
        let append_zero = |batches: &[OwnedBatch]| -> Vec<OwnedBatch> {
            batches
                .iter()
                .map(|b| {
                    let mut nb = b.clone();
                    nb.columns.push(ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::Constant {
                            value: ScalarValue::Int64(0),
                            len: nb.raw_len,
                        },
                    ));
                    nb
                })
                .collect()
        };
        let (lb2, rb2) = (append_zero(l_batches), append_zero(r_batches));
        let (mut ls2, mut rs2) = (l_schema.to_vec(), r_schema.to_vec());
        ls2.push(LogicalType::Int64);
        rs2.push(LogicalType::Int64);
        let mut spec2 = spec.clone();
        (spec2.left_keys, spec2.right_keys, spec2.null_eq) =
            (vec![l_len], vec![r_len], vec![false]);
        if let Some((ref mut ra, ref mut rid)) = spec2.residual {
            *rid = ra.remap_cols(*rid, |c| if c >= l_len { c + 1 } else { c });
        }
        let (mut out, spilled) = self.run_hash_join(&lb2, &ls2, &rb2, &rs2, &spec2)?;
        for b in &mut out {
            if !matches!(spec.kind, JoinKind::Semi | JoinKind::Anti | JoinKind::Mark) {
                b.columns.remove(l_len + 1 + r_len);
            }
            b.columns.remove(l_len);
        }
        Ok((out, spilled))
    }

    /// Sort-based range/band join for keyless `Inner`/`Left`/`Right`/`Full`/`Semi`/`Anti` joins
    /// with cross-side `<`/`<=`/`>`/`>=`/`BETWEEN` conjuncts. Returns `Ok(None)` to fall back.
    fn exec_range_join(
        &self,
        lb: &[OwnedBatch],
        ls: &[LogicalType],
        rb: &[OwnedBatch],
        rs: &[LogicalType],
        spec: &JoinSpec,
    ) -> Result<Option<Vec<OwnedBatch>>, EngineError> {
        let kind = spec.kind;
        let Some((arena, root)) = &spec.residual else {
            return Ok(None);
        };
        let (l_n, r_n) = (count_rows(lb) as usize, count_rows(rb) as usize);
        if spec.dialect != EvalDialect::Sql3vl
            || l_n == 0
            || r_n == 0
            || u32::try_from(l_n).is_err()
            || u32::try_from(r_n).is_err()
            || matches!(
                kind,
                JoinKind::Mark | JoinKind::Single | JoinKind::LeftDelim | JoinKind::RightDelim
            )
        {
            return Ok(None);
        }

        let (l_len, mut conj, mut work, mut bounds, mut covered, mut key_heap) = (
            ls.len(),
            Vec::new(),
            arena.clone(),
            Vec::new(),
            true,
            0usize,
        );
        arena.split_and(*root, &mut conj);
        for &c in &conj {
            let parts = match arena.node(c) {
                Some(ExprNode::Binary(
                    op @ (BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge),
                    a,
                    b,
                )) => [Some((a, b, op)), None],
                Some(ExprNode::Between(x, lo, hi, li, hi_inc)) => [
                    Some((x, lo, if li { BinaryOp::Ge } else { BinaryOp::Gt })),
                    Some((x, hi, if hi_inc { BinaryOp::Le } else { BinaryOp::Lt })),
                ],
                _ => [None, None],
            };
            covered &= parts[0].is_some();
            for (a, b, op) in parts.into_iter().flatten() {
                // Normalize every cross-side comparison to `R op L`.
                let (r_expr, l_expr, op, r_mask) = match (
                    range_expr_side(arena, a, l_len),
                    range_expr_side(arena, b, l_len),
                ) {
                    (Some((true, _)), Some((false, rm))) => (
                        b,
                        a,
                        match op {
                            BinaryOp::Lt => BinaryOp::Gt,
                            BinaryOp::Le => BinaryOp::Ge,
                            BinaryOp::Gt => BinaryOp::Lt,
                            _ => BinaryOp::Le,
                        },
                        rm,
                    ),
                    (Some((false, rm)), Some((true, _))) => (a, b, op, rm),
                    _ => {
                        covered = false;
                        continue;
                    }
                };
                let r_remapped = work.remap_cols(r_expr, |col| col - l_len);
                let (Some((rc, rk, rh)), Some((lc, lk, lh))) = (
                    eval_range_keys(rb, r_n, &work, r_remapped, spec.dialect, self.cancel)?,
                    eval_range_keys(lb, l_n, arena, l_expr, spec.dialect, self.cancel)?,
                ) else {
                    return Ok(None);
                };
                if rc != lc {
                    covered = false;
                    continue;
                }
                key_heap = key_heap.saturating_add(rh).saturating_add(lh);
                bounds.push((op, r_mask, rk, lk, None::<Vec<u32>>));
            }
        }
        if bounds.is_empty() {
            return Ok(None);
        }

        // Prefer a bound forming a closed band with an opposite-direction bound on the same `R` cols.
        let is_upper = |op| matches!(op, BinaryOp::Lt | BinaryOp::Le);
        if let Some(p) = (0..bounds.len()).find(|&i| {
            bounds.iter().enumerate().any(|(j, b)| {
                j != i && is_upper(bounds[i].0) != is_upper(b.0) && bounds[i].1 == b.1
            })
        }) && p != 0
        {
            bounds.swap(0, p);
        }

        let mut order: Vec<u32> = (0..r_n as u32)
            .filter(|&j| bounds.iter().all(|b| b.2[j as usize].is_some()))
            .collect();
        order.sort_by(|&x, &y| {
            bounds
                .iter()
                .map(|b| cmp_range_key(b.2[x as usize].as_ref(), b.2[y as usize].as_ref()))
                .find(|o| o.is_ne())
                .unwrap_or(core::cmp::Ordering::Equal)
        });

        let mut aux_bytes = 0usize;
        for b in bounds.iter_mut().skip(1) {
            let cmp_r =
                |x: u32, y: u32| cmp_range_key(b.2[x as usize].as_ref(), b.2[y as usize].as_ref());
            if order.windows(2).all(|w| cmp_r(w[0], w[1]).is_le()) {
                continue;
            }
            covered = false;
            aux_bytes = aux_bytes.saturating_add(order.len() * 4);
            // Non-monotonic secondary bound: monotone suffix-min (upper) or prefix-max (lower) envelope.
            let mut env = order.clone();
            if is_upper(b.0) {
                for k in (0..env.len().saturating_sub(1)).rev() {
                    if cmp_r(env[k + 1], env[k]).is_lt() {
                        env[k] = env[k + 1];
                    }
                }
            } else {
                for k in 1..env.len() {
                    if cmp_r(env[k - 1], env[k]).is_gt() {
                        env[k] = env[k - 1];
                    }
                }
            }
            b.4 = Some(env);
        }

        let emit_pairs = !matches!(kind, JoinKind::Semi | JoinKind::Anti);
        let need_rstore = emit_pairs || !covered;
        let load = |batches: &[OwnedBatch], schema: &[LogicalType]| {
            let refs: Vec<&VectorBatch<'_>> = batches.iter().collect();
            RowBlockStore::from_batches_parallel(
                RowLayout::new(schema),
                &refs,
                Some(self.exec),
                Some(self.cancel),
                |_| Ok(()),
            )
        };
        let (lstore, rstore) = (
            load(lb, ls)?,
            need_rstore.then(|| load(rb, rs)).transpose()?,
        );
        let base_bytes = lstore
            .estimated_bytes()
            .saturating_add(rstore.as_ref().map_or(0, RowBlockStore::estimated_bytes))
            .saturating_add(
                (l_n + r_n)
                    .saturating_mul(bounds.len())
                    .saturating_mul(core::mem::size_of::<Option<RangeKey>>()),
            )
            .saturating_add(key_heap + order.len() * 4 + aux_bytes + l_n + r_n);
        let mut res = self.budget.register_pinned_reservation();
        res.set_usage(base_bytes)?;
        let acct: Arc<dyn BudgetAccount> = self.budget.clone();

        let (mut l_hit, mut r_hit) = (vec![false; l_n], vec![false; r_n]);
        let (mut pl, mut pr, mut out, mut out_bytes, mut seq) =
            (Vec::new(), Vec::new(), Vec::new(), 0usize, 0u64);
        let mut push_out =
            |b: OwnedBatch, res: &mut MemoryReservation| -> Result<(), EngineError> {
                out_bytes = out_bytes
                    .saturating_add(b.columns.iter().map(ColumnVector::estimated_bytes).sum());
                res.set_usage(base_bytes.saturating_add(out_bytes))?;
                out.push(b);
                Ok(())
            };
        let mut flush = |pl: &mut Vec<RowId>,
                         pr: &mut Vec<RowId>,
                         lh: &mut [bool],
                         rh: &mut [bool],
                         res: &mut MemoryReservation|
         -> Result<(), EngineError> {
            if pl.is_empty() {
                return Ok(());
            }
            check_cancel_every(self.cancel, 0, 0)?;
            let mut comb = range_gather(&lstore, rstore.as_ref(), Some(pl), Some(pr), seq, &acct)?;
            seq += 1;
            let keep = (!covered)
                .then(|| -> Result<Vec<u32>, EngineError> {
                    let flags = eval_expr_arena(&comb, arena, *root, spec.dialect)?;
                    Ok((0..pl.len() as u32)
                        .filter(|&c| {
                            matches!(flags.slice_row_scalar(c as usize), ScalarValue::Bool(true))
                        })
                        .collect())
                })
                .transpose()?;
            if let Some(keep) = keep {
                for &c in &keep {
                    lh[pl[c as usize].0 as usize] = true;
                    rh[pr[c as usize].0 as usize] = true;
                }
                if emit_pairs && !keep.is_empty() {
                    if keep.len() < comb.len() {
                        comb.sel = Some(keep);
                        comb.compact();
                    }
                    push_out(comb, res)?;
                }
            } else {
                for (&l, &r) in pl.iter().zip(pr.iter()) {
                    lh[l.0 as usize] = true;
                    rh[r.0 as usize] = true;
                }
                if emit_pairs {
                    push_out(comb, res)?;
                }
            }
            pl.clear();
            pr.clear();
            Ok(())
        };

        for i in 0..l_n {
            check_cancel_every(self.cancel, i, 1023)?;
            let (mut lo, mut hi) = (0usize, order.len());
            for b in &bounds {
                let Some(lv) = b.3[i].as_ref() else {
                    hi = 0;
                    break;
                };
                if lo >= hi {
                    break;
                }
                let idx = b.4.as_deref().unwrap_or(&order);
                let strict = matches!(b.0, BinaryOp::Lt | BinaryOp::Ge);
                let pp = idx[lo..hi].partition_point(|&j| {
                    let ord = cmp_range_key(b.2[j as usize].as_ref(), Some(lv));
                    if strict { ord.is_lt() } else { ord.is_le() }
                });
                if is_upper(b.0) {
                    hi = lo + pp;
                } else {
                    lo += pp;
                }
            }
            if lo >= hi {
                continue;
            }
            if !need_rstore {
                l_hit[i] = true;
                continue;
            }
            for &j in &order[lo..hi] {
                pl.push(RowId(i as u32));
                pr.push(RowId(j));
                if pl.len() == BATCH_SIZE {
                    flush(&mut pl, &mut pr, &mut l_hit, &mut r_hit, &mut res)?;
                    if !emit_pairs && l_hit[i] {
                        break;
                    }
                }
            }
        }
        flush(&mut pl, &mut pr, &mut l_hit, &mut r_hit, &mut res)?;

        for (run, hits, want, left, rs_opt) in [
            (!emit_pairs, &l_hit[..], kind == JoinKind::Semi, true, None),
            (
                matches!(kind, JoinKind::Left | JoinKind::Full),
                &l_hit[..],
                false,
                true,
                rstore.as_ref(),
            ),
            (
                matches!(kind, JoinKind::Right | JoinKind::Full),
                &r_hit[..],
                false,
                false,
                rstore.as_ref(),
            ),
        ] {
            if !run {
                continue;
            }
            let rows: Vec<RowId> = hits
                .iter()
                .enumerate()
                .filter_map(|(i, &h)| (h == want).then_some(RowId(i as u32)))
                .collect();
            for chunk in rows.chunks(BATCH_SIZE) {
                check_cancel_every(self.cancel, 0, 0)?;
                let (li, ri) = if left {
                    (Some(chunk), None)
                } else {
                    (None, Some(chunk))
                };
                let b = range_gather(&lstore, rs_opt, li, ri, seq, &acct)?;
                seq += 1;
                push_out(b, &mut res)?;
            }
        }
        drop(res);
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_dynamic_pivot(
        &self,
        batches: &[OwnedBatch],
        in_names: &[String],
        in_schema: &[LogicalType],
        on_col: usize,
        in_values: &[ScalarValue],
        group_by: &[usize],
        aggs: &[(AggOp, String)],
    ) -> Result<EvalOut, EngineError> {
        let pivot_vals: Vec<ScalarValue> = if in_values.is_empty() {
            let (dist_b, _) = self.run_aggregate(
                batches,
                in_schema,
                &AggregateSpec::new(vec![on_col], Vec::new()),
            )?;
            batches_to_rows(&dist_b)
                .into_iter()
                .filter_map(|mut r| r.pop().filter(|v| !v.is_null_or_absent()))
                .map(OrdScalar)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|o| o.0)
                .collect()
        } else {
            in_values.to_vec()
        };
        let mut stage1_gb = group_by.to_vec();
        stage1_gb.push(on_col);
        let spec = AggregateSpec::new(stage1_gb, aggs.iter().map(|(op, _)| *op).collect());
        let (agg_batches, _) = self.run_aggregate(batches, in_schema, &spec)?;
        let g_len = group_by.len();
        let mut out_names: Vec<_> = group_by.iter().map(|&g| col_name(in_names, g)).collect();
        let mut out_schema = project_schema(in_schema, group_by);
        let agg_out = crate::engine::aggregate_output_schema(in_schema, &spec)?;
        for pv in &pivot_vals {
            let pstr = scalar_to_string(pv);
            for (ai, (_, alias)) in aggs.iter().enumerate() {
                out_names.push(if aggs.len() == 1 {
                    pstr.clone()
                } else {
                    alloc::format!("{pstr}_{alias}")
                });
                out_schema.push(
                    agg_out
                        .get(g_len + 1 + ai)
                        .cloned()
                        .unwrap_or(LogicalType::Float64),
                );
            }
        }
        let pivot_idx: BTreeMap<OrdScalar, usize> = pivot_vals
            .iter()
            .enumerate()
            .rev()
            .map(|(i, pv)| (OrdScalar(pv.clone()), i))
            .collect();
        let mut grouped: BTreeMap<Vec<OrdScalar>, Vec<ScalarValue>> = BTreeMap::new();
        let agg_defaults: Vec<_> = aggs
            .iter()
            .map(|(op, _)| match op {
                AggOp::CountStar
                | AggOp::Count(_)
                | AggOp::CountDistinct(_)
                | AggOp::ApproxCountDistinct(_) => ScalarValue::Int64(0),
                _ => ScalarValue::Null,
            })
            .collect();
        let mut grouped_res = self.budget.register_pinned_reservation();
        let mut grouped_bytes = 0usize;
        let base_row_bytes = out_schema
            .len()
            .checked_mul(core::mem::size_of::<ScalarValue>())
            .and_then(|b| b.checked_add(g_len.saturating_mul(core::mem::size_of::<ScalarValue>())))
            .and_then(|b| b.checked_add(128))
            .ok_or(EngineError::OutOfMemory)?;
        let mut ridx = 0usize;
        for b in &agg_batches {
            for bi in 0..b.len() {
                check_cancel_every(self.cancel, ridx, 255)?;
                ridx += 1;
                let r = batch_row_scalars(b, bi);
                let entry = match grouped.entry(ord_row(&r[..g_len])) {
                    alloc::collections::btree_map::Entry::Occupied(o) => o.into_mut(),
                    alloc::collections::btree_map::Entry::Vacant(v) => {
                        grouped_bytes = grouped_bytes
                            .checked_add(base_row_bytes)
                            .and_then(|n| n.checked_add(estimate_row_bytes(&r[..g_len])))
                            .ok_or(EngineError::OutOfMemory)?;
                        grouped_res.set_usage(grouped_bytes)?;
                        let mut row = Vec::with_capacity(out_schema.len());
                        row.extend_from_slice(&r[..g_len]);
                        for _ in 0..pivot_vals.len() {
                            row.extend(agg_defaults.iter().cloned());
                        }
                        v.insert(row)
                    }
                };
                if let Some(&pidx) = pivot_idx.get(&OrdScalar(r[g_len].clone())) {
                    for ai in 0..aggs.len() {
                        let val = r[g_len + 1 + ai].clone();
                        let vbytes = estimate_scalar_bytes(&val);
                        if vbytes > core::mem::size_of::<ScalarValue>() {
                            grouped_bytes = grouped_bytes.saturating_add(vbytes);
                            grouped_res.set_usage(grouped_bytes)?;
                        }
                        entry[g_len + pidx * aggs.len() + ai] = val;
                    }
                }
            }
        }
        let final_rows: Vec<_> = grouped.into_values().collect();
        Ok((
            out_names,
            out_schema.clone(),
            rows_to_batch(&out_schema, &final_rows)?,
        ))
    }
}

fn estimate_scalar_bytes(v: &ScalarValue) -> usize {
    core::mem::size_of::<ScalarValue>()
        + match v {
            ScalarValue::Utf8(s) => s.len(),
            ScalarValue::Binary(b) => b.len(),
            ScalarValue::List(xs) => xs.iter().map(estimate_scalar_bytes).sum(),
            ScalarValue::Struct(fs) => fs
                .iter()
                .map(|(k, v)| k.len() + estimate_scalar_bytes(v))
                .sum(),
            _ => 0,
        }
}

fn estimate_row_bytes(row: &[ScalarValue]) -> usize {
    core::mem::size_of::<Vec<ScalarValue>>()
        .saturating_add(row.iter().map(estimate_scalar_bytes).sum::<usize>())
}

#[inline]
fn ord_row(r: &[ScalarValue]) -> Vec<OrdScalar> {
    r.iter().cloned().map(OrdScalar).collect()
}

enum RangeKey {
    /// Numeric (`Int32`/`Int64`/`UInt64`/`Int128`/`Decimal128`), `Date32`, or `Timestamp64` nanos.
    Dec(i128, i8),
    F64(f64),
    Utf8(String),
}

fn cmp_range_key(a: Option<&RangeKey>, b: Option<&RangeKey>) -> core::cmp::Ordering {
    use core::cmp::Ordering;
    match (a, b) {
        (Some(RangeKey::Dec(a, sa)), Some(RangeKey::Dec(b, sb))) => {
            cmp_decimal128_exact(*a, *sa, *b, *sb)
        }
        (Some(RangeKey::Dec(a, sa)), Some(RangeKey::F64(b))) => {
            cmp_decimal_vs_f64(*a, *sa, *b).unwrap_or(Ordering::Equal)
        }
        (Some(RangeKey::F64(a)), Some(RangeKey::Dec(b, sb))) => cmp_decimal_vs_f64(*b, *sb, *a)
            .unwrap_or(Ordering::Equal)
            .reverse(),
        (Some(RangeKey::F64(a)), Some(RangeKey::F64(b))) => {
            a.partial_cmp(b).unwrap_or(Ordering::Equal)
        }
        (Some(RangeKey::Utf8(a)), Some(RangeKey::Utf8(b))) => a.cmp(b),
        _ => Ordering::Equal,
    }
}

fn range_expr_side(arena: &ExprArena, root: ExprId, l_len: usize) -> Option<(bool, u64)> {
    let (mut left, mut right, mut bad, mut r_mask) = (false, false, false, 0u64);
    arena.visit_expr(root, &mut |_, node| match node {
        ExprNode::Col(ColId(c)) if (c as usize) < l_len => left = true,
        ExprNode::Col(ColId(c)) => {
            right = true;
            r_mask |= 1u64 << ((c as usize - l_len).min(63));
        }
        ExprNode::OuterCol(_, _) | ExprNode::Subquery(_) | ExprNode::Param(_) => bad = true,
        _ => {}
    });
    (!bad && (left ^ right)).then_some((left, r_mask))
}

type RangeKeys = (u8, Vec<Option<RangeKey>>, usize);

fn eval_range_keys(
    batches: &[OwnedBatch],
    total_rows: usize,
    arena: &ExprArena,
    expr: ExprId,
    dialect: EvalDialect,
    cancel: &dyn CancelToken,
) -> Result<Option<RangeKeys>, EngineError> {
    let (mut class, mut out, mut heap) = (None, Vec::with_capacity(total_rows), 0usize);
    for b in batches {
        if b.is_empty() {
            continue;
        }
        check_cancel_every(cancel, 0, 0)?;
        let Ok(col) = eval_expr_arena(b, arena, expr, dialect) else {
            return Ok(None);
        };
        let c = match col.logical_type.unwrap_dict() {
            LogicalType::Int32
            | LogicalType::Int64
            | LogicalType::UInt64
            | LogicalType::Float64
            | LogicalType::Decimal { .. } => 0,
            LogicalType::Date32 => 1,
            LogicalType::Timestamp64 { .. } => 2,
            LogicalType::Utf8 => 3,
            _ => return Ok(None),
        };
        if *class.get_or_insert(c) != c {
            return Ok(None);
        }
        for r in 0..b.len() {
            out.push(match (col.slice_row_typed_scalar(r), c) {
                (ScalarValue::Null | ScalarValue::Absent, _) => None,
                (ScalarValue::Int32(v), 0) => Some(RangeKey::Dec(i128::from(v), 0)),
                (ScalarValue::Int64(v), 0) => Some(RangeKey::Dec(i128::from(v), 0)),
                (ScalarValue::UInt64(v), 0) => Some(RangeKey::Dec(i128::from(v), 0)),
                (ScalarValue::Int128(v), 0) => Some(RangeKey::Dec(v, 0)),
                (ScalarValue::Decimal128 { value, scale, .. }, 0) => {
                    Some(RangeKey::Dec(value, scale))
                }
                (ScalarValue::Float64(f), 0) => (!f.is_nan()).then_some(RangeKey::F64(f)),
                (ScalarValue::Date32(d), 1) => Some(RangeKey::Dec(i128::from(d), 0)),
                (ScalarValue::Timestamp64 { ticks, unit, .. }, 2) => {
                    Some(RangeKey::Dec(timestamp_to_nanos(ticks, unit), 0))
                }
                (ScalarValue::Utf8(s), 3) => {
                    heap = heap.saturating_add(s.capacity());
                    Some(RangeKey::Utf8(s))
                }
                _ => return Ok(None),
            });
        }
    }
    Ok(class.map(|c| (c, out, heap)))
}

fn range_gather(
    lstore: &RowBlockStore,
    rstore: Option<&RowBlockStore>,
    li: Option<&[RowId]>,
    ri: Option<&[RowId]>,
    seq: u64,
    acct: &Arc<dyn BudgetAccount>,
) -> Result<OwnedBatch, EngineError> {
    let n = li.or(ri).map_or(0, <[RowId]>::len);
    let gather = |s: &RowBlockStore, ids: Option<&[RowId]>| match ids {
        Some(ids) => s.gather_to_batch(ids, seq, Some(acct)),
        None => s.gather_optional_to_batch(&vec![None; n], seq, Some(acct)),
    };
    let mut out = gather(lstore, li)?;
    if let Some(rs) = rstore {
        out.columns.extend(gather(rs, ri)?.columns);
    }
    Ok(out)
}

#[inline]
fn batch_row_scalars(b: &OwnedBatch, r: usize) -> Vec<ScalarValue> {
    let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
    b.columns
        .iter()
        .map(|c| c.slice_row_typed_scalar(phys))
        .collect()
}

pub(super) fn batches_to_rows(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut out = Vec::new();
    for b in batches {
        for r in 0..b.len() {
            out.push(batch_row_scalars(b, r));
        }
    }
    out
}

fn apply_null_defaults(
    batches: &mut [OwnedBatch],
    defaults: &[(usize, ScalarValue)],
    match_col: Option<usize>,
) -> Result<(), EngineError> {
    for b in batches {
        if b.sel.is_some() {
            b.compact();
        }
        let (len, ind) = (b.len(), match_col.and_then(|mc| b.columns.get(mc).cloned()));
        for &(ci, ref def_val) in defaults {
            let Some(col) = b.columns.get(ci) else {
                continue;
            };
            let (mut vals, mut any) = (Vec::with_capacity(len), false);
            for r in 0..len {
                let s = col.slice_row_typed_scalar(r);
                let unmatched = ind
                    .as_ref()
                    .is_none_or(|m| m.slice_row_typed_scalar(r).is_null_or_absent());
                if unmatched && s.is_null_or_absent() {
                    any = true;
                    vals.push(def_val.clone());
                } else {
                    vals.push(s);
                }
            }
            if any {
                b.columns[ci] = scalars_to_column(col.logical_type.clone(), &vals)?;
            }
        }
    }
    Ok(())
}

fn format_logical_type(ty: &LogicalType) -> String {
    match ty.unwrap_dict() {
        LogicalType::Null => String::from("NULL"),
        LogicalType::Bool => String::from("BOOLEAN"),
        LogicalType::Int32 => String::from("INTEGER"),
        LogicalType::Int64 => String::from("BIGINT"),
        LogicalType::UInt64 => String::from("UBIGINT"),
        LogicalType::Float64 => String::from("DOUBLE"),
        LogicalType::Decimal { precision, scale } => alloc::format!("DECIMAL({precision},{scale})"),
        LogicalType::Date32 => String::from("DATE"),
        LogicalType::Timestamp64 { .. } => String::from("TIMESTAMP"),
        LogicalType::Utf8 => String::from("VARCHAR"),
        LogicalType::Binary => String::from("BLOB"),
        LogicalType::Variant => String::from("VARIANT"),
        LogicalType::List(inner) => alloc::format!("{}[]", format_logical_type(inner)),
        LogicalType::Struct(_) => String::from("STRUCT"),
        LogicalType::Dict { .. } => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::sql::TableSchema;

    #[test]
    fn explain_and_analyze_render_clean_inner_plan() {
        let s = TableSchema::from_pairs([("d", LogicalType::Utf8), ("a", LogicalType::Int64)]);
        let r = [vec![ScalarValue::Utf8("e".into()), ScalarValue::Int64(250)]];
        let src = Arc::new(super::super::BatchTableSource::from_rows(s, &r).unwrap());
        let eng = QueryEngine::new().with_table("t", src);
        let q = "EXPLAIN ANALYZE SELECT d, a * 2 AS x FROM t WHERE a >= 100";
        let ScalarValue::Utf8(an) = &eng.query_sql_serial(q).unwrap().rows()[0][0] else {
            panic!()
        };
        assert!(!an.contains("Explain[") && an.contains("Project[d, a * 2 AS x]"));
        assert!(an.contains("pushed_preds=[a >= 100]") && an.contains("Execution Profile"));
    }

    #[test]
    fn pure_jq_vm_and_union_distinct_and_scan_limit_stream_in_dag() {
        use crate::ir::{Instr, ScanSourceId};

        let s = TableSchema::from_pairs([("id", LogicalType::Int64), ("v", LogicalType::Int64)]);
        let rows: Vec<Vec<ScalarValue>> = (1..=10)
            .map(|i| vec![ScalarValue::Int64(i), ScalarValue::Int64(i * 10)])
            .collect();
        let src = Arc::new(super::super::BatchTableSource::from_rows(s, &rows).unwrap());
        let eng = QueryEngine::new().with_table("t", src);

        let lim_res = eng.query_sql_serial("SELECT id FROM t LIMIT 3").unwrap();
        assert_eq!(lim_res.row_count(), 3);
        let cnt_res = eng
            .query_sql_serial("SELECT COUNT(*) FROM (SELECT * FROM t LIMIT 4) sub")
            .unwrap();
        assert_eq!(cnt_res.rows()[0][0], ScalarValue::Int64(4));

        let prog = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::Add, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![ScalarValue::Int64(1)],
            Vec::new(),
            EvalDialect::Jq2vl,
        );
        let mut plan = PlanArena::new();
        let sc = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named(String::from("t")),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: Some(3),
            },
            vec![LogicalType::Int64, LogicalType::Int64],
            vec![String::from("id"), String::from("v")],
        );
        let vm = plan.add_named_node(
            EvalDialect::Jq2vl,
            PlanOp::JqVm {
                input: sc,
                program: prog,
                passthrough_cols: vec![0],
                input_col: 1,
            },
            vec![LogicalType::Int64, LogicalType::Int64],
            vec![String::from("id"), String::from("v_plus_1")],
        );
        plan.set_root(vm);
        assert!(can_lower_to_dag(&plan, vm, false));
        let qplan = QueryPlan {
            logical_plan: plan.clone(),
            optimized: crate::engine::opt::OptimizedPlan {
                plan,
                stats: Default::default(),
            },
            output_names: vec![String::from("id"), String::from("v_plus_1")],
            output_schema: vec![LogicalType::Int64, LogicalType::Int64],
            param_names: Vec::new(),
        };
        let out = execute_plan(
            &eng,
            &qplan,
            &crate::host::InlineExecutor,
            &crate::host::NeverCancel,
            &crate::host::NoopClock,
        )
        .unwrap();
        assert_eq!(out.row_count(), 3);
        assert_eq!(
            out.rows()[0],
            vec![ScalarValue::Int64(1), ScalarValue::Int64(11)]
        );
        assert_eq!(
            out.rows()[2],
            vec![ScalarValue::Int64(3), ScalarValue::Int64(31)]
        );

        let n = if cfg!(miri) { 64i64 } else { 2500i64 };
        let big_list = ScalarValue::List((0..n).map(ScalarValue::Int64).collect());
        let us =
            TableSchema::from_pairs([("arr", LogicalType::List(Box::new(LogicalType::Int64)))]);
        let usrc =
            Arc::new(super::super::BatchTableSource::from_rows(us, &[vec![big_list]]).unwrap());
        let ueng = QueryEngine::new().with_table("u", usrc);
        let ures = ueng
            .query_sql_serial(
                "SELECT COUNT(*), MIN(o), MAX(o) FROM u, UNNEST(u.arr) WITH ORDINALITY AS t(x, o)",
            )
            .unwrap();
        assert_eq!(
            ures.rows()[0],
            vec![
                ScalarValue::Int64(n),
                ScalarValue::Int64(1),
                ScalarValue::Int64(n),
            ]
        );
    }

    #[test]
    fn missing_param_multi_df_and_delim_join_dag() {
        let fact_s = TableSchema::from_pairs([
            ("k1", LogicalType::Int64),
            ("k2", LogicalType::Int64),
            ("v", LogicalType::Int64),
        ]);
        let dim_s = TableSchema::from_pairs([("id", LogicalType::Int64)]);
        let fact = Arc::new(
            super::super::BatchTableSource::from_rows(
                fact_s,
                &[
                    vec![
                        ScalarValue::Int64(1),
                        ScalarValue::Int64(10),
                        ScalarValue::Int64(100),
                    ],
                    vec![
                        ScalarValue::Int64(2),
                        ScalarValue::Int64(20),
                        ScalarValue::Int64(200),
                    ],
                    vec![
                        ScalarValue::Int64(1),
                        ScalarValue::Int64(20),
                        ScalarValue::Int64(300),
                    ],
                ],
            )
            .unwrap(),
        );
        let d1 = Arc::new(
            super::super::BatchTableSource::from_rows(
                dim_s.clone(),
                &[vec![ScalarValue::Int64(1)]],
            )
            .unwrap(),
        );
        let d2 = Arc::new(
            super::super::BatchTableSource::from_rows(dim_s, &[vec![ScalarValue::Int64(20)]])
                .unwrap(),
        );
        let eng = QueryEngine::new()
            .with_table("f", fact)
            .with_table("d1", d1)
            .with_table("d2", d2);

        // Missing `$param` returns `QueryError::MissingParam` naming the param.
        let mp = eng
            .query_sql_serial("SELECT v FROM f WHERE k1 = $target_k")
            .unwrap_err();
        assert_eq!(mp, QueryError::MissingParam(String::from("target_k")));
        assert!(alloc::format!("{mp}").contains("$target_k"));

        // 3-way star join pushes BOTH dynamic filters onto `f`.
        let star = eng
            .query_sql_serial("SELECT f.v FROM f JOIN d1 ON f.k1 = d1.id JOIN d2 ON f.k2 = d2.id")
            .unwrap();
        assert_eq!(star.rows(), vec![vec![ScalarValue::Int64(300)]]);

        // Correlated subquery lowers `DelimJoin` directly into `PipelineGraph`.
        let corr_plan = eng
            .compile_sql(
                "SELECT f.v FROM f WHERE f.v > (SELECT AVG(f2.v) FROM f f2 WHERE f2.k1 = f.k1)",
            )
            .unwrap();
        let root = corr_plan.optimized.plan.root().unwrap();
        assert!(can_lower_to_dag(&corr_plan.optimized.plan, root, false));
        let corr_res = eng
            .execute(
                &corr_plan,
                &InlineExecutor,
                &crate::host::NeverCancel,
                &crate::host::NoopClock,
            )
            .unwrap();
        assert_eq!(corr_res.rows(), vec![vec![ScalarValue::Int64(300)]]);
    }

    #[test]
    fn grace_join_mark_3vl_and_variant_cross_type_and_no_oom_duplicate() {
        use crate::host::{MemSpillIo, NeverCancel, NoopClock};
        use crate::ops::query::QueryOptions;

        let spill = Arc::new(MemSpillIo::new(16 << 20));
        let make_eng = |mem_limit: usize| {
            let mut opts = QueryOptions::default();
            opts.engine.memory_limit = mem_limit;
            opts.engine.spill_io = Some(Arc::clone(&spill) as _);
            QueryEngine::new().with_options(opts)
        };

        // 1. Grace `Mark` 3VL: single-key `NULL IN (non-empty)` -> NULL (even when build rows
        //    land in non-zero partitions), `NULL IN (empty)` -> false, and multi-key partial NULL
        //    `(1, NULL) IN ((1, 2))` -> NULL while `(1, NULL) IN ((9, 2))` -> false.
        let s1 = TableSchema::from_pairs([("k", LogicalType::Int64)]);
        let s2 = TableSchema::from_pairs([("a", LogicalType::Int64), ("b", LogicalType::Int64)]);
        let l1 = Arc::new(
            super::super::BatchTableSource::from_rows(
                s1.clone(),
                &[vec![ScalarValue::Null], vec![ScalarValue::Int64(1)]],
            )
            .unwrap(),
        );
        // Pick keys that land in non-zero partitions with high probability (test multiple values).
        let r_nonempty = Arc::new(
            super::super::BatchTableSource::from_rows(s1.clone(), &[vec![ScalarValue::Int64(42)]])
                .unwrap(),
        );
        let r_empty = Arc::new(super::super::BatchTableSource::from_rows(s1, &[]).unwrap());

        // Force Grace join directly via `ExecState { force_grace_join: true }`.
        let run_forced_grace = |eng: &QueryEngine, sql: &str| -> Vec<Vec<ScalarValue>> {
            let qp = eng.compile_sql(sql).unwrap();
            let mut drv = ExecState {
                engine: eng,
                plan_ref: &qp,
                exec: &InlineExecutor,
                cancel: &NeverCancel,
                clock: &NoopClock,
                budget: resolve_budget(eng),
                delim_tables: BTreeMap::new(),
                cte_tables: BTreeMap::new(),
                profile_ops: Vec::new(),
                embed_depth: 0,
                force_grace_join: true,
            };
            let root = qp.optimized.plan.root().unwrap();
            let (_, _, batches) = drv.eval_node(&qp.optimized.plan, root).unwrap();
            batches_to_rows(&batches)
        };

        let eng_m1 = make_eng(64 << 20)
            .with_table("l", l1)
            .with_table("r", r_nonempty)
            .with_table("e", r_empty);
        let m1 = run_forced_grace(
            &eng_m1,
            "SELECT k, k IN (SELECT k FROM r) FROM l ORDER BY k NULLS FIRST",
        );
        assert_eq!(
            m1,
            vec![
                vec![ScalarValue::Null, ScalarValue::Null],
                vec![ScalarValue::Int64(1), ScalarValue::Bool(false)],
            ]
        );
        let m_empty = run_forced_grace(
            &eng_m1,
            "SELECT k, k IN (SELECT k FROM e) FROM l ORDER BY k NULLS FIRST",
        );
        assert_eq!(
            m_empty,
            vec![
                vec![ScalarValue::Null, ScalarValue::Bool(false)],
                vec![ScalarValue::Int64(1), ScalarValue::Bool(false)],
            ]
        );

        // Multi-key Mark 3VL: `(1, NULL) IN ((1, 2))` -> NULL, `(1, NULL) IN ((9, 2))` -> false.
        let lm = Arc::new(
            super::super::BatchTableSource::from_rows(
                s2.clone(),
                &[vec![ScalarValue::Int64(1), ScalarValue::Null]],
            )
            .unwrap(),
        );
        let rm_match = Arc::new(
            super::super::BatchTableSource::from_rows(
                s2.clone(),
                &[vec![ScalarValue::Int64(1), ScalarValue::Int64(2)]],
            )
            .unwrap(),
        );
        let rm_nomatch = Arc::new(
            super::super::BatchTableSource::from_rows(
                s2,
                &[vec![ScalarValue::Int64(9), ScalarValue::Int64(2)]],
            )
            .unwrap(),
        );
        let eng_mk = make_eng(64 << 20)
            .with_table("lm", lm)
            .with_table("rm1", rm_match)
            .with_table("rm2", rm_nomatch);
        // Multi-key Mark 3VL: `(1, NULL) IN ((1, 2))` -> NULL, `(1, NULL) IN ((9, 2))` -> false.
        let run_multikey_grace_mark = |eng: &QueryEngine, r_name: &str| -> Vec<Vec<ScalarValue>> {
            let mut plan = PlanArena::new();
            let s2_types = vec![LogicalType::Int64, LogicalType::Int64];
            let s2_names = vec![String::from("a"), String::from("b")];
            let l_id = plan.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Scan {
                    source: crate::ir::ScanSourceId::Named(String::from("lm")),
                    projection: None,
                    pushed_predicates: Vec::new(),
                    limit: None,
                },
                s2_types.clone(),
                s2_names.clone(),
            );
            let r_id = plan.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::Scan {
                    source: crate::ir::ScanSourceId::Named(String::from(r_name)),
                    projection: None,
                    pushed_predicates: Vec::new(),
                    limit: None,
                },
                s2_types,
                s2_names,
            );
            let join_id = plan.add_named_node(
                EvalDialect::Sql3vl,
                PlanOp::HashJoin {
                    left: l_id,
                    right: r_id,
                    spec: JoinSpec::new(JoinKind::Mark, vec![0, 1], vec![0, 1]),
                },
                vec![LogicalType::Int64, LogicalType::Int64, LogicalType::Bool],
                vec![String::from("a"), String::from("b"), String::from("mark")],
            );
            plan.set_root(join_id);
            let qp = QueryPlan {
                logical_plan: plan.clone(),
                optimized: crate::engine::opt::OptimizedPlan {
                    plan,
                    stats: Default::default(),
                },
                output_names: vec![String::from("a"), String::from("b"), String::from("mark")],
                output_schema: vec![LogicalType::Int64, LogicalType::Int64, LogicalType::Bool],
                param_names: Vec::new(),
            };
            let mut drv = ExecState {
                engine: eng,
                plan_ref: &qp,
                exec: &InlineExecutor,
                cancel: &NeverCancel,
                clock: &NoopClock,
                budget: resolve_budget(eng),
                delim_tables: BTreeMap::new(),
                cte_tables: BTreeMap::new(),
                profile_ops: Vec::new(),
                embed_depth: 0,
                force_grace_join: true,
            };
            let (_, _, batches) = drv.eval_node(&qp.optimized.plan, join_id).unwrap();
            batches_to_rows(&batches)
        };
        let mk_null = run_multikey_grace_mark(&eng_mk, "rm1");
        assert_eq!(
            mk_null,
            vec![vec![
                ScalarValue::Int64(1),
                ScalarValue::Null,
                ScalarValue::Null,
            ]]
        );
        let mk_false = run_multikey_grace_mark(&eng_mk, "rm2");
        assert_eq!(
            mk_false,
            vec![vec![
                ScalarValue::Int64(1),
                ScalarValue::Null,
                ScalarValue::Bool(false),
            ]]
        );

        // 2. Grace cross-type `Variant` join: `Int64` joined against `Variant(Int64)` must land
        //    in identical Grace partitions via canonical `hash_batch_key_cols`.
        let ls = TableSchema::from_pairs([("k", LogicalType::Int64)]);
        let rs = TableSchema::from_pairs([("k", LogicalType::Variant)]);
        let l_var = Arc::new(
            super::super::BatchTableSource::from_rows(
                ls,
                &(1..=16i64)
                    .map(|i| vec![ScalarValue::Int64(i)])
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        let r_var = Arc::new(
            super::super::BatchTableSource::from_rows(
                rs,
                &(1..=16i64)
                    .map(|i| vec![ScalarValue::Int64(i)])
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        let eng_v = make_eng(64 << 20)
            .with_table("lv", l_var)
            .with_table("rv", r_var);
        let v_rows = run_forced_grace(&eng_v, "SELECT COUNT(*) FROM lv JOIN rv ON lv.k = rv.k");
        assert_eq!(v_rows, vec![vec![ScalarValue::Int64(16)]]);

        // 3. `exec_node_into_sink` OOM retry must NOT re-execute when sink already received rows!
        struct OomOnSecondBatchSink {
            batches_seen: usize,
        }
        impl BatchSink for OomOnSecondBatchSink {
            fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
                if batch.is_empty() {
                    return Ok(());
                }
                self.batches_seen += 1;
                if self.batches_seen >= 2 {
                    return Err(EngineError::OutOfMemory);
                }
                Ok(())
            }
        }
        let two_batch_l = Arc::new(super::super::BatchTableSource::new(
            TableSchema::from_pairs([("id", LogicalType::Int64)]),
            vec![
                VectorBatch::dense(
                    vec![ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(vec![1]),
                    )],
                    1,
                    0,
                ),
                VectorBatch::dense(
                    vec![ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(vec![2]),
                    )],
                    1,
                    1,
                ),
            ],
        ));
        let two_batch_r = Arc::new(
            super::super::BatchTableSource::from_rows(
                TableSchema::from_pairs([("id", LogicalType::Int64)]),
                &[vec![ScalarValue::Int64(1)], vec![ScalarValue::Int64(2)]],
            )
            .unwrap(),
        );
        let eng_oom = make_eng(64 << 20)
            .with_table("tl", two_batch_l)
            .with_table("tr", two_batch_r);
        let qp_oom = eng_oom
            .compile_sql("SELECT tl.id FROM tl JOIN tr ON tl.id = tr.id")
            .unwrap();
        let mut oom_sink = OomOnSecondBatchSink { batches_seen: 0 };
        let err = eng_oom
            .execute_into_sink(
                &qp_oom,
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut oom_sink,
            )
            .unwrap_err();
        assert!(matches!(err, QueryError::Engine(EngineError::OutOfMemory)));
        assert_eq!(
            oom_sink.batches_seen, 2,
            "sink must NOT be re-invoked after emitting batch 1"
        );

        // 4. `UnnestOp::execute_list_fast` outer-NULL must NOT leak `ABSENT` from `values[0]`.
        let mut vals_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 42]));
        vals_col.set_absent(0);
        let list_col = ColumnVector::new(
            LogicalType::List(Box::new(LogicalType::Int64)),
            ColumnData::List {
                offsets: vec![0, 0, 2],
                values: Box::new(vals_col),
            },
        );
        let in_b = VectorBatch::dense(vec![list_col], 2, 0);
        let mut unnest = UnnestOp {
            col: 0,
            outer: true,
            with_ordinality: false,
            standalone: true,
            out_schema: vec![LogicalType::Int64],
            cur_batch: None,
            cur_row: 0,
            cur_item: 0,
            next_sub_seq: 0,
        };
        let mut out_b = None;
        let _ = unnest.execute(Some(in_b), &mut out_b).unwrap();
        let out_b = out_b.expect("unnest output");
        assert_eq!(out_b.len(), 3);
        assert!(!out_b.columns[0].is_valid(0));
        assert!(
            !out_b.columns[0].is_absent(0),
            "outer-NULL row must be NULL, not ABSENT"
        );
        assert!(out_b.columns[0].is_absent(1), "real element 0 keeps ABSENT");
        assert_eq!(
            out_b.columns[0].slice_row_typed_scalar(2),
            ScalarValue::Int64(42)
        );
    }

    #[test]
    fn sql_search_builtin_and_scan_hint_text_pushdown() {
        use super::super::sources::{BatchTableSource, TableSource};
        use crate::lang::sql::TableSchema;
        use crate::model::columnar::ScanPredicate;

        struct HintCaptureSource {
            inner: BatchTableSource,
            captured: Arc<SyncLock<Vec<ScanHint>>>,
        }
        impl TableSource for HintCaptureSource {
            fn table_schema(&self) -> TableSchema {
                self.inner.table_schema()
            }
            fn open_source(
                &self,
                projection: Option<&[usize]>,
                predicates: &[ScanPredicate],
                dynamic_filter: Option<Arc<DynamicFilterSlot>>,
                budget: Option<Arc<dyn BudgetAccount>>,
                exec: &dyn Executor,
                cancel: &dyn CancelToken,
            ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
                self.inner
                    .open_source(projection, predicates, dynamic_filter, budget, exec, cancel)
            }
            fn open_source_with_hint(
                &self,
                projection: Option<&[usize]>,
                predicates: &[ScanPredicate],
                dynamic_filter: Option<Arc<DynamicFilterSlot>>,
                budget: Option<Arc<dyn BudgetAccount>>,
                hint: &ScanHint,
                exec: &dyn Executor,
                cancel: &dyn CancelToken,
            ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError> {
                self.captured.with(|v| v.push(hint.clone()));
                self.open_source(projection, predicates, dynamic_filter, budget, exec, cancel)
            }
        }

        let schema =
            TableSchema::from_pairs([("id", LogicalType::Int64), ("body", LogicalType::Utf8)]);
        let inner = BatchTableSource::from_rows(
            schema,
            &[
                vec![
                    ScalarValue::Int64(1),
                    ScalarValue::Utf8(String::from("Rust fast storage engine")),
                ],
                vec![
                    ScalarValue::Int64(2),
                    ScalarValue::Utf8(String::from("Python slow script")),
                ],
                vec![
                    ScalarValue::Int64(3),
                    ScalarValue::Utf8(String::from("RUST engine: Über-fast!")),
                ],
                vec![ScalarValue::Int64(4), ScalarValue::Null],
            ],
        )
        .unwrap();
        let captured = Arc::new(SyncLock::new(Vec::new()));
        let eng = QueryEngine::new().with_table(
            "docs",
            Arc::new(HintCaptureSource {
                inner,
                captured: Arc::clone(&captured),
            }),
        );

        let run_ids = |sql: &str| -> Vec<i64> {
            captured.with(Vec::clear);
            let plan = eng.compile_sql(sql).unwrap();
            let res = eng
                .execute(
                    &plan,
                    &InlineExecutor,
                    &crate::host::NeverCancel,
                    &crate::host::NoopClock,
                )
                .unwrap();
            res.rows()
                .into_iter()
                .map(|r| match r[0] {
                    ScalarValue::Int64(v) => v,
                    _ => panic!("expected i64"),
                })
                .collect()
        };

        // 1. SQL `search(body, 'rust engine')` matches rows 1 & 3 (case-folded AND-match; NULL -> NULL).
        assert_eq!(
            run_ids("SELECT id FROM docs WHERE search(body, 'rust engine') ORDER BY id"),
            vec![1, 3]
        );
        let hints = captured.with(|v| v.clone());
        assert_eq!(hints.len(), 1);
        assert_eq!(
            hints[0].text_hints,
            vec![(1, TextSearchHint::FullText(String::from("rust engine")))]
        );

        // 2. Empty query returns 0 rows.
        assert_eq!(
            run_ids("SELECT id FROM docs WHERE search(body, '   ')"),
            Vec::<i64>::new()
        );

        // 3. Compound LIKE + ILIKE + contains pushdown maps original col index 1.
        assert_eq!(
            run_ids(
                "SELECT id FROM docs WHERE body LIKE '%storage%' AND body ILIKE '%rust%' AND contains(body, 'fast')"
            ),
            vec![1]
        );
        let hints = captured.with(|v| v.clone());
        assert_eq!(hints.len(), 1);
        assert_eq!(
            hints[0].text_hints,
            vec![
                (
                    1,
                    TextSearchHint::Like {
                        pattern: String::from("%storage%"),
                        case_insensitive: false,
                    }
                ),
                (
                    1,
                    TextSearchHint::Like {
                        pattern: String::from("%rust%"),
                        case_insensitive: true,
                    }
                ),
                (1, TextSearchHint::Contains(String::from("fast"))),
            ]
        );

        // 4. `BinaryOp::RegexMatch` (both case-sensitive and `REGEX_FLAG_CI`) extracts `TextSearchHint::Regex`.
        captured.with(Vec::clear);
        let mut plan = PlanArena::new();
        let sc = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: crate::ir::ScanSourceId::Named(String::from("docs")),
                projection: Some(vec![0, 1]),
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Int64, LogicalType::Utf8],
            vec![String::from("id"), String::from("body")],
        );
        let c1 = plan.exprs_mut().col(ColId(1));
        let re_cs = plan
            .exprs_mut()
            .lit_expr(ScalarValue::Utf8(BinaryOp::encode_regex_spec(
                BinaryOp::REGEX_FLAG_UNICODE,
                "stor.*eng",
            )));
        let re_ci = plan
            .exprs_mut()
            .lit_expr(ScalarValue::Utf8(BinaryOp::encode_regex_spec(
                BinaryOp::REGEX_FLAG_UNICODE | BinaryOp::REGEX_FLAG_CI,
                "rust",
            )));
        let p1 = plan.exprs_mut().binary(BinaryOp::RegexMatch, c1, re_cs);
        let p2 = plan.exprs_mut().binary(BinaryOp::RegexMatch, c1, re_ci);
        let both = plan.exprs_mut().binary(BinaryOp::And, p1, p2);
        let filt = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Filter {
                input: sc,
                predicate: both,
            },
            vec![LogicalType::Int64, LogicalType::Utf8],
            vec![String::from("id"), String::from("body")],
        );
        plan.set_root(filt);
        let qp = QueryPlan {
            logical_plan: plan.clone(),
            optimized: crate::engine::opt::OptimizedPlan {
                plan,
                stats: Default::default(),
            },
            output_names: vec![String::from("id"), String::from("body")],
            output_schema: vec![LogicalType::Int64, LogicalType::Utf8],
            param_names: Vec::new(),
        };
        let out = execute_plan(
            &eng,
            &qp,
            &InlineExecutor,
            &crate::host::NeverCancel,
            &crate::host::NoopClock,
        )
        .unwrap();
        assert_eq!(out.row_count(), 1);
        assert_eq!(out.rows()[0][0], ScalarValue::Int64(1));
        let hints = captured.with(|v| v.clone());
        assert_eq!(
            hints[0].text_hints,
            vec![
                (1, TextSearchHint::Regex(String::from("stor.*eng"))),
                (1, TextSearchHint::Regex(String::from("(?i)rust"))),
            ]
        );
    }
}
