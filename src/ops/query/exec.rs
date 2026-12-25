//! Vectorized execution driver mapping every physical [`crate::ir::PlanOp`] onto
//! [`crate::engine`] operators.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::engine::stdlib::{scalar_to_f64, scalar_to_string, scalars_to_column};
use crate::engine::{
    ArtifactStore, BatchSink, BudgetPool, CollectBatchSink, DynMorselSource, EngineConfig,
    EngineError, FilterOp, HashJoinBuildSink, HashJoinProbeOp, HashJoinRightEmitSource,
    JoinBuildArtifact, LimitSink, OpFactory, OperatorProfile, OrdScalar, PipelineGraph,
    PipelineStage, ProjectOp, PushOperator, QueryProfile, Sink, StageId, aggregate_batches,
    eval_expr_arena, hash_join_batches,
};
use crate::host::{CancelToken, Clock, Executor};
use crate::ir::{
    AggOp, AggregateSpec, ColId, EvalDialect, ExprArena, ExprId, ExprNode, JoinKind, PlanArena,
    PlanId, PlanOp, SetOpKind,
};
use crate::model::columnar::{
    BudgetAccount, ColumnData, ColumnVector, DynamicFilterSlot, LogicalType, OwnedBatch,
    ScalarValue,
};

use super::{
    OwnedBatchMorselSource, QueryEngine, QueryError, QueryPlan, QueryResult, QueryStreamResult,
    make_batch, rows_to_batch, single_col_batch,
};

const MAX_RECURSIVE_ITERS: usize = 10_000;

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
        .options
        .engine
        .budget_pool
        .clone()
        .unwrap_or_else(|| {
            Arc::new(BudgetPool::new(
                engine.options.engine.memory_limit,
                engine.options.engine.spill_io.clone(),
            ))
        })
}

#[inline]
fn col_name(names: &[String], idx: usize) -> String {
    names
        .get(idx)
        .cloned()
        .unwrap_or_else(|| alloc::format!("col_{idx}"))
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

enum OpenInput {
    External(usize),
    UpstreamBatches(Vec<StageId>),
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

struct PendingDynFilter {
    slot: Arc<DynamicFilterSlot>,
    build_sid: StageId,
    probe_col: usize,
}

struct DagBuilder {
    graph: PipelineGraph,
    sources: Vec<Box<dyn DynMorselSource<'static>>>,
    exprs: Arc<ExprArena>,
}

impl DagBuilder {
    fn new(config: EngineConfig, exprs: Arc<ExprArena>) -> Self {
        Self {
            graph: PipelineGraph::empty(config),
            sources: Vec::new(),
            exprs,
        }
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

    fn push_source(&mut self, src: Box<dyn DynMorselSource<'static>>) -> usize {
        self.sources.push(src);
        self.sources.len() - 1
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
}

pub(super) fn execute_plan_into_sink(
    engine: &QueryEngine,
    plan: &QueryPlan,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    sink: &mut dyn BatchSink,
) -> Result<QueryStreamResult, QueryError> {
    execute_plan_with_budget(
        engine,
        plan,
        resolve_budget(engine),
        exec,
        cancel,
        clock,
        sink,
    )
}

fn execute_plan_with_budget(
    engine: &QueryEngine,
    plan: &QueryPlan,
    budget: Arc<BudgetPool>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    sink: &mut dyn BatchSink,
) -> Result<QueryStreamResult, QueryError> {
    let t0 = clock.now_ns();
    let mut run_plan = plan.optimized.plan.clone();
    substitute_params(run_plan.exprs_mut(), &engine.params)?;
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
    };
    let root = run_plan.root().ok_or_else(|| invalid_plan("empty plan"))?;
    let mut use_dag = can_lower_to_dag(&run_plan, root, false);
    let (names, schema) = loop {
        if use_dag {
            match state.exec_dag_into_sink(&run_plan, root, sink) {
                Ok(meta) => break meta,
                Err(QueryError::Engine(EngineError::OutOfMemory))
                    if state.budget.spill_io().is_some()
                        && subtree_has_hash_join(&run_plan, root) =>
                {
                    state.force_grace_join = true;
                    use_dag = false;
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        let (names, schema, batches) = state.eval_node(&run_plan, root)?;
        for b in batches {
            sink.push_batch(b)?;
        }
        sink.finish()?;
        break (names, schema);
    };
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
    let budget = resolve_budget(engine);
    let mut sink = if budget.spill_io().is_none() {
        CollectBatchSink::with_reservation(budget.register_reservation(0))
    } else {
        CollectBatchSink::new()
    };
    let res = execute_plan_with_budget(engine, plan, budget, exec, cancel, clock, &mut sink)?;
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
            let name = String::from(arena.param_name(pidx).unwrap_or(""));
            let val = params
                .get(&name)
                .cloned()
                .ok_or_else(|| invalid_plan("missing query parameter binding"))?;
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
        match *agg {
            AggOp::CountDistinct(c) | AggOp::SumDistinct(c) | AggOp::AvgDistinct(c) => {
                if dist_col.is_some_and(|d| d != c) {
                    return None;
                }
                dist_col = Some(c);
            }
            _ => {}
        }
    }
    let d = dist_col?;
    spec.aggs
        .iter()
        .all(|a| {
            matches!(
                *a,
                AggOp::CountDistinct(c)
                    | AggOp::SumDistinct(c)
                    | AggOp::AvgDistinct(c)
                    | AggOp::Min(c)
                    | AggOp::Max(c)
                    if c == d
            )
        })
        .then_some(d)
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
        | PlanOp::Limit { .. } => true,
        PlanOp::HashAggregate { spec, .. } => {
            !spec.aggs.iter().any(|a| {
                matches!(
                    a,
                    AggOp::CountDistinct(_) | AggOp::SumDistinct(_) | AggOp::AvgDistinct(_)
                )
            }) || single_distinct_agg_col(spec).is_some()
        }
        PlanOp::Distinct { on_cols, .. } => on_cols.is_empty() && !node.output_schema.is_empty(),
        PlanOp::HashJoin { spec, .. } => !force_grace_join && !spec.left_keys.is_empty(),
        PlanOp::SetOp {
            kind: SetOpKind::Union,
            all: true,
            left,
            right,
        } => {
            let (Some(ln), Some(rn)) = (plan.node(*left), plan.node(*right)) else {
                return false;
            };
            !ln.output_schema.is_empty()
                && ln.output_schema == rn.output_schema
                && (node.output_schema.is_empty() || ln.output_schema == node.output_schema)
        }
        _ => false,
    }
}

fn can_push_df(
    plan: &PlanArena,
    left: PlanId,
    spec: &crate::ir::JoinSpec,
    force_grace_join: bool,
) -> bool {
    spec.dynamic_filter.enabled
        && matches!(spec.kind, JoinKind::Inner | JoinKind::Semi)
        && !spec.key_null_eq(0)
        && find_df_scan_col(plan, left, spec.left_keys[0], force_grace_join)
            == Some(spec.left_keys[0])
}

fn find_df_scan_col(
    plan: &PlanArena,
    id: PlanId,
    probe_col: usize,
    force_grace_join: bool,
) -> Option<usize> {
    let node = plan.node(id)?;
    match &node.op {
        PlanOp::Scan { .. } => (probe_col < node.output_schema.len()).then_some(probe_col),
        PlanOp::Filter { input, .. } => find_df_scan_col(plan, *input, probe_col, force_grace_join),
        PlanOp::Project { input, exprs } => {
            let eid = *exprs.get(probe_col)?;
            let ExprNode::Col(ColId(c)) = plan.exprs().node(eid)? else {
                return None;
            };
            find_df_scan_col(plan, *input, c as usize, force_grace_join)
        }
        PlanOp::HashJoin { left, spec, .. } if !force_grace_join && !spec.left_keys.is_empty() => {
            if can_push_df(plan, *left, spec, force_grace_join)
                || plan
                    .node(*left)
                    .is_none_or(|ln| probe_col >= ln.output_schema.len())
            {
                return None;
            }
            find_df_scan_col(plan, *left, probe_col, force_grace_join)
        }
        _ => None,
    }
}

fn subtree_has_hash_join(plan: &PlanArena, id: PlanId) -> bool {
    let Some(node) = plan.node(id) else {
        return false;
    };
    if matches!(node.op, PlanOp::HashJoin { .. }) {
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
    output_names: &[String],
) -> bool {
    exprs.len() == 1
        && matches!(plan.exprs().node(exprs[0]), Some(ExprNode::Col(ColId(0))))
        && output_names.len() == 1
        && output_names[0] == "value"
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

    fn eval_node(&mut self, plan: &PlanArena, id: PlanId) -> Result<EvalOut, QueryError> {
        check_cancel(self.cancel)?;
        if can_lower_to_dag(plan, id, self.force_grace_join) {
            let mut collect = if self.budget.spill_io().is_none() {
                CollectBatchSink::with_reservation(self.budget.register_reservation(0))
            } else {
                CollectBatchSink::new()
            };
            match self.exec_dag_into_sink(plan, id, &mut collect) {
                Ok((names, expected_schema)) => {
                    let batches = collect.into_batches();
                    return Ok((
                        names,
                        infer_batch_schema(&batches, &expected_schema),
                        batches,
                    ));
                }
                Err(QueryError::Engine(EngineError::OutOfMemory))
                    if !self.force_grace_join
                        && self.budget.spill_io().is_some()
                        && subtree_has_hash_join(plan, id) =>
                {
                    let prev = self.force_grace_join;
                    self.force_grace_join = true;
                    let res = self.eval_node(plan, id);
                    self.force_grace_join = prev;
                    return res;
                }
                Err(e) => return Err(e),
            }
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
            ..self.engine.options.engine.clone()
        };
        let mut dag = DagBuilder::new(cfg, Arc::new(plan.exprs().clone()));
        let lowered = self.lower_dag_node(plan, id, &mut dag, None, false)?;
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
            .lower_dag_node(plan, child, dag, None, zero_col)?
            .into_open(dialect);
        if st.dialect == dialect {
            return Ok(st);
        }
        let (id, names, schema) = dag.commit_lowered(Lowered::Open(st));
        Ok(Lowered::Stage { id, names, schema }.into_open(dialect))
    }

    fn lower_dag_node(
        &mut self,
        plan: &PlanArena,
        id: PlanId,
        dag: &mut DagBuilder,
        pending_df: Option<PendingDynFilter>,
        zero_col_scan: bool,
    ) -> Result<Lowered, QueryError> {
        check_cancel(self.cancel)?;
        let node = plan
            .node(id)
            .ok_or_else(|| invalid_plan("PlanId out of bounds"))?;
        let dialect = node.dialect;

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
            PlanOp::Scan {
                source,
                projection,
                pushed_predicates,
            } => {
                let src = self
                    .engine
                    .resolve_source(source)
                    .ok_or_else(|| invalid_plan("scan source not registered"))?;
                let eff_proj: Option<&[usize]> =
                    if zero_col_scan && pushed_predicates.is_empty() && pending_df.is_none() {
                        Some(&[])
                    } else {
                        projection.as_deref()
                    };
                let (df_slot, deps) = match pending_df {
                    Some(pdf) if pdf.probe_col < node.output_schema.len() => {
                        (Some(pdf.slot), vec![pdf.build_sid])
                    }
                    _ => (None, Vec::new()),
                };
                let budget_acct: Arc<dyn BudgetAccount> =
                    Arc::clone(&self.budget) as Arc<dyn BudgetAccount>;
                let morsel_src = src.open_source(
                    eff_proj,
                    pushed_predicates,
                    df_slot,
                    Some(budget_acct),
                    self.exec,
                    self.cancel,
                )?;
                let schema = if eff_proj == Some(&[]) {
                    Vec::new()
                } else {
                    node.output_schema.clone()
                };
                let src_idx = dag.push_source(morsel_src);
                Ok(Lowered::Open(OpenStage::new(
                    OpenInput::External(src_idx),
                    deps,
                    dialect,
                    node.output_names.clone(),
                    schema,
                )))
            }
            PlanOp::Filter { input, predicate } => {
                let mut st = self
                    .lower_dag_node(plan, *input, dag, pending_df, false)?
                    .into_open(dialect);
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
                    return self.lower_dag_node(plan, *input, dag, None, false);
                }
                let child_df = pending_df.and_then(|mut pdf| {
                    let eid = *exprs.get(pdf.probe_col)?;
                    if let Some(ExprNode::Col(ColId(c))) = plan.exprs().node(eid) {
                        pdf.probe_col = c as usize;
                        Some(pdf)
                    } else {
                        None
                    }
                });
                let mut st = self
                    .lower_dag_node(plan, *input, dag, child_df, false)?
                    .into_open(dialect);
                if st.project.is_none() && st.ops.is_empty() && st.dialect == dialect {
                    st.project = Some((Arc::clone(&dag.exprs), exprs.clone()));
                } else {
                    let (arena, ex) = (Arc::clone(&dag.exprs), exprs.clone());
                    st.ops.push(OpenOp::Plain(Arc::new(move || {
                        Box::new(ProjectOp::from_arena((*arena).clone(), ex.clone(), dialect))
                    })));
                }
                st.names = node.output_names.clone();
                st.schema = node.output_schema.clone();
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
                        ..
                    }) = plan.node(*input).map(|n| &n.op)
                    && pushed_predicates.is_empty()
                {
                    if let Some(cnt) = self
                        .engine
                        .resolve_source(source)
                        .and_then(|s| s.exact_row_count())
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
                let df_slot = can_push_df(plan, *left, spec, self.force_grace_join)
                    .then(|| Arc::new(DynamicFilterSlot::new()));
                let r_st = self.lower_open(plan, *right, dag, dialect, false)?;
                let mut build_sink = HashJoinBuildSink::new(spec.clone());
                if let Some(slot) = &df_slot {
                    build_sink = build_sink.with_dynamic_filter_slot(Arc::clone(slot));
                }
                let build_sid = dag.commit_open(r_st, Sink::Custom(Arc::new(build_sink)));

                let left_df = if let Some(slot) = df_slot {
                    Some(PendingDynFilter {
                        slot,
                        build_sid,
                        probe_col: spec.left_keys[0],
                    })
                } else {
                    pending_df.filter(|pdf| {
                        plan.node(*left)
                            .is_some_and(|ln| pdf.probe_col < ln.output_schema.len())
                    })
                };
                let l_low = self.lower_dag_node(plan, *left, dag, left_df, false)?;
                let left_schema = l_low.schema().to_vec();
                let mut probe_st = l_low.into_open(dialect);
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
                probe_st.names = node.output_names.clone();
                probe_st.schema = node.output_schema.clone();

                if matches!(spec.kind, JoinKind::Right | JoinKind::Full) {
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
                            .with_output_schema(node.output_schema.clone()),
                    );
                    Ok(Lowered::Open(OpenStage::new(
                        OpenInput::UpstreamBatches(vec![probe_sid, right_emit_sid]),
                        Vec::new(),
                        dialect,
                        node.output_names.clone(),
                        node.output_schema.clone(),
                    )))
                } else {
                    Ok(Lowered::Open(probe_st))
                }
            }
            PlanOp::SetOp {
                kind: SetOpKind::Union,
                all: true,
                left,
                right,
            } => {
                let l_low = self.lower_dag_node(plan, *left, dag, None, false)?;
                let (l_sid, l_names, l_schema) = dag.commit_lowered(l_low);
                let r_low = self.lower_dag_node(plan, *right, dag, None, false)?;
                let (r_sid, _, _) = dag.commit_lowered(r_low);
                Ok(Lowered::Open(OpenStage::new(
                    OpenInput::UpstreamBatches(vec![l_sid, r_sid]),
                    Vec::new(),
                    dialect,
                    if node.output_names.is_empty() {
                        l_names
                    } else {
                        node.output_names.clone()
                    },
                    if node.output_schema.len() == l_schema.len() {
                        node.output_schema.clone()
                    } else {
                        l_schema
                    },
                )))
            }
            _ => unreachable!("can_lower_to_dag guarded"),
        }
    }

    #[inline]
    fn seed(&self) -> u64 {
        self.engine.options.engine.hash_seed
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
        spec: &crate::ir::JoinSpec,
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
            PlanOp::Unnest {
                input,
                col,
                with_ordinality,
                outer,
            } => {
                let (_, in_schema, batches) = self.eval_node(plan, *input)?;
                let out = self.exec_unnest(
                    &batches,
                    &in_schema,
                    &node.output_schema,
                    *col,
                    *with_ordinality,
                    *outer,
                )?;
                self.finish_op(
                    "Unnest",
                    count_rows(&batches),
                    out,
                    t0,
                    0,
                    node.output_names.clone(),
                    node.output_schema.clone(),
                )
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
            PlanOp::Unpivot {
                input,
                value_cols,
                value_col_names,
                name_col,
                value_col,
                include_nulls,
            } => {
                let (in_names, in_schema, batches) = self.eval_node(plan, *input)?;
                let (on, os, out) = self.exec_unpivot(
                    &batches,
                    &in_names,
                    &in_schema,
                    &node.output_schema,
                    value_cols,
                    value_col_names,
                    name_col,
                    value_col,
                    *include_nulls,
                )?;
                let out_names = pick_names(&node.output_names, &on, os.len());
                self.finish_op("Unpivot", count_rows(&batches), out, t0, 0, out_names, os)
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
                Ok((
                    node.output_names.clone(),
                    node.output_schema.clone(),
                    rows_to_batch(&node.output_schema, &rows)?,
                ))
            }
            PlanOp::Summarize { input } => {
                let (in_names, in_schema, batches) = self.eval_node(plan, *input)?;
                let out =
                    self.exec_summarize(&in_names, &in_schema, &batches, &node.output_schema)?;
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
                    let (b, p) = (fmt(plan, *input), prof.format_explain_analyze());
                    alloc::format!(
                        "== Optimized Physical Plan ==\n{b}\n== Execution Profile ==\n{p}"
                    )
                } else {
                    let lp = &self.plan_ref.logical_plan;
                    let lr = lp.root().map(|r| match lp.node(r).map(|n| &n.op) {
                        Some(PlanOp::Explain { input: i, .. }) => *i,
                        _ => r,
                    });
                    let (ls, os) = (
                        lr.map_or_else(String::new, |r| fmt(lp, r)),
                        fmt(plan, *input),
                    );
                    alloc::format!("== Logical Plan ==\n{ls}\n== Optimized Physical Plan ==\n{os}")
                };
                Ok((
                    node.output_names.clone(),
                    node.output_schema.clone(),
                    single_col_batch(LogicalType::Utf8, &[ScalarValue::Utf8(text)])?,
                ))
            }
            PlanOp::Embed { input, lang, body } => {
                let (base_lang, mode) = super::validate_embed_tag(lang)?;
                let (in_names, in_batches) = match input {
                    Some(inp) => {
                        let (ns, _, bs) = self.eval_node(plan, *inp)?;
                        (ns, bs)
                    }
                    None => (Vec::new(), Vec::new()),
                };
                #[cfg(feature = "lang-jq")]
                let handled_jq = (base_lang == "jq" && !self.engine.embeds.is_custom("jq"))
                    .then(|| {
                        super::jq_wire::eval_jq_embed_batches(
                            body,
                            &in_names,
                            &in_batches,
                            Some(self.engine),
                            &self.engine.embeds,
                            Some(self.clock),
                            Some(self.cancel),
                        )
                    })
                    .transpose()?;
                #[cfg(not(feature = "lang-jq"))]
                let handled_jq: Option<(Vec<String>, Vec<OwnedBatch>)> = None;
                #[cfg(feature = "lang-sq")]
                let handled_sq = (handled_jq.is_none()
                    && base_lang == "sq"
                    && !self.engine.embeds.is_custom("sq"))
                .then(|| {
                    super::sq_wire::eval_sq_embed_batches(
                        body,
                        &in_names,
                        &in_batches,
                        Some(self.engine),
                        Some(self.clock),
                        Some(self.cancel),
                    )
                })
                .transpose()?;
                #[cfg(not(feature = "lang-sq"))]
                let handled_sq: Option<(Vec<String>, Vec<OwnedBatch>)> = {
                    let _ = &in_names;
                    None
                };
                let (names, batches) = match handled_jq.or(handled_sq) {
                    Some(res) => res,
                    None => self
                        .engine
                        .embeds
                        .get(&base_lang)
                        .ok_or_else(|| {
                            QueryError::Embed(alloc::format!(
                                "no embed provider registered for '~{base_lang}{{...}}'"
                            ))
                        })?
                        .eval_embed(&base_lang, body, &in_batches)?,
                };
                let (out_names, out_batches) = apply_sql_embed_mode(mode, names, batches)?;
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
                let (names, out) = super::jq_wire::eval_jq_program_on_batches(
                    program,
                    &in_names,
                    &in_batches,
                    Some(self.engine),
                    &self.engine.embeds,
                    Some(self.clock),
                    Some(self.cancel),
                    false,
                )?;
                Ok((names, vec![LogicalType::Variant], out))
            }
            _ => Err(invalid_plan("operator must be lowered to PipelineGraph")),
        }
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
        let (mut all_rows, mut working): (Vec<Vec<ScalarValue>>, Vec<Vec<ScalarValue>>) =
            (Vec::new(), Vec::new());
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
                    if let Some(old) = prev {
                        self.cte_tables.insert(key_name.clone(), old);
                    } else {
                        self.cte_tables.remove(&key_name);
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
        spec: &crate::ir::JoinSpec,
    ) -> Result<(Vec<OwnedBatch>, u64), EngineError> {
        if !spec.left_keys.is_empty() {
            return self.run_hash_join(l_batches, l_schema, r_batches, r_schema, spec);
        }
        // Cross/theta join: attach synthetic constant `0i64` join key to both sides, run hash join,
        // and strip the synthetic columns from output.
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

    fn exec_unnest(
        &self,
        batches: &[OwnedBatch],
        in_schema: &[LogicalType],
        out_schema: &[LogicalType],
        col: usize,
        with_ordinality: bool,
        outer: bool,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let standalone =
            out_schema.len() == 1 + usize::from(with_ordinality) && in_schema.len() == 1;
        let input = BudgetedRows::from_batches(batches, &self.budget, self.cancel)?;
        let mut out = BudgetedRows::new(&self.budget);
        for (ridx, row) in input.rows.iter().enumerate() {
            check_cancel_every(self.cancel, ridx, 1023)?;
            let items = match row.get(col) {
                Some(ScalarValue::List(xs)) => xs.as_slice(),
                _ => &[],
            };
            let mut emit =
                |item: ScalarValue, ord: Option<ScalarValue>| -> Result<(), EngineError> {
                    let mut r = if standalone {
                        vec![item]
                    } else {
                        let mut c = row.clone();
                        c.push(item);
                        c
                    };
                    if let Some(o) = ord {
                        r.push(o);
                    }
                    out.push(r)
                };
            if items.is_empty() && outer {
                emit(
                    ScalarValue::Null,
                    with_ordinality.then_some(ScalarValue::Null),
                )?;
            } else {
                for (idx, item) in items.iter().enumerate() {
                    emit(
                        item.clone(),
                        with_ordinality.then_some(ScalarValue::Int64((idx + 1) as i64)),
                    )?;
                }
            }
        }
        out.into_batches(out_schema)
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
            BudgetedRows::from_batches(batches, &self.budget, self.cancel)?
                .rows
                .into_iter()
                .filter_map(|r| r.get(on_col).filter(|v| !v.is_null_or_absent()).cloned())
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
        let agg_defaults: Vec<ScalarValue> = aggs
            .iter()
            .map(|(op, _)| match op {
                AggOp::CountStar
                | AggOp::Count(_)
                | AggOp::CountDistinct(_)
                | AggOp::ApproxCountDistinct(_) => ScalarValue::Int64(0),
                _ => ScalarValue::Null,
            })
            .collect();
        let agg_rows = BudgetedRows::from_batches(&agg_batches, &self.budget, self.cancel)?;
        let mut grouped_res = self.budget.register_pinned_reservation();
        let mut grouped_bytes = 0usize;
        let base_row_bytes = out_schema
            .len()
            .checked_mul(core::mem::size_of::<ScalarValue>())
            .and_then(|b| b.checked_add(g_len.saturating_mul(core::mem::size_of::<ScalarValue>())))
            .and_then(|b| b.checked_add(128))
            .ok_or(EngineError::OutOfMemory)?;
        for (ridx, r) in agg_rows.rows.into_iter().enumerate() {
            check_cancel_every(self.cancel, ridx, 255)?;
            let entry = match grouped.entry(ord_row(&r[..g_len])) {
                alloc::collections::btree_map::Entry::Occupied(o) => o.into_mut(),
                alloc::collections::btree_map::Entry::Vacant(v) => {
                    grouped_bytes = grouped_bytes
                        .checked_add(base_row_bytes)
                        .and_then(|b| b.checked_add(estimate_row_bytes(&r[..g_len])))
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
                    let vbytes = estimate_row_bytes(core::slice::from_ref(&val));
                    if vbytes > core::mem::size_of::<ScalarValue>() {
                        grouped_bytes = grouped_bytes.saturating_add(vbytes);
                        grouped_res.set_usage(grouped_bytes)?;
                    }
                    entry[g_len + pidx * aggs.len() + ai] = val;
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

    #[allow(clippy::too_many_arguments)]
    fn exec_unpivot(
        &self,
        batches: &[OwnedBatch],
        in_names: &[String],
        in_schema: &[LogicalType],
        node_output_schema: &[LogicalType],
        value_cols: &[usize],
        value_col_names: &[String],
        name_col: &str,
        value_col: &str,
        include_nulls: bool,
    ) -> Result<EvalOut, EngineError> {
        let keep: Vec<usize> = (0..in_schema.len())
            .filter(|i| !value_cols.contains(i))
            .collect();
        let mut out_names: Vec<_> = keep.iter().map(|&i| col_name(in_names, i)).collect();
        out_names.extend([String::from(name_col), String::from(value_col)]);
        let mut out_schema = project_schema(in_schema, &keep);
        out_schema.push(LogicalType::Utf8);
        out_schema.push(
            node_output_schema
                .last()
                .cloned()
                .or_else(|| value_cols.first().and_then(|&c| in_schema.get(c)).cloned())
                .unwrap_or(LogicalType::Variant),
        );
        let input = BudgetedRows::from_batches(batches, &self.budget, self.cancel)?;
        let mut out = BudgetedRows::new(&self.budget);
        for (ridx, r) in input.rows.iter().enumerate() {
            check_cancel_every(self.cancel, ridx, 1023)?;
            for (vi, &vc) in value_cols.iter().enumerate() {
                if !include_nulls && r[vc].is_null_or_absent() {
                    continue;
                }
                let mut nr: Vec<_> = keep.iter().map(|&k| r[k].clone()).collect();
                nr.extend([
                    ScalarValue::Utf8(value_col_names[vi].clone()),
                    r[vc].clone(),
                ]);
                out.push(nr)?;
            }
        }
        Ok((
            out_names,
            out_schema.clone(),
            out.into_batches(&out_schema)?,
        ))
    }

    fn exec_summarize(
        &self,
        in_names: &[String],
        in_schema: &[LogicalType],
        batches: &[OwnedBatch],
        out_schema: &[LogicalType],
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let input = BudgetedRows::from_batches(batches, &self.budget, self.cancel)?;
        let (rows, total) = (&input.rows, input.rows.len());
        let mut out = Vec::with_capacity(in_schema.len());
        for (ci, ty) in in_schema.iter().enumerate() {
            check_cancel_every(self.cancel, ci, 0)?;
            let (mut distinct, mut min_v, mut max_v, mut sum_f, mut num_cnt, mut non_null) = (
                BTreeSet::new(),
                None::<OrdScalar>,
                None::<OrdScalar>,
                0.0f64,
                0u64,
                0usize,
            );
            for r in rows {
                let v = &r[ci];
                if v.is_null_or_absent() {
                    continue;
                }
                non_null += 1;
                let ov = OrdScalar(v.clone());
                distinct.insert(ov.clone());
                min_v = Some(min_v.map_or_else(|| ov.clone(), |c| c.min(ov.clone())));
                max_v = Some(match max_v {
                    Some(c) => c.max(ov),
                    None => ov,
                });
                if let Some(f) = scalar_to_f64(v) {
                    sum_f += f;
                    num_cnt += 1;
                }
            }
            let null_pct = if total == 0 {
                0.0
            } else {
                ((total - non_null) as f64 * 100.0) / (total as f64)
            };
            let avg = if num_cnt > 0 {
                ScalarValue::Utf8(alloc::format!("{:.4}", sum_f / num_cnt as f64))
            } else {
                ScalarValue::Null
            };
            let opt_str = |m: Option<OrdScalar>| {
                m.map_or(ScalarValue::Null, |x| {
                    ScalarValue::Utf8(scalar_to_string(&x.0))
                })
            };
            out.push(vec![
                ScalarValue::Utf8(col_name(in_names, ci)),
                ScalarValue::Utf8(format_logical_type(ty)),
                opt_str(min_v),
                opt_str(max_v),
                ScalarValue::Int64(distinct.len() as i64),
                avg,
                ScalarValue::Int64(total as i64),
                ScalarValue::Float64(null_pct),
            ]);
        }
        rows_to_batch(out_schema, &out)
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

fn apply_sql_embed_mode(
    mode: Option<crate::ir::EmbedMode>,
    names: Vec<String>,
    batches: Vec<OwnedBatch>,
) -> Result<(Vec<String>, Vec<OwnedBatch>), QueryError> {
    use crate::ir::EmbedMode;
    match mode {
        Some(EmbedMode::Text) => {
            let mut store = crate::engine::vm::VmStore::new(b"");
            let text = super::jq_wire::format_rows_as_text(&batches_to_rows(&batches), &mut store);
            Ok((
                vec![String::from("text")],
                single_col_batch(LogicalType::Utf8, &[ScalarValue::Utf8(text)])?,
            ))
        }
        Some(EmbedMode::Scalar) if names.len() > 1 => {
            let vals: Vec<ScalarValue> = batches_to_rows(&batches)
                .into_iter()
                .map(|row| {
                    ScalarValue::Struct(
                        row.into_iter()
                            .enumerate()
                            .map(|(i, v)| (col_name(&names, i).into_boxed_str(), v))
                            .collect(),
                    )
                })
                .collect();
            Ok((
                vec![String::from("value")],
                single_col_batch(LogicalType::Variant, &vals)?,
            ))
        }
        Some(EmbedMode::Table) if names.len() == 1 => {
            let mut store = crate::engine::vm::VmStore::new(b"");
            let items: Vec<ScalarValue> = batches_to_rows(&batches)
                .into_iter()
                .filter_map(|mut r| r.pop())
                .map(|v| crate::engine::vm::handle_to_scalar(store.from_scalar(&v), &store))
                .flat_map(|v| match v {
                    ScalarValue::List(xs)
                        if xs.iter().all(|x| matches!(x, ScalarValue::Struct(_))) =>
                    {
                        xs
                    }
                    other => vec![other],
                })
                .collect();
            if items.is_empty() || !items.iter().all(|v| matches!(v, ScalarValue::Struct(_))) {
                return Ok((names, batches));
            }
            let src = super::BatchTableSource::from_object_entries(items.into_iter().map(|it| {
                match it {
                    ScalarValue::Struct(fs) => fs
                        .into_iter()
                        .map(|(k, v)| (String::from(k.as_ref()), v))
                        .collect(),
                    _ => Vec::new(),
                }
            }))?;
            let out_names = super::TableSource::table_schema(&src)
                .columns
                .into_iter()
                .map(|c| c.name)
                .collect();
            let out_batches = super::TableSource::scan(
                &src,
                None,
                &[],
                &crate::host::InlineExecutor,
                &crate::host::NeverCancel,
            )?;
            Ok((out_names, out_batches))
        }
        _ => Ok((names, batches)),
    }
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
        let len = b.len();
        let ind = match_col.and_then(|mc| b.columns.get(mc).cloned());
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

struct BudgetedRows {
    rows: Vec<Vec<ScalarValue>>,
    bytes: usize,
    res: crate::engine::MemoryReservation,
}

impl BudgetedRows {
    fn new(budget: &BudgetPool) -> Self {
        Self {
            rows: Vec::new(),
            bytes: 0,
            res: budget.register_pinned_reservation(),
        }
    }
    fn push(&mut self, row: Vec<ScalarValue>) -> Result<(), EngineError> {
        self.bytes = self.bytes.saturating_add(estimate_row_bytes(&row));
        self.res.set_usage(self.bytes)?;
        self.rows.push(row);
        Ok(())
    }
    fn from_batches(
        batches: &[OwnedBatch],
        budget: &BudgetPool,
        cancel: &dyn CancelToken,
    ) -> Result<Self, EngineError> {
        let mut out = Self::new(budget);
        for b in batches {
            for r in 0..b.len() {
                check_cancel_every(cancel, out.rows.len(), 1023)?;
                out.push(batch_row_scalars(b, r))?;
            }
        }
        Ok(out)
    }
    fn into_batches(self, schema: &[LogicalType]) -> Result<Vec<OwnedBatch>, EngineError> {
        rows_to_batch(schema, &self.rows)
    }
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
}
