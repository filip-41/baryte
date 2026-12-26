//! [`PipelineStage`] and multi-input topological DAG [`PipelineGraph`] scheduler.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::host::{CancelToken, Clock, Executor, SyncLock};
use crate::ir::{EvalDialect, ExprArena, ExprId};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, DynMorselSource, LogicalType, MorselSource, OwnedBatch, VectorBatch,
};

use super::super::budget::{
    BudgetPool, CombinedCancel, StageCancel, estimate_batch_untracked_bytes,
};
use super::super::filter::{FilterRegexCache, apply_filter_arena_cached};
use super::super::profile::{OperatorProfile, QueryProfile};
use super::super::project::{apply_project_arena, project_schema_arena};
use super::super::{EngineConfig, EngineError};
use super::StageId;
use super::ops::{ArtifactOpFactory, ArtifactSourceFactory, OpFactory, OpStatus, PushOperator};
use super::sinks::{OrderedStream, PipelineSink, Sink, SinkContext, WorkerSink};
use super::spool::{
    ArtifactStore, BatchSink, BatchSpool, CollectBatchSink, CountingSink, MultiSpoolSource,
    SpillableBudgetAccount, SpoolBatchSink, StageArtifact, push_all_batches, take_to_owned_batch,
};

#[derive(Clone)]
enum StageOpFactory {
    Plain(OpFactory),
    Artifact(ArtifactOpFactory),
}

/// One parallel execution stage (`Filter` -> `Project` -> optional worker-local `PushOperator`s ->
/// [`PipelineSink`]).
#[derive(Clone)]
pub struct PipelineStage {
    dialect: EvalDialect,
    filter: Option<(Arc<ExprArena>, ExprId)>,
    project: Option<(Arc<ExprArena>, Vec<ExprId>)>,
    op_factories: Vec<StageOpFactory>,
    sink: Arc<dyn PipelineSink>,
    output_schema: Option<Vec<LogicalType>>,
}

impl fmt::Debug for PipelineStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineStage")
            .field("dialect", &self.dialect)
            .field("sink", &self.sink.name())
            .field("op_factories", &self.op_factories.len())
            .finish()
    }
}

impl Default for PipelineStage {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! stage_setters {
    ($self_pat:ident, $get_stage:expr; $( $(#[$meta:meta])* fn $name:ident($($arg:ident: $ty:ty),+) => |$st:ident| $body:expr; )*) => {
        $(
            $(#[$meta])*
            #[inline]
            #[must_use]
            pub fn $name(mut $self_pat, $($arg: $ty),+) -> Self {
                if let Some($st) = $get_stage { $body; }
                $self_pat
            }
        )*
    };
}

macro_rules! shared_stage_setters {
    ($self_pat:ident, $get_stage:expr) => {
        stage_setters!($self_pat, $get_stage;
            /// Sets the [`EvalDialect`] governing filter, projection, and sink comparison semantics.
            fn with_dialect(dialect: EvalDialect) => |st| st.dialect = dialect;
            /// Attaches an arena-indexed residual vectorized filter evaluated in-place on every scan batch.
            fn with_filter_arena(arena: Arc<ExprArena>, expr: ExprId) => |st| st.filter = Some((arena, expr));
            /// Attaches an arena-indexed vectorized projection list evaluated after any filter.
            fn with_project_arena(arena: Arc<ExprArena>, exprs: Vec<ExprId>) => |st| st.project = Some((arena, exprs));
            /// Sets the terminal [`Sink`] operator for this stage.
            fn with_sink(sink: Sink) => |st| st.sink = sink.into_pipeline_sink();
            /// Sets an open [`PipelineSink`] implementation directly on this stage.
            fn with_pipeline_sink(sink: Arc<dyn PipelineSink>) => |st| st.sink = sink;
            /// Appends a worker-local [`PushOperator`] factory run inside each parallel worker.
            fn with_operator_factory(factory: OpFactory) => |st| st.op_factories.push(StageOpFactory::Plain(factory));
            /// Appends a worker-local [`PushOperator`] factory with access to upstream [`ArtifactStore`].
            fn with_artifact_operator_factory(factory: ArtifactOpFactory) => |st| st.op_factories.push(StageOpFactory::Artifact(factory));
        );
    };
}

impl PipelineStage {
    /// Creates a new stage with [`EvalDialect::Sql3vl`] and [`Sink::Collect`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            dialect: EvalDialect::Sql3vl,
            filter: None,
            project: None,
            op_factories: Vec::new(),
            sink: Arc::new(Sink::Collect),
            output_schema: None,
        }
    }

    shared_stage_setters!(self, Some(&mut self));

    stage_setters!(self, Some(&mut self);
        /// Declares the post-operator schema entering the stage sink (used when zero rows are produced).
        fn with_output_schema(schema: Vec<LogicalType>) => |st| st.output_schema = Some(schema);
    );
}

#[derive(Clone)]
enum StageInputSpec {
    External(usize),
    UpstreamBatches(Vec<StageId>),
    ArtifactSource(ArtifactSourceFactory),
}

#[derive(Clone)]
struct DagNode {
    id: StageId,
    stage: PipelineStage,
    deps: Vec<StageId>,
    input: StageInputSpec,
}

/// Topological multi-input DAG execution graph driving parallel stages over external
/// [`DynMorselSource`]s and inter-stage [`ArtifactStore`] / `BatchSpool` barriers.
pub struct PipelineGraph {
    config: EngineConfig,
    nodes: Vec<DagNode>,
    output_stage: Option<StageId>,
}

impl Default for PipelineGraph {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineGraph {
    /// Creates a single-stage [`PipelineGraph`] with default [`EngineConfig`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(EngineConfig::default())
    }
    /// Creates a single-stage [`PipelineGraph`] with `config`.
    #[inline]
    #[must_use]
    pub fn with_config(config: EngineConfig) -> Self {
        let mut g = Self::empty(config);
        let root = g.add_source_stage(0, Vec::new(), PipelineStage::new());
        g.output_stage = Some(root);
        g
    }
    /// Creates an empty multi-input DAG [`PipelineGraph`] with `config`.
    #[inline]
    #[must_use]
    pub const fn empty(config: EngineConfig) -> Self {
        Self {
            config,
            nodes: Vec::new(),
            output_stage: None,
        }
    }
    /// Attaches a [`BudgetPool`] enforcing memory limits across all stages and operators.
    #[must_use]
    pub fn with_budget(mut self, budget: Arc<BudgetPool>) -> Self {
        self.config.budget_pool = Some(budget);
        self
    }

    shared_stage_setters!(self, self.nodes.last_mut().map(|n| &mut n.stage));

    /// Appends a linear downstream [`PipelineStage`] consuming the previous stage's [`BatchSpool`].
    #[inline]
    #[must_use]
    pub fn then_stage(mut self, stage: PipelineStage) -> Self {
        let deps = self.nodes.last().map_or_else(Vec::new, |n| vec![n.id]);
        let id = self.add_stage(deps, stage);
        self.output_stage = Some(id);
        self
    }

    fn push_node(
        &mut self,
        deps: Vec<StageId>,
        input: StageInputSpec,
        stage: PipelineStage,
    ) -> StageId {
        let id = StageId(self.nodes.len() as u32);
        self.nodes.push(DagNode {
            id,
            stage,
            deps,
            input,
        });
        self.output_stage = Some(id);
        id
    }

    /// Adds a DAG stage reading external source `source_idx` after all `deps` complete.
    pub fn add_source_stage(
        &mut self,
        source_idx: usize,
        deps: Vec<StageId>,
        stage: PipelineStage,
    ) -> StageId {
        self.push_node(deps, StageInputSpec::External(source_idx), stage)
    }

    /// Adds a DAG stage consuming the unioned [`BatchSpool`] outputs of `deps`.
    pub fn add_stage(&mut self, deps: Vec<StageId>, stage: PipelineStage) -> StageId {
        self.add_stage_with_deps(deps, Vec::new(), stage)
    }

    /// Adds a DAG stage consuming the unioned [`BatchSpool`] outputs of `inputs` after both
    /// `inputs` and any additional barrier dependencies in `extra_deps` complete.
    pub fn add_stage_with_deps(
        &mut self,
        inputs: Vec<StageId>,
        extra_deps: Vec<StageId>,
        stage: PipelineStage,
    ) -> StageId {
        let mut deps = inputs.clone();
        for d in extra_deps {
            if !deps.contains(&d) {
                deps.push(d);
            }
        }
        self.push_node(deps, StageInputSpec::UpstreamBatches(inputs), stage)
    }

    /// Adds a DAG stage whose input [`DynMorselSource`] is constructed lazily from upstream
    /// [`ArtifactStore`] payloads once all `deps` complete.
    pub fn add_artifact_source_stage(
        &mut self,
        deps: Vec<StageId>,
        make_source: ArtifactSourceFactory,
        stage: PipelineStage,
    ) -> StageId {
        self.push_node(deps, StageInputSpec::ArtifactSource(make_source), stage)
    }

    /// Explicitly designates which stage's batches stream into the final [`BatchSink`].
    #[inline]
    #[must_use]
    pub const fn with_output_stage(mut self, id: StageId) -> Self {
        self.output_stage = Some(id);
        self
    }

    /// Executes a single-source pipeline in parallel, collecting output batches into memory.
    pub fn execute<'src, S: MorselSource<'src>>(
        &self,
        source: &S,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<(Vec<OwnedBatch>, QueryProfile), EngineError> {
        let src_ref: &dyn DynMorselSource<'src> = source;
        let (batches, _, profile) = self.execute_dag(&[src_ref], exec, cancel, clock)?;
        Ok((batches, profile))
    }

    /// Executes a multi-input DAG over `sources`, returning final batches, retained
    /// [`ArtifactStore`], and per-stage [`QueryProfile`].
    pub fn execute_dag<'src>(
        &self,
        sources: &[&dyn DynMorselSource<'src>],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<(Vec<OwnedBatch>, ArtifactStore, QueryProfile), EngineError> {
        let mut collect = self
            .config
            .budget_pool
            .as_ref()
            .filter(|pool| pool.spill_io().is_none())
            .map_or_else(CollectBatchSink::new, |pool| {
                CollectBatchSink::with_reservation(pool.register_reservation(0))
            });
        let (artifacts, profile) =
            self.execute_dag_into_sink(sources, exec, cancel, clock, &mut collect)?;
        let mut batches = collect.into_batches();
        if self
            .output_stage
            .and_then(|id| self.nodes.get(id.0 as usize))
            .is_some_and(|n| n.stage.sink.is_passthrough_collect())
        {
            batches.sort_by_key(|b| (b.batch_seq, b.batch_sub_seq));
        }
        Ok((batches, artifacts, profile))
    }

    /// Executes a multi-input DAG in topological order over `sources`, streaming the output
    /// stage into `out_sink` and returning any custom [`StageArtifact`]s retained in [`ArtifactStore`].
    pub fn execute_dag_into_sink<'src>(
        &self,
        sources: &[&dyn DynMorselSource<'src>],
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
        out_sink: &mut dyn BatchSink,
    ) -> Result<(ArtifactStore, QueryProfile), EngineError> {
        let t_start = clock.now_ns();
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if self.nodes.is_empty() {
            out_sink.finish()?;
            return Ok((
                ArtifactStore::new(),
                QueryProfile {
                    ops: Vec::new(),
                    total_ns: clock.now_ns().saturating_sub(t_start),
                },
            ));
        }

        let order = self.topo_order()?;
        let n = self.nodes.len();
        let out_id = match self.output_stage {
            Some(id) if (id.0 as usize) < n => id,
            Some(_) => return Err(EngineError::InvalidPlan("output_stage out of bounds")),
            None => self.nodes[n - 1].id,
        };
        let mut remaining_consumers = vec![0usize; n];
        for node in &self.nodes {
            for &dep in &node.deps {
                remaining_consumers[dep.0 as usize] += 1;
            }
        }
        let budget = self.config.budget_pool.clone().unwrap_or_else(|| {
            Arc::new(BudgetPool::new(
                self.config.memory_limit,
                self.config.spill_io.clone(),
            ))
        });

        let (mut artifacts, mut all_ops) = (ArtifactStore::new(), Vec::new());
        for sid in order {
            let node = &self.nodes[sid.0 as usize];
            let is_output = sid == out_id;
            let has_consumers = remaining_consumers[sid.0 as usize] > 0;
            let direct = is_output && !has_consumers;

            let spool_spilled = AtomicU64::new(0);
            let mut spool_sink = SpoolBatchSink(
                BatchSpool::new(Vec::new(), budget.register_default_reservation()),
                &spool_spilled,
            );
            let target: &mut dyn BatchSink = if direct { out_sink } else { &mut spool_sink };
            macro_rules! run_stage {
                ($src:expr) => {
                    execute_stage_into_sink(
                        &node.stage,
                        $src,
                        self.config.hash_seed,
                        &budget,
                        &artifacts,
                        exec,
                        cancel,
                        clock,
                        target,
                    )?
                };
            }
            let (custom_artifact, stage_out_schema, mut prof) = match &node.input {
                StageInputSpec::External(src_idx) => {
                    let ext_src = *sources.get(*src_idx).ok_or(EngineError::InvalidPlan(
                        "external source index out of bounds",
                    ))?;
                    run_stage!(ext_src)
                }
                StageInputSpec::UpstreamBatches(up_ids) => {
                    let spools = up_ids
                        .iter()
                        .map(|&uid| {
                            artifacts.batches(uid).ok_or(EngineError::InvalidPlan(
                                "upstream stage did not produce a BatchSpool",
                            ))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let multi_spool = MultiSpoolSource::new(
                        spools,
                        Arc::new(SpillableBudgetAccount((*budget).clone())),
                    );
                    run_stage!(&multi_spool)
                }
                StageInputSpec::ArtifactSource(make_src) => {
                    let acct: Arc<dyn BudgetAccount> =
                        Arc::clone(&budget) as Arc<dyn BudgetAccount>;
                    let artifact_src = make_src(&artifacts, &acct)?;
                    run_stage!(artifact_src.as_ref())
                }
            };
            if !direct && spool_sink.0.schema.is_empty() && !stage_out_schema.is_empty() {
                spool_sink.0.schema = stage_out_schema;
            }
            let sp = spool_spilled.load(Ordering::Relaxed);
            if sp > 0
                && let Some(last_op) = prof.ops.last_mut()
            {
                last_op.spilled_bytes = last_op.spilled_bytes.saturating_add(sp);
            }
            all_ops.extend(prof.ops);

            for &dep in &node.deps {
                let d_idx = dep.0 as usize;
                remaining_consumers[d_idx] = remaining_consumers[d_idx].saturating_sub(1);
                if remaining_consumers[d_idx] == 0 {
                    let _ = artifacts.take(dep);
                }
            }
            let has_custom = custom_artifact.is_some();
            if let Some(custom) = custom_artifact {
                artifacts.insert(sid, custom);
            }
            if direct {
                continue;
            }
            if is_output {
                if has_consumers && !has_custom {
                    push_all_batches(out_sink, spool_sink.0.materialize_batches()?)?;
                    artifacts.insert(sid, StageArtifact::Batches(spool_sink.0));
                } else {
                    spool_sink.0.drain_into_sink(out_sink)?;
                }
                out_sink.finish()?;
            } else if has_consumers && !has_custom {
                artifacts.insert(sid, StageArtifact::Batches(spool_sink.0));
            }
        }
        Ok((
            artifacts,
            QueryProfile {
                ops: all_ops,
                total_ns: clock.now_ns().saturating_sub(t_start),
            },
        ))
    }

    fn topo_order(&self) -> Result<Vec<StageId>, EngineError> {
        let n = self.nodes.len();
        let (mut indegree, mut adj) = (vec![0usize; n], vec![Vec::new(); n]);
        for node in &self.nodes {
            let u = node.id.0 as usize;
            for &dep in &node.deps {
                let d = dep.0 as usize;
                if d >= n || d == u {
                    return Err(EngineError::InvalidPlan(
                        "invalid or self-referential stage dependency",
                    ));
                }
                adj[d].push(u);
                indegree[u] += 1;
            }
        }
        let mut ready: VecDeque<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(u) = ready.pop_front() {
            order.push(StageId(u as u32));
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    ready.push_back(v);
                }
            }
        }
        if order.len() != n {
            return Err(EngineError::InvalidPlan("pipeline graph contains a cycle"));
        }
        Ok(order)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanStop {
    Eof,
    CutoffReached,
    OperatorStopped,
}

fn scan_dyn_morsels<'src>(
    source: &dyn DynMorselSource<'src>,
    cutoff: Option<&AtomicU64>,
    scan_prof: &mut OperatorProfile,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    mut on_batch: impl FnMut(&mut VectorBatch<'src>) -> Result<bool, EngineError>,
) -> Result<ScanStop, EngineError> {
    let mut cursor = source.new_cursor();
    let mut batch = VectorBatch::new_with_schema(source.schema(), BATCH_SIZE);
    loop {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let t0 = clock.now_ns();
        let has = cursor.next_batch(&mut batch, cancel)?;
        scan_prof.time_ns += clock.now_ns().saturating_sub(t0);
        if !has {
            return Ok(ScanStop::Eof);
        }
        if cutoff.is_some_and(|c| batch.batch_seq > c.load(Ordering::Acquire)) {
            return Ok(ScanStop::CutoffReached);
        }
        scan_prof.rows_out += batch.len() as u64;
        scan_prof.batches += 1;
        if on_batch(&mut batch)? {
            return Ok(ScanStop::OperatorStopped);
        }
    }
}

struct OpChain<'a, 'b, 's> {
    ops: &'a mut [Box<dyn PushOperator>],
    profiles: &'a mut [OperatorProfile],
    bridge: &'a mut WorkerSinkBridge<'b, 's>,
    cancel: &'a dyn CancelToken,
    clock: &'a dyn Clock,
}

impl OpChain<'_, '_, '_> {
    fn drain_loop(
        &mut self,
        idx: usize,
        mut status: OpStatus,
        mut out: Option<OwnedBatch>,
    ) -> Result<bool, EngineError> {
        loop {
            if let Some(produced) = out.take() {
                self.profiles[idx].rows_out += produced.len() as u64;
                if self.drive_from(idx + 1, produced)? {
                    return Ok(true);
                }
            }
            match status {
                OpStatus::NeedMoreInput => return Ok(false),
                OpStatus::Finished => return Ok(true),
                OpStatus::HaveMoreOutput => {
                    let t0 = self.clock.now_ns();
                    status = self.ops[idx].execute_with_cancel(None, &mut out, self.cancel)?;
                    self.profiles[idx].time_ns += self.clock.now_ns().saturating_sub(t0);
                }
            }
        }
    }

    fn drive_from(&mut self, idx: usize, initial: OwnedBatch) -> Result<bool, EngineError> {
        if idx >= self.ops.len() {
            return self.bridge.push_owned(initial, self.cancel);
        }
        self.profiles[idx].rows_in += initial.len() as u64;
        self.profiles[idx].batches += 1;
        let (mut out, t0) = (None, self.clock.now_ns());
        let status = self.ops[idx].execute_with_cancel(Some(initial), &mut out, self.cancel)?;
        self.profiles[idx].time_ns += self.clock.now_ns().saturating_sub(t0);
        self.drain_loop(idx, status, out)
    }

    fn finish_all(&mut self) -> Result<bool, EngineError> {
        for idx in 0..self.ops.len() {
            loop {
                let (mut out, ts0) = (None, self.clock.now_ns());
                let status = self.ops[idx].finish(&mut out)?;
                self.profiles[idx].time_ns += self.clock.now_ns().saturating_sub(ts0);
                if let Some(produced) = out {
                    self.profiles[idx].rows_out += produced.len() as u64;
                    self.profiles[idx].batches += 1;
                    if self.drive_from(idx + 1, produced)? {
                        return Ok(true);
                    }
                }
                if status != OpStatus::HaveMoreOutput {
                    break;
                }
            }
        }
        Ok(false)
    }

    fn drive_borrowed(
        &mut self,
        batch: &mut VectorBatch<'_>,
        reuse_schema: Option<&[LogicalType]>,
        budget_acct: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<bool, EngineError> {
        let mut idx = 0;
        while idx < self.ops.len() {
            let (rows_in, t0) = (batch.len() as u64, self.clock.now_ns());
            let Some(res) = self.ops[idx].try_filter_in_place(batch) else {
                break;
            };
            res?;
            self.profiles[idx].rows_in += rows_in;
            self.profiles[idx].rows_out += batch.len() as u64;
            self.profiles[idx].batches += 1;
            self.profiles[idx].time_ns += self.clock.now_ns().saturating_sub(t0);
            if batch.is_empty() {
                return Ok(false);
            }
            idx += 1;
        }
        if idx < self.ops.len() {
            let (mut out, t0) = (None, self.clock.now_ns());
            if let Some(res) = self.ops[idx].try_execute_borrowed(batch, &mut out, self.cancel) {
                self.profiles[idx].rows_in += batch.len() as u64;
                self.profiles[idx].batches += 1;
                self.profiles[idx].time_ns += self.clock.now_ns().saturating_sub(t0);
                return self.drain_loop(idx, res?, out);
            }
        }
        let taken = core::mem::replace(
            batch,
            reuse_schema.map_or_else(
                || VectorBatch::dense(Vec::new(), 0, 0),
                |s| VectorBatch::new_with_schema(s, BATCH_SIZE),
            ),
        );
        self.drive_from(idx, take_to_owned_batch(taken, budget_acct)?)
    }
}

type StreamCollect<'a> = OrderedStream<OwnedBatch, CountingSink<'a>>;

struct StageExec<'a> {
    stage: &'a PipelineStage,
    sink_ctx: SinkContext<'a>,
    artifacts: &'a ArtifactStore,
    resolved_schema: SyncLock<Option<Vec<LogicalType>>>,
    error_aborted: AtomicBool,
    cancel: &'a dyn CancelToken,
    clock: &'a dyn Clock,
}

#[allow(clippy::too_many_arguments)]
fn execute_stage_into_sink<'src>(
    stage: &PipelineStage,
    source: &dyn DynMorselSource<'src>,
    hash_seed: u64,
    budget: &Arc<BudgetPool>,
    artifacts: &ArtifactStore,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
    out_sink: &mut dyn BatchSink,
) -> Result<(Option<StageArtifact>, Vec<LogicalType>, QueryProfile), EngineError> {
    let t_start = clock.now_ns();
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let scan_schema = source.schema();
    let post_proj_schema: Vec<LogicalType> = match &stage.project {
        Some((arena, exprs)) => project_schema_arena(scan_schema, arena, exprs)?,
        None => scan_schema.to_vec(),
    };
    if stage.op_factories.is_empty() {
        stage.sink.validate_schema(&post_proj_schema)?;
    }
    stage.sink.prepare_stage();
    let requested = source
        .suggested_parallelism()
        .min(exec.parallelism())
        .max(1);
    let workers = budget.recommended_workers_with_floor(requested, stage.sink.worker_mem_floor());
    let budget_acct: Arc<dyn BudgetAccount> = Arc::clone(budget) as Arc<dyn BudgetAccount>;
    let (spilled, stage_cancel) = (AtomicU64::new(0), StageCancel::new());
    if stage.sink.is_immediately_finished() {
        stage_cancel.cancel();
    }
    let mut out_slot = Some(out_sink);
    let stream_bridge: Option<StreamCollect<'_>> = stage.sink.is_passthrough_collect().then(|| {
        let cap = (8 * 1024 * 1024).min(budget.limit() / 4).max(256 * 1024);
        OrderedStream::new(
            workers,
            Some(budget.register_reservation(0)),
            (cap, (workers * 3).clamp(16, 64)),
            CountingSink {
                inner: out_slot.take().expect("out_sink"),
                rows_out: 0,
            },
        )
    });
    let exec_ctx = StageExec {
        stage,
        sink_ctx: SinkContext {
            cmp_mode: stage.dialect.cmp_mode(),
            hash_seed,
            workers,
            budget,
            budget_acct: &budget_acct,
            spilled_bytes: &spilled,
            stage_cancel: &stage_cancel,
        },
        artifacts,
        resolved_schema: SyncLock::new(None),
        error_aborted: AtomicBool::new(false),
        cancel,
        clock,
    };

    let collected: SyncLock<Vec<(usize, WorkerResult)>> =
        SyncLock::new(Vec::with_capacity(workers));
    let first_err: SyncLock<Option<(usize, EngineError)>> = SyncLock::new(None);
    let run_one = |wid: usize| match run_stage_worker(
        &exec_ctx,
        wid,
        stream_bridge.as_ref(),
        source,
        scan_schema,
        &post_proj_schema,
    ) {
        Ok(res) => collected.with(|all| all.push((wid, res))),
        Err(EngineError::Cancelled) if stage_cancel.is_cancelled() && !cancel.is_cancelled() => {}
        Err(e) => {
            exec_ctx.error_aborted.store(true, Ordering::Release);
            stage_cancel.cancel();
            first_err.with(|slot| {
                if slot.as_ref().is_none_or(|(prev_wid, _)| wid < *prev_wid) {
                    *slot = Some((wid, e));
                }
            });
        }
    };
    if workers <= 1 {
        run_one(0);
    } else {
        exec.run_parallel(workers, &|wid, _| run_one(wid));
    }
    if let Some((_, err)) = first_err.into_inner() {
        return Err(err);
    }
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    let mut results = collected.into_inner();
    results.sort_unstable_by_key(|(wid, _)| *wid);
    let mut profs = [
        OperatorProfile::new("Scan"),
        OperatorProfile::new("Filter"),
        OperatorProfile::new("Project"),
        OperatorProfile::new(stage.sink.name()),
    ];
    let (mut op_profs, mut sink_accs) = (
        Vec::<OperatorProfile>::new(),
        Vec::with_capacity(results.len()),
    );
    for (_, wr) in results {
        for (dst, src) in profs.iter_mut().zip(&wr.stage_profs) {
            add_prof(dst, src);
        }
        if op_profs.is_empty() {
            op_profs = wr.op_profiles;
        } else {
            for (dst, src) in op_profs.iter_mut().zip(&wr.op_profiles) {
                add_prof(dst, src);
            }
        }
        if let Some(acc) = wr.sink {
            sink_accs.push(acc);
        }
    }

    let final_schema = exec_ctx
        .resolved_schema
        .with(|slot| slot.take())
        .or_else(|| stage.output_schema.clone())
        .unwrap_or(post_proj_schema);
    let tf_start = clock.now_ns();
    let (custom_artifact, rows_out) = if let Some(st) = stream_bridge {
        st.drain_all(|o, b| o.push_batch(b))?;
        let mut out = st.out.into_inner();
        out.finish()?;
        (None, out.rows_out)
    } else {
        let mut counting = CountingSink {
            inner: out_slot.take().expect("out_sink"),
            rows_out: 0,
        };
        let art = stage.sink.finalize(
            sink_accs,
            &final_schema,
            &exec_ctx.sink_ctx,
            exec,
            cancel,
            &mut counting,
        )?;
        counting.finish()?;
        (art, counting.rows_out)
    };
    profs[3].time_ns += clock.now_ns().saturating_sub(tf_start);
    profs[3].rows_out = rows_out;
    profs[3].peak_mem_bytes = budget.peak();
    profs[3].spilled_bytes = spilled.load(Ordering::Relaxed);

    let emitted_schema = stage.sink.output_schema(&final_schema).unwrap_or_default();
    let [p_scan, p_flt, p_proj, p_sink] = profs;
    let mut ops = Vec::with_capacity(4 + op_profs.len());
    ops.push(p_scan);
    if stage.filter.is_some() {
        ops.push(p_flt);
    }
    if stage.project.is_some() {
        ops.push(p_proj);
    }
    ops.extend(op_profs);
    ops.push(p_sink);
    Ok((
        custom_artifact,
        emitted_schema,
        QueryProfile {
            ops,
            total_ns: clock.now_ns().saturating_sub(t_start),
        },
    ))
}

fn run_stage_worker<'src, 's>(
    ctx: &StageExec<'s>,
    wid: usize,
    stream_collect: Option<&StreamCollect<'s>>,
    source: &dyn DynMorselSource<'src>,
    scan_schema: &[LogicalType],
    post_proj_schema: &[LogicalType],
) -> Result<WorkerResult, EngineError> {
    let stage = ctx.stage;
    let (mut scan_prof, mut flt_prof, mut proj_prof) = (
        OperatorProfile::new("Scan"),
        OperatorProfile::new("Filter"),
        OperatorProfile::new("Project"),
    );
    let mut sel_scratch = Vec::with_capacity(BATCH_SIZE);
    let has_factories = !stage.op_factories.is_empty();
    let mut worker_ops: Vec<Box<dyn PushOperator>> = Vec::with_capacity(stage.op_factories.len());
    for f in &stage.op_factories {
        match f {
            StageOpFactory::Plain(plain) => worker_ops.push(plain()),
            StageOpFactory::Artifact(art_fn) => {
                worker_ops.push(art_fn(ctx.artifacts, ctx.sink_ctx.budget_acct)?);
            }
        }
    }
    let mut worker_op_profs: Vec<OperatorProfile> = worker_ops
        .iter()
        .map(|op| OperatorProfile::new(op.name()))
        .collect();
    let cutoff = stage.sink.cutoff_seq();
    let combined_cancel = CombinedCancel {
        outer: ctx.cancel,
        stage: ctx.sink_ctx.stage_cancel,
    };
    let mut bridge = WorkerSinkBridge {
        ctx,
        wid,
        stream: stream_collect,
        acc: (!has_factories && stream_collect.is_none())
            .then(|| stage.sink.new_worker(post_proj_schema, &ctx.sink_ctx))
            .transpose()?,
        schema_resolved: !has_factories,
        sink_prof: OperatorProfile::new(stage.sink.name()),
    };

    let mut re_cache = FilterRegexCache::default();
    let scan_res = scan_dyn_morsels(
        source,
        cutoff.as_deref(),
        &mut scan_prof,
        &combined_cancel,
        ctx.clock,
        |batch| {
            if let Some((filter_arena, filter_id)) = &stage.filter {
                let tf0 = ctx.clock.now_ns();
                flt_prof.rows_in += batch.len() as u64;
                flt_prof.batches += 1;
                apply_filter_arena_cached(
                    batch,
                    filter_arena,
                    *filter_id,
                    stage.dialect,
                    &mut sel_scratch,
                    &mut re_cache,
                )?;
                flt_prof.time_ns += ctx.clock.now_ns().saturating_sub(tf0);
                flt_prof.rows_out += batch.len() as u64;
                if batch.is_empty() {
                    return Ok(false);
                }
            }
            let projected_opt = if let Some((proj_arena, proj_ids)) = &stage.project {
                let tp0 = ctx.clock.now_ns();
                proj_prof.rows_in += batch.len() as u64;
                proj_prof.batches += 1;
                let projected = apply_project_arena(batch, proj_arena, proj_ids, stage.dialect)?;
                proj_prof.time_ns += ctx.clock.now_ns().saturating_sub(tp0);
                proj_prof.rows_out += projected.len() as u64;
                Some(projected)
            } else {
                None
            };
            if has_factories {
                let mut chain = OpChain {
                    ops: &mut worker_ops,
                    profiles: &mut worker_op_profs,
                    bridge: &mut bridge,
                    cancel: &combined_cancel,
                    clock: ctx.clock,
                };
                if let Some(mut projected) = projected_opt {
                    chain.drive_borrowed(&mut projected, None, Some(ctx.sink_ctx.budget_acct))
                } else {
                    chain.drive_borrowed(batch, Some(scan_schema), Some(ctx.sink_ctx.budget_acct))
                }
            } else if let Some(st) = stream_collect {
                let ts0 = ctx.clock.now_ns();
                let taken = projected_opt.unwrap_or_else(|| {
                    core::mem::replace(batch, VectorBatch::new_with_schema(scan_schema, BATCH_SIZE))
                });
                bridge.sink_prof.rows_in += taken.len() as u64;
                bridge.sink_prof.batches += 1;
                let owned = take_to_owned_batch(taken, Some(ctx.sink_ctx.budget_acct))?;
                bridge.emit_stream(st, owned, &combined_cancel)?;
                bridge.sink_prof.time_ns += ctx.clock.now_ns().saturating_sub(ts0);
                Ok(false)
            } else {
                bridge.consume_borrowed(projected_opt.as_ref().unwrap_or(batch))
            }
        },
    );
    let stop = match scan_res {
        Ok(s) => s,
        Err(EngineError::Cancelled)
            if ctx.sink_ctx.stage_cancel.is_cancelled()
                && !ctx.cancel.is_cancelled()
                && !ctx.error_aborted.load(Ordering::Acquire) =>
        {
            ScanStop::OperatorStopped
        }
        Err(e) => return Err(e),
    };
    if ctx.error_aborted.load(Ordering::Acquire) {
        return Err(EngineError::Cancelled);
    }
    if has_factories && stop != ScanStop::OperatorStopped {
        let mut chain = OpChain {
            ops: &mut worker_ops,
            profiles: &mut worker_op_profs,
            bridge: &mut bridge,
            cancel: &combined_cancel,
            clock: ctx.clock,
        };
        let _ = chain.finish_all()?;
    }
    if let Some(st) = stream_collect
        && ctx.sink_ctx.workers > 1
    {
        let ts0 = ctx.clock.now_ns();
        st.step(wid, None, None, |o, b| o.push_batch(b))?;
        bridge.sink_prof.time_ns += ctx.clock.now_ns().saturating_sub(ts0);
    }
    if let Some(acc) = bridge.acc.as_deref_mut() {
        let ts0 = ctx.clock.now_ns();
        acc.finish_worker(&ctx.sink_ctx)?;
        bridge.sink_prof.time_ns += ctx.clock.now_ns().saturating_sub(ts0);
    } else if stream_collect.is_none() {
        stage.sink.skip_worker(&ctx.sink_ctx)?;
    }
    Ok(WorkerResult {
        sink: bridge.acc,
        stage_profs: [scan_prof, flt_prof, proj_prof, bridge.sink_prof],
        op_profiles: worker_op_profs,
    })
}

#[inline]
fn add_prof(dst: &mut OperatorProfile, src: &OperatorProfile) {
    dst.rows_in += src.rows_in;
    dst.rows_out += src.rows_out;
    dst.batches += src.batches;
    dst.time_ns += src.time_ns;
}

struct WorkerSinkBridge<'a, 's> {
    ctx: &'a StageExec<'s>,
    wid: usize,
    stream: Option<&'a StreamCollect<'s>>,
    acc: Option<Box<dyn WorkerSink>>,
    schema_resolved: bool,
    sink_prof: OperatorProfile,
}

impl WorkerSinkBridge<'_, '_> {
    #[inline]
    fn record(
        &mut self,
        rows: usize,
        f: impl FnOnce(&mut dyn WorkerSink, &SinkContext<'_>) -> Result<bool, EngineError>,
    ) -> Result<bool, EngineError> {
        let ts0 = self.ctx.clock.now_ns();
        self.sink_prof.rows_in += rows as u64;
        self.sink_prof.batches += 1;
        let res = f(
            self.acc.as_deref_mut().expect("worker sink"),
            &self.ctx.sink_ctx,
        );
        self.sink_prof.time_ns += self.ctx.clock.now_ns().saturating_sub(ts0);
        res
    }

    #[inline]
    fn consume_borrowed(&mut self, batch: &VectorBatch<'_>) -> Result<bool, EngineError> {
        self.record(batch.len(), |acc, ctx| acc.consume_borrowed(batch, ctx))
    }

    #[inline]
    fn emit_stream(
        &self,
        st: &StreamCollect<'_>,
        owned: OwnedBatch,
        cancel: &dyn CancelToken,
    ) -> Result<(), EngineError> {
        if owned.is_empty() {
            return Ok(());
        }
        if self.ctx.sink_ctx.workers <= 1 {
            st.out.with(|o| o.push_batch(owned))
        } else {
            let (s, bs, e) = (
                owned.seq(),
                owned.batch_seq,
                estimate_batch_untracked_bytes(&owned),
            );
            st.step(self.wid, Some((s, bs, owned, e)), Some(cancel), |o, b| {
                o.push_batch(b)
            })
        }
    }

    fn push_owned(
        &mut self,
        batch: OwnedBatch,
        cancel: &dyn CancelToken,
    ) -> Result<bool, EngineError> {
        if batch.is_empty() {
            return Ok(false);
        }
        if !self.schema_resolved {
            let schema: Vec<LogicalType> = batch
                .columns
                .iter()
                .map(|c| c.logical_type.clone())
                .collect();
            self.ctx.stage.sink.validate_schema(&schema)?;
            self.ctx.resolved_schema.with(|slot| {
                slot.get_or_insert_with(|| schema.clone());
            });
            if self.stream.is_none() {
                self.acc = Some(
                    self.ctx
                        .stage
                        .sink
                        .new_worker(&schema, &self.ctx.sink_ctx)?,
                );
            }
            self.schema_resolved = true;
        }
        if let Some(st) = self.stream {
            let ts0 = self.ctx.clock.now_ns();
            self.sink_prof.rows_in += batch.len() as u64;
            self.sink_prof.batches += 1;
            self.emit_stream(st, batch, cancel)?;
            self.sink_prof.time_ns += self.ctx.clock.now_ns().saturating_sub(ts0);
            return Ok(false);
        }
        let n = batch.len();
        self.record(n, |acc, ctx| acc.consume_owned(batch, ctx))
    }
}

struct WorkerResult {
    sink: Option<Box<dyn WorkerSink>>,
    stage_profs: [OperatorProfile; 4],
    op_profiles: Vec<OperatorProfile>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{InlineExecutor, NeverCancel, NoopClock};
    use crate::ir::{BinaryOp, ColId};
    use crate::model::columnar::{BatchSliceSource, ColumnData, ScalarValue};
    use core::sync::atomic::AtomicUsize;

    struct CountingBorrowedOp {
        borrowed_calls: Arc<AtomicUsize>,
        owned_calls: Arc<AtomicUsize>,
    }

    impl PushOperator for CountingBorrowedOp {
        fn name(&self) -> &'static str {
            "CountingBorrowed"
        }

        fn try_execute_borrowed(
            &mut self,
            batch: &VectorBatch<'_>,
            output: &mut Option<OwnedBatch>,
            _cancel: &dyn CancelToken,
        ) -> Option<Result<OpStatus, EngineError>> {
            self.borrowed_calls.fetch_add(1, Ordering::Relaxed);
            *output = Some(batch.clone().into_owned());
            Some(Ok(OpStatus::NeedMoreInput))
        }

        fn execute(
            &mut self,
            input: Option<OwnedBatch>,
            output: &mut Option<OwnedBatch>,
        ) -> Result<OpStatus, EngineError> {
            self.owned_calls.fetch_add(1, Ordering::Relaxed);
            *output = input;
            Ok(OpStatus::NeedMoreInput)
        }
    }

    struct StreamingRecorderSink {
        seen_seqs: Vec<(u64, u32)>,
        finished: bool,
    }

    impl BatchSink for StreamingRecorderSink {
        fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
            self.seen_seqs.push((batch.batch_seq, batch.batch_sub_seq));
            Ok(())
        }

        fn finish(&mut self) -> Result<(), EngineError> {
            self.finished = true;
            Ok(())
        }
    }

    #[test]
    fn projected_batch_drives_borrowed_op_and_streams_into_passthrough_sink() {
        let n_batches = if cfg!(miri) { 4usize } else { 12usize };
        let mut batches = Vec::with_capacity(n_batches);
        for seq in 0..n_batches {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 4);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                let base = (seq as i64) * 4;
                v.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
            }
            b.raw_len = 4;
            b.batch_seq = seq as u64;
            batches.push(b);
        }

        let mut arena = ExprArena::new();
        let c0 = arena.col(ColId(0));
        let ten = arena.lit_expr(ScalarValue::Int64(10));
        let plus = arena.binary(BinaryOp::Add, c0, ten);

        let borrowed_calls = Arc::new(AtomicUsize::new(0));
        let owned_calls = Arc::new(AtomicUsize::new(0));
        let b_clone = Arc::clone(&borrowed_calls);
        let o_clone = Arc::clone(&owned_calls);

        let graph = PipelineGraph::new()
            .with_project_arena(Arc::new(arena), vec![plus])
            .with_operator_factory(Arc::new(move || {
                Box::new(CountingBorrowedOp {
                    borrowed_calls: Arc::clone(&b_clone),
                    owned_calls: Arc::clone(&o_clone),
                })
            }))
            .with_sink(Sink::Collect);

        let src = BatchSliceSource::from_batches(&batches);
        let src_ref: &dyn DynMorselSource<'_> = &src;
        let mut sink = StreamingRecorderSink {
            seen_seqs: Vec::new(),
            finished: false,
        };
        let (_, prof) = graph
            .execute_dag_into_sink(
                &[src_ref],
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut sink,
            )
            .unwrap();

        assert!(sink.finished);
        assert_eq!(borrowed_calls.load(Ordering::Relaxed), n_batches);
        assert_eq!(owned_calls.load(Ordering::Relaxed), 0);
        let expected: Vec<(u64, u32)> = (0..n_batches as u64).map(|s| (s, 0)).collect();
        assert_eq!(sink.seen_seqs, expected);
        assert_eq!(prof.ops.last().unwrap().rows_out, (n_batches * 4) as u64);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_passthrough_collect_with_op_factory_streams_in_batch_seq_order() {
        let n_batches = if cfg!(miri) { 6usize } else { 24usize };
        let mut batches = Vec::with_capacity(n_batches);
        for seq in 0..n_batches {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 4);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                let base = (seq as i64) * 4;
                v.extend_from_slice(&[base, base + 1, base + 2, base + 3]);
            }
            b.raw_len = 4;
            b.batch_seq = seq as u64;
            batches.push(b);
        }

        let borrowed_calls = Arc::new(AtomicUsize::new(0));
        let owned_calls = Arc::new(AtomicUsize::new(0));
        let b_clone = Arc::clone(&borrowed_calls);
        let o_clone = Arc::clone(&owned_calls);
        let graph = PipelineGraph::new()
            .with_operator_factory(Arc::new(move || {
                Box::new(CountingBorrowedOp {
                    borrowed_calls: Arc::clone(&b_clone),
                    owned_calls: Arc::clone(&o_clone),
                })
            }))
            .with_sink(Sink::Collect);

        let src = BatchSliceSource::from_batches(&batches);
        let src_ref: &dyn DynMorselSource<'_> = &src;
        let mut sink = StreamingRecorderSink {
            seen_seqs: Vec::new(),
            finished: false,
        };
        let exec = crate::host::ThreadPoolExecutor::new(4);
        let (_, prof) = graph
            .execute_dag_into_sink(&[src_ref], &exec, &NeverCancel, &NoopClock, &mut sink)
            .unwrap();

        assert!(sink.finished);
        assert_eq!(borrowed_calls.load(Ordering::Relaxed), n_batches);
        assert_eq!(owned_calls.load(Ordering::Relaxed), 0);
        let expected: Vec<(u64, u32)> = (0..n_batches as u64).map(|s| (s, 0)).collect();
        assert_eq!(sink.seen_seqs, expected);
        assert_eq!(prof.ops.last().unwrap().rows_out, (n_batches * 4) as u64);
    }
}
