//! High-level push-based morsel execution [`Pipeline`].
//!
//! Owns the single outer [`Executor::run_parallel`] scan/consume loop with reusable worker-local
//! [`VectorBatch`]es (and at most one sequential second outer `run_parallel` for partition merge
//! or parallel window evaluation), never nesting parallel calls.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::host::{CancelToken, Clock, Executor, SyncLock};
use crate::ir::{
    AggregateSpec, CmpMode, EvalDialect, Expr, SortKey, WindowSpec, extract_scan_predicates,
    extract_scan_predicates_for,
};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, LogicalType, OwnedBatch, ScanPredicate, VectorBatch,
};

use super::budget::{BudgetPool, OwnedBudgetGuard, estimate_batch_untracked_bytes};
use super::filter::apply_filter;
use super::hash_agg::{
    LOCAL_HT_LIMIT, UngroupedState, WorkerGroupedState, aggregate_output_schema,
    merge_grouped_workers,
};
use super::profile::{OperatorProfile, QueryProfile};
use super::project::{apply_project, project_schema};
use super::sort::{TopKCollector, sort_batches_with_budget};
use super::source::MorselSource;
use super::window::{WindowPartitionCollector, eval_window_owned, eval_window_partitioned};
use super::{EngineConfig, EngineError};

/// Terminal operator consuming batches pushed through a [`Pipeline`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Sink {
    /// Materializes all surviving batches in deterministic `batch_seq` order.
    Collect,
    /// Executes grouped or ungrouped adaptive hash aggregation.
    HashAggregate(AggregateSpec),
    /// Sorts all surviving rows by `SortKey`s using bit-skipping radix sort.
    Sort(Vec<SortKey>),
    /// Maintains per-worker bounded heaps of size `limit` and merges them into sorted top-`K` rows.
    TopK {
        /// Ordering keys.
        keys: Vec<SortKey>,
        /// Maximum number of output rows to retain.
        limit: usize,
    },
    /// Evaluates SQL window functions over partitioned/ordered rows.
    Window(WindowSpec),
}

impl Sink {
    const fn profile_name(&self) -> &'static str {
        match self {
            Self::Collect => "Collect",
            Self::HashAggregate(_) => "HashAggregate",
            Self::Sort(_) => "Sort",
            Self::TopK { .. } => "TopK",
            Self::Window(_) => "Window",
        }
    }

    const fn worker_mem_floor(&self) -> usize {
        const STATEFUL_OP_FLOOR: usize = 256 * 1024;
        match self {
            Self::Collect | Self::TopK { .. } => 0,
            Self::HashAggregate(spec) if spec.group_by.is_empty() => 0,
            Self::HashAggregate(_) | Self::Sort(_) | Self::Window(_) => STATEFUL_OP_FLOOR,
        }
    }
}

/// Push-based morsel pipeline (`MorselSource` -> optional `Filter` -> optional `Project` -> `Sink`).
#[derive(Debug, Clone)]
pub struct Pipeline {
    config: EngineConfig,
    filter: Option<Expr>,
    project: Option<Vec<Expr>>,
    sink: Sink,
}

impl Pipeline {
    /// Creates a new pipeline with `config` and default [`Sink::Collect`].
    #[inline]
    #[must_use]
    pub fn new(config: EngineConfig) -> Self {
        Self {
            config,
            filter: None,
            project: None,
            sink: Sink::Collect,
        }
    }

    /// Attaches a residual vectorized filter expression evaluated on every batch.
    #[inline]
    #[must_use]
    pub fn with_filter(mut self, expr: Expr) -> Self {
        self.filter = Some(expr);
        self
    }

    /// Attaches an optional residual filter expression (`None` leaves the pipeline unfiltered).
    #[inline]
    #[must_use]
    pub fn with_optional_filter(mut self, expr: Option<Expr>) -> Self {
        self.filter = expr;
        self
    }

    /// Attaches a vectorized projection list evaluated after any filter.
    #[inline]
    #[must_use]
    pub fn with_project(mut self, exprs: Vec<Expr>) -> Self {
        self.project = Some(exprs);
        self
    }

    /// Sets the terminal [`Sink`] operator.
    #[inline]
    #[must_use]
    pub fn with_sink(mut self, sink: Sink) -> Self {
        self.sink = sink;
        self
    }

    /// Helper delegating to [`extract_scan_predicates`] to split a filter expression into
    /// format-pushable [`ScanPredicate`]s and any residual [`Expr`] for [`Self::with_optional_filter`].
    #[inline]
    #[must_use]
    pub fn split_filter(expr: &Expr) -> (Vec<ScanPredicate>, Option<Expr>) {
        extract_scan_predicates(expr)
    }

    /// Schema- and dialect-aware variant of [`Self::split_filter`] delegating to
    /// [`extract_scan_predicates_for`].
    #[inline]
    #[must_use]
    pub fn split_filter_for(
        expr: &Expr,
        schema: &[LogicalType],
        dialect: EvalDialect,
    ) -> (Vec<ScanPredicate>, Option<Expr>) {
        extract_scan_predicates_for(expr, schema, dialect)
    }

    /// Executes the full pipeline against `source` using caller-provided `exec`, `cancel`, and
    /// `clock`, returning the materialized output batches and per-operator [`QueryProfile`].
    pub fn execute<'src, S: MorselSource<'src>>(
        &self,
        source: &S,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
        clock: &dyn Clock,
    ) -> Result<(Vec<OwnedBatch>, QueryProfile), EngineError> {
        let t_start = clock.now_ns();
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        let scan_schema = source.schema();
        let post_proj_schema: Vec<LogicalType> = match &self.project {
            Some(exprs) => project_schema(scan_schema, exprs)?,
            None => scan_schema.to_vec(),
        };

        // Pre-validate sink schemas upfront before launching workers.
        if let Sink::HashAggregate(spec) = &self.sink {
            let _ = aggregate_output_schema(&post_proj_schema, spec)?;
        }
        if let Sink::Window(spec) = &self.sink {
            let _ = super::window::window_output_schema(&post_proj_schema, spec)?;
        }
        if let Sink::Sort(keys) | Sink::TopK { keys, .. } = &self.sink {
            for k in keys {
                if k.col >= post_proj_schema.len() {
                    return Err(EngineError::ColumnOutOfBounds {
                        index: k.col,
                        num_columns: post_proj_schema.len(),
                    });
                }
            }
        }

        let budget: Arc<BudgetPool> = match &self.config.budget_pool {
            Some(pool) => Arc::clone(pool),
            None => Arc::new(BudgetPool::new(
                self.config.memory_limit,
                self.config.spill_io.clone(),
            )),
        };
        let budget_acct: Arc<dyn BudgetAccount> = Arc::clone(&budget) as Arc<dyn BudgetAccount>;
        let spilled_bytes = AtomicU64::new(0);
        let requested_workers = source
            .suggested_parallelism()
            .min(exec.parallelism())
            .max(1);
        let workers =
            budget.recommended_workers_with_floor(requested_workers, self.sink.worker_mem_floor());

        let cmp_mode = self.config.dialect.cmp_mode();

        let collected_states: SyncLock<Vec<(usize, WorkerResult)>> =
            SyncLock::new(Vec::with_capacity(workers));
        let first_err: SyncLock<Option<EngineError>> = SyncLock::new(None);

        let run_worker = |wid: usize| {
            let mut local_metrics = WorkerMetrics::default();
            let mut worker_state = source.new_worker_state();
            let mut batch = VectorBatch::new_with_schema(scan_schema, BATCH_SIZE);
            let mut sel_scratch = Vec::with_capacity(BATCH_SIZE);
            let mut chunker = budget.chunker();

            let local_ht_limit = if workers <= 1 {
                usize::MAX
            } else {
                LOCAL_HT_LIMIT
            };
            let mut sink_acc = match WorkerSinkAcc::new(
                &self.sink,
                &post_proj_schema,
                self.config.hash_seed,
                cmp_mode,
                local_ht_limit,
            ) {
                Ok(acc) => acc,
                Err(e) => {
                    first_err.with(|slot| {
                        if slot.is_none() {
                            *slot = Some(e);
                        }
                    });
                    return;
                }
            };

            while let Some(mut morsel) = source.claim_morsel() {
                if cancel.is_cancelled() {
                    first_err.with(|slot| {
                        if slot.is_none() {
                            *slot = Some(EngineError::Cancelled);
                        }
                    });
                    return;
                }
                loop {
                    let t0 = clock.now_ns();
                    let has_batch =
                        match source.next_batch(&mut morsel, &mut worker_state, &mut batch, cancel)
                        {
                            Ok(b) => b,
                            Err(e) => {
                                first_err.with(|slot| {
                                    if slot.is_none() {
                                        *slot = Some(e);
                                    }
                                });
                                return;
                            }
                        };
                    let t1 = clock.now_ns();
                    local_metrics.scan_ns += t1.saturating_sub(t0);
                    if !has_batch {
                        break;
                    }
                    let scan_rows = batch.len() as u64;
                    local_metrics.scan_rows += scan_rows;
                    local_metrics.scan_batches += 1;

                    // Optional Filter stage.
                    if let Some(filter_expr) = &self.filter {
                        let tf0 = clock.now_ns();
                        local_metrics.filter_rows_in += scan_rows;
                        local_metrics.filter_batches += 1;
                        if let Err(e) = apply_filter(
                            &mut batch,
                            filter_expr,
                            self.config.dialect,
                            &mut sel_scratch,
                        ) {
                            first_err.with(|slot| {
                                if slot.is_none() {
                                    *slot = Some(e);
                                }
                            });
                            return;
                        }
                        let tf1 = clock.now_ns();
                        local_metrics.filter_ns += tf1.saturating_sub(tf0);
                        local_metrics.filter_rows_out += batch.len() as u64;
                        if batch.is_empty() {
                            continue;
                        }
                    }

                    // Optional Project stage followed by sink consumption.
                    let active_rows = batch.len() as u64;
                    let projected_opt = if let Some(proj_exprs) = &self.project {
                        let tp0 = clock.now_ns();
                        local_metrics.proj_rows_in += active_rows;
                        local_metrics.proj_batches += 1;
                        let projected = match apply_project(&batch, proj_exprs, self.config.dialect)
                        {
                            Ok(p) => p,
                            Err(e) => {
                                first_err.with(|slot| {
                                    if slot.is_none() {
                                        *slot = Some(e);
                                    }
                                });
                                return;
                            }
                        };
                        let tp1 = clock.now_ns();
                        local_metrics.proj_ns += tp1.saturating_sub(tp0);
                        local_metrics.proj_rows_out += projected.len() as u64;
                        Some(projected)
                    } else {
                        None
                    };

                    let sink_batch = projected_opt.as_ref().unwrap_or(&batch);
                    let ts0 = clock.now_ns();
                    local_metrics.sink_rows_in += sink_batch.len() as u64;
                    local_metrics.sink_batches += 1;
                    let res = sink_acc.consume(
                        sink_batch,
                        &self.sink,
                        self.config.hash_seed,
                        &budget_acct,
                        &mut chunker,
                        &spilled_bytes,
                    );
                    let ts1 = clock.now_ns();
                    local_metrics.sink_ns += ts1.saturating_sub(ts0);

                    if let Err(e) = res {
                        first_err.with(|slot| {
                            if slot.is_none() {
                                *slot = Some(e);
                            }
                        });
                        return;
                    }
                }
            }

            // Retain worker reservation across handoff for Collect/Sort/TopK/Window so
            // concurrent workers and finalizers remain capped by the shared `BudgetPool`.
            // GroupedAgg finalization manages its own per-partition spill budget.
            let budget_guard = if matches!(
                sink_acc,
                WorkerSinkAcc::Collect(_)
                    | WorkerSinkAcc::TopK(_)
                    | WorkerSinkAcc::WindowPartitioned(_)
            ) {
                let raw = chunker.into_raw();
                if raw > 0 {
                    Some(OwnedBudgetGuard::from_raw(Arc::clone(&budget), raw))
                } else {
                    None
                }
            } else {
                drop(chunker);
                None
            };
            collected_states.with(|all| {
                all.push((
                    wid,
                    WorkerResult {
                        sink: sink_acc,
                        budget_guard,
                        metrics: local_metrics,
                    },
                ));
            });
        };

        // Small-input bypass: skip `exec.run_parallel` completely when only 1 worker is needed.
        if workers <= 1 {
            run_worker(0);
        } else {
            exec.run_parallel(workers, &|wid, _active| {
                run_worker(wid);
            });
        }

        if let Some(err) = first_err.into_inner() {
            return Err(err);
        }
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        let mut worker_results = collected_states.into_inner();
        worker_results.sort_unstable_by_key(|(wid, _)| *wid);
        let mut total_metrics = WorkerMetrics::default();
        let mut sink_accs = Vec::with_capacity(worker_results.len());
        let mut sink_guards = Vec::with_capacity(worker_results.len());
        for (_, wr) in worker_results {
            total_metrics.add(&wr.metrics);
            sink_accs.push(wr.sink);
            if let Some(g) = wr.budget_guard {
                sink_guards.push(g);
            }
        }

        // Finalize sink (may execute one sequential second outer `exec.run_parallel` for
        // radix-partitioned aggregation merge or parallel window evaluation).
        let tf_start = clock.now_ns();
        let output_batches = finalize_sink(
            &self.sink,
            sink_accs,
            sink_guards,
            &post_proj_schema,
            self.config.hash_seed,
            cmp_mode,
            &budget,
            &budget_acct,
            &spilled_bytes,
            exec,
            cancel,
        )?;
        let tf_end = clock.now_ns();
        total_metrics.sink_ns += tf_end.saturating_sub(tf_start);

        let sink_rows_out: u64 = output_batches.iter().map(|b| b.len() as u64).sum();
        let peak_mem = budget.peak();
        let spilled_total = spilled_bytes.load(Ordering::Relaxed);

        let mut ops = Vec::with_capacity(4);
        ops.push(OperatorProfile {
            name: "Scan",
            rows_in: 0,
            rows_out: total_metrics.scan_rows,
            batches: total_metrics.scan_batches,
            time_ns: total_metrics.scan_ns,
            peak_mem_bytes: 0,
            spilled_bytes: 0,
        });
        if self.filter.is_some() {
            ops.push(OperatorProfile {
                name: "Filter",
                rows_in: total_metrics.filter_rows_in,
                rows_out: total_metrics.filter_rows_out,
                batches: total_metrics.filter_batches,
                time_ns: total_metrics.filter_ns,
                peak_mem_bytes: 0,
                spilled_bytes: 0,
            });
        }
        if self.project.is_some() {
            ops.push(OperatorProfile {
                name: "Project",
                rows_in: total_metrics.proj_rows_in,
                rows_out: total_metrics.proj_rows_out,
                batches: total_metrics.proj_batches,
                time_ns: total_metrics.proj_ns,
                peak_mem_bytes: 0,
                spilled_bytes: 0,
            });
        }
        ops.push(OperatorProfile {
            name: self.sink.profile_name(),
            rows_in: total_metrics.sink_rows_in,
            rows_out: sink_rows_out,
            batches: total_metrics.sink_batches,
            time_ns: total_metrics.sink_ns,
            peak_mem_bytes: peak_mem,
            spilled_bytes: spilled_total,
        });

        let total_ns = clock.now_ns().saturating_sub(t_start);
        Ok((output_batches, QueryProfile { ops, total_ns }))
    }
}

#[derive(Default)]
struct WorkerMetrics {
    scan_rows: u64,
    scan_batches: u64,
    scan_ns: u64,
    filter_rows_in: u64,
    filter_rows_out: u64,
    filter_batches: u64,
    filter_ns: u64,
    proj_rows_in: u64,
    proj_rows_out: u64,
    proj_batches: u64,
    proj_ns: u64,
    sink_rows_in: u64,
    sink_batches: u64,
    sink_ns: u64,
}

impl WorkerMetrics {
    fn add(&mut self, other: &Self) {
        self.scan_rows += other.scan_rows;
        self.scan_batches += other.scan_batches;
        self.scan_ns += other.scan_ns;
        self.filter_rows_in += other.filter_rows_in;
        self.filter_rows_out += other.filter_rows_out;
        self.filter_batches += other.filter_batches;
        self.filter_ns += other.filter_ns;
        self.proj_rows_in += other.proj_rows_in;
        self.proj_rows_out += other.proj_rows_out;
        self.proj_batches += other.proj_batches;
        self.proj_ns += other.proj_ns;
        self.sink_rows_in += other.sink_rows_in;
        self.sink_batches += other.sink_batches;
        self.sink_ns += other.sink_ns;
    }
}

struct WorkerResult {
    sink: WorkerSinkAcc,
    budget_guard: Option<OwnedBudgetGuard>,
    metrics: WorkerMetrics,
}

enum WorkerSinkAcc {
    Collect(Vec<OwnedBatch>),
    UngroupedAgg(UngroupedState),
    GroupedAgg(Box<WorkerGroupedState>),
    TopK(TopKCollector),
    WindowPartitioned(Box<WindowPartitionCollector>),
}

impl WorkerSinkAcc {
    fn new(
        sink: &Sink,
        schema: &[LogicalType],
        seed: u64,
        cmp_mode: CmpMode,
        local_ht_limit: usize,
    ) -> Result<Self, EngineError> {
        match sink {
            Sink::Collect | Sink::Sort(_) => Ok(Self::Collect(Vec::new())),
            Sink::Window(spec) => {
                if spec.partition_by.is_empty() {
                    Ok(Self::Collect(Vec::new()))
                } else {
                    Ok(Self::WindowPartitioned(Box::new(
                        WindowPartitionCollector::new(schema, &spec.partition_by, seed),
                    )))
                }
            }
            Sink::HashAggregate(spec) => {
                if spec.group_by.is_empty() {
                    Ok(Self::UngroupedAgg(UngroupedState::new(&spec.aggs, schema)?))
                } else {
                    Ok(Self::GroupedAgg(Box::new(WorkerGroupedState::new(
                        spec,
                        schema,
                        seed,
                        local_ht_limit,
                    )?)))
                }
            }
            Sink::TopK { keys, limit } => Ok(Self::TopK(TopKCollector::new(
                schema.to_vec(),
                keys.clone(),
                *limit,
                cmp_mode,
            )?)),
        }
    }

    fn consume(
        &mut self,
        batch: &VectorBatch<'_>,
        sink: &Sink,
        seed: u64,
        budget_acct: &Arc<dyn BudgetAccount>,
        chunker: &mut super::budget::BudgetChunker<'_>,
        spilled_counter: &AtomicU64,
    ) -> Result<(), EngineError> {
        if batch.is_empty() {
            return Ok(());
        }
        match self {
            Self::Collect(out) => {
                let mut cloned = batch.clone();
                cloned.compact();
                if !cloned.buffers.is_empty() {
                    cloned.compact_dead_buffers_with_budget(Some(budget_acct));
                }
                let owned = cloned
                    .into_owned_with_budget(Some(budget_acct))
                    .ok_or(EngineError::OutOfMemory)?;
                let col_bytes = estimate_batch_untracked_bytes(&owned);
                chunker.track_add(col_bytes)?;
                out.push(owned);
                Ok(())
            }
            Self::UngroupedAgg(st) => {
                st.consume_batch(batch);
                Ok(())
            }
            Self::GroupedAgg(st) => {
                let Sink::HashAggregate(spec) = sink else {
                    unreachable!()
                };
                st.consume_batch(batch, spec, seed, chunker, spilled_counter)
            }
            Self::TopK(collector) => collector.push_batch_with_chunker(batch, Some(chunker)),
            Self::WindowPartitioned(collector) => {
                collector.push_batch(batch);
                chunker.set_usage(collector.staged_bytes())
            }
        }
    }
}

fn collect_sorted_batches(accs: Vec<WorkerSinkAcc>) -> Vec<OwnedBatch> {
    let mut all = Vec::new();
    for acc in accs {
        if let WorkerSinkAcc::Collect(bs) = acc {
            all.extend(bs);
        }
    }
    all.sort_by_key(|b| b.batch_seq);
    all
}

#[allow(clippy::too_many_arguments)]
fn finalize_sink(
    sink: &Sink,
    accs: Vec<WorkerSinkAcc>,
    sink_guards: Vec<OwnedBudgetGuard>,
    schema: &[LogicalType],
    seed: u64,
    cmp_mode: CmpMode,
    budget: &Arc<BudgetPool>,
    budget_acct: &Arc<dyn BudgetAccount>,
    spilled_counter: &AtomicU64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    match sink {
        Sink::Collect => {
            let out = collect_sorted_batches(accs);
            drop(sink_guards);
            Ok(out)
        }
        Sink::HashAggregate(spec) => {
            drop(sink_guards);
            let out_schema = aggregate_output_schema(schema, spec)?;
            if spec.group_by.is_empty() {
                let mut combined = UngroupedState::new(&spec.aggs, schema)?;
                for acc in accs {
                    if let WorkerSinkAcc::UngroupedAgg(st) = acc {
                        combined.merge(&st);
                    }
                }
                Ok(vec![combined.finish(&out_schema)])
            } else {
                let workers: Vec<WorkerGroupedState> = accs
                    .into_iter()
                    .filter_map(|acc| match acc {
                        WorkerSinkAcc::GroupedAgg(w) => Some(*w),
                        _ => None,
                    })
                    .collect();
                merge_grouped_workers(
                    workers,
                    spec,
                    schema,
                    &out_schema,
                    seed,
                    budget,
                    spilled_counter,
                    exec,
                    cancel,
                )
            }
        }
        Sink::Sort(keys) => {
            let all = collect_sorted_batches(accs);
            let out = sort_batches_with_budget(&all, keys, cmp_mode, Some(budget), exec, cancel)?;
            drop(all);
            drop(sink_guards);
            Ok(out)
        }
        Sink::TopK { keys, limit } => {
            let mut merged = TopKCollector::new(schema.to_vec(), keys.clone(), *limit, cmp_mode)?;
            let mut merge_chunker = budget.chunker();
            for acc in accs {
                if let WorkerSinkAcc::TopK(c) = acc {
                    merged.merge_with_chunker(c, Some(&mut merge_chunker))?;
                }
            }
            drop(sink_guards);
            let out = merged.finish_with_budget(Some(budget_acct))?;
            drop(merge_chunker);
            Ok(out)
        }
        Sink::Window(spec) => {
            if spec.partition_by.is_empty() {
                let all = collect_sorted_batches(accs);
                eval_window_owned(all, sink_guards, spec, Some(budget), exec, cancel)
            } else {
                let collectors: Vec<WindowPartitionCollector> = accs
                    .into_iter()
                    .filter_map(|acc| match acc {
                        WorkerSinkAcc::WindowPartitioned(c) => Some(*c),
                        _ => None,
                    })
                    .collect();
                eval_window_partitioned(collectors, sink_guards, spec, Some(budget), exec, cancel)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{InlineExecutor, NeverCancel, NoopClock};
    use crate::ir::{AggOp, BinaryOp};
    use crate::model::columnar::{ColumnData, ScalarValue};

    #[test]
    fn pipeline_filter_project_hash_agg_and_profile() {
        let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], 10);
        if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
            v.extend_from_slice(&[1, 1, 2, 2, 3, 3, 4, 4]);
        }
        if let ColumnData::FlatF64(v) = &mut b.columns[1].data {
            v.extend_from_slice(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
        }
        b.raw_len = 8;

        let batches = [b];
        let src = super::super::BatchSliceSource::from_batches(&batches);
        let filter = Expr::binary(BinaryOp::Ge, Expr::col(0), Expr::lit(ScalarValue::Int64(2)));
        let project = vec![
            Expr::col(0),
            Expr::binary(
                BinaryOp::Mul,
                Expr::col(1),
                Expr::lit(ScalarValue::Float64(2.0)),
            ),
        ];
        let agg = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
        };

        let pipe = Pipeline::new(EngineConfig::default())
            .with_filter(filter)
            .with_project(project)
            .with_sink(Sink::HashAggregate(agg));

        let (out, profile) = pipe
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(profile.ops.len(), 4);
        assert_eq!(profile.ops[0].name, "Scan");
        assert_eq!(profile.ops[0].rows_out, 8);
        assert_eq!(profile.ops[1].name, "Filter");
        assert_eq!(profile.ops[1].rows_out, 6);
        assert_eq!(profile.ops[2].name, "Project");
        assert_eq!(profile.ops[2].rows_out, 6);
        assert_eq!(profile.ops[3].name, "HashAggregate");
        assert_eq!(profile.ops[3].rows_out, 3);
        let explain = profile.format_explain_analyze();
        assert!(explain.contains("HashAggregate"));

        let mut rows = Vec::new();
        for batch in &out {
            for r in 0..batch.len() {
                rows.push((
                    batch.columns[0].slice_row_scalar(r, &batch.buffers),
                    batch.columns[1].slice_row_scalar(r, &batch.buffers),
                    batch.columns[2].slice_row_scalar(r, &batch.buffers),
                ));
            }
        }
        rows.sort_by_key(|r| match r.0 {
            ScalarValue::Int64(k) => k,
            _ => 0,
        });
        assert_eq!(
            rows,
            vec![
                (
                    ScalarValue::Int64(2),
                    ScalarValue::Int64(2),
                    ScalarValue::Float64(140.0)
                ),
                (
                    ScalarValue::Int64(3),
                    ScalarValue::Int64(2),
                    ScalarValue::Float64(220.0)
                ),
                (
                    ScalarValue::Int64(4),
                    ScalarValue::Int64(2),
                    ScalarValue::Float64(300.0)
                ),
            ]
        );
    }

    #[test]
    fn shared_budget_pool_caps_collect_topk_and_window_and_releases_to_zero() {
        use crate::ir::{FrameBound, FrameKind, WindowFrame, WindowOp};
        use crate::model::columnar::{BufferBacking, StringView};

        // Build a batch with 256 rows and out-of-line (> 12 B) borrowed strings (~10 KiB total).
        let mut backing = Vec::new();
        let mut views = Vec::with_capacity(256);
        let mut ids = Vec::with_capacity(256);
        let mut parts = Vec::with_capacity(256);
        for i in 0..256i64 {
            ids.push(i);
            parts.push(i % 4);
            let s = alloc::format!("shared_budget_payload_row_{i:04}");
            let off = backing.len() as u32;
            backing.extend_from_slice(s.as_bytes());
            views.push(StringView::new_outline(s.as_bytes(), 0, off));
        }

        let make_batch = || {
            let mut b = VectorBatch::new_with_schema(
                &[LogicalType::Int64, LogicalType::Int64, LogicalType::Utf8],
                256,
            );
            b.columns[0].data = ColumnData::FlatI64(ids.clone());
            b.columns[1].data = ColumnData::FlatI64(parts.clone());
            b.columns[2].data = ColumnData::StringView(views.clone());
            b.buffers.push(BufferBacking::Borrowed(&backing));
            b.raw_len = 256;
            b
        };

        let sinks = [
            Sink::Collect,
            Sink::TopK {
                keys: vec![SortKey::desc(0)],
                limit: 128,
            },
            Sink::Window(WindowSpec::new(
                Vec::new(),
                vec![SortKey::asc(0)],
                WindowFrame {
                    kind: FrameKind::Rows,
                    start: FrameBound::Preceding(2),
                    end: FrameBound::CurrentRow,
                },
                vec![WindowOp::Sum(0)],
            )),
            Sink::Window(WindowSpec::new(
                vec![1],
                vec![SortKey::asc(0)],
                WindowFrame {
                    kind: FrameKind::Rows,
                    start: FrameBound::Preceding(2),
                    end: FrameBound::CurrentRow,
                },
                vec![WindowOp::Sum(0)],
            )),
        ];

        for sink in sinks {
            // 1. Generous shared BudgetPool succeeds, records peak > 0, and returns used == 0 on drop.
            let generous = Arc::new(BudgetPool::new(4 * 1024 * 1024, None));
            let batches = [make_batch()];
            let src = super::super::BatchSliceSource::from_batches(&batches);
            let pipe = Pipeline::new(EngineConfig {
                budget_pool: Some(Arc::clone(&generous)),
                ..EngineConfig::default()
            })
            .with_sink(sink.clone());
            let (out, _) = pipe
                .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
                .unwrap();
            assert!(!out.is_empty());
            assert!(
                generous.peak() > 0,
                "expected shared BudgetPool peak > 0 for {:?}",
                sink.profile_name()
            );
            drop(out);
            assert_eq!(
                generous.used(),
                0,
                "shared BudgetPool must return to 0 after drop for {:?}",
                sink.profile_name()
            );

            // 2. Tight shared BudgetPool denies with OutOfMemory and leaves used == 0.
            let tight = Arc::new(BudgetPool::new(256, None));
            let batches2 = [make_batch()];
            let src2 = super::super::BatchSliceSource::from_batches(&batches2);
            let tight_pipe = Pipeline::new(EngineConfig {
                budget_pool: Some(Arc::clone(&tight)),
                ..EngineConfig::default()
            })
            .with_sink(sink.clone());
            let err = tight_pipe
                .execute(&src2, &InlineExecutor, &NeverCancel, &NoopClock)
                .unwrap_err();
            assert_eq!(
                err,
                EngineError::OutOfMemory,
                "expected OutOfMemory for {:?}",
                sink.profile_name()
            );
            assert_eq!(
                tight.used(),
                0,
                "shared BudgetPool must return to 0 on OOM for {:?}",
                sink.profile_name()
            );
        }
    }
}
