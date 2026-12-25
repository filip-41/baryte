//! Topological multi-input DAG execution [`PipelineGraph`] with open [`PipelineSink`],
//! spillable [`ArtifactStore`] / [`BatchSpool`], [`crate::model::columnar::DynamicFilterSlot`]
//! barrier publishing, cooperative [`super::StageCancel`], and global parallel [`LimitSink`].

mod graph;
mod ops;
mod sinks;
mod spool;

pub use graph::{PipelineGraph, PipelineStage};
pub use ops::{FilterOp, OpFactory, OpStatus, ProjectOp, PushOperator, VmPushOp};
pub use sinks::{LimitSink, PipelineSink, Sink, SinkContext, WorkerSink, WriterBatchSink};
pub(crate) use spool::take_to_owned_batch;
pub use spool::{ArtifactStore, BatchSink, BatchSpool, CollectBatchSink, StageArtifact};

/// Unique handle identifying a stage node inside a [`PipelineGraph`] DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StageId(pub u32);

#[cfg(test)]
mod tests {
    use super::spool::MultiSpoolSource;
    use super::*;
    use crate::engine::budget::estimate_batch_untracked_bytes;
    use crate::engine::{BudgetPool, EngineConfig, EngineError};
    use crate::host::CancelToken;
    #[cfg(feature = "fmt-csv")]
    use crate::host::Executor;
    use crate::host::{InlineExecutor, NeverCancel, NoopClock};
    use crate::ir::{AggOp, BinaryOp, Instr, Op};
    use crate::ir::{AggregateSpec, ColId, EvalDialect, ExprArena, JqProgram, SortKey, WindowSpec};
    use crate::model::columnar::BatchSliceSource;
    use crate::model::columnar::{
        BATCH_SIZE, BudgetAccount, ColumnData, LogicalType, MorselSource, OwnedBatch, ScalarValue,
        StringView, VectorBatch,
    };
    #[cfg(feature = "fmt-csv")]
    use crate::model::columnar::{ColumnPredicate, DynamicFilterSlot, PredicateOp, ScanPredicate};
    use alloc::boxed::Box;
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;
    #[cfg(feature = "fmt-csv")]
    use core::any::Any;
    use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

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
        let src = BatchSliceSource::from_batches(&batches);
        let mut arena = ExprArena::new();
        let (c0, c1) = (arena.col(ColId(0)), arena.col(ColId(1)));
        let l2 = arena.lit_expr(ScalarValue::Int64(2));
        let lf2 = arena.lit_expr(ScalarValue::Float64(2.0));
        let filter = arena.binary(BinaryOp::Ge, c0, l2);
        let mul = arena.binary(BinaryOp::Mul, c1, lf2);
        let arena = Arc::new(arena);
        let agg = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        };

        let pipe = PipelineGraph::new()
            .with_filter_arena(Arc::clone(&arena), filter)
            .with_project_arena(arena, vec![c0, mul])
            .with_sink(Sink::HashAggregate(agg));

        let (out, profile) = pipe
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(profile.ops.len(), 4);
        assert_eq!(profile.ops[0].rows_out, 8);
        assert_eq!(profile.ops[1].rows_out, 6);
        assert_eq!(profile.ops[2].rows_out, 6);
        assert_eq!(profile.ops[3].rows_out, 3);
        assert!(profile.format_explain_analyze().contains("HashAggregate"));

        let mut rows: Vec<_> = out
            .iter()
            .flat_map(|batch| {
                (0..batch.len()).map(|r| {
                    (
                        batch.columns[0].slice_row_scalar(r),
                        batch.columns[1].slice_row_scalar(r),
                        batch.columns[2].slice_row_scalar(r),
                    )
                })
            })
            .collect();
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
    fn pipeline_graph_composes_filter_coalesce_vm_expansion_and_limit_sink() {
        let mut batches = Vec::new();
        for b_idx in 0..4i64 {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Utf8], 2);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                v.extend_from_slice(&[b_idx * 2, b_idx * 2 + 1]);
            }
            if let ColumnData::StringView { views: v, .. } = &mut b.columns[1].data {
                v.push(StringView::new_inline(b"a"));
                v.push(StringView::new_inline(b"b"));
            }
            b.raw_len = 2;
            b.batch_seq = b_idx as u64;
            batches.push(b);
        }

        let program = Arc::new(JqProgram::new(
            vec![
                Instr::new(Op::Comma, 3),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Ret, 0),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Ret, 0),
            ],
            Vec::new(),
            Vec::new(),
            EvalDialect::Jq2vl,
        ));

        let cutoff = Arc::new(AtomicU64::new(u64::MAX));
        let mut arena = ExprArena::new();
        let c0 = arena.col(ColId(0));
        let l2 = arena.lit_expr(ScalarValue::Int64(2));
        let filter = arena.binary(BinaryOp::Ge, c0, l2);
        let prog_c = Arc::clone(&program);
        let graph = PipelineGraph::new()
            .with_operator_factory(Arc::new(move || {
                Box::new(FilterOp::from_arena(
                    arena.clone(),
                    filter,
                    EvalDialect::Sql3vl,
                ))
            }))
            .with_operator_factory(Arc::new(move || Box::new(VmPushOp::new(&prog_c, 0))))
            .with_pipeline_sink(Arc::new(LimitSink::with_cutoff_seq(5, Arc::clone(&cutoff))));

        let src = BatchSliceSource::from_batches(&batches);
        let (out, prof) = graph
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_ne!(cutoff.load(Ordering::Acquire), u64::MAX);
        assert_eq!(prof.ops.len(), 4);

        let emitted_vals: Vec<_> = out
            .iter()
            .flat_map(|b| (0..b.len()).map(|r| b.columns[2].slice_row_scalar(r)))
            .collect();
        assert_eq!(
            emitted_vals,
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Int64(2),
                ScalarValue::Int64(3),
                ScalarValue::Int64(3),
                ScalarValue::Int64(4),
            ]
        );
    }

    #[test]
    fn pipeline_graph_multi_stage_barrier_runs_upstream_before_downstream() {
        let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], 8);
        if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
            v.extend_from_slice(&[1, 1, 2, 2, 3, 3, 4, 4]);
        }
        if let ColumnData::FlatF64(v) = &mut b.columns[1].data {
            v.extend_from_slice(&[5.0, 15.0, 25.0, 35.0, 10.0, 20.0, 50.0, 50.0]);
        }
        b.raw_len = 8;

        let mut arena = ExprArena::new();
        let c1 = arena.col(ColId(1));
        let l30 = arena.lit_expr(ScalarValue::Float64(30.0));
        let f30 = arena.binary(BinaryOp::Ge, c1, l30);
        let graph = PipelineGraph::new()
            .with_sink(Sink::HashAggregate(AggregateSpec {
                group_by: vec![0],
                aggs: vec![AggOp::Sum(1)],
                grouping_sets: Vec::new(),
            }))
            .then_stage(
                PipelineStage::new()
                    .with_filter_arena(Arc::new(arena), f30)
                    .with_sink(Sink::TopK {
                        keys: vec![SortKey::desc(1)],
                        limit: 2,
                    }),
            );

        let batches = [b];
        let src = BatchSliceSource::from_batches(&batches);
        let (out, _) = graph
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        let rows: Vec<_> = out
            .iter()
            .flat_map(|ob| {
                (0..ob.len()).map(|r| {
                    (
                        ob.columns[0].slice_row_scalar(r),
                        ob.columns[1].slice_row_scalar(r),
                    )
                })
            })
            .collect();
        assert_eq!(
            rows,
            vec![
                (ScalarValue::Int64(4), ScalarValue::Float64(100.0)),
                (ScalarValue::Int64(2), ScalarValue::Float64(60.0)),
            ]
        );
    }

    #[test]
    fn unpartitioned_window_over_half_budget_transfers_reservation_without_underflow() {
        use crate::ir::{FrameBound, FrameKind, SortKey, WindowFrame, WindowOp};

        let n = 4096usize;
        let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], n);
        if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
            v.extend((0..n as i64).rev());
        }
        if let ColumnData::FlatF64(v) = &mut b.columns[1].data {
            v.extend((0..n).map(|i| i as f64));
        }
        b.raw_len = n;

        let input_bytes = estimate_batch_untracked_bytes(&b);
        let limit = (input_bytes * 5) / 2 + 16 * 1024;
        let pool = Arc::new(BudgetPool::new(limit, None));
        let cfg = EngineConfig {
            budget_pool: Some(Arc::clone(&pool)),
            ..EngineConfig::default()
        };
        let spec = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            WindowFrame {
                kind: FrameKind::Rows,
                start: FrameBound::Preceding(2),
                end: FrameBound::CurrentRow,
                exclude: crate::ir::FrameExclude::NoOthers,
            },
            vec![WindowOp::RowNumber],
        );

        let batches = [b];
        let src = BatchSliceSource::from_batches(&batches);
        let (out, _) = PipelineGraph::with_config(cfg)
            .with_sink(Sink::Window(spec))
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(out.iter().map(VectorBatch::len).sum::<usize>(), n);
        assert_eq!(pool.used(), 0);
        assert!(pool.peak() <= limit);
    }

    #[test]
    fn vm_push_op_compacts_store_across_streaming_batches_and_honors_cutoff_seq() {
        let program = JqProgram::new(
            vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
            Vec::new(),
            Vec::new(),
            EvalDialect::Jq2vl,
        );
        let n_batches = if cfg!(miri) { 8usize } else { 50usize };
        let rows_per_batch = 16usize;
        let payload = "streaming_vm_payload_longer_than_inline_twelve_bytes_0123456789";

        let pool = Arc::new(BudgetPool::new(1 << 20, None));
        let mut vm_op = VmPushOp::new(&program, 0).with_budget(Arc::clone(&pool));
        let mut max_store_bytes = 0usize;
        for seq in 0..n_batches {
            let mut arena = Vec::new();
            let mut views = Vec::with_capacity(rows_per_batch);
            for _ in 0..rows_per_batch {
                let off = arena.len() as u32;
                arena.extend_from_slice(payload.as_bytes());
                views.push(StringView::new_outline(payload.as_bytes(), 0, off));
            }
            let batch = VectorBatch {
                columns: vec![crate::model::columnar::ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: crate::model::columnar::BufferBackingList::One(
                            crate::model::columnar::BufferBacking::from_vec(arena),
                        ),
                    },
                )],
                sel: None,
                raw_len: rows_per_batch,
                batch_seq: seq as u64,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            };
            let mut out = None;
            assert_eq!(
                vm_op.execute(Some(batch), &mut out).unwrap(),
                OpStatus::HaveMoreOutput
            );
            assert_eq!(out.unwrap().len(), rows_per_batch);
            let mut done_out = None;
            assert_eq!(
                vm_op.execute(None, &mut done_out).unwrap(),
                OpStatus::NeedMoreInput
            );
            assert!(done_out.is_none());
            max_store_bytes = max_store_bytes.max(vm_op.vm().store.estimated_owned_bytes());
        }
        assert_eq!(max_store_bytes, 0);
        drop(vm_op);
        assert_eq!(pool.used(), 0);

        let mut batches = Vec::new();
        for seq in 0..10u64 {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 2);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                v.extend_from_slice(&[seq as i64 * 2, seq as i64 * 2 + 1]);
            }
            b.raw_len = 2;
            b.batch_seq = seq;
            batches.push(b);
        }
        let cutoff = Arc::new(AtomicU64::new(2));
        let graph = PipelineGraph::new()
            .with_pipeline_sink(Arc::new(LimitSink::with_cutoff_seq(100, cutoff)));
        let src = BatchSliceSource::from_batches(&batches);
        let (out, prof) = graph
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(out.iter().map(VectorBatch::len).sum::<usize>(), 6);
        assert_eq!(prof.ops[0].batches, 3);
    }

    #[test]
    fn dag_multi_input_union_custom_artifact_and_dynamic_filter_slot() {
        let make_i64 = |vals: &[i64]| {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], vals.len());
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                v.extend_from_slice(vals);
            }
            b.raw_len = vals.len();
            b
        };
        let b0 = [make_i64(&[10, 20])];
        let b1 = [make_i64(&[5, 15, 25])];
        let src0 = BatchSliceSource::from_batches(&b0);
        let src1 = BatchSliceSource::from_batches(&b1);

        let mut g = PipelineGraph::empty(EngineConfig::default());
        let s0 = g.add_source_stage(0, Vec::new(), PipelineStage::new());
        let mut arena = ExprArena::new();
        let c0 = arena.col(ColId(0));
        let l15 = arena.lit_expr(ScalarValue::Int64(15));
        let f15 = arena.binary(BinaryOp::Ge, c0, l15);
        let s1 = g.add_source_stage(
            1,
            vec![s0],
            PipelineStage::new().with_filter_arena(Arc::new(arena), f15),
        );
        let s2 = g.add_stage(
            vec![s0, s1],
            PipelineStage::new().with_sink(Sink::Sort(vec![SortKey::asc(0)])),
        );
        let g = g.with_output_stage(s2);

        let (out, _artifacts, _prof) = g
            .execute_dag(&[&src0, &src1], &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        let vals: Vec<i64> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| match b.columns[0].slice_row_scalar(r) {
                    ScalarValue::Int64(v) => v,
                    _ => panic!("expected i64"),
                })
            })
            .collect();
        assert_eq!(vals, vec![10, 15, 20, 25]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_global_limit_sink_and_composite_batch_seq_vm_order() {
        let exec = crate::host::ThreadPoolExecutor::new(8);
        let mut batches = Vec::new();
        for seq in 0..64u64 {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 16);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                for i in 0..16i64 {
                    v.push((seq as i64) * 16 + i);
                }
            }
            b.raw_len = 16;
            b.batch_seq = seq;
            batches.push(b);
        }
        let src = BatchSliceSource::from_batches(&batches);
        let (out, _prof) = PipelineGraph::new()
            .with_sink(Sink::Limit(10))
            .execute(&src, &exec, &NeverCancel, &NoopClock)
            .unwrap();
        let total_rows: usize = out.iter().map(VectorBatch::len).sum();
        assert_eq!(total_rows, 10);

        // Parallel 1:N VM expansion preserves deterministic composite BatchSeq order.
        let mut vm_batches = Vec::new();
        for seq in 0..16u64 {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 4);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                for i in 0..4i64 {
                    v.push((seq as i64) * 4 + i);
                }
            }
            b.raw_len = 4;
            b.batch_seq = seq;
            vm_batches.push(b);
        }
        let prog = Arc::new(JqProgram::new(
            vec![
                Instr::new(Op::Comma, 3),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Ret, 0),
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Ret, 0),
            ],
            Vec::new(),
            Vec::new(),
            EvalDialect::Jq2vl,
        ));
        let p_clone = Arc::clone(&prog);
        let graph = PipelineGraph::new()
            .with_operator_factory(Arc::new(move || Box::new(VmPushOp::new(&p_clone, 0))))
            .with_sink(Sink::Collect);
        let (par_out, _) = graph
            .execute(
                &BatchSliceSource::from_batches(&vm_batches),
                &exec,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        let (seq_out, _) = graph
            .execute(
                &BatchSliceSource::from_batches(&vm_batches),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        let collect_vals = |bs: &[OwnedBatch]| -> Vec<ScalarValue> {
            bs.iter()
                .flat_map(|b| (0..b.len()).map(|r| b.columns[0].slice_row_scalar(r)))
                .collect()
        };
        assert_eq!(collect_vals(&par_out), collect_vals(&seq_out));
        for w in par_out.windows(2) {
            assert!(w[0].seq() < w[1].seq());
        }
    }

    #[cfg(feature = "fmt-csv")]
    #[test]
    fn dag_custom_artifact_and_csv_dynamic_filter_pushdown() {
        struct CountBuildSink(Arc<DynamicFilterSlot>);
        struct CountWorker(u64);
        impl WorkerSink for CountWorker {
            fn consume_borrowed(
                &mut self,
                batch: &VectorBatch<'_>,
                _: &SinkContext<'_>,
            ) -> Result<bool, EngineError> {
                self.0 += batch.len() as u64;
                Ok(false)
            }
            fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
                self
            }
        }
        impl PipelineSink for CountBuildSink {
            fn name(&self) -> &'static str {
                "CountBuild"
            }
            fn new_worker(
                &self,
                _: &[LogicalType],
                _: &SinkContext<'_>,
            ) -> Result<Box<dyn WorkerSink>, EngineError> {
                Ok(Box::new(CountWorker(0)))
            }
            fn finalize(
                &self,
                workers: Vec<Box<dyn WorkerSink>>,
                _: &[LogicalType],
                _: &SinkContext<'_>,
                _: &dyn Executor,
                _: &dyn CancelToken,
                _: &mut dyn BatchSink,
            ) -> Result<Option<StageArtifact>, EngineError> {
                let total: u64 = workers
                    .into_iter()
                    .filter_map(|w| w.into_any().downcast::<CountWorker>().ok())
                    .map(|w| w.0)
                    .sum();
                self.0
                    .publish(Arc::new(ColumnPredicate::single(ScanPredicate {
                        col: 0,
                        op: PredicateOp::Between {
                            lo: ScalarValue::Int64(10),
                            hi: ScalarValue::Int64(20),
                            lo_inclusive: true,
                            hi_inclusive: true,
                        },
                    })));
                Ok(Some(StageArtifact::Custom(Arc::new(total))))
            }
        }

        struct SlotFilteredSource {
            batches: Vec<OwnedBatch>,
            schema: [LogicalType; 1],
            slot: Arc<DynamicFilterSlot>,
            next: AtomicUsize,
        }
        impl MorselSource<'static> for SlotFilteredSource {
            type Morsel = Option<usize>;
            type WorkerState = Vec<u32>;
            fn schema(&self) -> &[LogicalType] {
                &self.schema
            }
            fn suggested_parallelism(&self) -> usize {
                1
            }
            fn claim_morsel(&self) -> Option<Self::Morsel> {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                (i < self.batches.len()).then_some(Some(i))
            }
            fn new_worker_state(&self) -> Self::WorkerState {
                Vec::new()
            }
            fn next_batch(
                &self,
                morsel: &mut Self::Morsel,
                sel: &mut Vec<u32>,
                out: &mut VectorBatch<'static>,
                _: &dyn CancelToken,
            ) -> Result<bool, crate::model::SourceError> {
                let Some(i) = morsel.take() else {
                    return Ok(false);
                };
                let mut b = self.batches[i].clone();
                if let Some(pred) = self.slot.snapshot() {
                    for p in pred.predicates() {
                        crate::model::columnar::eval_column_predicate(
                            &b.columns[p.col],
                            &p.op,
                            b.sel.as_deref(),
                            b.raw_len,
                            sel,
                        );
                        b.apply_selection(sel.clone());
                    }
                }
                *out = b;
                Ok(!out.is_empty())
            }
        }

        let make_i64_batch = |vals: Vec<i64>| {
            let raw_len = vals.len();
            VectorBatch {
                columns: vec![crate::model::columnar::ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vals),
                )],
                sel: None,
                raw_len,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            }
        };
        let dyn_slot = Arc::new(DynamicFilterSlot::new());
        let build_src = SlotFilteredSource {
            batches: vec![make_i64_batch(vec![10, 20])],
            schema: [LogicalType::Int64],
            slot: Arc::new(DynamicFilterSlot::new()),
            next: AtomicUsize::new(0),
        };
        let probe_src = SlotFilteredSource {
            batches: vec![make_i64_batch(vec![5, 10, 15, 20, 25])],
            schema: [LogicalType::Int64],
            slot: Arc::clone(&dyn_slot),
            next: AtomicUsize::new(0),
        };

        let mut g = PipelineGraph::empty(EngineConfig::default());
        let s_build = g.add_source_stage(
            0,
            Vec::new(),
            PipelineStage::new()
                .with_pipeline_sink(Arc::new(CountBuildSink(Arc::clone(&dyn_slot)))),
        );
        let s_probe = g.add_source_stage(1, vec![s_build], PipelineStage::new());
        let g = g.with_output_stage(s_probe);
        let (out, artifacts, _) = g
            .execute_dag(
                &[&build_src, &probe_src],
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        // Custom artifact of consumed upstream stage is released once its last consumer completes.
        assert!(artifacts.custom::<u64>(s_build).is_none());
        assert_eq!(dyn_slot.generation(), 1);
        let kept: Vec<i64> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| match b.columns[0].slice_row_scalar(r) {
                    ScalarValue::Int64(v) => v,
                    _ => panic!("expected i64"),
                })
            })
            .collect();
        assert_eq!(kept, vec![10, 15, 20]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_limit_sink_preserves_batch_seq_order_and_resets_cleanly() {
        struct DelayedSeq0Source {
            schema: [LogicalType; 1],
            next: AtomicUsize,
            late_done: AtomicUsize,
        }
        impl MorselSource<'static> for DelayedSeq0Source {
            type Morsel = Option<u64>;
            type WorkerState = ();
            fn schema(&self) -> &[LogicalType] {
                &self.schema
            }
            fn suggested_parallelism(&self) -> usize {
                4
            }
            fn claim_morsel(&self) -> Option<Self::Morsel> {
                let seq = self.next.fetch_add(1, Ordering::Relaxed);
                (seq < 8).then_some(Some(seq as u64))
            }
            fn new_worker_state(&self) {}
            fn next_batch(
                &self,
                morsel: &mut Self::Morsel,
                _: &mut (),
                out: &mut VectorBatch<'static>,
                _: &dyn CancelToken,
            ) -> Result<bool, crate::model::SourceError> {
                let Some(seq) = morsel.take() else {
                    return Ok(false);
                };
                if seq == 0 {
                    // Let other workers reach LimitSink ahead of seq 0.
                    for _ in 0..10_000 {
                        if self.late_done.load(Ordering::Acquire) > 0 {
                            break;
                        }
                        core::hint::spin_loop();
                    }
                } else {
                    self.late_done.fetch_add(1, Ordering::Release);
                }
                let base = (seq as i64) * 10;
                *out = VectorBatch {
                    columns: vec![crate::model::columnar::ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64((base..base + 5).collect()),
                    )],
                    sel: None,
                    raw_len: 5,
                    batch_seq: seq,
                    batch_sub_seq: 0,
                    outlier_mask: None,
                    outlier_rows: None,
                };
                Ok(true)
            }
        }

        let exec = crate::host::ThreadPoolExecutor::new(4);
        let limit_sink = Arc::new(LimitSink::new(5));
        let mut arena = ExprArena::new();
        let c0 = arena.col(ColId(0));
        let l0 = arena.lit_expr(ScalarValue::Int64(0));
        let filter = arena.binary(BinaryOp::Ge, c0, l0);
        let graph = PipelineGraph::new()
            .with_operator_factory(Arc::new(move || {
                Box::new(FilterOp::from_arena(
                    arena.clone(),
                    filter,
                    EvalDialect::Sql3vl,
                ))
            }))
            .with_pipeline_sink(Arc::clone(&limit_sink) as Arc<dyn PipelineSink>);

        for _ in 0..2 {
            let src = DelayedSeq0Source {
                schema: [LogicalType::Int64],
                next: AtomicUsize::new(0),
                late_done: AtomicUsize::new(0),
            };
            let (out, _) = graph
                .execute(&src, &exec, &NeverCancel, &NoopClock)
                .unwrap();
            let got: Vec<i64> = out
                .iter()
                .flat_map(|b| {
                    (0..b.len()).map(|r| match b.columns[0].slice_row_scalar(r) {
                        ScalarValue::Int64(v) => v,
                        _ => panic!("expected i64"),
                    })
                })
                .collect();
            assert_eq!(got, vec![0, 1, 2, 3, 4]);
        }
    }

    #[test]
    fn dag_spool_preserves_monotonic_order_tracks_spill_profile_and_validates_output_stage() {
        let spill_io = Arc::new(crate::host::MemSpillIo::new(4 << 20));
        // 1. Direct BatchSpool + MultiSpoolSource: spilled batches (0..k) and remaining
        //    in-memory batches (k..n) carry strictly monotonic BatchSeq with budget-tracked reads.
        let pool_sp = Arc::new(BudgetPool::new(4096, Some(Arc::clone(&spill_io) as _)));
        let mut spool = BatchSpool::new(vec![LogicalType::Int64], pool_sp.register_reservation(0));
        let spilled_cnt = AtomicU64::new(0);
        let mut next_val = 0i64;
        let mut n_batches = 0u64;
        while !spool.is_spilled() {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 128);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                v.extend(next_val..next_val + 128);
            }
            next_val += 128;
            b.raw_len = 128;
            // Deliberately pass duplicate input batch_seq=0 to prove BatchSpool assigns monotonic seqs.
            b.batch_seq = 0;
            spool.push(b, Some(&spilled_cnt)).unwrap();
            n_batches += 1;
        }
        // Push one small trailing batch that remains in memory after the spill.
        let mut tail_b = VectorBatch::new_with_schema(&[LogicalType::Int64], 4);
        if let ColumnData::FlatI64(v) = &mut tail_b.columns[0].data {
            v.extend(next_val..next_val + 4);
        }
        next_val += 4;
        tail_b.raw_len = 4;
        tail_b.batch_seq = 0;
        spool.push(tail_b, Some(&spilled_cnt)).unwrap();
        n_batches += 1;

        assert!(spool.is_spilled());
        assert!(!spool.in_memory.is_empty());
        assert!(spilled_cnt.load(Ordering::Relaxed) > 0);
        let acct: Arc<dyn BudgetAccount> = Arc::clone(&pool_sp) as Arc<dyn BudgetAccount>;
        let msrc = MultiSpoolSource::new(vec![&spool], acct);
        let mut seqs = Vec::new();
        let mut vals = Vec::new();
        while let Some(mut m) = msrc.claim_morsel() {
            let mut out = VectorBatch::new_with_schema(MorselSource::schema(&msrc), BATCH_SIZE);
            while msrc
                .next_batch(&mut m, &mut (), &mut out, &NeverCancel)
                .unwrap()
            {
                seqs.push(out.batch_seq);
                for r in 0..out.len() {
                    if let ScalarValue::Int64(v) = out.columns[0].slice_row_scalar(r) {
                        vals.push(v);
                    }
                }
            }
        }
        assert_eq!(seqs, (0..n_batches).collect::<Vec<_>>());
        assert_eq!(vals, (0..next_val).collect::<Vec<_>>());
        drop(spool);
        assert_eq!(pool_sp.used(), 0);

        // 2. End-to-end 2-stage DAG reports spool spill in QueryProfile and validates output_stage.
        let pool = Arc::new(BudgetPool::new(16 * 1024, Some(Arc::clone(&spill_io) as _)));
        let mut batches = Vec::new();
        for b_idx in 0..20u64 {
            let base = (b_idx as i64) * 32;
            let mut b = VectorBatch::new_with_schema(
                &[LogicalType::Int64, LogicalType::Int64, LogicalType::Int64],
                32,
            );
            for col in &mut b.columns {
                if let ColumnData::FlatI64(v) = &mut col.data {
                    v.extend(base..base + 32);
                }
            }
            b.raw_len = 32;
            b.batch_seq = b_idx;
            batches.push(b);
        }
        let src = BatchSliceSource::from_batches(&batches);
        let cfg = EngineConfig {
            budget_pool: Some(Arc::clone(&pool)),
            ..EngineConfig::default()
        };
        let mut g = PipelineGraph::empty(cfg.clone());
        let s0 = g.add_source_stage(
            0,
            Vec::new(),
            PipelineStage::new().with_sink(Sink::Sort(vec![SortKey::asc(0)])),
        );
        let mut pa = ExprArena::new();
        let pc0 = pa.col(ColId(0));
        let s1 = g.add_stage(
            vec![s0],
            PipelineStage::new().with_project_arena(Arc::new(pa), vec![pc0]),
        );
        let g = g.with_output_stage(s1);
        let (out, _, prof) = g
            .execute_dag(&[&src], &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        let got: Vec<i64> = out
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| match b.columns[0].slice_row_scalar(r) {
                    ScalarValue::Int64(v) => v,
                    _ => panic!("expected i64"),
                })
            })
            .collect();
        assert_eq!(got, (0..640i64).collect::<Vec<_>>());
        assert!(prof.ops.iter().any(|op| op.spilled_bytes > 0));
        assert_eq!(pool.used(), 0);

        let mut bad_g = PipelineGraph::empty(cfg);
        let _ = bad_g.add_source_stage(0, Vec::new(), PipelineStage::new());
        let bad_g = bad_g.with_output_stage(StageId(99));
        assert!(matches!(
            bad_g.execute_dag(&[&src], &InlineExecutor, &NeverCancel, &NoopClock),
            Err(EngineError::InvalidPlan(_))
        ));
    }

    #[test]
    fn limit_cutoff_still_flushes_coalesce_buffer_and_spool_spills_tracked_buffers() {
        let mut batches = Vec::new();
        for seq in 0..4u64 {
            let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64], 2);
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                v.extend_from_slice(&[(seq * 2) as i64, (seq * 2 + 1) as i64]);
            }
            b.raw_len = 2;
            b.batch_seq = seq;
            batches.push(b);
        }
        let src = BatchSliceSource::from_batches(&batches);
        let graph = PipelineGraph::new().with_sink(Sink::Custom(Arc::new(
            LimitSink::with_cutoff_seq(100, Arc::new(AtomicU64::new(2))),
        )));
        let (out, _) = graph
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(out.iter().map(VectorBatch::len).sum::<usize>(), 6);

        // LIMIT 0 cancels before scanning any morsel, and batch_seq == u64::MAX is preserved.
        let mut max_seq_batch = VectorBatch::new_with_schema(&[LogicalType::Int64], 2);
        if let ColumnData::FlatI64(v) = &mut max_seq_batch.columns[0].data {
            v.extend_from_slice(&[7, 8]);
        }
        max_seq_batch.raw_len = 2;
        max_seq_batch.batch_seq = u64::MAX;
        let max_arr = [max_seq_batch];
        let max_src = BatchSliceSource::from_batches(&max_arr);
        let (kept_max, _) = PipelineGraph::new()
            .with_sink(Sink::Limit(1))
            .execute(&max_src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert_eq!(kept_max.iter().map(VectorBatch::len).sum::<usize>(), 1);
        assert_eq!(
            kept_max[0].columns[0].slice_row_scalar(0),
            ScalarValue::Int64(7)
        );

        let (zero_out, zero_prof) = PipelineGraph::new()
            .with_sink(Sink::Limit(0))
            .execute(&src, &InlineExecutor, &NeverCancel, &NoopClock)
            .unwrap();
        assert!(zero_out.is_empty());
        assert_eq!(zero_prof.ops[0].batches, 0);

        let spill_io = Arc::new(crate::host::MemSpillIo::new(16 * 1024 * 1024));
        let pool = Arc::new(BudgetPool::new(512 * 1024, Some(spill_io)));
        let acct: Arc<dyn BudgetAccount> = Arc::clone(&pool) as Arc<dyn BudgetAccount>;
        let mut spool = BatchSpool::new(
            vec![LogicalType::Utf8],
            pool.register_reservation(64 * 1024),
        );
        let spilled = AtomicU64::new(0);
        let big = vec![b'x'; 4096];
        for _ in 0..5 {
            let mut bufs = crate::model::columnar::BufferBackingList::Empty;
            let mut views = Vec::with_capacity(32);
            let mut payload = Vec::with_capacity(32 * big.len());
            for _ in 0..32 {
                payload.extend_from_slice(&big);
            }
            let bk =
                crate::model::columnar::BufferBacking::from_vec_with_budget(payload, Some(&acct))
                    .expect("tracked buffer fits after spool flushes");
            let bi = bufs.push(bk);
            for i in 0..32 {
                views.push(StringView::new_outline(&big, bi, (i * big.len()) as u32));
            }
            let b = OwnedBatch {
                columns: vec![crate::model::columnar::ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: bufs,
                    },
                )],
                sel: None,
                raw_len: 32,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            };
            spool.push(b, Some(&spilled)).unwrap();
        }
        assert!(spool.is_spilled() && spilled.load(Ordering::Relaxed) > 0);
        drop(spool);
        assert_eq!(pool.used(), 0);
    }
}
