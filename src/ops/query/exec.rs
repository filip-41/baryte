//! Vectorized execution driver mapping every physical [`crate::ir::PlanOp`] onto
//! [`crate::engine`] operators.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::engine::stdlib::{scalar_to_string, scalars_to_column};
use crate::engine::{
    BudgetPool, EngineError, OperatorProfile, OrdScalar, QueryProfile, aggregate_batches,
    apply_filter_arena, apply_project_arena, eval_expr_arena, eval_window, hash_join_batches,
    sort_batches, sort_merge_join_batches, topk_batches,
};
use crate::host::{CancelToken, Clock, Executor};
use crate::ir::{
    AggOp, AggregateSpec, ExprArena, ExprId, ExprNode, PlanArena, PlanId, PlanOp, SetOpKind,
};
use crate::model::columnar::{LogicalType, OwnedBatch, ScalarValue};

use super::{QueryEngine, QueryError, QueryPlan, QueryResult, make_batch, rows_to_batch};

const MAX_RECURSIVE_ITERS: usize = 10_000;

type EvalOut = (Vec<String>, Vec<LogicalType>, Vec<OwnedBatch>);

struct ExecState<'a> {
    engine: &'a QueryEngine,
    plan_ref: &'a QueryPlan,
    exec: &'a dyn Executor,
    cancel: &'a dyn CancelToken,
    clock: &'a dyn Clock,
    budget: BudgetPool,
    delim_tables: BTreeMap<u32, (Vec<LogicalType>, Vec<OwnedBatch>)>,
    cte_tables: BTreeMap<String, (Vec<LogicalType>, Vec<OwnedBatch>)>,
    profile_ops: Vec<OperatorProfile>,
}

pub(super) fn execute_plan(
    engine: &QueryEngine,
    plan: &QueryPlan,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    clock: &dyn Clock,
) -> Result<QueryResult, QueryError> {
    let t0 = clock.now_ns();
    let mut run_plan = plan.optimized.plan.clone();
    substitute_params(run_plan.exprs_mut(), &engine.params)?;
    let budget = engine
        .options
        .engine
        .budget_pool
        .as_deref()
        .cloned()
        .unwrap_or_else(|| {
            BudgetPool::new(
                engine.options.engine.memory_limit,
                engine.options.engine.spill_io.clone(),
            )
        });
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
    };
    let root = run_plan
        .root()
        .ok_or(QueryError::Engine(EngineError::InvalidPlan("empty plan")))?;
    let (names, schema, batches) = state.eval_node(&run_plan, root)?;
    let profile = QueryProfile {
        ops: state.profile_ops,
        total_ns: clock.now_ns().saturating_sub(t0),
    };
    Ok(QueryResult {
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
        batches,
        profile,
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
            let val =
                params
                    .get(&name)
                    .cloned()
                    .ok_or(QueryError::Engine(EngineError::InvalidPlan(
                        "missing query parameter binding",
                    )))?;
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

impl ExecState<'_> {
    fn record_op(&mut self, name: &'static str, rows_in: u64, out: &[OwnedBatch], t0: u64) {
        self.profile_ops.push(OperatorProfile {
            name,
            rows_in,
            rows_out: count_rows(out),
            batches: out.len() as u64,
            time_ns: self.clock.now_ns().saturating_sub(t0),
            peak_mem_bytes: self.budget.peak(),
            spilled_bytes: 0,
        });
    }

    fn eval_node(&mut self, plan: &PlanArena, id: PlanId) -> Result<EvalOut, QueryError> {
        if self.cancel.is_cancelled() {
            return Err(QueryError::Engine(EngineError::Cancelled));
        }
        let node = plan
            .node(id)
            .ok_or(QueryError::Engine(EngineError::InvalidPlan(
                "PlanId out of bounds",
            )))?;
        let (dialect, cmp_mode, t0) = (node.dialect, node.dialect.cmp_mode(), self.clock.now_ns());

        match &node.op {
            PlanOp::Scan {
                source,
                projection,
                pushed_predicates,
            } => {
                let src = self
                    .engine
                    .resolve_source(source)
                    .ok_or(QueryError::Engine(EngineError::InvalidPlan(
                        "scan source not registered",
                    )))?;
                let out = src.scan(
                    projection.as_deref(),
                    pushed_predicates,
                    self.exec,
                    self.cancel,
                )?;
                self.record_op("Scan", 0, &out, t0);
                Ok((node.output_names.clone(), node.output_schema.clone(), out))
            }
            PlanOp::Values { rows } => {
                let dummy = make_batch(Vec::new(), 1);
                let mut col_vals = vec![Vec::with_capacity(rows.len()); node.output_schema.len()];
                for r in rows {
                    if self.cancel.is_cancelled() {
                        return Err(QueryError::Engine(EngineError::Cancelled));
                    }
                    for (ci, &eid) in r.iter().enumerate() {
                        col_vals[ci].push(
                            eval_expr_arena(&dummy, plan.exprs(), eid, dialect)?
                                .slice_row_typed_scalar(0),
                        );
                    }
                }
                let cols: Vec<_> = col_vals
                    .iter()
                    .enumerate()
                    .map(|(ci, vals)| {
                        scalars_to_column(
                            node.output_schema
                                .get(ci)
                                .cloned()
                                .unwrap_or(LogicalType::Variant),
                            vals,
                        )
                    })
                    .collect::<Result<_, _>>()?;
                let out = if rows.is_empty() {
                    Vec::new()
                } else {
                    vec![make_batch(cols, rows.len())]
                };
                self.record_op("Values", 0, &out, t0);
                Ok((node.output_names.clone(), node.output_schema.clone(), out))
            }
            PlanOp::Filter { input, predicate } => {
                let (names, schema, batches) = self.eval_node(plan, *input)?;
                let (rin, mut out, mut scratch) = (
                    count_rows(&batches),
                    Vec::with_capacity(batches.len()),
                    Vec::new(),
                );
                for mut b in batches {
                    if self.cancel.is_cancelled() {
                        return Err(QueryError::Engine(EngineError::Cancelled));
                    }
                    apply_filter_arena(&mut b, plan.exprs(), *predicate, dialect, &mut scratch)?;
                    if !b.is_empty() {
                        if b.sel.is_some() {
                            b.compact();
                        }
                        out.push(b);
                    }
                }
                self.record_op("Filter", rin, &out, t0);
                Ok((names, schema, out))
            }
            PlanOp::Project { input, exprs } => {
                let (in_names, in_schema, batches) = self.eval_node(plan, *input)?;
                // Pass through dynamic columns/names from `SELECT * FROM ~lang[:mode]{...}` where
                // bind-time schema was the single placeholder `value`.
                if exprs.len() == 1
                    && matches!(
                        plan.exprs().node(exprs[0]),
                        Some(ExprNode::Col(crate::ir::ColId(0)))
                    )
                    && node.output_names.len() == 1
                    && node.output_names[0] == "value"
                    && matches!(plan.node(*input).map(|n| &n.op), Some(PlanOp::Embed { .. }))
                {
                    self.record_op("Project", count_rows(&batches), &batches, t0);
                    return Ok((in_names, in_schema, batches));
                }
                let (rin, mut out) = (count_rows(&batches), Vec::with_capacity(batches.len()));
                for b in &batches {
                    if self.cancel.is_cancelled() {
                        return Err(QueryError::Engine(EngineError::Cancelled));
                    }
                    let p = apply_project_arena(b, plan.exprs(), exprs, dialect)?;
                    if !p.is_empty() {
                        out.push(p);
                    }
                }
                self.record_op("Project", rin, &out, t0);
                Ok((
                    node.output_names.clone(),
                    infer_batch_schema(&out, &node.output_schema),
                    out,
                ))
            }
            PlanOp::Distinct { input, on_cols } => {
                let (names, schema, batches) = self.eval_node(plan, *input)?;
                let out = dedup_batches(&schema, &batches, on_cols, self.cancel)?;
                self.record_op("Distinct", count_rows(&batches), &out, t0);
                Ok((names, schema, out))
            }
            PlanOp::Coalesce { input, .. } | PlanOp::Sink { input, .. } => {
                self.eval_node(plan, *input)
            }
            PlanOp::HashAggregate { input, spec } => {
                let (_, in_schema, batches) = self.eval_node(plan, *input)?;
                let (out, _) = aggregate_batches(
                    &batches,
                    &in_schema,
                    spec,
                    &self.budget,
                    self.engine.options.engine.hash_seed,
                    self.exec,
                    self.cancel,
                )?;
                self.record_op("HashAggregate", count_rows(&batches), &out, t0);
                Ok((
                    node.output_names.clone(),
                    infer_batch_schema(&out, &node.output_schema),
                    out,
                ))
            }
            PlanOp::Window { input, spec } => {
                let (_, _, batches) = self.eval_node(plan, *input)?;
                let out = eval_window(&batches, spec, cmp_mode, self.exec, self.cancel)?;
                self.record_op("Window", count_rows(&batches), &out, t0);
                Ok((
                    node.output_names.clone(),
                    infer_batch_schema(&out, &node.output_schema),
                    out,
                ))
            }
            PlanOp::Sort { input, keys } => {
                let (names, schema, batches) = self.eval_node(plan, *input)?;
                let out = sort_batches(&batches, keys, cmp_mode, self.exec, self.cancel)?;
                self.record_op("Sort", count_rows(&batches), &out, t0);
                Ok((names, schema, out))
            }
            PlanOp::TopK { input, keys, limit } => {
                let (names, schema, batches) = self.eval_node(plan, *input)?;
                let out = topk_batches(&batches, keys, *limit, cmp_mode)?;
                self.record_op("TopK", count_rows(&batches), &out, t0);
                Ok((names, schema, out))
            }
            PlanOp::Limit {
                input,
                limit,
                offset,
            } => {
                let (names, schema, batches) = self.eval_node(plan, *input)?;
                let rin = count_rows(&batches);
                let out = slice_batches_limit(batches, *limit, *offset, self.cancel)?;
                self.record_op("Limit", rin, &out, t0);
                Ok((names, schema, out))
            }
            PlanOp::HashJoin { left, right, spec } => {
                let (_, l_schema, l_batches) = self.eval_node(plan, *left)?;
                let (_, r_schema, r_batches) = self.eval_node(plan, *right)?;
                let out = exec_hash_join_any_keys(
                    &l_batches,
                    &l_schema,
                    &r_batches,
                    &r_schema,
                    spec,
                    &self.budget,
                    self.engine.options.engine.hash_seed,
                    self.exec,
                    self.cancel,
                )?;
                self.record_op(
                    "HashJoin",
                    count_rows(&l_batches) + count_rows(&r_batches),
                    &out,
                    t0,
                );
                Ok((
                    node.output_names.clone(),
                    infer_batch_schema(&out, &node.output_schema),
                    out,
                ))
            }
            PlanOp::SortMergeJoin { left, right, spec } => {
                let (_, l_schema, l_batches) = self.eval_node(plan, *left)?;
                let (_, r_schema, r_batches) = self.eval_node(plan, *right)?;
                let out = sort_merge_join_batches(
                    &l_batches,
                    &l_schema,
                    &r_batches,
                    &r_schema,
                    spec,
                    self.cancel,
                )?;
                self.record_op(
                    "SortMergeJoin",
                    count_rows(&l_batches) + count_rows(&r_batches),
                    &out,
                    t0,
                );
                Ok((
                    node.output_names.clone(),
                    infer_batch_schema(&out, &node.output_schema),
                    out,
                ))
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
                let d_schema: Vec<_> = delim_cols
                    .iter()
                    .map(|&c| l_schema.get(c).cloned().unwrap_or(LogicalType::Variant))
                    .collect();
                let d_batches =
                    extract_distinct_cols(&l_batches, &l_schema, delim_cols, self.cancel)?;
                self.delim_tables.insert(*delim_id, (d_schema, d_batches));
                let r_res = self.eval_node(plan, *right);
                self.delim_tables.remove(delim_id);
                let (_, r_schema, r_batches) = r_res?;
                let mut out = exec_hash_join_any_keys(
                    &l_batches,
                    &l_schema,
                    &r_batches,
                    &r_schema,
                    spec,
                    &self.budget,
                    self.engine.options.engine.hash_seed,
                    self.exec,
                    self.cancel,
                )?;
                if !agg_null_defaults.is_empty() {
                    apply_null_defaults(&mut out, agg_null_defaults)?;
                }
                self.record_op("DelimJoin", count_rows(&l_batches), &out, t0);
                Ok((
                    node.output_names.clone(),
                    infer_batch_schema(&out, &node.output_schema),
                    out,
                ))
            }
            PlanOp::DelimGet { delim_id, .. } => {
                let (schema, batches) =
                    self.delim_tables
                        .get(delim_id)
                        .cloned()
                        .ok_or(QueryError::Engine(EngineError::InvalidPlan(
                            "DelimGet referenced unbound delim_id",
                        )))?;
                Ok((node.output_names.clone(), schema, batches))
            }
            PlanOp::SetOp {
                kind,
                left,
                right,
                all,
            } => {
                let (names, l_schema, l_batches) = self.eval_node(plan, *left)?;
                let (_, _, r_batches) = self.eval_node(plan, *right)?;
                let unified_schema = if node.output_schema.len() == l_schema.len() {
                    &node.output_schema
                } else {
                    &l_schema
                };
                let out = exec_set_op(
                    *kind,
                    *all,
                    unified_schema,
                    &l_batches,
                    &r_batches,
                    self.cancel,
                )?;
                self.record_op(
                    "SetOp",
                    count_rows(&l_batches) + count_rows(&r_batches),
                    &out,
                    t0,
                );
                Ok((names, unified_schema.clone(), out))
            }
            PlanOp::Unnest {
                input,
                col,
                with_ordinality,
                outer,
            } => {
                let (_, in_schema, batches) = self.eval_node(plan, *input)?;
                let out = exec_unnest(
                    &batches,
                    &in_schema,
                    &node.output_schema,
                    *col,
                    *with_ordinality,
                    *outer,
                    self.cancel,
                )?;
                self.record_op("Unnest", count_rows(&batches), &out, t0);
                Ok((node.output_names.clone(), node.output_schema.clone(), out))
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
                self.record_op("RecursiveCte", 0, &out, t0);
                Ok((names, rec_schema, out))
            }
            PlanOp::CteRef { name } => {
                let (schema, batches) = self
                    .cte_tables
                    .get(&name.to_ascii_lowercase())
                    .cloned()
                    .ok_or(QueryError::Engine(EngineError::InvalidPlan(
                        "unbound recursive CTE reference",
                    )))?;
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
                let (on, os, out) = exec_dynamic_pivot(
                    &batches,
                    &in_names,
                    &in_schema,
                    *on_col,
                    in_values,
                    group_by,
                    aggs,
                    &self.budget,
                    self.engine.options.engine.hash_seed,
                    self.exec,
                    self.cancel,
                )?;
                self.record_op("Pivot", count_rows(&batches), &out, t0);
                Ok((on, os, out))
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
                let (on, os, out) = exec_unpivot(
                    &batches,
                    &in_names,
                    &in_schema,
                    &node.output_schema,
                    value_cols,
                    value_col_names,
                    name_col,
                    value_col,
                    *include_nulls,
                    self.cancel,
                )?;
                self.record_op("Unpivot", count_rows(&batches), &out, t0);
                Ok((on, os, out))
            }
            PlanOp::Describe { input } => {
                let in_node =
                    plan.node(*input)
                        .ok_or(QueryError::Engine(EngineError::InvalidPlan(
                            "missing DESCRIBE input",
                        )))?;
                let rows: Vec<Vec<ScalarValue>> = in_node
                    .output_schema
                    .iter()
                    .enumerate()
                    .map(|(i, ty)| {
                        vec![
                            ScalarValue::Utf8(
                                in_node
                                    .output_names
                                    .get(i)
                                    .cloned()
                                    .unwrap_or_else(|| alloc::format!("col_{i}")),
                            ),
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
                Ok((
                    node.output_names.clone(),
                    node.output_schema.clone(),
                    exec_summarize(
                        &in_names,
                        &in_schema,
                        &batches,
                        &node.output_schema,
                        self.cancel,
                    )?,
                ))
            }
            PlanOp::Explain { input, analyze } => {
                let text = if *analyze {
                    let t_sub = self.clock.now_ns();
                    let _ = self.eval_node(plan, *input)?;
                    let prof = QueryProfile {
                        ops: self.profile_ops.clone(),
                        total_ns: self.clock.now_ns().saturating_sub(t_sub),
                    };
                    alloc::format!(
                        "== Optimized Physical Plan ==\n{}\n== Execution Profile ==\n{}",
                        crate::engine::opt::format_plan_tree(plan),
                        prof.format_explain_analyze()
                    )
                } else {
                    self.plan_ref.format_explain()
                };
                Ok((
                    node.output_names.clone(),
                    node.output_schema.clone(),
                    rows_to_batch(&node.output_schema, &[vec![ScalarValue::Utf8(text)]])?,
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
                let (names, batches) = {
                    #[cfg(feature = "lang-jq")]
                    let handled_jq = if base_lang == "jq" && !self.engine.embeds.is_custom("jq") {
                        Some(super::jq_wire::eval_jq_embed_batches(
                            body,
                            &in_names,
                            &in_batches,
                            Some(self.engine),
                            &self.engine.embeds,
                            Some(self.clock),
                            Some(self.cancel),
                        )?)
                    } else {
                        None
                    };
                    #[cfg(not(feature = "lang-jq"))]
                    let handled_jq: Option<(Vec<String>, Vec<OwnedBatch>)> = {
                        let _ = &in_names;
                        None
                    };

                    if let Some(res) = handled_jq {
                        res
                    } else {
                        let provider = self.engine.embeds.get(&base_lang).ok_or_else(|| {
                            QueryError::Embed(alloc::format!(
                                "no embed provider registered for '~{base_lang}{{...}}'"
                            ))
                        })?;
                        provider.eval_embed(&base_lang, body, &in_batches)?
                    }
                };
                let (out_names, out_batches) = apply_sql_embed_mode(mode, names, batches)?;
                Ok((
                    out_names,
                    infer_batch_schema(&out_batches, &[LogicalType::Variant]),
                    out_batches,
                ))
            }
            PlanOp::DependentJoin { .. } => Err(QueryError::Engine(EngineError::InvalidPlan(
                "DependentJoin must be decorrelated before execution",
            ))),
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
        let anchor_rows = batches_to_rows(&anchor_batches);
        let mut state_map: BTreeMap<Vec<OrdScalar>, Vec<ScalarValue>> = BTreeMap::new();
        let mut seen: BTreeSet<Vec<OrdScalar>> = BTreeSet::new();
        let mut all_rows: Vec<Vec<ScalarValue>> = Vec::new();
        let mut working: Vec<Vec<ScalarValue>> = Vec::new();

        let mut ingest = |rows: Vec<Vec<ScalarValue>>, work: &mut Vec<Vec<ScalarValue>>| {
            work.clear();
            for r in rows {
                if !using_key.is_empty() {
                    let k: Vec<OrdScalar> =
                        using_key.iter().map(|&c| OrdScalar(r[c].clone())).collect();
                    let changed = state_map
                        .get(&k)
                        .is_none_or(|prev| ord_row(prev) != ord_row(&r));
                    if changed {
                        state_map.insert(k, r.clone());
                        work.push(r);
                    }
                } else if union_all || seen.insert(ord_row(&r)) {
                    work.push(r.clone());
                    all_rows.push(r);
                }
            }
        };
        ingest(anchor_rows, &mut working);

        for _ in 0..MAX_RECURSIVE_ITERS {
            if self.cancel.is_cancelled() {
                return Err(QueryError::Engine(EngineError::Cancelled));
            }
            if working.is_empty() {
                break;
            }
            let wb = rows_to_batch(schema, &working)?;
            self.cte_tables
                .insert(key_name.clone(), (schema.to_vec(), wb));
            let res = self.eval_node(plan, step);
            self.cte_tables.remove(&key_name);
            ingest(batches_to_rows(&res?.2), &mut working);
        }
        if !working.is_empty() {
            return Err(QueryError::Engine(EngineError::InvalidPlan(
                "recursive CTE exceeded maximum iterations",
            )));
        }
        let final_rows = if using_key.is_empty() {
            all_rows
        } else {
            state_map.into_values().collect()
        };
        Ok(rows_to_batch(schema, &final_rows)?)
    }
}

#[inline]
fn ord_row(r: &[ScalarValue]) -> Vec<OrdScalar> {
    r.iter().cloned().map(OrdScalar).collect()
}

pub(super) fn batches_to_rows(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut out = Vec::new();
    for b in batches {
        for r in 0..b.len() {
            let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
            out.push(
                b.columns
                    .iter()
                    .map(|c| c.slice_row_typed_scalar(phys))
                    .collect(),
            );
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
        None => Ok((names, batches)),
        Some(EmbedMode::Text) => {
            let mut store = crate::engine::vm::VmStore::new(b"");
            let text = super::jq_wire::format_rows_as_text(&batches_to_rows(&batches), &mut store);
            let col = scalars_to_column(LogicalType::Utf8, &[ScalarValue::Utf8(text)])?;
            Ok((vec![String::from("text")], vec![make_batch(vec![col], 1)]))
        }
        Some(EmbedMode::Scalar) if names.len() > 1 => {
            let vals: Vec<ScalarValue> = batches_to_rows(&batches)
                .into_iter()
                .map(|row| {
                    ScalarValue::Struct(
                        row.into_iter()
                            .enumerate()
                            .map(|(i, v)| {
                                (
                                    names
                                        .get(i)
                                        .cloned()
                                        .unwrap_or_else(|| alloc::format!("col_{i}"))
                                        .into_boxed_str(),
                                    v,
                                )
                            })
                            .collect(),
                    )
                })
                .collect();
            let out = if vals.is_empty() {
                Vec::new()
            } else {
                vec![make_batch(
                    vec![scalars_to_column(LogicalType::Variant, &vals)?],
                    vals.len(),
                )]
            };
            Ok((vec![String::from("value")], out))
        }
        Some(EmbedMode::Table) if names.len() == 1 => {
            let mut store = crate::engine::vm::VmStore::new(b"");
            let items: Vec<ScalarValue> = batches_to_rows(&batches)
                .into_iter()
                .filter_map(|mut r| r.pop())
                .map(|v| {
                    let h = store.from_scalar(&v);
                    crate::engine::vm::handle_to_scalar(h, &store)
                })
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
        Some(EmbedMode::Scalar | EmbedMode::Table) => Ok((names, batches)),
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_hash_join_any_keys(
    l_batches: &[OwnedBatch],
    l_schema: &[LogicalType],
    r_batches: &[OwnedBatch],
    r_schema: &[LogicalType],
    spec: &crate::ir::JoinSpec,
    budget: &BudgetPool,
    seed: u64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if !spec.left_keys.is_empty() {
        return Ok(hash_join_batches(
            l_batches, l_schema, r_batches, r_schema, spec, budget, seed, exec, cancel,
        )?
        .0);
    }
    // Cross / theta join with empty equi-keys: attach a synthetic constant `0i64` join key to both
    // sides, run the full vectorized hash join (supporting all 8 JoinKinds + 3VL Mark + Single +
    // residual), and strip the synthetic key columns from the output.
    let (l_len, r_len) = (l_schema.len(), r_schema.len());
    let append_zero = |batches: &[OwnedBatch]| -> Vec<OwnedBatch> {
        batches
            .iter()
            .map(|b| {
                let mut nb = b.clone();
                nb.columns.push(crate::model::columnar::ColumnVector::new(
                    LogicalType::Int64,
                    crate::model::columnar::ColumnData::Constant {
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
    spec2.left_keys = vec![l_len];
    spec2.right_keys = vec![r_len];
    spec2.null_eq = vec![false];
    if let Some((ref mut ra, ref mut rid)) = spec2.residual {
        *rid = ra.rewrite_expr(*rid, &mut |a, _, n| match n {
            ExprNode::Col(crate::ir::ColId(c)) if (c as usize) >= l_len => {
                Some(a.col(crate::ir::ColId(c + 1)))
            }
            _ => None,
        });
    }
    let (mut out, _) =
        hash_join_batches(&lb2, &ls2, &rb2, &rs2, &spec2, budget, seed, exec, cancel)?;
    for b in &mut out {
        match spec.kind {
            crate::ir::JoinKind::Semi | crate::ir::JoinKind::Anti => {
                b.columns.remove(l_len);
            }
            crate::ir::JoinKind::Mark => {
                b.columns.remove(l_len);
            }
            _ => {
                b.columns.remove(l_len + 1 + r_len);
                b.columns.remove(l_len);
            }
        }
    }
    Ok(out)
}

fn slice_batches_limit(
    batches: Vec<OwnedBatch>,
    limit: Option<usize>,
    offset: usize,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let mut rem_off = offset;
    let mut rem_lim = limit;
    let mut out = Vec::new();
    for mut b in batches {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        if rem_lim == Some(0) {
            break;
        }
        let blen = b.len();
        if blen == 0 {
            continue;
        }
        if rem_off >= blen {
            rem_off -= blen;
            continue;
        }
        let start = rem_off;
        rem_off = 0;
        let avail = blen - start;
        let take = rem_lim.map_or(avail, |rem| rem.min(avail));
        if take == 0 {
            break;
        }
        if start == 0 && take == blen {
            out.push(b);
        } else {
            let sel: Vec<u32> = match &b.sel {
                Some(existing) => existing[start..start + take].to_vec(),
                None => (start as u32..(start + take) as u32).collect(),
            };
            b.apply_selection(sel);
            b.compact();
            out.push(b);
        }
        if let Some(ref mut rem) = rem_lim {
            *rem -= take;
        }
    }
    Ok(out)
}

fn dedup_batches(
    schema: &[LogicalType],
    batches: &[OwnedBatch],
    on_cols: &[usize],
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let (mut seen, mut kept) = (BTreeSet::new(), Vec::new());
    for (idx, row) in batches_to_rows(batches).into_iter().enumerate() {
        if (idx & 1023) == 0 && cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let key = if on_cols.is_empty() {
            ord_row(&row)
        } else {
            on_cols.iter().map(|&c| OrdScalar(row[c].clone())).collect()
        };
        if seen.insert(key) {
            kept.push(row);
        }
    }
    rows_to_batch(schema, &kept)
}

fn extract_distinct_cols(
    batches: &[OwnedBatch],
    schema: &[LogicalType],
    cols: &[usize],
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let sub_schema: Vec<_> = cols
        .iter()
        .map(|&c| schema.get(c).cloned().unwrap_or(LogicalType::Variant))
        .collect();
    let (mut seen, mut kept) = (BTreeSet::new(), Vec::new());
    for b in batches {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        for r in 0..b.len() {
            let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
            let row: Vec<_> = cols
                .iter()
                .map(|&c| b.columns[c].slice_row_typed_scalar(phys))
                .collect();
            if seen.insert(ord_row(&row)) {
                kept.push(row);
            }
        }
    }
    rows_to_batch(&sub_schema, &kept)
}

fn apply_null_defaults(
    batches: &mut [OwnedBatch],
    defaults: &[(usize, ScalarValue)],
) -> Result<(), EngineError> {
    for b in batches {
        let len = b.len();
        for &(ci, ref def_val) in defaults {
            let Some(col) = b.columns.get(ci) else {
                continue;
            };
            let (mut vals, mut any) = (Vec::with_capacity(len), false);
            for r in 0..len {
                let s = col.slice_row_typed_scalar(r);
                if s.is_null_or_absent() {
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

fn exec_set_op(
    kind: SetOpKind,
    all: bool,
    schema: &[LogicalType],
    left: &[OwnedBatch],
    right: &[OwnedBatch],
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    let (l_rows, r_rows) = (batches_to_rows(left), batches_to_rows(right));
    let out = if kind == SetOpKind::Union {
        if all {
            let mut c = l_rows;
            c.extend(r_rows);
            c
        } else {
            let (mut seen, mut res) = (BTreeSet::new(), Vec::new());
            for (idx, r) in l_rows.into_iter().chain(r_rows).enumerate() {
                if (idx & 1023) == 0 && cancel.is_cancelled() {
                    return Err(EngineError::Cancelled);
                }
                if seen.insert(ord_row(&r)) {
                    res.push(r);
                }
            }
            res
        }
    } else {
        let mut r_counts: BTreeMap<Vec<OrdScalar>, usize> = BTreeMap::new();
        for (idx, r) in r_rows.into_iter().enumerate() {
            if (idx & 1023) == 0 && cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            *r_counts.entry(ord_row(&r)).or_insert(0) += 1;
        }
        let (mut seen, mut res) = (BTreeSet::new(), Vec::new());
        for (idx, r) in l_rows.into_iter().enumerate() {
            if (idx & 1023) == 0 && cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            let k = ord_row(&r);
            let in_right = if let Some(cnt) = r_counts.get_mut(&k)
                && *cnt > 0
            {
                if all {
                    *cnt -= 1;
                }
                true
            } else {
                false
            };
            let take = if kind == SetOpKind::Intersect {
                in_right
            } else {
                !in_right
            };
            if take && (all || seen.insert(k)) {
                res.push(r);
            }
        }
        res
    };
    rows_to_batch(schema, &out)
}

fn exec_unnest(
    batches: &[OwnedBatch],
    in_schema: &[LogicalType],
    out_schema: &[LogicalType],
    col: usize,
    with_ordinality: bool,
    outer: bool,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let standalone = out_schema.len() == 1 + usize::from(with_ordinality) && in_schema.len() == 1;
    let mut out = Vec::new();
    for (ridx, row) in batches_to_rows(batches).into_iter().enumerate() {
        if (ridx & 1023) == 0 && cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let items = match row.get(col) {
            Some(ScalarValue::List(xs)) => xs.clone(),
            _ => Vec::new(),
        };
        if items.is_empty() && outer {
            let mut r = if standalone {
                vec![ScalarValue::Null]
            } else {
                let mut c = row;
                c.push(ScalarValue::Null);
                c
            };
            if with_ordinality {
                r.push(ScalarValue::Null);
            }
            out.push(r);
            continue;
        }
        for (idx, item) in items.into_iter().enumerate() {
            let mut r = if standalone {
                vec![item]
            } else {
                let mut c = row.clone();
                c.push(item);
                c
            };
            if with_ordinality {
                r.push(ScalarValue::Int64((idx + 1) as i64));
            }
            out.push(r);
        }
    }
    rows_to_batch(out_schema, &out)
}

#[allow(clippy::too_many_arguments)]
fn exec_dynamic_pivot(
    batches: &[OwnedBatch],
    in_names: &[String],
    in_schema: &[LogicalType],
    on_col: usize,
    in_values: &[ScalarValue],
    group_by: &[usize],
    aggs: &[(AggOp, String)],
    budget: &BudgetPool,
    seed: u64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<EvalOut, EngineError> {
    let pivot_vals: Vec<ScalarValue> = if in_values.is_empty() {
        let mut set = BTreeSet::new();
        for r in batches_to_rows(batches) {
            if let Some(v) = r.get(on_col)
                && !v.is_null_or_absent()
            {
                set.insert(OrdScalar(v.clone()));
            }
        }
        set.into_iter().map(|o| o.0).collect()
    } else {
        in_values.to_vec()
    };
    let mut stage1_gb = group_by.to_vec();
    stage1_gb.push(on_col);
    let spec = AggregateSpec::new(stage1_gb, aggs.iter().map(|(op, _)| *op).collect());
    let (agg_batches, _) =
        aggregate_batches(batches, in_schema, &spec, budget, seed, exec, cancel)?;
    let g_len = group_by.len();
    let mut out_names: Vec<_> = group_by
        .iter()
        .map(|&g| {
            in_names
                .get(g)
                .cloned()
                .unwrap_or_else(|| alloc::format!("col_{g}"))
        })
        .collect();
    let mut out_schema: Vec<_> = group_by
        .iter()
        .map(|&g| in_schema.get(g).cloned().unwrap_or(LogicalType::Variant))
        .collect();
    let agg_out = crate::engine::aggregate_output_schema(in_schema, &spec)?;
    for pv in &pivot_vals {
        for (ai, (_, alias)) in aggs.iter().enumerate() {
            out_names.push(if aggs.len() == 1 {
                scalar_to_string(pv)
            } else {
                alloc::format!("{}_{alias}", scalar_to_string(pv))
            });
            out_schema.push(
                agg_out
                    .get(g_len + 1 + ai)
                    .cloned()
                    .unwrap_or(LogicalType::Float64),
            );
        }
    }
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
    for r in batches_to_rows(&agg_batches) {
        let entry = grouped.entry(ord_row(&r[..g_len])).or_insert_with(|| {
            let mut row = Vec::with_capacity(out_schema.len());
            row.extend_from_slice(&r[..g_len]);
            for _ in 0..pivot_vals.len() {
                row.extend(agg_defaults.iter().cloned());
            }
            row
        });
        let on_v = OrdScalar(r[g_len].clone());
        if let Some(pidx) = pivot_vals
            .iter()
            .position(|pv| OrdScalar(pv.clone()) == on_v)
        {
            for ai in 0..aggs.len() {
                entry[g_len + pidx * aggs.len() + ai] = r[g_len + 1 + ai].clone();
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
    batches: &[OwnedBatch],
    in_names: &[String],
    in_schema: &[LogicalType],
    node_output_schema: &[LogicalType],
    value_cols: &[usize],
    value_col_names: &[String],
    name_col: &str,
    value_col: &str,
    include_nulls: bool,
    cancel: &dyn CancelToken,
) -> Result<EvalOut, EngineError> {
    let keep: Vec<usize> = (0..in_schema.len())
        .filter(|i| !value_cols.contains(i))
        .collect();
    let mut out_names: Vec<_> = keep
        .iter()
        .map(|&i| {
            in_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| alloc::format!("col_{i}"))
        })
        .collect();
    out_names.extend([String::from(name_col), String::from(value_col)]);
    let mut out_schema: Vec<_> = keep.iter().map(|&i| in_schema[i].clone()).collect();
    out_schema.push(LogicalType::Utf8);
    out_schema.push(
        node_output_schema
            .last()
            .cloned()
            .or_else(|| value_cols.first().and_then(|&c| in_schema.get(c)).cloned())
            .unwrap_or(LogicalType::Variant),
    );
    let mut out_rows = Vec::new();
    for (ridx, r) in batches_to_rows(batches).into_iter().enumerate() {
        if (ridx & 1023) == 0 && cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        for (vi, &vc) in value_cols.iter().enumerate() {
            if !include_nulls && r[vc].is_null_or_absent() {
                continue;
            }
            let mut nr: Vec<_> = keep.iter().map(|&k| r[k].clone()).collect();
            nr.extend([
                ScalarValue::Utf8(value_col_names[vi].clone()),
                r[vc].clone(),
            ]);
            out_rows.push(nr);
        }
    }
    Ok((
        out_names,
        out_schema.clone(),
        rows_to_batch(&out_schema, &out_rows)?,
    ))
}

fn exec_summarize(
    in_names: &[String],
    in_schema: &[LogicalType],
    batches: &[OwnedBatch],
    out_schema: &[LogicalType],
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let rows = batches_to_rows(batches);
    let total = rows.len();
    let mut out = Vec::with_capacity(in_schema.len());
    for (ci, ty) in in_schema.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let cname = in_names
            .get(ci)
            .cloned()
            .unwrap_or_else(|| alloc::format!("col_{ci}"));
        let (mut distinct, mut min_v, mut max_v, mut sum_f, mut num_cnt, mut non_null) = (
            BTreeSet::new(),
            None::<OrdScalar>,
            None::<OrdScalar>,
            0.0f64,
            0u64,
            0usize,
        );
        for r in &rows {
            let v = &r[ci];
            if v.is_null_or_absent() {
                continue;
            }
            non_null += 1;
            let ov = OrdScalar(v.clone());
            distinct.insert(ov.clone());
            min_v = Some(match min_v {
                None => ov.clone(),
                Some(c) => c.min(ov.clone()),
            });
            max_v = Some(match max_v {
                None => ov,
                Some(c) => c.max(ov),
            });
            let num = match *v {
                ScalarValue::Int32(x) => Some(f64::from(x)),
                ScalarValue::Int64(x) => Some(x as f64),
                ScalarValue::UInt64(x) => Some(x as f64),
                ScalarValue::Float64(x) => Some(x),
                ScalarValue::Decimal128 { value, scale, .. } => {
                    Some(value as f64 / libm::pow(10.0, f64::from(scale)))
                }
                _ => None,
            };
            if let Some(f) = num {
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
        out.push(vec![
            ScalarValue::Utf8(cname),
            ScalarValue::Utf8(format_logical_type(ty)),
            min_v.map_or(ScalarValue::Null, |m| {
                ScalarValue::Utf8(scalar_to_string(&m.0))
            }),
            max_v.map_or(ScalarValue::Null, |m| {
                ScalarValue::Utf8(scalar_to_string(&m.0))
            }),
            ScalarValue::Int64(distinct.len() as i64),
            avg,
            ScalarValue::Int64(total as i64),
            ScalarValue::Float64(null_pct),
        ]);
    }
    rows_to_batch(out_schema, &out)
}

fn format_logical_type(ty: &LogicalType) -> String {
    match ty {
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
        LogicalType::Dict { value_type, .. } => format_logical_type(value_type),
    }
}
