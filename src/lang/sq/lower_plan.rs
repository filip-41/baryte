//! Relational lowering of eligible `sq` `for` / `group` / `over (...)` queries directly onto
//! `PlanArena` (`EvalDialect::Sq`) and `ExprArena` for vectorized execution with scan predicate
//! pushdown, `HashJoin`, `HashAggregate`, `Window`, and `TopK`.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::ir::{
    AggOp, AggregateSpec, BinaryOp, BuiltinId, ColId, EvalDialect, ExprArena, ExprId, ExprNode,
    FrameBound, FrameExclude, FrameKind, JoinKind, JoinSpec, NullTreatment, PlanArena, PlanId,
    PlanOp, ScanSourceId, SortKey, UnaryOp as IrUnaryOp, WindowFrame, WindowOp, WindowSpec,
};
use crate::model::columnar::{CmpOp, LogicalType, PredicateOp, ScalarValue, ScanPredicate};

use super::ast::*;
use super::lower_vm::collect_window_exprs;

/// Schema descriptor for a named or primary relational source passed into `sq` compilation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SqTableSchema {
    /// Ordered `(column_name, logical_type)` pairs.
    pub columns: Vec<(String, LogicalType)>,
}

impl SqTableSchema {
    /// Constructs a [`SqTableSchema`] from `(name, type)` pairs.
    #[must_use]
    pub fn from_pairs(iter: impl IntoIterator<Item = (impl Into<String>, LogicalType)>) -> Self {
        Self {
            columns: iter.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        }
    }
    fn col_index(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|(c, _)| c == name)
    }
    fn types(&self) -> Vec<LogicalType> {
        self.columns.iter().map(|(_, t)| t.clone()).collect()
    }
    fn names(&self) -> Vec<String> {
        self.columns.iter().map(|(n, _)| n.clone()).collect()
    }
}

/// Attempts to lower a checked `sq` program into a vectorized [`PlanArena`] (`EvalDialect::Sq`).
pub(crate) fn try_lower_to_plan(
    prog: &Program,
    schemas: &BTreeMap<String, SqTableSchema>,
) -> Option<PlanArena> {
    if prog
        .decls
        .iter()
        .any(|d| matches!(d, Decl::Def(_) | Decl::Let { .. }))
    {
        return None;
    }
    let ProgramBody::Expr(expr) = &prog.body else {
        return None;
    };
    let mut l = PlanLowerer {
        plan: PlanArena::new(),
        schemas,
    };
    let root = match &expr.kind {
        ExprKind::For(fb) => l.lower_for(fb)?,
        ExprKind::Group(gb) => l.lower_group_standalone(gb)?,
        _ => return None,
    };
    l.plan.set_root(root);
    Some(l.plan)
}

struct PlanLowerer<'a> {
    plan: PlanArena,
    schemas: &'a BTreeMap<String, SqTableSchema>,
}

#[derive(Clone)]
struct RelScope {
    bindings: Vec<(String, usize, SqTableSchema)>,
    total_cols: usize,
    direct_cols: BTreeMap<String, usize>,
    col_types: Vec<LogicalType>,
    col_names: Vec<String>,
}

impl RelScope {
    fn from_source(alias: String, sc: SqTableSchema) -> Self {
        let (total_cols, col_types, col_names) = (sc.columns.len(), sc.types(), sc.names());
        Self {
            bindings: vec![(alias, 0, sc)],
            total_cols,
            direct_cols: BTreeMap::new(),
            col_types,
            col_names,
        }
    }
    fn resolve_field(&self, alias: &str, field: &str) -> Option<usize> {
        self.bindings
            .iter()
            .rev()
            .find_map(|(a, off, sc)| (a == alias).then(|| sc.col_index(field).map(|c| off + c))?)
    }
    fn resolve_expr_col(&self, e: &Expr) -> Option<usize> {
        match &e.kind {
            ExprKind::Ident(n) => self.direct_cols.get(n).copied(),
            ExprKind::Field {
                base,
                name,
                optional: false,
            } => match &base.kind {
                ExprKind::Ident(a) => self.resolve_field(a, name),
                _ => None,
            },
            _ => None,
        }
    }
    fn add_right(&mut self, alias: String, sc: SqTableSchema) {
        let off = self.total_cols;
        self.total_cols += sc.columns.len();
        self.col_types.extend(sc.types());
        self.col_names.extend(sc.names());
        self.bindings.push((alias, off, sc));
    }
}

impl PlanLowerer<'_> {
    fn add(&mut self, op: PlanOp, sc: &RelScope) -> PlanId {
        self.plan.add_named_node(
            EvalDialect::Sq,
            op,
            sc.col_types.clone(),
            sc.col_names.clone(),
        )
    }

    fn scan_node(&mut self, source: ScanSourceId, sc: &RelScope) -> PlanId {
        let op = PlanOp::Scan {
            source,
            projection: None,
            pushed_predicates: Vec::new(),
        };
        self.add(op, sc)
    }

    fn as_col(&self, eid: ExprId) -> Option<usize> {
        match self.plan.exprs().node(eid) {
            Some(ExprNode::Col(ColId(c))) => Some(c as usize),
            _ => None,
        }
    }

    fn resolve_scan_source(&self, expr: &Expr) -> Option<(ScanSourceId, SqTableSchema)> {
        match &expr.kind {
            ExprKind::Ident(n) if n == "inputs" || n == "input" => {
                let sc = self
                    .schemas
                    .get("inputs")
                    .or_else(|| self.schemas.get("input"))?;
                Some((ScanSourceId::Input(0), sc.clone()))
            }
            ExprKind::Ident(n) => {
                Some((ScanSourceId::Named(n.clone()), self.schemas.get(n)?.clone()))
            }
            ExprKind::Field {
                base,
                name,
                optional: false,
            } => {
                let ExprKind::Ident(b) = &base.kind else {
                    return None;
                };
                if b == "sources" {
                    Some((
                        ScanSourceId::Named(name.clone()),
                        self.schemas.get(name)?.clone(),
                    ))
                } else if b == "input" {
                    let sc = self
                        .schemas
                        .get(name)
                        .or_else(|| self.schemas.get("input"))?;
                    Some((ScanSourceId::Input(0), sc.clone()))
                } else {
                    None
                }
            }
            ExprKind::ProjectAll(inner) => self.resolve_scan_source(inner),
            _ => None,
        }
    }

    fn lower_for(&mut self, fb: &ForBlock) -> Option<PlanId> {
        let PatternKind::Bind(ref alias) = fb.pat.kind else {
            return None;
        };
        let (src_id, src_sc) = self.resolve_scan_source(&fb.source)?;
        let mut scope = RelScope::from_source(alias.clone(), src_sc);
        let scan_id = self.scan_node(src_id, &scope);
        let (mut cur, mut pushed, mut seen_join) = (scan_id, Vec::new(), false);

        if let Some(hw) = &fb.header_where {
            let pred = lower_expr_into(self.plan.exprs_mut(), hw, &scope)?;
            pushed.push(pred);
            cur = self.add(
                PlanOp::Filter {
                    input: cur,
                    predicate: pred,
                },
                &scope,
            );
        }

        for cl in &fb.clauses {
            match cl {
                ForClause::Where { cond, .. } => {
                    let pred = lower_expr_into(self.plan.exprs_mut(), cond, &scope)?;
                    if !seen_join {
                        pushed.push(pred);
                    }
                    cur = self.add(
                        PlanOp::Filter {
                            input: cur,
                            predicate: pred,
                        },
                        &scope,
                    );
                }
                ForClause::Let { pat, value, .. } => {
                    let PatternKind::Bind(ref lname) = pat.kind else {
                        return None;
                    };
                    let eid = lower_expr_into(self.plan.exprs_mut(), value, &scope)?;
                    let mut exprs: Vec<ExprId> = (0..scope.total_cols)
                        .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
                        .collect();
                    exprs.push(eid);
                    scope.direct_cols.insert(lname.clone(), scope.total_cols);
                    scope.total_cols += 1;
                    scope.col_types.push(LogicalType::Variant);
                    scope.col_names.push(lname.clone());
                    cur = self.add(PlanOp::Project { input: cur, exprs }, &scope);
                }
                ForClause::Join {
                    kind,
                    pat,
                    source,
                    on,
                    ..
                } => {
                    seen_join = true;
                    let PatternKind::Bind(ref ralias) = pat.kind else {
                        return None;
                    };
                    let (rsrc, rsc) = self.resolve_scan_source(source)?;
                    let rscope = RelScope::from_source(ralias.clone(), rsc.clone());
                    let right = self.scan_node(rsrc, &rscope);
                    let mut combined = scope.clone();
                    combined.add_right(ralias.clone(), rsc.clone());
                    let (lk, rk, residual) = extract_equi_keys(on, &scope, ralias, &rsc);
                    if lk.is_empty() {
                        return None;
                    }
                    let jk = match kind {
                        SqJoinKind::Inner => JoinKind::Inner,
                        SqJoinKind::Left => JoinKind::Left,
                        SqJoinKind::Right => JoinKind::Right,
                        SqJoinKind::Full => JoinKind::Full,
                        SqJoinKind::Semi => JoinKind::Semi,
                        SqJoinKind::Anti => JoinKind::Anti,
                    };
                    let mut spec = JoinSpec::new(jk, lk, rk).with_dialect(EvalDialect::Sq);
                    if let Some(re) = residual {
                        let mut ra = ExprArena::new();
                        let rid = lower_expr_into(&mut ra, &re, &combined)?;
                        spec = spec.with_residual_arena(ra, rid);
                    }
                    if !matches!(kind, SqJoinKind::Semi | SqJoinKind::Anti) {
                        scope = combined;
                    }
                    cur = self.add(
                        PlanOp::HashJoin {
                            left: cur,
                            right,
                            spec,
                        },
                        &scope,
                    );
                }
            }
        }

        if !pushed.is_empty() {
            let mut preds = Vec::new();
            for eid in pushed {
                extract_arena_scan_preds(self.plan.exprs(), eid, &mut preds);
            }
            if !preds.is_empty()
                && let Some(node) = self.plan.node_mut(scan_id)
                && let PlanOp::Scan {
                    pushed_predicates, ..
                } = &mut node.op
            {
                *pushed_predicates = preds;
            }
        }

        match &fb.terminal {
            ForTerminal::Group(gb) => self.lower_group_over_input(gb, cur, &scope),
            ForTerminal::For(_) => None,
            ForTerminal::Yield(yexpr) => {
                let (cur, cur_sc, wmap) = self.extract_and_lower_windows(yexpr, cur, &scope)?;
                let cur = self.lower_order_limit_offset(
                    cur,
                    &cur_sc,
                    &fb.order_by,
                    fb.limit.as_ref(),
                    fb.offset.as_ref(),
                    |s, e| lower_expr_into(s.plan.exprs_mut(), e, &cur_sc),
                )?;
                self.lower_yield_project(yexpr, cur, |s, e| {
                    if let ExprKind::Window(_) = &e.kind
                        && let Some(&col) = wmap.get(&e.span.start)
                    {
                        return Some(s.plan.exprs_mut().col(ColId(col as u32)));
                    }
                    lower_expr_into(s.plan.exprs_mut(), e, &cur_sc)
                })
            }
        }
    }

    fn lower_group_standalone(&mut self, gb: &GroupBlock) -> Option<PlanId> {
        let (pat, src) = gb.source.as_ref()?;
        let PatternKind::Bind(ref alias) = pat.kind else {
            return None;
        };
        let (src_id, src_sc) = self.resolve_scan_source(src)?;
        let scope = RelScope::from_source(alias.clone(), src_sc);
        let scan = self.scan_node(src_id, &scope);
        self.lower_group_over_input(gb, scan, &scope)
    }

    fn lower_group_over_input(
        &mut self,
        gb: &GroupBlock,
        mut input: PlanId,
        scope: &RelScope,
    ) -> Option<PlanId> {
        let (keys, mode, sets): (&[GroupKey], u8, Option<&[Vec<usize>]>) = match &gb.by {
            GroupByMode::Plain(ks) => (ks, 0, None),
            GroupByMode::Rollup(ks) => (ks, 1, None),
            GroupByMode::Cube(ks) => (ks, 2, None),
            GroupByMode::GroupingSets { keys, sets } => (keys, 3, Some(sets)),
        };

        let mut pre_exprs: Vec<ExprId> = (0..scope.total_cols)
            .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
            .collect();
        let (mut pre_types, mut pre_names) = (scope.col_types.clone(), scope.col_names.clone());
        let (mut gcols, mut aliases) = (
            Vec::with_capacity(keys.len()),
            Vec::with_capacity(keys.len()),
        );

        for (idx, k) in keys.iter().enumerate() {
            let eid = lower_expr_into(self.plan.exprs_mut(), &k.expr, scope)?;
            let alias = k
                .alias
                .clone()
                .unwrap_or_else(|| alloc::format!("key_{idx}"));
            let ci = self.as_col(eid).unwrap_or_else(|| {
                let ci = pre_exprs.len();
                pre_exprs.push(eid);
                pre_types.push(LogicalType::Variant);
                pre_names.push(alias.clone());
                ci
            });
            gcols.push(ci);
            aliases.push(alias);
        }
        if pre_exprs.len() > scope.total_cols {
            input = self.plan.add_named_node(
                EvalDialect::Sq,
                PlanOp::Project {
                    input,
                    exprs: pre_exprs,
                },
                pre_types.clone(),
                pre_names,
            );
        }

        let mut agg = AggCollector {
            rows_name: &gb.into_name,
            pre_scope: scope,
            key_count: gcols.len(),
            aggs: Vec::new(),
            types: Vec::new(),
            names: Vec::new(),
            exprs: Vec::new(),
        };
        if let Some(hw) = &gb.header_where {
            agg.collect(hw)?;
        }
        for cl in &gb.clauses {
            match cl {
                ForClause::Where { cond, .. } => agg.collect(cond)?,
                ForClause::Let { value, .. } => agg.collect(value)?,
                ForClause::Join { .. } => return None,
            }
        }
        for k in &gb.order_by {
            agg.collect(&k.expr)?;
        }
        agg.collect(&gb.yield_expr)?;

        let mut out_types: Vec<LogicalType> = gcols
            .iter()
            .map(|&c| pre_types.get(c).cloned().unwrap_or(LogicalType::Variant))
            .collect();
        let mut out_names = aliases.clone();
        out_types.extend(agg.types);
        out_names.extend(agg.names);

        let spec = match mode {
            1 => AggregateSpec::rollup(gcols, agg.aggs),
            2 => AggregateSpec::cube(gcols, agg.aggs),
            3 => {
                let gs = sets
                    .unwrap()
                    .iter()
                    .map(|s| s.iter().map(|&i| gcols[i]).collect())
                    .collect();
                AggregateSpec::with_grouping_sets(gcols, agg.aggs, gs)
            }
            _ => AggregateSpec::new(gcols, agg.aggs),
        };
        let mut direct_cols: BTreeMap<String, usize> = aliases
            .into_iter()
            .enumerate()
            .map(|(i, a)| (a, i))
            .collect();
        direct_cols.extend(agg.exprs);
        let post = RelScope {
            bindings: Vec::new(),
            total_cols: out_types.len(),
            direct_cols,
            col_types: out_types,
            col_names: out_names,
        };

        let mut cur = self.add(PlanOp::HashAggregate { input, spec }, &post);
        let lower_post = |s: &mut Self, e: &Expr| -> Option<ExprId> {
            if let Some(sig) = recognize_group_agg_sig(e, &gb.into_name, scope)
                && let Some(&col) = post.direct_cols.get(&sig)
            {
                return Some(s.plan.exprs_mut().col(ColId(col as u32)));
            }
            lower_expr_into(s.plan.exprs_mut(), e, &post)
        };
        for cond in gb
            .header_where
            .iter()
            .chain(gb.clauses.iter().filter_map(|c| match c {
                ForClause::Where { cond, .. } => Some(cond),
                _ => None,
            }))
        {
            let predicate = lower_post(self, cond)?;
            cur = self.add(
                PlanOp::Filter {
                    input: cur,
                    predicate,
                },
                &post,
            );
        }
        cur = self.lower_order_limit_offset(
            cur,
            &post,
            &gb.order_by,
            gb.limit.as_ref(),
            gb.offset.as_ref(),
            lower_post,
        )?;
        self.lower_yield_project(&gb.yield_expr, cur, lower_post)
    }

    fn extract_and_lower_windows(
        &mut self,
        yexpr: &Expr,
        mut input: PlanId,
        scope: &RelScope,
    ) -> Option<(PlanId, RelScope, BTreeMap<usize, usize>)> {
        let mut wins = Vec::new();
        collect_window_exprs(yexpr, &mut wins);
        if wins.is_empty() {
            return Some((input, scope.clone(), BTreeMap::new()));
        }
        let (mut cur_sc, mut map) = (scope.clone(), BTreeMap::new());
        for (span_start, w) in wins {
            let part_cols: Vec<usize> = w
                .partition_by
                .iter()
                .map(|pe| {
                    let eid = lower_expr_into(self.plan.exprs_mut(), pe, &cur_sc)?;
                    self.as_col(eid)
                })
                .collect::<Option<_>>()?;
            let ord_keys: Vec<SortKey> = w
                .order_by
                .iter()
                .map(|ok| {
                    let eid = lower_expr_into(self.plan.exprs_mut(), &ok.expr, &cur_sc)?;
                    Some(SortKey {
                        col: self.as_col(eid)?,
                        descending: ok.desc,
                        nulls_first: ok.nulls_first.unwrap_or(false),
                    })
                })
                .collect::<Option<_>>()?;
            let nt = if w.ignore_nulls {
                NullTreatment::IgnoreNulls
            } else {
                NullTreatment::RespectNulls
            };
            let a0 = || w.args.first().and_then(|e| cur_sc.resolve_expr_col(e));
            let (wop, out_ty) = match w.func.as_str() {
                "row_number" => (WindowOp::RowNumber, LogicalType::Int64),
                "rank" => (WindowOp::Rank, LogicalType::Int64),
                "dense_rank" => (WindowOp::DenseRank, LogicalType::Int64),
                "percent_rank" => (WindowOp::PercentRank, LogicalType::Float64),
                "cume_dist" => (WindowOp::CumeDist, LogicalType::Float64),
                "count" if w.args.is_empty() => (WindowOp::CountStar, LogicalType::Int64),
                "count" => (WindowOp::Count(a0()?), LogicalType::Int64),
                "sum" => (WindowOp::Sum(a0()?), LogicalType::Float64),
                "avg" => (WindowOp::Avg(a0()?), LogicalType::Float64),
                "min" | "max" | "first_value" | "last_value" | "nth_value" | "lag" | "lead" => {
                    let c = a0()?;
                    let ty = cur_sc.col_types[c].clone();
                    let op = match w.func.as_str() {
                        "min" => WindowOp::Min(c),
                        "max" => WindowOp::Max(c),
                        "first_value" => WindowOp::FirstValue {
                            col: c,
                            null_treatment: nt,
                        },
                        "last_value" => WindowOp::LastValue {
                            col: c,
                            null_treatment: nt,
                        },
                        "nth_value" => {
                            let ExprKind::Lit(Literal::Int(v)) = w.args.get(1)?.kind else {
                                return None;
                            };
                            WindowOp::NthValue {
                                col: c,
                                n: usize::try_from(v).ok()?,
                                null_treatment: nt,
                            }
                        }
                        _ => {
                            let offset = match w.args.get(1).map(|e| &e.kind) {
                                None => 1usize,
                                Some(ExprKind::Lit(Literal::Int(v))) => usize::try_from(*v).ok()?,
                                _ => return None,
                            };
                            let default = w.args.get(2).and_then(expr_to_scalar_lit);
                            if w.func == "lag" {
                                WindowOp::Lag {
                                    col: c,
                                    offset,
                                    default,
                                    null_treatment: nt,
                                }
                            } else {
                                WindowOp::Lead {
                                    col: c,
                                    offset,
                                    default,
                                    null_treatment: nt,
                                }
                            }
                        }
                    };
                    (op, ty)
                }
                _ => return None,
            };
            let frame = w.frame.map_or_else(WindowFrame::default, conv_window_frame);
            let out_col = cur_sc.total_cols;
            cur_sc.total_cols += 1;
            cur_sc.col_types.push(out_ty);
            cur_sc.col_names.push(alloc::format!("win_{out_col}"));
            let spec = WindowSpec::new(part_cols, ord_keys, frame, vec![wop]);
            input = self.add(PlanOp::Window { input, spec }, &cur_sc);
            map.insert(span_start, out_col);
        }
        Some((input, cur_sc, map))
    }

    fn lower_order_limit_offset(
        &mut self,
        mut cur: PlanId,
        scope: &RelScope,
        order_by: &[OrderKey],
        limit: Option<&Expr>,
        offset: Option<&Expr>,
        mut lower_key: impl FnMut(&mut Self, &Expr) -> Option<ExprId>,
    ) -> Option<PlanId> {
        let nonneg = |e: Option<&Expr>| match e {
            None => Some(None),
            Some(Expr {
                kind: ExprKind::Lit(Literal::Int(v)),
                ..
            }) if *v >= 0 => Some(Some(*v as usize)),
            _ => None,
        };
        let (lim_n, off_n) = (nonneg(limit)?, nonneg(offset)?.unwrap_or(0));
        if !order_by.is_empty() {
            let mut keys = Vec::with_capacity(order_by.len());
            for ok in order_by {
                let eid = lower_key(self, &ok.expr)?;
                keys.push(SortKey {
                    col: self.as_col(eid)?,
                    descending: ok.desc,
                    nulls_first: ok.nulls_first.unwrap_or(false),
                });
            }
            if let Some(limit) = lim_n
                && off_n == 0
            {
                return Some(self.add(
                    PlanOp::TopK {
                        input: cur,
                        keys,
                        limit,
                    },
                    scope,
                ));
            }
            cur = self.add(PlanOp::Sort { input: cur, keys }, scope);
        }
        if lim_n.is_some() || off_n > 0 {
            cur = self.add(
                PlanOp::Limit {
                    input: cur,
                    limit: lim_n,
                    offset: off_n,
                },
                scope,
            );
        }
        Some(cur)
    }

    fn lower_yield_project(
        &mut self,
        yexpr: &Expr,
        input: PlanId,
        mut lower_val: impl FnMut(&mut Self, &Expr) -> Option<ExprId>,
    ) -> Option<PlanId> {
        let (exprs, names, types) = match &yexpr.kind {
            ExprKind::Object(items) => {
                let (mut es, mut ns, mut ts) = (
                    Vec::with_capacity(items.len()),
                    Vec::with_capacity(items.len()),
                    Vec::with_capacity(items.len()),
                );
                for it in items {
                    let ObjectItem::KeyVal { key, value } = it else {
                        return None;
                    };
                    es.push(lower_val(self, value)?);
                    ns.push(key.clone());
                    ts.push(LogicalType::Variant);
                }
                (es, ns, ts)
            }
            _ => (
                vec![lower_val(self, yexpr)?],
                vec![String::from("value")],
                vec![LogicalType::Variant],
            ),
        };
        Some(self.plan.add_named_node(
            EvalDialect::Sq,
            PlanOp::Project { input, exprs },
            types,
            names,
        ))
    }
}

fn conv_window_frame(f: SqWindowFrame) -> WindowFrame {
    let cb = |b| match b {
        SqFrameBound::UnboundedPreceding => FrameBound::UnboundedPreceding,
        SqFrameBound::Preceding(n) => FrameBound::Preceding(n),
        SqFrameBound::CurrentRow => FrameBound::CurrentRow,
        SqFrameBound::Following(n) => FrameBound::Following(n),
        SqFrameBound::UnboundedFollowing => FrameBound::UnboundedFollowing,
    };
    let kind = match f.unit {
        SqFrameUnit::Rows => FrameKind::Rows,
        SqFrameUnit::Range => FrameKind::Range,
        SqFrameUnit::Groups => FrameKind::Groups,
    };
    let ex = match f.exclude {
        SqFrameExclude::NoOthers => FrameExclude::NoOthers,
        SqFrameExclude::CurrentRow => FrameExclude::CurrentRow,
        SqFrameExclude::Group => FrameExclude::Group,
        SqFrameExclude::Ties => FrameExclude::Ties,
    };
    WindowFrame::new(kind, cb(f.start), cb(f.end)).with_exclude(ex)
}

fn extract_arena_scan_preds(arena: &ExprArena, id: ExprId, out: &mut Vec<ScanPredicate>) {
    match arena.node(id) {
        Some(ExprNode::Binary(BinaryOp::And, l, r)) => {
            extract_arena_scan_preds(arena, l, out);
            extract_arena_scan_preds(arena, r, out);
        }
        Some(ExprNode::Binary(op, l, r)) => {
            let (fwd, rev) = match op {
                BinaryOp::Eq => (CmpOp::Eq, CmpOp::Eq),
                BinaryOp::Ne => (CmpOp::Ne, CmpOp::Ne),
                BinaryOp::Lt => (CmpOp::Lt, CmpOp::Gt),
                BinaryOp::Le => (CmpOp::Le, CmpOp::Ge),
                BinaryOp::Gt => (CmpOp::Gt, CmpOp::Lt),
                BinaryOp::Ge => (CmpOp::Ge, CmpOp::Le),
                _ => return,
            };
            let pair = match (arena.node(l), arena.node(r)) {
                (Some(ExprNode::Col(ColId(c))), Some(ExprNode::Lit(li))) => Some((c, li, fwd)),
                (Some(ExprNode::Lit(li)), Some(ExprNode::Col(ColId(c)))) => Some((c, li, rev)),
                _ => None,
            };
            if let Some((c, li, cmp)) = pair
                && let Some(lit) = arena.lit(li)
                && !lit.is_null()
            {
                out.push(ScanPredicate {
                    col: c as usize,
                    op: PredicateOp::Cmp(cmp, lit.clone()),
                });
            }
        }
        _ => {}
    }
}

fn expr_to_scalar_lit(e: &Expr) -> Option<ScalarValue> {
    Some(match &e.kind {
        ExprKind::Lit(Literal::Null) => ScalarValue::Null,
        ExprKind::Lit(Literal::Absent) => ScalarValue::Absent,
        ExprKind::Lit(Literal::Bool(b)) => ScalarValue::Bool(*b),
        ExprKind::Lit(Literal::Int(v)) => ScalarValue::Int64(*v),
        ExprKind::Lit(Literal::Float(f)) => ScalarValue::Float64(*f),
        ExprKind::Lit(Literal::Str(s)) => ScalarValue::Utf8(s.clone()),
        _ => return None,
    })
}

fn lower_expr_into(arena: &mut ExprArena, expr: &Expr, scope: &RelScope) -> Option<ExprId> {
    if let Some(c) = scope.resolve_expr_col(expr) {
        return Some(arena.col(ColId(c as u32)));
    }
    match &expr.kind {
        ExprKind::Lit(_) => Some(arena.lit_expr(expr_to_scalar_lit(expr)?)),
        ExprKind::Unary { op, expr: inner } => {
            let a = lower_expr_into(arena, inner, scope)?;
            Some(arena.unary(
                match op {
                    UnaryOp::Neg => IrUnaryOp::Neg,
                    UnaryOp::Not => IrUnaryOp::Not,
                },
                a,
            ))
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let (l, r) = (
                lower_expr_into(arena, lhs, scope)?,
                lower_expr_into(arena, rhs, scope)?,
            );
            if *op == BinOp::Coalesce {
                return Some(arena.call(BuiltinId::Coalesce, &[l, r]));
            }
            let ir = match op {
                BinOp::Add => BinaryOp::Add,
                BinOp::Sub => BinaryOp::Sub,
                BinOp::Mul => BinaryOp::Mul,
                BinOp::Div => BinaryOp::Div,
                BinOp::Mod => BinaryOp::Mod,
                BinOp::Eq => BinaryOp::Eq,
                BinOp::Ne => BinaryOp::Ne,
                BinOp::Lt => BinaryOp::Lt,
                BinOp::Le => BinaryOp::Le,
                BinOp::Gt => BinaryOp::Gt,
                BinOp::Ge => BinaryOp::Ge,
                BinOp::And => BinaryOp::And,
                BinOp::Or => BinaryOp::Or,
                _ => return None,
            };
            Some(arena.binary(ir, l, r))
        }
        ExprKind::If { branches, else_br } => {
            let wt: Vec<_> = branches
                .iter()
                .map(|(c, b)| {
                    Some((
                        lower_expr_into(arena, c, scope)?,
                        lower_expr_into(arena, b, scope)?,
                    ))
                })
                .collect::<Option<_>>()?;
            let eb = match else_br {
                Some(e) => lower_expr_into(arena, e, scope)?,
                None => arena.lit_expr(ScalarValue::Absent),
            };
            Some(arena.case_expr(&wt, Some(eb)))
        }
        ExprKind::Call { callee, args } => {
            let ExprKind::Ident(fname) = &callee.kind else {
                return None;
            };
            if fname == "present" && args.len() == 1 {
                let a = lower_expr_into(arena, &args[0], scope)?;
                return Some(arena.unary(IrUnaryOp::IsNotNull, a));
            }
            let bid = BuiltinId::from_name(fname)?;
            let ids: Vec<_> = args
                .iter()
                .map(|a| lower_expr_into(arena, a, scope))
                .collect::<Option<_>>()?;
            Some(arena.call(bid, &ids))
        }
        _ => None,
    }
}

fn extract_equi_keys(
    on: &Expr,
    left_sc: &RelScope,
    right_alias: &str,
    right_sc: &SqTableSchema,
) -> (Vec<usize>, Vec<usize>, Option<Expr>) {
    let mut conjuncts = Vec::new();
    split_and(on, &mut conjuncts);
    let side = |e: &Expr| -> Option<(bool, usize)> {
        let ExprKind::Field {
            base,
            name,
            optional: false,
        } = &e.kind
        else {
            return None;
        };
        let ExprKind::Ident(a) = &base.kind else {
            return None;
        };
        if a == right_alias {
            right_sc.col_index(name).map(|c| (true, c))
        } else {
            left_sc.resolve_field(a, name).map(|c| (false, c))
        }
    };
    let (mut lkeys, mut rkeys, mut residuals) = (Vec::new(), Vec::new(), Vec::new());
    for c in conjuncts {
        if let ExprKind::Binary {
            op: BinOp::Eq,
            lhs,
            rhs,
        } = &c.kind
        {
            match (side(lhs), side(rhs)) {
                (Some((false, l)), Some((true, r))) | (Some((true, r)), Some((false, l))) => {
                    lkeys.push(l);
                    rkeys.push(r);
                    continue;
                }
                _ => {}
            }
        }
        residuals.push(c.clone());
    }
    let residual = residuals.into_iter().reduce(|acc, e| {
        let sp = Span::new(acc.span.start, e.span.end);
        Expr::new(
            ExprKind::Binary {
                op: BinOp::And,
                lhs: alloc::boxed::Box::new(acc),
                rhs: alloc::boxed::Box::new(e),
            },
            sp,
        )
    });
    (lkeys, rkeys, residual)
}

fn split_and<'e>(e: &'e Expr, out: &mut Vec<&'e Expr>) {
    if let ExprKind::Binary {
        op: BinOp::And,
        lhs,
        rhs,
    } = &e.kind
    {
        split_and(lhs, out);
        split_and(rhs, out);
    } else {
        out.push(e);
    }
}

fn recognize_group_agg_sig(e: &Expr, rows_name: &str, pre_scope: &RelScope) -> Option<String> {
    let ExprKind::Call { callee, args } = &e.kind else {
        return None;
    };
    let ExprKind::Ident(fname) = &callee.kind else {
        return None;
    };
    let (op, _) = parse_group_agg_op(fname, args, rows_name, pre_scope)?;
    Some(alloc::format!("__agg_{fname}_{op:?}"))
}

fn parse_group_agg_op(
    fname: &str,
    args: &[Expr],
    rows_name: &str,
    pre_scope: &RelScope,
) -> Option<(AggOp, LogicalType)> {
    let col_of = |arg: &Expr| -> Option<usize> {
        let ExprKind::Field {
            base,
            name,
            optional: false,
        } = &arg.kind
        else {
            return None;
        };
        let is_rows = match &base.kind {
            ExprKind::Ident(n) => n == rows_name,
            ExprKind::ProjectAll(inner) => {
                matches!(&inner.kind, ExprKind::Ident(n) if n == rows_name)
            }
            _ => false,
        };
        is_rows.then(|| {
            pre_scope
                .bindings
                .first()
                .and_then(|(_, off, sc)| sc.col_index(name).map(|c| off + c))
        })?
    };
    let num_lit = |e: &Expr| match e.kind {
        ExprKind::Lit(Literal::Float(f)) => Some(f),
        ExprKind::Lit(Literal::Int(v)) => Some(v as f64),
        _ => None,
    };
    match (fname, args.len()) {
        ("count", 1) if matches!(&args[0].kind, ExprKind::Ident(n) if n == rows_name) => {
            Some((AggOp::CountStar, LogicalType::Int64))
        }
        ("count", 1) => Some((AggOp::Count(col_of(&args[0])?), LogicalType::Int64)),
        ("sum", 1) => Some((AggOp::Sum(col_of(&args[0])?), LogicalType::Float64)),
        ("avg", 1) => Some((AggOp::Avg(col_of(&args[0])?), LogicalType::Float64)),
        ("min", 1) => {
            let c = col_of(&args[0])?;
            Some((AggOp::Min(c), pre_scope.col_types[c].clone()))
        }
        ("max", 1) => {
            let c = col_of(&args[0])?;
            Some((AggOp::Max(c), pre_scope.col_types[c].clone()))
        }
        ("count_distinct", 1) => {
            Some((AggOp::CountDistinct(col_of(&args[0])?), LogicalType::Int64))
        }
        ("approx_count_distinct", 1) => Some((
            AggOp::ApproxCountDistinct(col_of(&args[0])?),
            LogicalType::UInt64,
        )),
        ("approx_median", 1) => Some((
            AggOp::ApproxQuantile {
                col: col_of(&args[0])?,
                q: 0.5,
            },
            LogicalType::Float64,
        )),
        ("approx_quantile", 2) => Some((
            AggOp::ApproxQuantile {
                col: col_of(&args[0])?,
                q: num_lit(&args[1])?,
            },
            LogicalType::Float64,
        )),
        ("approx_quantile_rel", 3) => Some((
            AggOp::ApproxQuantileRel {
                col: col_of(&args[0])?,
                q: num_lit(&args[1])?,
                alpha: num_lit(&args[2])?,
            },
            LogicalType::Float64,
        )),
        _ => None,
    }
}

struct AggCollector<'a> {
    rows_name: &'a str,
    pre_scope: &'a RelScope,
    key_count: usize,
    aggs: Vec<AggOp>,
    types: Vec<LogicalType>,
    names: Vec<String>,
    exprs: Vec<(String, usize)>,
}

impl AggCollector<'_> {
    fn collect(&mut self, e: &Expr) -> Option<()> {
        match &e.kind {
            ExprKind::Ident(n) if n == self.rows_name => None,
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind
                    && let Some((op, ty)) =
                        parse_group_agg_op(fname, args, self.rows_name, self.pre_scope)
                {
                    let sig = alloc::format!("__agg_{fname}_{op:?}");
                    if !self.exprs.iter().any(|(s, _)| s == &sig) {
                        let out_col = self.key_count + self.aggs.len();
                        self.aggs.push(op);
                        self.types.push(ty);
                        self.names.push(sig.clone());
                        self.exprs.push((sig, out_col));
                    }
                    return Some(());
                }
                for a in args {
                    self.collect(a)?;
                }
                Some(())
            }
            ExprKind::Object(items) => {
                for it in items {
                    let ObjectItem::KeyVal { value, .. } = it else {
                        return None;
                    };
                    self.collect(value)?;
                }
                Some(())
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.collect(lhs)?;
                self.collect(rhs)
            }
            ExprKind::Unary { expr: inner, .. } => self.collect(inner),
            _ => Some(()),
        }
    }
}
