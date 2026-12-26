//! Relational lowering of eligible `sq` `for` / `group` / `over (...)` queries directly onto
//! `PlanArena` (`EvalDialect::Sq`) and `ExprArena` for vectorized execution with scan predicate
//! pushdown, `HashJoin`, `HashAggregate`, `Window`, and `TopK`.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::ir::{
    AggOp, AggregateSpec, BinaryOp, BuiltinId, ColId, EvalDialect, ExprArena, ExprId, ExprNode,
    JoinKind, JoinSpec, NullTreatment, PlanArena, PlanId, PlanOp, ScanSourceId, SortKey,
    UnaryOp as IrUnaryOp, WindowOp, WindowSpec,
};
use crate::model::columnar::{LogicalType, ScalarValue};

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

/// Lowers a checked `sq` program into a [`PlanArena`] (`Ok((plan, is_scalar_yield))`) or `Err(why)`.
pub(crate) fn try_lower_to_plan(
    prog: &Program,
    schemas: &BTreeMap<String, SqTableSchema>,
) -> Result<(PlanArena, bool), &'static str> {
    let ProgramBody::Expr(expr) = &prog.body else {
        return Err("non-query-mode");
    };
    if !matches!(expr.kind, ExprKind::For(_) | ExprKind::Group(_)) {
        return Err("document-root");
    }
    if schemas.is_empty() {
        return Err("no-tabular-schema");
    }
    let mut const_lets = BTreeMap::new();
    for d in &prog.decls {
        match d {
            Decl::Def(_) => return Err("closure-or-def"),
            Decl::Let { pat, value, .. } => {
                if const_lets.len() >= 64 {
                    return Err("non-const-let");
                }
                let PatternKind::Bind(ref name) = pat.kind else {
                    return Err("non-const-let");
                };
                let Some(folded) = fold_const_let(value, &const_lets, false) else {
                    return Err("non-const-let");
                };
                const_lets.insert(name.clone(), folded);
            }
            _ => {}
        }
    }
    let mut l = PlanLowerer {
        plan: PlanArena::new(),
        schemas,
        const_lets,
        is_scalar_yield: false,
        decline_reason: None,
    };
    let root = match &expr.kind {
        ExprKind::For(fb) => l.lower_for(fb),
        ExprKind::Group(gb) => l.lower_group_standalone(gb),
        _ => unreachable!(),
    }
    .ok_or_else(|| l.decline_reason.unwrap_or("non-columnar-expr"))?;
    l.plan.set_root(root);
    Ok((l.plan, l.is_scalar_yield))
}

fn fold_const_let(expr: &Expr, consts: &BTreeMap<String, Expr>, in_array: bool) -> Option<Expr> {
    match &expr.kind {
        ExprKind::Lit(
            Literal::Null
            | Literal::Bool(_)
            | Literal::Int(_)
            | Literal::Float(_)
            | Literal::Str(_),
        ) => Some(expr.clone()),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr: inner,
        } => {
            let f = fold_const_let(inner, consts, true)?;
            match f.kind {
                ExprKind::Lit(Literal::Int(v)) => v
                    .checked_neg()
                    .map(|n| Expr::new(ExprKind::Lit(Literal::Int(n)), expr.span)),
                ExprKind::Lit(Literal::Float(v)) => {
                    Some(Expr::new(ExprKind::Lit(Literal::Float(-v)), expr.span))
                }
                _ => None,
            }
        }
        ExprKind::PatternLit(PatternLit::Regex { typed_captures, .. })
            if !in_array && typed_captures.is_empty() =>
        {
            Some(expr.clone())
        }
        ExprKind::PatternLit(PatternLit::Glob(_)) if !in_array => Some(expr.clone()),
        ExprKind::Ident(n) => {
            let found = consts.get(n)?;
            if in_array && matches!(found.kind, ExprKind::Array(_) | ExprKind::PatternLit(_)) {
                return None;
            }
            Some(found.clone())
        }
        ExprKind::Array(items) if !in_array && items.len() <= 256 => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                let ArrayItem::Elem(e) = it else {
                    return None;
                };
                out.push(ArrayItem::Elem(fold_const_let(e, consts, true)?));
            }
            Some(Expr::new(ExprKind::Array(out), expr.span))
        }
        _ => None,
    }
}

struct PlanLowerer<'a> {
    plan: PlanArena,
    schemas: &'a BTreeMap<String, SqTableSchema>,
    const_lets: BTreeMap<String, Expr>,
    is_scalar_yield: bool,
    decline_reason: Option<&'static str>,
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
            limit: None,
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
                } else {
                    None
                }
            }
            ExprKind::ProjectAll(inner) => self.resolve_scan_source(inner),
            _ => None,
        }
    }

    fn decline(&mut self, reason: &'static str) -> Option<PlanId> {
        self.decline_reason.get_or_insert(reason);
        None
    }

    fn lower_for(&mut self, fb: &ForBlock) -> Option<PlanId> {
        let PatternKind::Bind(ref alias) = fb.pat.kind else {
            return self.decline("destructuring-pattern");
        };
        let Some((src_id, src_sc)) = self.resolve_scan_source(&fb.source) else {
            return self.decline("non-table-source");
        };
        let scope = RelScope::from_source(alias.clone(), src_sc);
        let cur = self.scan_node(src_id, &scope);
        self.lower_for_body(fb, cur, scope)
    }

    fn lower_for_body(
        &mut self,
        fb: &ForBlock,
        mut cur: PlanId,
        mut scope: RelScope,
    ) -> Option<PlanId> {
        if let Some(hw) = &fb.header_where {
            let pred = lower_expr_into(self.plan.exprs_mut(), hw, &scope, &self.const_lets, None)?;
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
                    let (ncur, nsc, wmap) = self.extract_and_lower_windows(cond, cur, &scope)?;
                    let pred = lower_expr_into(
                        self.plan.exprs_mut(),
                        cond,
                        &nsc,
                        &self.const_lets,
                        Some(&wmap),
                    )?;
                    cur = self.add(
                        PlanOp::Filter {
                            input: ncur,
                            predicate: pred,
                        },
                        &nsc,
                    );
                    scope = nsc;
                }
                ForClause::Let { pat, value, .. } => {
                    let PatternKind::Bind(ref lname) = pat.kind else {
                        return None;
                    };
                    let (ncur, mut nsc, wmap) =
                        self.extract_and_lower_windows(value, cur, &scope)?;
                    if let ExprKind::Window(_) = &value.kind
                        && let Some(&wcol) = wmap.get(&value.span.start)
                    {
                        nsc.direct_cols.insert(lname.clone(), wcol);
                        cur = ncur;
                        scope = nsc;
                    } else {
                        let eid = lower_expr_into(
                            self.plan.exprs_mut(),
                            value,
                            &nsc,
                            &self.const_lets,
                            Some(&wmap),
                        )?;
                        let mut exprs: Vec<ExprId> = (0..nsc.total_cols)
                            .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
                            .collect();
                        let ty = self
                            .plan
                            .exprs()
                            .infer_expr_type(eid, &nsc.col_types, EvalDialect::Sq)
                            .ty;
                        exprs.push(eid);
                        nsc.direct_cols.insert(lname.clone(), nsc.total_cols);
                        nsc.total_cols += 1;
                        nsc.col_types.push(ty);
                        nsc.col_names.push(lname.clone());
                        cur = self.add(PlanOp::Project { input: ncur, exprs }, &nsc);
                        scope = nsc;
                    }
                }
                ForClause::Join {
                    kind,
                    pat,
                    source,
                    on,
                    ..
                } => {
                    let PatternKind::Bind(ref ralias) = pat.kind else {
                        return self.decline("destructuring-pattern");
                    };
                    let Some((rsrc, rsc)) = self.resolve_scan_source(source) else {
                        return self.decline("non-table-source");
                    };
                    let rscope = RelScope::from_source(ralias.clone(), rsc.clone());
                    let right = self.scan_node(rsrc, &rscope);
                    let mut combined = scope.clone();
                    combined.add_right(ralias.clone(), rsc.clone());
                    let (lk, rk, residual) = extract_equi_keys(on, &scope, ralias, &rsc);
                    if lk.is_empty() {
                        return self.decline("non-equi-join");
                    }
                    let nkeys = lk.len();
                    let mut spec = JoinSpec::new(*kind, lk, rk)
                        .with_null_eq(vec![true; nkeys])
                        .with_dialect(EvalDialect::Sq);
                    if let Some(re) = residual {
                        let mut ra = ExprArena::new();
                        let rid = lower_expr_into(&mut ra, &re, &combined, &self.const_lets, None)?;
                        spec = spec.with_residual_arena(ra, rid);
                    }
                    if !matches!(kind, JoinKind::Semi | JoinKind::Anti) {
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

        match &fb.terminal {
            ForTerminal::Group(gb) => self.lower_group_over_input(gb, cur, &scope),
            ForTerminal::For(inner) => {
                cur = self.lower_order_limit_offset(
                    cur,
                    &scope,
                    &fb.order_by,
                    fb.limit.as_ref(),
                    fb.offset.as_ref(),
                    |s, e| lower_expr_into(s.plan.exprs_mut(), e, &scope, &s.const_lets, None),
                )?;
                let PatternKind::Bind(ref elem_alias) = inner.pat.kind else {
                    return self.decline("destructuring-pattern");
                };
                let src_inner = match &inner.source.kind {
                    ExprKind::ProjectAll(sub) => sub.as_ref(),
                    _ => &inner.source,
                };
                let Some(col_idx) = scope.resolve_expr_col(src_inner) else {
                    return self.decline("nested-for");
                };
                let elem_ty = match scope.col_types.get(col_idx) {
                    Some(LogicalType::List(t)) => (**t).clone(),
                    Some(LogicalType::Variant) => LogicalType::Variant,
                    _ => return self.decline("nested-for"),
                };
                let new_col = scope.total_cols;
                scope.direct_cols.insert(elem_alias.clone(), new_col);
                scope.total_cols += 1;
                scope.col_types.push(elem_ty);
                scope.col_names.push(elem_alias.clone());
                cur = self.add(
                    PlanOp::Unnest {
                        input: cur,
                        col: col_idx,
                        with_ordinality: false,
                        outer: false,
                    },
                    &scope,
                );
                self.lower_for_body(inner, cur, scope)
            }
            ForTerminal::Yield(yexpr) => {
                let (cur, cur_sc, wmap) = self.extract_and_lower_windows(yexpr, cur, &scope)?;
                let cur = self.lower_order_limit_offset(
                    cur,
                    &cur_sc,
                    &fb.order_by,
                    fb.limit.as_ref(),
                    fb.offset.as_ref(),
                    |s, e| {
                        lower_expr_into(s.plan.exprs_mut(), e, &cur_sc, &s.const_lets, Some(&wmap))
                    },
                )?;
                self.lower_yield_project(yexpr, cur, |s, e| {
                    lower_expr_into(s.plan.exprs_mut(), e, &cur_sc, &s.const_lets, Some(&wmap))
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
            let eid = lower_expr_into(
                self.plan.exprs_mut(),
                &k.expr,
                scope,
                &self.const_lets,
                None,
            )?;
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

        let nested_alias = gb.nested_item.as_ref().and_then(|e| match &e.kind {
            ExprKind::Ident(n) => Some(n.as_str()),
            _ => None,
        });
        let mut agg = AggCollector {
            rows_name: &gb.into_name,
            nested_alias,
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
        let mut post = RelScope {
            bindings: Vec::new(),
            total_cols: out_types.len(),
            direct_cols,
            col_types: out_types,
            col_names: out_names,
        };

        let mut cur = self.add(PlanOp::HashAggregate { input, spec }, &post);
        let lower_post = |s: &mut Self, sc: &RelScope, e: &Expr| -> Option<ExprId> {
            if let Some(sig) = recognize_group_agg_sig(e, &gb.into_name, nested_alias, scope)
                && let Some(&col) = sc.direct_cols.get(&sig)
            {
                return Some(s.plan.exprs_mut().col(ColId(col as u32)));
            }
            lower_expr_into(s.plan.exprs_mut(), e, sc, &s.const_lets, None)
        };
        if let Some(cond) = &gb.header_where {
            let predicate = lower_post(self, &post, cond)?;
            cur = self.add(
                PlanOp::Filter {
                    input: cur,
                    predicate,
                },
                &post,
            );
        }
        for cl in &gb.clauses {
            match cl {
                ForClause::Where { cond, .. } => {
                    let predicate = lower_post(self, &post, cond)?;
                    cur = self.add(
                        PlanOp::Filter {
                            input: cur,
                            predicate,
                        },
                        &post,
                    );
                }
                ForClause::Let { pat, value, .. } => {
                    let PatternKind::Bind(ref lname) = pat.kind else {
                        return None;
                    };
                    if lname == &gb.into_name {
                        return None;
                    }
                    let eid = lower_post(self, &post, value)?;
                    let mut exprs: Vec<ExprId> = (0..post.total_cols)
                        .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
                        .collect();
                    exprs.push(eid);
                    post.direct_cols.insert(lname.clone(), post.total_cols);
                    post.total_cols += 1;
                    post.col_types.push(LogicalType::Variant);
                    post.col_names.push(lname.clone());
                    cur = self.add(PlanOp::Project { input: cur, exprs }, &post);
                }
                ForClause::Join { .. } => return None,
            }
        }
        cur = self.lower_order_limit_offset(
            cur,
            &post,
            &gb.order_by,
            gb.limit.as_ref(),
            gb.offset.as_ref(),
            |s, e| lower_post(s, &post, e),
        )?;
        self.lower_yield_project(&gb.yield_expr, cur, |s, e| lower_post(s, &post, e))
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
                    let eid = lower_expr_into(
                        self.plan.exprs_mut(),
                        pe,
                        &cur_sc,
                        &self.const_lets,
                        None,
                    )?;
                    self.as_col(eid)
                })
                .collect::<Option<_>>()?;
            let ord_keys: Vec<SortKey> = w
                .order_by
                .iter()
                .map(|ok| {
                    let eid = lower_expr_into(
                        self.plan.exprs_mut(),
                        &ok.expr,
                        &cur_sc,
                        &self.const_lets,
                        None,
                    )?;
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
            let frame = w.frame.unwrap_or_default();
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
            Some(ex) => {
                let eff = match &ex.kind {
                    ExprKind::Ident(n) => self.const_lets.get(n).unwrap_or(ex),
                    _ => ex,
                };
                match eff.kind {
                    ExprKind::Lit(Literal::Int(v)) if v >= 0 => Some(Some(v as usize)),
                    _ => None,
                }
            }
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
            if let Some(limit) = lim_n {
                if off_n == 0 || limit == 0 {
                    return Some(self.add(
                        PlanOp::TopK {
                            input: cur,
                            keys,
                            limit,
                        },
                        scope,
                    ));
                }
                if let Some(topk_lim) = limit.checked_add(off_n)
                    && topk_lim <= 65_536
                {
                    cur = self.add(
                        PlanOp::TopK {
                            input: cur,
                            keys,
                            limit: topk_lim,
                        },
                        scope,
                    );
                } else {
                    cur = self.add(PlanOp::Sort { input: cur, keys }, scope);
                }
            } else {
                cur = self.add(PlanOp::Sort { input: cur, keys }, scope);
            }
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
        self.is_scalar_yield = !matches!(&yexpr.kind, ExprKind::Object(_));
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

fn is_utf8_expr(expr: &Expr, scope: &RelScope, const_lets: &BTreeMap<String, Expr>) -> bool {
    if let Some(c) = scope.resolve_expr_col(expr) {
        return matches!(
            scope.col_types.get(c).map(LogicalType::unwrap_dict),
            Some(LogicalType::Utf8)
        );
    }
    match &expr.kind {
        ExprKind::Lit(Literal::Str(_)) => true,
        ExprKind::Ident(n) => const_lets
            .get(n)
            .is_some_and(|e| is_utf8_expr(e, scope, const_lets)),
        _ => false,
    }
}

fn glob_to_regex_pattern(glob: &str) -> String {
    let mut out = String::with_capacity(glob.len() + 8);
    out.push_str("(?s)^");
    for ch in glob.chars() {
        match ch {
            '*' => out.push_str(".*"),
            '?' => out.push('.'),
            '.' | '+' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out.push('$');
    out
}

fn encode_sq_pattern_spec(pat: &PatternLit) -> Option<String> {
    match pat {
        PatternLit::Regex {
            source,
            flags,
            typed_captures,
        } if typed_captures.is_empty() => {
            let mut full = String::with_capacity(source.len() + flags.len() + 4);
            if !flags.is_empty() {
                full.push_str("(?");
                full.extend(flags.chars().filter(|c| matches!(c, 'i' | 'm' | 's' | 'x')));
                full.push(')');
            }
            full.push_str(source);
            Some(BinaryOp::encode_regex_spec(
                BinaryOp::REGEX_FLAG_UNICODE,
                &full,
            ))
        }
        PatternLit::Glob(g) => Some(BinaryOp::encode_regex_spec(
            BinaryOp::REGEX_FLAG_UNICODE,
            &glob_to_regex_pattern(g),
        )),
        _ => None,
    }
}

fn lower_expr_into(
    arena: &mut ExprArena,
    expr: &Expr,
    scope: &RelScope,
    const_lets: &BTreeMap<String, Expr>,
    wmap: Option<&BTreeMap<usize, usize>>,
) -> Option<ExprId> {
    if let ExprKind::Window(_) = &expr.kind
        && let Some(col) = wmap.and_then(|m| m.get(&expr.span.start)).copied()
    {
        return Some(arena.col(ColId(col as u32)));
    }
    if let Some(c) = scope.resolve_expr_col(expr) {
        return Some(arena.col(ColId(c as u32)));
    }
    match &expr.kind {
        ExprKind::Ident(n) => const_lets
            .get(n)
            .and_then(|ce| lower_expr_into(arena, ce, scope, const_lets, None)),
        ExprKind::Lit(_) => Some(arena.lit_expr(expr_to_scalar_lit(expr)?)),
        ExprKind::Unary { op, expr: inner } => {
            let a = lower_expr_into(arena, inner, scope, const_lets, wmap)?;
            Some(arena.unary(
                match op {
                    UnaryOp::Neg => IrUnaryOp::Neg,
                    UnaryOp::Not => IrUnaryOp::Not,
                },
                a,
            ))
        }
        ExprKind::Binary {
            op: op @ (BinOp::In | BinOp::NotIn),
            lhs,
            rhs,
        } => {
            let rhs_eff = match &rhs.kind {
                ExprKind::Ident(n) if !scope.direct_cols.contains_key(n) => {
                    const_lets.get(n).unwrap_or(rhs)
                }
                _ => rhs,
            };
            if let ExprKind::Array(items) = &rhs_eff.kind {
                if items.is_empty() {
                    return Some(arena.lit_expr(ScalarValue::Bool(*op == BinOp::NotIn)));
                }
                let l = lower_expr_into(arena, lhs, scope, const_lets, wmap)?;
                let mut ids = Vec::with_capacity(items.len());
                for it in items {
                    let ArrayItem::Elem(e) = it else {
                        return None;
                    };
                    if matches!(e.kind, ExprKind::Lit(Literal::Absent)) {
                        return None;
                    }
                    ids.push(lower_expr_into(arena, e, scope, const_lets, wmap)?);
                }
                let mut id = arena.in_list(l, &ids);
                if *op == BinOp::NotIn {
                    id = arena.unary(IrUnaryOp::Not, id);
                }
                return Some(id);
            }
            if is_utf8_expr(rhs_eff, scope, const_lets) && is_utf8_expr(lhs, scope, const_lets) {
                let l = lower_expr_into(arena, lhs, scope, const_lets, wmap)?;
                let r = lower_expr_into(arena, rhs_eff, scope, const_lets, wmap)?;
                let mut id = arena.call(BuiltinId::Contains, &[r, l]);
                if *op == BinOp::NotIn {
                    id = arena.unary(IrUnaryOp::Not, id);
                }
                return Some(id);
            }
            None
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let (l, r) = (
                lower_expr_into(arena, lhs, scope, const_lets, wmap)?,
                lower_expr_into(arena, rhs, scope, const_lets, wmap)?,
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
                        lower_expr_into(arena, c, scope, const_lets, wmap)?,
                        lower_expr_into(arena, b, scope, const_lets, wmap)?,
                    ))
                })
                .collect::<Option<_>>()?;
            let eb = match else_br {
                Some(e) => lower_expr_into(arena, e, scope, const_lets, wmap)?,
                None => arena.lit_expr(ScalarValue::Absent),
            };
            Some(arena.case_expr(&wt, Some(eb)))
        }
        ExprKind::Call { callee, args } => {
            let ExprKind::Ident(fname) = &callee.kind else {
                return None;
            };
            if fname == "present" && args.len() == 1 {
                let a = lower_expr_into(arena, &args[0], scope, const_lets, wmap)?;
                return Some(arena.unary(IrUnaryOp::IsPresent, a));
            }
            if fname == "matches" && args.len() == 2 {
                if !is_utf8_expr(&args[0], scope, const_lets) {
                    return None;
                }
                let pat_expr = match &args[1].kind {
                    ExprKind::Ident(n) if !scope.direct_cols.contains_key(n) => {
                        const_lets.get(n)?
                    }
                    _ => &args[1],
                };
                let ExprKind::PatternLit(pl) = &pat_expr.kind else {
                    return None;
                };
                let spec = encode_sq_pattern_spec(pl)?;
                let subj = lower_expr_into(arena, &args[0], scope, const_lets, wmap)?;
                let lit = arena.lit_expr(ScalarValue::Utf8(spec));
                return Some(arena.binary(BinaryOp::RegexMatch, subj, lit));
            }
            let bid = BuiltinId::from_name(fname)?;
            let ids: Vec<_> = args
                .iter()
                .map(|a| lower_expr_into(arena, a, scope, const_lets, wmap))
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

fn recognize_group_agg_sig(
    e: &Expr,
    rows_name: &str,
    nested_alias: Option<&str>,
    pre_scope: &RelScope,
) -> Option<String> {
    let ExprKind::Call { callee, args } = &e.kind else {
        return None;
    };
    let ExprKind::Ident(fname) = &callee.kind else {
        return None;
    };
    let (op, _) = parse_group_agg_op(fname, args, rows_name, nested_alias, pre_scope)?;
    Some(alloc::format!("__agg_{fname}_{op:?}"))
}

fn parse_group_agg_op(
    fname: &str,
    args: &[Expr],
    rows_name: &str,
    nested_alias: Option<&str>,
    pre_scope: &RelScope,
) -> Option<(AggOp, LogicalType)> {
    let is_rows_base = |e: &Expr| match &e.kind {
        ExprKind::Ident(n) => n == rows_name,
        ExprKind::ProjectAll(inner) => matches!(&inner.kind, ExprKind::Ident(n) if n == rows_name),
        _ => false,
    };
    let col_of = |arg: &Expr| -> Option<usize> {
        let ExprKind::Field {
            base,
            name,
            optional: false,
        } = &arg.kind
        else {
            return None;
        };
        // Qualified joined-table form: `rows.alias.col` or `rows[*].alias.col`
        if let ExprKind::Field {
            base: inner_base,
            name: alias,
            optional: false,
        } = &base.kind
            && is_rows_base(inner_base)
        {
            return pre_scope.resolve_field(alias, name);
        }
        if !is_rows_base(base) {
            return None;
        }
        if let Some(alias) = nested_alias {
            return pre_scope.resolve_field(alias, name);
        }
        if let Some(&dc) = pre_scope.direct_cols.get(name) {
            return Some(dc);
        }
        pre_scope
            .bindings
            .iter()
            .find_map(|(_, off, sc)| sc.col_index(name).map(|c| off + c))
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
    nested_alias: Option<&'a str>,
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
                    && let Some((op, ty)) = parse_group_agg_op(
                        fname,
                        args,
                        self.rows_name,
                        self.nested_alias,
                        self.pre_scope,
                    )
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
