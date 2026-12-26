//! Semantic binder and compiler lowering SQL AST directly into [`crate::ir::PlanArena`] +
//! [`crate::ir::ExprArena`]. Pure (`no_std + alloc`, zero engine/format/host dependencies).

mod agg_win;
mod expr;
mod from;
mod types;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    AggOp, ColId, EvalDialect, ExprId, ExprNode, FrameBound, FrameKind, JoinKind, JoinSpec,
    PlanArena, PlanId, PlanOp, SetOpKind, SortKey, WindowFrame, WindowOp, WindowSpec,
};
use crate::lang::CompileErrorKind;
use crate::model::columnar::{LogicalType, ScalarValue};

use super::ast::*;
use super::{CompiledSql, CompiledSqlWithCtes, SharedCteRef, SqlCatalog, SqlError, SqlOptions};

use agg_win::{bind_standard_agg_op, expr_contains_agg};
use expr::{expand_select_items, format_scalar_label, materialize_col};
use types::unify_types;

#[inline]
pub(super) fn sem(offset: usize, msg: impl Into<String>) -> SqlError {
    SqlError::new(offset, CompileErrorKind::Semantic, msg)
}

pub(super) type AliasedExpr = (SqlExpr, Option<String>);

pub(super) fn bind_statement_with_ctes(
    stmt: &Stmt,
    catalog: &SqlCatalog,
    options: &SqlOptions,
) -> Result<CompiledSqlWithCtes, SqlError> {
    let mut b = Binder {
        catalog,
        options,
        plan: PlanArena::new(),
        plan_depths: Vec::new(),
        cte_cloned_nodes: 0,
        ctes: Vec::new(),
        shared_ctes: Vec::new(),
        outer_scopes: Vec::new(),
        param_names: Vec::new(),
        depth: 0,
        suppress_null_missing: false,
    };
    let (root, scope) = b.bind_stmt(stmt)?;
    b.plan.set_root(root);
    Ok(CompiledSqlWithCtes {
        compiled: CompiledSql {
            plan: b.plan,
            output_names: scope.names(),
            output_schema: scope.schema(),
            param_names: b.param_names,
        },
        shared_ctes: b.shared_ctes,
    })
}

#[derive(Debug, Clone)]
pub(super) struct BoundCol {
    pub(super) table: Option<String>,
    pub(super) extra_tables: Vec<String>,
    pub(super) name: String,
    pub(super) ty: LogicalType,
}

impl BoundCol {
    pub(super) fn bare(name: impl Into<String>, ty: LogicalType) -> Self {
        Self {
            table: None,
            extra_tables: Vec::new(),
            name: name.into(),
            ty,
        }
    }
    pub(super) fn new(table: Option<String>, name: impl Into<String>, ty: LogicalType) -> Self {
        Self {
            table,
            extra_tables: Vec::new(),
            name: name.into(),
            ty,
        }
    }
    pub(super) fn matches_table(&self, t: &str) -> bool {
        self.table
            .as_deref()
            .is_some_and(|ct| ct.eq_ignore_ascii_case(t))
            || self
                .extra_tables
                .iter()
                .any(|ct| ct.eq_ignore_ascii_case(t))
    }
    pub(super) fn set_table(&mut self, table: Option<String>) {
        self.table = table;
        self.extra_tables.clear();
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Scope {
    pub(super) cols: Vec<BoundCol>,
}

impl Scope {
    pub(super) fn from_bare(cols: &[(&str, LogicalType)]) -> Self {
        Self {
            cols: cols
                .iter()
                .map(|(n, ty)| BoundCol::bare(*n, ty.clone()))
                .collect(),
        }
    }
    pub(super) fn names(&self) -> Vec<String> {
        self.cols.iter().map(|c| c.name.clone()).collect()
    }
    pub(super) fn schema(&self) -> Vec<LogicalType> {
        self.cols.iter().map(|c| c.ty.clone()).collect()
    }
    pub(super) fn find_col(
        &self,
        table: Option<&str>,
        name: &str,
        quoted: bool,
        offset: usize,
    ) -> Result<Option<usize>, SqlError> {
        let mut found = None;
        for (i, c) in self.cols.iter().enumerate() {
            let name_ok = if quoted {
                c.name == name
            } else {
                c.name.eq_ignore_ascii_case(name)
            };
            let table_ok = match table {
                None => true,
                Some(t) => c.matches_table(t),
            };
            if name_ok && table_ok {
                if found.is_some() {
                    let qual = match table {
                        Some(t) => alloc::format!("{t}.{name}"),
                        None => String::from(name),
                    };
                    return Err(sem(
                        offset,
                        alloc::format!("ambiguous column reference '{qual}'"),
                    ));
                }
                found = Some(i);
            }
        }
        Ok(found)
    }
}

#[derive(Clone)]
pub(super) struct BoundCte {
    pub(super) name: String,
    pub(super) plan_id: PlanId,
    pub(super) scope: Scope,
    pub(super) is_recursive_ref: bool,
    pub(super) used: bool,
}

const MAX_PLAN_NODES: usize = 4096;
const MAX_CTE_CLONE_NODES: usize = 1024;

pub(super) struct Binder<'a> {
    pub(super) catalog: &'a SqlCatalog,
    pub(super) options: &'a SqlOptions,
    pub(super) plan: PlanArena,
    plan_depths: Vec<usize>,
    cte_cloned_nodes: usize,
    pub(super) ctes: Vec<BoundCte>,
    pub(super) shared_ctes: Vec<SharedCteRef>,
    pub(super) outer_scopes: Vec<(Scope, Vec<ColId>)>,
    pub(super) param_names: Vec<String>,
    depth: usize,
    pub(super) suppress_null_missing: bool,
}

pub(super) type ResolvedOrderKeys = (Vec<SortKey>, Vec<ExprId>, Vec<BoundCol>);

impl<'a> Binder<'a> {
    #[inline]
    pub(super) fn dialect(&self) -> EvalDialect {
        self.options.dialect
    }
    #[inline]
    fn effective_max_depth(&self) -> usize {
        self.options.max_depth.clamp(4, super::MAX_SQL_DEPTH)
    }
    #[inline]
    fn plan_depth(&self, id: PlanId) -> usize {
        self.plan_depths.get(id.0 as usize).copied().unwrap_or(1)
    }
    fn check_plan_budget(&self, id: PlanId, offset: usize) -> Result<(), SqlError> {
        if self.plan.len() > MAX_PLAN_NODES {
            return Err(SqlError::new(
                offset,
                CompileErrorKind::Depth,
                "maximum SQL plan node limit exceeded",
            ));
        }
        if self.plan_depth(id) > self.effective_max_depth() {
            return Err(SqlError::new(
                offset,
                CompileErrorKind::Depth,
                "maximum SQL plan depth exceeded",
            ));
        }
        Ok(())
    }
    pub(super) fn add(&mut self, op: PlanOp, scope: &Scope) -> PlanId {
        let mut max_child = 0usize;
        op.for_each_child(|c| {
            max_child = max_child.max(self.plan_depth(c));
        });
        let id = self
            .plan
            .add_named_node(self.dialect(), op, scope.schema(), scope.names());
        let idx = id.0 as usize;
        if idx >= self.plan_depths.len() {
            self.plan_depths.resize(idx + 1, 1);
        }
        self.plan_depths[idx] = max_child + 1;
        id
    }
    pub(super) fn enter(&mut self, offset: usize) -> Result<(), SqlError> {
        self.depth += 1;
        if self.depth > self.effective_max_depth() {
            return Err(SqlError::new(
                offset,
                CompileErrorKind::Depth,
                "maximum SQL bind nesting depth exceeded",
            ));
        }
        Ok(())
    }
    pub(super) fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    pub(super) fn with_depth<T>(
        &mut self,
        offset: usize,
        f: impl FnOnce(&mut Self) -> Result<T, SqlError>,
    ) -> Result<T, SqlError> {
        self.enter(offset)?;
        let res = f(self);
        self.leave();
        res
    }
    pub(super) fn with_outer_scope<T>(
        &mut self,
        scope: &Scope,
        f: impl FnOnce(&mut Self) -> Result<T, SqlError>,
    ) -> Result<(T, Vec<ColId>), SqlError> {
        self.outer_scopes.push((scope.clone(), Vec::new()));
        let res = f(self);
        let (_, corr) = self.outer_scopes.pop().unwrap();
        Ok((res?, corr))
    }
    pub(super) fn register_param(&mut self, name: &str) {
        if !self.param_names.iter().any(|p| p == name) {
            self.param_names.push(String::from(name));
        }
    }

    pub(super) fn record_shared_cte(&mut self, name: &str, primary: PlanId, cloned: PlanId) {
        if let Some(entry) = self
            .shared_ctes
            .iter_mut()
            .find(|e| e.primary_plan_id == primary)
        {
            entry.cloned_plan_ids.push(cloned);
        } else {
            self.shared_ctes.push(SharedCteRef {
                name: String::from(name),
                primary_plan_id: primary,
                cloned_plan_ids: vec![cloned],
            });
        }
    }

    pub(super) fn col_exprs(&mut self, cols: impl IntoIterator<Item = usize>) -> Vec<ExprId> {
        cols.into_iter()
            .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
            .collect()
    }

    pub(super) fn append_extra_proj(
        &mut self,
        input: PlanId,
        scope: &Scope,
        extra_exprs: Vec<ExprId>,
        extra_cols: Vec<BoundCol>,
    ) -> (PlanId, Scope) {
        if extra_exprs.is_empty() {
            return (input, scope.clone());
        }
        let mut proj = self.col_exprs(0..scope.cols.len());
        proj.extend(extra_exprs);
        let mut work = scope.clone();
        work.cols.extend(extra_cols);
        (
            self.add(PlanOp::Project { input, exprs: proj }, &work),
            work,
        )
    }

    pub(super) fn resolve_order_keys(
        &mut self,
        scope: &Scope,
        order_by: &[OrderByItem],
        hidden_order_cols: &[Option<usize>],
        visible_count: usize,
    ) -> Result<ResolvedOrderKeys, SqlError> {
        let (mut keys, mut extra_exprs, mut extra_cols) =
            (Vec::with_capacity(order_by.len()), Vec::new(), Vec::new());
        for (oi_idx, oi) in order_by.iter().enumerate() {
            let col = if let ExprKind::Lit(ScalarValue::Int64(ord)) = oi.expr.kind {
                let Some(ord_u) = usize::try_from(ord)
                    .ok()
                    .filter(|&u| (1..=visible_count).contains(&u))
                else {
                    return Err(sem(
                        oi.expr.offset,
                        alloc::format!(
                            "ORDER BY position {ord} is not in select list (1..={visible_count})"
                        ),
                    ));
                };
                ord_u - 1
            } else if let Some(hcol) = hidden_order_cols.get(oi_idx).copied().flatten() {
                hcol
            } else {
                let (eid, ty) = self.bind_expr(&oi.expr, scope)?;
                materialize_col(
                    &self.plan,
                    eid,
                    ty,
                    scope,
                    &mut extra_exprs,
                    &mut extra_cols,
                )
            };
            keys.push(SortKey {
                col,
                descending: oi.descending,
                nulls_first: oi.nulls_first.unwrap_or(oi.descending),
            });
        }
        Ok((keys, extra_exprs, extra_cols))
    }

    fn clone_expr_subqueries(&mut self, eid: ExprId, offset: usize) -> Result<ExprId, SqlError> {
        let mut subs = Vec::new();
        self.plan.exprs().visit_expr(eid, &mut |_, n| {
            if let ExprNode::Subquery(idx) = n
                && !subs.iter().any(|(i, _)| *i == idx)
                && let Some(sub) = self.plan.exprs().subquery(idx)
            {
                subs.push((idx, sub.clone()));
            }
        });
        if subs.is_empty() {
            return Ok(eid);
        }
        let mut remapped = Vec::with_capacity(subs.len());
        for (old_idx, mut sub) in subs {
            sub.plan_id = self.clone_plan_subtree(sub.plan_id, offset)?;
            remapped.push((old_idx, self.plan.exprs_mut().subquery_expr(sub)));
        }
        Ok(self.plan.exprs_mut().rewrite_expr(eid, &mut |_, _, n| {
            if let ExprNode::Subquery(idx) = n {
                remapped.iter().find(|(o, _)| *o == idx).map(|(_, ne)| *ne)
            } else {
                None
            }
        }))
    }

    pub(super) fn clone_plan_subtree(
        &mut self,
        root: PlanId,
        offset: usize,
    ) -> Result<PlanId, SqlError> {
        let check_cap = |len: usize, cloned: usize| -> Result<(), SqlError> {
            if len >= MAX_PLAN_NODES {
                return Err(SqlError::new(
                    offset,
                    CompileErrorKind::Depth,
                    "maximum SQL plan node limit exceeded",
                ));
            }
            if cloned >= MAX_CTE_CLONE_NODES {
                return Err(SqlError::new(
                    offset,
                    CompileErrorKind::Depth,
                    "maximum SQL CTE expansion limit exceeded",
                ));
            }
            Ok(())
        };
        check_cap(self.plan.len(), self.cte_cloned_nodes)?;
        self.with_depth(offset, |this| {
            let node = this
                .plan
                .node(root)
                .cloned()
                .ok_or_else(|| sem(offset, "CTE plan node out of bounds"))?;
            let mut op = node
                .op
                .try_map_children(&mut |c| this.clone_plan_subtree(c, offset))?;
            let mut plan_exprs = Vec::new();
            let _ = op.try_visit_exprs(this.plan.exprs(), &mut |_, e, in_plan| -> Result<(), ()> {
                if in_plan {
                    plan_exprs.push(e);
                }
                Ok(())
            });
            let mut replacements = Vec::new();
            for e in plan_exprs {
                let ne = this.clone_expr_subqueries(e, offset)?;
                if ne != e {
                    replacements.push((e, ne));
                }
            }
            if !replacements.is_empty() {
                op.rewrite_exprs(this.plan.exprs_mut(), &mut |_, e| {
                    replacements
                        .iter()
                        .find(|(o, _)| *o == e)
                        .map_or(e, |(_, ne)| *ne)
                });
            }
            check_cap(this.plan.len(), this.cte_cloned_nodes)?;
            let mut max_child = 0usize;
            op.for_each_child(|c| {
                max_child = max_child.max(this.plan_depth(c));
            });
            let new_id =
                this.plan
                    .add_named_node(node.dialect, op, node.output_schema, node.output_names);
            this.cte_cloned_nodes += 1;
            let idx = new_id.0 as usize;
            if idx >= this.plan_depths.len() {
                this.plan_depths.resize(idx + 1, 1);
            }
            this.plan_depths[idx] = max_child + 1;
            this.check_plan_budget(new_id, offset)?;
            Ok(new_id)
        })
    }

    fn cast_to_scope(&mut self, input: PlanId, in_scope: &Scope, target: &Scope) -> PlanId {
        if in_scope
            .cols
            .iter()
            .zip(&target.cols)
            .all(|(a, b)| a.ty == b.ty)
        {
            return input;
        }
        let exprs = in_scope
            .cols
            .iter()
            .zip(&target.cols)
            .enumerate()
            .map(|(i, (a, b))| {
                let c = self.plan.exprs_mut().col(ColId(i as u32));
                if a.ty == b.ty {
                    c
                } else {
                    self.plan.exprs_mut().cast(c, b.ty.clone())
                }
            })
            .collect();
        self.add(PlanOp::Project { input, exprs }, target)
    }

    pub(super) fn bind_stmt(&mut self, stmt: &Stmt) -> Result<(PlanId, Scope), SqlError> {
        self.with_depth(0, |this| {
            let (id, scope) = this.bind_stmt_inner(stmt)?;
            this.check_plan_budget(id, 0)?;
            Ok((id, scope))
        })
    }

    fn apply_cte_aliases(
        scope: &mut Scope,
        cte_name: &str,
        columns: &[String],
    ) -> Result<(), SqlError> {
        if !columns.is_empty() && columns.len() != scope.cols.len() {
            return Err(sem(0, "CTE column alias list length mismatch"));
        }
        for (i, c) in scope.cols.iter_mut().enumerate() {
            if let Some(a) = columns.get(i) {
                c.name = a.clone();
            }
            c.set_table(Some(String::from(cte_name)));
        }
        Ok(())
    }

    fn bind_stmt_inner(&mut self, stmt: &Stmt) -> Result<(PlanId, Scope), SqlError> {
        match stmt {
            Stmt::With {
                recursive,
                ctes,
                body,
            } => {
                let saved = self.ctes.len();
                for cte in ctes {
                    let (id, scope) = if *recursive
                        && let Stmt::SetOp {
                            kind: SetOpKind::Union,
                            all,
                            left,
                            right,
                            order_by,
                            limit,
                            offset,
                        } = &cte.body
                    {
                        let (anchor, mut scope) = self.bind_stmt(left)?;
                        Self::apply_cte_aliases(&mut scope, &cte.name, &cte.columns)?;
                        let cref = self.add(
                            PlanOp::CteRef {
                                name: cte.name.clone(),
                            },
                            &scope,
                        );
                        self.ctes.push(BoundCte {
                            name: cte.name.clone(),
                            plan_id: cref,
                            scope: scope.clone(),
                            is_recursive_ref: true,
                            used: false,
                        });
                        let (step, step_scope) = self.bind_stmt(right)?;
                        self.ctes.pop();
                        if step_scope.cols.len() != scope.cols.len() {
                            return Err(sem(
                                0,
                                alloc::format!(
                                    "recursive CTE '{}' column count mismatch: anchor has {}, recursive term has {}",
                                    cte.name,
                                    scope.cols.len(),
                                    step_scope.cols.len()
                                ),
                            ));
                        }
                        for (ac, sc) in scope.cols.iter_mut().zip(&step_scope.cols) {
                            self.check_strict_str_num(
                                0,
                                &ac.ty,
                                &sc.ty,
                                &alloc::format!(
                                    "recursive CTE '{}' column '{}'",
                                    cte.name,
                                    ac.name
                                ),
                            )?;
                            ac.ty = unify_types(&ac.ty, &sc.ty);
                        }
                        if let Some(cn) = self.plan.node_mut(cref) {
                            cn.output_schema = scope.schema();
                        }
                        let using_key: Vec<usize> = cte
                            .using_key
                            .iter()
                            .map(|k| {
                                scope.find_col(None, k, false, 0)?.ok_or_else(|| {
                                    sem(
                                        0,
                                        alloc::format!(
                                            "USING KEY column '{k}' not found in CTE '{}'",
                                            cte.name
                                        ),
                                    )
                                })
                            })
                            .collect::<Result<_, _>>()?;
                        let rec = self.add(
                            PlanOp::RecursiveCte {
                                name: cte.name.clone(),
                                anchor,
                                step,
                                union_all: *all,
                                using_key,
                            },
                            &scope,
                        );
                        let vis = scope.cols.len();
                        let rec = self.apply_order_limit(
                            rec,
                            &scope,
                            order_by,
                            *limit,
                            *offset,
                            &[],
                            vis,
                        )?;
                        (rec, scope)
                    } else {
                        let (id, mut scope) = self.bind_stmt(&cte.body)?;
                        Self::apply_cte_aliases(&mut scope, &cte.name, &cte.columns)?;
                        (id, scope)
                    };
                    self.check_plan_budget(id, 0)?;
                    self.ctes.push(BoundCte {
                        name: cte.name.clone(),
                        plan_id: id,
                        scope,
                        is_recursive_ref: false,
                        used: false,
                    });
                }
                let res = self.bind_stmt(body);
                self.ctes.truncate(saved);
                res
            }
            Stmt::Select(sel) => self.bind_select(sel),
            Stmt::Values(rows) => self.bind_values(rows, None, &[]),
            Stmt::SetOp {
                kind,
                all,
                left,
                right,
                order_by,
                limit,
                offset,
            } => {
                let (l_id, l_scope) = self.bind_stmt(left)?;
                let (r_id, r_scope) = self.bind_stmt(right)?;
                if l_scope.cols.len() != r_scope.cols.len() {
                    return Err(sem(
                        0,
                        alloc::format!(
                            "set operation column count mismatch: {} vs {}",
                            l_scope.cols.len(),
                            r_scope.cols.len()
                        ),
                    ));
                }
                let mut out_scope = l_scope.clone();
                for (lc, rc) in out_scope.cols.iter_mut().zip(&r_scope.cols) {
                    self.check_strict_str_num(
                        0,
                        &lc.ty,
                        &rc.ty,
                        &alloc::format!("set operation column '{}'", lc.name),
                    )?;
                    lc.ty = unify_types(&lc.ty, &rc.ty);
                }
                let l_cast = self.cast_to_scope(l_id, &l_scope, &out_scope);
                let r_cast = self.cast_to_scope(r_id, &r_scope, &out_scope);
                let ncols = out_scope.cols.len();
                let cur = if *kind == SetOpKind::Union {
                    let u = self.add(
                        PlanOp::SetOp {
                            kind: SetOpKind::Union,
                            left: l_cast,
                            right: r_cast,
                            all: true,
                        },
                        &out_scope,
                    );
                    if *all {
                        u
                    } else {
                        self.add(
                            PlanOp::Distinct {
                                input: u,
                                on_cols: Vec::new(),
                            },
                            &out_scope,
                        )
                    }
                } else {
                    let jk = if *kind == SetOpKind::Intersect {
                        JoinKind::Semi
                    } else {
                        JoinKind::Anti
                    };
                    let (jl, jr, jscope, klen) = if *all {
                        let wspec = WindowSpec::new(
                            (0..ncols).collect(),
                            Vec::new(),
                            WindowFrame::new(
                                FrameKind::Rows,
                                FrameBound::UnboundedPreceding,
                                FrameBound::UnboundedFollowing,
                            ),
                            vec![WindowOp::RowNumber],
                        );
                        let mut ws = out_scope.clone();
                        ws.cols.push(BoundCol::bare("_set_rn", LogicalType::Int64));
                        let lw = self.add(
                            PlanOp::Window {
                                input: l_cast,
                                spec: wspec.clone(),
                            },
                            &ws,
                        );
                        let rw = self.add(
                            PlanOp::Window {
                                input: r_cast,
                                spec: wspec,
                            },
                            &ws,
                        );
                        (lw, rw, ws, ncols + 1)
                    } else {
                        (l_cast, r_cast, out_scope.clone(), ncols)
                    };
                    let keys: Vec<usize> = (0..klen).collect();
                    let spec = JoinSpec::new(jk, keys.clone(), keys)
                        .with_null_eq(vec![true; klen])
                        .with_dialect(self.dialect());
                    let j = self.add(
                        PlanOp::HashJoin {
                            left: jl,
                            right: jr,
                            spec,
                        },
                        &jscope,
                    );
                    if *all {
                        let exprs = self.col_exprs(0..ncols);
                        self.add(PlanOp::Project { input: j, exprs }, &out_scope)
                    } else {
                        self.add(
                            PlanOp::Distinct {
                                input: j,
                                on_cols: Vec::new(),
                            },
                            &out_scope,
                        )
                    }
                };
                let vis = out_scope.cols.len();
                let cur =
                    self.apply_order_limit(cur, &out_scope, order_by, *limit, *offset, &[], vis)?;
                Ok((cur, out_scope))
            }
            Stmt::Pivot(piv) => self.bind_pivot(piv, None),
            Stmt::Unpivot(unp) => self.bind_unpivot(unp, None),
            Stmt::Describe(inner) => {
                let (input, _) = self.bind_stmt(inner)?;
                let scope = Scope::from_bare(&[
                    ("column_name", LogicalType::Utf8),
                    ("column_type", LogicalType::Utf8),
                    ("null", LogicalType::Utf8),
                ]);
                Ok((self.add(PlanOp::Describe { input }, &scope), scope))
            }
            Stmt::Summarize(inner) => {
                let (input, _) = self.bind_stmt(inner)?;
                let scope = Scope::from_bare(&[
                    ("column_name", LogicalType::Utf8),
                    ("column_type", LogicalType::Utf8),
                    ("min", LogicalType::Utf8),
                    ("max", LogicalType::Utf8),
                    ("approx_unique", LogicalType::Int64),
                    ("avg", LogicalType::Utf8),
                    ("count", LogicalType::Int64),
                    ("null_percentage", LogicalType::Float64),
                ]);
                Ok((self.add(PlanOp::Summarize { input }, &scope), scope))
            }
            Stmt::Explain { analyze, inner } => {
                let (input, _) = self.bind_stmt(inner)?;
                let scope = Scope::from_bare(&[(
                    if *analyze {
                        "explain_analyze"
                    } else {
                        "explain_plan"
                    },
                    LogicalType::Utf8,
                )]);
                Ok((
                    self.add(
                        PlanOp::Explain {
                            input,
                            analyze: *analyze,
                        },
                        &scope,
                    ),
                    scope,
                ))
            }
        }
    }

    pub(super) fn bind_values(
        &mut self,
        rows: &[Vec<SqlExpr>],
        alias: Option<&str>,
        col_aliases: &[String],
    ) -> Result<(PlanId, Scope), SqlError> {
        if rows.is_empty() {
            return Err(SqlError::new(
                0,
                CompileErrorKind::Syntax,
                "VALUES requires at least one row",
            ));
        }
        let ncols = rows[0].len();
        let empty = Scope::default();
        let mut bound_rows = Vec::with_capacity(rows.len());
        let mut col_types = vec![LogicalType::Null; ncols];
        for row in rows {
            if row.len() != ncols {
                return Err(sem(0, "VALUES rows must have equal column counts"));
            }
            let mut brow = Vec::with_capacity(ncols);
            for (ci, e) in row.iter().enumerate() {
                let (eid, ty) = self.bind_expr(e, &empty)?;
                col_types[ci] = unify_types(&col_types[ci], &ty);
                brow.push(eid);
            }
            bound_rows.push(brow);
        }
        let scope = Scope {
            cols: (0..ncols)
                .map(|i| {
                    BoundCol::new(
                        alias.map(String::from),
                        col_aliases
                            .get(i)
                            .cloned()
                            .unwrap_or_else(|| alloc::format!("col{}", i + 1)),
                        col_types[i].clone(),
                    )
                })
                .collect(),
        };
        Ok((self.add(PlanOp::Values { rows: bound_rows }, &scope), scope))
    }

    fn bind_select(&mut self, sel: &SelectStmt) -> Result<(PlanId, Scope), SqlError> {
        let (mut cur, mut scope) = match &sel.from {
            Some(tbl) => self.bind_table_ref(tbl)?,
            None => {
                let one = self.plan.exprs_mut().lit_expr(ScalarValue::Int64(1));
                let s = Scope {
                    cols: vec![BoundCol::bare("_one", LogicalType::Int64)],
                };
                (
                    self.add(
                        PlanOp::Values {
                            rows: vec![vec![one]],
                        },
                        &s,
                    ),
                    Scope::default(),
                )
            }
        };
        if let Some(w) = &sel.where_expr {
            let (predicate, _) = self.bind_expr(w, &scope)?;
            cur = self.add(
                PlanOp::Filter {
                    input: cur,
                    predicate,
                },
                &scope,
            );
        }
        let expanded = expand_select_items(&sel.items, &scope);
        let has_agg = !matches!(sel.group_by, GroupByClause::None)
            || sel.having.is_some()
            || expanded.iter().any(|(e, _)| expr_contains_agg(e))
            || sel.order_by.iter().any(|o| expr_contains_agg(&o.expr))
            || sel.qualify.as_ref().is_some_and(expr_contains_agg);
        let (items, eff_order_by, eff_qualify) = if has_agg {
            let (agg_id, agg_scope, post_items, post_having, post_order, post_qualify) =
                self.bind_aggregation(cur, &scope, sel, &expanded)?;
            cur = agg_id;
            scope = agg_scope;
            if let Some(hav) = post_having {
                let (predicate, _) = self.bind_expr(&hav, &scope)?;
                cur = self.add(
                    PlanOp::Filter {
                        input: cur,
                        predicate,
                    },
                    &scope,
                );
            }
            (post_items, post_order, post_qualify)
        } else {
            (expanded, sel.order_by.clone(), sel.qualify.clone())
        };
        self.bind_post_agg_stages(cur, scope, sel, &items, &eff_order_by, eff_qualify.as_ref())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_order_limit(
        &mut self,
        mut cur: PlanId,
        scope: &Scope,
        order_by: &[OrderByItem],
        limit: Option<usize>,
        offset: usize,
        hidden_order_cols: &[Option<usize>],
        visible_count: usize,
    ) -> Result<PlanId, SqlError> {
        let mut work = scope.clone();
        let mut need_limit = limit.is_some() || offset > 0;
        if !order_by.is_empty() {
            let (keys, extra_exprs, extra_cols) =
                self.resolve_order_keys(scope, order_by, hidden_order_cols, visible_count)?;
            (cur, work) = self.append_extra_proj(cur, scope, extra_exprs, extra_cols);
            if let Some(lim) = limit {
                if offset == 0 || lim == 0 {
                    cur = self.add(
                        PlanOp::TopK {
                            input: cur,
                            keys,
                            limit: lim,
                        },
                        &work,
                    );
                    need_limit = false;
                } else if let Some(topk_lim) = lim.checked_add(offset)
                    && topk_lim <= 65_536
                {
                    cur = self.add(
                        PlanOp::TopK {
                            input: cur,
                            keys,
                            limit: topk_lim,
                        },
                        &work,
                    );
                } else {
                    cur = self.add(PlanOp::Sort { input: cur, keys }, &work);
                }
            } else {
                cur = self.add(PlanOp::Sort { input: cur, keys }, &work);
            }
        }
        if need_limit {
            cur = self.add(
                PlanOp::Limit {
                    input: cur,
                    limit,
                    offset,
                },
                &work,
            );
        }
        if work.cols.len() > scope.cols.len() {
            let exprs = self.col_exprs(0..scope.cols.len());
            cur = self.add(PlanOp::Project { input: cur, exprs }, scope);
        }
        Ok(cur)
    }

    pub(super) fn bind_pivot(
        &mut self,
        piv: &PivotStmt,
        alias: Option<&str>,
    ) -> Result<(PlanId, Scope), SqlError> {
        let (in_id, in_scope) = self.bind_table_ref(&piv.input)?;
        let (on_id, _) = self.bind_expr(&piv.on_expr, &in_scope)?;
        let Some(ExprNode::Col(ColId(on_c))) = self.plan.exprs().node(on_id) else {
            return Err(sem(piv.offset, "PIVOT ON must reference a column"));
        };
        let on_col = on_c as usize;
        let (mut used, mut aggs, mut agg_tys) = (vec![on_col], Vec::new(), Vec::new());
        for (ae, aalias) in &piv.aggs {
            let ExprKind::Call {
                name,
                args,
                star,
                distinct,
                ..
            } = &ae.kind
            else {
                return Err(sem(ae.offset, "PIVOT USING expects aggregate calls"));
            };
            let lname = name.to_ascii_lowercase();
            let (op, out_ty) = if lname == "count" && *star && !*distinct {
                (AggOp::CountStar, LogicalType::Int64)
            } else {
                let first = args
                    .first()
                    .ok_or_else(|| sem(ae.offset, "aggregate needs argument"))?;
                let (eid, arg_ty) = self.bind_expr(first, &in_scope)?;
                let Some(ExprNode::Col(ColId(c))) = self.plan.exprs().node(eid) else {
                    return Err(sem(
                        ae.offset,
                        "PIVOT aggregate argument must reference a column",
                    ));
                };
                let c = c as usize;
                used.push(c);
                bind_standard_agg_op(&lname, c, *distinct, &arg_ty).ok_or_else(|| {
                    sem(
                        ae.offset,
                        alloc::format!("unsupported PIVOT aggregate '{name}'"),
                    )
                })?
            };
            aggs.push((op, aalias.clone().unwrap_or(lname)));
            agg_tys.push(out_ty);
        }
        let mut group_by = Vec::new();
        if piv.group_by.is_empty() {
            group_by.extend((0..in_scope.cols.len()).filter(|i| !used.contains(i)));
        } else {
            for ge in &piv.group_by {
                let (eid, _) = self.bind_expr(ge, &in_scope)?;
                if let Some(ExprNode::Col(ColId(c))) = self.plan.exprs().node(eid) {
                    group_by.push(c as usize);
                }
            }
        }
        let mut out_cols: Vec<BoundCol> = group_by
            .iter()
            .map(|&g| {
                BoundCol::new(
                    alias.map(String::from),
                    in_scope.cols[g].name.clone(),
                    in_scope.cols[g].ty.clone(),
                )
            })
            .collect();
        for val in &piv.in_values {
            for ((_, aname), aty) in aggs.iter().zip(&agg_tys) {
                let label = if aggs.len() == 1 {
                    format_scalar_label(val)
                } else {
                    alloc::format!("{}_{aname}", format_scalar_label(val))
                };
                out_cols.push(BoundCol::new(alias.map(String::from), label, aty.clone()));
            }
        }
        let scope = Scope { cols: out_cols };
        let dynamic = piv.in_values.is_empty() || piv.in_values.len() > 20;
        Ok((
            self.add(
                PlanOp::Pivot {
                    input: in_id,
                    on_col,
                    in_values: piv.in_values.clone(),
                    group_by,
                    aggs,
                    dynamic,
                },
                &scope,
            ),
            scope,
        ))
    }

    pub(super) fn bind_unpivot(
        &mut self,
        unp: &UnpivotStmt,
        alias: Option<&str>,
    ) -> Result<(PlanId, Scope), SqlError> {
        let (in_id, in_scope) = self.bind_table_ref(&unp.input)?;
        let (mut value_cols, mut value_col_names, mut val_ty) =
            (Vec::new(), Vec::new(), LogicalType::Null);
        for name in &unp.on_cols {
            let idx = in_scope
                .find_col(None, name, false, unp.offset)?
                .ok_or_else(|| {
                    sem(
                        unp.offset,
                        alloc::format!("UNPIVOT column '{name}' not found"),
                    )
                })?;
            value_cols.push(idx);
            value_col_names.push(in_scope.cols[idx].name.clone());
            val_ty = unify_types(&val_ty, &in_scope.cols[idx].ty);
        }
        let mut out_cols: Vec<BoundCol> = in_scope
            .cols
            .iter()
            .enumerate()
            .filter(|(i, _)| !value_cols.contains(i))
            .map(|(_, c)| BoundCol::new(alias.map(String::from), c.name.clone(), c.ty.clone()))
            .collect();
        out_cols.push(BoundCol::new(
            alias.map(String::from),
            unp.name_col.clone(),
            LogicalType::Utf8,
        ));
        out_cols.push(BoundCol::new(
            alias.map(String::from),
            unp.value_col.clone(),
            val_ty,
        ));
        let scope = Scope { cols: out_cols };
        Ok((
            self.add(
                PlanOp::Unpivot {
                    input: in_id,
                    value_cols,
                    value_col_names,
                    name_col: unp.name_col.clone(),
                    value_col: unp.value_col.clone(),
                    include_nulls: unp.include_nulls,
                },
                &scope,
            ),
            scope,
        ))
    }
}
