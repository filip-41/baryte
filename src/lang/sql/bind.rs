//! Semantic binder and compiler lowering SQL AST directly into [`crate::ir::PlanArena`] +
//! [`crate::ir::ExprArena`]. Pure (`no_std + alloc`, zero engine/format/host dependencies).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    AggOp, AggregateSpec, BinaryOp, BuiltinId, ColId, EvalDialect, ExprArena, ExprId, ExprNode,
    FrameBound, FrameKind, JoinKind, JoinSpec, NullTreatment, PlanArena, PlanId, PlanOp,
    ScanSourceId, SetOpKind, SortKey, SubqueryExpr, SubqueryKind, UnaryOp, WindowFrame, WindowOp,
    WindowSpec,
};
use crate::lang::CompileErrorKind;
use crate::model::columnar::{LogicalType, ScalarValue, TimeUnit};

use super::ast::*;
use super::{CompiledSql, SqlCatalog, SqlError, SqlOptions, is_primary_placeholder};

#[inline]
fn sem(offset: usize, msg: impl Into<String>) -> SqlError {
    SqlError::new(offset, CompileErrorKind::Semantic, msg)
}

type AliasedExpr = (SqlExpr, Option<String>);

pub(super) fn bind_statement(
    stmt: &Stmt,
    catalog: &SqlCatalog,
    options: &SqlOptions,
) -> Result<CompiledSql, SqlError> {
    let mut b = Binder {
        catalog,
        options,
        plan: PlanArena::new(),
        ctes: Vec::new(),
        outer_scopes: Vec::new(),
        param_names: Vec::new(),
        depth: 0,
    };
    let (root, scope) = b.bind_stmt(stmt)?;
    b.plan.set_root(root);
    Ok(CompiledSql {
        plan: b.plan,
        output_names: scope.names(),
        output_schema: scope.schema(),
        param_names: b.param_names,
    })
}

#[derive(Debug, Clone)]
struct BoundCol {
    table: Option<String>,
    name: String,
    ty: LogicalType,
}

impl BoundCol {
    fn bare(name: impl Into<String>, ty: LogicalType) -> Self {
        Self {
            table: None,
            name: name.into(),
            ty,
        }
    }
    fn new(table: Option<String>, name: impl Into<String>, ty: LogicalType) -> Self {
        Self {
            table,
            name: name.into(),
            ty,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct Scope {
    cols: Vec<BoundCol>,
}

impl Scope {
    fn names(&self) -> Vec<String> {
        self.cols.iter().map(|c| c.name.clone()).collect()
    }
    fn schema(&self) -> Vec<LogicalType> {
        self.cols.iter().map(|c| c.ty.clone()).collect()
    }
    fn find_col(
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
                Some(t) => c
                    .table
                    .as_deref()
                    .is_some_and(|ct| ct.eq_ignore_ascii_case(t)),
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
struct BoundCte {
    name: String,
    plan_id: PlanId,
    scope: Scope,
    is_recursive_ref: bool,
}

struct Binder<'a> {
    catalog: &'a SqlCatalog,
    options: &'a SqlOptions,
    plan: PlanArena,
    ctes: Vec<BoundCte>,
    outer_scopes: Vec<(Scope, Vec<ColId>)>,
    param_names: Vec<String>,
    depth: usize,
}

impl<'a> Binder<'a> {
    #[inline]
    fn dialect(&self) -> EvalDialect {
        self.options.dialect
    }
    fn add(&mut self, op: PlanOp, scope: &Scope) -> PlanId {
        self.plan
            .add_named_node(self.dialect(), op, scope.schema(), scope.names())
    }
    fn enter(&mut self, offset: usize) -> Result<(), SqlError> {
        self.depth += 1;
        if self.depth > self.options.max_depth {
            return Err(SqlError::new(
                offset,
                CompileErrorKind::Depth,
                "maximum SQL bind nesting depth exceeded",
            ));
        }
        Ok(())
    }
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn register_param(&mut self, name: &str) {
        if !self.param_names.iter().any(|p| p == name) {
            self.param_names.push(String::from(name));
        }
    }

    fn bind_stmt(&mut self, stmt: &Stmt) -> Result<(PlanId, Scope), SqlError> {
        self.enter(0)?;
        let res = self.bind_stmt_inner(stmt);
        self.leave();
        res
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
            c.table = Some(String::from(cte_name));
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
                    if *recursive
                        && let Stmt::SetOp {
                            kind: SetOpKind::Union,
                            all,
                            left,
                            right,
                            ..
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
                        self.ctes.push(BoundCte {
                            name: cte.name.clone(),
                            plan_id: rec,
                            scope,
                            is_recursive_ref: false,
                        });
                    } else {
                        let (id, mut scope) = self.bind_stmt(&cte.body)?;
                        Self::apply_cte_aliases(&mut scope, &cte.name, &cte.columns)?;
                        self.ctes.push(BoundCte {
                            name: cte.name.clone(),
                            plan_id: id,
                            scope,
                            is_recursive_ref: false,
                        });
                    }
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
                let mut out_scope = l_scope;
                for (lc, rc) in out_scope.cols.iter_mut().zip(&r_scope.cols) {
                    self.check_strict_str_num(
                        0,
                        &lc.ty,
                        &rc.ty,
                        &alloc::format!("set operation column '{}'", lc.name),
                    )?;
                    lc.ty = unify_types(&lc.ty, &rc.ty);
                }
                let cur = self.add(
                    PlanOp::SetOp {
                        kind: *kind,
                        left: l_id,
                        right: r_id,
                        all: *all,
                    },
                    &out_scope,
                );
                let vis = out_scope.cols.len();
                let cur =
                    self.apply_order_limit(cur, &out_scope, order_by, *limit, *offset, &[], vis)?;
                Ok((cur, out_scope))
            }
            Stmt::Pivot(piv) => self.bind_pivot(piv, None),
            Stmt::Unpivot(unp) => self.bind_unpivot(unp, None),
            Stmt::Describe(inner) => {
                let (input, _) = self.bind_stmt(inner)?;
                let scope = Scope {
                    cols: vec![
                        BoundCol::bare("column_name", LogicalType::Utf8),
                        BoundCol::bare("column_type", LogicalType::Utf8),
                        BoundCol::bare("null", LogicalType::Utf8),
                    ],
                };
                Ok((self.add(PlanOp::Describe { input }, &scope), scope))
            }
            Stmt::Summarize(inner) => {
                let (input, _) = self.bind_stmt(inner)?;
                let scope = Scope {
                    cols: vec![
                        BoundCol::bare("column_name", LogicalType::Utf8),
                        BoundCol::bare("column_type", LogicalType::Utf8),
                        BoundCol::bare("min", LogicalType::Utf8),
                        BoundCol::bare("max", LogicalType::Utf8),
                        BoundCol::bare("approx_unique", LogicalType::Int64),
                        BoundCol::bare("avg", LogicalType::Utf8),
                        BoundCol::bare("count", LogicalType::Int64),
                        BoundCol::bare("null_percentage", LogicalType::Float64),
                    ],
                };
                Ok((self.add(PlanOp::Summarize { input }, &scope), scope))
            }
            Stmt::Explain { analyze, inner } => {
                let (input, _) = self.bind_stmt(inner)?;
                let scope = Scope {
                    cols: vec![BoundCol::bare(
                        if *analyze {
                            "explain_analyze"
                        } else {
                            "explain_plan"
                        },
                        LogicalType::Utf8,
                    )],
                };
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

    fn bind_values(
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

    fn bind_table_ref(&mut self, tbl: &TableRef) -> Result<(PlanId, Scope), SqlError> {
        match tbl {
            TableRef::Table {
                name,
                path,
                alias,
                offset,
            } => {
                if path.is_empty()
                    && let Some(cte) = self
                        .ctes
                        .iter()
                        .rev()
                        .find(|c| c.name.eq_ignore_ascii_case(name))
                        .cloned()
                {
                    let mut scope = cte.scope;
                    let eff = alias.as_deref().unwrap_or(&cte.name);
                    for c in &mut scope.cols {
                        c.table = Some(String::from(eff));
                    }
                    let id = if cte.is_recursive_ref {
                        self.add(PlanOp::CteRef { name: cte.name }, &scope)
                    } else {
                        cte.plan_id
                    };
                    return Ok((id, scope));
                }
                let eff_name = if path.is_empty() {
                    name.clone()
                } else {
                    alloc::format!("{name}.{}", path.join("."))
                };
                let tschema = self
                    .catalog
                    .resolve_table(&eff_name)
                    .or_else(|| self.catalog.resolve_table(name))
                    .ok_or_else(|| {
                        sem(
                            *offset,
                            alloc::format!("table or source '{eff_name}' not found"),
                        )
                    })?;
                let eff_alias = alias
                    .clone()
                    .unwrap_or_else(|| path.last().cloned().unwrap_or_else(|| name.clone()));
                let mut cols: Vec<BoundCol> = tschema
                    .columns
                    .iter()
                    .map(|c| {
                        BoundCol::new(
                            Some(eff_alias.clone()),
                            c.name.clone(),
                            c.logical_type.clone(),
                        )
                    })
                    .collect();
                for vc in self.catalog.virtual_columns() {
                    if !cols.iter().any(|c| c.name.eq_ignore_ascii_case(&vc.name)) {
                        cols.push(BoundCol::new(
                            Some(eff_alias.clone()),
                            vc.name.clone(),
                            vc.logical_type.clone(),
                        ));
                    }
                }
                let scope = Scope { cols };
                let source = if is_primary_placeholder(name) && path.is_empty() {
                    ScanSourceId::Input(0)
                } else {
                    ScanSourceId::Named(eff_name)
                };
                Ok((
                    self.add(
                        PlanOp::Scan {
                            source,
                            projection: None,
                            pushed_predicates: Vec::new(),
                        },
                        &scope,
                    ),
                    scope,
                ))
            }
            TableRef::Subquery {
                query,
                alias,
                col_aliases,
                ..
            } => {
                let (id, mut scope) = self.bind_stmt(query)?;
                for (i, c) in scope.cols.iter_mut().enumerate() {
                    c.table = alias.clone();
                    if let Some(ca) = col_aliases.get(i) {
                        c.name = ca.clone();
                    }
                }
                Ok((id, scope))
            }
            TableRef::Values {
                rows,
                alias,
                col_aliases,
                ..
            } => self.bind_values(rows, alias.as_deref(), col_aliases),
            TableRef::Unnest {
                expr,
                with_ordinality,
                alias,
                col_aliases,
                offset,
            } => {
                let (eid, ty) = self.bind_expr(expr, &Scope::default())?;
                let val_scope = Scope {
                    cols: vec![BoundCol::bare("unnest", ty.clone())],
                };
                let val_id = self.add(
                    PlanOp::Values {
                        rows: vec![vec![eid]],
                    },
                    &val_scope,
                );
                let elem_ty = match ty {
                    LogicalType::List(inner) => *inner,
                    LogicalType::Variant | LogicalType::Null => LogicalType::Variant,
                    _ => return Err(sem(*offset, "UNNEST requires a LIST or VARIANT expression")),
                };
                let scope = Scope {
                    cols: unnest_cols(alias, col_aliases, elem_ty, *with_ordinality),
                };
                Ok((
                    self.add(
                        PlanOp::Unnest {
                            input: val_id,
                            col: 0,
                            with_ordinality: *with_ordinality,
                            outer: false,
                        },
                        &scope,
                    ),
                    scope,
                ))
            }
            TableRef::Embed { lang, body, alias } => {
                let scope = Scope {
                    cols: vec![BoundCol::new(alias.clone(), "value", LogicalType::Variant)],
                };
                Ok((
                    self.add(
                        PlanOp::Embed {
                            input: None,
                            lang: lang.clone(),
                            body: body.clone(),
                        },
                        &scope,
                    ),
                    scope,
                ))
            }
            TableRef::Pivot { stmt, alias } => self.bind_pivot(stmt, alias.as_deref()),
            TableRef::Unpivot { stmt, alias } => self.bind_unpivot(stmt, alias.as_deref()),
            TableRef::Join {
                left,
                right,
                kind,
                natural,
                cross,
                on,
                using,
                offset,
            } => {
                let (l_id, l_scope) = self.bind_table_ref(left)?;
                if let TableRef::Subquery {
                    query,
                    alias,
                    col_aliases,
                    lateral: true,
                } = right.as_ref()
                {
                    self.outer_scopes.push((l_scope.clone(), Vec::new()));
                    let r_res = self.bind_stmt(query);
                    let (_, corr) = self.outer_scopes.pop().unwrap();
                    let (r_id, mut r_scope) = r_res?;
                    for (i, c) in r_scope.cols.iter_mut().enumerate() {
                        c.table = alias.clone();
                        if let Some(ca) = col_aliases.get(i) {
                            c.name = ca.clone();
                        }
                    }
                    return self.bind_dependent_join(
                        l_id,
                        l_scope,
                        r_id,
                        r_scope,
                        *kind,
                        &corr,
                        on.as_ref(),
                    );
                }
                if let TableRef::Unnest {
                    expr,
                    with_ordinality,
                    alias,
                    col_aliases,
                    offset: uoff,
                } = right.as_ref()
                    && expr_refs_scope(expr, &l_scope)
                {
                    if on.is_some()
                        && matches!(kind, JoinKind::Left | JoinKind::Right | JoinKind::Full)
                    {
                        self.outer_scopes.push((l_scope.clone(), Vec::new()));
                        let r_res = self.bind_table_ref(right);
                        let (_, corr) = self.outer_scopes.pop().unwrap();
                        let (r_id, r_scope) = r_res?;
                        return self.bind_dependent_join(
                            l_id,
                            l_scope,
                            r_id,
                            r_scope,
                            *kind,
                            &corr,
                            on.as_ref(),
                        );
                    }
                    let (eid, ty) = self.bind_expr(expr, &l_scope)?;
                    let elem_ty = match &ty {
                        LogicalType::List(inner) => (**inner).clone(),
                        LogicalType::Variant | LogicalType::Null => LogicalType::Variant,
                        _ => {
                            return Err(sem(*uoff, "UNNEST requires a LIST or VARIANT expression"));
                        }
                    };
                    let l_len = l_scope.cols.len();
                    let (u_in, col, temp_col) = match self.plan.exprs().node(eid) {
                        Some(ExprNode::Col(ColId(c))) => (l_id, c as usize, None),
                        _ => {
                            let mut proj: Vec<ExprId> = (0..l_len)
                                .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
                                .collect();
                            proj.push(eid);
                            let mut pre_scope = l_scope.clone();
                            pre_scope.cols.push(BoundCol::bare("_unnest_src", ty));
                            let pid = self.add(
                                PlanOp::Project {
                                    input: l_id,
                                    exprs: proj,
                                },
                                &pre_scope,
                            );
                            (pid, l_len, Some(l_len))
                        }
                    };
                    let u_cols = unnest_cols(alias, col_aliases, elem_ty, *with_ordinality);
                    let mut u_scope = l_scope.clone();
                    if temp_col.is_some() {
                        u_scope
                            .cols
                            .push(BoundCol::bare("_unnest_src", LogicalType::Variant));
                    }
                    u_scope.cols.extend(u_cols.iter().cloned());
                    let mut cur = self.add(
                        PlanOp::Unnest {
                            input: u_in,
                            col,
                            with_ordinality: *with_ordinality,
                            outer: matches!(kind, JoinKind::Left | JoinKind::Full),
                        },
                        &u_scope,
                    );
                    let mut out = l_scope;
                    out.cols.extend(u_cols);
                    if let Some(drop_c) = temp_col {
                        let proj: Vec<ExprId> = (0..u_scope.cols.len())
                            .filter(|&i| i != drop_c)
                            .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
                            .collect();
                        cur = self.add(
                            PlanOp::Project {
                                input: cur,
                                exprs: proj,
                            },
                            &out,
                        );
                    }
                    if let Some(on_e) = on {
                        let (pred, _) = self.bind_expr(on_e, &out)?;
                        cur = self.add(
                            PlanOp::Filter {
                                input: cur,
                                predicate: pred,
                            },
                            &out,
                        );
                    }
                    return Ok((cur, out));
                }

                let (r_id, r_scope) = self.bind_table_ref(right)?;
                let l_len = l_scope.cols.len();
                let mut combined = l_scope.clone();
                combined.cols.extend(r_scope.cols.iter().cloned());
                let (mut lkeys, mut rkeys, mut residual_parts) =
                    (Vec::new(), Vec::new(), Vec::new());

                if *natural {
                    for (li, lc) in l_scope.cols.iter().enumerate() {
                        if let Some(ri) = r_scope.find_col(None, &lc.name, false, *offset)? {
                            lkeys.push(li);
                            rkeys.push(ri);
                        }
                    }
                } else if !using.is_empty() {
                    for u in using {
                        lkeys.push(l_scope.find_col(None, u, false, *offset)?.ok_or_else(
                            || {
                                sem(
                                    *offset,
                                    alloc::format!("USING column '{u}' not found on left side"),
                                )
                            },
                        )?);
                        rkeys.push(r_scope.find_col(None, u, false, *offset)?.ok_or_else(
                            || {
                                sem(
                                    *offset,
                                    alloc::format!("USING column '{u}' not found on right side"),
                                )
                            },
                        )?);
                    }
                } else if let Some(on_e) = on {
                    let (on_id, _) = self.bind_expr(on_e, &combined)?;
                    let mut conjs = Vec::new();
                    split_and_expr(self.plan.exprs(), on_id, &mut conjs);
                    for c in conjs {
                        if let Some(ExprNode::Binary(BinaryOp::Eq, el, er)) =
                            self.plan.exprs().node(c)
                            && let (Some(ExprNode::Col(ColId(cl))), Some(ExprNode::Col(ColId(cr)))) =
                                (self.plan.exprs().node(el), self.plan.exprs().node(er))
                        {
                            let (a, b) = (cl as usize, cr as usize);
                            if a < l_len && b >= l_len {
                                lkeys.push(a);
                                rkeys.push(b - l_len);
                                continue;
                            } else if b < l_len && a >= l_len {
                                lkeys.push(b);
                                rkeys.push(a - l_len);
                                continue;
                            }
                        }
                        residual_parts.push(c);
                    }
                } else if !cross
                    && matches!(kind, JoinKind::Left | JoinKind::Right | JoinKind::Full)
                {
                    return Err(SqlError::new(
                        *offset,
                        CompileErrorKind::Syntax,
                        "OUTER JOIN requires ON or USING clause",
                    ));
                }

                let mut spec = JoinSpec::new(*kind, lkeys, rkeys).with_dialect(self.dialect());
                if !residual_parts.is_empty() {
                    let mut res_id = residual_parts[0];
                    for &p in &residual_parts[1..] {
                        res_id = self.plan.exprs_mut().binary(BinaryOp::And, res_id, p);
                    }
                    let mut ra = ExprArena::new();
                    let rid = ra.import_subtree(self.plan.exprs(), res_id, &mut |c| c);
                    spec = spec.with_residual_arena(ra, rid);
                }
                let out = if matches!(kind, JoinKind::Semi | JoinKind::Anti) {
                    l_scope
                } else {
                    combined
                };
                Ok((
                    self.add(
                        PlanOp::HashJoin {
                            left: l_id,
                            right: r_id,
                            spec,
                        },
                        &out,
                    ),
                    out,
                ))
            }
        }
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
            || sel.order_by.iter().any(|o| expr_contains_agg(&o.expr));
        let (items, eff_order_by) = if has_agg {
            let (agg_id, agg_scope, post_items, post_having, post_order) =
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
            (post_items, post_order)
        } else {
            (expanded, sel.order_by.clone())
        };
        self.bind_post_agg_stages(cur, scope, sel, &items, &eff_order_by)
    }

    #[allow(clippy::type_complexity)]
    fn bind_aggregation(
        &mut self,
        input: PlanId,
        in_scope: &Scope,
        sel: &SelectStmt,
        items: &[AliasedExpr],
    ) -> Result<
        (
            PlanId,
            Scope,
            Vec<AliasedExpr>,
            Option<SqlExpr>,
            Vec<OrderByItem>,
        ),
        SqlError,
    > {
        // `(expr, post_scope_col_name, canonical_ast_key, optional_in_scope_col_idx)`
        let mut group_exprs: Vec<(SqlExpr, String, String, Option<usize>)> = Vec::new();
        let mut gsets: Vec<Vec<usize>> = Vec::new();
        let resolve_in_col = |e: &SqlExpr| -> Option<usize> {
            match &e.kind {
                ExprKind::Ident { name, quoted } => in_scope
                    .find_col(None, name, *quoted, e.offset)
                    .ok()
                    .flatten(),
                ExprKind::CompoundIdent(parts) if parts.len() == 2 => in_scope
                    .find_col(Some(&parts[0].0), &parts[1].0, parts[1].1, e.offset)
                    .ok()
                    .flatten(),
                _ => None,
            }
        };
        let add_ge =
            |e: &SqlExpr, ge: &mut Vec<(SqlExpr, String, String, Option<usize>)>| -> usize {
                let resolved = if let ExprKind::Lit(ScalarValue::Int64(ord)) = e.kind
                    && ord >= 1
                    && (ord as usize) <= items.len()
                {
                    &items[(ord - 1) as usize].0
                } else {
                    e
                };
                let ckey = canonical_expr_key(resolved);
                let col_idx = resolve_in_col(resolved);
                if let Some(pos) = ge
                    .iter()
                    .position(|(_, _, ck, ci)| ck == &ckey || (col_idx.is_some() && *ci == col_idx))
                {
                    return pos;
                }
                let base = infer_expr_name(resolved);
                let gname = if ge.iter().any(|(_, n, _, _)| n.eq_ignore_ascii_case(&base)) {
                    alloc::format!("_grp_{}", ge.len())
                } else {
                    base
                };
                ge.push((resolved.clone(), gname, ckey, col_idx));
                ge.len() - 1
            };

        match &sel.group_by {
            GroupByClause::None => {}
            GroupByClause::All => {
                for (e, _) in items {
                    if !expr_contains_agg(e) {
                        let _ = add_ge(e, &mut group_exprs);
                    }
                }
            }
            GroupByClause::Items(gitems) => {
                for gi in gitems {
                    match gi {
                        GroupByItem::Expr(e) => {
                            let idx = add_ge(e, &mut group_exprs);
                            for s in &mut gsets {
                                if !s.contains(&idx) {
                                    s.push(idx);
                                }
                            }
                        }
                        GroupByItem::Rollup(list) => {
                            let idxs: Vec<usize> =
                                list.iter().map(|e| add_ge(e, &mut group_exprs)).collect();
                            let rsets: Vec<Vec<usize>> =
                                (0..=idxs.len()).rev().map(|l| idxs[..l].to_vec()).collect();
                            gsets = cross_grouping_sets(&gsets, &rsets);
                        }
                        GroupByItem::Cube(list) => {
                            let idxs: Vec<usize> =
                                list.iter().map(|e| add_ge(e, &mut group_exprs)).collect();
                            if idxs.len() > 20 {
                                return Err(sem(0, "CUBE supports at most 20 columns"));
                            }
                            let n = idxs.len();
                            let csets: Vec<Vec<usize>> = (0..(1usize << n))
                                .rev()
                                .map(|m| {
                                    idxs.iter()
                                        .enumerate()
                                        .filter(|(i, _)| (m & (1usize << (n - 1 - i))) != 0)
                                        .map(|(_, &idx)| idx)
                                        .collect()
                                })
                                .collect();
                            gsets = cross_grouping_sets(&gsets, &csets);
                        }
                        GroupByItem::GroupingSets(sets) => {
                            let mapped: Vec<Vec<usize>> = sets
                                .iter()
                                .map(|s| s.iter().map(|e| add_ge(e, &mut group_exprs)).collect())
                                .collect();
                            gsets = cross_grouping_sets(&gsets, &mapped);
                        }
                    }
                }
            }
        }

        // Resolve SELECT aliases inside HAVING before collecting aggregates so `HAVING cnt > 1`
        // collects the underlying aggregate expression as well.
        let having_resolved = sel.having.as_ref().map(|h| {
            expand_select_aliases(h, items, &|name| {
                in_scope
                    .find_col(None, name, false, 0)
                    .ok()
                    .flatten()
                    .is_some()
                    || group_exprs
                        .iter()
                        .any(|(_, gn, _, _)| gn.eq_ignore_ascii_case(name))
            })
        });

        let mut agg_calls = Vec::new();
        for (e, _) in items {
            collect_agg_calls(e, &mut agg_calls);
        }
        if let Some(h) = &having_resolved {
            collect_agg_calls(h, &mut agg_calls);
        }
        for oi in &sel.order_by {
            collect_agg_calls(&oi.expr, &mut agg_calls);
        }

        let (mut pre_exprs, mut pre_cols, mut post_cols, mut gb_cols) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::with_capacity(group_exprs.len()),
        );
        for (ge, gname, _, _) in &group_exprs {
            let (eid, ty) = self.bind_expr(ge, in_scope)?;
            gb_cols.push(pre_exprs.len());
            pre_exprs.push(eid);
            pre_cols.push(BoundCol::bare(gname.clone(), ty.clone()));
            post_cols.push(BoundCol::bare(gname.clone(), ty));
        }

        let mut agg_ops = Vec::with_capacity(agg_calls.len());
        let mut agg_sigs = Vec::with_capacity(agg_calls.len());
        for (ai, call) in agg_calls.iter().enumerate() {
            let lname = call.name.to_ascii_lowercase();
            let (op, out_ty) = if lname == "grouping" {
                let mut mask = 0u64;
                for arg in &call.args {
                    let ak = canonical_expr_key(arg);
                    let ac = resolve_in_col(arg);
                    if let Some(gpos) = group_exprs
                        .iter()
                        .position(|(_, _, ck, ci)| ck == &ak || (ac.is_some() && *ci == ac))
                        && gpos < 64
                    {
                        mask |= 1u64 << gpos;
                    }
                }
                (AggOp::Grouping(mask), LogicalType::Int64)
            } else if lname == "count" && call.star && call.filter.is_none() && !call.distinct {
                (AggOp::CountStar, LogicalType::Int64)
            } else {
                let (arg_eid, arg_ty) = if call.star {
                    (
                        self.plan.exprs_mut().lit_expr(ScalarValue::Int64(1)),
                        LogicalType::Int64,
                    )
                } else {
                    let first = call.args.first().ok_or_else(|| {
                        sem(
                            call.offset,
                            alloc::format!("aggregate '{lname}' requires an argument"),
                        )
                    })?;
                    self.bind_expr(first, in_scope)?
                };
                let eff = if let Some(flt) = &call.filter {
                    let (f_id, _) = self.bind_expr(flt, in_scope)?;
                    self.plan.exprs_mut().case_expr(&[(f_id, arg_eid)], None)
                } else {
                    arg_eid
                };
                let pi = pre_exprs.len();
                pre_exprs.push(eff);
                pre_cols.push(BoundCol::bare(
                    alloc::format!("_agg_in_{ai}"),
                    arg_ty.clone(),
                ));
                let sum_ty = sum_output_type(&arg_ty);
                match (lname.as_str(), call.distinct) {
                    ("count", false) => (AggOp::Count(pi), LogicalType::Int64),
                    ("count", true) => (AggOp::CountDistinct(pi), LogicalType::Int64),
                    ("sum", false) => (AggOp::Sum(pi), sum_ty),
                    ("sum", true) => (AggOp::SumDistinct(pi), sum_ty),
                    ("avg" | "mean", false) => (AggOp::Avg(pi), LogicalType::Float64),
                    ("avg" | "mean", true) => (AggOp::AvgDistinct(pi), LogicalType::Float64),
                    ("min", _) => (AggOp::Min(pi), arg_ty),
                    ("max", _) => (AggOp::Max(pi), arg_ty),
                    ("approx_count_distinct" | "approx_distinct", _) => {
                        (AggOp::ApproxCountDistinct(pi), LogicalType::Int64)
                    }
                    ("approx_quantile" | "approx_percentile", false) => {
                        let q = call
                            .args
                            .get(1)
                            .and_then(extract_const_f64)
                            .ok_or_else(|| {
                                sem(
                                    call.offset,
                                    "APPROX_QUANTILE requires a numeric quantile in [0, 1]",
                                )
                            })?;
                        (AggOp::ApproxQuantile { col: pi, q }, LogicalType::Float64)
                    }
                    ("approx_quantile_rel", false) => (
                        AggOp::ApproxQuantileRel {
                            col: pi,
                            q: call.args.get(1).and_then(extract_const_f64).unwrap_or(0.5),
                            alpha: call.args.get(2).and_then(extract_const_f64).unwrap_or(0.01),
                        },
                        LogicalType::Float64,
                    ),
                    (_, true) => {
                        return Err(sem(
                            call.offset,
                            alloc::format!(
                                "DISTINCT is not supported for aggregate '{}'",
                                call.name
                            ),
                        ));
                    }
                    _ => {
                        return Err(sem(
                            call.offset,
                            alloc::format!("unsupported aggregate '{}'", call.name),
                        ));
                    }
                }
            };
            agg_sigs.push(call.sig_key.clone());
            post_cols.push(BoundCol::bare(call.sig_key.clone(), out_ty));
            agg_ops.push(op);
        }

        let pre_id = if pre_exprs.is_empty() {
            input
        } else {
            self.add(
                PlanOp::Project {
                    input,
                    exprs: pre_exprs,
                },
                &Scope { cols: pre_cols },
            )
        };
        let spec = if gsets.is_empty() {
            AggregateSpec::new(gb_cols, agg_ops)
        } else {
            let mapped = gsets
                .into_iter()
                .map(|s| s.into_iter().map(|i| gb_cols[i]).collect())
                .collect();
            AggregateSpec::with_grouping_sets(gb_cols, agg_ops, mapped)
        };
        let post_scope = Scope { cols: post_cols };
        let agg_id = self.add(
            PlanOp::HashAggregate {
                input: pre_id,
                spec,
            },
            &post_scope,
        );
        let rewrite_post = |expr: &SqlExpr| -> SqlExpr {
            map_sql_expr(expr, &mut |sub| {
                if !expr_contains_agg(sub) {
                    let sk = canonical_expr_key(sub);
                    let sc = resolve_in_col(sub);
                    if let Some((_, gn, _, _)) = group_exprs
                        .iter()
                        .find(|(_, _, ck, ci)| ck == &sk || (sc.is_some() && *ci == sc))
                    {
                        return Some(ident_expr(gn, sub.offset));
                    }
                }
                if let ExprKind::Call {
                    name,
                    args,
                    star,
                    distinct,
                    filter,
                    over: None,
                    ..
                } = &sub.kind
                    && is_agg_name(name)
                {
                    let sig = agg_sig_key(name, *star, *distinct, args, filter.as_deref());
                    if agg_sigs.iter().any(|k| k == &sig) {
                        return Some(ident_expr(&sig, sub.offset));
                    }
                }
                None
            })
        };
        let post_items = items
            .iter()
            .map(|(e, alias)| {
                (
                    rewrite_post(e),
                    alias.clone().or_else(|| Some(infer_expr_name(e))),
                )
            })
            .collect();
        let post_having = having_resolved.as_ref().map(&rewrite_post);
        let post_order = sel
            .order_by
            .iter()
            .map(|oi| OrderByItem {
                expr: rewrite_post(&oi.expr),
                descending: oi.descending,
                nulls_first: oi.nulls_first,
            })
            .collect();
        Ok((agg_id, post_scope, post_items, post_having, post_order))
    }

    fn bind_post_agg_stages(
        &mut self,
        mut cur: PlanId,
        mut scope: Scope,
        sel: &SelectStmt,
        items: &[(SqlExpr, Option<String>)],
        order_by: &[OrderByItem],
    ) -> Result<(PlanId, Scope), SqlError> {
        // Resolve SELECT aliases in QUALIFY (e.g. `QUALIFY rn = 1`) before collecting window calls.
        let qualify_resolved = sel.qualify.as_ref().map(|q| {
            expand_select_aliases(q, items, &|name| {
                scope
                    .find_col(None, name, false, 0)
                    .ok()
                    .flatten()
                    .is_some()
            })
        });

        let mut win_calls = Vec::new();
        for (e, _) in items {
            collect_win_calls(e, &sel.windows, &mut win_calls)?;
        }
        if let Some(q) = &qualify_resolved {
            collect_win_calls(q, &sel.windows, &mut win_calls)?;
        }
        let mut win_map: Vec<(String, String)> = Vec::new();
        for (wi, wc) in win_calls.iter().enumerate() {
            let clause = &wc.over;
            let (mut extra_exprs, mut extra_cols) = (Vec::new(), Vec::new());
            let mut plan_tmp = core::mem::take(&mut self.plan);
            let mut part_cols = Vec::with_capacity(clause.partition_by.len());
            for pe in &clause.partition_by {
                let (eid, ty) = self.bind_expr_into(pe, &scope, &mut plan_tmp)?;
                part_cols.push(materialize_col(
                    &plan_tmp,
                    eid,
                    ty,
                    &scope,
                    &mut extra_exprs,
                    &mut extra_cols,
                ));
            }
            let mut order_keys = Vec::with_capacity(clause.order_by.len());
            for oi in &clause.order_by {
                let (eid, ty) = self.bind_expr_into(&oi.expr, &scope, &mut plan_tmp)?;
                let col = materialize_col(
                    &plan_tmp,
                    eid,
                    ty,
                    &scope,
                    &mut extra_exprs,
                    &mut extra_cols,
                );
                order_keys.push(SortKey {
                    col,
                    descending: oi.descending,
                    nulls_first: oi.nulls_first.unwrap_or(oi.descending),
                });
            }
            let (win_op, win_ty) =
                self.build_window_op(wc, &scope, &mut plan_tmp, &mut extra_exprs, &mut extra_cols)?;
            self.plan = plan_tmp;

            if !extra_exprs.is_empty() {
                let mut proj: Vec<ExprId> = (0..scope.cols.len())
                    .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
                    .collect();
                proj.extend(extra_exprs);
                scope.cols.extend(extra_cols);
                cur = self.add(
                    PlanOp::Project {
                        input: cur,
                        exprs: proj,
                    },
                    &scope,
                );
            }
            let frame = match clause.frame {
                Some(f) => WindowFrame::new(f.kind, f.start, f.end).with_exclude(f.exclude),
                None if order_keys.is_empty() => WindowFrame::new(
                    FrameKind::Rows,
                    FrameBound::UnboundedPreceding,
                    FrameBound::UnboundedFollowing,
                ),
                None => WindowFrame::default(),
            };
            let wname = alloc::format!("_win_{wi}");
            scope.cols.push(BoundCol::bare(wname.clone(), win_ty));
            cur = self.add(
                PlanOp::Window {
                    input: cur,
                    spec: WindowSpec::new(part_cols, order_keys, frame, vec![win_op]),
                },
                &scope,
            );
            win_map.push((wc.sig_key.clone(), wname));
        }

        if let Some(q) = &qualify_resolved {
            let (predicate, _) =
                self.bind_expr(&rewrite_win_expr(q, &sel.windows, &win_map), &scope)?;
            cur = self.add(
                PlanOp::Filter {
                    input: cur,
                    predicate,
                },
                &scope,
            );
        }

        let (mut proj_exprs, mut out_cols) = (
            Vec::with_capacity(items.len()),
            Vec::with_capacity(items.len()),
        );
        for (e, alias) in items {
            let (eid, ty) = self.bind_expr(&rewrite_win_expr(e, &sel.windows, &win_map), &scope)?;
            proj_exprs.push(eid);
            out_cols.push(BoundCol::bare(
                alias.clone().unwrap_or_else(|| infer_expr_name(e)),
                ty,
            ));
        }
        let visible_count = proj_exprs.len();
        let visible_scope = Scope {
            cols: out_cols.clone(),
        };
        let mut hidden_order_cols: Vec<Option<usize>> = Vec::with_capacity(order_by.len());
        let mut has_hidden = false;
        for oi in order_by {
            if matches!(oi.expr.kind, ExprKind::Lit(ScalarValue::Int64(_))) {
                hidden_order_cols.push(None);
                continue;
            }
            if self.bind_expr_probe(&oi.expr, &visible_scope).is_ok() {
                hidden_order_cols.push(None);
                continue;
            }
            if matches!(sel.distinct, DistinctClause::All) {
                return Err(sem(
                    oi.expr.offset,
                    "for SELECT DISTINCT, ORDER BY expressions must appear in select list",
                ));
            }
            if let Ok((eid, ty)) =
                self.bind_expr(&rewrite_win_expr(&oi.expr, &sel.windows, &win_map), &scope)
            {
                let idx = proj_exprs.len();
                proj_exprs.push(eid);
                out_cols.push(BoundCol::bare(alloc::format!("_ord_{idx}"), ty));
                hidden_order_cols.push(Some(idx));
                has_hidden = true;
            } else {
                hidden_order_cols.push(None);
            }
        }

        // Materialize non-column DISTINCT ON expressions as hidden projected columns.
        let distinct_on_cols = if let DistinctClause::On(exprs) = &sel.distinct {
            let mut on_cols = Vec::with_capacity(exprs.len());
            for e in exprs {
                let cur_out_scope = Scope {
                    cols: out_cols.clone(),
                };
                if let Ok((eid, _)) = self.bind_expr(e, &cur_out_scope)
                    && let Some(ExprNode::Col(ColId(c))) = self.plan.exprs().node(eid)
                {
                    on_cols.push(c as usize);
                } else {
                    let (eid, ty) =
                        self.bind_expr(&rewrite_win_expr(e, &sel.windows, &win_map), &scope)?;
                    let idx = proj_exprs.len();
                    proj_exprs.push(eid);
                    out_cols.push(BoundCol::bare(alloc::format!("_don_{idx}"), ty));
                    on_cols.push(idx);
                    has_hidden = true;
                }
            }
            Some(on_cols)
        } else {
            None
        };

        let proj_scope = Scope {
            cols: out_cols.clone(),
        };
        cur = self.add(
            PlanOp::Project {
                input: cur,
                exprs: proj_exprs,
            },
            &proj_scope,
        );

        match &sel.distinct {
            DistinctClause::None => {
                cur = self.apply_order_limit(
                    cur,
                    &proj_scope,
                    order_by,
                    sel.limit,
                    sel.offset,
                    &hidden_order_cols,
                    visible_count,
                )?;
            }
            DistinctClause::All => {
                cur = self.add(
                    PlanOp::Distinct {
                        input: cur,
                        on_cols: Vec::new(),
                    },
                    &proj_scope,
                );
                cur = self.apply_order_limit(
                    cur,
                    &proj_scope,
                    order_by,
                    sel.limit,
                    sel.offset,
                    &hidden_order_cols,
                    visible_count,
                )?;
            }
            DistinctClause::On(_) => {
                // Sort BEFORE Distinct { on_cols } so each key retains its first row in ORDER BY order,
                // then apply LIMIT/OFFSET afterwards.
                if !order_by.is_empty() {
                    cur = self.apply_order_limit(
                        cur,
                        &proj_scope,
                        order_by,
                        None,
                        0,
                        &hidden_order_cols,
                        visible_count,
                    )?;
                }
                cur = self.add(
                    PlanOp::Distinct {
                        input: cur,
                        on_cols: distinct_on_cols.unwrap_or_default(),
                    },
                    &proj_scope,
                );
                if sel.limit.is_some() || sel.offset > 0 {
                    cur = self.add(
                        PlanOp::Limit {
                            input: cur,
                            limit: sel.limit,
                            offset: sel.offset,
                        },
                        &proj_scope,
                    );
                }
            }
        }

        if has_hidden {
            let trimmed = Scope {
                cols: out_cols[..visible_count].to_vec(),
            };
            let exprs = (0..visible_count)
                .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
                .collect();
            cur = self.add(PlanOp::Project { input: cur, exprs }, &trimmed);
            Ok((cur, trimmed))
        } else {
            Ok((cur, proj_scope))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_order_limit(
        &mut self,
        mut cur: PlanId,
        scope: &Scope,
        order_by: &[OrderByItem],
        limit: Option<usize>,
        offset: usize,
        hidden_order_cols: &[Option<usize>],
        visible_count: usize,
    ) -> Result<PlanId, SqlError> {
        if !order_by.is_empty() {
            let (mut keys, mut extra_exprs, mut extra_cols) =
                (Vec::with_capacity(order_by.len()), Vec::new(), Vec::new());
            for (oi_idx, oi) in order_by.iter().enumerate() {
                let col = if let ExprKind::Lit(ScalarValue::Int64(ord)) = oi.expr.kind {
                    if ord < 1 || (ord as usize) > visible_count {
                        return Err(sem(
                            oi.expr.offset,
                            alloc::format!(
                                "ORDER BY position {ord} is not in select list (1..={visible_count})"
                            ),
                        ));
                    }
                    (ord - 1) as usize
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
            let mut work = scope.clone();
            if !extra_exprs.is_empty() {
                let mut proj: Vec<ExprId> = (0..scope.cols.len())
                    .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
                    .collect();
                proj.extend(extra_exprs);
                work.cols.extend(extra_cols);
                cur = self.add(
                    PlanOp::Project {
                        input: cur,
                        exprs: proj,
                    },
                    &work,
                );
            }
            if let Some(lim) = limit
                && offset == 0
            {
                cur = self.add(
                    PlanOp::TopK {
                        input: cur,
                        keys,
                        limit: lim,
                    },
                    &work,
                );
            } else {
                cur = self.add(PlanOp::Sort { input: cur, keys }, &work);
                if limit.is_some() || offset > 0 {
                    cur = self.add(
                        PlanOp::Limit {
                            input: cur,
                            limit,
                            offset,
                        },
                        &work,
                    );
                }
            }
            if work.cols.len() > scope.cols.len() {
                let exprs = (0..scope.cols.len())
                    .map(|c| self.plan.exprs_mut().col(ColId(c as u32)))
                    .collect();
                cur = self.add(PlanOp::Project { input: cur, exprs }, scope);
            }
            return Ok(cur);
        }
        if limit.is_some() || offset > 0 {
            cur = self.add(
                PlanOp::Limit {
                    input: cur,
                    limit,
                    offset,
                },
                scope,
            );
        }
        Ok(cur)
    }

    fn bind_pivot(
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
                let sum_ty = sum_output_type(&arg_ty);
                match (lname.as_str(), *distinct) {
                    ("count", false) => (AggOp::Count(c), LogicalType::Int64),
                    ("count", true) => (AggOp::CountDistinct(c), LogicalType::Int64),
                    ("sum", false) => (AggOp::Sum(c), sum_ty),
                    ("sum", true) => (AggOp::SumDistinct(c), sum_ty),
                    ("avg", false) => (AggOp::Avg(c), LogicalType::Float64),
                    ("avg", true) => (AggOp::AvgDistinct(c), LogicalType::Float64),
                    ("min", _) => (AggOp::Min(c), arg_ty),
                    ("max", _) => (AggOp::Max(c), arg_ty),
                    _ => {
                        return Err(sem(
                            ae.offset,
                            alloc::format!("unsupported PIVOT aggregate '{name}'"),
                        ));
                    }
                }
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

    fn bind_unpivot(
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

    fn build_window_op(
        &mut self,
        wc: &WinCallInfo,
        scope: &Scope,
        plan: &mut PlanArena,
        extra_exprs: &mut Vec<ExprId>,
        extra_cols: &mut Vec<BoundCol>,
    ) -> Result<(WindowOp, LogicalType), SqlError> {
        let lname = wc.name.to_ascii_lowercase();
        let mut first_arg_col = || -> Result<(usize, LogicalType), SqlError> {
            let arg = wc.args.first().ok_or_else(|| {
                sem(
                    wc.offset,
                    alloc::format!("window function '{}' requires an argument", wc.name),
                )
            })?;
            let (eid, ty) = self.bind_expr_into(arg, scope, plan)?;
            let idx = materialize_col(plan, eid, ty.clone(), scope, extra_exprs, extra_cols);
            Ok((idx, ty))
        };
        Ok(match lname.as_str() {
            "row_number" => (WindowOp::RowNumber, LogicalType::Int64),
            "rank" => (WindowOp::Rank, LogicalType::Int64),
            "dense_rank" => (WindowOp::DenseRank, LogicalType::Int64),
            "count" if wc.star => (WindowOp::CountStar, LogicalType::Int64),
            "count" => (WindowOp::Count(first_arg_col()?.0), LogicalType::Int64),
            "sum" => {
                let (c, ty) = first_arg_col()?;
                let out = if matches!(ty, LogicalType::Int32 | LogicalType::Int64) {
                    LogicalType::Int64
                } else {
                    LogicalType::Float64
                };
                (WindowOp::Sum(c), out)
            }
            "avg" => (WindowOp::Avg(first_arg_col()?.0), LogicalType::Float64),
            "min" => {
                let (c, ty) = first_arg_col()?;
                (WindowOp::Min(c), ty)
            }
            "max" => {
                let (c, ty) = first_arg_col()?;
                (WindowOp::Max(c), ty)
            }
            "first_value" => {
                let (col, ty) = first_arg_col()?;
                (
                    WindowOp::FirstValue {
                        col,
                        null_treatment: wc.null_treatment,
                    },
                    ty,
                )
            }
            "last_value" => {
                let (col, ty) = first_arg_col()?;
                (
                    WindowOp::LastValue {
                        col,
                        null_treatment: wc.null_treatment,
                    },
                    ty,
                )
            }
            "nth_value" => {
                let (col, ty) = first_arg_col()?;
                let n = wc
                    .args
                    .get(1)
                    .and_then(extract_const_i64)
                    .unwrap_or(1)
                    .max(0) as usize;
                (
                    WindowOp::NthValue {
                        col,
                        n,
                        null_treatment: wc.null_treatment,
                    },
                    ty,
                )
            }
            "lag" | "lead" => {
                let (col, ty) = first_arg_col()?;
                let offset = wc
                    .args
                    .get(1)
                    .and_then(extract_const_i64)
                    .unwrap_or(1)
                    .max(0) as usize;
                let default = wc.args.get(2).and_then(|e| match &e.kind {
                    ExprKind::Lit(v) => Some(v.clone()),
                    _ => None,
                });
                let op = if lname == "lag" {
                    WindowOp::Lag {
                        col,
                        offset,
                        default,
                        null_treatment: wc.null_treatment,
                    }
                } else {
                    WindowOp::Lead {
                        col,
                        offset,
                        default,
                        null_treatment: wc.null_treatment,
                    }
                };
                (op, ty)
            }
            _ => {
                return Err(sem(
                    wc.offset,
                    alloc::format!("unsupported window function '{}'", wc.name),
                ));
            }
        })
    }

    // ========================================================================
    // Expression Binding
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn bind_dependent_join(
        &mut self,
        left: PlanId,
        mut out_scope: Scope,
        right: PlanId,
        r_scope: Scope,
        kind: JoinKind,
        corr: &[ColId],
        on: Option<&SqlExpr>,
    ) -> Result<(PlanId, Scope), SqlError> {
        out_scope.cols.extend(r_scope.cols);
        let residual = on
            .map(|on_e| self.bind_expr(on_e, &out_scope).map(|(e, _)| e))
            .transpose()?;
        let dj = self.add(
            PlanOp::DependentJoin {
                left,
                right,
                kind,
                correlated_cols: corr.iter().map(|c| c.0 as usize).collect(),
                residual,
                agg_null_defaults: Vec::new(),
            },
            &out_scope,
        );
        Ok((dj, out_scope))
    }

    fn check_strict_str_num(
        &self,
        offset: usize,
        lhs: &LogicalType,
        rhs: &LogicalType,
        ctx: &str,
    ) -> Result<(), SqlError> {
        if self.options.strict_string_number_cmp && is_string_vs_number(lhs, rhs) {
            return Err(sem(
                offset,
                alloc::format!(
                    "cannot compare or combine string (VARCHAR) and number in {ctx} without explicit CAST"
                ),
            ));
        }
        Ok(())
    }

    fn bind_expr_probe(&mut self, expr: &SqlExpr, scope: &Scope) -> Result<(), SqlError> {
        self.bind_expr_into(expr, scope, &mut PlanArena::new())
            .map(|_| ())
    }
    fn bind_expr(
        &mut self,
        expr: &SqlExpr,
        scope: &Scope,
    ) -> Result<(ExprId, LogicalType), SqlError> {
        let mut plan_tmp = core::mem::take(&mut self.plan);
        let res = self.bind_expr_into(expr, scope, &mut plan_tmp);
        self.plan = plan_tmp;
        res
    }
    fn bind_expr_into(
        &mut self,
        expr: &SqlExpr,
        scope: &Scope,
        plan: &mut PlanArena,
    ) -> Result<(ExprId, LogicalType), SqlError> {
        self.enter(expr.offset)?;
        let res = self.bind_expr_inner(expr, scope, plan);
        self.leave();
        res
    }

    fn bind_expr_inner(
        &mut self,
        expr: &SqlExpr,
        scope: &Scope,
        plan: &mut PlanArena,
    ) -> Result<(ExprId, LogicalType), SqlError> {
        match &expr.kind {
            ExprKind::Lit(v) => Ok((plan.exprs_mut().lit_expr(v.clone()), scalar_type(v))),
            ExprKind::Interval(iv) => Ok((plan.exprs_mut().interval_expr(*iv), LogicalType::Null)),
            ExprKind::Param(name) => {
                self.register_param(name);
                Ok((plan.exprs_mut().param_expr(name), LogicalType::Variant))
            }
            ExprKind::Ident { name, quoted } => {
                self.resolve_col_ref(None, name, *quoted, expr.offset, scope, plan)
            }
            ExprKind::CompoundIdent(parts) => {
                if parts.len() == 2 {
                    match self.resolve_col_ref(
                        Some(&parts[0].0),
                        &parts[1].0,
                        parts[1].1,
                        expr.offset,
                        scope,
                        plan,
                    ) {
                        Ok(found) => return Ok(found),
                        Err(e) if e.message.starts_with("ambiguous") => return Err(e),
                        Err(_) => {}
                    }
                }
                let (base_id, _) =
                    self.resolve_col_ref(None, &parts[0].0, parts[0].1, expr.offset, scope, plan)?;
                let syms: Vec<_> = parts[1..]
                    .iter()
                    .map(|(s, _)| plan.exprs_mut().intern_sym(s))
                    .collect();
                Ok((
                    plan.exprs_mut().path_get(base_id, &syms),
                    LogicalType::Variant,
                ))
            }
            ExprKind::Unary { op, arg } => {
                let (a, aty) = self.bind_expr_into(arg, scope, plan)?;
                let out_ty = if *op == UnaryOp::Neg {
                    aty
                } else {
                    LogicalType::Bool
                };
                Ok((plan.exprs_mut().unary(*op, a), out_ty))
            }
            ExprKind::Concat(lhs, rhs) => {
                let mut flat = Vec::new();
                collect_concat_parts(lhs, &mut flat);
                collect_concat_parts(rhs, &mut flat);
                let mut bound = Vec::with_capacity(flat.len());
                for part in flat {
                    bound.push(self.bind_expr_into(part, scope, plan)?.0);
                }
                Ok((
                    plan.exprs_mut().call(BuiltinId::ConcatStrict, &bound),
                    LogicalType::Utf8,
                ))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                if matches!(op, BinaryOp::Add | BinaryOp::Sub)
                    && let ExprKind::Interval(iv) = rhs.kind
                {
                    let (l, lty) = self.bind_expr_into(lhs, scope, plan)?;
                    let (r, _) = self.bind_expr_into(rhs, scope, plan)?;
                    let bi = if *op == BinaryOp::Add {
                        BuiltinId::IntervalAdd
                    } else {
                        BuiltinId::IntervalSub
                    };
                    let ty = if unwrap_dict(&lty) == &LogicalType::Date32 && iv.nanos == 0 {
                        LogicalType::Date32
                    } else {
                        LogicalType::Timestamp64 {
                            unit: TimeUnit::Microsecond,
                            tz_id: 0,
                        }
                    };
                    return Ok((plan.exprs_mut().call(bi, &[l, r]), ty));
                }
                let (l, lty) = self.bind_expr_into(lhs, scope, plan)?;
                let (r, rty) = self.bind_expr_into(rhs, scope, plan)?;
                if op.to_cmp_op().is_some()
                    || matches!(
                        op,
                        BinaryOp::Add
                            | BinaryOp::Sub
                            | BinaryOp::Mul
                            | BinaryOp::Div
                            | BinaryOp::Mod
                    )
                {
                    self.check_strict_str_num(
                        expr.offset,
                        &lty,
                        &rty,
                        &alloc::format!("{op:?} ({lty:?}/{rty:?})"),
                    )?;
                }
                let ty = if op.to_cmp_op().is_some() || matches!(op, BinaryOp::And | BinaryOp::Or) {
                    LogicalType::Bool
                } else {
                    unify_types(&lty, &rty)
                };
                Ok((plan.exprs_mut().binary(*op, l, r), ty))
            }
            ExprKind::IsDistinctFrom { lhs, rhs, negated } => {
                let (l, lty) = self.bind_expr_into(lhs, scope, plan)?;
                let (r, rty) = self.bind_expr_into(rhs, scope, plan)?;
                self.check_strict_str_num(expr.offset, &lty, &rty, "IS DISTINCT FROM")?;
                Ok((
                    plan.exprs_mut().is_distinct_from(l, r, *negated),
                    LogicalType::Bool,
                ))
            }
            ExprKind::Between {
                arg,
                lo,
                hi,
                negated,
            } => {
                let (a, aty) = self.bind_expr_into(arg, scope, plan)?;
                let (l, lty) = self.bind_expr_into(lo, scope, plan)?;
                let (h, hty) = self.bind_expr_into(hi, scope, plan)?;
                self.check_strict_str_num(expr.offset, &aty, &lty, "BETWEEN")?;
                self.check_strict_str_num(expr.offset, &aty, &hty, "BETWEEN")?;
                let mut id = plan.exprs_mut().between(a, l, h, true, true);
                if *negated {
                    id = plan.exprs_mut().unary(UnaryOp::Not, id);
                }
                Ok((id, LogicalType::Bool))
            }
            ExprKind::InList { arg, list, negated } => {
                let (a, aty) = self.bind_expr_into(arg, scope, plan)?;
                let mut items = Vec::with_capacity(list.len());
                for item in list {
                    let (iid, ity) = self.bind_expr_into(item, scope, plan)?;
                    self.check_strict_str_num(expr.offset, &aty, &ity, "IN list")?;
                    items.push(iid);
                }
                let mut id = plan.exprs_mut().in_list(a, &items);
                if *negated {
                    id = plan.exprs_mut().unary(UnaryOp::Not, id);
                }
                Ok((id, LogicalType::Bool))
            }
            ExprKind::Like {
                arg,
                pattern,
                escape,
                ilike,
                negated,
            } => {
                let bi = if *ilike {
                    BuiltinId::ILike
                } else {
                    BuiltinId::Like
                };
                self.bind_pattern_pred(bi, arg, pattern, escape.as_deref(), *negated, scope, plan)
            }
            ExprKind::SimilarTo {
                arg,
                pattern,
                escape,
                negated,
            } => self.bind_pattern_pred(
                BuiltinId::SimilarTo,
                arg,
                pattern,
                escape.as_deref(),
                *negated,
                scope,
                plan,
            ),
            ExprKind::Cast { arg, to, try_cast } => {
                let (a, _) = self.bind_expr_into(arg, scope, plan)?;
                let id = if *try_cast {
                    plan.exprs_mut().try_cast(a, to.clone())
                } else {
                    plan.exprs_mut().cast(a, to.clone())
                };
                Ok((id, to.clone()))
            }
            ExprKind::Case {
                operand,
                when_then,
                else_expr,
            } => {
                let op_b = match operand {
                    Some(e) => Some(self.bind_expr_into(e, scope, plan)?),
                    None => None,
                };
                let (mut pairs, mut res_ty) =
                    (Vec::with_capacity(when_then.len()), LogicalType::Null);
                for (w, t) in when_then {
                    let (wid, wty) = self.bind_expr_into(w, scope, plan)?;
                    let cond = match &op_b {
                        Some((o, oty)) => {
                            self.check_strict_str_num(w.offset, oty, &wty, "CASE")?;
                            plan.exprs_mut().binary(BinaryOp::Eq, *o, wid)
                        }
                        None => wid,
                    };
                    let (tid, tty) = self.bind_expr_into(t, scope, plan)?;
                    res_ty = unify_types(&res_ty, &tty);
                    pairs.push((cond, tid));
                }
                let else_id = match else_expr {
                    Some(e) => {
                        let (eid, ety) = self.bind_expr_into(e, scope, plan)?;
                        res_ty = unify_types(&res_ty, &ety);
                        Some(eid)
                    }
                    None => None,
                };
                Ok((plan.exprs_mut().case_expr(&pairs, else_id), res_ty))
            }
            ExprKind::Extract { field, arg } => {
                let flit = plan
                    .exprs_mut()
                    .lit_expr(ScalarValue::Utf8(field.to_ascii_lowercase()));
                let (a, _) = self.bind_expr_into(arg, scope, plan)?;
                let ty = if field.eq_ignore_ascii_case("epoch") {
                    LogicalType::Float64
                } else {
                    LogicalType::Int64
                };
                Ok((plan.exprs_mut().call(BuiltinId::Extract, &[flit, a]), ty))
            }
            ExprKind::Call { name, args, .. } => {
                let bi = BuiltinId::from_name(name).ok_or_else(|| {
                    sem(expr.offset, alloc::format!("unknown SQL function '{name}'"))
                })?;
                let (mut bound, mut tys) = (
                    Vec::with_capacity(args.len()),
                    Vec::with_capacity(args.len()),
                );
                for a in args {
                    let (id, ty) = self.bind_expr_into(a, scope, plan)?;
                    bound.push(id);
                    tys.push(ty);
                }
                Ok((
                    plan.exprs_mut().call(bi, &bound),
                    infer_sql_builtin_type(bi, &tys, args),
                ))
            }
            ExprKind::ListLit(items) => {
                let (vals, elem_ty) = eval_const_list_items(items)?;
                Ok((
                    plan.exprs_mut().lit_expr(ScalarValue::List(vals)),
                    LogicalType::List(Box::new(elem_ty)),
                ))
            }
            ExprKind::Subquery(q) => {
                let (plan_id, sub_scope, outer_cols) =
                    self.bind_subquery_in_plan(q, scope, plan)?;
                let ty = sub_scope
                    .cols
                    .first()
                    .map_or(LogicalType::Null, |c| c.ty.clone());
                Ok((
                    plan.exprs_mut().subquery_expr(SubqueryExpr {
                        kind: SubqueryKind::Scalar,
                        plan_id,
                        outer_cols,
                    }),
                    ty,
                ))
            }
            ExprKind::Exists { negated, query } => {
                let (plan_id, _, outer_cols) = self.bind_subquery_in_plan(query, scope, plan)?;
                Ok((
                    plan.exprs_mut().subquery_expr(SubqueryExpr {
                        kind: SubqueryKind::Exists { negated: *negated },
                        plan_id,
                        outer_cols,
                    }),
                    LogicalType::Bool,
                ))
            }
            ExprKind::InSubquery {
                arg,
                query,
                negated,
            } => {
                let (expr_id, aty) = self.bind_expr_into(arg, scope, plan)?;
                let (plan_id, sub_scope, outer_cols) =
                    self.bind_subquery_in_plan(query, scope, plan)?;
                if let Some(sc) = sub_scope.cols.first() {
                    self.check_strict_str_num(expr.offset, &aty, &sc.ty, "IN subquery")?;
                }
                Ok((
                    plan.exprs_mut().subquery_expr(SubqueryExpr {
                        kind: SubqueryKind::In {
                            expr: expr_id,
                            negated: *negated,
                        },
                        plan_id,
                        outer_cols,
                    }),
                    LogicalType::Bool,
                ))
            }
            ExprKind::Quantified {
                lhs,
                op,
                all,
                query,
            } => {
                let (expr_id, lty) = self.bind_expr_into(lhs, scope, plan)?;
                let (plan_id, sub_scope, outer_cols) =
                    self.bind_subquery_in_plan(query, scope, plan)?;
                if let Some(sc) = sub_scope.cols.first() {
                    self.check_strict_str_num(expr.offset, &lty, &sc.ty, "quantified subquery")?;
                }
                Ok((
                    plan.exprs_mut().subquery_expr(SubqueryExpr {
                        kind: SubqueryKind::Quantified {
                            op: *op,
                            expr: expr_id,
                            all: *all,
                        },
                        plan_id,
                        outer_cols,
                    }),
                    LogicalType::Bool,
                ))
            }
            ExprKind::Embed { lang, body } => {
                let eid = plan.add_named_node(
                    self.dialect(),
                    PlanOp::Embed {
                        input: None,
                        lang: lang.clone(),
                        body: body.clone(),
                    },
                    vec![LogicalType::Variant],
                    vec![String::from("embed")],
                );
                Ok((
                    plan.exprs_mut().subquery_expr(SubqueryExpr {
                        kind: SubqueryKind::Scalar,
                        plan_id: eid,
                        outer_cols: Vec::new(),
                    }),
                    LogicalType::Variant,
                ))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_pattern_pred(
        &mut self,
        bi: BuiltinId,
        arg: &SqlExpr,
        pattern: &SqlExpr,
        escape: Option<&SqlExpr>,
        negated: bool,
        scope: &Scope,
        plan: &mut PlanArena,
    ) -> Result<(ExprId, LogicalType), SqlError> {
        let mut args = vec![
            self.bind_expr_into(arg, scope, plan)?.0,
            self.bind_expr_into(pattern, scope, plan)?.0,
        ];
        if let Some(esc) = escape {
            args.push(self.bind_expr_into(esc, scope, plan)?.0);
        }
        let mut id = plan.exprs_mut().call(bi, &args);
        if negated {
            id = plan.exprs_mut().unary(UnaryOp::Not, id);
        }
        Ok((id, LogicalType::Bool))
    }

    fn bind_subquery_in_plan(
        &mut self,
        query: &Stmt,
        outer_scope: &Scope,
        plan: &mut PlanArena,
    ) -> Result<(PlanId, Scope, Vec<ColId>), SqlError> {
        self.plan = core::mem::take(plan);
        self.outer_scopes.push((outer_scope.clone(), Vec::new()));
        let res = self.bind_stmt(query);
        let (_, corr) = self.outer_scopes.pop().unwrap();
        *plan = core::mem::take(&mut self.plan);
        let (sub_id, sub_scope) = res?;
        Ok((sub_id, sub_scope, corr))
    }

    fn resolve_col_ref(
        &mut self,
        table: Option<&str>,
        name: &str,
        quoted: bool,
        offset: usize,
        scope: &Scope,
        plan: &mut PlanArena,
    ) -> Result<(ExprId, LogicalType), SqlError> {
        if let Some(idx) = scope.find_col(table, name, quoted, offset)? {
            return Ok((
                plan.exprs_mut().col(ColId(idx as u32)),
                scope.cols[idx].ty.clone(),
            ));
        }
        for (rev_i, (outer, corr_list)) in self.outer_scopes.iter_mut().rev().enumerate() {
            if let Some(idx) = outer.find_col(table, name, quoted, offset)? {
                let cid = ColId(idx as u32);
                if !corr_list.contains(&cid) {
                    corr_list.push(cid);
                }
                return Ok((
                    plan.exprs_mut().outer_col(rev_i as u32, cid),
                    outer.cols[idx].ty.clone(),
                ));
            }
        }
        if self.options.null_missing_columns {
            return Ok((
                plan.exprs_mut().lit_expr(ScalarValue::Null),
                LogicalType::Null,
            ));
        }
        let avail: Vec<&str> = scope.cols.iter().map(|c| c.name.as_str()).collect();
        let qual = match table {
            Some(t) => alloc::format!("{t}.{name}"),
            None => String::from(name),
        };
        Err(sem(
            offset,
            alloc::format!(
                "column '{qual}' not found (available: [{}]); enable null_missing_columns to evaluate missing columns as NULL",
                avail.join(", ")
            ),
        ))
    }
}

// ============================================================================
// Pure AST / Type Helpers (Single Unified Walker + Rewriter)
// ============================================================================

fn materialize_col(
    plan: &PlanArena,
    eid: ExprId,
    ty: LogicalType,
    scope: &Scope,
    extra_exprs: &mut Vec<ExprId>,
    extra_cols: &mut Vec<BoundCol>,
) -> usize {
    if let Some(ExprNode::Col(ColId(c))) = plan.exprs().node(eid) {
        return c as usize;
    }
    let idx = scope.cols.len() + extra_exprs.len();
    extra_exprs.push(eid);
    extra_cols.push(BoundCol::bare(alloc::format!("_tmp_{idx}"), ty));
    idx
}

fn expand_select_items(items: &[SelectItem], scope: &Scope) -> Vec<(SqlExpr, Option<String>)> {
    let mut out = Vec::new();
    for item in items {
        match item {
            SelectItem::Expr { expr, alias } => out.push((expr.clone(), alias.clone())),
            SelectItem::Wildcard {
                table,
                exclude,
                replace,
            } => {
                for c in &scope.cols {
                    if let Some(t) = table
                        && !c
                            .table
                            .as_deref()
                            .is_some_and(|ct| ct.eq_ignore_ascii_case(t))
                    {
                        continue;
                    }
                    if exclude.iter().any(|ex| ex.eq_ignore_ascii_case(&c.name)) {
                        continue;
                    }
                    if let Some((re, rn)) = replace
                        .iter()
                        .find(|(_, rn)| rn.eq_ignore_ascii_case(&c.name))
                    {
                        out.push((re.clone(), Some(rn.clone())));
                    } else {
                        let kind = match &c.table {
                            Some(t) => ExprKind::CompoundIdent(vec![
                                (t.clone(), false),
                                (c.name.clone(), true),
                            ]),
                            None => ExprKind::Ident {
                                name: c.name.clone(),
                                quoted: true,
                            },
                        };
                        out.push((SqlExpr { kind, offset: 0 }, Some(c.name.clone())));
                    }
                }
            }
        }
    }
    out
}

fn ident_expr(name: &str, offset: usize) -> SqlExpr {
    SqlExpr {
        kind: ExprKind::Ident {
            name: String::from(name),
            quoted: true,
        },
        offset,
    }
}

fn scalar_type(v: &ScalarValue) -> LogicalType {
    match v {
        ScalarValue::Null | ScalarValue::Absent => LogicalType::Null,
        ScalarValue::Bool(_) => LogicalType::Bool,
        ScalarValue::Int32(_) => LogicalType::Int32,
        ScalarValue::Int64(_) => LogicalType::Int64,
        ScalarValue::UInt64(_) => LogicalType::UInt64,
        ScalarValue::Int128(_) => LogicalType::Decimal {
            precision: 38,
            scale: 0,
        },
        ScalarValue::Decimal128 {
            precision, scale, ..
        } => LogicalType::Decimal {
            precision: *precision,
            scale: *scale,
        },
        ScalarValue::Float64(_) => LogicalType::Float64,
        ScalarValue::Date32(_) => LogicalType::Date32,
        ScalarValue::Timestamp64 { unit, tz_id, .. } => LogicalType::Timestamp64 {
            unit: *unit,
            tz_id: *tz_id,
        },
        ScalarValue::Utf8(_) => LogicalType::Utf8,
        ScalarValue::Binary(_) => LogicalType::Binary,
        ScalarValue::List(xs) => LogicalType::List(Box::new(
            xs.iter()
                .find(|x| !x.is_null_or_absent())
                .map_or(LogicalType::Null, scalar_type),
        )),
        ScalarValue::Variant(_) | ScalarValue::Struct(_) => LogicalType::Variant,
    }
}

fn unwrap_dict(ty: &LogicalType) -> &LogicalType {
    let mut cur = ty;
    while let LogicalType::Dict { value_type, .. } = cur {
        cur = value_type;
    }
    cur
}

fn is_numeric_type(ty: &LogicalType) -> bool {
    matches!(
        unwrap_dict(ty),
        LogicalType::Int32
            | LogicalType::Int64
            | LogicalType::UInt64
            | LogicalType::Float64
            | LogicalType::Decimal { .. }
    )
}

fn is_string_vs_number(a: &LogicalType, b: &LogicalType) -> bool {
    let (a, b) = (unwrap_dict(a), unwrap_dict(b));
    (matches!(a, LogicalType::Utf8) && is_numeric_type(b))
        || (is_numeric_type(a) && matches!(b, LogicalType::Utf8))
}

fn unify_types(a: &LogicalType, b: &LogicalType) -> LogicalType {
    let (a, b) = (unwrap_dict(a), unwrap_dict(b));
    if matches!(a, LogicalType::Null) {
        return b.clone();
    }
    if matches!(b, LogicalType::Null) || a == b {
        return a.clone();
    }
    match (a, b) {
        (LogicalType::Int32, LogicalType::Int64) | (LogicalType::Int64, LogicalType::Int32) => {
            LogicalType::Int64
        }
        (x, LogicalType::Float64) | (LogicalType::Float64, x) if is_numeric_type(x) => {
            LogicalType::Float64
        }
        (LogicalType::Decimal { scale: s1, .. }, LogicalType::Decimal { scale: s2, .. }) => {
            LogicalType::Decimal {
                precision: 38,
                scale: (*s1).max(*s2),
            }
        }
        (
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64,
            LogicalType::Decimal { scale, .. },
        )
        | (
            LogicalType::Decimal { scale, .. },
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64,
        ) => LogicalType::Decimal {
            precision: 38,
            scale: *scale,
        },
        (LogicalType::Date32, ts @ LogicalType::Timestamp64 { .. })
        | (ts @ LogicalType::Timestamp64 { .. }, LogicalType::Date32) => ts.clone(),
        _ => LogicalType::Variant,
    }
}

fn collect_concat_parts<'a>(expr: &'a SqlExpr, out: &mut Vec<&'a SqlExpr>) {
    if let ExprKind::Concat(l, r) = &expr.kind {
        collect_concat_parts(l, out);
        collect_concat_parts(r, out);
    } else {
        out.push(expr);
    }
}

fn eval_const_list_items(items: &[SqlExpr]) -> Result<(Vec<ScalarValue>, LogicalType), SqlError> {
    let (mut vals, mut elem_ty) = (Vec::with_capacity(items.len()), LogicalType::Null);
    for it in items {
        let v = match &it.kind {
            ExprKind::Lit(v) => v.clone(),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                arg,
            } => match &arg.kind {
                ExprKind::Lit(ScalarValue::Int64(n)) => ScalarValue::Int64(n.wrapping_neg()),
                ExprKind::Lit(ScalarValue::Float64(f)) => ScalarValue::Float64(-*f),
                _ => {
                    return Err(sem(
                        it.offset,
                        "list literal elements must be constant literals",
                    ));
                }
            },
            ExprKind::ListLit(sub) => {
                let (sv, _) = eval_const_list_items(sub)?;
                ScalarValue::List(sv)
            }
            _ => {
                return Err(sem(
                    it.offset,
                    "list literal elements must be constant literals",
                ));
            }
        };
        elem_ty = unify_types(&elem_ty, &scalar_type(&v));
        vals.push(v);
    }
    Ok((vals, elem_ty))
}

fn infer_sql_builtin_type(
    bi: BuiltinId,
    arg_types: &[LogicalType],
    args: &[SqlExpr],
) -> LogicalType {
    if let Some(fixed) = bi.fixed_return_type() {
        return fixed;
    }
    match bi {
        BuiltinId::Abs | BuiltinId::NullIf => arg_types.first().cloned().unwrap_or(LogicalType::Float64),
        BuiltinId::Sign => match arg_types.first() {
            Some(LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64) => LogicalType::Int64,
            _ => LogicalType::Float64,
        },
        BuiltinId::Mod => {
            if matches!(arg_types.first(), Some(LogicalType::Int32 | LogicalType::Int64))
                && matches!(arg_types.get(1), Some(LogicalType::Int32 | LogicalType::Int64))
            {
                LogicalType::Int64
            } else {
                LogicalType::Float64
            }
        }
        BuiltinId::Extract => {
            if args.first().is_some_and(|e| matches!(&e.kind, ExprKind::Lit(ScalarValue::Utf8(s)) if s.eq_ignore_ascii_case("epoch"))) {
                LogicalType::Float64
            } else {
                LogicalType::Int64
            }
        }
        BuiltinId::DateTrunc => {
            if matches!(arg_types.get(1), Some(LogicalType::Date32)) {
                LogicalType::Date32
            } else {
                LogicalType::Timestamp64 { unit: TimeUnit::Microsecond, tz_id: 0 }
            }
        }
        BuiltinId::DateAdd | BuiltinId::IntervalAdd | BuiltinId::IntervalSub => {
            let ti = if bi == BuiltinId::DateAdd && arg_types.len() == 3 { 2 } else { 0 };
            if matches!(arg_types.get(ti), Some(LogicalType::Date32)) {
                LogicalType::Date32
            } else {
                LogicalType::Timestamp64 { unit: TimeUnit::Microsecond, tz_id: 0 }
            }
        }
        BuiltinId::Coalesce | BuiltinId::IfNull | BuiltinId::Greatest | BuiltinId::Least => {
            arg_types.iter().fold(LogicalType::Null, |acc, t| unify_types(&acc, t))
        }
        _ => LogicalType::Float64,
    }
}

fn is_agg_name(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "count"
            | "sum"
            | "avg"
            | "mean"
            | "min"
            | "max"
            | "approx_count_distinct"
            | "approx_distinct"
            | "approx_quantile"
            | "approx_percentile"
            | "approx_quantile_rel"
            | "grouping"
    )
}

fn unnest_cols(
    alias: &Option<String>,
    col_aliases: &[String],
    elem_ty: LogicalType,
    with_ordinality: bool,
) -> Vec<BoundCol> {
    let mut cols = vec![BoundCol::new(
        alias.clone(),
        col_aliases
            .first()
            .cloned()
            .unwrap_or_else(|| String::from("unnest")),
        elem_ty,
    )];
    if with_ordinality {
        cols.push(BoundCol::new(
            alias.clone(),
            col_aliases
                .get(1)
                .cloned()
                .unwrap_or_else(|| String::from("ordinality")),
            LogicalType::Int64,
        ));
    }
    cols
}

fn sum_output_type(arg_ty: &LogicalType) -> LogicalType {
    match arg_ty {
        LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64 => LogicalType::Decimal {
            precision: 38,
            scale: 0,
        },
        LogicalType::Decimal { scale, .. } => LogicalType::Decimal {
            precision: 38,
            scale: *scale,
        },
        _ => LogicalType::Float64,
    }
}

fn expr_refs_scope(expr: &SqlExpr, scope: &Scope) -> bool {
    let mut found = false;
    visit_sql_expr(expr, &mut |e| {
        if found {
            return false;
        }
        match &e.kind {
            ExprKind::Ident { name, quoted } => {
                found = scope
                    .find_col(None, name, *quoted, e.offset)
                    .ok()
                    .flatten()
                    .is_some();
            }
            ExprKind::CompoundIdent(parts) if !parts.is_empty() => {
                let two = parts.len() == 2
                    && scope
                        .find_col(Some(&parts[0].0), &parts[1].0, parts[1].1, e.offset)
                        .ok()
                        .flatten()
                        .is_some();
                let one = scope
                    .find_col(None, &parts[0].0, parts[0].1, e.offset)
                    .ok()
                    .flatten()
                    .is_some();
                found = two || one;
            }
            _ => {}
        }
        !found
    });
    found
}

fn visit_sql_expr(expr: &SqlExpr, f: &mut impl FnMut(&SqlExpr) -> bool) {
    if !f(expr) {
        return;
    }
    match &expr.kind {
        ExprKind::Call {
            args, filter, over, ..
        } => {
            for a in args {
                visit_sql_expr(a, f);
            }
            if let Some(flt) = filter {
                visit_sql_expr(flt, f);
            }
            if let Some(ov) = over {
                for p in &ov.partition_by {
                    visit_sql_expr(p, f);
                }
                for o in &ov.order_by {
                    visit_sql_expr(&o.expr, f);
                }
            }
        }
        ExprKind::Unary { arg, .. }
        | ExprKind::Cast { arg, .. }
        | ExprKind::Extract { arg, .. } => {
            visit_sql_expr(arg, f);
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Concat(lhs, rhs)
        | ExprKind::IsDistinctFrom { lhs, rhs, .. } => {
            visit_sql_expr(lhs, f);
            visit_sql_expr(rhs, f);
        }
        ExprKind::Between { arg, lo, hi, .. } => {
            visit_sql_expr(arg, f);
            visit_sql_expr(lo, f);
            visit_sql_expr(hi, f);
        }
        ExprKind::InList { arg, list, .. } => {
            visit_sql_expr(arg, f);
            for x in list {
                visit_sql_expr(x, f);
            }
        }
        ExprKind::Like {
            arg,
            pattern,
            escape,
            ..
        }
        | ExprKind::SimilarTo {
            arg,
            pattern,
            escape,
            ..
        } => {
            visit_sql_expr(arg, f);
            visit_sql_expr(pattern, f);
            if let Some(e) = escape {
                visit_sql_expr(e, f);
            }
        }
        ExprKind::Case {
            operand,
            when_then,
            else_expr,
        } => {
            if let Some(o) = operand {
                visit_sql_expr(o, f);
            }
            for (w, t) in when_then {
                visit_sql_expr(w, f);
                visit_sql_expr(t, f);
            }
            if let Some(e) = else_expr {
                visit_sql_expr(e, f);
            }
        }
        _ => {}
    }
}

fn map_sql_expr(expr: &SqlExpr, f: &mut impl FnMut(&SqlExpr) -> Option<SqlExpr>) -> SqlExpr {
    if let Some(rep) = f(expr) {
        return rep;
    }
    let kind = match &expr.kind {
        ExprKind::Call {
            name,
            args,
            star,
            distinct,
            null_treatment,
            filter,
            over,
        } => ExprKind::Call {
            name: name.clone(),
            args: args.iter().map(|a| map_sql_expr(a, f)).collect(),
            star: *star,
            distinct: *distinct,
            null_treatment: *null_treatment,
            filter: filter.as_deref().map(|x| Box::new(map_sql_expr(x, f))),
            over: over.as_ref().map(|ov| WindowClause {
                base_name: ov.base_name.clone(),
                partition_by: ov.partition_by.iter().map(|p| map_sql_expr(p, f)).collect(),
                order_by: ov
                    .order_by
                    .iter()
                    .map(|o| OrderByItem {
                        expr: map_sql_expr(&o.expr, f),
                        descending: o.descending,
                        nulls_first: o.nulls_first,
                    })
                    .collect(),
                frame: ov.frame,
            }),
        },
        ExprKind::Binary { op, lhs, rhs } => ExprKind::Binary {
            op: *op,
            lhs: Box::new(map_sql_expr(lhs, f)),
            rhs: Box::new(map_sql_expr(rhs, f)),
        },
        ExprKind::Concat(lhs, rhs) => ExprKind::Concat(
            Box::new(map_sql_expr(lhs, f)),
            Box::new(map_sql_expr(rhs, f)),
        ),
        ExprKind::IsDistinctFrom { lhs, rhs, negated } => ExprKind::IsDistinctFrom {
            lhs: Box::new(map_sql_expr(lhs, f)),
            rhs: Box::new(map_sql_expr(rhs, f)),
            negated: *negated,
        },
        ExprKind::Unary { op, arg } => ExprKind::Unary {
            op: *op,
            arg: Box::new(map_sql_expr(arg, f)),
        },
        ExprKind::Cast { arg, to, try_cast } => ExprKind::Cast {
            arg: Box::new(map_sql_expr(arg, f)),
            to: to.clone(),
            try_cast: *try_cast,
        },
        ExprKind::Extract { field, arg } => ExprKind::Extract {
            field: field.clone(),
            arg: Box::new(map_sql_expr(arg, f)),
        },
        ExprKind::Between {
            arg,
            lo,
            hi,
            negated,
        } => ExprKind::Between {
            arg: Box::new(map_sql_expr(arg, f)),
            lo: Box::new(map_sql_expr(lo, f)),
            hi: Box::new(map_sql_expr(hi, f)),
            negated: *negated,
        },
        ExprKind::InList { arg, list, negated } => ExprKind::InList {
            arg: Box::new(map_sql_expr(arg, f)),
            list: list.iter().map(|x| map_sql_expr(x, f)).collect(),
            negated: *negated,
        },
        ExprKind::Like {
            arg,
            pattern,
            escape,
            ilike,
            negated,
        } => ExprKind::Like {
            arg: Box::new(map_sql_expr(arg, f)),
            pattern: Box::new(map_sql_expr(pattern, f)),
            escape: escape.as_deref().map(|e| Box::new(map_sql_expr(e, f))),
            ilike: *ilike,
            negated: *negated,
        },
        ExprKind::SimilarTo {
            arg,
            pattern,
            escape,
            negated,
        } => ExprKind::SimilarTo {
            arg: Box::new(map_sql_expr(arg, f)),
            pattern: Box::new(map_sql_expr(pattern, f)),
            escape: escape.as_deref().map(|e| Box::new(map_sql_expr(e, f))),
            negated: *negated,
        },
        ExprKind::Case {
            operand,
            when_then,
            else_expr,
        } => ExprKind::Case {
            operand: operand.as_deref().map(|o| Box::new(map_sql_expr(o, f))),
            when_then: when_then
                .iter()
                .map(|(w, t)| (map_sql_expr(w, f), map_sql_expr(t, f)))
                .collect(),
            else_expr: else_expr.as_deref().map(|e| Box::new(map_sql_expr(e, f))),
        },
        other => other.clone(),
    };
    SqlExpr {
        kind,
        offset: expr.offset,
    }
}

fn expand_select_aliases(
    expr: &SqlExpr,
    items: &[AliasedExpr],
    is_in_scope: &impl Fn(&str) -> bool,
) -> SqlExpr {
    map_sql_expr(expr, &mut |sub| {
        if let ExprKind::Ident { name, quoted } = &sub.kind
            && !is_in_scope(name)
            && let Some((aliased_expr, _)) = items.iter().find(|(_, a)| {
                a.as_deref().is_some_and(|an| {
                    if *quoted {
                        an == name
                    } else {
                        an.eq_ignore_ascii_case(name)
                    }
                })
            })
        {
            return Some(aliased_expr.clone());
        }
        None
    })
}

fn write_window_key(w: &WindowClause, s: &mut String) {
    use core::fmt::Write as _;
    s.push_str("W(");
    if let Some(b) = &w.base_name {
        s.push_str(&b.to_ascii_lowercase());
    }
    s.push('|');
    for p in &w.partition_by {
        write_expr_key(p, s);
        s.push(',');
    }
    s.push('|');
    for o in &w.order_by {
        write_expr_key(&o.expr, s);
        s.push(if o.descending { 'D' } else { 'A' });
        if let Some(nf) = o.nulls_first {
            s.push(if nf { 'F' } else { 'L' });
        }
        s.push(',');
    }
    if let Some(fr) = w.frame {
        let _ = write!(s, "|{fr:?}");
    }
    s.push(')');
}

fn write_expr_key(expr: &SqlExpr, s: &mut String) {
    use core::fmt::Write as _;
    let wlist = |s: &mut String, args: &[&SqlExpr]| {
        for (i, x) in args.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_expr_key(x, s);
        }
        s.push(')');
    };
    let wcall = |s: &mut String, head: core::fmt::Arguments<'_>, args: &[&SqlExpr]| {
        let _ = s.write_fmt(head);
        wlist(s, args);
    };
    match &expr.kind {
        ExprKind::Ident { name, quoted } => {
            if *quoted {
                let _ = write!(s, "Q({name})");
            } else {
                let _ = write!(s, "I({})", name.to_ascii_lowercase());
            }
        }
        ExprKind::CompoundIdent(parts) => {
            s.push_str("C(");
            for (i, (p, q)) in parts.iter().enumerate() {
                if i > 0 {
                    s.push('.');
                }
                if *q {
                    let _ = write!(s, "Q({p})");
                } else {
                    s.push_str(&p.to_ascii_lowercase());
                }
            }
            s.push(')');
        }
        ExprKind::Lit(v) => drop(write!(s, "L({v:?})")),
        ExprKind::Interval(iv) => drop(write!(s, "IV({},{},{})", iv.months, iv.days, iv.nanos)),
        ExprKind::Param(p) => drop(write!(s, "P({p})")),
        ExprKind::Unary { op, arg } => wcall(s, format_args!("U({op:?},"), &[arg]),
        ExprKind::Binary { op, lhs, rhs } => wcall(s, format_args!("B({op:?},"), &[lhs, rhs]),
        ExprKind::Concat(l, r) => wcall(s, format_args!("CAT("), &[l, r]),
        ExprKind::IsDistinctFrom { lhs, rhs, negated } => {
            wcall(s, format_args!("DF({negated},"), &[lhs, rhs]);
        }
        ExprKind::Between {
            arg,
            lo,
            hi,
            negated,
        } => {
            wcall(s, format_args!("BTW({negated},"), &[arg, lo, hi]);
        }
        ExprKind::InList { arg, list, negated } => {
            let _ = write!(s, "IN({negated},");
            write_expr_key(arg, s);
            for x in list {
                s.push(',');
                write_expr_key(x, s);
            }
            s.push(')');
        }
        ExprKind::Like {
            arg,
            pattern,
            escape,
            ilike,
            negated,
        } => {
            let _ = write!(s, "LK({ilike},{negated},");
            write_expr_key(arg, s);
            s.push(',');
            write_expr_key(pattern, s);
            s.push(',');
            if let Some(e) = escape {
                write_expr_key(e, s);
            }
            s.push(')');
        }
        ExprKind::SimilarTo {
            arg,
            pattern,
            escape,
            negated,
        } => {
            let _ = write!(s, "SIM({negated},");
            write_expr_key(arg, s);
            s.push(',');
            write_expr_key(pattern, s);
            s.push(',');
            if let Some(e) = escape {
                write_expr_key(e, s);
            }
            s.push(')');
        }
        ExprKind::Cast { arg, to, try_cast } => {
            wcall(s, format_args!("CAST({try_cast},{to:?},"), &[arg]);
        }
        ExprKind::Case {
            operand,
            when_then,
            else_expr,
        } => {
            s.push_str("CASE(");
            if let Some(o) = operand {
                write_expr_key(o, s);
            }
            for (w, t) in when_then {
                s.push(';');
                write_expr_key(w, s);
                s.push_str("=>");
                write_expr_key(t, s);
            }
            if let Some(e) = else_expr {
                s.push(':');
                write_expr_key(e, s);
            }
            s.push(')');
        }
        ExprKind::Call {
            name,
            args,
            star,
            distinct,
            null_treatment,
            filter,
            over,
        } => {
            let _ = write!(
                s,
                "FN({},{star},{distinct},{null_treatment:?}",
                name.to_ascii_lowercase()
            );
            for a in args {
                s.push(',');
                write_expr_key(a, s);
            }
            if let Some(flt) = filter {
                s.push_str("|F=");
                write_expr_key(flt, s);
            }
            if let Some(ov) = over {
                s.push_str("|O=");
                write_window_key(ov, s);
            }
            s.push(')');
        }
        ExprKind::Extract { field, arg } => {
            wcall(
                s,
                format_args!("EXT({},", field.to_ascii_lowercase()),
                &[arg],
            );
        }
        ExprKind::ListLit(items) => {
            s.push_str("LIST(");
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                write_expr_key(it, s);
            }
            s.push(')');
        }
        other => drop(write!(s, "OTHER({},{other:?})", expr.offset)),
    }
}

fn canonical_expr_key(expr: &SqlExpr) -> String {
    let mut s = String::new();
    write_expr_key(expr, &mut s);
    s
}

fn expr_contains_agg(expr: &SqlExpr) -> bool {
    let mut found = false;
    visit_sql_expr(expr, &mut |e| {
        if found {
            return false;
        }
        if let ExprKind::Call {
            name, over: None, ..
        } = &e.kind
            && is_agg_name(name)
        {
            found = true;
            return false;
        }
        true
    });
    found
}

#[derive(Clone)]
struct AggCallInfo {
    name: String,
    args: Vec<SqlExpr>,
    star: bool,
    distinct: bool,
    filter: Option<SqlExpr>,
    sig_key: String,
    offset: usize,
}

fn agg_sig_key(
    name: &str,
    star: bool,
    distinct: bool,
    args: &[SqlExpr],
    filter: Option<&SqlExpr>,
) -> String {
    let mut s = alloc::format!("_agg_{}", name.to_ascii_lowercase());
    if distinct {
        s.push_str("_dist");
    }
    if star {
        s.push_str("_star");
    } else {
        for a in args {
            s.push('_');
            write_expr_key(a, &mut s);
        }
    }
    if let Some(f) = filter {
        s.push_str("_flt_");
        write_expr_key(f, &mut s);
    }
    s
}

fn collect_agg_calls(expr: &SqlExpr, out: &mut Vec<AggCallInfo>) {
    visit_sql_expr(expr, &mut |e| {
        if let ExprKind::Call {
            name,
            args,
            star,
            distinct,
            filter,
            over: None,
            ..
        } = &e.kind
            && is_agg_name(name)
        {
            let sig = agg_sig_key(name, *star, *distinct, args, filter.as_deref());
            if !out.iter().any(|c| c.sig_key == sig) {
                out.push(AggCallInfo {
                    name: name.clone(),
                    args: args.clone(),
                    star: *star,
                    distinct: *distinct,
                    filter: filter.as_deref().cloned(),
                    sig_key: sig,
                    offset: e.offset,
                });
            }
            return false;
        }
        true
    });
}

#[derive(Clone)]
struct WinCallInfo {
    name: String,
    args: Vec<SqlExpr>,
    star: bool,
    null_treatment: NullTreatment,
    over: WindowClause,
    sig_key: String,
    offset: usize,
}

fn win_sig_key(
    name: &str,
    star: bool,
    args: &[SqlExpr],
    null_treatment: NullTreatment,
    over: &WindowClause,
) -> String {
    let mut s = alloc::format!("_w_{}_{null_treatment:?}", name.to_ascii_lowercase());
    if star {
        s.push_str("_star");
    } else {
        for a in args {
            s.push('_');
            write_expr_key(a, &mut s);
        }
    }
    s.push('_');
    write_window_key(over, &mut s);
    s
}

fn collect_win_calls(
    expr: &SqlExpr,
    named: &[NamedWindow],
    out: &mut Vec<WinCallInfo>,
) -> Result<(), SqlError> {
    let mut err: Option<SqlError> = None;
    visit_sql_expr(expr, &mut |e| {
        if err.is_some() {
            return false;
        }
        if let ExprKind::Call {
            name,
            args,
            star,
            null_treatment,
            over: Some(ov),
            ..
        } = &e.kind
        {
            let resolved = match resolve_window_clause(ov, named, e.offset) {
                Ok(c) => c,
                Err(er) => {
                    err = Some(er);
                    return false;
                }
            };
            let sig = win_sig_key(name, *star, args, *null_treatment, &resolved);
            if !out.iter().any(|w| w.sig_key == sig) {
                out.push(WinCallInfo {
                    name: name.clone(),
                    args: args.clone(),
                    star: *star,
                    null_treatment: *null_treatment,
                    over: resolved,
                    sig_key: sig,
                    offset: e.offset,
                });
            }
            return false;
        }
        true
    });
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn rewrite_win_expr(
    expr: &SqlExpr,
    named: &[NamedWindow],
    win_map: &[(String, String)],
) -> SqlExpr {
    map_sql_expr(expr, &mut |e| {
        if let ExprKind::Call {
            name,
            args,
            star,
            null_treatment,
            over: Some(ov),
            ..
        } = &e.kind
            && let Ok(resolved) = resolve_window_clause(ov, named, e.offset)
        {
            let sig = win_sig_key(name, *star, args, *null_treatment, &resolved);
            if let Some((_, col_name)) = win_map.iter().find(|(k, _)| k == &sig) {
                return Some(ident_expr(col_name, e.offset));
            }
        }
        None
    })
}

fn resolve_window_clause(
    clause: &WindowClause,
    named: &[NamedWindow],
    offset: usize,
) -> Result<WindowClause, SqlError> {
    let Some(base_name) = &clause.base_name else {
        return Ok(clause.clone());
    };
    let base = named
        .iter()
        .find(|w| w.name.eq_ignore_ascii_case(base_name))
        .ok_or_else(|| {
            sem(
                offset,
                alloc::format!("named window '{base_name}' not found"),
            )
        })?;
    let mut merged = base.spec.clone();
    if !clause.partition_by.is_empty() {
        merged.partition_by = clause.partition_by.clone();
    }
    if !clause.order_by.is_empty() {
        merged.order_by = clause.order_by.clone();
    }
    if clause.frame.is_some() {
        merged.frame = clause.frame;
    }
    Ok(merged)
}

fn cross_grouping_sets(existing: &[Vec<usize>], added: &[Vec<usize>]) -> Vec<Vec<usize>> {
    if existing.is_empty() {
        return added.to_vec();
    }
    let mut out = Vec::with_capacity(existing.len() * added.len());
    for a in existing {
        for b in added {
            let mut m = a.clone();
            for &x in b {
                if !m.contains(&x) {
                    m.push(x);
                }
            }
            out.push(m);
        }
    }
    out
}

fn extract_const_f64(e: &SqlExpr) -> Option<f64> {
    match &e.kind {
        ExprKind::Lit(ScalarValue::Float64(f)) => Some(*f),
        ExprKind::Lit(ScalarValue::Int64(i)) => Some(*i as f64),
        ExprKind::Lit(ScalarValue::Int32(i)) => Some(f64::from(*i)),
        _ => None,
    }
}

fn extract_const_i64(e: &SqlExpr) -> Option<i64> {
    match &e.kind {
        ExprKind::Lit(ScalarValue::Int64(i)) => Some(*i),
        ExprKind::Lit(ScalarValue::Int32(i)) => Some(i64::from(*i)),
        _ => None,
    }
}

fn split_and_expr(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
    if let Some(ExprNode::Binary(BinaryOp::And, l, r)) = arena.node(id) {
        split_and_expr(arena, l, out);
        split_and_expr(arena, r, out);
    } else {
        out.push(id);
    }
}

fn infer_expr_name(expr: &SqlExpr) -> String {
    match &expr.kind {
        ExprKind::Ident { name, .. } => name.clone(),
        ExprKind::CompoundIdent(parts) => parts
            .last()
            .map_or_else(|| String::from("col"), |(s, _)| s.clone()),
        ExprKind::Call { name, .. } => name.to_ascii_lowercase(),
        ExprKind::Extract { field, .. } => field.to_ascii_lowercase(),
        ExprKind::Cast { arg, .. } => infer_expr_name(arg),
        ExprKind::Lit(v) => format_scalar_label(v),
        _ => String::from("expr"),
    }
}

fn format_scalar_label(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Utf8(s) => s.clone(),
        ScalarValue::Int64(x) => alloc::format!("{x}"),
        ScalarValue::Int32(x) => alloc::format!("{x}"),
        ScalarValue::Float64(x) => alloc::format!("{x}"),
        ScalarValue::Bool(b) => String::from(if *b { "true" } else { "false" }),
        _ => String::from("val"),
    }
}
