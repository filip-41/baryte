//! `FROM`, `JOIN`, `LATERAL`, `UNNEST`, and table-reference binding.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    BinaryOp, BuiltinId, ColId, ExprArena, ExprId, ExprNode, JoinKind, JoinSpec, PlanId, PlanOp,
    ScanSourceId,
};
use crate::lang::CompileErrorKind;
use crate::model::columnar::LogicalType;

use super::super::ast::*;
use super::super::{SqlError, is_primary_placeholder};
use super::expr::visit_sql_expr;
use super::types::unify_types;
use super::{Binder, BoundCol, Scope, sem};

fn apply_table_aliases(scope: &mut Scope, alias: &Option<String>, col_aliases: &[String]) {
    for (i, c) in scope.cols.iter_mut().enumerate() {
        c.set_table(alias.clone());
        if let Some(ca) = col_aliases.get(i) {
            c.name = ca.clone();
        }
    }
}

fn unnest_elem_type(ty: &LogicalType, offset: usize) -> Result<LogicalType, SqlError> {
    match ty {
        LogicalType::List(inner) => Ok((**inner).clone()),
        LogicalType::Variant | LogicalType::Null => Ok(LogicalType::Variant),
        _ => Err(sem(offset, "UNNEST requires a LIST or VARIANT expression")),
    }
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

fn split_and_expr(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
    if let Some(ExprNode::Binary(BinaryOp::And, l, r)) = arena.node(id) {
        split_and_expr(arena, l, out);
        split_and_expr(arena, r, out);
    } else {
        out.push(id);
    }
}

impl<'a> Binder<'a> {
    pub(super) fn bind_table_ref(&mut self, tbl: &TableRef) -> Result<(PlanId, Scope), SqlError> {
        self.enter(0)?;
        let res = self.bind_table_ref_inner(tbl);
        self.leave();
        res
    }

    fn bind_table_ref_inner(&mut self, tbl: &TableRef) -> Result<(PlanId, Scope), SqlError> {
        match tbl {
            TableRef::Table {
                name,
                path,
                alias,
                offset,
            } => {
                if path.is_empty()
                    && let Some(cte_idx) = self
                        .ctes
                        .iter()
                        .rposition(|c| c.name.eq_ignore_ascii_case(name))
                {
                    let (cte_name, cte_plan_id, mut scope, is_rec, was_used) = {
                        let cte = &mut self.ctes[cte_idx];
                        let prev = cte.used;
                        if !cte.is_recursive_ref {
                            cte.used = true;
                        }
                        (
                            cte.name.clone(),
                            cte.plan_id,
                            cte.scope.clone(),
                            cte.is_recursive_ref,
                            prev,
                        )
                    };
                    let eff = alias.as_deref().unwrap_or(&cte_name);
                    for c in &mut scope.cols {
                        c.set_table(Some(String::from(eff)));
                    }
                    let id = if is_rec {
                        self.add(PlanOp::CteRef { name: cte_name }, &scope)
                    } else if was_used {
                        self.clone_plan_subtree(cte_plan_id, *offset)?
                    } else {
                        cte_plan_id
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
                let cols: Vec<BoundCol> = tschema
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
                apply_table_aliases(&mut scope, alias, col_aliases);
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
                let elem_ty = unnest_elem_type(&ty, *offset)?;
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
                    apply_table_aliases(&mut r_scope, alias, col_aliases);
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
                    let elem_ty = unnest_elem_type(&ty, *uoff)?;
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

                let coalesce_keys = (*natural || !using.is_empty())
                    && !matches!(kind, JoinKind::Semi | JoinKind::Anti)
                    && !lkeys.is_empty();
                let mut spec =
                    JoinSpec::new(*kind, lkeys.clone(), rkeys.clone()).with_dialect(self.dialect());
                if !residual_parts.is_empty() {
                    let mut res_id = residual_parts[0];
                    for &p in &residual_parts[1..] {
                        res_id = self.plan.exprs_mut().binary(BinaryOp::And, res_id, p);
                    }
                    let mut ra = ExprArena::new();
                    let rid = ra.import_subtree(self.plan.exprs(), res_id, &mut |c| c);
                    spec = spec.with_residual_arena(ra, rid);
                }
                let join_scope = if matches!(kind, JoinKind::Semi | JoinKind::Anti) {
                    l_scope.clone()
                } else {
                    combined
                };
                let join_id = self.add(
                    PlanOp::HashJoin {
                        left: l_id,
                        right: r_id,
                        spec,
                    },
                    &join_scope,
                );
                if coalesce_keys {
                    let mut proj_exprs =
                        Vec::with_capacity(l_scope.cols.len() + r_scope.cols.len() - rkeys.len());
                    let mut out_cols = Vec::with_capacity(proj_exprs.capacity());
                    for (&li, &ri) in lkeys.iter().zip(&rkeys) {
                        let ty = unify_types(&l_scope.cols[li].ty, &r_scope.cols[ri].ty);
                        let mut col_cast = |col_idx: usize, col_ty: &LogicalType| {
                            let mut c = self.plan.exprs_mut().col(ColId(col_idx as u32));
                            if col_ty != &ty
                                && !matches!(col_ty, LogicalType::Null | LogicalType::Variant)
                                && !matches!(ty, LogicalType::Null | LogicalType::Variant)
                            {
                                c = self.plan.exprs_mut().cast(c, ty.clone());
                            }
                            c
                        };
                        let lc = col_cast(li, &l_scope.cols[li].ty);
                        let rc = col_cast(l_len + ri, &r_scope.cols[ri].ty);
                        proj_exprs.push(self.plan.exprs_mut().call(BuiltinId::Coalesce, &[lc, rc]));
                        let mut bc = BoundCol::new(
                            l_scope.cols[li].table.clone(),
                            l_scope.cols[li].name.clone(),
                            ty,
                        );
                        bc.extra_tables
                            .extend(l_scope.cols[li].extra_tables.iter().cloned());
                        for rt in r_scope.cols[ri]
                            .table
                            .iter()
                            .chain(&r_scope.cols[ri].extra_tables)
                        {
                            if !bc.matches_table(rt) {
                                if bc.table.is_none() {
                                    bc.table = Some(rt.clone());
                                } else {
                                    bc.extra_tables.push(rt.clone());
                                }
                            }
                        }
                        out_cols.push(bc);
                    }
                    for (li, lc) in l_scope.cols.iter().enumerate() {
                        if !lkeys.contains(&li) {
                            proj_exprs.push(self.plan.exprs_mut().col(ColId(li as u32)));
                            out_cols.push(lc.clone());
                        }
                    }
                    for (ri, rc) in r_scope.cols.iter().enumerate() {
                        if !rkeys.contains(&ri) {
                            proj_exprs.push(self.plan.exprs_mut().col(ColId((l_len + ri) as u32)));
                            out_cols.push(rc.clone());
                        }
                    }
                    let out_scope = Scope { cols: out_cols };
                    return Ok((
                        self.add(
                            PlanOp::Project {
                                input: join_id,
                                exprs: proj_exprs,
                            },
                            &out_scope,
                        ),
                        out_scope,
                    ));
                }
                Ok((join_id, join_scope))
            }
        }
    }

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
}
