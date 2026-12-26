//! Expression binding, column resolution, and pure AST traversal/rewriting/keying helpers.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    BinaryOp, BuiltinId, ColId, ExprId, ExprNode, PlanArena, PlanId, PlanOp, SubqueryExpr,
    SubqueryKind, UnaryOp,
};
use crate::model::columnar::{LogicalType, ScalarValue, TimeUnit};

use super::super::SqlError;
use super::super::ast::*;
use super::types::{is_string_vs_number, scalar_type, unify_types, unwrap_dict};
use super::{AliasedExpr, Binder, BoundCol, Scope, sem};

const SQL_FUNC_NAMES: &str = "\
abs acos approx_count_distinct approx_quantile approx_quantile_rel asin atan atan2 avg \
base64 base64_decode base64_encode base64url_decode base64url_encode btrim byte_length \
cbrt ceil ceiling char_length character_length coalesce concat concat_ws contains cos cosh count cume_dist \
date date_add date_diff date_part date_trunc datediff dense_rank ends_with erf erfc exp exp2 extract \
first_value floor fnv1a64 from_base64 from_hex greatest grouping hex html_escape hypot \
ifnull ilike instr isinf isinfinite isnan j0 j1 jn lag last_value lcase lead least left length lgamma like ln log log10 log2 lower lpad ltrim \
make_date make_timestamp max md5 min mod nth_value nullif nvl octet_length \
parse_date parse_timestamp percent_rank pi pow power prefix rank repeat replace reverse right round row_number rpad rtrim \
sha256 sign similar_to sin sinh split_part sqrt starts_with str_split strftime string_split strlen strpos strptime substr substring suffix sum \
tan tanh timestamp to_base64 to_hex to_timestamp trim trunc truncate typeof ucase unhex upper url_decode url_encode y0 y1 yn";

fn binary_op_label(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
        BinaryOp::Mod => "%",
        BinaryOp::Eq => "=",
        BinaryOp::Ne => "!=",
        BinaryOp::Lt => "<",
        BinaryOp::Le => "<=",
        BinaryOp::Gt => ">",
        BinaryOp::Ge => ">=",
        BinaryOp::And => "AND",
        BinaryOp::Or => "OR",
        BinaryOp::RegexMatch => "=~",
    }
}

impl<'a> Binder<'a> {
    pub(super) fn check_strict_str_num(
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

    pub(super) fn bind_expr_probe(
        &mut self,
        expr: &SqlExpr,
        scope: &Scope,
    ) -> Result<(), SqlError> {
        let prev = self.suppress_null_missing;
        self.suppress_null_missing = true;
        let res = self
            .bind_expr_into(expr, scope, &mut PlanArena::new())
            .map(|_| ());
        self.suppress_null_missing = prev;
        res
    }

    pub(super) fn bind_expr(
        &mut self,
        expr: &SqlExpr,
        scope: &Scope,
    ) -> Result<(ExprId, LogicalType), SqlError> {
        let mut plan_tmp = core::mem::take(&mut self.plan);
        let res = self.bind_expr_into(expr, scope, &mut plan_tmp);
        self.plan = plan_tmp;
        res
    }

    pub(super) fn bind_expr_into(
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
                        &alloc::format!("operator '{}'", binary_op_label(*op)),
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
            ExprKind::PatternPred {
                kind,
                arg,
                pattern,
                escape,
                negated,
            } => {
                let bi = match kind {
                    PatternKind::Like => BuiltinId::Like,
                    PatternKind::ILike => BuiltinId::ILike,
                    PatternKind::SimilarTo => BuiltinId::SimilarTo,
                };
                self.bind_pattern_pred(bi, arg, pattern, escape.as_deref(), *negated, scope, plan)
            }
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
                    let msg = match crate::lang::did_you_mean(name, SQL_FUNC_NAMES.split(' ')) {
                        Some(s) => {
                            alloc::format!("unknown SQL function '{name}'; did you mean '{s}'?")
                        }
                        None => alloc::format!("unknown SQL function '{name}'"),
                    };
                    sem(expr.offset, msg)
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
                let out_ty = bi.infer_return_type(&tys, plan.exprs(), &bound);
                if matches!(bi, BuiltinId::Coalesce | BuiltinId::IfNull)
                    && !matches!(out_ty, LogicalType::Variant | LogicalType::Null)
                {
                    for (id, ty) in bound.iter_mut().zip(&tys) {
                        let u = unwrap_dict(ty);
                        if u != &out_ty && !matches!(u, LogicalType::Null | LogicalType::Variant) {
                            *id = plan.exprs_mut().cast(*id, out_ty.clone());
                        }
                    }
                }
                Ok((plan.exprs_mut().call(bi, &bound), out_ty))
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
                if sub_scope.cols.len() != 1 {
                    return Err(sem(expr.offset, "subquery must return exactly one column"));
                }
                let ty = sub_scope.cols[0].ty.clone();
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
                if sub_scope.cols.len() != 1 {
                    return Err(sem(expr.offset, "subquery must return exactly one column"));
                }
                self.check_strict_str_num(expr.offset, &aty, &sub_scope.cols[0].ty, "IN subquery")?;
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
                if sub_scope.cols.len() != 1 {
                    return Err(sem(expr.offset, "subquery must return exactly one column"));
                }
                self.check_strict_str_num(
                    expr.offset,
                    &lty,
                    &sub_scope.cols[0].ty,
                    "quantified subquery",
                )?;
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
        if self.options.null_missing_columns && !self.suppress_null_missing {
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
        let avail_str = if avail.len() > 12 {
            alloc::format!("{}, (+{} more)", avail[..12].join(", "), avail.len() - 12)
        } else {
            avail.join(", ")
        };
        let hint = match crate::lang::did_you_mean(name, avail.iter().copied()) {
            Some(s) => alloc::format!("; did you mean '{s}'?"),
            None => String::new(),
        };
        Err(sem(
            offset,
            alloc::format!(
                "column '{qual}' not found (available: [{avail_str}]{hint}); pass --null-missing-columns to evaluate missing columns as NULL"
            ),
        ))
    }
}

pub(super) fn materialize_col(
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

pub(super) fn expand_select_items(
    items: &[SelectItem],
    scope: &Scope,
) -> Vec<(SqlExpr, Option<String>)> {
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
                        && !c.matches_table(t)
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

pub(super) fn ident_expr(name: &str, offset: usize) -> SqlExpr {
    SqlExpr {
        kind: ExprKind::Ident {
            name: String::from(name),
            quoted: true,
        },
        offset,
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

macro_rules! walk_expr_children {
    ($kind:expr, $iter:ident, $opt:ident, $b:ident, $oe:ident, $f:expr) => {
        match $kind {
            ExprKind::Unary { arg, .. }
            | ExprKind::Cast { arg, .. }
            | ExprKind::Extract { arg, .. } => $f(arg.$b()),
            ExprKind::Binary { lhs, rhs, .. }
            | ExprKind::Concat(lhs, rhs)
            | ExprKind::IsDistinctFrom { lhs, rhs, .. } => {
                $f(lhs.$b());
                $f(rhs.$b());
            }
            ExprKind::Between { arg, lo, hi, .. } => {
                for c in [arg.$b(), lo.$b(), hi.$b()] {
                    $f(c);
                }
            }
            ExprKind::InList { arg, list, .. } => {
                $f(arg.$b());
                for c in list.$iter() {
                    $f(c);
                }
            }
            ExprKind::PatternPred {
                arg,
                pattern,
                escape,
                ..
            } => {
                $f(arg.$b());
                $f(pattern.$b());
                if let Some(e) = escape.$opt() {
                    $f(e.$b());
                }
            }
            ExprKind::Case {
                operand,
                when_then,
                else_expr,
            } => {
                if let Some(o) = operand.$opt() {
                    $f(o.$b());
                }
                for (w, t) in when_then.$iter() {
                    $f(w);
                    $f(t);
                }
                if let Some(e) = else_expr.$opt() {
                    $f(e.$b());
                }
            }
            ExprKind::Call {
                args, filter, over, ..
            } => {
                for c in args.$iter() {
                    $f(c);
                }
                if let Some(flt) = filter.$opt() {
                    $f(flt.$b());
                }
                if let Some(ov) = over.$opt() {
                    for c in ov.partition_by.$iter() {
                        $f(c);
                    }
                    for o in ov.order_by.$iter() {
                        $f(o.$oe());
                    }
                }
            }
            _ => {}
        }
    };
}

impl OrderByItem {
    #[inline]
    fn expr_ref(&self) -> &SqlExpr {
        &self.expr
    }
    #[inline]
    fn expr_mut(&mut self) -> &mut SqlExpr {
        &mut self.expr
    }
}

pub(super) fn visit_sql_expr(expr: &SqlExpr, f: &mut impl FnMut(&SqlExpr) -> bool) {
    if f(expr) {
        walk_expr_children!(&expr.kind, iter, as_ref, as_ref, expr_ref, |c| {
            visit_sql_expr(c, f)
        });
    }
}

fn map_sql_expr_in_place(expr: &mut SqlExpr, f: &mut impl FnMut(&SqlExpr) -> Option<SqlExpr>) {
    if let Some(rep) = f(expr) {
        *expr = rep;
        return;
    }
    walk_expr_children!(&mut expr.kind, iter_mut, as_mut, as_mut, expr_mut, |c| {
        map_sql_expr_in_place(c, f);
    });
}

pub(super) fn map_sql_expr(
    expr: &SqlExpr,
    f: &mut impl FnMut(&SqlExpr) -> Option<SqlExpr>,
) -> SqlExpr {
    let mut out = expr.clone();
    map_sql_expr_in_place(&mut out, f);
    out
}

pub(super) fn expand_select_aliases(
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

pub(super) fn write_window_key(w: &WindowClause, s: &mut String) {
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

pub(super) fn write_expr_key(expr: &SqlExpr, s: &mut String) {
    use core::fmt::Write as _;
    let wargs = |s: &mut String, head: core::fmt::Arguments<'_>, args: &[&SqlExpr]| {
        let _ = s.write_fmt(head);
        for (i, x) in args.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write_expr_key(x, s);
        }
        s.push(')');
    };
    match &expr.kind {
        ExprKind::Ident { name, quoted } => {
            let _ = if *quoted {
                write!(s, "Q({name})")
            } else {
                write!(s, "I({})", name.to_ascii_lowercase())
            };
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
        ExprKind::Unary { op, arg } => wargs(s, format_args!("U({op:?},"), &[arg]),
        ExprKind::Binary { op, lhs, rhs } => wargs(s, format_args!("B({op:?},"), &[lhs, rhs]),
        ExprKind::Concat(l, r) => wargs(s, format_args!("CAT("), &[l, r]),
        ExprKind::IsDistinctFrom { lhs, rhs, negated } => {
            wargs(s, format_args!("DF({negated},"), &[lhs, rhs]);
        }
        ExprKind::Between {
            arg,
            lo,
            hi,
            negated,
        } => {
            wargs(s, format_args!("BTW({negated},"), &[arg, lo, hi]);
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
        ExprKind::PatternPred {
            kind,
            arg,
            pattern,
            escape,
            negated,
        } => {
            let _ = write!(s, "PAT({kind:?},{negated},");
            write_expr_key(arg, s);
            s.push(',');
            write_expr_key(pattern, s);
            s.push(',');
            if let Some(esc) = escape {
                write_expr_key(esc, s);
            }
            s.push(')');
        }
        ExprKind::Cast { arg, to, try_cast } => {
            wargs(s, format_args!("CAST({try_cast},{to:?},"), &[arg]);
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
            wargs(
                s,
                format_args!("EXT({},", field.to_ascii_lowercase()),
                &[arg],
            );
        }
        ExprKind::ListLit(items) => {
            let refs: Vec<&SqlExpr> = items.iter().collect();
            wargs(s, format_args!("LIST("), &refs);
        }
        other => drop(write!(s, "OTHER({},{other:?})", expr.offset)),
    }
}

pub(super) fn canonical_expr_key(expr: &SqlExpr) -> String {
    let mut s = String::new();
    write_expr_key(expr, &mut s);
    s
}

pub(super) fn infer_expr_name(expr: &SqlExpr) -> String {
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

pub(super) fn format_scalar_label(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Utf8(s) => s.clone(),
        ScalarValue::Int64(x) => alloc::format!("{x}"),
        ScalarValue::Int32(x) => alloc::format!("{x}"),
        ScalarValue::Float64(x) => alloc::format!("{x}"),
        ScalarValue::Bool(b) => String::from(if *b { "true" } else { "false" }),
        _ => String::from("val"),
    }
}
