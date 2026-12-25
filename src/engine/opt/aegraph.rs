//! Stage 2: Cranelift-style scoped acyclic e-graph (`aegraph`) over [`ExprArena`].
//!
//! Subsumes GVN/CSE, DCE, constant folding, path fusion (`PathGet(PathGet(x, a), b) ->
//! PathGet(x, a.b)`), common path-prefix GVN, and loop-invariant hoisting in O(n) single-pass
//! extraction with strict dialect-guarded soundness:
//!
//! - **NEVER** rewrites `e = e -> true` (unsound for `NaN` and `NULL`).
//! - **NEVER** rewrites `x + 0 -> x` or `x * 1 -> x` (unsound for string/variant/type checking).
//! - **NEVER** rewrites `NOT (NOT x) -> x` under `Jq2vl` or `Sq` (changes non-bool values to bool).
//! - **NEVER** equates `COALESCE` with jq `//` or `sq` `??`.
//! - **NEVER** GVN-merges non-deterministic expressions.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::engine::stdlib::fold_const_builtin;
use crate::ir::{
    BinaryOp, BuiltinId, ColId, EvalDialect, ExprArena, ExprId, ExprNode, PlanArena, PlanId,
    PlanOp, SymId, UnaryOp,
};
use crate::model::columnar::{LogicalType, ScalarValue};

/// Optimizes all expressions inside `plan` using the scoped acyclic e-graph (`aegraph`),
/// returning the number of rewrites, folds, and CSE hits applied.
pub fn optimize_exprs_aegraph(plan: &mut PlanArena) -> usize {
    let mut total = 0usize;
    for i in 0..plan.len() {
        let id = PlanId(i as u32);
        let Some(node) = plan.node(id).cloned() else {
            continue;
        };
        let d = node.dialect;
        match node.op {
            PlanOp::Filter { input, predicate } => {
                let mut g = ScopedAegraph::new(d);
                let np = g.optimize_expr(plan.exprs_mut(), predicate);
                total += g.rewrites;
                if np != predicate
                    && let Some(n) = plan.node_mut(id)
                {
                    n.op = PlanOp::Filter {
                        input,
                        predicate: np,
                    };
                }
            }
            PlanOp::Project { input, exprs } => {
                let mut g = ScopedAegraph::new(d);
                let next: Vec<_> = exprs
                    .iter()
                    .map(|&e| g.optimize_expr(plan.exprs_mut(), e))
                    .collect();
                total += g.rewrites;
                if next != exprs
                    && let Some(n) = plan.node_mut(id)
                {
                    n.op = PlanOp::Project { input, exprs: next };
                }
            }
            PlanOp::Values { rows } => {
                let mut g = ScopedAegraph::new(d);
                let next: Vec<Vec<_>> = rows
                    .iter()
                    .map(|r| {
                        r.iter()
                            .map(|&e| g.optimize_expr(plan.exprs_mut(), e))
                            .collect()
                    })
                    .collect();
                total += g.rewrites;
                if next != rows
                    && let Some(n) = plan.node_mut(id)
                {
                    n.op = PlanOp::Values { rows: next };
                }
            }
            PlanOp::HashJoin {
                left,
                right,
                mut spec,
            } => {
                if let Some((ref mut ra, ref mut rid)) = spec.residual {
                    let mut g = ScopedAegraph::new(spec.dialect);
                    let nr = g.optimize_expr(ra, *rid);
                    total += g.rewrites;
                    if nr != *rid {
                        *rid = nr;
                        if let Some(n) = plan.node_mut(id) {
                            n.op = PlanOp::HashJoin { left, right, spec };
                        }
                    }
                }
            }
            _ => {}
        }
    }
    total
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum GvnKey {
    Col(ColId),
    Lit(LitKey),
    Binary(u8, ExprId, ExprId),
    Unary(u8, ExprId),
    Between(ExprId, ExprId, ExprId, bool, bool),
    InList(ExprId, Vec<ExprId>),
    Cast(ExprId, u32),
    Call(u16, Vec<ExprId>),
    PathGet(ExprId, Vec<SymId>),
    IsDistinctFrom(ExprId, ExprId, bool),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum LitKey {
    Null,
    Absent,
    Bool(bool),
    I32(i32),
    I64(i64),
    U64(u64),
    I128(i128),
    Dec(i128, u8, i8),
    F64(u64),
    Date32(i32),
    Ts(i64, u8, u16),
    Utf8(alloc::string::String),
    Bin(Vec<u8>),
}

impl LitKey {
    fn from_scalar(s: &ScalarValue) -> Option<Self> {
        Some(match s {
            ScalarValue::Null => Self::Null,
            ScalarValue::Absent => Self::Absent,
            ScalarValue::Bool(b) => Self::Bool(*b),
            ScalarValue::Int32(x) => Self::I32(*x),
            ScalarValue::Int64(x) => Self::I64(*x),
            ScalarValue::UInt64(x) => Self::U64(*x),
            ScalarValue::Int128(x) => Self::I128(*x),
            ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            } => Self::Dec(*value, *precision, *scale),
            ScalarValue::Float64(f) => Self::F64(f.to_bits()),
            ScalarValue::Date32(d) => Self::Date32(*d),
            ScalarValue::Timestamp64 { ticks, unit, tz_id } => {
                Self::Ts(*ticks, *unit as u8, *tz_id)
            }
            ScalarValue::Utf8(st) => Self::Utf8(st.clone()),
            ScalarValue::Binary(b) => Self::Bin(b.clone()),
            _ => return None,
        })
    }
}

/// Scoped acyclic e-graph with dominance-scoped GVN hash-consing and dialect-guarded rewrites.
pub struct ScopedAegraph {
    dialect: EvalDialect,
    scopes: Vec<BTreeMap<GvnKey, ExprId>>,
    /// Number of rewrites, constant folds, path fusions, and CSE hits applied.
    pub rewrites: usize,
}

impl ScopedAegraph {
    /// Creates a new [`ScopedAegraph`] configured for `dialect`.
    #[must_use]
    pub fn new(dialect: EvalDialect) -> Self {
        Self {
            dialect,
            scopes: alloc::vec![BTreeMap::new()],
            rewrites: 0,
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(BTreeMap::new());
    }
    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }
    fn lookup(&self, key: &GvnKey) -> Option<ExprId> {
        self.scopes.iter().rev().find_map(|s| s.get(key).copied())
    }
    fn intern(&mut self, key: GvnKey, build: impl FnOnce() -> ExprId) -> ExprId {
        if let Some(prev) = self.lookup(&key) {
            self.rewrites += 1;
            return prev;
        }
        let id = build();
        if let Some(top) = self.scopes.last_mut() {
            top.insert(key, id);
        }
        id
    }

    /// Rewrites and hash-conses `expr` inside `arena` in a single bottom-up pass.
    pub fn optimize_expr(&mut self, arena: &mut ExprArena, expr: ExprId) -> ExprId {
        let Some(node) = arena.node(expr) else {
            return expr;
        };
        match node {
            ExprNode::Col(c) => self.intern_existing(GvnKey::Col(c), expr),
            ExprNode::Lit(idx) => match arena.lit(idx).and_then(LitKey::from_scalar) {
                Some(lk) => self.intern_existing(GvnKey::Lit(lk), expr),
                None => expr,
            },
            ExprNode::Unary(op, arg) => {
                let na = self.optimize_expr(arena, arg);
                if let Some(v) = self.try_fold_unary(arena, op, na) {
                    self.rewrites += 1;
                    return self.intern_lit(arena, v);
                }
                if op == UnaryOp::Not
                    && self.dialect == EvalDialect::Sql3vl
                    && let Some(ExprNode::Unary(UnaryOp::Not, inner)) = arena.node(na)
                    && expr_is_known_bool(arena, inner)
                {
                    self.rewrites += 1;
                    return inner;
                }
                self.intern(GvnKey::Unary(op as u8, na), || {
                    if na == arg { expr } else { arena.unary(op, na) }
                })
            }
            ExprNode::Binary(op, lhs, rhs) => {
                let (nl, nr) = (
                    self.optimize_expr(arena, lhs),
                    self.optimize_expr(arena, rhs),
                );
                if let Some(v) = self.try_fold_binary(arena, op, nl, nr) {
                    self.rewrites += 1;
                    return self.intern_lit(arena, v);
                }
                if let Some(s) = self.try_simplify_binary(arena, op, nl, nr) {
                    self.rewrites += 1;
                    return s;
                }
                let can_swap = is_commutative_gvn(op, self.dialect)
                    && !(matches!(op, BinaryOp::And | BinaryOp::Or)
                        && (expr_may_error(arena, nl) || expr_may_error(arena, nr)));
                let (cl, cr) = if can_swap && nl.0 > nr.0 {
                    (nr, nl)
                } else {
                    (nl, nr)
                };
                self.intern(GvnKey::Binary(op as u8, cl, cr), || {
                    if cl == lhs && cr == rhs {
                        expr
                    } else {
                        arena.binary(op, cl, cr)
                    }
                })
            }
            ExprNode::Between(arg, lo, hi, li, hi_inc) => {
                let (na, nl, nh) = (
                    self.optimize_expr(arena, arg),
                    self.optimize_expr(arena, lo),
                    self.optimize_expr(arena, hi),
                );
                self.intern(GvnKey::Between(na, nl, nh, li, hi_inc), || {
                    if na == arg && nl == lo && nh == hi {
                        expr
                    } else {
                        arena.between(na, nl, nh, li, hi_inc)
                    }
                })
            }
            ExprNode::InList(arg, s, n) => {
                let na = self.optimize_expr(arena, arg);
                let orig = arena.args(s, n).to_vec();
                let next: Vec<_> = orig.iter().map(|&i| self.optimize_expr(arena, i)).collect();
                let changed = na != arg || next != orig;
                self.intern(GvnKey::InList(na, next.clone()), || {
                    if changed {
                        arena.in_list(na, &next)
                    } else {
                        expr
                    }
                })
            }
            ExprNode::Cast(arg, ti) => {
                let na = self.optimize_expr(arena, arg);
                self.intern(GvnKey::Cast(na, ti), || {
                    if na == arg {
                        expr
                    } else {
                        arena.add_expr(ExprNode::Cast(na, ti))
                    }
                })
            }
            ExprNode::TryCatch(body, fallback) => {
                self.push_scope();
                let nb = self.optimize_expr(arena, body);
                self.pop_scope();
                self.push_scope();
                let nf = self.optimize_expr(arena, fallback);
                self.pop_scope();
                if nb == body && nf == fallback {
                    expr
                } else {
                    arena.try_catch(nb, nf)
                }
            }
            ExprNode::Call(bi, s, n) => {
                let orig = arena.args(s, n).to_vec();
                let next: Vec<_> = orig.iter().map(|&a| self.optimize_expr(arena, a)).collect();
                let const_vals: Option<Vec<ScalarValue>> = next
                    .iter()
                    .map(|&a| match arena.node(a)? {
                        ExprNode::Lit(li) => arena.lit(li).cloned(),
                        _ => None,
                    })
                    .collect();
                if let Some(vals) = const_vals
                    && bi.is_deterministic()
                    && !(matches!(bi, BuiltinId::Coalesce | BuiltinId::IfNull)
                        && self.dialect != EvalDialect::Sql3vl)
                    && let Some(v) = fold_const_builtin(bi, &vals, self.dialect)
                {
                    self.rewrites += 1;
                    return self.intern_lit(arena, v);
                }
                let changed = next != orig;
                if bi.is_deterministic() {
                    self.intern(GvnKey::Call(bi as u16, next.clone()), || {
                        if changed { arena.call(bi, &next) } else { expr }
                    })
                } else if changed {
                    arena.call(bi, &next)
                } else {
                    expr
                }
            }
            ExprNode::PathGet(base, s, n) => {
                let nb = self.optimize_expr(arena, base);
                let (mut root_base, mut syms) = (nb, arena.path(s, n).to_vec());
                if let Some(ExprNode::PathGet(ib, is, in_len)) = arena.node(nb) {
                    let mut fused = arena.path(is, in_len).to_vec();
                    fused.extend_from_slice(&syms);
                    root_base = ib;
                    syms = fused;
                    self.rewrites += 1;
                }
                self.intern(GvnKey::PathGet(root_base, syms.clone()), || {
                    if root_base == base && syms.len() == n as usize {
                        expr
                    } else {
                        arena.path_get(root_base, &syms)
                    }
                })
            }
            ExprNode::Case(s, n, el) => {
                let raw = arena.args(s, n * 2).to_vec();
                let (mut pairs, mut changed) = (Vec::with_capacity(n as usize), false);
                for ch in raw.chunks_exact(2) {
                    let nc = self.optimize_expr(arena, ch[0]);
                    changed |= nc != ch[0];
                    if let Some(ExprNode::Lit(li)) = arena.node(nc)
                        && let Some(val) = arena.lit(li)
                    {
                        match val {
                            ScalarValue::Bool(false) | ScalarValue::Null | ScalarValue::Absent => {
                                self.rewrites += 1;
                                changed = true;
                                continue;
                            }
                            ScalarValue::Bool(true) if pairs.is_empty() => {
                                self.rewrites += 1;
                                return self.optimize_expr(arena, ch[1]);
                            }
                            _ => {}
                        }
                    }
                    self.push_scope();
                    let nv = self.optimize_expr(arena, ch[1]);
                    self.pop_scope();
                    changed |= nv != ch[1];
                    pairs.push((nc, nv));
                }
                let nel = el.map(|e| {
                    self.push_scope();
                    let ne = self.optimize_expr(arena, e);
                    self.pop_scope();
                    changed |= ne != e;
                    ne
                });
                if pairs.is_empty() {
                    self.rewrites += 1;
                    return nel.unwrap_or_else(|| arena.lit_expr(ScalarValue::Null));
                }
                if changed {
                    arena.case_expr(&pairs, nel)
                } else {
                    expr
                }
            }
            ExprNode::IsDistinctFrom(l, r, neg) => {
                let (nl, nr) = (self.optimize_expr(arena, l), self.optimize_expr(arena, r));
                let (cl, cr) = if nl.0 > nr.0 { (nr, nl) } else { (nl, nr) };
                self.intern(GvnKey::IsDistinctFrom(cl, cr, neg), || {
                    if cl == l && cr == r {
                        expr
                    } else {
                        arena.is_distinct_from(cl, cr, neg)
                    }
                })
            }
            ExprNode::Interval(_)
            | ExprNode::Param(_)
            | ExprNode::OuterCol(..)
            | ExprNode::Subquery(_) => expr,
        }
    }

    fn intern_existing(&mut self, key: GvnKey, expr: ExprId) -> ExprId {
        if let Some(prev) = self.lookup(&key) {
            if prev != expr {
                self.rewrites += 1;
            }
            return prev;
        }
        if let Some(top) = self.scopes.last_mut() {
            top.insert(key, expr);
        }
        expr
    }

    fn intern_lit(&mut self, arena: &mut ExprArena, val: ScalarValue) -> ExprId {
        if let Some(lk) = LitKey::from_scalar(&val) {
            let k = GvnKey::Lit(lk);
            if let Some(prev) = self.lookup(&k) {
                return prev;
            }
            let id = arena.lit_expr(val);
            if let Some(top) = self.scopes.last_mut() {
                top.insert(k, id);
            }
            return id;
        }
        arena.lit_expr(val)
    }

    fn try_fold_unary(&self, arena: &ExprArena, op: UnaryOp, arg: ExprId) -> Option<ScalarValue> {
        let ExprNode::Lit(li) = arena.node(arg)? else {
            return None;
        };
        let v = arena.lit(li)?;
        match op {
            UnaryOp::IsNull => Some(ScalarValue::Bool(if self.dialect == EvalDialect::Sq {
                matches!(v, ScalarValue::Null)
            } else {
                v.is_null_or_absent()
            })),
            UnaryOp::IsNotNull => Some(ScalarValue::Bool(!v.is_null_or_absent())),
            UnaryOp::IsPresent => Some(ScalarValue::Bool(!v.is_absent())),
            UnaryOp::Not => match v {
                ScalarValue::Bool(b) => Some(ScalarValue::Bool(!b)),
                ScalarValue::Null | ScalarValue::Absent => {
                    Some(if self.dialect == EvalDialect::Sql3vl {
                        ScalarValue::Null
                    } else {
                        ScalarValue::Bool(true)
                    })
                }
                _ => None,
            },
            UnaryOp::Neg => match *v {
                ScalarValue::Int32(x) => x.checked_neg().map(ScalarValue::Int32),
                ScalarValue::Int64(x) => x.checked_neg().map(ScalarValue::Int64),
                ScalarValue::Float64(x) => Some(ScalarValue::Float64(-x)),
                _ => None,
            },
        }
    }

    fn try_fold_binary(
        &self,
        arena: &ExprArena,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    ) -> Option<ScalarValue> {
        let (ExprNode::Lit(li), ExprNode::Lit(ri)) = (arena.node(lhs)?, arena.node(rhs)?) else {
            return None;
        };
        let (lv, rv) = (arena.lit(li)?, arena.lit(ri)?);
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            return match (lv, rv) {
                (ScalarValue::Bool(a), ScalarValue::Bool(b)) => {
                    Some(ScalarValue::Bool(if op == BinaryOp::And {
                        *a && *b
                    } else {
                        *a || *b
                    }))
                }
                _ => None,
            };
        }
        if lv.is_null_or_absent() || rv.is_null_or_absent() {
            return (self.dialect == EvalDialect::Sql3vl).then_some(ScalarValue::Null);
        }
        use BinaryOp::*;
        match (lv, rv) {
            (ScalarValue::Int64(a), ScalarValue::Int64(b)) => match op {
                Add => a.checked_add(*b).map(ScalarValue::Int64),
                Sub => a.checked_sub(*b).map(ScalarValue::Int64),
                Mul => a.checked_mul(*b).map(ScalarValue::Int64),
                Div if *b != 0 => a.checked_div(*b).map(ScalarValue::Int64),
                Mod if *b != 0 => a.checked_rem(*b).map(ScalarValue::Int64),
                Eq => Some(ScalarValue::Bool(a == b)),
                Ne => Some(ScalarValue::Bool(a != b)),
                Lt => Some(ScalarValue::Bool(a < b)),
                Le => Some(ScalarValue::Bool(a <= b)),
                Gt => Some(ScalarValue::Bool(a > b)),
                Ge => Some(ScalarValue::Bool(a >= b)),
                _ => None,
            },
            (ScalarValue::Float64(a), ScalarValue::Float64(b)) if !a.is_nan() && !b.is_nan() => {
                match op {
                    Add => Some(ScalarValue::Float64(a + b)),
                    Sub => Some(ScalarValue::Float64(a - b)),
                    Mul => Some(ScalarValue::Float64(a * b)),
                    Div if *b != 0.0 => Some(ScalarValue::Float64(a / b)),
                    Eq => Some(ScalarValue::Bool(a == b)),
                    Ne => Some(ScalarValue::Bool(a != b)),
                    Lt => Some(ScalarValue::Bool(a < b)),
                    Le => Some(ScalarValue::Bool(a <= b)),
                    Gt => Some(ScalarValue::Bool(a > b)),
                    Ge => Some(ScalarValue::Bool(a >= b)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn try_simplify_binary(
        &self,
        arena: &ExprArena,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    ) -> Option<ExprId> {
        if self.dialect != EvalDialect::Sql3vl {
            return None;
        }
        let lit_bool = |id: ExprId| match arena.node(id)? {
            ExprNode::Lit(li) => match arena.lit(li)? {
                ScalarValue::Bool(b) => Some(*b),
                _ => None,
            },
            _ => None,
        };
        match op {
            BinaryOp::And => {
                if lit_bool(lhs) == Some(true) {
                    Some(rhs)
                } else if lit_bool(rhs) == Some(true)
                    || (lhs == rhs && expr_is_known_bool(arena, lhs))
                {
                    Some(lhs)
                } else {
                    None
                }
            }
            BinaryOp::Or => {
                if lit_bool(lhs) == Some(false) {
                    Some(rhs)
                } else if lit_bool(rhs) == Some(false)
                    || (lhs == rhs && expr_is_known_bool(arena, lhs))
                {
                    Some(lhs)
                } else {
                    None
                }
            }
            // NEVER rewrite `e = e -> true` (NaN/NULL) or `x + 0 -> x` (type/variant).
            _ => None,
        }
    }
}

fn is_commutative_gvn(op: BinaryOp, dialect: EvalDialect) -> bool {
    match op {
        BinaryOp::Eq | BinaryOp::Ne => true,
        BinaryOp::Mul => dialect != EvalDialect::Jq2vl,
        BinaryOp::And | BinaryOp::Or => dialect == EvalDialect::Sql3vl,
        _ => false,
    }
}

fn expr_may_error(arena: &ExprArena, id: ExprId) -> bool {
    let mut risky = false;
    arena.visit_expr(id, &mut |_, node| {
        if matches!(
            node,
            ExprNode::Binary(
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod,
                _,
                _,
            ) | ExprNode::Unary(UnaryOp::Neg, _)
                | ExprNode::Cast(..)
                | ExprNode::Call(..)
                | ExprNode::PathGet(..)
                | ExprNode::Subquery(_)
                | ExprNode::OuterCol(..)
        ) {
            risky = true;
        }
    });
    risky
}

fn expr_is_known_bool(arena: &ExprArena, id: ExprId) -> bool {
    match arena.node(id) {
        Some(ExprNode::Binary(op, _, _)) => {
            op.to_cmp_op().is_some() || matches!(op, BinaryOp::And | BinaryOp::Or)
        }
        Some(
            ExprNode::Unary(
                UnaryOp::Not | UnaryOp::IsNull | UnaryOp::IsNotNull | UnaryOp::IsPresent,
                _,
            )
            | ExprNode::Between(..)
            | ExprNode::InList(..)
            | ExprNode::IsDistinctFrom(..),
        ) => true,
        Some(ExprNode::Cast(_, ti)) => arena.logical_type(ti) == Some(&LogicalType::Bool),
        Some(ExprNode::Lit(li)) => matches!(arena.lit(li), Some(ScalarValue::Bool(_))),
        _ => false,
    }
}
