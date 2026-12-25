//! Flat arena-indexed expression IR ([`ExprArena`], [`ExprNode`], [`ExprId`]), typed AST
//! ([`Expr`]), and scan-predicate pushdown extraction.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use super::EvalDialect;
use crate::model::columnar::{CmpOp, LogicalType, PredicateOp, ScalarValue, ScanPredicate};

/// Interned zero-based column identifier inside [`ExprArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColId(pub u32);

/// Interned field/symbol identifier inside [`ExprArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SymId(pub u32);

/// Compact index referencing an [`ExprNode`] inside [`ExprArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprId(pub u32);

/// Scalar built-in function identifier evaluated directly by vectorized expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum BuiltinId {
    /// Character length for UTF-8 strings or byte length for binary columns (`Int64`).
    StrLen = 0,
    /// Unicode lowercase conversion for UTF-8 strings (`Utf8`).
    Lower = 1,
    /// Unicode uppercase conversion for UTF-8 strings (`Utf8`).
    Upper = 2,
    /// Numeric absolute value preserving input numeric type.
    Abs = 3,
    /// First non-null, non-absent argument per row.
    Coalesce = 4,
}

/// Binary operator for arithmetic, comparison, and boolean logic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BinaryOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Remainder / modulo (`%`).
    Mod,
    /// Equality (`=`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Logical conjunction (`AND`).
    And,
    /// Logical disjunction (`OR`).
    Or,
}

impl BinaryOp {
    /// Converts comparison operators into [`CmpOp`], returning `None` for non-comparisons.
    #[inline]
    #[must_use]
    pub const fn to_cmp_op(self) -> Option<CmpOp> {
        match self {
            Self::Eq => Some(CmpOp::Eq),
            Self::Ne => Some(CmpOp::Ne),
            Self::Lt => Some(CmpOp::Lt),
            Self::Le => Some(CmpOp::Le),
            Self::Gt => Some(CmpOp::Gt),
            Self::Ge => Some(CmpOp::Ge),
            _ => None,
        }
    }

    /// Flips operand direction for a comparison operator (`a < b` becomes `b > a`).
    #[inline]
    #[must_use]
    pub const fn flip_cmp(self) -> Option<CmpOp> {
        match self {
            Self::Eq => Some(CmpOp::Eq),
            Self::Ne => Some(CmpOp::Ne),
            Self::Lt => Some(CmpOp::Gt),
            Self::Le => Some(CmpOp::Ge),
            Self::Gt => Some(CmpOp::Lt),
            Self::Ge => Some(CmpOp::Le),
            _ => None,
        }
    }
}

/// Unary operator for negation, boolean inversion, and null tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Logical negation (`NOT x`).
    Not,
    /// Null check (`x IS NULL`).
    IsNull,
    /// Non-null check (`x IS NOT NULL`).
    IsNotNull,
    /// Presence check (`present(x)`: `true` for valid or explicit `null`, `false` for `absent`).
    IsPresent,
}

/// Flat, `Copy` expression node stored inside [`ExprArena`] without per-node heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExprNode {
    /// Column reference by zero-based [`ColId`].
    Col(ColId),
    /// Scalar literal index into [`ExprArena`]'s literal pool.
    Lit(u32),
    /// Binary operation `(op, lhs, rhs)`.
    Binary(BinaryOp, ExprId, ExprId),
    /// Unary operation `(op, arg)`.
    Unary(UnaryOp, ExprId),
    /// Range comparison `(arg, lo, hi, lo_inclusive, hi_inclusive)`.
    Between(ExprId, ExprId, ExprId, bool, bool),
    /// Membership test `(arg, list_start, list_len)` referencing [`ExprArena::args`].
    InList(ExprId, u32, u32),
    /// Explicit cast `(arg, ty_idx)` referencing [`ExprArena::logical_type`].
    Cast(ExprId, u32),
    /// Scoped per-row error capture `(body, fallback)`.
    TryCatch(ExprId, ExprId),
    /// Built-in call `(builtin, args_start, args_len)` referencing [`ExprArena::args`].
    Call(BuiltinId, u32, u32),
    /// Field path traversal `(base, path_start, path_len)` referencing [`ExprArena::path`].
    PathGet(ExprId, u32, u32),
}

/// Contiguous flat arena storing [`ExprNode`]s, interned [`SymId`]s, argument lists, literals,
/// and cast target types without recursive `Box` indirection.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExprArena {
    nodes: Vec<ExprNode>,
    arg_pool: Vec<ExprId>,
    sym_pool: Vec<SymId>,
    syms: Vec<String>,
    lits: Vec<ScalarValue>,
    types: Vec<LogicalType>,
}

impl ExprArena {
    /// Creates an empty [`ExprArena`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            arg_pool: Vec::new(),
            sym_pool: Vec::new(),
            syms: Vec::new(),
            lits: Vec::new(),
            types: Vec::new(),
        }
    }
    /// Returns the number of expression nodes in this arena.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    /// Returns `true` if this arena contains zero expression nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
    /// Interns `name`, returning an existing [`SymId`] or inserting a new one.
    pub fn intern_sym(&mut self, name: &str) -> SymId {
        if let Some(pos) = self.syms.iter().position(|s| s == name) {
            return SymId(pos as u32);
        }
        let id = SymId(u32::try_from(self.syms.len()).expect("ExprArena symbols overflow"));
        self.syms.push(String::from(name));
        id
    }
    /// Resolves an interned [`SymId`] back to its string slice.
    #[must_use]
    pub fn sym(&self, id: SymId) -> Option<&str> {
        self.syms.get(id.0 as usize).map(String::as_str)
    }
    /// Appends a raw [`ExprNode`] to the arena and returns its [`ExprId`].
    pub fn add_expr(&mut self, node: ExprNode) -> ExprId {
        let id = ExprId(u32::try_from(self.nodes.len()).expect("ExprArena nodes overflow"));
        self.nodes.push(node);
        id
    }
    /// Returns the [`ExprNode`] at `id`.
    #[must_use]
    pub fn node(&self, id: ExprId) -> Option<ExprNode> {
        self.nodes.get(id.0 as usize).copied()
    }
    /// Returns a pooled argument slice (`InList` items or `Call` arguments).
    #[must_use]
    pub fn args(&self, start: u32, len: u32) -> &[ExprId] {
        self.arg_pool
            .get(start as usize..start as usize + len as usize)
            .unwrap_or(&[])
    }
    /// Returns a pooled [`SymId`] path slice for [`ExprNode::PathGet`].
    #[must_use]
    pub fn path(&self, start: u32, len: u32) -> &[SymId] {
        self.sym_pool
            .get(start as usize..start as usize + len as usize)
            .unwrap_or(&[])
    }
    /// Returns the [`ScalarValue`] literal at `idx`.
    #[must_use]
    pub fn lit(&self, idx: u32) -> Option<&ScalarValue> {
        self.lits.get(idx as usize)
    }
    /// Returns the [`LogicalType`] cast target at `idx`.
    #[must_use]
    pub fn logical_type(&self, idx: u32) -> Option<&LogicalType> {
        self.types.get(idx as usize)
    }
    /// Inserts a column reference node.
    pub fn col(&mut self, col: ColId) -> ExprId {
        self.add_expr(ExprNode::Col(col))
    }
    /// Inserts a scalar literal node.
    pub fn lit_expr(&mut self, value: ScalarValue) -> ExprId {
        let idx = u32::try_from(self.lits.len()).expect("ExprArena literals overflow");
        self.lits.push(value);
        self.add_expr(ExprNode::Lit(idx))
    }
    /// Inserts a binary operation node.
    pub fn binary(&mut self, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.add_expr(ExprNode::Binary(op, lhs, rhs))
    }
    /// Inserts a unary operation node.
    pub fn unary(&mut self, op: UnaryOp, arg: ExprId) -> ExprId {
        self.add_expr(ExprNode::Unary(op, arg))
    }
    /// Inserts a built-in function call node.
    pub fn call(&mut self, builtin: BuiltinId, args: &[ExprId]) -> ExprId {
        let start = u32::try_from(self.arg_pool.len()).expect("ExprArena arg_pool overflow");
        self.arg_pool.extend_from_slice(args);
        self.add_expr(ExprNode::Call(builtin, start, args.len() as u32))
    }
    /// Inserts a [`ExprNode::PathGet`] field traversal node from interned [`SymId`]s.
    pub fn path_get(&mut self, base: ExprId, path: &[SymId]) -> ExprId {
        let start = u32::try_from(self.sym_pool.len()).expect("ExprArena sym_pool overflow");
        self.sym_pool.extend_from_slice(path);
        self.add_expr(ExprNode::PathGet(base, start, path.len() as u32))
    }
    /// Lowers a boxed [`Expr`] tree into flat [`ExprNode`] entries in this arena.
    pub fn lower_expr(&mut self, expr: &Expr) -> ExprId {
        match expr {
            Expr::Col(idx) => self.col(ColId(*idx as u32)),
            Expr::Lit(val) => self.lit_expr(val.clone()),
            Expr::Binary { op, lhs, rhs } => {
                let (l, r) = (self.lower_expr(lhs), self.lower_expr(rhs));
                self.binary(*op, l, r)
            }
            Expr::Unary { op, arg } => {
                let a = self.lower_expr(arg);
                self.unary(*op, a)
            }
            Expr::Between {
                arg,
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
            } => {
                let (a, l, h) = (
                    self.lower_expr(arg),
                    self.lower_expr(lo),
                    self.lower_expr(hi),
                );
                self.add_expr(ExprNode::Between(a, l, h, *lo_inclusive, *hi_inclusive))
            }
            Expr::InList { arg, list } => {
                let a = self.lower_expr(arg);
                let ids: Vec<ExprId> = list.iter().map(|i| self.lower_expr(i)).collect();
                let start = u32::try_from(self.arg_pool.len()).expect("arg_pool overflow");
                self.arg_pool.extend_from_slice(&ids);
                self.add_expr(ExprNode::InList(a, start, ids.len() as u32))
            }
            Expr::Cast { arg, to } => {
                let (a, ti) = (
                    self.lower_expr(arg),
                    u32::try_from(self.types.len()).expect("types overflow"),
                );
                self.types.push(to.clone());
                self.add_expr(ExprNode::Cast(a, ti))
            }
            Expr::TryCatch { body, fallback } => {
                let (b, f) = (self.lower_expr(body), self.lower_expr(fallback));
                self.add_expr(ExprNode::TryCatch(b, f))
            }
        }
    }
}

/// Typed scalar expression tree evaluated over columnar batches.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Expr {
    /// Reference to a zero-based column index in the current batch.
    Col(usize),
    /// Constant scalar literal.
    Lit(ScalarValue),
    /// Binary operation over two sub-expressions.
    Binary {
        /// Binary operator.
        op: BinaryOp,
        /// Left-hand operand.
        lhs: Box<Expr>,
        /// Right-hand operand.
        rhs: Box<Expr>,
    },
    /// Unary operation over one sub-expression.
    Unary {
        /// Unary operator.
        op: UnaryOp,
        /// Operand expression.
        arg: Box<Expr>,
    },
    /// Range comparison (`lo <=/< arg <=/< hi`).
    Between {
        /// Tested value expression.
        arg: Box<Expr>,
        /// Lower bound expression.
        lo: Box<Expr>,
        /// Upper bound expression.
        hi: Box<Expr>,
        /// `true` for `>= lo`, `false` for `> lo`.
        lo_inclusive: bool,
        /// `true` for `<= hi`, `false` for `< hi`.
        hi_inclusive: bool,
    },
    /// Membership test (`arg IN (list...)`).
    InList {
        /// Tested value expression.
        arg: Box<Expr>,
        /// Candidate expressions.
        list: Vec<Expr>,
    },
    /// Explicit type conversion.
    Cast {
        /// Source expression.
        arg: Box<Expr>,
        /// Target logical type.
        to: LogicalType,
    },
    /// Scoped per-row error capture (`try body catch fallback`): evaluates `body` capturing row
    /// errors into a transient error mask and substitutes `fallback` for errored rows before
    /// returning a clean column vector.
    TryCatch {
        /// Expression evaluated with per-row error capture.
        body: Box<Expr>,
        /// Fallback expression substituted wherever `body` errored.
        fallback: Box<Expr>,
    },
}

impl Expr {
    /// Creates a column reference expression.
    #[inline]
    #[must_use]
    pub const fn col(index: usize) -> Self {
        Self::Col(index)
    }

    /// Creates a scalar literal expression.
    #[inline]
    #[must_use]
    pub const fn lit(value: ScalarValue) -> Self {
        Self::Lit(value)
    }

    /// Creates a binary expression.
    #[inline]
    #[must_use]
    pub fn binary(op: BinaryOp, lhs: Expr, rhs: Expr) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    /// Creates a unary expression.
    #[inline]
    #[must_use]
    pub fn unary(op: UnaryOp, arg: Expr) -> Self {
        Self::Unary {
            op,
            arg: Box::new(arg),
        }
    }

    /// Creates a range `BETWEEN` expression.
    #[inline]
    #[must_use]
    pub fn between(arg: Expr, lo: Expr, hi: Expr, lo_inclusive: bool, hi_inclusive: bool) -> Self {
        Self::Between {
            arg: Box::new(arg),
            lo: Box::new(lo),
            hi: Box::new(hi),
            lo_inclusive,
            hi_inclusive,
        }
    }

    /// Creates a membership `IN` list expression.
    #[inline]
    #[must_use]
    pub fn in_list(arg: Expr, list: Vec<Expr>) -> Self {
        Self::InList {
            arg: Box::new(arg),
            list,
        }
    }

    /// Creates a type cast expression.
    #[inline]
    #[must_use]
    pub fn cast(arg: Expr, to: LogicalType) -> Self {
        Self::Cast {
            arg: Box::new(arg),
            to,
        }
    }

    /// Creates a scoped `try body catch fallback` expression.
    #[inline]
    #[must_use]
    pub fn try_catch(body: Expr, fallback: Expr) -> Self {
        Self::TryCatch {
            body: Box::new(body),
            fallback: Box::new(fallback),
        }
    }
}

/// Attempts to lower a single non-`And` arena conjunct into a [`ScanPredicate`].
fn try_lower_arena_conjunct(arena: &ExprArena, id: ExprId) -> Option<ScanPredicate> {
    match arena.node(id)? {
        ExprNode::Binary(op, lhs, rhs) => match (arena.node(lhs)?, arena.node(rhs)?) {
            (ExprNode::Col(col), ExprNode::Lit(li)) => Some(ScanPredicate {
                col: col.0 as usize,
                op: PredicateOp::Cmp(op.to_cmp_op()?, arena.lit(li)?.clone()),
            }),
            (ExprNode::Lit(li), ExprNode::Col(col)) => Some(ScanPredicate {
                col: col.0 as usize,
                op: PredicateOp::Cmp(op.flip_cmp()?, arena.lit(li)?.clone()),
            }),
            _ => None,
        },
        ExprNode::Between(arg, lo, hi, lo_inclusive, hi_inclusive) => {
            match (arena.node(arg)?, arena.node(lo)?, arena.node(hi)?) {
                (ExprNode::Col(col), ExprNode::Lit(li), ExprNode::Lit(hi_i)) => {
                    Some(ScanPredicate {
                        col: col.0 as usize,
                        op: PredicateOp::Between {
                            lo: arena.lit(li)?.clone(),
                            hi: arena.lit(hi_i)?.clone(),
                            lo_inclusive,
                            hi_inclusive,
                        },
                    })
                }
                _ => None,
            }
        }
        ExprNode::InList(arg, list_start, list_len) => {
            let ExprNode::Col(col) = arena.node(arg)? else {
                return None;
            };
            let vals = arena
                .args(list_start, list_len)
                .iter()
                .map(|&item_id| match arena.node(item_id)? {
                    ExprNode::Lit(li) => arena.lit(li).cloned(),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            Some(ScanPredicate {
                col: col.0 as usize,
                op: PredicateOp::InList(vals),
            })
        }
        ExprNode::Unary(op, arg) => {
            let ExprNode::Col(col) = arena.node(arg)? else {
                return None;
            };
            match op {
                UnaryOp::IsNull => Some(ScanPredicate {
                    col: col.0 as usize,
                    op: PredicateOp::IsNull,
                }),
                UnaryOp::IsNotNull => Some(ScanPredicate {
                    col: col.0 as usize,
                    op: PredicateOp::IsNotNull,
                }),
                UnaryOp::Neg | UnaryOp::Not | UnaryOp::IsPresent => None,
            }
        }
        _ => None,
    }
}

fn collect_conjuncts<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Expr::Binary {
        op: BinaryOp::And,
        lhs,
        rhs,
    } = expr
    {
        collect_conjuncts(lhs, out);
        collect_conjuncts(rhs, out);
    } else {
        out.push(expr);
    }
}

/// Returns `true` if `scalar` can be handled natively by SQL 3VL [`ScanPredicate`] evaluation
/// against a column of `logical_type` without cross-family coercion.
fn predicate_scalar_compatible(logical_type: &LogicalType, scalar: &ScalarValue) -> bool {
    let base = match logical_type {
        LogicalType::Dict { value_type, .. } => value_type.as_ref(),
        other => other,
    };
    if scalar.is_absent() {
        return false;
    }
    if scalar.is_null() {
        return true;
    }
    match base {
        LogicalType::Bool => matches!(scalar, ScalarValue::Bool(_)),
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Int64
        | LogicalType::UInt64
        | LogicalType::Timestamp64 { .. } => {
            matches!(
                scalar,
                ScalarValue::Int32(_)
                    | ScalarValue::Int64(_)
                    | ScalarValue::UInt64(_)
                    | ScalarValue::Int128(_)
                    | ScalarValue::Date32(_)
                    | ScalarValue::Timestamp64 { .. }
                    | ScalarValue::Decimal128 { scale: 0, .. }
            )
        }
        LogicalType::Decimal {
            scale: col_scale, ..
        } => match scalar {
            ScalarValue::Decimal128 { scale, .. } => *scale == *col_scale,
            ScalarValue::Int32(_)
            | ScalarValue::Int64(_)
            | ScalarValue::UInt64(_)
            | ScalarValue::Int128(_) => *col_scale == 0,
            _ => false,
        },
        LogicalType::Float64 => {
            matches!(
                scalar,
                ScalarValue::Float64(_)
                    | ScalarValue::Int32(_)
                    | ScalarValue::Int64(_)
                    | ScalarValue::UInt64(_)
            )
        }
        LogicalType::Utf8 | LogicalType::Binary => {
            matches!(scalar, ScalarValue::Utf8(_) | ScalarValue::Binary(_))
        }
        LogicalType::Null => true,
        LogicalType::Dict { .. }
        | LogicalType::Variant
        | LogicalType::Struct(_)
        | LogicalType::List(_) => false,
    }
}

/// Returns `true` if `op` has identical semantics under `dialect` and SQL 3VL scan-predicate
/// evaluation (in particular, never matching `NULL` rows under `dialect` when SQL 3VL drops them).
fn predicate_safe_for_dialect(op: &PredicateOp, dialect: EvalDialect) -> bool {
    match op {
        PredicateOp::IsNull => dialect != EvalDialect::Sq,
        PredicateOp::IsNotNull => true,
        PredicateOp::Cmp(cmp, val) => match dialect {
            EvalDialect::Sql3vl => !val.is_absent(),
            EvalDialect::Sq => !val.is_null_or_absent() && *cmp == CmpOp::Eq,
            EvalDialect::Jq2vl => {
                !val.is_null_or_absent() && matches!(cmp, CmpOp::Eq | CmpOp::Gt | CmpOp::Ge)
            }
        },
        PredicateOp::Between { lo, hi, .. } => match dialect {
            EvalDialect::Sql3vl => !lo.is_absent() && !hi.is_absent(),
            EvalDialect::Sq => false,
            EvalDialect::Jq2vl => !lo.is_null_or_absent() && !hi.is_null_or_absent(),
        },
        PredicateOp::InList(vals) => match dialect {
            EvalDialect::Sql3vl => vals.iter().all(|v| !v.is_absent()),
            EvalDialect::Sq => false,
            EvalDialect::Jq2vl => vals.iter().all(|v| !v.is_null_or_absent()),
        },
    }
}

fn validate_pred_for_col<'a>(
    pred: ScanPredicate,
    col_type: impl Fn(usize) -> Option<&'a LogicalType>,
    dialect: EvalDialect,
) -> Option<ScanPredicate> {
    if !predicate_safe_for_dialect(&pred.op, dialect) {
        return None;
    }
    let col_ty = col_type(pred.col)?;
    let compat = match &pred.op {
        PredicateOp::IsNull | PredicateOp::IsNotNull => true,
        PredicateOp::Cmp(_, val) => predicate_scalar_compatible(col_ty, val),
        PredicateOp::Between { lo, hi, .. } => {
            predicate_scalar_compatible(col_ty, lo) && predicate_scalar_compatible(col_ty, hi)
        }
        PredicateOp::InList(vals) => vals.iter().all(|v| predicate_scalar_compatible(col_ty, v)),
    };
    compat.then_some(pred)
}

/// Lowers a single non-`And` arena conjunct into a [`ScanPredicate`] validated against a
/// column-type lookup `col_type` and `dialect`.
#[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
pub(crate) fn try_lower_arena_conjunct_with<'a>(
    arena: &ExprArena,
    id: ExprId,
    col_type: impl Fn(usize) -> Option<&'a LogicalType>,
    dialect: EvalDialect,
) -> Option<ScanPredicate> {
    validate_pred_for_col(try_lower_arena_conjunct(arena, id)?, col_type, dialect)
}

fn try_lower_compatible_conjunct(
    expr: &Expr,
    schema: Option<&[LogicalType]>,
    dialect: EvalDialect,
) -> Option<ScanPredicate> {
    let mut arena = ExprArena::new();
    let id = arena.lower_expr(expr);
    match schema {
        Some(cols) => try_lower_arena_conjunct_with(&arena, id, |c| cols.get(c), dialect),
        None => {
            let pred = try_lower_arena_conjunct(&arena, id)?;
            predicate_safe_for_dialect(&pred.op, dialect).then_some(pred)
        }
    }
}

/// Splits top-level `AND` conjuncts of `expr` into schema- and dialect-verified [`ScanPredicate`]s
/// suitable for SQL 3VL format scan pushdown, leaving type-mismatched or non-3VL null-matching
/// conjuncts in the residual [`Expr`].
#[must_use]
pub fn extract_scan_predicates_for(
    expr: &Expr,
    schema: &[LogicalType],
    dialect: EvalDialect,
) -> (Vec<ScanPredicate>, Option<Expr>) {
    extract_scan_predicates_inner(expr, Some(schema), dialect)
}

/// Splits top-level `AND` conjuncts of `expr` into [`ScanPredicate`]s suitable for format scan
/// pushdown under [`EvalDialect::Sql3vl`], plus any residual [`Expr`] that must be evaluated in
/// the vectorized filter.
///
/// Pushable forms:
/// - `Col op Lit` and flipped `Lit op Col` (`=`, `!=`, `<`, `<=`, `>`, `>=`)
/// - `Between` with a `Col` target and `Lit` bounds
/// - `InList` with a `Col` target and all-`Lit` items
/// - `IsNull(Col)` and `IsNotNull(Col)`
#[must_use]
pub fn extract_scan_predicates(expr: &Expr) -> (Vec<ScanPredicate>, Option<Expr>) {
    extract_scan_predicates_inner(expr, None, EvalDialect::Sql3vl)
}

fn extract_scan_predicates_inner(
    expr: &Expr,
    schema: Option<&[LogicalType]>,
    dialect: EvalDialect,
) -> (Vec<ScanPredicate>, Option<Expr>) {
    let mut conjuncts = Vec::new();
    collect_conjuncts(expr, &mut conjuncts);

    let mut pushed = Vec::new();
    let mut residual: Option<Expr> = None;

    for conj in conjuncts {
        if let Some(pred) = try_lower_compatible_conjunct(conj, schema, dialect) {
            pushed.push(pred);
        } else {
            let owned = conj.clone();
            residual = Some(match residual {
                None => owned,
                Some(prev) => Expr::binary(BinaryOp::And, prev, owned),
            });
        }
    }

    (pushed, residual)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec;

    #[test]
    fn extract_splits_all_pushable_forms_and_preserves_residuals() {
        let e = Expr::binary(
            BinaryOp::And,
            Expr::binary(
                BinaryOp::And,
                Expr::binary(
                    BinaryOp::Ge,
                    Expr::col(0),
                    Expr::lit(ScalarValue::Int64(10)),
                ),
                Expr::binary(BinaryOp::Lt, Expr::lit(ScalarValue::Int64(5)), Expr::col(1)),
            ),
            Expr::binary(
                BinaryOp::And,
                Expr::between(
                    Expr::col(2),
                    Expr::lit(ScalarValue::Float64(1.0)),
                    Expr::lit(ScalarValue::Float64(9.0)),
                    true,
                    false,
                ),
                Expr::binary(
                    BinaryOp::And,
                    Expr::in_list(
                        Expr::col(3),
                        vec![
                            Expr::lit(ScalarValue::Utf8(String::from("a"))),
                            Expr::lit(ScalarValue::Utf8(String::from("b"))),
                        ],
                    ),
                    Expr::binary(
                        BinaryOp::And,
                        Expr::unary(UnaryOp::IsNotNull, Expr::col(4)),
                        Expr::binary(
                            BinaryOp::And,
                            Expr::unary(UnaryOp::IsNull, Expr::col(5)),
                            Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::col(1)),
                        ),
                    ),
                ),
            ),
        );

        let (preds, residual) = extract_scan_predicates(&e);
        assert_eq!(preds.len(), 6);
        assert_eq!(
            preds[0],
            ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(10)),
            }
        );
        // Flipped: 5 < col1 => col1 > 5
        assert_eq!(
            preds[1],
            ScanPredicate {
                col: 1,
                op: PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(5)),
            }
        );
        assert_eq!(
            preds[2],
            ScanPredicate {
                col: 2,
                op: PredicateOp::Between {
                    lo: ScalarValue::Float64(1.0),
                    hi: ScalarValue::Float64(9.0),
                    lo_inclusive: true,
                    hi_inclusive: false,
                },
            }
        );
        assert_eq!(
            preds[3],
            ScanPredicate {
                col: 3,
                op: PredicateOp::InList(vec![
                    ScalarValue::Utf8(String::from("a")),
                    ScalarValue::Utf8(String::from("b")),
                ]),
            }
        );
        assert_eq!(
            preds[4],
            ScanPredicate {
                col: 4,
                op: PredicateOp::IsNotNull,
            }
        );
        assert_eq!(
            preds[5],
            ScanPredicate {
                col: 5,
                op: PredicateOp::IsNull,
            }
        );
        assert_eq!(
            residual,
            Some(Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::col(1)))
        );
    }

    #[test]
    fn non_pushable_expressions_stay_residual() {
        let or_expr = Expr::binary(
            BinaryOp::Or,
            Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Int64(1))),
            Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Int64(2))),
        );
        let (preds, residual) = extract_scan_predicates(&or_expr);
        assert!(preds.is_empty());
        assert_eq!(residual, Some(or_expr));

        let dyn_in = Expr::in_list(
            Expr::col(0),
            vec![Expr::lit(ScalarValue::Int64(1)), Expr::col(1)],
        );
        let (preds2, residual2) = extract_scan_predicates(&dyn_in);
        assert!(preds2.is_empty());
        assert_eq!(residual2, Some(dyn_in));
    }

    #[test]
    fn expr_arena_interns_symbols_and_lowers_calls_and_paths() {
        let mut arena = ExprArena::new();
        let s_user = arena.intern_sym("user");
        let s_name = arena.intern_sym("name");
        assert_eq!(arena.intern_sym("user"), s_user);
        assert_eq!(arena.sym(s_user), Some("user"));
        assert_eq!(arena.sym(s_name), Some("name"));

        let base = arena.col(ColId(0));
        let path_id = arena.path_get(base, &[s_user, s_name]);
        let len_id = arena.call(BuiltinId::StrLen, &[path_id]);
        assert_eq!(arena.len(), 3);
        assert_eq!(
            arena.node(len_id),
            Some(ExprNode::Call(BuiltinId::StrLen, 0, 1))
        );
        assert_eq!(arena.args(0, 1), &[path_id]);
        assert_eq!(arena.path(0, 2), &[s_user, s_name]);
        let lower_id = arena.call(BuiltinId::Lower, &[path_id]);
        assert!(arena.node(lower_id).is_some());
    }

    #[test]
    fn sq_dialect_blocks_unsound_null_ordering_between_and_inlist_pushdown() {
        let schema = [LogicalType::Int64];
        let residual_cases = [
            Expr::unary(UnaryOp::IsNull, Expr::col(0)),
            Expr::binary(BinaryOp::Lt, Expr::col(0), Expr::lit(ScalarValue::Int64(5))),
            Expr::binary(BinaryOp::Le, Expr::col(0), Expr::lit(ScalarValue::Int64(5))),
            Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::lit(ScalarValue::Int64(5))),
            Expr::binary(BinaryOp::Ge, Expr::col(0), Expr::lit(ScalarValue::Int64(5))),
            Expr::between(
                Expr::col(0),
                Expr::lit(ScalarValue::Int64(1)),
                Expr::lit(ScalarValue::Int64(5)),
                true,
                true,
            ),
            Expr::in_list(
                Expr::col(0),
                vec![
                    Expr::lit(ScalarValue::Int64(1)),
                    Expr::lit(ScalarValue::Int64(2)),
                ],
            ),
        ];
        for expr in &residual_cases {
            let (preds, residual) = extract_scan_predicates_for(expr, &schema, EvalDialect::Sq);
            assert!(preds.is_empty(), "Sq must not push {expr:?}");
            assert!(residual.is_some());
        }
        let eq_expr = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Int64(5)));
        let (eq_preds, eq_res) = extract_scan_predicates_for(&eq_expr, &schema, EvalDialect::Sq);
        assert_eq!(eq_preds.len(), 1);
        assert!(eq_res.is_none());
        let not_null = Expr::unary(UnaryOp::IsNotNull, Expr::col(0));
        let (nn_preds, nn_res) = extract_scan_predicates_for(&not_null, &schema, EvalDialect::Sq);
        assert_eq!(nn_preds.len(), 1);
        assert!(nn_res.is_none());
    }
}
