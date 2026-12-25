//! Vectorized expression AST and scan-predicate pushdown extraction.

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::EvalDialect;
use crate::model::columnar::{CmpOp, LogicalType, PredicateOp, ScalarValue, ScanPredicate};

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
}

/// Attempts to lower a single non-`And` conjunct into a [`ScanPredicate`].
fn try_lower_conjunct(expr: &Expr) -> Option<ScanPredicate> {
    match expr {
        Expr::Binary { op, lhs, rhs } => match (lhs.as_ref(), rhs.as_ref()) {
            (Expr::Col(col), Expr::Lit(val)) => Some(ScanPredicate {
                col: *col,
                op: PredicateOp::Cmp(op.to_cmp_op()?, val.clone()),
            }),
            (Expr::Lit(val), Expr::Col(col)) => Some(ScanPredicate {
                col: *col,
                op: PredicateOp::Cmp(op.flip_cmp()?, val.clone()),
            }),
            _ => None,
        },
        Expr::Between {
            arg,
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => match (arg.as_ref(), lo.as_ref(), hi.as_ref()) {
            (Expr::Col(col), Expr::Lit(lo_v), Expr::Lit(hi_v)) => Some(ScanPredicate {
                col: *col,
                op: PredicateOp::Between {
                    lo: lo_v.clone(),
                    hi: hi_v.clone(),
                    lo_inclusive: *lo_inclusive,
                    hi_inclusive: *hi_inclusive,
                },
            }),
            _ => None,
        },
        Expr::InList { arg, list } => {
            let Expr::Col(col) = arg.as_ref() else {
                return None;
            };
            let mut vals = Vec::with_capacity(list.len());
            for item in list {
                let Expr::Lit(v) = item else {
                    return None;
                };
                vals.push(v.clone());
            }
            Some(ScanPredicate {
                col: *col,
                op: PredicateOp::InList(vals),
            })
        }
        Expr::Unary { op, arg } => {
            let Expr::Col(col) = arg.as_ref() else {
                return None;
            };
            match op {
                UnaryOp::IsNull => Some(ScanPredicate {
                    col: *col,
                    op: PredicateOp::IsNull,
                }),
                UnaryOp::IsNotNull => Some(ScanPredicate {
                    col: *col,
                    op: PredicateOp::IsNotNull,
                }),
                UnaryOp::Neg | UnaryOp::Not => None,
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
    if scalar.is_null() {
        return true;
    }
    match base {
        LogicalType::Bool => matches!(scalar, ScalarValue::Bool(_)),
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Int64
        | LogicalType::Timestamp64 { .. } => {
            matches!(
                scalar,
                ScalarValue::Int32(_)
                    | ScalarValue::Int64(_)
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
            ScalarValue::Int32(_) | ScalarValue::Int64(_) | ScalarValue::Int128(_) => {
                *col_scale == 0
            }
            _ => false,
        },
        LogicalType::Float64 => {
            matches!(
                scalar,
                ScalarValue::Float64(_) | ScalarValue::Int32(_) | ScalarValue::Int64(_)
            )
        }
        LogicalType::Utf8 | LogicalType::Binary => {
            matches!(scalar, ScalarValue::Utf8(_) | ScalarValue::Binary(_))
        }
        LogicalType::Null => true,
        LogicalType::Dict { .. } | LogicalType::Variant => false,
    }
}

/// Returns `true` if `op` has identical semantics under `dialect` and SQL 3VL scan-predicate
/// evaluation (in particular, never matching `NULL` rows under `dialect` when SQL 3VL drops them).
fn predicate_safe_for_dialect(op: &PredicateOp, dialect: EvalDialect) -> bool {
    match op {
        PredicateOp::IsNull | PredicateOp::IsNotNull => true,
        PredicateOp::Cmp(cmp, val) => match dialect {
            EvalDialect::Sql3vl => true,
            EvalDialect::Sq => !val.is_null() && *cmp != CmpOp::Ne,
            EvalDialect::Jq2vl => {
                !val.is_null() && matches!(cmp, CmpOp::Eq | CmpOp::Gt | CmpOp::Ge)
            }
        },
        PredicateOp::Between { lo, hi, .. } => match dialect {
            EvalDialect::Sql3vl => true,
            EvalDialect::Sq | EvalDialect::Jq2vl => !lo.is_null() && !hi.is_null(),
        },
        PredicateOp::InList(vals) => match dialect {
            EvalDialect::Sql3vl => true,
            EvalDialect::Sq | EvalDialect::Jq2vl => vals.iter().all(|v| !v.is_null()),
        },
    }
}

/// Lowers a single non-`And` conjunct into a [`ScanPredicate`] validated against a column-type
/// lookup `col_type` and `dialect` without allocating a temporary schema vector.
#[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
pub(crate) fn try_lower_compatible_conjunct_with<'a>(
    expr: &Expr,
    col_type: impl Fn(usize) -> Option<&'a LogicalType>,
    dialect: EvalDialect,
) -> Option<ScanPredicate> {
    let pred = try_lower_conjunct(expr)?;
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

/// Lowers a single non-`And` conjunct into a [`ScanPredicate`] validated against `schema` (if
/// provided) and `dialect`.
#[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
pub(crate) fn try_lower_compatible_conjunct(
    expr: &Expr,
    schema: Option<&[LogicalType]>,
    dialect: EvalDialect,
) -> Option<ScanPredicate> {
    match schema {
        Some(cols) => try_lower_compatible_conjunct_with(expr, |c| cols.get(c), dialect),
        None => {
            let pred = try_lower_conjunct(expr)?;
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
}
