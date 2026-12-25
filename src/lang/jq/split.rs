//! 3-step compile-time hybrid prefix splitter for jq 1.8.2 pipelines.
//!
//! Analyzes top-level jq pipelines for pure columnar prefixes (e.g.
//! `.[] | select(.x > 10 and .y == "ok") | {a: .x, b: (.z + 1)}`) and lowers them into a
//! [`PlanArena`] prefix (`Scan` / `Filter` / `Project` under [`EvalDialect::Jq2vl`]) plus a
//! residual [`JqProgram`] tail, enforcing strict drift guards so split execution is always
//! semantically identical to pure VM execution.

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    BinaryOp, EvalDialect, Expr as IrExpr, JqBinOp, JqProgram, PlanArena, PlanId, PlanOp,
    ScanSourceId, UnaryOp,
};
use crate::model::columnar::{LogicalType, ScalarValue};

use super::ast::{Expr, ExprKind, NumLit, ObjEntry, ObjKey};
use super::compile::compile_program;
use super::modules::LinkedModules;
use super::{JqCompileOptions, JqError};

/// Single pure columnar stage extracted from a jq pipeline prefix.
#[derive(Debug, Clone, PartialEq)]
pub enum PrefixOp {
    /// Row-level `select(pred)` filter lowered to dialect-neutral [`IrExpr`].
    Filter {
        /// Predicate referencing column indices in [`ColumnarPrefix::referenced_cols`].
        predicate: IrExpr,
    },
    /// Row-level projection producing named fields `{k: expr, ...}` or a single column `.field`.
    Project {
        /// Output field names (single `"_"` for bare scalar projection).
        names: Vec<String>,
        /// Output expressions referencing columns of the preceding stage.
        exprs: Vec<IrExpr>,
        /// `true` when the projection materializes an object `{...}`; `false` for a single value.
        is_object: bool,
    },
}

/// Extracted pure columnar prefix ready to be instantiated against a concrete table schema.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnarPrefix {
    /// `true` when the jq query began with a leading `.[]` array/row-stream iteration.
    pub iterates_root: bool,
    /// Ordered field names referenced by the prefix (mapped to `ColId(0..N)`).
    pub referenced_cols: Vec<String>,
    /// Columns that participate in numeric arithmetic (`+`/`-`/`*`/`/`/`%`) and therefore require
    /// strict numeric columnar types (no string/array/object polymorphism, no `outlier_mask`).
    pub numeric_guarded_cols: Vec<String>,
    /// Columns that participate in null-intolerant arithmetic (`-`, `*`, unary `-`) where jq raises
    /// a `TypeError` on `null` (so any batch containing nulls in these columns must fall back to VM).
    pub non_null_guarded_cols: Vec<String>,
    /// Ordered pure columnar stages (`Filter` / `Project`).
    pub ops: Vec<PrefixOp>,
}

/// Complete 3-step compile-time hybrid split result.
#[derive(Debug, Clone)]
pub struct HybridSplit {
    /// Extracted pure columnar prefix.
    pub prefix: ColumnarPrefix,
    /// Residual VM program executed on each row emitted by the columnar prefix (`None` when the
    /// prefix consumes the entire jq pipeline and only row materialization remains).
    pub residual_tail: Option<JqProgram>,
}

impl ColumnarPrefix {
    /// Instantiates a concrete [`PlanArena`] (`Scan` -> `Filter` -> `Project`) under
    /// [`EvalDialect::Jq2vl`] for a source exposing `source_cols` (`(name, LogicalType)`).
    ///
    /// Returns `None` if any drift guard fails (for example, a referenced column is missing or a
    /// numeric-guarded column is not strictly `Int32`/`Int64`/`Float64`).
    #[must_use]
    pub fn build_plan_arena(
        &self,
        source_cols: &[(String, LogicalType)],
    ) -> Option<(PlanArena, Vec<String>, Vec<LogicalType>, bool)> {
        // Step 2 runtime schema drift guard: map each referenced field to a concrete source column.
        let mut src_indices: Vec<usize> = Vec::with_capacity(self.referenced_cols.len());
        for name in &self.referenced_cols {
            let idx = source_cols.iter().position(|(n, _)| n == name)?;
            let ty = &source_cols[idx].1;
            // Strict column-type allowlist: reject Binary, Decimal, Date32, Timestamp64, UInt64,
            // Dict, Variant, List, Struct, etc. from raw split comparisons/projections.
            if !matches!(
                ty,
                LogicalType::Bool
                    | LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::Float64
                    | LogicalType::Utf8
                    | LogicalType::Null
            ) {
                return None;
            }
            if self.numeric_guarded_cols.contains(name)
                && !matches!(
                    ty,
                    LogicalType::Int32 | LogicalType::Int64 | LogicalType::Float64
                )
            {
                return None;
            }
            src_indices.push(idx);
        }

        // Column projection is sound whenever the prefix ends with a `Project` stage (replacing
        // the row with only its projected columns, so downstream stages never observe unprojected
        // source fields). Without a `Project`, callers or `residual_tail` require the full row.
        let has_project = self
            .ops
            .iter()
            .any(|op| matches!(op, PrefixOp::Project { .. }));
        let (scan_projection, scan_names, scan_types, mut col_remap) = if has_project {
            let mut proj_cols = src_indices.clone();
            proj_cols.sort_unstable();
            proj_cols.dedup();
            let names: Vec<String> = proj_cols
                .iter()
                .map(|&idx| source_cols[idx].0.clone())
                .collect();
            let types: Vec<LogicalType> = proj_cols
                .iter()
                .map(|&idx| source_cols[idx].1.clone())
                .collect();
            let remap: Vec<usize> = src_indices
                .iter()
                .map(|idx| proj_cols.binary_search(idx).unwrap_or(0))
                .collect();
            (Some(proj_cols), names, types, remap)
        } else {
            let names: Vec<String> = source_cols.iter().map(|(n, _)| n.clone()).collect();
            let types: Vec<LogicalType> = source_cols.iter().map(|(_, t)| t.clone()).collect();
            (None, names, types, src_indices)
        };

        let mut plan = PlanArena::new();
        let mut cur: PlanId = plan.add_named_node(
            EvalDialect::Jq2vl,
            PlanOp::Scan {
                source: ScanSourceId::Input(0),
                projection: scan_projection,
                pushed_predicates: Vec::new(),
            },
            scan_types.clone(),
            scan_names.clone(),
        );
        let mut cur_names = scan_names;
        let mut cur_types = scan_types;
        let mut is_object_out = true;

        // Combine consecutive `Filter` stages into a single left-to-right `And` predicate so
        // `PipelineStage` evaluates all filters in one parallel pass preserving short-circuit order.
        let mut pending_filter: Option<IrExpr> = None;
        for op in &self.ops {
            match op {
                PrefixOp::Filter { predicate } => {
                    let remapped = remap_expr_cols(predicate, &col_remap);
                    pending_filter = Some(match pending_filter {
                        None => remapped,
                        Some(prev) => IrExpr::binary(BinaryOp::And, prev, remapped),
                    });
                }
                PrefixOp::Project {
                    names,
                    exprs,
                    is_object,
                } => {
                    if let Some(pred) = pending_filter.take() {
                        let pid = plan.exprs_mut().lower_expr(&pred);
                        cur = plan.add_named_node(
                            EvalDialect::Jq2vl,
                            PlanOp::Filter {
                                input: cur,
                                predicate: pid,
                            },
                            cur_types.clone(),
                            cur_names.clone(),
                        );
                    }
                    let mut ids = Vec::with_capacity(exprs.len());
                    let mut out_types = Vec::with_capacity(exprs.len());
                    for ex in exprs {
                        let remapped = remap_expr_cols(ex, &col_remap);
                        out_types.push(infer_ir_expr_type(&remapped, &cur_types));
                        ids.push(plan.exprs_mut().lower_expr(&remapped));
                    }
                    cur = plan.add_named_node(
                        EvalDialect::Jq2vl,
                        PlanOp::Project {
                            input: cur,
                            exprs: ids,
                        },
                        out_types.clone(),
                        names.clone(),
                    );
                    cur_names = names.clone();
                    cur_types = out_types;
                    is_object_out = *is_object;
                    // After projection, downstream columns are 0..names.len().
                    col_remap = (0..cur_names.len()).collect();
                }
            }
        }
        if let Some(pred) = pending_filter {
            let pid = plan.exprs_mut().lower_expr(&pred);
            cur = plan.add_named_node(
                EvalDialect::Jq2vl,
                PlanOp::Filter {
                    input: cur,
                    predicate: pid,
                },
                cur_types.clone(),
                cur_names.clone(),
            );
        }
        plan.set_root(cur);
        Some((plan, cur_names, cur_types, is_object_out))
    }
}

/// Step 1–3 compile-time hybrid prefix splitter: inspects a parsed jq expression pipeline and
/// splits off a pure columnar prefix when safe under all drift guards.
pub(crate) fn try_split_jq_prefix(
    root: &Expr,
    src: &str,
    opts: &JqCompileOptions<'_>,
) -> Result<Option<HybridSplit>, JqError> {
    let mut stages: Vec<&Expr> = Vec::new();
    flatten_pipe(root, &mut stages);
    if stages.is_empty() {
        return Ok(None);
    }

    let mut idx = 0usize;
    let mut iterates_root = false;
    if matches!(
        &stages[0].kind,
        ExprKind::Iter { target, opt: false } if matches!(target.kind, ExprKind::Identity)
    ) {
        iterates_root = true;
        idx = 1;
    }

    let mut cols: Vec<String> = Vec::new();
    let mut num_cols: BTreeSet<String> = BTreeSet::new();
    let mut non_null_cols: BTreeSet<String> = BTreeSet::new();
    let mut ops: Vec<PrefixOp> = Vec::new();

    while idx < stages.len() {
        let st = stages[idx];
        // Pure `select(pred)` stage.
        if let ExprKind::Call { name, args } = &st.kind
            && name == "select"
            && args.len() == 1
        {
            if let Some(pred) =
                lower_pure_expr(&args[0], &mut cols, &mut num_cols, &mut non_null_cols)
            {
                ops.push(PrefixOp::Filter { predicate: pred });
                idx += 1;
                continue;
            }
            break;
        }
        // Pure single-field `.foo` projection.
        if let ExprKind::Field {
            target,
            name,
            opt: false,
        } = &st.kind
            && matches!(target.kind, ExprKind::Identity)
        {
            let cid = intern_col(&mut cols, name);
            ops.push(PrefixOp::Project {
                names: vec![name.clone()],
                exprs: vec![IrExpr::col(cid)],
                is_object: false,
            });
            idx += 1;
            break;
        }
        // Pure object constructor `{a: expr, b: expr}` projection.
        if let ExprKind::Object(entries) = &st.kind
            && !entries.is_empty()
            && let Some((names, exprs)) =
                lower_pure_object(entries, &mut cols, &mut num_cols, &mut non_null_cols)
        {
            ops.push(PrefixOp::Project {
                names,
                exprs,
                is_object: true,
            });
            idx += 1;
            break;
        }
        break;
    }

    if ops.is_empty() {
        return Ok(None);
    }

    let residual_tail = if idx < stages.len() {
        let mut tail_ast = stages[idx].clone();
        for s in &stages[idx + 1..] {
            tail_ast = Expr::new(
                s.offset,
                ExprKind::Pipe(
                    alloc::boxed::Box::new(tail_ast),
                    alloc::boxed::Box::new((*s).clone()),
                ),
            );
        }
        let parsed_tail = super::ast::ParsedProgram {
            module_meta_json: None,
            imports: Vec::new(),
            body: tail_ast,
            is_library_only: false,
        };
        let (prog, _) = compile_program(
            &parsed_tail,
            &LinkedModules::default(),
            src,
            opts.file_name,
            opts,
            opts.max_depth,
        )?;
        Some(prog)
    } else {
        None
    };

    Ok(Some(HybridSplit {
        prefix: ColumnarPrefix {
            iterates_root,
            referenced_cols: cols,
            numeric_guarded_cols: num_cols.into_iter().collect(),
            non_null_guarded_cols: non_null_cols.into_iter().collect(),
            ops,
        },
        residual_tail,
    }))
}

fn flatten_pipe<'a>(root: &'a Expr, out: &mut Vec<&'a Expr>) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            ExprKind::Pipe(a, b) => {
                stack.push(b);
                stack.push(a);
            }
            _ => out.push(e),
        }
    }
}

fn intern_col(cols: &mut Vec<String>, name: &str) -> usize {
    if let Some(p) = cols.iter().position(|n| n == name) {
        return p;
    }
    let idx = cols.len();
    cols.push(String::from(name));
    idx
}

fn lower_pure_object(
    entries: &[ObjEntry],
    cols: &mut Vec<String>,
    num_cols: &mut BTreeSet<String>,
    non_null_cols: &mut BTreeSet<String>,
) -> Option<(Vec<String>, Vec<IrExpr>)> {
    let mut names = Vec::with_capacity(entries.len());
    let mut exprs = Vec::with_capacity(entries.len());
    let mut seen = BTreeSet::new();
    for ent in entries {
        let key = match &ent.key {
            ObjKey::Ident(s) => s.clone(),
            ObjKey::Expr(Expr {
                kind: ExprKind::Str(s),
                ..
            }) => s.clone(),
            _ => return None,
        };
        if !seen.insert(key.clone()) {
            return None; // duplicate keys: let VM handle overwrite semantics
        }
        let ex = match &ent.value {
            Some(v) => lower_pure_expr(v, cols, num_cols, non_null_cols)?,
            None => IrExpr::col(intern_col(cols, &key)),
        };
        names.push(key);
        exprs.push(ex);
    }
    Some((names, exprs))
}

/// Lowers a guaranteed cardinality-1 pure jq expression into a columnar [`IrExpr`].
/// Rejects any non-deterministic, multi-output, BigInt, or polymorphic construct.
fn lower_pure_expr(
    e: &Expr,
    cols: &mut Vec<String>,
    num_cols: &mut BTreeSet<String>,
    non_null_cols: &mut BTreeSet<String>,
) -> Option<IrExpr> {
    match &e.kind {
        ExprKind::Null => Some(IrExpr::lit(ScalarValue::Null)),
        ExprKind::Bool(b) => Some(IrExpr::lit(ScalarValue::Bool(*b))),
        ExprKind::Num(NumLit::Int(n)) => Some(IrExpr::lit(ScalarValue::Int64(*n))),
        ExprKind::Num(NumLit::Float(f)) if !f.is_nan() => {
            Some(IrExpr::lit(ScalarValue::Float64(*f)))
        }
        ExprKind::Str(s) => Some(IrExpr::lit(ScalarValue::Utf8(s.clone()))),
        ExprKind::Field {
            target,
            name,
            opt: false,
        } if matches!(target.kind, ExprKind::Identity) => Some(IrExpr::col(intern_col(cols, name))),
        ExprKind::Neg(inner) => {
            if matches!(inner.kind, ExprKind::Null) {
                return None;
            }
            mark_numeric_cols(inner, num_cols);
            mark_numeric_cols(inner, non_null_cols);
            Some(IrExpr::unary(
                UnaryOp::Neg,
                lower_pure_expr(inner, cols, num_cols, non_null_cols)?,
            ))
        }
        ExprKind::And(a, b) => Some(IrExpr::binary(
            BinaryOp::And,
            lower_pure_expr(a, cols, num_cols, non_null_cols)?,
            lower_pure_expr(b, cols, num_cols, non_null_cols)?,
        )),
        ExprKind::Or(a, b) => Some(IrExpr::binary(
            BinaryOp::Or,
            lower_pure_expr(a, cols, num_cols, non_null_cols)?,
            lower_pure_expr(b, cols, num_cols, non_null_cols)?,
        )),
        ExprKind::Binary { op, lhs, rhs } => {
            let ir_op = match op {
                JqBinOp::Add => {
                    // Drift guard: `+` in jq is polymorphic (string concat, array concat, null
                    // identity, object merge). Only split when at least one side is a numeric
                    // literal and both sides are numeric-guarded!
                    if !(is_num_lit(lhs) || is_num_lit(rhs)) {
                        return None;
                    }
                    mark_numeric_cols(lhs, num_cols);
                    mark_numeric_cols(rhs, num_cols);
                    BinaryOp::Add
                }
                JqBinOp::Sub => {
                    if matches!(lhs.kind, ExprKind::Null) || matches!(rhs.kind, ExprKind::Null) {
                        return None;
                    }
                    mark_numeric_cols(lhs, num_cols);
                    mark_numeric_cols(rhs, num_cols);
                    mark_numeric_cols(lhs, non_null_cols);
                    mark_numeric_cols(rhs, non_null_cols);
                    BinaryOp::Sub
                }
                JqBinOp::Mul => {
                    if matches!(lhs.kind, ExprKind::Null) || matches!(rhs.kind, ExprKind::Null) {
                        return None;
                    }
                    mark_numeric_cols(lhs, num_cols);
                    mark_numeric_cols(rhs, num_cols);
                    mark_numeric_cols(lhs, non_null_cols);
                    mark_numeric_cols(rhs, non_null_cols);
                    BinaryOp::Mul
                }
                JqBinOp::Div => {
                    // Drift guard: jq `/` returns Float64 even for Int/Int; keep in VM.
                    return None;
                }
                JqBinOp::Mod => return None,
                JqBinOp::Eq => BinaryOp::Eq,
                JqBinOp::Ne => BinaryOp::Ne,
                JqBinOp::Lt => BinaryOp::Lt,
                JqBinOp::Le => BinaryOp::Le,
                JqBinOp::Gt => BinaryOp::Gt,
                JqBinOp::Ge => BinaryOp::Ge,
            };
            Some(IrExpr::binary(
                ir_op,
                lower_pure_expr(lhs, cols, num_cols, non_null_cols)?,
                lower_pure_expr(rhs, cols, num_cols, non_null_cols)?,
            ))
        }
        ExprKind::Call { name, args } if name == "not" && args.is_empty() => None,
        _ => None,
    }
}

fn is_num_lit(e: &Expr) -> bool {
    matches!(e.kind, ExprKind::Num(NumLit::Int(_) | NumLit::Float(_)))
}

fn mark_numeric_cols(e: &Expr, num_cols: &mut BTreeSet<String>) {
    match &e.kind {
        ExprKind::Field {
            target,
            name,
            opt: false,
        } if matches!(target.kind, ExprKind::Identity) => {
            num_cols.insert(name.clone());
        }
        ExprKind::Neg(inner) => mark_numeric_cols(inner, num_cols),
        ExprKind::Binary { lhs, rhs, .. } => {
            mark_numeric_cols(lhs, num_cols);
            mark_numeric_cols(rhs, num_cols);
        }
        _ => {}
    }
}

fn remap_expr_cols(e: &IrExpr, remap: &[usize]) -> IrExpr {
    match e {
        IrExpr::Col(c) => IrExpr::Col(remap.get(*c).copied().unwrap_or(*c)),
        IrExpr::Lit(v) => IrExpr::Lit(v.clone()),
        IrExpr::Unary { op, arg } => IrExpr::unary(*op, remap_expr_cols(arg, remap)),
        IrExpr::Binary { op, lhs, rhs } => IrExpr::binary(
            *op,
            remap_expr_cols(lhs, remap),
            remap_expr_cols(rhs, remap),
        ),
        other => other.clone(),
    }
}

fn infer_ir_expr_type(e: &IrExpr, schema: &[LogicalType]) -> LogicalType {
    match e {
        IrExpr::Col(c) => schema.get(*c).cloned().unwrap_or(LogicalType::Variant),
        IrExpr::Lit(ScalarValue::Bool(_)) => LogicalType::Bool,
        IrExpr::Lit(ScalarValue::Int64(_)) => LogicalType::Int64,
        IrExpr::Lit(ScalarValue::Float64(_)) => LogicalType::Float64,
        IrExpr::Lit(ScalarValue::Utf8(_)) => LogicalType::Utf8,
        IrExpr::Binary {
            op:
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::And
                | BinaryOp::Or,
            ..
        } => LogicalType::Bool,
        IrExpr::Binary { lhs, rhs, .. } => {
            let lt = infer_ir_expr_type(lhs, schema);
            let rt = infer_ir_expr_type(rhs, schema);
            if lt == LogicalType::Float64 || rt == LogicalType::Float64 {
                LogicalType::Float64
            } else if lt == rt {
                lt
            } else {
                LogicalType::Variant
            }
        }
        IrExpr::Unary {
            op: UnaryOp::Neg,
            arg,
        } => infer_ir_expr_type(arg, schema),
        _ => LogicalType::Variant,
    }
}
