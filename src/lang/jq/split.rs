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
    BinaryOp, ColId, EvalDialect, ExprArena, ExprId, JqBinOp, JqProgram, PlanArena, PlanId, PlanOp,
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
    /// Row-level `select(pred)` filter lowered into [`ColumnarPrefix::exprs`].
    Filter {
        /// Predicate referencing column indices in [`ColumnarPrefix::referenced_cols`].
        predicate: ExprId,
    },
    /// Row-level projection producing named fields `{k: expr, ...}` or a single column `.field`.
    Project {
        /// Output field names (single `"_"` for bare scalar projection).
        names: Vec<String>,
        /// Output expressions inside [`ColumnarPrefix::exprs`] referencing the preceding stage.
        exprs: Vec<ExprId>,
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
    /// Columns that require strict UTF-8 string values (e.g. `.field | test(...)`), where any
    /// non-string value raises a jq `TypeError` and must fall back to VM.
    pub string_guarded_cols: Vec<String>,
    /// Columns that participate in null-intolerant operations (`-`, `*`, unary `-`, `test`) where
    /// jq raises a `TypeError` on `null` (so any batch containing nulls in these columns must fall
    /// back to VM).
    pub non_null_guarded_cols: Vec<String>,
    /// Shared expression arena backing all [`PrefixOp`] expressions.
    pub exprs: ExprArena,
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
    /// Returns `true` when this prefix contains an explicit [`PrefixOp::Project`] stage.
    #[inline]
    #[must_use]
    pub fn has_project(&self) -> bool {
        self.ops
            .iter()
            .any(|op| matches!(op, PrefixOp::Project { .. }))
    }

    /// Returns `true` when this prefix consists solely of one or more `select(...)` filter stages
    /// without a trailing projection (passing full rows through cleanly for columnar execution).
    #[inline]
    #[must_use]
    pub fn is_filter_only(&self) -> bool {
        !self.ops.is_empty() && !self.has_project()
    }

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
        let mut src_indices = Vec::with_capacity(self.referenced_cols.len());
        for name in &self.referenced_cols {
            let idx = source_cols.iter().position(|(n, _)| n == name)?;
            let ty = &source_cols[idx].1;
            if !matches!(
                ty,
                LogicalType::Bool
                    | LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::Float64
                    | LogicalType::Utf8
                    | LogicalType::Null
            ) || (self.numeric_guarded_cols.contains(name)
                && !matches!(
                    ty,
                    LogicalType::Int32 | LogicalType::Int64 | LogicalType::Float64
                ))
                || (self.string_guarded_cols.contains(name) && *ty != LogicalType::Utf8)
            {
                return None;
            }
            src_indices.push(idx);
        }

        // Column projection is sound whenever the prefix contains a `Project` stage (replacing the
        // row with only its projected columns). Without `Project`, callers or `residual_tail` need
        // the full row.
        let has_project = self
            .ops
            .iter()
            .any(|op| matches!(op, PrefixOp::Project { .. }));
        let (scan_projection, scan_names, scan_types, mut col_remap): (
            Option<Vec<usize>>,
            Vec<String>,
            Vec<LogicalType>,
            Vec<usize>,
        ) = if has_project {
            let mut proj_cols = src_indices.clone();
            proj_cols.sort_unstable();
            proj_cols.dedup();
            let (names, types) = proj_cols
                .iter()
                .map(|&i| (source_cols[i].0.clone(), source_cols[i].1.clone()))
                .unzip();
            let remap = src_indices
                .iter()
                .map(|idx| proj_cols.binary_search(idx).unwrap_or(0))
                .collect();
            (Some(proj_cols), names, types, remap)
        } else {
            let (names, types) = source_cols.iter().cloned().unzip();
            (None, names, types, src_indices)
        };

        let mut plan = PlanArena::new();
        let mut cur: PlanId = plan.add_named_node(
            EvalDialect::Jq2vl,
            PlanOp::Scan {
                source: ScanSourceId::Input(0),
                projection: scan_projection,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            scan_types.clone(),
            scan_names.clone(),
        );
        let (mut cur_names, mut cur_types, mut is_object_out) = (scan_names, scan_types, true);

        // Fuse consecutive `Filter` stages into one left-to-right `And` predicate so
        // `PipelineStage` evaluates all filters in one parallel pass preserving short-circuit order.
        let mut pending_filter: Option<ExprId> = None;
        let flush_filter = |plan: &mut PlanArena,
                            cur: &mut PlanId,
                            pending: &mut Option<ExprId>,
                            types: &[LogicalType],
                            names: &[String]| {
            if let Some(predicate) = pending.take() {
                *cur = plan.add_named_node(
                    EvalDialect::Jq2vl,
                    PlanOp::Filter {
                        input: *cur,
                        predicate,
                    },
                    types.to_vec(),
                    names.to_vec(),
                );
            }
        };
        for op in &self.ops {
            match op {
                PrefixOp::Filter { predicate } => {
                    let remapped = plan.exprs_mut().import_subtree(
                        &self.exprs,
                        *predicate,
                        &mut |ColId(c)| {
                            ColId(col_remap.get(c as usize).copied().unwrap_or(c as usize) as u32)
                        },
                    );
                    pending_filter = Some(match pending_filter {
                        None => remapped,
                        Some(prev) => plan.exprs_mut().binary(BinaryOp::And, prev, remapped),
                    });
                }
                PrefixOp::Project {
                    names,
                    exprs,
                    is_object,
                } => {
                    flush_filter(
                        &mut plan,
                        &mut cur,
                        &mut pending_filter,
                        &cur_types,
                        &cur_names,
                    );
                    let mut ids = Vec::with_capacity(exprs.len());
                    let mut out_types = Vec::with_capacity(exprs.len());
                    for &ex in exprs {
                        let id =
                            plan.exprs_mut()
                                .import_subtree(&self.exprs, ex, &mut |ColId(c)| {
                                    ColId(col_remap.get(c as usize).copied().unwrap_or(c as usize)
                                        as u32)
                                });
                        out_types.push(
                            plan.exprs()
                                .infer_expr_type(id, &cur_types, EvalDialect::Jq2vl)
                                .ty,
                        );
                        ids.push(id);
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
                    (cur_names, cur_types, is_object_out) = (names.clone(), out_types, *is_object);
                    col_remap = (0..cur_names.len()).collect();
                }
            }
        }
        flush_filter(
            &mut plan,
            &mut cur,
            &mut pending_filter,
            &cur_types,
            &cur_names,
        );
        plan.set_root(cur);
        Some((plan, cur_names, cur_types, is_object_out))
    }
}

struct SplitState {
    arena: ExprArena,
    cols: Vec<String>,
    num_cols: BTreeSet<String>,
    str_cols: BTreeSet<String>,
    non_null_cols: BTreeSet<String>,
}

impl SplitState {
    fn intern_col(&mut self, name: &str) -> ColId {
        let idx = self.cols.iter().position(|n| n == name).unwrap_or_else(|| {
            self.cols.push(String::from(name));
            self.cols.len() - 1
        });
        ColId(idx as u32)
    }

    fn lower_object(&mut self, entries: &[ObjEntry]) -> Option<(Vec<String>, Vec<ExprId>)> {
        let (mut names, mut exprs, mut seen) = (
            Vec::with_capacity(entries.len()),
            Vec::with_capacity(entries.len()),
            BTreeSet::new(),
        );
        for ent in entries {
            let key = match &ent.key {
                ObjKey::Ident(s)
                | ObjKey::Expr(Expr {
                    kind: ExprKind::Str(s),
                    ..
                }) => s.clone(),
                _ => return None,
            };
            if !seen.insert(key.clone()) {
                return None;
            }
            let ex = match &ent.value {
                Some(v) => self.lower_expr(v, false)?,
                None => {
                    let cid = self.intern_col(&key);
                    self.arena.col(cid)
                }
            };
            names.push(key);
            exprs.push(ex);
        }
        Some((names, exprs))
    }

    /// Lowers a guaranteed cardinality-1 pure jq expression directly into `self.arena`.
    fn lower_expr(&mut self, e: &Expr, allow_regex: bool) -> Option<ExprId> {
        match &e.kind {
            ExprKind::Null => Some(self.arena.lit_expr(ScalarValue::Null)),
            ExprKind::Bool(b) => Some(self.arena.lit_expr(ScalarValue::Bool(*b))),
            ExprKind::Num(NumLit::Int(n)) => Some(self.arena.lit_expr(ScalarValue::Int64(*n))),
            ExprKind::Num(NumLit::Float(f)) if !f.is_nan() => {
                Some(self.arena.lit_expr(ScalarValue::Float64(*f)))
            }
            ExprKind::Str(s) => Some(self.arena.lit_expr(ScalarValue::Utf8(s.clone()))),
            ExprKind::Field {
                target,
                name,
                opt: false,
            } if matches!(target.kind, ExprKind::Identity) => {
                let cid = self.intern_col(name);
                Some(self.arena.col(cid))
            }
            ExprKind::Pipe(lhs, rhs) if allow_regex => {
                if let ExprKind::Field {
                    target,
                    name,
                    opt: false,
                } = &lhs.kind
                    && matches!(target.kind, ExprKind::Identity)
                    && let ExprKind::Call {
                        name: fn_name,
                        args,
                    } = &rhs.kind
                    && fn_name == "test"
                {
                    let (pat, flags_str) = match args.as_slice() {
                        [
                            Expr {
                                kind: ExprKind::Str(p),
                                ..
                            },
                        ] => (p.as_str(), ""),
                        [
                            Expr {
                                kind: ExprKind::Str(p),
                                ..
                            },
                            Expr {
                                kind: ExprKind::Str(f),
                                ..
                            },
                        ] => (p.as_str(), f.as_str()),
                        [
                            Expr {
                                kind: ExprKind::Str(p),
                                ..
                            },
                            Expr {
                                kind: ExprKind::Null,
                                ..
                            },
                        ] => (p.as_str(), ""),
                        _ => return None,
                    };
                    let (_, ignore_empty, ci, dot_all, extended) =
                        BinaryOp::parse_jq_regex_flags(flags_str)?;
                    if ignore_empty || has_unsupported_onig_feature(pat) {
                        return None;
                    }
                    let translated = BinaryOp::translate_onig_pattern(pat, extended);
                    let flag_bits = BinaryOp::REGEX_FLAG_UNICODE
                        | if ci { BinaryOp::REGEX_FLAG_CI } else { 0 }
                        | if dot_all {
                            BinaryOp::REGEX_FLAG_DOT_ALL
                        } else {
                            0
                        };
                    let spec = BinaryOp::encode_regex_spec(flag_bits, translated.as_ref());
                    self.str_cols.insert(name.clone());
                    self.non_null_cols.insert(name.clone());
                    let cid = self.intern_col(name);
                    let col = self.arena.col(cid);
                    let lit = self.arena.lit_expr(ScalarValue::Utf8(spec));
                    return Some(self.arena.binary(BinaryOp::RegexMatch, col, lit));
                }
                None
            }
            ExprKind::Neg(inner) => {
                if matches!(inner.kind, ExprKind::Null) {
                    return None;
                }
                mark_numeric_cols(inner, &mut self.num_cols);
                mark_numeric_cols(inner, &mut self.non_null_cols);
                let a = self.lower_expr(inner, false)?;
                Some(self.arena.unary(UnaryOp::Neg, a))
            }
            ExprKind::And(a, b) | ExprKind::Or(a, b) => {
                let op = if matches!(e.kind, ExprKind::And(..)) {
                    BinaryOp::And
                } else {
                    BinaryOp::Or
                };
                let (l, r) = (
                    self.lower_expr(a, allow_regex)?,
                    self.lower_expr(b, allow_regex)?,
                );
                Some(self.arena.binary(op, l, r))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let ir_op = match op {
                    JqBinOp::Add => {
                        if !(is_num_lit(lhs) || is_num_lit(rhs)) {
                            return None;
                        }
                        mark_numeric_cols(lhs, &mut self.num_cols);
                        mark_numeric_cols(rhs, &mut self.num_cols);
                        BinaryOp::Add
                    }
                    JqBinOp::Sub | JqBinOp::Mul => {
                        if matches!(lhs.kind, ExprKind::Null) || matches!(rhs.kind, ExprKind::Null)
                        {
                            return None;
                        }
                        for side in [lhs.as_ref(), rhs.as_ref()] {
                            mark_numeric_cols(side, &mut self.num_cols);
                            mark_numeric_cols(side, &mut self.non_null_cols);
                        }
                        if *op == JqBinOp::Sub {
                            BinaryOp::Sub
                        } else {
                            BinaryOp::Mul
                        }
                    }
                    JqBinOp::Div | JqBinOp::Mod | JqBinOp::Same | JqBinOp::Is | JqBinOp::In => {
                        return None;
                    }
                    JqBinOp::Eq => BinaryOp::Eq,
                    JqBinOp::Ne => BinaryOp::Ne,
                    JqBinOp::Lt => BinaryOp::Lt,
                    JqBinOp::Le => BinaryOp::Le,
                    JqBinOp::Gt => BinaryOp::Gt,
                    JqBinOp::Ge => BinaryOp::Ge,
                };
                let (l, r) = (self.lower_expr(lhs, false)?, self.lower_expr(rhs, false)?);
                Some(self.arena.binary(ir_op, l, r))
            }
            _ => None,
        }
    }
}

fn classify_decline_expr(kind: &ExprKind) -> &'static str {
    use ExprKind as K;
    match kind {
        K::Identity => "identity",
        K::RecurseDot => "recursive-descent",
        K::Def { .. } => "closure-or-def",
        K::Update { .. } => "update-assignment",
        K::Reduce(..) | K::Foreach(..) => "fold-or-reduce",
        K::If { .. } | K::Try { .. } | K::Optional(..) => "control-flow",
        K::Bind(..) | K::Var(_) | K::Loc => "variable-binding",
        K::Index { .. } | K::Slice { .. } => "dynamic-index",
        K::Field { .. } => "nested-path",
        K::Object(es) if es.iter().any(|e| !matches!(e.key, ObjKey::Ident(_))) => "dynamic-key",
        K::Call { name, .. } if name == "select" => "non-columnar-predicate",
        K::Call { .. } => "builtin-or-call",
        _ => "non-columnar-op",
    }
}

/// Step 1–3 compile-time hybrid prefix splitter: inspects a parsed jq expression pipeline and
/// splits off a pure columnar prefix when safe under all drift guards.
pub(crate) fn try_split_jq_prefix(
    root: &Expr,
    src: &str,
    opts: &JqCompileOptions<'_>,
) -> Result<Result<HybridSplit, &'static str>, JqError> {
    let mut stages = Vec::new();
    flatten_pipe(root, &mut stages);
    if stages.is_empty() {
        return Ok(Err("empty-pipeline"));
    }

    let iterates_root = matches!(
        &stages[0].kind,
        ExprKind::Iter { target, opt: false } if matches!(target.kind, ExprKind::Identity)
    );
    let mut idx = usize::from(iterates_root);
    let mut st = SplitState {
        arena: ExprArena::new(),
        cols: Vec::new(),
        num_cols: BTreeSet::new(),
        str_cols: BTreeSet::new(),
        non_null_cols: BTreeSet::new(),
    };
    let mut ops = Vec::new();

    while idx < stages.len() {
        match &stages[idx].kind {
            ExprKind::Identity if !ops.is_empty() => {
                idx += 1;
            }
            ExprKind::Call { name, args } if name == "select" && args.len() == 1 => {
                let Some(predicate) = st.lower_expr(&args[0], true) else {
                    break;
                };
                ops.push(PrefixOp::Filter { predicate });
                idx += 1;
            }
            ExprKind::Field {
                target,
                name,
                opt: false,
            } if matches!(target.kind, ExprKind::Identity) => {
                let cid = st.intern_col(name);
                let eid = st.arena.col(cid);
                ops.push(PrefixOp::Project {
                    names: vec![name.clone()],
                    exprs: vec![eid],
                    is_object: false,
                });
                idx += 1;
                while idx < stages.len() && matches!(stages[idx].kind, ExprKind::Identity) {
                    idx += 1;
                }
                break;
            }
            ExprKind::Object(entries) if !entries.is_empty() => {
                if let Some((names, exprs)) = st.lower_object(entries) {
                    ops.push(PrefixOp::Project {
                        names,
                        exprs,
                        is_object: true,
                    });
                    idx += 1;
                    while idx < stages.len() && matches!(stages[idx].kind, ExprKind::Identity) {
                        idx += 1;
                    }
                }
                break;
            }
            _ => break,
        }
    }

    if ops.is_empty() {
        return Ok(Err(stages
            .get(idx)
            .map_or("root-iteration", |s| classify_decline_expr(&s.kind))));
    }

    let residual_tail = if idx < stages.len() {
        let tail_ast = stages[idx + 1..]
            .iter()
            .fold(stages[idx].clone(), |acc, s| {
                Expr::new(
                    s.offset,
                    ExprKind::Pipe(
                        alloc::boxed::Box::new(acc),
                        alloc::boxed::Box::new((*s).clone()),
                    ),
                )
            });
        let parsed_tail = super::ast::ParsedProgram {
            module_meta_json: None,
            imports: Vec::new(),
            body: tail_ast,
            is_library_only: false,
        };
        Some(
            compile_program(
                &parsed_tail,
                &LinkedModules::default(),
                src,
                opts.file_name,
                opts,
                opts.max_depth,
            )?
            .0,
        )
    } else {
        None
    };

    Ok(Ok(HybridSplit {
        prefix: ColumnarPrefix {
            iterates_root,
            referenced_cols: st.cols,
            numeric_guarded_cols: st.num_cols.into_iter().collect(),
            string_guarded_cols: st.str_cols.into_iter().collect(),
            non_null_guarded_cols: st.non_null_cols.into_iter().collect(),
            exprs: st.arena,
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

fn has_unsupported_onig_feature(pat: &str) -> bool {
    let b = pat.as_bytes();
    let (mut i, mut class_depth, mut first) = (0usize, 0usize, false);
    while i < b.len() {
        if b[i] == b'\\' {
            if let Some(&nx) = b.get(i + 1) {
                if class_depth == 0 && (matches!(nx, b'1'..=b'9') || nx == b'k') {
                    return true;
                }
                i += 2;
                first = false;
                continue;
            }
            break;
        }
        if class_depth > 0 {
            if b[i] == b'[' {
                (class_depth, first) = (class_depth + 1, true);
            } else if b[i] == b']' && !first {
                class_depth -= 1;
            } else if !(first && b[i] == b'^') {
                first = false;
            }
            i += 1;
            continue;
        }
        if b[i] == b'[' {
            (class_depth, first) = (1, true);
            i += 1;
            continue;
        }
        if b[i] == b'(' && b.get(i + 1) == Some(&b'?') {
            match b.get(i + 2) {
                Some(b'=' | b'!' | b'>' | b'(') => return true,
                Some(b'<') if matches!(b.get(i + 3), Some(b'=' | b'!')) => return true,
                _ => {}
            }
        }
        i += 1;
    }
    false
}
