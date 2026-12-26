//! Unified preorder-tape tree navigation engine (`no_std + alloc`, zero global state).
//!
//! Executes dialect-neutral [`crate::ir::nav::NavPlan`]s compiled by JSONPath (RFC 9535),
//! XPath 1.0, and CSS Selectors Level 4 directly over immutable [`TreeTape`]s with:
//! - Lazy `4 B/node` parent sidecar (`0 B` on forward-only queries) and Rightmost-Spine Climbing
//!   `prev_sibling`.
//! - Virtual XML namespace handles (`0x8000_0000 | vns_id`) and single-`u64` W3C document order.
//! - Four linear-guaranteed evaluators: Interval-Frontier ASTA, Bit-Parallel ASTA,
//!   Reverse-Preorder Sibling-Folding Stack Automaton (`:has()` / twig), and Grust Staircase
//!   Pruning.
//! - Linear-time RFC 9485 I-Regexp validation and matching backed by `regex-automata`.

#![forbid(unsafe_code)]

mod automata;
mod display;
mod eval;
mod index;
mod iregexp;
mod pred;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::ir::nav::{DisplaySuffix, NavOp, NavPlan, NavPred, NodeTest};
use crate::model::TreeTape;

#[cfg(feature = "__columnar")]
pub use display::{extract_display_node, extract_nav_result, node_pup_json};
pub use display::{extract_display_text, node_attr, node_html, node_text};
pub use index::{ElementView, TapeElementView, TapeIndex, is_vns};
pub use iregexp::{IRegexp, is_valid_iregexp};

/// Default per-evaluation step limit protecting against adversarial queries and fuzz inputs.
pub const DEFAULT_MAX_NAV_STEPS: usize = 4_000_000;

/// Error returned during navigation plan execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum NavError {
    /// Expression or function received an incompatible operand type.
    TypeError(&'static str),
    /// Evaluation exceeded the configured step budget (`NavOptions::max_steps`).
    StepLimitExceeded,
}

impl fmt::Display for NavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypeError(msg) => write!(f, "navigation type error: {msg}"),
            Self::StepLimitExceeded => f.write_str("navigation evaluation exceeded step limit"),
        }
    }
}

impl core::error::Error for NavError {}

/// Runtime configuration options for [`eval_plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NavOptions {
    /// Maximum evaluation steps permitted before returning [`NavError::StepLimitExceeded`].
    pub max_steps: usize,
    /// When `true`, computes RFC 9535 §2.7 normalized paths (`$['a'][0]`) alongside hits.
    pub track_normalized_paths: bool,
    /// Forces HTML ASCII case-insensitive element/attribute matching.
    pub html_mode: bool,
    /// Forces CSS quirks-mode ASCII case-insensitive `.class`/`#id` matching.
    pub quirks_mode: bool,
}

impl Default for NavOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_NAV_STEPS,
            track_normalized_paths: false,
            html_mode: false,
            quirks_mode: false,
        }
    }
}

/// Evaluation value returned inside [`NavResult`].
#[derive(Debug, Clone, PartialEq)]
pub enum NavValue {
    /// Ordered list or deduplicated document-order set of tape / virtual-namespace handles.
    NodeSet(Vec<u32>),
    /// Scalar boolean result (XPath 1.0).
    Boolean(bool),
    /// IEEE-754 floating-point scalar result (XPath 1.0).
    Number(f64),
    /// UTF-8 string scalar result (XPath 1.0).
    String(String),
}

impl NavValue {
    /// Returns the underlying node handles if this value is a [`NavValue::NodeSet`].
    #[inline]
    #[must_use]
    pub fn as_nodes(&self) -> Option<&[u32]> {
        match self {
            Self::NodeSet(ns) => Some(ns),
            _ => None,
        }
    }

    /// Consumes `self` and returns node handles if [`NavValue::NodeSet`], or an empty `Vec`.
    #[inline]
    #[must_use]
    pub fn into_nodes(self) -> Vec<u32> {
        match self {
            Self::NodeSet(ns) => ns,
            _ => Vec::new(),
        }
    }
}

/// Complete result returned by [`eval_plan`].
#[derive(Debug, Clone, PartialEq)]
pub struct NavResult {
    /// Primary evaluation value (node handles or scalar XPath 1.0 value).
    pub value: NavValue,
    /// RFC 9535 §2.7 normalized paths (`$['a'][0]`) when path tracking was enabled.
    pub normalized_paths: Vec<String>,
    /// Optional CSS `pup`-style display suffix carried from the compiled [`NavPlan`].
    pub display_suffix: DisplaySuffix,
}

/// Evaluates `plan` against an immutable [`TreeTape`] with the given [`NavOptions`].
pub fn eval_plan(
    tape: &TreeTape<'_>,
    plan: &NavPlan,
    opts: &NavOptions,
) -> Result<NavResult, NavError> {
    let idx = TapeIndex::new(tape);
    eval::execute_plan(&idx, plan, opts)
}

/// Evaluates `plan` against a reusable [`TapeIndex`] (preserving its lazy parent sidecar across
/// multiple queries on the same tape).
pub fn eval_plan_indexed(
    idx: &TapeIndex<'_, '_>,
    plan: &NavPlan,
    opts: &NavOptions,
) -> Result<NavResult, NavError> {
    eval::execute_plan(idx, plan, opts)
}

/// Convenience wrapper evaluating `plan` with default options and returning matched node handles.
pub fn eval_nodes(tape: &TreeTape<'_>, plan: &NavPlan) -> Result<Vec<u32>, NavError> {
    Ok(eval_plan(tape, plan, &NavOptions::default())?
        .value
        .into_nodes())
}

/// Formats a compiled [`NavPlan`] with dialect, execution strategy, order, and step list.
#[must_use]
pub fn format_nav_plan(plan: &NavPlan) -> String {
    let mut out = format!(
        "dialect={:?} strategy={} order={:?} steps={}",
        plan.dialect,
        eval::classify_strategy(plan),
        plan.order,
        plan.ops.len()
    );
    if !matches!(plan.display_suffix, DisplaySuffix::Default) {
        let _ = write!(out, " suffix={:?}", plan.display_suffix);
    }
    for (i, op) in plan.ops.iter().enumerate() {
        let _ = write!(out, "\n  [{i}] {}", fmt_op(op, 0));
    }
    out.push('\n');
    out
}

fn fmt_test(t: &NodeTest) -> String {
    use NodeTest as T;
    match t {
        T::Any => "*".into(),
        T::Element(n) => n.local.as_deref().unwrap_or("*").into(),
        T::Attr(n) => format!("@{}", n.local.as_deref().unwrap_or("*")),
        T::Namespace(p) => format!("ns({})", p.as_deref().unwrap_or("*")),
        T::Key { name, .. } => format!("key({name:?})"),
        T::Index(i) => format!("[{i}]"),
        T::Slice { start, end, step } => format!("[{start:?}:{end:?}:{step}]"),
        T::Pi(p) => format!("pi({})", p.as_deref().unwrap_or("")),
        T::Text => "text()".into(),
        T::Comment => "comment()".into(),
        T::Node => "node()".into(),
    }
}

fn fmt_ops(xs: &[NavOp], d: usize) -> String {
    let v: Vec<_> = xs.iter().map(|o| fmt_op(o, d)).collect();
    v.join(" / ")
}

fn fmt_args(xs: &[NavPred], d: usize) -> String {
    let v: Vec<_> = xs.iter().map(|x| fmt_pred(x, d)).collect();
    v.join(", ")
}

fn fmt_op(op: &NavOp, d: usize) -> String {
    use NavOp as O;
    match op {
        _ if d > 8 => "...".into(),
        O::Root => "root".into(),
        O::Step { axis, test } => format!("{axis:?}::{}", fmt_test(test)),
        O::StepFiltered { axis, test, preds } => {
            format!("{axis:?}::{} [{}]", fmt_test(test), fmt_args(preds, d + 1))
        }
        O::NextElemSibling(t) => format!("NextSibling::{}", fmt_test(t)),
        O::Filter(p) => format!("filter({})", fmt_pred(p, d + 1)),
        O::Union(bs) | O::DescendantApply(bs) => {
            let k = ["descendant-apply", "union"][usize::from(matches!(op, O::Union(_)))];
            let v: Vec<_> = bs.iter().map(|p| fmt_ops(&p.ops, d + 1)).collect();
            format!("{k}({})", v.join(" | "))
        }
        O::RelativeHas { scope, sub } => format!("has({scope:?}: {})", fmt_ops(&sub.ops, d + 1)),
        O::EvalExpr(p) => format!("eval({})", fmt_pred(p, d + 1)),
        O::JsonFilterChildren(p) => format!("filter-children({})", fmt_pred(p, d + 1)),
    }
}

fn fmt_pred(p: &NavPred, d: usize) -> String {
    use NavPred as P;
    let f = |x: &P| fmt_pred(x, d + 1);
    match p {
        _ if d > 8 => "...".into(),
        P::Bool(b) => format!("{b}"),
        P::Number(n) => format!("{n}"),
        P::Int(n) => format!("{n}"),
        P::String(s) => format!("{s:?}"),
        P::Null => "null".into(),
        P::Not(x) => format!("not({})", f(x)),
        P::Neg(x) => format!("-{}", f(x)),
        P::And(a, b) => format!("({} and {})", f(a), f(b)),
        P::Or(a, b) => format!("({} or {})", f(a), f(b)),
        P::CmpXPath(o, a, b) | P::CmpJson(o, a, b) => format!("{} {o:?} {}", f(a), f(b)),
        P::Arith(o, a, b) => format!("{} {o:?} {}", f(a), f(b)),
        P::Query { plan, .. } => fmt_ops(&plan.ops, d + 1),
        P::RelativeHas { scope, sub } => format!("has({scope:?}: {})", fmt_ops(&sub.ops, d + 1)),
        P::AttrMatch {
            name: n,
            op: o,
            value: v,
            ..
        } => {
            format!("[{} {o:?} {v:?}]", n.local.as_deref().unwrap_or("*"))
        }
        P::Class(c) => format!(".{c}"),
        P::Id(id) => format!("#{id}"),
        P::NodeTest(t) => fmt_test(t),
        P::CssPseudo(cp) => format!(":{cp:?}"),
        P::XPathFunc(g, xs) => format!("{g:?}({})", fmt_args(xs, d + 1)),
        P::JsonPathFunc(g, xs) => format!("{g:?}({})", fmt_args(xs, d + 1)),
        P::IRegexpMatch { input, pattern, .. } => format!("regex({}, {})", f(input), f(pattern)),
    }
}
