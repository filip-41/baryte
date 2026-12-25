//! Unified preorder-tape tree navigation engine (`no_std + alloc`, zero external dependencies).
//!
//! Executes dialect-neutral [`crate::ir::nav::NavPlan`]s compiled by JSONPath (RFC 9535),
//! XPath 1.0, and CSS Selectors Level 4 directly over immutable [`TreeTape`]s with:
//! - Lazy `4 B/node` parent sidecar (`0 B` on forward-only queries) and Rightmost-Spine Climbing
//!   `prev_sibling`.
//! - Virtual XML namespace handles (`0x8000_0000 | vns_id`) and single-`u64` W3C document order.
//! - Four linear-guaranteed evaluators: Interval-Frontier ASTA, Bit-Parallel ASTA,
//!   Reverse-Preorder Sibling-Folding Stack Automaton (`:has()` / twig), and Grust Staircase
//!   Pruning.
//! - Bounded Thompson NFA for RFC 9485 I-Regexp with exact Unicode General Category lookup.

#![forbid(unsafe_code)]

mod automata;
mod eval;
mod index;
mod iregexp;
mod pred;
mod unicat;

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::ir::nav::{DisplaySuffix, NavPlan};
use crate::model::TreeTape;

pub use index::{
    ElementView, NO_PARENT, TapeBitSet, TapeElementView, TapeIndex, VNS_TAG, VirtualNs, is_vns,
};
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
    /// Snapshot of virtual XML namespace bindings referenced by any `VNS_TAG`-tagged handles.
    pub virtual_namespaces: Vec<VirtualNs>,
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
