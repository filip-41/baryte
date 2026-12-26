//! 3-tier multi-format Schema Validator (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`).
//!
//! - **Tier 1 (`DemandSink`):** Zero-tape streaming RFC 8259 JSON validator with
//!   `SinkAction::SkipSubtree`, fail-fast `SinkAction::Abort`, O(1)-per-depth frame stack, safe
//!   byte-by-byte `Automaton::next_state` + `WhiteSpaceMode` regex stepping, and localized
//!   subtree spooling only for Tier 2/3 descendants.
//! - **Tier 2 (`TreeTape` + XSD 1.0 + `VectorBatch`):** Backtracking combinators, exact
//!   `Decimal128` bounds/`multipleOf`, Unicode scalar-value lengths, RFC format validators,
//!   XSD 1.0 `CountingAutomaton` + namespaces + `xsi:nil`, and `#[cfg(feature = "__columnar")]`
//!   vectorized pushdown over `VectorBatch`.
//! - **Tier 3 (`DynamicScopeStack` + `AnnotState`):** Draft 2019-09 / 2020-12 bookended
//!   `$dynamicRef`/`$recursiveRef` resolution and `unevaluatedProperties`/`unevaluatedItems`
//!   annotation lattice with schema-false discard, cousin isolation, and `max_steps` DoS guard.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::Write as _;
use core::net::{Ipv4Addr, Ipv6Addr};

use regex_automata::dfa::Automaton;
use regex_automata::nfa::thompson::pikevm;
use regex_automata::util::start;
use regex_automata::{Anchored, Input};

use crate::formats::json::{self, ParseOptions};
use crate::model::diag::{SqCheckResult, SqFinding, SqLoc, SqSeverity};
#[cfg(feature = "__columnar")]
use crate::model::write::write_json_escaped_str;
use crate::model::{
    DemandSink, Node, NodeKind as TapeKind, NodeRole as TapeRole, ParseErrorKind, SinkAction,
    TreeTape, node_flags as tape_flags, unescape_json_string,
};

use super::ir::{
    BinSpec, BinaryEncoding, Constraint, Decimal128, ExecTier, NodeKind, NormalizedPattern,
    NumSpec, POW10_U128, RegexDialect, SchemaDoc, SchemaLiteral, SchemaNode, SchemaNodeId,
    SchemaType, StrSpec, StringFormat, SymbolId, WhiteSpaceMode, node_flags, normalize_pattern,
    push_json_pointer_seg, splitmix64, splitmix64_bytes,
};

#[cfg(feature = "__columnar")]
use super::ir::ObjectSpec;

#[cfg(feature = "fmt-xml")]
use super::ir::{
    CounterOp, CountingAutomaton, GlushkovMatch, XsdAttrUseKind, XsdComplexSpec, XsdContentModel,
    XsdProcessContents, XsdSimpleVariety,
};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, ScalarValue, ValidityBitmap, VectorBatch,
    cmp_decimal_vs_f64,
};
#[cfg(feature = "__columnar")]
use crate::model::write::{JsonSink, write_col_row_json};

/// Default maximum diagnostic errors recorded before stopping.
const DEFAULT_MAX_ERRORS: usize = 64;
/// Default maximum evaluation steps permitted per validation call.
const DEFAULT_MAX_STEPS: usize = 10_000_000;
/// Default maximum instance nesting depth.
const DEFAULT_MAX_DEPTH: usize = 256;
const MAX_DYN_SCOPE_DEPTH: usize = 128;

/// Configuration options controlling schema validation execution and resource limits.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ValidateOptions {
    /// Maximum number of errors recorded before truncating validation (default `64`).
    pub max_errors: usize,
    /// Stop immediately on the first validation failure (default `false`).
    pub fail_fast: bool,
    /// Optional override for JSON Schema `format` assertion enforcement (`None` uses schema setting).
    pub assert_format: Option<bool>,
    /// Maximum schema-evaluation steps permitted before aborting with `truncated = true` (default `10_000_000`).
    pub max_steps: usize,
    /// Maximum container nesting depth permitted during validation (default `256`).
    pub max_depth: usize,
}

impl Default for ValidateOptions {
    fn default() -> Self {
        Self {
            max_errors: DEFAULT_MAX_ERRORS,
            fail_fast: false,
            assert_format: None,
            max_steps: DEFAULT_MAX_STEPS,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

impl ValidateOptions {
    /// Returns options configured to stop on the first error (`fail_fast = true`, `max_errors = 1`).
    #[inline]
    #[must_use]
    pub fn fail_fast() -> Self {
        Self {
            max_errors: 1,
            fail_fast: true,
            ..Self::default()
        }
    }
}

/// Caller-owned reusable validation scratch buffers and regex caches (zero global state).
#[derive(Default)]
pub struct ValidateScratch {
    pikevm_cache: Option<pikevm::Cache>,
    unescape_buf: Vec<u8>,
    unescape_buf2: Vec<u8>,
    t1_frames: Vec<StreamFrame>,
    unique_elems: Vec<UniqueElem>,
}

impl ValidateScratch {
    /// Creates an empty reusable [`ValidateScratch`] without allocating.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pikevm_cache: None,
            unescape_buf: Vec::new(),
            unescape_buf2: Vec::new(),
            t1_frames: Vec::new(),
            unique_elems: Vec::new(),
        }
    }
    /// Clears scratch byte buffers while retaining allocated capacities for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.unescape_buf.clear();
        self.unescape_buf2.clear();
        self.t1_frames.clear();
        self.unique_elems.clear();
    }
}

impl core::fmt::Debug for ValidateScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ValidateScratch")
            .field("has_pikevm_cache", &self.pikevm_cache.is_some())
            .finish()
    }
}

/// Parallel structured metadata for a single schema validation failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationDetail {
    /// Stable machine-readable rule identifier (e.g. `"type"`, `"required"`, `"minimum"`, `"pattern"`).
    pub rule_id: &'static str,
    /// RFC 6901 JSON Pointer (or XML element path) to the failing instance location.
    pub instance_path: String,
    /// Schema node identifier path (e.g. `"#node/4"`).
    pub schema_path: String,
}

/// Execution counters collected during validation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ValidationStats {
    /// Total schema-node evaluation steps executed.
    pub steps: usize,
    /// Number of unconstrained subtrees pruned via `SinkAction::SkipSubtree` in Tier 1.
    pub skipped_subtrees: usize,
    /// Number of localized Tier 2/3 subtrees spooled from Tier 1 streaming.
    pub spooled_subtrees: usize,
    /// Number of rows evaluated (populated by `validate_batch`).
    pub rows_validated: usize,
}

/// Complete schema validation result pairing [`SqCheckResult`] with structured schema details.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationReport {
    /// `true` iff zero validation errors occurred.
    pub valid: bool,
    /// Structured findings in Layer-3 diagnostic format (zero allocations on valid inputs).
    pub result: SqCheckResult,
    /// Parallel per-finding rule and pointer metadata (aligned 1:1 with `result.findings`).
    pub details: Vec<ValidationDetail>,
    /// Highest execution tier actually invoked during validation.
    pub max_tier_used: ExecTier,
    /// `true` if validation stopped early due to `fail_fast`, `max_errors`, `max_steps`, or `max_depth`.
    pub truncated: bool,
    /// Execution statistics.
    pub stats: ValidationStats,
}

type Span = Option<(usize, usize)>;
use super::ir::SchemaNodeId as Id;
type Doc = SchemaDoc;
type Opts = ValidateOptions;
type Sc = ValidateScratch;
type Ann = AnnotState;
type Rep = ValidationReport;
#[cfg(feature = "__columnar")]
type Col<'a> = ColumnVector<'a>;
#[cfg(feature = "__columnar")]
type Batch<'a> = VectorBatch<'a>;
fn ok_report(max_tier_used: ExecTier, stats: ValidationStats) -> Rep {
    ValidationReport {
        valid: true,
        result: SqCheckResult::default(),
        details: Vec::new(),
        max_tier_used,
        truncated: false,
        stats,
    }
}

// Failure-only diagnostic collector

enum PathSeg {
    Key(String),
    Index(usize),
}

#[derive(Default)]
struct Diag {
    max_errors: usize,
    fail_fast: bool,
    base_offset: usize,
    fmt: &'static str,
    prefix: String,
    path: Vec<PathSeg>,
    result: SqCheckResult,
    details: Vec<ValidationDetail>,
    truncated: bool,
    silent: bool,
    silent_failed: bool,
}

impl Diag {
    fn new(opts: &ValidateOptions, fmt: &'static str) -> Self {
        Self {
            max_errors: if opts.fail_fast {
                1
            } else {
                opts.max_errors.max(1)
            },
            fail_fast: opts.fail_fast,
            fmt,
            ..Self::default()
        }
    }
    fn sub_opts(&self, opts: &Opts, steps_used: Option<usize>) -> Opts {
        let mut so = opts.clone();
        so.max_errors = self.max_errors.saturating_sub(self.result.error_count);
        if let Some(s) = steps_used {
            so.max_steps = opts.max_steps.saturating_sub(s);
        }
        so
    }
    fn at_limit(&self) -> bool {
        if self.silent {
            self.silent_failed
        } else {
            self.result.error_count >= self.max_errors
        }
    }
    fn push_k(&mut self, k: &str) {
        if !self.silent {
            self.path.push(PathSeg::Key(String::from(k)));
        }
    }
    fn push_i(&mut self, i: usize) {
        if !self.silent {
            self.path.push(PathSeg::Index(i));
        }
    }
    fn pop(&mut self) {
        if !self.silent {
            self.path.pop();
        }
    }
    fn fmt_path(&self) -> String {
        let mut out = self.prefix.clone();
        for seg in &self.path {
            match seg {
                PathSeg::Key(k) => push_json_pointer_seg(&mut out, k),
                PathSeg::Index(i) => {
                    let _ = write!(out, "/{i}");
                }
            }
        }
        out
    }
    #[cold]
    fn err(&mut self, rule: &'static str, nid: SchemaNodeId, span: Span, msg: &str) {
        if self.silent {
            self.silent_failed = true;
            return;
        }
        if self.result.error_count >= self.max_errors {
            self.truncated = true;
            return;
        }
        let loc = span.map(|(o, length)| SqLoc {
            offset: self.base_offset.saturating_add(o),
            length,
            line: None,
            column: None,
            format: Some(String::from(self.fmt)),
            file: None,
        });
        let schema_path = if nid.is_none() {
            String::from("#")
        } else {
            format!("#node/{}", nid.0)
        };
        self.result.push(SqFinding {
            severity: SqSeverity::Error,
            message: String::from(msg),
            loc,
        });
        self.details.push(ValidationDetail {
            rule_id: rule,
            instance_path: self.fmt_path(),
            schema_path,
        });
        self.truncated |= self.result.error_count >= self.max_errors && self.fail_fast;
    }
    #[cfg(feature = "__columnar")]
    #[cold]
    fn err_row(&mut self, row: usize, col: Option<&str>, rule: &'static str, nid: SchemaNodeId) {
        self.push_i(row);
        if let Some(c) = col {
            self.push_k(c);
        }
        self.err(rule, nid, None, rule);
        if col.is_some() {
            self.pop();
        }
        self.pop();
    }
    fn merge(&mut self, rep: ValidationReport, row_pfx: Option<(usize, Option<&str>)>) {
        self.truncated |= rep.truncated;
        for (f, mut d) in rep.result.findings.into_iter().zip(rep.details) {
            if self.result.error_count >= self.max_errors {
                self.truncated = true;
                break;
            }
            if let Some((row, col)) = row_pfx {
                let mut full = format!("/{row}");
                if let Some(c) = col {
                    push_json_pointer_seg(&mut full, c);
                }
                full.push_str(&d.instance_path);
                d.instance_path = full;
            }
            self.result.push(f);
            self.details.push(d);
        }
    }
    fn finish(self, max_tier_used: ExecTier, stats: ValidationStats) -> Rep {
        Rep {
            valid: self.result.is_ok(),
            result: self.result,
            details: self.details,
            max_tier_used,
            truncated: self.truncated,
            stats,
        }
    }
}

// Public Entrypoints

/// Validates raw UTF-8 RFC 8259 JSON bytes against a compiled [`SchemaDoc`].
#[must_use]
pub fn validate_json_bytes(
    doc: &SchemaDoc,
    src: &[u8],
    opts: &ValidateOptions,
    scratch: &mut ValidateScratch,
) -> ValidationReport {
    validate_json_node(doc, doc.root, src, opts, scratch)
}

pub(crate) fn validate_json_node(
    doc: &SchemaDoc,
    root: SchemaNodeId,
    src: &[u8],
    opts: &ValidateOptions,
    scratch: &mut ValidateScratch,
) -> ValidationReport {
    if root.is_none() || doc.nodes.is_empty() {
        return ok_report(ExecTier::Tier1Stream, ValidationStats::default());
    }
    if can_stream_node(doc, root) {
        return validate_json_tier1(doc, root, src, opts, scratch);
    }
    let po = ParseOptions {
        max_depth: opts.max_depth.max(1),
        ..ParseOptions::default()
    };
    match json::build_with_options(src, po) {
        Ok(tape) => validate_tape_node(doc, root, &tape, 0, opts, scratch, 0, ""),
        Err(e) => syntax_err(
            opts,
            "json",
            usize::try_from(e.offset).unwrap_or(usize::MAX),
            &format!("JSON syntax error: {e}"),
        ),
    }
}

/// Validates a parsed [`TreeTape`] against a compiled [`SchemaDoc`].
#[must_use]
pub fn validate_tape(
    doc: &SchemaDoc,
    tape: &TreeTape<'_>,
    opts: &ValidateOptions,
    scratch: &mut ValidateScratch,
) -> ValidationReport {
    if doc.root.is_none() || doc.nodes.is_empty() {
        return ok_report(ExecTier::Tier1Stream, ValidationStats::default());
    }
    if tape.nodes().is_empty() {
        let mut d = Diag::new(opts, "tape");
        d.err("empty", doc.root, Some((0, 0)), "empty tape");
        return d.finish(ExecTier::Tier2TapeVec, ValidationStats::default());
    }
    validate_tape_node(doc, doc.root, tape, 0, opts, scratch, 0, "")
}

/// Validates raw UTF-8 XML 1.0 + Namespaces bytes against a compiled XSD 1.0 [`SchemaDoc`].
#[cfg(feature = "fmt-xml")]
#[must_use]
pub fn validate_xml_bytes(
    doc: &SchemaDoc,
    src: &[u8],
    opts: &ValidateOptions,
    scratch: &mut ValidateScratch,
) -> ValidationReport {
    validate_xml_node(doc, doc.root, src, opts, scratch)
}

#[cfg(feature = "fmt-xml")]
pub(crate) fn validate_xml_node(
    doc: &SchemaDoc,
    root: SchemaNodeId,
    src: &[u8],
    opts: &ValidateOptions,
    scratch: &mut ValidateScratch,
) -> ValidationReport {
    if root.is_none() || doc.nodes.is_empty() {
        return ok_report(ExecTier::Tier1Stream, ValidationStats::default());
    }
    match crate::formats::xml::parse_xml_to_tape_with_depth(src, opts.max_depth.max(1)) {
        Ok((tape, _)) => {
            if tape.nodes().is_empty() {
                let mut d = Diag::new(opts, "xml");
                d.err("empty", root, Some((0, 0)), "empty tape");
                return d.finish(ExecTier::Tier2TapeVec, ValidationStats::default());
            }
            validate_tape_node(doc, root, &tape, 0, opts, scratch, 0, "")
        }
        Err(e) => syntax_err(opts, "xml", 0, &format!("XML syntax error: {e:?}")),
    }
}

/// Validates a columnar [`VectorBatch`] against a compiled [`SchemaDoc`].
#[cfg(feature = "__columnar")]
#[must_use]
pub fn validate_batch(
    doc: &SchemaDoc,
    batch: &VectorBatch<'_>,
    opts: &ValidateOptions,
    scratch: &mut ValidateScratch,
) -> ValidationReport {
    validate_batch_impl(doc, batch, None, opts, scratch)
}

/// Validates a columnar [`VectorBatch`] with explicit column names mapped onto `doc`'s object schema.
#[cfg(feature = "__columnar")]
#[must_use]
pub fn validate_batch_named(
    doc: &SchemaDoc,
    batch: &VectorBatch<'_>,
    col_names: &[&str],
    opts: &ValidateOptions,
    scratch: &mut ValidateScratch,
) -> ValidationReport {
    validate_batch_impl(doc, batch, Some(col_names), opts, scratch)
}
fn syntax_err(opts: &Opts, fmt: &'static str, off: usize, msg: &str) -> Rep {
    let mut d = Diag::new(opts, fmt);
    d.err("syntax", Id::NONE, Some((off, 1)), msg);
    d.finish(ExecTier::Tier1Stream, ValidationStats::default())
}

// Inline Bitset (reused by Tier 1 required tracking & Tier 3 unevaluated* annotations)

#[derive(Clone, Default)]
struct AnnotState {
    inline: u64,
    spill: Vec<u64>,
    all: bool,
}
impl AnnotState {
    fn mark(&mut self, i: usize) {
        if self.all {
            return;
        }
        if i < 64 {
            self.inline |= 1u64 << i;
        } else {
            let w = (i / 64) - 1;
            if w >= self.spill.len() {
                self.spill.resize(w + 1, 0);
            }
            self.spill[w] |= 1u64 << (i % 64);
        }
    }
    fn is_marked(&self, i: usize) -> bool {
        self.all
            || if i < 64 {
                ((self.inline >> i) & 1) != 0
            } else {
                self.spill
                    .get((i / 64) - 1)
                    .is_some_and(|&w| ((w >> (i % 64)) & 1) != 0)
            }
    }
    fn merge(&mut self, o: &Self) {
        if o.all {
            self.all = true;
            return;
        }
        if self.all {
            return;
        }
        self.inline |= o.inline;
        if o.spill.len() > self.spill.len() {
            self.spill.resize(o.spill.len(), 0);
        }
        for (d, &s) in self.spill.iter_mut().zip(&o.spill) {
            *d |= s;
        }
    }
}

// Tier 1: Direct DemandSink Streaming JSON Validator
#[inline]
fn can_stream_node(doc: &SchemaDoc, mut id: SchemaNodeId) -> bool {
    if doc.compiled {
        return doc
            .node(id)
            .is_some_and(|n| (n.flags & node_flags::CAN_STREAM) != 0);
    }
    let is_c = |l: &SchemaLiteral| matches!(l, SchemaLiteral::Array(_) | SchemaLiteral::Object(_));
    for _ in 0..32 {
        let Some(n) = doc.node(id) else { return false };
        if n.tier != ExecTier::Tier1Stream {
            return false;
        }
        return match n.kind {
            NodeKind::True
            | NodeKind::False
            | NodeKind::TypeGuard
            | NodeKind::Numeric
            | NodeKind::String
            | NodeKind::Binary => true,
            NodeKind::Const => doc
                .literals
                .get(n.payload_a as usize)
                .is_none_or(|l| !is_c(l)),
            NodeKind::Enum => {
                !matches!(doc.constraint(id), Constraint::Enum(ls) if ls.iter().any(is_c))
            }
            NodeKind::Object => {
                let o = &doc.obj_specs[n.payload_a as usize];
                o.dep_required.is_empty()
                    && o.dep_schemas.is_empty()
                    && o.unevaluated_props.is_none()
                    && o.pattern_props.is_empty()
                    && o.property_names.is_none()
            }
            NodeKind::Array => {
                let a = &doc.arr_specs[n.payload_a as usize];
                !a.unique_items && a.contains.is_none() && a.unevaluated_items.is_none()
            }
            NodeKind::StaticRef => {
                id = SchemaNodeId(n.payload_a);
                continue;
            }
            _ => false,
        };
    }
    false
}
#[inline]
fn cont_bit(kind: TapeKind) -> SchemaType {
    if kind == TapeKind::Object {
        SchemaType::OBJECT
    } else {
        SchemaType::ARRAY
    }
}
#[inline]
fn is_unconstrained_container(doc: &Doc, id: Id, kind: TapeKind) -> bool {
    if doc.compiled {
        let bit = if kind == TapeKind::Object {
            node_flags::UNCONSTRAINED_OBJ
        } else {
            node_flags::UNCONSTRAINED_ARR
        };
        return doc.node(id).is_some_and(|n| (n.flags & bit) != 0);
    }
    let Some(n) = doc.node(doc.deref_static(id)) else {
        return false;
    };
    if !n.types.contains(cont_bit(kind)) && n.kind != NodeKind::True {
        return false;
    }
    let is_t = |x| matches!(doc.constraint(doc.deref_static(x)), Constraint::True);
    match n.kind {
        NodeKind::True
        | NodeKind::TypeGuard
        | NodeKind::Numeric
        | NodeKind::String
        | NodeKind::Binary => true,
        NodeKind::Object => {
            kind == TapeKind::Array || {
                let o = &doc.obj_specs[n.payload_a as usize];
                o.props.is_empty()
                    && o.required.is_empty()
                    && o.pattern_props.is_empty()
                    && o.property_names.is_none()
                    && o.additional_props.is_none_or(is_t)
                    && o.unevaluated_props.is_none()
                    && o.dep_required.is_empty()
                    && o.dep_schemas.is_empty()
                    && o.min_props == 0
                    && o.max_props.is_none()
            }
        }
        NodeKind::Array => {
            kind == TapeKind::Object || {
                let a = &doc.arr_specs[n.payload_a as usize];
                a.prefix_items_len == 0
                    && a.items.is_none_or(is_t)
                    && a.contains.is_none()
                    && a.unevaluated_items.is_none()
                    && a.min_items == 0
                    && a.max_items.is_none()
                    && !a.unique_items
            }
        }
        _ => false,
    }
}
fn decode_raw_str<'a>(raw: &'a [u8], flags: u16, buf: &'a mut Vec<u8>) -> Cow<'a, str> {
    if (flags & tape_flags::NEEDS_DECODE) != 0 && unescape_json_string(raw, buf).is_ok() {
        String::from_utf8_lossy(buf)
    } else {
        String::from_utf8_lossy(raw)
    }
}

#[derive(Clone, Copy)]
struct UniqueElem {
    hash: u64,
    kind: TapeKind,
    lo: usize,
    len: u32,
    flags: u16,
}

#[derive(Clone, Copy)]
struct UniqueArrState {
    base: usize,
    arr_start: usize,
    has_container: bool,
    dup_found: bool,
}

enum StreamFrame {
    Obj(Id, u32, u32, Ann, Option<Id>, Option<(usize, usize, u16)>),
    Arr(Id, u32, u32, bool, Option<UniqueArrState>),
    Spool(usize, usize, Id),
}

struct T1Sink<'a> {
    doc: &'a SchemaDoc,
    root: Id,
    src: &'a [u8],
    opts: &'a ValidateOptions,
    scratch: &'a mut ValidateScratch,
    diag: Diag,
    frames: Vec<StreamFrame>,
    stats: ValidationStats,
    tier: ExecTier,
    root_pending: bool,
}

impl T1Sink<'_> {
    #[cold]
    fn fmt_path(&self) -> String {
        let mut out = String::new();
        let mut tmp = Vec::new();
        for f in &self.frames {
            match *f {
                StreamFrame::Obj(_, _, _, _, _, Some((lo, len, flags))) => {
                    let raw = self.src.get(lo..lo.saturating_add(len)).unwrap_or(&[]);
                    let ks = decode_raw_str(raw, flags, &mut tmp);
                    push_json_pointer_seg(&mut out, &ks);
                }
                StreamFrame::Arr(_, _, next_idx, true, _) => {
                    let _ = write!(out, "/{}", next_idx.saturating_sub(1));
                }
                _ => {}
            }
        }
        out
    }
    #[cold]
    fn patch_paths(&mut self, prev_len: usize) {
        if self.diag.details.len() > prev_len {
            let p = self.fmt_path();
            for d in &mut self.diag.details[prev_len..] {
                d.instance_path.clone_from(&p);
            }
        }
    }
    #[cold]
    fn err(&mut self, rule: &'static str, sid: SchemaNodeId, off: usize) {
        let prev = self.diag.details.len();
        self.diag.err(rule, sid, Some((off, 1)), rule);
        self.patch_paths(prev);
    }
    #[inline]
    fn finish_value(&mut self) {
        match self.frames.last_mut() {
            Some(StreamFrame::Obj(_, _, _, _, _, cur_key)) => *cur_key = None,
            Some(StreamFrame::Arr(_, _, _, in_elem, _)) => *in_elem = false,
            _ => {}
        }
    }
    #[inline]
    fn step(&mut self) -> bool {
        self.stats.steps += 1;
        if self.stats.steps > self.opts.max_steps {
            return self.step_overflow();
        }
        !self.diag.at_limit()
    }
    #[cold]
    fn step_overflow(&mut self) -> bool {
        self.diag.truncated = true;
        let prev = self.diag.details.len();
        self.diag
            .err("max-steps", SchemaNodeId::NONE, None, "step limit exceeded");
        self.patch_paths(prev);
        false
    }
    #[inline]
    fn take_expected(&mut self) -> Option<SchemaNodeId> {
        if self.root_pending {
            self.root_pending = false;
            return Some(self.root);
        }
        match self.frames.last_mut() {
            Some(StreamFrame::Obj(_, _, _, _, pending, _)) => pending.take(),
            Some(StreamFrame::Arr(_, arr_idx, index, in_elem, _)) => {
                let idx = *index;
                *index = index.saturating_add(1);
                *in_elem = true;
                let arr = &self.doc.arr_specs[*arr_idx as usize];
                if arr.prefix_items_len == 0 {
                    arr.items
                } else {
                    self.doc
                        .prefix_items(arr)
                        .get(idx as usize)
                        .copied()
                        .or(arr.items)
                }
            }
            _ => None,
        }
    }
    #[cold]
    fn spool(&mut self, s0: usize, s1: usize, sid: SchemaNodeId) {
        self.stats.spooled_subtrees += 1;
        self.tier = self.tier.max(ExecTier::Tier2TapeVec);
        let Some(sub) = self.src.get(s0..s1) else {
            self.diag.truncated = true;
            let prev = self.diag.details.len();
            self.diag
                .err("spool", sid, Some((s0, 1)), "subtree slice out of bounds");
            self.patch_paths(prev);
            return;
        };
        let po = ParseOptions {
            max_depth: self.opts.max_depth.saturating_sub(self.frames.len()).max(1),
            ..ParseOptions::default()
        };
        let tape = match json::build_with_options(sub, po) {
            Ok(t) => t,
            Err(e) => {
                self.diag.truncated = true;
                let off = s0.saturating_add(usize::try_from(e.offset).unwrap_or(0));
                let prev = self.diag.details.len();
                self.diag.err(
                    "syntax",
                    sid,
                    Some((off, 1)),
                    &format!("JSON syntax error in spooled subtree: {e}"),
                );
                self.patch_paths(prev);
                return;
            }
        };
        let so = self.diag.sub_opts(self.opts, Some(self.stats.steps));
        let pfx = self.fmt_path();
        let rep = validate_tape_node(self.doc, sid, &tape, 0, &so, self.scratch, s0, &pfx);
        self.stats.steps = self.stats.steps.saturating_add(rep.stats.steps);
        self.tier = self.tier.max(rep.max_tier_used);
        self.diag.merge(rep, None);
    }
    #[inline]
    fn record_unique_scalar(&mut self, st: usize, n: u32, k: TapeKind, f: u16) {
        let Some(StreamFrame::Arr(arr_sid, _, _, _, Some(uq))) = self.frames.last_mut() else {
            return;
        };
        if uq.dup_found || uq.has_container {
            return;
        }
        let (arr_sid, base) = (*arr_sid, uq.base);
        let raw = self
            .src
            .get(st..st.saturating_add(n as usize))
            .unwrap_or(&[]);
        let hash = scalar_json_hash(k, raw, f, &mut self.scratch.unescape_buf);
        let cur = UniqueElem {
            hash,
            kind: k,
            lo: st,
            len: n,
            flags: f,
        };
        let prev_len = self.scratch.unique_elems.len() - base;
        if prev_len <= 16 {
            let mut is_dup = false;
            for i in base..base + prev_len {
                let prev = self.scratch.unique_elems[i];
                if prev.hash == hash
                    && scalar_json_eq(
                        self.src,
                        prev,
                        cur,
                        &mut self.scratch.unescape_buf,
                        &mut self.scratch.unescape_buf2,
                    )
                {
                    is_dup = true;
                    break;
                }
            }
            if is_dup {
                if let Some(StreamFrame::Arr(_, _, _, _, Some(uq))) = self.frames.last_mut() {
                    uq.dup_found = true;
                }
                self.err("uniqueItems", arr_sid, st);
                return;
            }
        }
        self.scratch.unique_elems.push(cur);
    }
    #[cold]
    fn finish_unique_large_or_container(
        &mut self,
        arr_sid: Id,
        uq: UniqueArrState,
        close_off: usize,
    ) {
        if uq.dup_found {
            self.scratch.unique_elems.truncate(uq.base);
            return;
        }
        if uq.has_container {
            self.scratch.unique_elems.truncate(uq.base);
            let Some(sub) = self.src.get(uq.arr_start..close_off.saturating_add(1)) else {
                return;
            };
            let rem = self.opts.max_depth.saturating_sub(self.frames.len()).max(1);
            let po = ParseOptions {
                max_depth: rem,
                ..ParseOptions::default()
            };
            let Ok(tape) = json::build_with_options(sub, po) else {
                self.diag.truncated = true;
                self.err("max-depth", arr_sid, close_off);
                return;
            };
            let items = tape_children(&tape, 0);
            if items.len() <= 1 {
                return;
            }
            let mut hs: Vec<_> = items
                .iter()
                .enumerate()
                .map(|(i, &ti)| (tape_hash(&tape, ti, &mut self.scratch.unescape_buf, rem), i))
                .collect();
            hs.sort_unstable_by_key(|&(h, _)| h);
            for i in 0..hs.len() {
                for &(hj, j) in &hs[i + 1..] {
                    if hj != hs[i].0 {
                        break;
                    }
                    match tape_eq(
                        &tape,
                        items[hs[i].1],
                        items[j],
                        &mut self.scratch.unescape_buf,
                        &mut self.scratch.unescape_buf2,
                        rem,
                    ) {
                        Some(true) => {
                            self.err("uniqueItems", arr_sid, close_off);
                            return;
                        }
                        Some(false) => {}
                        None => {
                            self.diag.truncated = true;
                            self.err("max-depth", arr_sid, close_off);
                            return;
                        }
                    }
                }
            }
            return;
        }
        let count = self.scratch.unique_elems.len() - uq.base;
        if count > 16 {
            self.scratch.unique_elems[uq.base..].sort_unstable_by_key(|e| e.hash);
            let end = self.scratch.unique_elems.len();
            'outer: for i in uq.base..end {
                let ei = self.scratch.unique_elems[i];
                for j in (i + 1)..end {
                    let ej = self.scratch.unique_elems[j];
                    if ej.hash != ei.hash {
                        break;
                    }
                    if scalar_json_eq(
                        self.src,
                        ei,
                        ej,
                        &mut self.scratch.unescape_buf,
                        &mut self.scratch.unescape_buf2,
                    ) {
                        self.err("uniqueItems", arr_sid, ej.lo);
                        break 'outer;
                    }
                }
            }
        }
        self.scratch.unique_elems.truncate(uq.base);
    }
    #[inline]
    fn on_key(&mut self, lo: u64, len: u32, flags: u16) -> SinkAction {
        let Some(StreamFrame::Obj(sid, obj_idx, count, seen, pending, cur_key)) =
            self.frames.last_mut()
        else {
            return SinkAction::Continue;
        };
        let (sid, obj_idx, st) = (*sid, *obj_idx, lo as usize);
        *count = count.saturating_add(1);
        *cur_key = None;
        let (cur_cnt, raw) = (
            *count,
            self.src
                .get(st..st.saturating_add(len as usize))
                .unwrap_or(&[]),
        );
        let obj = &self.doc.obj_specs[obj_idx as usize];
        let skip = if let Some(cobj) = self.doc.compiled_objs.get(obj_idx as usize) {
            let key_bytes: &[u8] = if (flags & tape_flags::NEEDS_DECODE) != 0
                && unescape_json_string(raw, &mut self.scratch.unescape_buf).is_ok()
            {
                &self.scratch.unescape_buf
            } else {
                raw
            };
            let hit = cobj.lookup_bytes(&self.doc.symbols, key_bytes);
            if let Some((ps, ri)) = hit {
                if ri != u32::MAX {
                    if ri < 64 {
                        seen.inline |= 1u64 << ri;
                    } else {
                        seen.mark(ri as usize);
                    }
                }
                if !ps.is_none() {
                    let is_t = self
                        .doc
                        .node(ps)
                        .is_some_and(|n| (n.flags & node_flags::IS_TRUE) != 0);
                    if is_t {
                        *pending = None;
                        true
                    } else {
                        *pending = Some(ps);
                        false
                    }
                } else if cobj.add_props_is_true {
                    *pending = None;
                    true
                } else {
                    *pending = cobj.add_props;
                    false
                }
            } else if cobj.add_props_is_true {
                *pending = None;
                true
            } else {
                *pending = cobj.add_props;
                false
            }
        } else {
            let matched = {
                let ks = decode_raw_str(raw, flags, &mut self.scratch.unescape_buf);
                self.doc.symbols.lookup(&ks).and_then(|sym| {
                    if let Ok(ri) = obj.required.binary_search(&sym) {
                        seen.mark(ri);
                    }
                    obj.find_prop(sym).map(|p| p.schema)
                })
            };
            *pending = matched.or(obj.additional_props);
            let sk = pending.is_none_or(|p| {
                matches!(
                    self.doc.constraint(self.doc.deref_static(p)),
                    Constraint::True
                )
            });
            if sk {
                *pending = None;
            }
            sk
        };
        if obj
            .max_props
            .is_some_and(|mp| cur_cnt == mp.saturating_add(1))
        {
            self.err("maxProperties", sid, st);
            if self.diag.at_limit() {
                return SinkAction::Abort;
            }
        }
        if !skip && let Some(StreamFrame::Obj(_, _, _, _, _, ck)) = self.frames.last_mut() {
            *ck = Some((st, len as usize, flags));
        }
        if skip {
            self.stats.skipped_subtrees += 1;
            SinkAction::SkipSubtree
        } else {
            SinkAction::Continue
        }
    }
    #[inline]
    fn cont(&self) -> SinkAction {
        if self.diag.at_limit() {
            SinkAction::Abort
        } else {
            SinkAction::Continue
        }
    }
}

impl DemandSink for T1Sink<'_> {
    type Regs = ();
    fn init_regs(&mut self) {}
    fn finish_regs(&mut self, _: ()) {}
    #[inline]
    fn on_scalar(
        &mut self,
        _: (),
        lo: u64,
        n: u32,
        k: TapeKind,
        r: TapeRole,
        f: u16,
    ) -> ((), SinkAction) {
        if matches!(self.frames.last(), Some(StreamFrame::Spool(..))) {
            return ((), SinkAction::Continue);
        }
        if !self.step() {
            return ((), SinkAction::Abort);
        }
        if r == TapeRole::Key {
            return ((), self.on_key(lo, n, f));
        }
        let st = lo as usize;
        if matches!(
            self.frames.last(),
            Some(StreamFrame::Arr(_, _, _, _, Some(_)))
        ) {
            self.record_unique_scalar(st, n, k, f);
            if self.diag.at_limit() {
                self.finish_value();
                return ((), SinkAction::Abort);
            }
        }
        let schema = self.take_expected();
        if let Some(sid) = schema
            && self.step()
        {
            let en = st.saturating_add(n as usize);
            let raw = self.src.get(st..en).unwrap_or(&[]);
            if can_stream_node(self.doc, sid) {
                let dsid = self.doc.deref_static(sid);
                let prev = self.diag.details.len();
                ScalarCtx {
                    doc: self.doc,
                    opts: self.opts,
                    sc: self.scratch,
                    diag: &mut self.diag,
                }
                .check_json_scalar(dsid, raw, st, k, f);
                if self.diag.details.len() > prev {
                    self.patch_paths(prev);
                }
            } else {
                let handled = self.try_eval_scalar_combinator(sid, raw, st, k, f);
                if !handled {
                    let adj = usize::from(k == TapeKind::String);
                    self.spool(st.saturating_sub(adj), en.saturating_add(adj), sid);
                }
            }
        }
        self.finish_value();
        ((), self.cont())
    }
    fn on_open(&mut self, _: (), lo: u64, kind: TapeKind, _role: TapeRole) -> ((), SinkAction) {
        if let Some(StreamFrame::Spool(_, depth, _)) = self.frames.last_mut() {
            *depth += 1;
            return ((), SinkAction::Continue);
        }
        if !self.step() {
            return ((), SinkAction::Abort);
        }
        if self.frames.len() >= self.opts.max_depth {
            self.diag.truncated = true;
            self.err("max-depth", SchemaNodeId::NONE, lo as usize);
            return ((), SinkAction::Abort);
        }
        if let Some(StreamFrame::Arr(_, _, _, _, Some(uq))) = self.frames.last_mut() {
            uq.has_container = true;
        }
        let schema = self.take_expected();
        let skip = |s: &mut Self, count: bool| {
            s.stats.skipped_subtrees += usize::from(count);
            s.finish_value();
            (
                (),
                if s.diag.at_limit() {
                    SinkAction::Abort
                } else {
                    SinkAction::SkipSubtree
                },
            )
        };
        let Some(raw_sid) = schema.filter(|&id| !is_unconstrained_container(self.doc, id, kind))
        else {
            return skip(self, true);
        };
        if !can_stream_node(self.doc, raw_sid) {
            self.frames
                .push(StreamFrame::Spool(lo as usize, 1, raw_sid));
            return ((), SinkAction::Continue);
        }
        let sid = self.doc.deref_static(raw_sid);
        let Some(&node) = self.doc.node(sid) else {
            return skip(self, false);
        };
        if node.kind == NodeKind::False
            || !node.types.contains(cont_bit(kind))
            || matches!(node.kind, NodeKind::Const | NodeKind::Enum)
        {
            let rule = match node.kind {
                NodeKind::False => "false",
                NodeKind::Const => "const",
                NodeKind::Enum => "enum",
                _ => "type",
            };
            self.err(rule, sid, lo as usize);
            return skip(self, false);
        }
        match (kind, node.kind) {
            (TapeKind::Object, NodeKind::Object) => {
                self.frames.push(StreamFrame::Obj(
                    sid,
                    node.payload_a,
                    0,
                    AnnotState::default(),
                    None,
                    None,
                ));
                ((), SinkAction::Continue)
            }
            (TapeKind::Array, NodeKind::Array) => {
                let arr = &self.doc.arr_specs[node.payload_a as usize];
                let uq = if arr.unique_items {
                    self.tier = self.tier.max(ExecTier::Tier2TapeVec);
                    Some(UniqueArrState {
                        base: self.scratch.unique_elems.len(),
                        arr_start: lo as usize,
                        has_container: false,
                        dup_found: false,
                    })
                } else {
                    None
                };
                self.frames
                    .push(StreamFrame::Arr(sid, node.payload_a, 0, false, uq));
                ((), SinkAction::Continue)
            }
            _ => skip(self, true),
        }
    }
    fn on_close(&mut self, _: (), close_off: u64, _kind: TapeKind) -> ((), SinkAction) {
        if let Some(StreamFrame::Spool(_, depth, _)) = self.frames.last_mut() {
            *depth -= 1;
            if *depth > 0 {
                return ((), SinkAction::Continue);
            }
        }
        let Some(frame) = self.frames.pop() else {
            return ((), SinkAction::Continue);
        };
        let off = close_off as usize;
        match frame {
            StreamFrame::Spool(start, _, schema) => {
                self.spool(start, off.saturating_add(1), schema);
            }
            StreamFrame::Obj(sid, obj_idx, count, seen, _, _) => {
                let obj = &self.doc.obj_specs[obj_idx as usize];
                if count < obj.min_props {
                    self.err("minProperties", sid, off);
                }
                let missing_fast = self
                    .doc
                    .compiled_objs
                    .get(obj_idx as usize)
                    .filter(|c| c.req_len_le64)
                    .map(|c| (seen.inline & c.req_mask_u64) != c.req_mask_u64);
                if missing_fast != Some(false) {
                    for ri in 0..obj.required.len() {
                        if !seen.is_marked(ri) {
                            self.err("required", sid, off);
                            if self.diag.at_limit() {
                                break;
                            }
                        }
                    }
                }
            }
            StreamFrame::Arr(sid, arr_idx, index, _, uq) => {
                let arr = &self.doc.arr_specs[arr_idx as usize];
                if index < arr.min_items {
                    self.err("minItems", sid, off);
                }
                if arr.max_items.is_some_and(|m| index > m) {
                    self.err("maxItems", sid, off);
                }
                if let Some(uq) = uq {
                    if uq.has_container || self.scratch.unique_elems.len() - uq.base > 16 {
                        self.finish_unique_large_or_container(sid, uq, off);
                    } else {
                        self.scratch.unique_elems.truncate(uq.base);
                    }
                }
            }
        }
        self.finish_value();
        ((), self.cont())
    }
}

impl T1Sink<'_> {
    /// Evaluates a Tier 2 boolean combinator (`oneOf`/`anyOf`/`allOf`/`not`/`if-then-else`)
    /// directly on a raw JSON scalar without spooling a `TreeTape`. Returns `false` if any
    /// descendant requires Tier 3 dynamic scope or exceeds depth (caller falls back to `spool`).
    fn try_eval_scalar_combinator(
        &mut self,
        sid: Id,
        raw: &[u8],
        off: usize,
        kind: TapeKind,
        flags: u16,
    ) -> bool {
        if !self.doc.dyn_refs.is_empty() {
            return false;
        }
        let parsed = ParsedScalar::parse(raw, kind, flags, &mut self.scratch.unescape_buf);
        let prev_details = self.diag.details.len();
        let prev_findings = self.diag.result.findings.len();
        let prev_errors = self.diag.result.error_count;
        let prev_warnings = self.diag.result.warning_count;
        let prev_truncated = self.diag.truncated;
        let res = self.eval_scalar_node(sid, &parsed, off, self.frames.len());
        if res.is_none() {
            self.diag.details.truncate(prev_details);
            self.diag.result.findings.truncate(prev_findings);
            self.diag.result.error_count = prev_errors;
            self.diag.result.warning_count = prev_warnings;
            self.diag.truncated = prev_truncated;
            return false;
        }
        if self.diag.details.len() > prev_details {
            self.patch_paths(prev_details);
        }
        true
    }

    #[inline]
    fn check_silent_step_overflow(&mut self, prev_silent: bool) -> bool {
        if self.stats.steps <= self.opts.max_steps {
            return false;
        }
        self.diag.truncated = true;
        if prev_silent {
            self.diag.silent_failed = true;
        } else {
            self.diag
                .err("max-steps", SchemaNodeId::NONE, None, "step limit exceeded");
        }
        true
    }

    fn eval_scalar_node(
        &mut self,
        sid: Id,
        sc: &ParsedScalar<'_>,
        off: usize,
        depth: usize,
    ) -> Option<bool> {
        if depth > self.opts.max_depth {
            return None;
        }
        if !self.step() {
            return Some(false);
        }
        let Some(&node) = self.doc.node(sid) else {
            return Some(false);
        };
        if (node.flags & node_flags::IS_RESOURCE_ROOT) != 0 && !self.doc.dyn_refs.is_empty() {
            return None;
        }
        self.tier = self.tier.max(node.tier);
        match node.kind {
            NodeKind::True | NodeKind::OpaqueCheck => Some(true),
            NodeKind::False => {
                self.diag
                    .err("false", sid, Some((off, sc.raw_len)), "rejected by `false`");
                Some(false)
            }
            NodeKind::StaticRef => self.eval_scalar_node(Id(node.payload_a), sc, off, depth + 1),
            NodeKind::AllOf => {
                let mut ok = true;
                for &cid in self.doc.node_list(node) {
                    if self.diag.at_limit() || self.stats.steps > self.opts.max_steps {
                        return Some(false);
                    }
                    ok &= self.eval_scalar_node(cid, sc, off, depth + 1)?;
                }
                Some(ok)
            }
            NodeKind::AnyOf => {
                let (ps, pf) = (self.diag.silent, self.diag.silent_failed);
                let mut any = false;
                for &cid in self.doc.node_list(node) {
                    (self.diag.silent, self.diag.silent_failed) = (true, false);
                    let r = self.eval_scalar_node(cid, sc, off, depth + 1);
                    (self.diag.silent, self.diag.silent_failed) = (ps, pf);
                    if self.check_silent_step_overflow(ps) {
                        return Some(false);
                    }
                    if r? {
                        any = true;
                        break;
                    }
                }
                if !any {
                    self.diag
                        .err("anyOf", sid, Some((off, sc.raw_len)), "failed all `anyOf`");
                }
                Some(any)
            }
            NodeKind::OneOf => {
                let (ps, pf) = (self.diag.silent, self.diag.silent_failed);
                let mut m = 0usize;
                for &cid in self.doc.node_list(node) {
                    (self.diag.silent, self.diag.silent_failed) = (true, false);
                    let r = self.eval_scalar_node(cid, sc, off, depth + 1);
                    (self.diag.silent, self.diag.silent_failed) = (ps, pf);
                    if self.check_silent_step_overflow(ps) {
                        return Some(false);
                    }
                    if r? {
                        m += 1;
                        if m > 1 {
                            break;
                        }
                    }
                }
                if m == 1 {
                    Some(true)
                } else {
                    self.diag
                        .err("oneOf", sid, Some((off, sc.raw_len)), "oneOf count != 1");
                    Some(false)
                }
            }
            NodeKind::Not => {
                let (ps, pf) = (self.diag.silent, self.diag.silent_failed);
                (self.diag.silent, self.diag.silent_failed) = (true, false);
                let r = self.eval_scalar_node(Id(node.payload_a), sc, off, depth + 1);
                (self.diag.silent, self.diag.silent_failed) = (ps, pf);
                if self.check_silent_step_overflow(ps) {
                    return Some(false);
                }
                if !r? {
                    Some(true)
                } else {
                    self.diag
                        .err("not", sid, Some((off, sc.raw_len)), "matched `not`");
                    Some(false)
                }
            }
            NodeKind::IfThenElse => {
                let cs = self.doc.cond_specs[node.payload_a as usize];
                let (ps, pf) = (self.diag.silent, self.diag.silent_failed);
                (self.diag.silent, self.diag.silent_failed) = (true, false);
                let cond = self.eval_scalar_node(cs.cond, sc, off, depth + 1);
                (self.diag.silent, self.diag.silent_failed) = (ps, pf);
                if self.check_silent_step_overflow(ps) {
                    return Some(false);
                }
                let br = if cond? {
                    cs.then_branch
                } else {
                    cs.else_branch
                };
                match br {
                    Some(b) => self.eval_scalar_node(b, sc, off, depth + 1),
                    None => Some(true),
                }
            }
            NodeKind::TypeGuard
            | NodeKind::Numeric
            | NodeKind::String
            | NodeKind::Binary
            | NodeKind::Const
            | NodeKind::Enum
            | NodeKind::Object
            | NodeKind::Array => {
                let (pe, pf) = (self.diag.result.error_count, self.diag.silent_failed);
                ScalarCtx {
                    doc: self.doc,
                    opts: self.opts,
                    sc: self.scratch,
                    diag: &mut self.diag,
                }
                .check_parsed_scalar(sid, node, sc, off);
                Some(self.diag.result.error_count == pe && self.diag.silent_failed == pf)
            }
            _ => None,
        }
    }
}

fn validate_json_tier1(
    doc: &Doc,
    root: Id,
    src: &[u8],
    opts: &Opts,
    scratch: &mut Sc,
) -> ValidationReport {
    let mut frames = core::mem::take(&mut scratch.t1_frames);
    frames.clear();
    scratch.unique_elems.clear();
    let mut sink = T1Sink {
        doc,
        root,
        src,
        opts,
        scratch,
        diag: Diag::new(opts, "json"),
        frames,
        stats: ValidationStats::default(),
        tier: ExecTier::Tier1Stream,
        root_pending: true,
    };
    let po = ParseOptions {
        max_depth: opts.max_depth.max(1),
        ..ParseOptions::default()
    };
    if let Err(e) = json::parse_with_options(src, &mut sink, po)
        && e.kind != ParseErrorKind::SinkAborted
    {
        let off = usize::try_from(e.offset).unwrap_or(usize::MAX);
        sink.diag.err(
            "syntax",
            SchemaNodeId::NONE,
            Some((off, 1)),
            &format!("JSON syntax error: {e}"),
        );
    }
    let mut reused_frames = sink.frames;
    reused_frames.clear();
    let rep = sink.diag.finish(sink.tier, sink.stats);
    scratch.t1_frames = reused_frames;
    scratch.unique_elems.clear();
    rep
}

// Shared Scalar Validators

#[derive(Clone, Copy)]
enum FastJsonNum {
    /// Exact integer with no `.` or `e`/`E` (`SchemaType::LEX_INT`).
    Int(i64),
    /// Exact normalized decimal with `scale > 0` (`SchemaType::NUMBER`) or `scale == 0` (`SchemaType::MATH_INT`).
    Dec {
        mant: i64,
        scale: u8,
        is_math_int: bool,
    },
    /// Fallback for scientific notation or >18-digit numbers.
    Slow(SchemaType, Option<Decimal128>),
}

impl FastJsonNum {
    #[inline]
    fn parse(raw: &[u8]) -> Self {
        let len = raw.len();
        if len == 0 || len > 19 {
            let (ty, dec) = classify_json_num(raw);
            return Self::Slow(ty, dec);
        }
        let (neg, mut i) = if raw[0] == b'-' {
            (true, 1usize)
        } else {
            (false, 0usize)
        };
        if i >= len || len - i > 18 {
            let (ty, dec) = classify_json_num(raw);
            return Self::Slow(ty, dec);
        }
        let mut mag: i64 = 0;
        while i < len {
            let b = raw[i];
            if b.is_ascii_digit() {
                mag = mag * 10 + i64::from(b - b'0');
                i += 1;
            } else if b == b'.' {
                i += 1;
                let frac_start = i;
                while i < len {
                    let fb = raw[i];
                    if fb.is_ascii_digit() {
                        mag = mag * 10 + i64::from(fb - b'0');
                        i += 1;
                    } else {
                        let (ty, dec) = classify_json_num(raw);
                        return Self::Slow(ty, dec);
                    }
                }
                let mut scale = (i - frac_start) as u8;
                if scale == 0 {
                    let (ty, dec) = classify_json_num(raw);
                    return Self::Slow(ty, dec);
                }
                if mag == 0 {
                    return Self::Dec {
                        mant: 0,
                        scale: 0,
                        is_math_int: true,
                    };
                }
                while scale > 0 && mag % 10 == 0 {
                    mag /= 10;
                    scale -= 1;
                }
                let mant = if neg { -mag } else { mag };
                return Self::Dec {
                    mant,
                    scale,
                    is_math_int: scale == 0,
                };
            } else {
                let (ty, dec) = classify_json_num(raw);
                return Self::Slow(ty, dec);
            }
        }
        Self::Int(if neg { -mag } else { mag })
    }

    #[inline]
    fn schema_type(self) -> SchemaType {
        match self {
            Self::Int(_) => SchemaType::LEX_INT,
            Self::Dec { is_math_int, .. } => {
                if is_math_int {
                    SchemaType::MATH_INT
                } else {
                    SchemaType::NUMBER
                }
            }
            Self::Slow(ty, _) => ty,
        }
    }

    #[inline]
    fn to_decimal(self) -> Option<Decimal128> {
        match self {
            Self::Int(v) => Some(Decimal128 {
                mantissa: i128::from(v),
                scale: 0,
            }),
            Self::Dec { mant, scale, .. } => Some(Decimal128 {
                mantissa: i128::from(mant),
                scale,
            }),
            Self::Slow(_, d) => d,
        }
    }
}

enum ParsedScalarKind<'a> {
    Null,
    Bool(bool),
    Num(FastJsonNum),
    Str(Cow<'a, str>),
    Bytes(&'a [u8]),
}

struct ParsedScalar<'a> {
    kind: ParsedScalarKind<'a>,
    raw_len: usize,
}

impl<'a> ParsedScalar<'a> {
    fn parse(raw: &'a [u8], kind: TapeKind, flags: u16, unesc_buf: &mut Vec<u8>) -> Self {
        let pk = match kind {
            TapeKind::Null => ParsedScalarKind::Null,
            TapeKind::True => ParsedScalarKind::Bool(true),
            TapeKind::False => ParsedScalarKind::Bool(false),
            TapeKind::Number => ParsedScalarKind::Num(FastJsonNum::parse(raw)),
            TapeKind::String => {
                if (flags & tape_flags::NEEDS_DECODE) != 0
                    && unescape_json_string(raw, unesc_buf).is_ok()
                {
                    ParsedScalarKind::Str(Cow::Owned(
                        String::from_utf8_lossy(unesc_buf).into_owned(),
                    ))
                } else {
                    match core::str::from_utf8(raw) {
                        Ok(s) => ParsedScalarKind::Str(Cow::Borrowed(s)),
                        Err(_) => ParsedScalarKind::Str(String::from_utf8_lossy(raw)),
                    }
                }
            }
            TapeKind::Bytes => ParsedScalarKind::Bytes(raw),
            _ => ParsedScalarKind::Null,
        };
        Self {
            kind: pk,
            raw_len: raw.len(),
        }
    }
}

#[inline]
fn scalar_json_hash(kind: TapeKind, raw: &[u8], flags: u16, buf: &mut Vec<u8>) -> u64 {
    match kind {
        TapeKind::Null => splitmix64(1),
        TapeKind::False => splitmix64(2),
        TapeKind::True => splitmix64(3),
        TapeKind::Number => {
            let (m, sc) = match FastJsonNum::parse(raw) {
                FastJsonNum::Int(v) => (i128::from(v), 0u8),
                FastJsonNum::Dec { mant, scale, .. } => (i128::from(mant), scale),
                FastJsonNum::Slow(_, d) => {
                    let n = d.unwrap_or(Decimal128::ZERO).normalize();
                    (n.mantissa, n.scale)
                }
            };
            splitmix64(
                4 ^ splitmix64(m as u64)
                    ^ splitmix64(((m >> 64) as u64).rotate_left(17))
                    ^ u64::from(sc),
            )
        }
        TapeKind::String => {
            let bytes = if (flags & tape_flags::NEEDS_DECODE) != 0
                && unescape_json_string(raw, buf).is_ok()
            {
                buf.as_slice()
            } else {
                raw
            };
            splitmix64(5 ^ splitmix64_bytes(bytes))
        }
        _ => splitmix64(0xFF),
    }
}

fn scalar_json_eq(
    src: &[u8],
    a: UniqueElem,
    b: UniqueElem,
    b1: &mut Vec<u8>,
    b2: &mut Vec<u8>,
) -> bool {
    match (a.kind, b.kind) {
        (k1 @ (TapeKind::Null | TapeKind::True | TapeKind::False), k2) => k1 == k2,
        (TapeKind::Number, TapeKind::Number) => {
            let ra = src.get(a.lo..a.lo + a.len as usize).unwrap_or(&[]);
            let rb = src.get(b.lo..b.lo + b.len as usize).unwrap_or(&[]);
            match (FastJsonNum::parse(ra), FastJsonNum::parse(rb)) {
                (FastJsonNum::Int(x), FastJsonNum::Int(y)) => x == y,
                (FastJsonNum::Int(x), FastJsonNum::Dec { mant, scale, .. })
                | (FastJsonNum::Dec { mant, scale, .. }, FastJsonNum::Int(x)) => {
                    scale == 0 && mant == x
                }
                (
                    FastJsonNum::Dec {
                        mant: m1,
                        scale: s1,
                        ..
                    },
                    FastJsonNum::Dec {
                        mant: m2,
                        scale: s2,
                        ..
                    },
                ) => m1 == m2 && s1 == s2,
                (fa, fb) => matches!(
                    (fa.to_decimal(), fb.to_decimal()),
                    (Some(x), Some(y)) if x.cmp_exact(y) == Ordering::Equal
                ),
            }
        }
        (TapeKind::String, TapeKind::String) => {
            let ra = src.get(a.lo..a.lo + a.len as usize).unwrap_or(&[]);
            let rb = src.get(b.lo..b.lo + b.len as usize).unwrap_or(&[]);
            let sa = if (a.flags & tape_flags::NEEDS_DECODE) != 0
                && unescape_json_string(ra, b1).is_ok()
            {
                b1.as_slice()
            } else {
                ra
            };
            let sb = if (b.flags & tape_flags::NEEDS_DECODE) != 0
                && unescape_json_string(rb, b2).is_ok()
            {
                b2.as_slice()
            } else {
                rb
            };
            sa == sb
        }
        _ => false,
    }
}

fn classify_json_num(raw: &[u8]) -> (SchemaType, Option<Decimal128>) {
    let Ok(s) = core::str::from_utf8(raw) else {
        return (SchemaType::NUMBER, None);
    };
    let dec = Decimal128::from_str_exact(s);
    let ty = match dec {
        Some(d) if d.is_integer() => {
            if !raw.contains(&b'.') && !raw.windows(2).any(|w| matches!(w, b"e-" | b"E-")) {
                SchemaType::LEX_INT
            } else {
                SchemaType::MATH_INT
            }
        }
        _ => SchemaType::NUMBER,
    };
    (ty, dec)
}

#[inline]
fn cmp_dec64_vs_norm(mant: i64, scale: u8, bound: Decimal128) -> Ordering {
    if bound.scale == 0 {
        if bound.mantissa == 0 {
            return mant.cmp(&0);
        }
        if let Some(&p) = POW10_U128.get(usize::from(scale))
            && let Some(scaled) = bound.mantissa.checked_mul(p as i128)
        {
            return i128::from(mant).cmp(&scaled);
        }
    }
    Decimal128 {
        mantissa: i128::from(mant),
        scale,
    }
    .cmp_exact(bound)
}

struct ScalarCtx<'a> {
    doc: &'a SchemaDoc,
    opts: &'a ValidateOptions,
    sc: &'a mut ValidateScratch,
    diag: &'a mut Diag,
}

impl ScalarCtx<'_> {
    fn e(&mut self, rule: &'static str, sid: SchemaNodeId, sp: Span) {
        self.diag.err(rule, sid, sp, rule);
    }
    #[inline]
    fn check_num_fast(&mut self, num_idx: u32, fast: FastJsonNum, sid: Id, sp: Span) {
        if let Some(cn) = self.doc.compiled_nums.get(num_idx as usize) {
            match fast {
                FastJsonNum::Int(v) if cn.i64_fast_ok => {
                    if let Some(lo) = cn.fast_min_i64
                        && v < lo
                    {
                        self.e(
                            if cn.min_exclusive {
                                "exclusiveMinimum"
                            } else {
                                "minimum"
                            },
                            sid,
                            sp,
                        );
                    }
                    if let Some(hi) = cn.fast_max_i64
                        && v > hi
                    {
                        self.e(
                            if cn.max_exclusive {
                                "exclusiveMaximum"
                            } else {
                                "maximum"
                            },
                            sid,
                            sp,
                        );
                    }
                    return;
                }
                FastJsonNum::Dec { mant, scale, .. } if cn.simple_bounds => {
                    if let Some(lo) = cn.min {
                        let ord = cmp_dec64_vs_norm(mant, scale, lo);
                        if ord == Ordering::Less || (cn.min_exclusive && ord == Ordering::Equal) {
                            self.e(
                                if cn.min_exclusive {
                                    "exclusiveMinimum"
                                } else {
                                    "minimum"
                                },
                                sid,
                                sp,
                            );
                        }
                    }
                    if let Some(hi) = cn.max {
                        let ord = cmp_dec64_vs_norm(mant, scale, hi);
                        if ord == Ordering::Greater || (cn.max_exclusive && ord == Ordering::Equal)
                        {
                            self.e(
                                if cn.max_exclusive {
                                    "exclusiveMaximum"
                                } else {
                                    "maximum"
                                },
                                sid,
                                sp,
                            );
                        }
                    }
                    return;
                }
                _ => {}
            }
        }
        match fast.to_decimal() {
            Some(d) => self.check_num(&self.doc.num_specs[num_idx as usize], d, sid, sp),
            None => self.e("number", sid, sp),
        }
    }
    #[inline]
    fn check_parsed_scalar(
        &mut self,
        sid: Id,
        node: SchemaNode,
        sc: &ParsedScalar<'_>,
        off: usize,
    ) {
        let sp = Some((off, sc.raw_len));
        if node.kind == NodeKind::True {
            return;
        }
        if node.kind == NodeKind::False {
            return self.e("false", sid, sp);
        }
        match &sc.kind {
            ParsedScalarKind::Null => {
                if !node.types.contains(SchemaType::NULL) {
                    self.e("type", sid, sp);
                } else {
                    self.check_const_enum(sid, &SchemaLiteral::Null, sp);
                }
            }
            ParsedScalarKind::Bool(b) => {
                if !node.types.contains(SchemaType::BOOL) {
                    self.e("type", sid, sp);
                } else {
                    self.check_const_enum(sid, &SchemaLiteral::Bool(*b), sp);
                }
            }
            ParsedScalarKind::Num(fast) => {
                let ty = fast.schema_type();
                if !node.types.intersects(ty) {
                    self.e("type", sid, sp);
                } else if node.kind == NodeKind::Numeric {
                    self.check_num_fast(node.payload_a, *fast, sid, sp);
                } else if matches!(node.kind, NodeKind::Const | NodeKind::Enum) {
                    match fast.to_decimal() {
                        Some(d) => self.check_const_enum(sid, &SchemaLiteral::Number(d), sp),
                        None => self.e(
                            if node.kind == NodeKind::Const {
                                "const"
                            } else {
                                "enum"
                            },
                            sid,
                            sp,
                        ),
                    }
                }
            }
            ParsedScalarKind::Str(s) => {
                if node.types.contains(SchemaType::STRING) {
                    match node.kind {
                        NodeKind::String => {
                            self.check_str(&self.doc.str_specs[node.payload_a as usize], s, sid, sp)
                        }
                        NodeKind::Const | NodeKind::Enum => {
                            self.check_const_enum_str(sid, s, sp);
                        }
                        _ => {}
                    }
                } else if node.types.contains(SchemaType::BINARY) && node.kind == NodeKind::Binary {
                    self.check_bin(
                        &self.doc.bin_specs[node.payload_a as usize],
                        s.as_bytes(),
                        sid,
                        sp,
                    );
                } else {
                    self.e("type", sid, sp);
                }
            }
            ParsedScalarKind::Bytes(raw) => {
                if !node.types.contains(SchemaType::BINARY) {
                    self.e("type", sid, sp);
                } else if node.kind == NodeKind::Binary {
                    self.check_bin(&self.doc.bin_specs[node.payload_a as usize], raw, sid, sp);
                }
            }
        }
    }
    #[inline]
    fn check_json_scalar(&mut self, sid: Id, raw: &[u8], off: usize, kind: TapeKind, flags: u16) {
        let Some(node) = self.doc.node(sid) else {
            return;
        };
        let sp = Some((off, raw.len()));
        if node.kind == NodeKind::True {
            return;
        }
        if node.kind == NodeKind::False {
            return self.e("false", sid, sp);
        }
        match kind {
            TapeKind::Null | TapeKind::True | TapeKind::False => {
                let (bit, lit) = match kind {
                    TapeKind::Null => (SchemaType::NULL, SchemaLiteral::Null),
                    _ => (
                        SchemaType::BOOL,
                        SchemaLiteral::Bool(kind == TapeKind::True),
                    ),
                };
                if !node.types.contains(bit) {
                    self.e("type", sid, sp);
                } else if matches!(node.kind, NodeKind::Const | NodeKind::Enum) {
                    self.check_const_enum(sid, &lit, sp);
                }
            }
            TapeKind::Number => {
                let fast = FastJsonNum::parse(raw);
                if !node.types.intersects(fast.schema_type()) {
                    self.e("type", sid, sp);
                } else if node.kind == NodeKind::Numeric {
                    self.check_num_fast(node.payload_a, fast, sid, sp);
                } else if matches!(node.kind, NodeKind::Const | NodeKind::Enum) {
                    match fast.to_decimal() {
                        Some(d) => self.check_const_enum(sid, &SchemaLiteral::Number(d), sp),
                        None => self.e(
                            if node.kind == NodeKind::Const {
                                "const"
                            } else {
                                "enum"
                            },
                            sid,
                            sp,
                        ),
                    }
                }
            }
            TapeKind::String => {
                if node.types.contains(SchemaType::STRING) {
                    if !matches!(
                        node.kind,
                        NodeKind::String | NodeKind::Const | NodeKind::Enum
                    ) {
                        return;
                    }
                    if (flags & tape_flags::NEEDS_DECODE) == 0
                        && let Ok(s) = core::str::from_utf8(raw)
                    {
                        match node.kind {
                            NodeKind::String => self.check_str(
                                &self.doc.str_specs[node.payload_a as usize],
                                s,
                                sid,
                                sp,
                            ),
                            NodeKind::Const | NodeKind::Enum => {
                                self.check_const_enum_str(sid, s, sp);
                            }
                            _ => {}
                        }
                        return;
                    }
                    let owned_unesc = ((flags & tape_flags::NEEDS_DECODE) != 0
                        && unescape_json_string(raw, &mut self.sc.unescape_buf).is_ok())
                    .then(|| String::from_utf8_lossy(&self.sc.unescape_buf).into_owned());
                    let raw_str = match owned_unesc {
                        Some(ref o) => Cow::Borrowed(o.as_str()),
                        None => String::from_utf8_lossy(raw),
                    };
                    let s = raw_str.as_ref();
                    match node.kind {
                        NodeKind::String => {
                            self.check_str(&self.doc.str_specs[node.payload_a as usize], s, sid, sp)
                        }
                        NodeKind::Const | NodeKind::Enum => {
                            self.check_const_enum_str(sid, s, sp);
                        }
                        _ => {}
                    }
                } else if node.types.contains(SchemaType::BINARY) && node.kind == NodeKind::Binary {
                    let owned_unesc = ((flags & tape_flags::NEEDS_DECODE) != 0
                        && unescape_json_string(raw, &mut self.sc.unescape_buf).is_ok())
                    .then(|| String::from_utf8_lossy(&self.sc.unescape_buf).into_owned());
                    let raw_str = match owned_unesc {
                        Some(ref o) => Cow::Borrowed(o.as_str()),
                        None => String::from_utf8_lossy(raw),
                    };
                    self.check_bin(
                        &self.doc.bin_specs[node.payload_a as usize],
                        raw_str.as_bytes(),
                        sid,
                        sp,
                    );
                } else {
                    self.e("type", sid, sp);
                }
            }
            TapeKind::Bytes if !node.types.contains(SchemaType::BINARY) => self.e("type", sid, sp),
            TapeKind::Bytes if node.kind == NodeKind::Binary => {
                self.check_bin(&self.doc.bin_specs[node.payload_a as usize], raw, sid, sp);
            }
            _ => {}
        }
    }
    #[inline]
    fn check_const_enum_str(&mut self, sid: SchemaNodeId, s: &str, sp: Span) {
        match self.doc.constraint(sid) {
            Constraint::Const(c) if !matches!(c, SchemaLiteral::String(cs) if cs == s) => {
                self.e("const", sid, sp);
            }
            Constraint::Enum(ls)
                if !ls
                    .iter()
                    .any(|l| matches!(l, SchemaLiteral::String(cs) if cs == s)) =>
            {
                self.e("enum", sid, sp);
            }
            _ => {}
        }
    }
    fn check_const_enum(&mut self, sid: SchemaNodeId, lit: &SchemaLiteral, sp: Span) {
        match self.doc.constraint(sid) {
            Constraint::Const(c) if c != lit => self.e("const", sid, sp),
            Constraint::Enum(ls) if !ls.contains(lit) => self.e("enum", sid, sp),
            _ => {}
        }
    }
    fn check_num(&mut self, spec: &NumSpec, v: Decimal128, sid: SchemaNodeId, sp: Span) {
        if let Some(lo) = spec.min
            && matches!(v.cmp_exact(lo), Ordering::Less | Ordering::Equal if spec.min_exclusive || v.cmp_exact(lo) == Ordering::Less)
        {
            self.e(
                if spec.min_exclusive {
                    "exclusiveMinimum"
                } else {
                    "minimum"
                },
                sid,
                sp,
            );
        }
        if let Some(hi) = spec.max
            && matches!(v.cmp_exact(hi), Ordering::Greater | Ordering::Equal if spec.max_exclusive || v.cmp_exact(hi) == Ordering::Greater)
        {
            self.e(
                if spec.max_exclusive {
                    "exclusiveMaximum"
                } else {
                    "maximum"
                },
                sid,
                sp,
            );
        }
        if spec
            .multiple_of
            .is_some_and(|m| v.is_multiple_of(m) != Some(true))
        {
            self.e("multipleOf", sid, sp);
        }
        if spec
            .max_total_digits
            .is_some_and(|td| v.total_digits() > td)
        {
            self.e("totalDigits", sid, sp);
        }
        if spec
            .max_fraction_digits
            .is_some_and(|fd| v.fraction_digits() > fd)
        {
            self.e("fractionDigits", sid, sp);
        }
    }
    fn check_str(&mut self, spec: &StrSpec, raw: &str, sid: Id, sp: Span) {
        let norm = normalize_whitespace_cow(raw, spec.whitespace);
        let s = norm.as_ref();
        if spec.min_len_chars > 0 || spec.max_len_chars.is_some() {
            let len = if s.is_ascii() {
                s.len()
            } else {
                s.chars().count()
            };
            if len < spec.min_len_chars as usize {
                self.e("minLength", sid, sp);
            }
            if spec.max_len_chars.is_some_and(|ml| len > ml as usize) {
                self.e("maxLength", sid, sp);
            }
        }
        if let Some(rid) = spec.regex_id {
            match regex_matches_str(
                &self.doc.regex_specs[rid as usize],
                raw,
                spec.whitespace,
                self.sc,
            ) {
                Some(true) => {}
                Some(false) => self.e("pattern", sid, sp),
                None => self.e("pattern-unsupported", sid, sp),
            }
        }
        if self.opts.assert_format.unwrap_or(spec.assert_format)
            && let Some(fmt) = spec.format.and_then(StringFormat::from_u16)
            && !validate_format(fmt, s, self.doc.dialect == super::SchemaDialect::Xsd10)
        {
            self.e("format", sid, sp);
        }
    }
    fn check_bin(&mut self, spec: &BinSpec, raw: &[u8], sid: Id, sp: Span) {
        let dlen = match spec.encoding {
            BinaryEncoding::Raw => Some(raw.len()),
            BinaryEncoding::Hex
                if raw.len().is_multiple_of(2) && raw.iter().all(u8::is_ascii_hexdigit) =>
            {
                Some(raw.len() / 2)
            }
            BinaryEncoding::Base64 => decoded_b64_len(raw),
            BinaryEncoding::Hex => None,
        };
        let Some(l) = dlen else {
            return self.e("encoding", sid, sp);
        };
        if l < spec.min_bytes as usize {
            self.e("minLength", sid, sp);
        }
        if spec.max_bytes.is_some_and(|mb| l > mb as usize) {
            self.e("maxLength", sid, sp);
        }
    }
}
fn decoded_b64_len(raw: &[u8]) -> Option<usize> {
    let (mut n, mut pad, mut sp) = (0usize, 0usize, false);
    for &b in raw {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        if b == b'=' {
            (sp, pad) = (true, pad + 1);
            if pad > 2 {
                return None;
            }
        } else if sp || !(b.is_ascii_alphanumeric() || b == b'+' || b == b'/') {
            return None;
        }
        n += 1;
    }
    (n.is_multiple_of(4) && (n / 4) * 3 >= pad).then(|| (n / 4) * 3 - pad)
}
pub(crate) fn normalize_whitespace_cow(s: &str, mode: WhiteSpaceMode) -> Cow<'_, str> {
    let ws = |c: char| matches!(c, '\t' | '\r' | '\n');
    match mode {
        WhiteSpaceMode::Preserve => Cow::Borrowed(s),
        WhiteSpaceMode::Replace if !s.contains(ws) => Cow::Borrowed(s),
        WhiteSpaceMode::Replace => {
            Cow::Owned(s.chars().map(|c| if ws(c) { ' ' } else { c }).collect())
        }
        WhiteSpaceMode::Collapse => {
            let t = s.trim_matches(|c| c == ' ' || ws(c));
            if t.len() == s.len() && !t.contains(ws) && !t.contains("  ") {
                return Cow::Borrowed(s);
            }
            Cow::Owned(
                t.split(|c| c == ' ' || ws(c))
                    .filter(|p| !p.is_empty())
                    .collect::<Vec<_>>()
                    .join(" "),
            )
        }
    }
}
pub(crate) fn regex_matches_str(
    p: &NormalizedPattern,
    raw: &str,
    ws: WhiteSpaceMode,
    sc: &mut Sc,
) -> Option<bool> {
    if ws == WhiteSpaceMode::Preserve
        && let (Some(dfa), Some(mut sid)) = (&p.dfa, p.anchored_start)
    {
        for &b in raw.as_bytes() {
            sid = dfa.next_state(sid, b);
            if dfa.is_dead_state(sid) {
                return Some(false);
            }
        }
        return Some(dfa.is_match_state(dfa.next_eoi_state(sid)));
    }
    let norm = normalize_whitespace_cow(raw, ws);
    let bytes = norm.as_bytes();
    if let Some(dfa) = &p.dfa {
        if !p.anchored {
            return Some(dfa.try_search_fwd(&Input::new(bytes)).ok()?.is_some());
        }
        let mut sid = match p.anchored_start {
            Some(s) => s,
            None => dfa
                .start_state(&start::Config::new().anchored(Anchored::Yes))
                .ok()?,
        };
        for &b in bytes {
            sid = dfa.next_state(sid, b);
            if dfa.is_dead_state(sid) {
                return Some(false);
            }
        }
        return Some(dfa.is_match_state(dfa.next_eoi_state(sid)));
    }
    let vm = p.pikevm.as_ref()?;
    let cache = sc.pikevm_cache.get_or_insert_with(|| vm.create_cache());
    cache.reset(vm);
    Some(vm.is_match(
        cache,
        Input::new(bytes).anchored(if p.anchored {
            Anchored::Yes
        } else {
            Anchored::No
        }),
    ))
}

// RFC Format Validators
pub(crate) fn validate_format(fmt: StringFormat, s: &str, xsd: bool) -> bool {
    use StringFormat as F;
    let p2 =
        |b: &[u8], lo, hi| b.len() == 2 && parse_u32(b).is_some_and(|v| (lo..=hi).contains(&v));
    let gy = valid_xsd_year;
    let tz_body = || strip_tz(s, false, true).map(|(b, _)| b);
    match fmt {
        F::None | F::Unknown => true,
        F::DateTime => s
            .bytes()
            .position(|b| b == b'T' || (!xsd && matches!(b, b't' | b' ')))
            .is_some_and(|p| valid_date(&s[..p], xsd) && valid_time(&s[p + 1..], xsd)),
        F::Date if xsd => tz_body().is_some_and(|b| valid_date(b, true)),
        F::Date => valid_date(s, false),
        F::Time => valid_time(s, xsd),
        F::Duration => valid_duration(s, xsd),
        F::Email | F::IdnEmail => valid_email(s, fmt == F::IdnEmail),
        F::Hostname | F::IdnHostname => valid_host(s, fmt == F::IdnHostname),
        F::Ipv4 => s.parse::<Ipv4Addr>().is_ok(),
        F::Ipv6 => !s.contains('%') && s.parse::<Ipv6Addr>().is_ok(),
        F::Uuid => {
            s.len() == 36
                && s.bytes().enumerate().all(|(i, c)| {
                    if matches!(i, 8 | 13 | 18 | 23) {
                        c == b'-'
                    } else {
                        c.is_ascii_hexdigit()
                    }
                })
        }
        F::Uri | F::Iri => valid_uri(s, false, fmt == F::Iri),
        F::UriReference | F::IriReference | F::AnyUri => valid_uri(s, true, fmt != F::UriReference),
        F::UriTemplate => valid_uri_tpl(s),
        F::JsonPointer => valid_jptr(s),
        F::RelativeJsonPointer => {
            let d = s.bytes().take_while(u8::is_ascii_digit).count();
            d > 0 && !(d > 1 && s.as_bytes()[0] == b'0') && (&s[d..] == "#" || valid_jptr(&s[d..]))
        }
        F::Regex => normalize_pattern(s, RegexDialect::Ecma262, None).is_ok_and(|p| {
            p.capability == super::ir::RegexCapability::NonRegular
                || regex_automata::util::syntax::parse(&p.normalized).is_ok()
        }),
        F::HexBinary => s.len().is_multiple_of(2) && s.bytes().all(|b| b.is_ascii_hexdigit()),
        F::Base64Binary => decoded_b64_len(s.as_bytes()).is_some(),
        F::QName => s.split_once(':').map_or_else(
            || valid_xml_name(s, false),
            |(p, l)| valid_xml_name(p, false) && valid_xml_name(l, false),
        ),
        F::XmlName => valid_xml_name(s, true),
        F::XmlNCName => valid_xml_name(s, false),
        F::XmlNMToken => !s.is_empty() && s.chars().all(xml_name_ch),
        F::Language => {
            let mut it = s.split('-');
            it.next().is_some_and(|p| {
                (1..=8).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_alphabetic())
            }) && it
                .all(|p| (1..=8).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_alphanumeric()))
        }
        F::GYear => tz_body().is_some_and(gy),
        F::GYearMonth => tz_body()
            .and_then(|b| b.rsplit_once('-'))
            .is_some_and(|(y, m)| gy(y) && p2(m.as_bytes(), 1, 12)),
        F::GMonthDay => tz_body()
            .and_then(|b| b.strip_prefix("--"))
            .is_some_and(|b| {
                let bs = b.as_bytes();
                bs.len() == 5
                    && bs[2] == b'-'
                    && parse_u32(&bs[0..2])
                        .is_some_and(|m| (1..=12).contains(&m) && p2(&bs[3..5], 1, dim(2000, m)))
            }),
        F::GDay => tz_body()
            .and_then(|b| b.strip_prefix("---"))
            .is_some_and(|b| p2(b.as_bytes(), 1, 31)),
        F::GMonth => tz_body()
            .and_then(|b| b.strip_prefix("--"))
            .is_some_and(|b| p2(b.as_bytes(), 1, 12)),
    }
}
fn parse_u32(b: &[u8]) -> Option<u32> {
    if b.is_empty() || !b.iter().all(u8::is_ascii_digit) {
        return None;
    }
    b.iter().try_fold(0u32, |a, &d| {
        a.checked_mul(10)?.checked_add(u32::from(d - b'0'))
    })
}
fn dim(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => 28 + u32::from((y % 4 == 0 && y % 100 != 0) || y % 400 == 0),
        _ => 0,
    }
}
fn strip_tz(s: &str, req: bool, xsd: bool) -> Option<(&str, i32)> {
    let z_strip = if xsd {
        s.strip_suffix('Z')
    } else {
        s.strip_suffix(['Z', 'z'])
    };
    if let Some(r) = z_strip {
        return (!r.is_empty()).then_some((r, 0));
    }
    let (b, n) = (s.as_bytes(), s.len());
    if n >= 6 && matches!(b[n - 6], b'+' | b'-') && b[n - 3] == b':' {
        let (h, m) = (parse_u32(&b[n - 5..n - 3])?, parse_u32(&b[n - 2..])?);
        let sg = if b[n - 6] == b'-' { -1 } else { 1 };
        let ok = if xsd {
            (h < 14 && m <= 59) || (h == 14 && m == 0)
        } else {
            h <= 23 && m <= 59
        };
        return ok.then_some((&s[..n - 6], sg * (h as i32 * 60 + m as i32)));
    }
    (!req).then_some((s, 0))
}
fn valid_xsd_year(b: &str) -> bool {
    let d = b.strip_prefix('-').unwrap_or(b);
    d.len() >= 4
        && d.bytes().all(|c| c.is_ascii_digit())
        && !(d.len() > 4 && d.starts_with('0'))
        && !d.bytes().all(|c| c == b'0')
}
fn valid_date(s: &str, xsd: bool) -> bool {
    let b = s.as_bytes();
    let Some(y_end) = b.len().checked_sub(6) else {
        return false;
    };
    if b.get(y_end) != Some(&b'-') || b.get(y_end + 3) != Some(&b'-') {
        return false;
    }
    let ys = &s[..y_end];
    let ok_y = if xsd {
        valid_xsd_year(ys)
    } else {
        ys.len() == 4 && ys.bytes().all(|c| c.is_ascii_digit())
    };
    if !ok_y {
        return false;
    }
    let y_mod400 = ys
        .strip_prefix('-')
        .unwrap_or(ys)
        .bytes()
        .fold(0i32, |a, d| (a * 10 + i32::from(d - b'0')) % 400);
    let y_eff = if ys.starts_with('-') {
        -y_mod400
    } else {
        y_mod400
    };
    matches!(
        (parse_u32(&b[y_end + 1..y_end + 3]), parse_u32(&b[y_end + 4..])),
        (Some(m @ 1..=12), Some(d)) if d >= 1 && d <= dim(y_eff, m)
    )
}
fn valid_time(s: &str, xsd: bool) -> bool {
    let Some((c, tz)) = strip_tz(s, !xsd, xsd) else {
        return false;
    };
    let (hms, frac) = c.split_once('.').map_or((c, None), |(a, b)| (a, Some(b)));
    let b = hms.as_bytes();
    if frac.is_some_and(|f| f.is_empty() || !f.bytes().all(|x| x.is_ascii_digit()))
        || b.len() != 8
        || b[2] != b':'
        || b[5] != b':'
    {
        return false;
    }
    let (Some(hh), Some(mm), Some(ss)) = (
        parse_u32(&b[0..2]),
        parse_u32(&b[3..5]),
        parse_u32(&b[6..8]),
    ) else {
        return false;
    };
    (xsd && hh == 24 && mm == 0 && ss == 0 && frac.is_none_or(|f| f.bytes().all(|x| x == b'0')))
        || (hh <= 23
            && mm <= 59
            && ss <= if xsd { 59 } else { 60 }
            && (ss != 60 || ((hh as i32) * 60 + (mm as i32) - tz).rem_euclid(1440) == 1439))
}
fn valid_duration(s: &str, xsd: bool) -> bool {
    let Some(r) = (if xsd {
        s.strip_prefix('-').unwrap_or(s)
    } else {
        s
    })
    .strip_prefix('P')
    .filter(|x| !x.is_empty()) else {
        return false;
    };
    let (dp, tp) = r.split_once('T').map_or((r, None), |(d, t)| (d, Some(t)));
    if tp.is_some_and(str::is_empty) {
        return false;
    }
    if !xsd && dp.contains('W') {
        return tp.is_none()
            && dp
                .strip_suffix('W')
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
    }
    let mut seen = false;
    let mut scan = |part: &str, ord: &[u8], frac_s: bool| {
        let (b, mut i, mut last) = (part.as_bytes(), 0, 0);
        while i < b.len() {
            let d = b[i..].iter().take_while(|x| x.is_ascii_digit()).count();
            if d == 0 {
                return false;
            }
            i += d;
            let hf = frac_s && b.get(i) == Some(&b'.');
            if hf {
                let f = b[i + 1..].iter().take_while(|x| x.is_ascii_digit()).count();
                if f == 0 {
                    return false;
                }
                i += 1 + f;
            }
            let Some(p) = b.get(i).and_then(|u| ord.iter().position(|x| x == u)) else {
                return false;
            };
            if p < last || (hf && b[i] != b'S') {
                return false;
            }
            (last, i, seen) = (p + 1, i + 1, true);
        }
        true
    };
    scan(dp, b"YMD", false) && tp.is_none_or(|t| scan(t, b"HMS", true)) && seen
}
fn valid_host(s: &str, uni: bool) -> bool {
    let t = s.strip_suffix('.').unwrap_or(s);
    let ok_ch = |c: char| {
        c.is_ascii_alphanumeric() || c == '-' || (uni && !c.is_ascii() && !c.is_control())
    };
    !t.is_empty()
        && s.len() <= 253
        && t.split('.').all(|l| {
            (1..=63).contains(&l.len())
                && !l.starts_with('-')
                && !l.ends_with('-')
                && l.chars().all(ok_ch)
        })
}
fn valid_email(s: &str, uni: bool) -> bool {
    let Some((loc, dom)) = s.rsplit_once('@') else {
        return false;
    };
    if s.len() > 254 || !(1..=64).contains(&loc.len()) || dom.is_empty() {
        return false;
    }
    let lok = if let Some(inner) = loc.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        let mut esc = false;
        inner.chars().all(|c| {
            if esc {
                esc = false;
                !c.is_control()
            } else if c == '\\' {
                esc = true;
                true
            } else {
                c != '"' && !c.is_control()
            }
        }) && !esc
    } else {
        !loc.starts_with('.')
            && !loc.ends_with('.')
            && !loc.contains("..")
            && loc.chars().all(|c| {
                c.is_ascii_alphanumeric()
                    || "!#$%&'*+-/=?^_`{|}~.".contains(c)
                    || (uni && !c.is_ascii() && !c.is_control())
            })
    };
    let dok = match dom.strip_prefix('[').and_then(|d| d.strip_suffix(']')) {
        None => valid_host(dom, uni),
        Some(ip) => ip.strip_prefix("IPv6:").map_or_else(
            || ip.parse::<Ipv4Addr>().is_ok(),
            |v6| !v6.contains('%') && v6.parse::<Ipv6Addr>().is_ok(),
        ),
    };
    lok && dok
}
fn valid_uri(s: &str, rel: bool, uni: bool) -> bool {
    let (bs, mut i) = (s.as_bytes(), 0);
    while i < bs.len() {
        let b = bs[i];
        if b == b'%' {
            if bs
                .get(i + 1..i + 3)
                .is_none_or(|h| !h[0].is_ascii_hexdigit() || !h[1].is_ascii_hexdigit())
            {
                return false;
            }
            i += 3;
        } else if b <= 0x20 || b"<>\"{}|\\^`".contains(&b) || (!uni && b >= 0x7F) {
            return false;
        } else {
            i += 1;
        }
    }
    if s.chars().any(char::is_control) {
        return false;
    }
    let scheme_ok = |sch: &str| {
        let mut sb = sch.bytes();
        sb.next().is_some_and(|b| b.is_ascii_alphabetic())
            && sb.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    };
    let rest = match s.split_once(':') {
        Some((sch, r)) if scheme_ok(sch) => r,
        _ if !rel => return false,
        _ => s,
    };
    let (before_frag, frag) = rest.split_once('#').map_or((rest, ""), |(a, b)| (a, b));
    let (hier, query) = before_frag
        .split_once('?')
        .map_or((before_frag, ""), |(h, q)| (h, q));
    if frag.contains(['#', '[', ']']) || query.contains(['[', ']']) {
        return false;
    }
    let Some(after_slashes) = hier.strip_prefix("//") else {
        return !hier.contains(['[', ']']);
    };
    let (auth, path) = after_slashes.split_once('/').unwrap_or((after_slashes, ""));
    let (user, hostport) = auth.rsplit_once('@').unwrap_or(("", auth));
    if path.contains(['[', ']']) || user.contains(['[', ']']) {
        return false;
    }
    let Some(after_lb) = hostport.strip_prefix('[') else {
        return !hostport.contains(['[', ']']);
    };
    let Some((lit, tail)) = after_lb.split_once(']') else {
        return false;
    };
    if lit.contains(['[', ']'])
        || tail.contains(['[', ']'])
        || (!tail.is_empty()
            && !tail
                .strip_prefix(':')
                .is_some_and(|p| p.bytes().all(|b| b.is_ascii_digit())))
    {
        return false;
    }
    if let Some(v) = lit.strip_prefix(['v', 'V']) {
        v.split_once('.').is_some_and(|(hx, b)| {
            !hx.is_empty()
                && hx.bytes().all(|c| c.is_ascii_hexdigit())
                && !b.is_empty()
                && b.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"-._~!$&'()*+,;=:".contains(&c))
        })
    } else {
        !lit.contains('%') && lit.parse::<Ipv6Addr>().is_ok()
    }
}
fn valid_uri_tpl(s: &str) -> bool {
    let (mut e, mut l) = (false, 0u32);
    for c in s.chars() {
        match c {
            c if c.is_control() || c == ' ' => return false,
            '{' if !e => (e, l) = (true, 0),
            '}' if e && l > 0 => e = false,
            '{' | '}' => return false,
            _ if e => l += 1,
            _ => {}
        }
    }
    !e
}
fn valid_jptr(s: &str) -> bool {
    let (b, mut i) = (s.as_bytes(), 0);
    if !b.is_empty() && b[0] != b'/' {
        return false;
    }
    while i < b.len() {
        if b[i] == b'~' && !matches!(b.get(i + 1), Some(b'0' | b'1')) {
            return false;
        }
        i += 1 + usize::from(b[i] == b'~');
    }
    true
}
fn xml_name_start(c: char, col: bool) -> bool {
    (col && c == ':')
        || c == '_'
        || c.is_ascii_alphabetic()
        || matches!(c as u32,
        0xC0..=0xD6 | 0xD8..=0xF6 | 0xF8..=0x2FF | 0x370..=0x37D | 0x37F..=0x1FFF | 0x200C..=0x200D
        | 0x2070..=0x218F | 0x2C00..=0x2FEF | 0x3001..=0xD7FF | 0xF900..=0xFDCF | 0xFDF0..=0xFFFD | 0x10000..=0xEFFFF)
}
fn xml_name_ch(c: char) -> bool {
    xml_name_start(c, true)
        || c.is_ascii_digit()
        || matches!(c, '-' | '.' | '\u{00B7}')
        || matches!(c as u32, 0x0300..=0x036F | 0x203F..=0x2040)
}
fn valid_xml_name(s: &str, col: bool) -> bool {
    let mut ch = s.chars();
    ch.next().is_some_and(|c| xml_name_start(c, col))
        && ch.all(|c| (col || c != ':') && xml_name_ch(c))
}
// Shared XSD 1.0 CountingAutomaton Stepper (used by validate & subsumption)

#[cfg(feature = "fmt-xml")]
pub(crate) fn xsd_auto_accepts(auto: &CountingAutomaton, pos: u16, cnts: &[u32], act: u16) -> bool {
    if pos == 0 {
        return auto.nullable;
    }
    auto.accept_positions.contains(&pos)
        && (0..usize::from(auto.num_counters))
            .all(|i| ((act >> i) & 1) == 0 || cnts[i] >= auto.counters[i].min)
}

#[cfg(feature = "fmt-xml")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn xsd_auto_step<'a>(
    d: &Doc,
    a: &'a CountingAutomaton,
    p: u16,
    cs: &mut [u32],
    ac: &mut u16,
    ns: &str,
    l: &str,
    cap: bool,
) -> Option<(u16, &'a GlushkovMatch)> {
    let empty = d.symbols.lookup("").unwrap_or(SymbolId::NONE);
    let sym_ns = d.symbols.lookup(ns).unwrap_or(SymbolId(u32::MAX - 2));
    let tr = a.transitions.iter().find(|tr| {
        tr.from_pos == p
            && tr.counter_ops.iter().all(|&(cid, op)| {
                let (c, k) = (&a.counters[usize::from(cid)], cs[usize::from(cid)]);
                match op {
                    CounterOp::Inc => c.max.is_none_or(|m| k < m),
                    CounterOp::CheckRange => k >= c.min,
                    _ => true,
                }
            })
            && match &tr.matcher {
                GlushkovMatch::Element { qname, .. } => d.qname(*qname) == Some((ns, l)),
                GlushkovMatch::Wildcard(w) => w.ns.matches(sym_ns, empty),
            }
    })?;
    for &(cid, op) in &tr.counter_ops {
        let i = usize::from(cid);
        match op {
            CounterOp::Reset => {
                cs[i] = 1;
                *ac |= 1u16 << cid;
            }
            CounterOp::Inc => {
                let lim = a.counters[i].max.unwrap_or(a.counters[i].min + 1).min(65);
                cs[i] = if cap {
                    cs[i].saturating_add(1).min(lim)
                } else {
                    cs[i].saturating_add(1)
                };
            }
            CounterOp::CheckRange => {
                cs[i] = 0;
                *ac &= !(1u16 << cid);
            }
        }
    }
    Some((tr.to_pos, &tr.matcher))
}

// Tier 2 & Tier 3: TreeTape Evaluator + XSD 1.0

struct DynScope(Vec<u32>);
impl DynScope {
    fn new(doc: &SchemaDoc) -> Self {
        Self(if doc.resources.is_empty() {
            Vec::new()
        } else {
            vec![0]
        })
    }
    fn push(&mut self, r: u32) -> bool {
        if self.0.len() >= MAX_DYN_SCOPE_DEPTH || self.0.last().copied() == Some(r) {
            return false;
        }
        self.0.push(r);
        true
    }
    fn resolve(&self, doc: &SchemaDoc, anc: SymbolId) -> Option<(u32, SchemaNodeId)> {
        self.0.iter().find_map(|&r| {
            doc.resources
                .get(r as usize)?
                .find_dynamic_anchor(anc)
                .map(|t| (r, t))
        })
    }
}

struct TapeVal<'a, 'src> {
    doc: &'a SchemaDoc,
    tape: &'a TreeTape<'src>,
    opts: &'a ValidateOptions,
    sc: &'a mut ValidateScratch,
    diag: Diag,
    dyn_sc: DynScope,
    stats: ValidationStats,
    tier: ExecTier,
}
#[allow(clippy::too_many_arguments)]
fn validate_tape_node(
    doc: &Doc,
    sid: Id,
    tape: &TreeTape<'_>,
    i: usize,
    opts: &Opts,
    sc: &mut Sc,
    base: usize,
    pfx: &str,
) -> Rep {
    let mut diag = Diag::new(
        opts,
        if doc.dialect == super::SchemaDialect::Xsd10 {
            "xml"
        } else {
            "json"
        },
    );
    (diag.base_offset, diag.prefix) = (base, String::from(pfx));
    let mut tv = TapeVal {
        doc,
        tape,
        opts,
        sc,
        diag,
        dyn_sc: DynScope::new(doc),
        stats: ValidationStats::default(),
        tier: doc.node_tier(sid).max(ExecTier::Tier2TapeVec),
    };
    let _ = tv.eval(sid, i, 0, &mut Ann::default(), false);
    tv.diag.finish(tv.tier, tv.stats)
}

impl TapeVal<'_, '_> {
    fn enter(&mut self, sid: Id, sp: Span, d: usize) -> bool {
        if !self.step() {
            return false;
        }
        if d > self.opts.max_depth {
            self.diag.truncated = true;
            self.diag.err("max-depth", sid, sp, "max depth exceeded");
            return false;
        }
        true
    }
    fn step(&mut self) -> bool {
        self.stats.steps += 1;
        if self.stats.steps > self.opts.max_steps {
            self.diag.truncated = true;
            if !self.diag.silent {
                self.diag
                    .err("max-steps", SchemaNodeId::NONE, None, "step limit exceeded");
            }
            return false;
        }
        true
    }
    fn span(&self, i: usize) -> Span {
        let n = *self.tape.nodes().get(i)?;
        Some((
            usize::try_from(n.lo() & ((1u64 << 40) - 1)).ok()?,
            if n.is_container() { 1 } else { n.n() as usize },
        ))
    }
    fn fail(&mut self, rule: &'static str, sid: Id, idx: usize, msg: &str) -> bool {
        let sp = self.span(idx);
        self.diag.err(rule, sid, sp, msg);
        false
    }
    fn check(&mut self, f: impl FnOnce(&mut ScalarCtx<'_>)) -> bool {
        let (pe, pf) = (self.diag.result.error_count, self.diag.silent_failed);
        f(&mut ScalarCtx {
            doc: self.doc,
            opts: self.opts,
            sc: self.sc,
            diag: &mut self.diag,
        });
        self.diag.result.error_count == pe && self.diag.silent_failed == pf
    }
    fn eval_silent(&mut self, sid: Id, idx: usize, d: usize, a: &mut Ann) -> bool {
        let (ps, pf) = (self.diag.silent, self.diag.silent_failed);
        (self.diag.silent, self.diag.silent_failed) = (true, false);
        let ok = self.eval(sid, idx, d, a, false);
        (self.diag.silent, self.diag.silent_failed) = (ps, pf);
        ok
    }
    fn eval0(&mut self, sid: Id, idx: usize, d: usize) -> bool {
        self.eval(sid, idx, d, &mut Ann::default(), false)
    }
    fn eval_ref(&mut self, res: Option<u32>, tgt: Id, idx: usize, d: usize, a: &mut Ann) -> bool {
        let p = res.is_some_and(|r| self.dyn_sc.push(r));
        let mut sub = Ann::default();
        let ok = self.eval(tgt, idx, d + 1, &mut sub, false);
        if p {
            self.dyn_sc.0.pop();
        }
        if ok {
            a.merge(&sub);
        }
        ok
    }
    fn eval(&mut self, sid: Id, idx: usize, d: usize, a: &mut Ann, defer: bool) -> bool {
        if !self.enter(sid, self.span(idx), d) {
            return false;
        }
        let Some(&node) = self.doc.node(sid) else {
            return false;
        };
        self.tier = self.tier.max(node.tier);
        let pushed = (node.flags & node_flags::IS_RESOURCE_ROOT) != 0
            && self
                .doc
                .resources
                .iter()
                .position(|r| r.root_node == sid)
                .is_some_and(|r| self.dyn_sc.push(r as u32));
        let ok = self.eval_inner(sid, node, idx, d, a, defer);
        if pushed {
            self.dyn_sc.0.pop();
        }
        ok
    }
    fn eval_inner(
        &mut self,
        sid: Id,
        n: SchemaNode,
        i: usize,
        d: usize,
        a: &mut Ann,
        def: bool,
    ) -> bool {
        let Some(&tn) = self.tape.nodes().get(i) else {
            return false;
        };
        if tn.kind() == Some(TapeKind::Document) {
            return match tape_children(self.tape, i)
                .into_iter()
                .find(|&c| self.tape.nodes()[c].kind() == Some(TapeKind::Element))
            {
                Some(c) => self.eval_inner(sid, n, c, d, a, def),
                None => self.fail("xml-empty", sid, i, "no root XML element"),
            };
        }
        match n.kind {
            NodeKind::True | NodeKind::OpaqueCheck => true,
            NodeKind::False => self.fail("false", sid, i, "rejected by `false`"),
            NodeKind::StaticRef => self.eval_ref(
                (n.payload_b != u32::MAX).then_some(n.payload_b),
                Id(n.payload_a),
                i,
                d,
                a,
            ),
            NodeKind::DynamicRef => {
                self.tier = ExecTier::Tier3Dynamic;
                let dr = self.doc.dyn_refs[n.payload_a as usize];
                let (r, tgt) = if dr.bookended {
                    self.dyn_sc
                        .resolve(self.doc, dr.anchor)
                        .unwrap_or((dr.init_res, dr.fallback))
                } else {
                    (dr.init_res, dr.fallback)
                };
                self.eval_ref(Some(r), tgt, i, d, a)
            }
            NodeKind::AllOf => self.eval_all_of(n, i, d, a),
            NodeKind::AnyOf => self.eval_any_of(sid, n, i, d, a),
            NodeKind::OneOf => self.eval_one_of(sid, n, i, d, a),
            NodeKind::Not => {
                !self.eval_silent(Id(n.payload_a), i, d + 1, &mut Ann::default())
                    || self.fail("not", sid, i, "matched `not`")
            }
            NodeKind::IfThenElse => {
                let cs = self.doc.cond_specs[n.payload_a as usize];
                let mut ca = Ann::default();
                let br = if self.eval_silent(cs.cond, i, d + 1, &mut ca) {
                    a.merge(&ca);
                    cs.then_branch
                } else {
                    cs.else_branch
                };
                br.is_none_or(|b| self.eval_ref(None, b, i, d, a))
            }
            #[cfg(feature = "fmt-xml")]
            NodeKind::XsdElement => self.eval_xsd_elem(sid, n.payload_a, i, d),
            #[cfg(feature = "fmt-xml")]
            NodeKind::XsdComplex => self.eval_xsd_cx(sid, n.payload_a, i, d),
            #[cfg(feature = "fmt-xml")]
            NodeKind::XsdSimple => {
                let t = self.xtext(i);
                self.eval_xsd_simple(sid, &t, self.span(i), d)
            }
            _ => self.eval_leaf(sid, n, tn, i, d, a, def),
        }
    }
    fn eval_all_of(&mut self, node: SchemaNode, idx: usize, d: usize, a: &mut Ann) -> bool {
        let ch = self.doc.node_list(node);
        let same = (node.flags & node_flags::SYNTH_ALL_OF) != 0;
        let (mut def_obj, mut def_arr, mut comb, mut ok) = (None, None, Ann::default(), true);
        for &cid in ch {
            if self.diag.at_limit() {
                ok = false;
                break;
            }
            let defer = same
                && self.doc.node(cid).is_some_and(|cn| match cn.kind {
                    NodeKind::Object
                        if self.doc.obj_specs[cn.payload_a as usize]
                            .unevaluated_props
                            .is_some() =>
                    {
                        def_obj = Some(cn.payload_a);
                        true
                    }
                    NodeKind::Array
                        if self.doc.arr_specs[cn.payload_a as usize]
                            .unevaluated_items
                            .is_some() =>
                    {
                        def_arr = Some(cn.payload_a);
                        true
                    }
                    _ => false,
                });
            let mut ba = Ann::default();
            if self.eval(cid, idx, d + 1, &mut ba, defer) {
                comb.merge(&ba);
            } else {
                ok = false;
            }
        }
        let kind = self.tape.nodes()[idx].kind();
        if let Some(pi) = def_obj
            && kind == Some(TapeKind::Object)
            && !self.diag.at_limit()
        {
            ok &= self.eval_uneval(true, pi, idx, d, &mut comb);
        }
        if let Some(pi) = def_arr
            && kind == Some(TapeKind::Array)
            && !self.diag.at_limit()
        {
            ok &= self.eval_uneval(false, pi, idx, d, &mut comb);
        }
        if ok {
            a.merge(&comb);
        }
        ok
    }
    fn eval_any_of(&mut self, sid: Id, n: SchemaNode, idx: usize, d: usize, a: &mut Ann) -> bool {
        let ch = self.doc.node_list(n);
        #[cfg(feature = "fmt-xml")]
        if self.tape.nodes()[idx].kind() == Some(TapeKind::Element)
            && ch.iter().all(|&c| {
                self.doc
                    .node(c)
                    .is_some_and(|x| x.kind == NodeKind::XsdElement)
            })
        {
            let qn = self.xqn(idx, self.xs(idx + 1), false);
            for &cid in ch {
                let cn = self.doc.nodes[cid.0 as usize];
                if self
                    .doc
                    .qname(self.doc.xsd_elems[cn.payload_a as usize].qname)
                    == Some(qn)
                {
                    return self.eval_xsd_elem(cid, cn.payload_a, idx, d + 1);
                }
            }
            return self.fail("xsd-root-element", sid, idx, "unexpected root XML element");
        }
        let (mut any, mut merged) = (false, Ann::default());
        for &cid in ch {
            let mut ba = Ann::default();
            if self.eval_silent(cid, idx, d + 1, &mut ba) {
                any = true;
                merged.merge(&ba);
                if self.doc.max_tier() != ExecTier::Tier3Dynamic {
                    break;
                }
            }
        }
        if any {
            a.merge(&merged);
            true
        } else {
            self.fail("anyOf", sid, idx, "failed all `anyOf`")
        }
    }
    fn eval_one_of(&mut self, sid: Id, n: SchemaNode, idx: usize, d: usize, a: &mut Ann) -> bool {
        let (mut m, mut win) = (0usize, Ann::default());
        for &cid in self.doc.node_list(n) {
            let mut ba = Ann::default();
            if self.eval_silent(cid, idx, d + 1, &mut ba) {
                m += 1;
                if m == 1 {
                    win = ba;
                } else {
                    break;
                }
            }
        }
        if m == 1 {
            a.merge(&win);
            true
        } else {
            self.fail("oneOf", sid, idx, "oneOf count != 1")
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn eval_leaf(
        &mut self,
        sid: Id,
        n: SchemaNode,
        tn: Node,
        i: usize,
        d: usize,
        a: &mut Ann,
        def: bool,
    ) -> bool {
        let (sp, (vty, dec)) = (self.span(i), classify_tape(self.tape, tn));
        if !n.types.intersects(vty) {
            if tn.kind() == Some(TapeKind::String)
                && n.types.contains(SchemaType::BINARY)
                && n.kind == NodeKind::Binary
            {
                let s = self.tape.decode_string_lossy(tn, &mut self.sc.unescape_buf);
                return self.check(|cx| {
                    cx.check_bin(
                        &cx.doc.bin_specs[n.payload_a as usize],
                        s.as_bytes(),
                        sid,
                        sp,
                    )
                });
            }
            return self.fail("type", sid, i, "type mismatch");
        }
        let rem = self.opts.max_depth.saturating_sub(d).max(1);
        match n.kind {
            NodeKind::TypeGuard => true,
            NodeKind::Const => match tape_eq_lit(
                self.tape,
                i,
                &self.doc.literals[n.payload_a as usize],
                &mut self.sc.unescape_buf,
                rem,
            ) {
                Some(true) => true,
                Some(false) => self.fail("const", sid, i, "const mismatch"),
                None => {
                    self.diag.truncated = true;
                    self.fail("max-depth", sid, i, "max depth exceeded")
                }
            },
            NodeKind::Enum => {
                let mut hit_depth = false;
                let matched = match self.doc.constraint(sid) {
                    Constraint::Enum(ls) => ls.iter().any(|l| {
                        match tape_eq_lit(self.tape, i, l, &mut self.sc.unescape_buf, rem) {
                            Some(b) => b,
                            None => {
                                hit_depth = true;
                                false
                            }
                        }
                    }),
                    _ => false,
                };
                if matched {
                    true
                } else if hit_depth {
                    self.diag.truncated = true;
                    self.fail("max-depth", sid, i, "max depth exceeded")
                } else {
                    self.fail("enum", sid, i, "enum mismatch")
                }
            }
            NodeKind::Numeric if vty.intersects(SchemaType::JSON_NUM) => match dec {
                Some(v) => self
                    .check(|cx| cx.check_num(&cx.doc.num_specs[n.payload_a as usize], v, sid, sp)),
                None => self.fail("number", sid, i, "number out of range"),
            },
            NodeKind::String if vty.contains(SchemaType::STRING) => {
                let s = self.tape.decode_string_lossy(tn, &mut self.sc.unescape_buf);
                self.check(|cx| cx.check_str(&cx.doc.str_specs[n.payload_a as usize], &s, sid, sp))
            }
            NodeKind::Binary if vty.contains(SchemaType::BINARY) => {
                let raw = self.tape.raw_bytes(tn).unwrap_or(&[]);
                self.check(|cx| cx.check_bin(&cx.doc.bin_specs[n.payload_a as usize], raw, sid, sp))
            }
            NodeKind::Object if tn.kind() == Some(TapeKind::Object) => {
                self.eval_obj(sid, n.payload_a, i, d, a, def)
            }
            NodeKind::Array if tn.kind() == Some(TapeKind::Array) => {
                self.eval_arr(sid, n.payload_a, n.flags, i, d, a, def)
            }
            _ => true,
        }
    }
    fn eval_obj(&mut self, sid: Id, oi: u32, idx: usize, d: usize, a: &mut Ann, def: bool) -> bool {
        let obj = &self.doc.obj_specs[oi as usize];
        let ms = tape_obj_entries(self.tape, idx, &mut self.sc.unescape_buf);
        let (mut ok, cnt) = (true, ms.len() as u32);
        let has = |sym: SymbolId| {
            self.doc
                .sym(sym)
                .is_some_and(|nm| ms.iter().any(|(k, _, _)| k == nm))
        };
        if cnt < obj.min_props {
            ok &= self.fail("minProperties", sid, idx, "below minProperties");
        }
        if obj.max_props.is_some_and(|mp| cnt > mp) {
            ok &= self.fail("maxProperties", sid, idx, "above maxProperties");
        }
        let req_missing = obj
            .required
            .iter()
            .copied()
            .filter(|&rs| !has(rs))
            .map(|_| "required")
            .chain(
                obj.dep_required
                    .iter()
                    .filter(|dep| has(dep.trigger))
                    .flat_map(|dep| dep.required.iter().copied())
                    .filter(|&rs| !has(rs))
                    .map(|_| "dependentRequired"),
            );
        for rule in req_missing {
            ok &= self.fail(rule, sid, idx, rule);
            if self.diag.at_limit() {
                return false;
            }
        }
        let mut loc = Ann::default();
        for (mi, (key, ki, vi)) in ms.iter().enumerate() {
            if self.diag.at_limit() {
                return false;
            }
            self.diag.push_k(key);
            if let Some(pn) = obj.property_names {
                ok &= self.eval0(pn, *ki, d + 1);
            }
            let mut matched = false;
            if let Some(p) = self.doc.symbols.lookup(key).and_then(|s| obj.find_prop(s)) {
                (matched, ok) = (true, ok & self.eval0(p.schema, *vi, d + 1));
                loc.mark(mi);
            }
            for pp in &obj.pattern_props {
                if regex_matches_str(
                    &self.doc.regex_specs[pp.regex_id as usize],
                    key,
                    WhiteSpaceMode::Preserve,
                    self.sc,
                ) == Some(true)
                {
                    (matched, ok) = (true, ok & self.eval0(pp.schema, *vi, d + 1));
                    loc.mark(mi);
                }
            }
            if !matched && let Some(add) = obj.additional_props {
                loc.mark(mi);
                ok &= self.eval0(add, *vi, d + 1);
            }
            self.diag.pop();
        }
        for ds in &obj.dep_schemas {
            if has(ds.trigger) {
                ok &= self.eval_ref(None, ds.schema, idx, d, &mut loc);
            }
        }
        if !def && obj.unevaluated_props.is_some() {
            ok &= self.eval_uneval(true, oi, idx, d, &mut loc);
        }
        if ok {
            a.merge(&loc);
        }
        ok
    }
    fn eval_uneval(&mut self, is_obj: bool, pi: u32, idx: usize, d: usize, a: &mut Ann) -> bool {
        let uid = if is_obj {
            self.doc.obj_specs[pi as usize].unevaluated_props
        } else {
            self.doc.arr_specs[pi as usize].unevaluated_items
        };
        let Some(uid) = uid else { return true };
        if a.all {
            return true;
        }
        let items: Vec<(Option<String>, usize)> = if is_obj {
            tape_obj_entries(self.tape, idx, &mut self.sc.unescape_buf)
                .into_iter()
                .map(|(k, _, v)| (Some(k), v))
                .collect()
        } else {
            tape_children(self.tape, idx)
                .into_iter()
                .map(|v| (None, v))
                .collect()
        };
        let mut ok = true;
        for (i, (key, vi)) in items.into_iter().enumerate() {
            if !a.is_marked(i) {
                match &key {
                    Some(k) => self.diag.push_k(k),
                    None => self.diag.push_i(i),
                }
                if self.eval0(uid, vi, d + 1) {
                    a.mark(i);
                } else {
                    ok = false;
                }
                self.diag.pop();
                if self.diag.at_limit() {
                    return false;
                }
            }
        }
        ok
    }
    #[allow(clippy::too_many_arguments)]
    fn eval_arr(
        &mut self,
        sid: Id,
        ai: u32,
        fl: u32,
        idx: usize,
        d: usize,
        a: &mut Ann,
        def: bool,
    ) -> bool {
        let (arr, items) = (
            &self.doc.arr_specs[ai as usize],
            tape_children(self.tape, idx),
        );
        let (mut ok, len) = (true, items.len() as u32);
        ok &= len >= arr.min_items || self.fail("minItems", sid, idx, "below minItems");
        ok &= arr.max_items.is_none_or(|m| len <= m)
            || self.fail("maxItems", sid, idx, "above maxItems");
        let (mut loc, pfx) = (Ann::default(), self.doc.prefix_items(arr));
        for (i, &iti) in items.iter().enumerate() {
            if self.diag.at_limit() {
                return false;
            }
            if let Some(tid) = pfx.get(i).copied().or(arr.items) {
                loc.mark(i);
                self.diag.push_i(i);
                ok &= self.eval0(tid, iti, d + 1);
                self.diag.pop();
            }
        }
        loc.all = arr.items.is_some();
        if let Some(cid) = arr.contains {
            let (mut mc, ann) = (0u32, (fl & node_flags::CONTAINS_ANNOTATES) != 0);
            for (i, &iti) in items.iter().enumerate() {
                if self.eval_silent(cid, iti, d + 1, &mut Ann::default()) {
                    mc += 1;
                    if ann {
                        loc.mark(i);
                    }
                }
            }
            ok &= mc >= arr.min_contains || self.fail("contains", sid, idx, "below minContains");
            ok &= arr.max_contains.is_none_or(|m| mc <= m)
                || self.fail("maxContains", sid, idx, "above maxContains");
        }
        if arr.unique_items && items.len() > 1 {
            let rem = self.opts.max_depth.saturating_sub(d).max(1);
            let mut hs: Vec<_> = items
                .iter()
                .enumerate()
                .map(|(i, &ti)| (tape_hash(self.tape, ti, &mut self.sc.unescape_buf, rem), i))
                .collect();
            hs.sort_unstable_by_key(|&(h, _)| h);
            'dup: for i in 0..hs.len() {
                for &(hj, j) in &hs[i + 1..] {
                    if hj != hs[i].0 {
                        break;
                    }
                    match tape_eq(
                        self.tape,
                        items[hs[i].1],
                        items[j],
                        &mut self.sc.unescape_buf,
                        &mut self.sc.unescape_buf2,
                        rem,
                    ) {
                        Some(true) => {
                            ok &= self.fail("uniqueItems", sid, items[j], "duplicate array items");
                            break 'dup;
                        }
                        Some(false) => {}
                        None => {
                            self.diag.truncated = true;
                            ok &= self.fail("max-depth", sid, items[j], "max depth exceeded");
                            break 'dup;
                        }
                    }
                }
            }
        }
        if !def && arr.unevaluated_items.is_some() {
            ok &= self.eval_uneval(false, ai, idx, d, &mut loc);
        }
        if ok {
            a.merge(&loc);
        }
        ok
    }
}

#[cfg(feature = "fmt-xml")]
impl<'a> TapeVal<'a, '_> {
    fn xbounds(&self, idx: usize) -> (usize, usize) {
        let ns = self.tape.nodes();
        (
            (idx + (ns[idx].n() as usize).max(1)).min(ns.len()),
            self.tape
                .first_content(u32::try_from(idx).unwrap_or(u32::MAX)),
        )
    }
    fn xs(&self, i: usize) -> &'a str {
        self.tape
            .nodes()
            .get(i)
            .and_then(|&n| self.tape.raw_bytes(n))
            .and_then(|b| core::str::from_utf8(b).ok())
            .unwrap_or("")
    }
    fn xqn(&self, ei: usize, raw: &'a str, attr: bool) -> (&'a str, &'a str) {
        let find = |want: &str| -> &'a str {
            let (Ok(e32), Some(sc)) = (u32::try_from(ei), self.tape.ns_scopes()) else {
                return "";
            };
            let mut hit = "";
            for (pid, uid) in sc.in_scope_namespaces(e32) {
                if sc
                    .prefix_bytes(pid)
                    .and_then(|b| core::str::from_utf8(b).ok())
                    == Some(want)
                {
                    hit = sc
                        .uri_bytes(uid)
                        .and_then(|b| core::str::from_utf8(b).ok())
                        .unwrap_or("");
                }
            }
            hit
        };
        match raw.split_once(':') {
            Some(("xml", l)) => ("http://www.w3.org/XML/1998/namespace", l),
            Some((p, l)) => (find(p), l),
            None => (if attr { "" } else { find("") }, raw),
        }
    }
    fn xtext(&self, i: usize) -> String {
        let ns = self.tape.nodes();
        if ns.get(i).and_then(|n| n.kind()) != Some(TapeKind::Element) {
            return String::from(self.xs(i));
        }
        let ((end, mut c), mut out) = (self.xbounds(i), String::new());
        while c < end {
            if ns[c].kind() == Some(TapeKind::Text) {
                out.push_str(self.xs(c));
            }
            c = self.tape.next_sibling(c);
        }
        out
    }
    fn xattrs(&self, ei: usize, b: (usize, usize)) -> Vec<usize> {
        let (ns, lim, mut out, mut c) = (self.tape.nodes(), b.1.min(b.0), Vec::new(), ei + 2);
        while c + 1 < lim
            && ns[c].role() == Some(TapeRole::Key)
            && ns[c + 1].kind() == Some(TapeKind::Attr)
        {
            out.push(c);
            c += 2;
        }
        out
    }
    fn eval_xsd_elem(&mut self, sid: Id, ei: u32, idx: usize, d: usize) -> bool {
        let ns = self.tape.nodes();
        if ns.get(idx).and_then(|n| n.kind()) != Some(TapeKind::Element) {
            return self.fail("xsd-element", sid, idx, "expected XML element");
        }
        let sp = &self.doc.xsd_elems[ei as usize];
        let (ens, eloc) = self.xqn(idx, self.xs(idx + 1), false);
        if self.doc.qname(sp.qname) != Some((ens, eloc)) {
            return self.fail("xsd-qname", sid, idx, "unexpected element QName");
        }
        if sp.abstract_elem {
            return self.fail("xsd-abstract", sid, idx, "abstract element");
        }
        let b @ (end, first) = self.xbounds(idx);
        let nil = self.xattrs(idx, b).into_iter().any(|c| {
            self.xqn(idx, self.xs(c), true) == ("http://www.w3.org/2001/XMLSchema-instance", "nil")
                && matches!(self.xs(c + 1).trim(), "true" | "1")
        });
        let mut ok = true;
        self.diag.push_k(eloc);
        if nil {
            ok &= sp.nillable || self.fail("xsd-nillable", sid, idx, "element not nillable");
            let mut c = first;
            while c < end {
                if ns[c].kind() == Some(TapeKind::Element)
                    || (ns[c].kind() == Some(TapeKind::Text) && !self.xs(c).is_empty())
                {
                    ok &= self.fail("xsd-nil-content", sid, c, "nilled element must be empty");
                    break;
                }
                c = self.tape.next_sibling(c);
            }
            if let Some(tn) = self.doc.node(sp.default_type)
                && tn.kind == NodeKind::XsdComplex
            {
                ok &= self.eval_xsd_attrs(
                    sp.default_type,
                    &self.doc.xsd_complex[tn.payload_a as usize],
                    idx,
                    b,
                    d,
                );
            }
        } else {
            ok &= sp
                .fixed_val
                .and_then(|f| self.doc.sym(f))
                .is_none_or(|w| self.xtext(idx).trim() == w)
                || self.fail("xsd-fixed", sid, idx, "fixed value mismatch");
            ok &= self.eval0(sp.default_type, idx, d + 1);
        }
        self.diag.pop();
        ok
    }
    fn eval_xsd_attrs(
        &mut self,
        sid: Id,
        cx: &XsdComplexSpec,
        ei: usize,
        b: (usize, usize),
        d: usize,
    ) -> bool {
        let empty = self.doc.symbols.lookup("").unwrap_or(SymbolId::NONE);
        let (mut seen, mut ok) = (vec![false; cx.attrs.len()], true);
        for cur in self.xattrs(ei, b) {
            let ar = self.xs(cur);
            if ar == "xmlns" || ar.starts_with("xmlns:") {
                continue;
            }
            let (ans, al) = self.xqn(ei, ar, true);
            if ans == "http://www.w3.org/2001/XMLSchema-instance" {
                continue;
            }
            let av = self.xs(cur + 1);
            if let Some(p) = cx
                .attrs
                .iter()
                .position(|a| self.doc.qname(a.qname) == Some((ans, al)))
            {
                seen[p] = true;
                let au = cx.attrs[p];
                if au.use_kind == XsdAttrUseKind::Prohibited {
                    ok &= self.fail("xsd-attr-prohibited", sid, cur, "prohibited attr");
                    continue;
                }
                ok &= au
                    .fixed_val
                    .and_then(|f| self.doc.sym(f))
                    .is_none_or(|w| av.trim() == w)
                    || self.fail("xsd-attr-fixed", sid, cur + 1, "fixed attr mismatch");
                self.diag.push_k(al);
                ok &= self.eval_xsd_simple(au.ty, av, self.span(cur + 1), d + 1);
                self.diag.pop();
            } else if let Some(ref wc) = cx.attr_wildcard {
                let sym = self
                    .doc
                    .symbols
                    .lookup(ans)
                    .unwrap_or(SymbolId(u32::MAX - 2));
                ok &= wc.ns.matches(sym, empty)
                    || self.fail("xsd-attr-wildcard", sid, cur, "attr wildcard rejected");
            } else {
                ok &= self.fail("xsd-attr-unexpected", sid, cur, "undeclared attribute");
            }
        }
        for (i, au) in cx.attrs.iter().enumerate() {
            ok &= (au.use_kind != XsdAttrUseKind::Required || seen[i])
                || self.fail("xsd-attr-required", sid, ei, "missing required attr");
        }
        ok
    }
    fn eval_xsd_cx(&mut self, sid: Id, cxi: u32, idx: usize, d: usize) -> bool {
        let cx = &self.doc.xsd_complex[cxi as usize];
        let (ns, b @ (end, first)) = (self.tape.nodes(), self.xbounds(idx));
        let mut ok = self.eval_xsd_attrs(sid, cx, idx, b, d);
        let (mut txt, mut els, mut c) = (String::new(), Vec::new(), first);
        while c < end {
            match (cx.content_kind, ns[c].kind()) {
                (XsdContentModel::Empty, Some(TapeKind::Element)) => {
                    ok &= self.fail("xsd-empty-content", sid, c, "non-empty content")
                }
                (XsdContentModel::Empty, Some(TapeKind::Text)) if !ns[c].is_ws_only() => {
                    ok &= self.fail("xsd-empty-content", sid, c, "non-empty content")
                }
                (XsdContentModel::Simple, Some(TapeKind::Element)) => {
                    ok &= self.fail("xsd-simple-content", sid, c, "element in simpleContent")
                }
                (XsdContentModel::Simple, Some(TapeKind::Text)) => txt.push_str(self.xs(c)),
                (
                    XsdContentModel::ElementOnly | XsdContentModel::Mixed,
                    Some(TapeKind::Element),
                ) => els.push(c),
                (XsdContentModel::ElementOnly, Some(TapeKind::Text)) if !ns[c].is_ws_only() => {
                    ok &= self.fail("xsd-element-only", sid, c, "text in element-only")
                }
                _ => {}
            }
            c = self.tape.next_sibling(c);
        }
        match cx.content_kind {
            XsdContentModel::Empty => ok,
            XsdContentModel::Simple => {
                ok & self.eval_xsd_simple(Id(cx.content_target), &txt, self.span(idx), d + 1)
            }
            XsdContentModel::ElementOnly | XsdContentModel::Mixed => {
                ok & self.run_auto(
                    sid,
                    &self.doc.automata[cx.content_target as usize],
                    idx,
                    &els,
                    d,
                )
            }
        }
    }
    fn run_auto(
        &mut self,
        sid: Id,
        a: &CountingAutomaton,
        pidx: usize,
        ch: &[usize],
        d: usize,
    ) -> bool {
        if a.is_all_group {
            let (mut cnts, mut ok) = (vec![0u32; a.all_items.len()], true);
            for &ci in ch {
                let qn = self.xqn(ci, self.xs(ci + 1), false);
                let Some(p) = a
                    .all_items
                    .iter()
                    .position(|&(q, _, _, _)| self.doc.qname(q) == Some(qn))
                else {
                    ok &= self.fail("xsd-content-model", sid, ci, "unexpected element in xs:all");
                    continue;
                };
                cnts[p] += 1;
                ok &= a.all_items[p].3.is_none_or(|m| cnts[p] <= m)
                    || self.fail("xsd-max-occurs", sid, ci, "maxOccurs exceeded");
                ok &= self.eval0(a.all_items[p].1, ci, d + 1);
            }
            if !(ch.is_empty() && a.nullable) {
                for (i, &(_, _, mn, _)) in a.all_items.iter().enumerate() {
                    ok &= cnts[i] >= mn
                        || self.fail("xsd-min-occurs", sid, pidx, "missing xs:all element");
                }
            }
            return ok;
        }
        let (mut pos, mut cnts, mut act, mut ok) = (0u16, [0u32; 15], 0u16, true);
        for &ci in ch {
            let (cns, cl) = self.xqn(ci, self.xs(ci + 1), false);
            let Some((np, m)) =
                xsd_auto_step(self.doc, a, pos, &mut cnts, &mut act, cns, cl, false)
            else {
                return self.fail("xsd-content-model", sid, ci, "unexpected element");
            };
            pos = np;
            match m {
                GlushkovMatch::Element { elem_node, .. } => ok &= self.eval0(*elem_node, ci, d + 1),
                GlushkovMatch::Wildcard(w) if w.process != XsdProcessContents::Skip => {
                    if let Some(eid) = self.find_global_xsd_elem(cns, cl) {
                        ok &= self.eval0(eid, ci, d + 1);
                    } else if w.process == XsdProcessContents::Strict {
                        ok &= self.fail(
                            "xsd-wildcard-strict",
                            sid,
                            ci,
                            "missing strict wildcard decl",
                        );
                    }
                }
                _ => {}
            }
        }
        ok & (xsd_auto_accepts(a, pos, &cnts, act)
            || self.fail("xsd-content-model", sid, pidx, "incomplete content model"))
    }
    fn find_global_xsd_elem(&self, ns: &str, local: &str) -> Option<Id> {
        let rid = self.doc.deref_static(self.doc.root);
        let rn = self.doc.node(rid)?;
        let check = |eid: Id| {
            let n = self.doc.node(self.doc.deref_static(eid))?;
            (n.kind == NodeKind::XsdElement
                && self
                    .doc
                    .qname(self.doc.xsd_elems[n.payload_a as usize].qname)
                    == Some((ns, local)))
            .then_some(eid)
        };
        match rn.kind {
            NodeKind::XsdElement => check(rid),
            NodeKind::AnyOf => self.doc.node_list(*rn).iter().find_map(|&cid| check(cid)),
            _ => None,
        }
    }
    fn eval_xsd_simple(&mut self, nid: Id, raw: &str, sp: Span, d: usize) -> bool {
        if !self.enter(nid, sp, d) {
            return false;
        }
        let sid = self.doc.deref_static(nid);
        let Some(&node) = self.doc.node(sid) else {
            return true;
        };
        if node.kind == NodeKind::False {
            self.diag.err("false", sid, sp, "rejected by false");
            return false;
        }
        if node.kind != NodeKind::XsdSimple {
            return true;
        }
        let spec = &self.doc.xsd_simple[node.payload_a as usize];
        let norm = normalize_whitespace_cow(raw, spec.whitespace);
        let s = norm.as_ref();
        let (ok, fty) = match spec.variety {
            XsdSimpleVariety::Atomic => {
                let mut ok = spec
                    .base
                    .is_none_or(|b| self.eval_xsd_simple(b, s, sp, d + 1));
                if let Some(bn) = spec.builtin.and_then(|bi| self.doc.sym(bi))
                    && !match bn {
                        "boolean" => matches!(s, "true" | "false" | "1" | "0"),
                        "decimal" => {
                            Decimal128::from_str_exact(s).is_some() && !s.contains(['e', 'E'])
                        }
                        "float" | "double" => valid_xsd_float_lex(s),
                        _ => true,
                    }
                {
                    ok = false;
                    self.diag
                        .err("xsd-datatype", sid, sp, "invalid XSD datatype");
                }
                (ok, node.types)
            }
            XsdSimpleVariety::List => {
                let mut ok = spec
                    .base
                    .is_none_or(|b| self.eval_xsd_simple(b, s, sp, d + 1));
                for tok in s.split_whitespace() {
                    if !self.step() {
                        return false;
                    }
                    if let Some(it) = spec.item_type {
                        ok &= self.eval_xsd_simple(it, tok, sp, d + 1);
                    }
                }
                (ok, SchemaType::STRING)
            }
            XsdSimpleVariety::Union => {
                let base_ok = spec
                    .base
                    .is_none_or(|b| self.eval_xsd_simple(b, s, sp, d + 1));
                let (ps, pf) = (self.diag.silent, self.diag.silent_failed);
                let ok = spec.member_types.is_empty()
                    || spec.member_types.iter().any(|&m| {
                        (self.diag.silent, self.diag.silent_failed) = (true, false);
                        self.eval_xsd_simple(m, s, sp, d + 1)
                    });
                (self.diag.silent, self.diag.silent_failed) = (ps, pf);
                if !ok {
                    self.diag.err("xsd-union", sid, sp, "union mismatch");
                    return false;
                }
                (base_ok, SchemaType::STRING)
            }
        };
        ok & spec
            .facets
            .is_none_or(|fid| self.eval_xsd_facet(fid, fty, s, sp))
    }
    fn eval_xsd_facet(&mut self, fid: Id, ty: SchemaType, s: &str, sp: Span) -> bool {
        let Some(&node) = self.doc.node(fid) else {
            return true;
        };
        match node.kind {
            NodeKind::AllOf => self
                .doc
                .node_list(node)
                .iter()
                .fold(true, |a, &c| a & self.eval_xsd_facet(c, ty, s, sp)),
            NodeKind::Numeric => {
                let int_lex_ok = ty != SchemaType::SEMANTIC_INT || {
                    let body = s.strip_prefix(['+', '-']).unwrap_or(s);
                    !body.is_empty() && body.bytes().all(|b| b.is_ascii_digit())
                };
                match int_lex_ok.then(|| Decimal128::from_str_exact(s)).flatten() {
                    Some(d) if ty != SchemaType::SEMANTIC_INT || d.is_integer() => {
                        self.check(|cx| {
                            cx.check_num(&cx.doc.num_specs[node.payload_a as usize], d, fid, sp)
                        })
                    }
                    _ => {
                        self.diag.err("xsd-numeric", fid, sp, "invalid numeric");
                        false
                    }
                }
            }
            NodeKind::String => self
                .check(|cx| cx.check_str(&cx.doc.str_specs[node.payload_a as usize], s, fid, sp)),
            NodeKind::Binary => self.check(|cx| {
                cx.check_bin(
                    &cx.doc.bin_specs[node.payload_a as usize],
                    s.as_bytes(),
                    fid,
                    sp,
                )
            }),
            NodeKind::Array => {
                let arr = &self.doc.arr_specs[node.payload_a as usize];
                let count = s.split_whitespace().count() as u32;
                let mut ok = true;
                if count < arr.min_items {
                    self.diag.err("minLength", fid, sp, "list below minLength");
                    ok = false;
                }
                if arr.max_items.is_some_and(|m| count > m) {
                    self.diag.err("maxLength", fid, sp, "list above maxLength");
                    ok = false;
                }
                ok
            }
            NodeKind::Enum => match self.doc.constraint(fid) {
                Constraint::Enum(ls)
                    if ls.iter().any(|l| match l {
                        SchemaLiteral::String(c) => c == s,
                        SchemaLiteral::Number(d) => {
                            Decimal128::from_str_exact(s).is_some_and(|v| v == *d)
                        }
                        _ => false,
                    }) =>
                {
                    true
                }
                _ => {
                    self.diag.err("enumeration", fid, sp, "XSD enum mismatch");
                    false
                }
            },
            _ => true,
        }
    }
}
#[cfg(feature = "fmt-xml")]
fn valid_xsd_float_lex(s: &str) -> bool {
    if matches!(s, "INF" | "-INF" | "NaN") {
        return true;
    }
    let b = s.as_bytes();
    let digs = |i: &mut usize| -> usize {
        let start = *i;
        while b.get(*i).is_some_and(u8::is_ascii_digit) {
            *i += 1;
        }
        *i - start
    };
    let mut i = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    let int_d = digs(&mut i);
    let frac_d = if b.get(i) == Some(&b'.') {
        i += 1;
        digs(&mut i)
    } else {
        0
    };
    if int_d == 0 && frac_d == 0 {
        return false;
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1 + usize::from(matches!(b.get(i + 1), Some(b'+' | b'-')));
        if digs(&mut i) == 0 {
            return false;
        }
    }
    i == b.len()
}
fn classify_tape(tape: &TreeTape<'_>, tn: Node) -> (SchemaType, Option<Decimal128>) {
    match tn.kind() {
        Some(TapeKind::Null) => (SchemaType::NULL, None),
        Some(TapeKind::True | TapeKind::False) => (SchemaType::BOOL, None),
        Some(TapeKind::Number) => classify_json_num(tape.raw_bytes(tn).unwrap_or(&[])),
        Some(TapeKind::Int) => (
            SchemaType::LEX_INT,
            Some(Decimal128::from_i64(tn.lo() as i64)),
        ),
        Some(TapeKind::Uint) => (
            SchemaType::LEX_INT,
            Some(Decimal128::from_i128(i128::from(tn.lo()))),
        ),
        Some(TapeKind::Float) => {
            let f = f64::from_bits(tn.lo());
            let d = f
                .is_finite()
                .then(|| Decimal128::from_str_exact(&format!("{f}")))
                .flatten();
            (
                if d.is_some_and(Decimal128::is_integer) {
                    SchemaType::MATH_INT
                } else {
                    SchemaType::NUMBER
                },
                d,
            )
        }
        Some(TapeKind::Decimal64) => {
            let sc = ((tn.n() >> 8) & 0xFF) as i8;
            let d = (sc >= 0)
                .then(|| Decimal128::new(i128::from(tn.lo() as i64), sc as u8))
                .flatten();
            let ty = match d.is_some_and(Decimal128::is_integer) {
                true if sc == 0 => SchemaType::LEX_INT,
                true => SchemaType::MATH_INT,
                false => SchemaType::NUMBER,
            };
            (ty, d)
        }
        Some(TapeKind::String | TapeKind::Text | TapeKind::Date32 | TapeKind::Timestamp64) => {
            (SchemaType::STRING, None)
        }
        Some(TapeKind::Bytes) => (SchemaType::BINARY, None),
        Some(TapeKind::Array) => (SchemaType::ARRAY, None),
        Some(TapeKind::Object) => (SchemaType::OBJECT, None),
        Some(TapeKind::Element) => (SchemaType::XML_ELEM, None),
        Some(TapeKind::Attr) => (SchemaType::XML_ATTR, None),
        _ => (SchemaType::EMPTY, None),
    }
}
fn tape_children(tape: &TreeTape<'_>, idx: usize) -> Vec<usize> {
    let end = idx.saturating_add((tape.nodes()[idx].n() as usize).max(1));
    let (mut out, mut c) = (Vec::new(), idx + 1);
    while c < end {
        out.push(c);
        c = tape.next_sibling(c);
    }
    out
}
fn tape_obj_entries(t: &TreeTape<'_>, st: usize, b: &mut Vec<u8>) -> Vec<(String, usize, usize)> {
    let end = st.saturating_add((t.nodes()[st].n() as usize).max(1));
    let (mut out, mut c) = (Vec::new(), st + 1);
    while c + 1 < end {
        let k = t.decode_string_lossy(t.nodes()[c], b);
        let vi = t.next_sibling(c);
        if vi >= end {
            break;
        }
        out.push((k, c, vi));
        c = t.next_sibling(vi);
    }
    out
}
fn tape_obj_map(tape: &TreeTape<'_>, st: usize, buf: &mut Vec<u8>) -> BTreeMap<String, usize> {
    tape_obj_entries(tape, st, buf)
        .into_iter()
        .map(|(k, _, v)| (k, v))
        .collect()
}

fn is_num_k(k: Option<TapeKind>) -> bool {
    matches!(
        k,
        Some(
            TapeKind::Number
                | TapeKind::Int
                | TapeKind::Uint
                | TapeKind::Float
                | TapeKind::Decimal64
        )
    )
}
fn tape_eq_lit(
    tape: &TreeTape<'_>,
    idx: usize,
    lit: &SchemaLiteral,
    buf: &mut Vec<u8>,
    rem_depth: usize,
) -> Option<bool> {
    if rem_depth == 0 {
        return None;
    }
    let Some(&n) = tape.nodes().get(idx) else {
        return Some(false);
    };
    Some(match (n.kind(), lit) {
        (Some(TapeKind::Null), SchemaLiteral::Null)
        | (Some(TapeKind::True), SchemaLiteral::Bool(true))
        | (Some(TapeKind::False), SchemaLiteral::Bool(false)) => true,
        (k, SchemaLiteral::Number(d)) if is_num_k(k) => classify_tape(tape, n)
            .1
            .is_some_and(|v| v.cmp_exact(*d) == Ordering::Equal),
        (Some(TapeKind::String), SchemaLiteral::String(s)) => {
            tape.decode_string_lossy(n, buf) == *s
        }
        (Some(TapeKind::Bytes), SchemaLiteral::Binary(b)) => {
            tape.raw_bytes(n) == Some(b.as_slice())
        }
        (Some(TapeKind::Array), SchemaLiteral::Array(xs)) => {
            let cs = tape_children(tape, idx);
            if cs.len() != xs.len() {
                return Some(false);
            }
            for (&c, x) in cs.iter().zip(xs) {
                if !tape_eq_lit(tape, c, x, buf, rem_depth - 1)? {
                    return Some(false);
                }
            }
            true
        }
        (Some(TapeKind::Object), SchemaLiteral::Object(es)) => {
            let m = tape_obj_map(tape, idx, buf);
            if m.len() != es.len() {
                return Some(false);
            }
            for (k, v) in es {
                let Some(&vi) = m.get(k) else {
                    return Some(false);
                };
                if !tape_eq_lit(tape, vi, v, buf, rem_depth - 1)? {
                    return Some(false);
                }
            }
            true
        }
        _ => false,
    })
}

fn tape_hash(tape: &TreeTape<'_>, idx: usize, buf: &mut Vec<u8>, rem_depth: usize) -> u64 {
    if rem_depth == 0 {
        return splitmix64(0xFE);
    }
    let Some(&n) = tape.nodes().get(idx) else {
        return 0;
    };
    match n.kind() {
        Some(TapeKind::Null) => splitmix64(1),
        Some(TapeKind::False) => splitmix64(2),
        Some(TapeKind::True) => splitmix64(3),
        k if is_num_k(k) => {
            let d = classify_tape(tape, n)
                .1
                .unwrap_or(Decimal128::ZERO)
                .normalize();
            splitmix64(
                4 ^ splitmix64(d.mantissa as u64)
                    ^ splitmix64(((d.mantissa >> 64) as u64).rotate_left(17))
                    ^ u64::from(d.scale),
            )
        }
        Some(TapeKind::String) => {
            splitmix64(5 ^ splitmix64_bytes(tape.decode_string_lossy(n, buf).as_bytes()))
        }
        Some(TapeKind::Array) => {
            let cs = tape_children(tape, idx);
            splitmix64(
                7 ^ (cs.len() as u64)
                    ^ cs.iter().fold(0u64, |a, &c| {
                        splitmix64(a.rotate_left(13) ^ tape_hash(tape, c, buf, rem_depth - 1))
                    }),
            )
        }
        Some(TapeKind::Object) => {
            let m = tape_obj_map(tape, idx, buf);
            splitmix64(
                8 ^ (m.len() as u64)
                    ^ m.iter().fold(0u64, |a, (k, &vi)| {
                        a.wrapping_add(splitmix64(
                            splitmix64_bytes(k.as_bytes())
                                ^ tape_hash(tape, vi, buf, rem_depth - 1).rotate_left(7),
                        ))
                    }),
            )
        }
        _ => splitmix64(0xFF),
    }
}
fn tape_eq(
    tape: &TreeTape<'_>,
    a: usize,
    b: usize,
    b1: &mut Vec<u8>,
    b2: &mut Vec<u8>,
    rem_depth: usize,
) -> Option<bool> {
    if rem_depth == 0 {
        return None;
    }
    let (Some(&na), Some(&nb)) = (tape.nodes().get(a), tape.nodes().get(b)) else {
        return Some(false);
    };
    Some(match (na.kind(), nb.kind()) {
        (Some(k1 @ (TapeKind::Null | TapeKind::True | TapeKind::False)), Some(k2)) => k1 == k2,
        (ka, kb) if is_num_k(ka) && is_num_k(kb) => {
            matches!((classify_tape(tape, na).1, classify_tape(tape, nb).1), (Some(x), Some(y)) if x.cmp_exact(y) == Ordering::Equal)
        }
        (Some(TapeKind::String), Some(TapeKind::String)) => {
            tape.decode_string_lossy(na, b1) == tape.decode_string_lossy(nb, b2)
        }
        (Some(TapeKind::Array), Some(TapeKind::Array)) => {
            let (ca, cb) = (tape_children(tape, a), tape_children(tape, b));
            if ca.len() != cb.len() {
                return Some(false);
            }
            for (x, y) in ca.into_iter().zip(cb) {
                if !tape_eq(tape, x, y, b1, b2, rem_depth - 1)? {
                    return Some(false);
                }
            }
            true
        }
        (Some(TapeKind::Object), Some(TapeKind::Object)) => {
            let (ma, mb) = (tape_obj_map(tape, a, b1), tape_obj_map(tape, b, b2));
            if ma.len() != mb.len() {
                return Some(false);
            }
            for (k, &va) in &ma {
                let Some(&vb) = mb.get(k) else {
                    return Some(false);
                };
                if !tape_eq(tape, va, vb, b1, b2, rem_depth - 1)? {
                    return Some(false);
                }
            }
            true
        }
        _ => false,
    })
}

// Tier 2 Columnar Pushdown (`#[cfg(feature = "__columnar")]`)

#[cfg(feature = "__columnar")]
const MAX_DICT_PUSH: usize = 4096;

#[cfg(feature = "__columnar")]
struct BatchCtx<'a> {
    doc: &'a SchemaDoc,
    opts: &'a ValidateOptions,
    raw_len: usize,
    sel: Option<&'a [u32]>,
    sel_mask: Option<Vec<u64>>,
    outliers: Option<&'a ValidityBitmap>,
    diag: Diag,
    stats: ValidationStats,
}

#[cfg(feature = "__columnar")]
impl BatchCtx<'_> {
    fn for_rows(&mut self, mut f: impl FnMut(&mut Self, usize)) {
        for i in 0..self.sel.map_or(self.raw_len, <[u32]>::len) {
            let r = self.sel.map_or(i, |s| s[i] as usize);
            if r < self.raw_len && !self.outliers.is_some_and(|o| r < o.len() && o.is_valid(r)) {
                f(self, r);
                if self.diag.at_limit() {
                    break;
                }
            }
        }
    }
    fn emit_words(
        &mut self,
        nw: usize,
        col: Option<&str>,
        rule: &'static str,
        sid: Id,
        mut wfn: impl FnMut(usize, u64) -> u64,
    ) -> bool {
        let total_words = self.raw_len.div_ceil(64);
        let nw = nw.min(total_words);
        for wi in 0..nw {
            let m = if wi + 1 == total_words && (self.raw_len & 63) != 0 {
                (1u64 << (self.raw_len & 63)) - 1
            } else {
                u64::MAX
            };
            let sel_w = self
                .sel_mask
                .as_deref()
                .map_or(u64::MAX, |sm| sm.get(wi).copied().unwrap_or(0));
            if sel_w == 0 {
                continue;
            }
            let mut w = wfn(wi, m)
                & sel_w
                & !self
                    .outliers
                    .and_then(|o| o.words().get(wi).copied())
                    .unwrap_or(0);
            while w != 0 {
                let r = wi * 64 + w.trailing_zeros() as usize;
                if r >= self.raw_len {
                    break;
                }
                self.diag.err_row(r, col, rule, sid);
                if self.diag.at_limit() {
                    return false;
                }
                w &= w - 1;
            }
        }
        true
    }
    fn eval_row(&mut self, raw: &[u8], row: usize, sc: &mut Sc) {
        let so = self.diag.sub_opts(self.opts, None);
        let rep = validate_json_bytes(self.doc, raw, &so, sc);
        self.stats.steps += rep.stats.steps;
        self.diag.merge(rep, Some((row, None)));
    }
    fn row_json(col: &Col<'_>, row: usize, out: &mut Vec<u8>) {
        let mut sink = JsonSink::compact_direct(out);
        let _ = write_col_row_json(col, row, 0, &mut sink).and_then(|()| sink.flush_buf());
    }
    fn col_abs(col: Option<&Col<'_>>, wi: usize, m: u64) -> u64 {
        match col {
            None => m,
            Some(c)
                if matches!(
                    c.data,
                    ColumnData::Constant {
                        value: ScalarValue::Absent,
                        ..
                    }
                ) =>
            {
                m
            }
            Some(c) => {
                c.absent()
                    .and_then(|b| b.words().get(wi).copied())
                    .unwrap_or(0)
                    & m
            }
        }
    }
    fn eval_cell(
        d: &Doc,
        s: Id,
        c: &Col<'_>,
        r: usize,
        o: &Opts,
        sc: &mut Sc,
        b: &mut Vec<u8>,
    ) -> Rep {
        b.clear();
        Self::row_json(c, r, b);
        match json::build(b) {
            Ok(t) => validate_tape_node(d, s, &t, 0, o, sc, 0, ""),
            Err(e) => syntax_err(
                o,
                "json",
                usize::try_from(e.offset).unwrap_or(usize::MAX),
                &format!("{e}"),
            ),
        }
    }
    fn fast_obj(
        &mut self,
        sid: Id,
        obj: &ObjectSpec,
        cols: &[(Cow<'_, str>, &Col<'_>)],
        sc: &mut Sc,
    ) {
        let (nw, doc) = (self.raw_len.div_ceil(64), self.doc);
        let find = |nm: &str| cols.iter().find(|(n, _)| n.as_ref() == nm).map(|&(_, c)| c);
        for &rs in &obj.required {
            if self.diag.at_limit() {
                break;
            }
            let c = find(doc.sym(rs).unwrap_or(""));
            self.emit_words(nw, None, "required", sid, |wi, m| Self::col_abs(c, wi, m));
        }
        for dep in &obj.dep_required {
            let Some(tc) = find(doc.sym(dep.trigger).unwrap_or("")) else {
                continue;
            };
            for &rs in &dep.required {
                if self.diag.at_limit() {
                    break;
                }
                let rc = find(doc.sym(rs).unwrap_or(""));
                self.emit_words(nw, None, "dependentRequired", sid, |wi, m| {
                    (!Self::col_abs(Some(tc), wi, m) & m) & Self::col_abs(rc, wi, m)
                });
            }
        }
        for (cn, col) in cols {
            if self.diag.at_limit() {
                break;
            }
            if let Some(ps) = doc
                .symbols
                .lookup(cn)
                .and_then(|s| obj.find_prop(s))
                .map(|p| p.schema)
                .or(obj.additional_props)
            {
                self.validate_col(ps, cn, col, sc);
            }
        }
        if obj.min_props > 0 || obj.max_props.is_some() {
            self.for_rows(|s, r| {
                let p = cols.iter().filter(|(_, c)| !c.is_absent(r)).count() as u32;
                if p < obj.min_props {
                    s.diag.err_row(r, None, "minProperties", sid);
                }
                if obj.max_props.is_some_and(|m| p > m) {
                    s.diag.err_row(r, None, "maxProperties", sid);
                }
            });
        }
    }
    fn validate_col(&mut self, psid: Id, cn: &str, col: &Col<'_>, sc: &mut Sc) {
        let sid = self.doc.deref_static(psid);
        let Some(&node) = self.doc.node(sid) else {
            return;
        };
        if node.kind == NodeKind::True {
            return;
        }
        if node.kind == NodeKind::False {
            return self.for_rows(|s, r| {
                if !col.is_absent(r) {
                    s.diag.err_row(r, Some(cn), "false", sid);
                }
            });
        }
        let null_ok = node.types.contains(SchemaType::NULL)
            && match self.doc.constraint(sid) {
                Constraint::Const(c) => *c == SchemaLiteral::Null,
                Constraint::Enum(ls) => ls.contains(&SchemaLiteral::Null),
                _ => true,
            };
        if !null_ok
            && !col.is_fast_all_valid()
            && let Some(vbm) = col.validity()
        {
            let nw = self.raw_len.div_ceil(64).min(vbm.words().len());
            let ab = col.absent().map(|a| a.words());
            if !self.emit_words(nw, Some(cn), "type", sid, |wi, m| {
                (!vbm.words()[wi]) & !ab.and_then(|a| a.get(wi).copied()).unwrap_or(0) & m
            }) {
                return;
            }
        }
        let (doc, ff, mut b) = (self.doc, Opts::fail_fast(), Vec::new());
        let mut cell_ok = |c: &Col<'_>, r: usize, sc: &mut Sc| {
            c.is_absent(r)
                || (c.is_null(r) && null_ok)
                || (!c.is_null(r) && Self::eval_cell(doc, sid, c, r, &ff, sc, &mut b).valid)
        };
        if matches!(&col.data, ColumnData::Constant { .. }) {
            if !cell_ok(col, 0, sc) {
                self.for_rows(|s, r| s.diag.err_row(r, Some(cn), "constraint", sid));
            }
            return;
        }
        if let ColumnData::Dictionary { keys, values } = &col.data
            && values.len() <= MAX_DICT_PUSH
        {
            let (mut pass, mut all_ok) = (vec![0u64; values.len().div_ceil(64)], true);
            for c in 0..values.len() {
                self.stats.steps += 1;
                if cell_ok(values, c, sc) {
                    pass[c >> 6] |= 1u64 << (c & 63);
                } else {
                    all_ok = false;
                }
            }
            if !all_ok {
                self.for_rows(|s, r| {
                    let c = keys.get(r);
                    if col.is_valid(r) && !col.is_absent(r) && ((pass[c >> 6] >> (c & 63)) & 1) == 0
                    {
                        s.diag.err_row(r, Some(cn), "constraint", sid);
                    }
                });
            }
            return;
        }
        if !null_ok
            && let ColumnData::Dictionary { keys, values } = &col.data
            && !values.is_fast_all_valid()
        {
            self.for_rows(|s, r| {
                if col.is_valid(r) && !col.is_absent(r) && values.is_null(keys.get(r)) {
                    s.diag.err_row(r, Some(cn), "type", sid);
                }
            });
            if self.diag.at_limit() {
                return;
            }
        }
        if node.kind == NodeKind::Numeric
            && let Some(sp) = doc.num_specs.get(node.payload_a as usize)
            && sp.max_total_digits.is_none()
            && sp.max_fraction_digits.is_none()
            && self.pushdown_num(sid, cn, col, node.types, sp)
        {
            return;
        }
        if node.kind == NodeKind::String
            && col.logical_type == LogicalType::Utf8
            && let ColumnData::StringView { views, buffers } = &col.data
            && let Some(spec) = doc.str_specs.get(node.payload_a as usize)
        {
            let bufs = buffers.as_slice();
            self.for_rows(|s, r| {
                if !col.is_valid(r) || col.is_absent(r) {
                    return;
                }
                s.stats.steps += 1;
                let Ok(val) = core::str::from_utf8(views[r].as_bytes(bufs)) else {
                    s.diag.err_row(r, Some(cn), "type", sid);
                    return;
                };
                s.diag.push_i(r);
                s.diag.push_k(cn);
                ScalarCtx {
                    doc: s.doc,
                    opts: s.opts,
                    sc,
                    diag: &mut s.diag,
                }
                .check_str(spec, val, sid, None);
                s.diag.pop();
                s.diag.pop();
            });
            return;
        }
        if node.kind == NodeKind::TypeGuard {
            let want = match col.logical_type.unwrap_dict() {
                LogicalType::Null => SchemaType::NULL,
                LogicalType::Bool => SchemaType::BOOL,
                LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64 => {
                    SchemaType::LEX_INT
                }
                LogicalType::Utf8 | LogicalType::Date32 | LogicalType::Timestamp64 { .. } => {
                    SchemaType::STRING
                }
                LogicalType::Binary => SchemaType::BINARY,
                LogicalType::List(_) => SchemaType::ARRAY,
                LogicalType::Struct(_) => SchemaType::OBJECT,
                _ => SchemaType::EMPTY,
            };
            if !want.is_empty() && node.types.contains(want) {
                return;
            }
        }
        self.for_rows(|s, r| {
            if !col.is_valid(r) || col.is_absent(r) {
                return;
            }
            if let ColumnData::Dictionary { keys, values } = &col.data {
                let c = keys.get(r);
                if values.is_absent(c) || values.is_null(c) {
                    return;
                }
            }
            s.stats.steps += 1;
            let so = s.diag.sub_opts(s.opts, None);
            let rep = Self::eval_cell(s.doc, sid, col, r, &so, sc, &mut b);
            if !rep.valid {
                s.diag.merge(rep, Some((r, Some(cn))));
            }
        });
    }
    fn pushdown_num(&mut self, s: Id, cn: &str, c: &Col<'_>, ty: SchemaType, sp: &NumSpec) -> bool {
        let ib = |d: Option<Decimal128>, delta: i128| match d {
            None => Some(None),
            Some(v) => {
                let n = v.normalize();
                (n.scale == 0)
                    .then(|| n.mantissa.checked_add(delta))?
                    .map(Some)
            }
        };
        let mult_i128 = match sp.multiple_of {
            None => Some(None),
            Some(m) => {
                let n = m.normalize();
                if n.scale == 0 && n.mantissa > 0 {
                    Some(Some(n.mantissa))
                } else {
                    None
                }
            }
        };
        let vw = c.validity().map(|v| v.words());
        let aw = c.absent().map(|a| a.words());
        let mut run = |len: usize, bad: &dyn Fn(usize) -> bool| {
            let lim = len.min(self.raw_len);
            self.emit_words(lim.div_ceil(64), Some(cn), "bounds", s, |ci, _| {
                let mut m = (ci * 64..(ci * 64 + 64).min(lim))
                    .fold(0u64, |acc, i| acc | (u64::from(bad(i)) << (i - ci * 64)));
                if let Some(w) = vw {
                    m &= w.get(ci).copied().unwrap_or(0);
                }
                if let Some(w) = aw {
                    m &= !w.get(ci).copied().unwrap_or(0);
                }
                m
            });
            true
        };
        let ibs = || {
            ib(sp.min, i128::from(sp.min_exclusive))
                .zip(ib(sp.max, -i128::from(sp.max_exclusive)))
                .zip(mult_i128)
        };
        macro_rules! flat_int {
            ($vs:expr) => {
                ibs().is_some_and(|((lo, hi), mul)| {
                    run($vs.len(), &|i| {
                        let v = i128::from($vs[i]);
                        lo.is_some_and(|l| v < l)
                            | hi.is_some_and(|h| v > h)
                            | mul.is_some_and(|m| v % m != 0)
                    })
                })
            };
        }
        match &c.data {
            ColumnData::FlatI64(vs)
                if ty.contains(SchemaType::LEX_INT) && c.logical_type == LogicalType::Int64 =>
            {
                flat_int!(vs)
            }
            ColumnData::FlatI32(vs)
                if ty.contains(SchemaType::LEX_INT) && c.logical_type == LogicalType::Int32 =>
            {
                flat_int!(vs)
            }
            ColumnData::FlatU64(vs)
                if ty.contains(SchemaType::LEX_INT) && c.logical_type == LogicalType::UInt64 =>
            {
                flat_int!(vs)
            }
            ColumnData::FlatI128(vs)
                if matches!(c.logical_type, LogicalType::Decimal { scale, .. } if (0..=38).contains(&scale))
                    && (ty.contains(SchemaType::JSON_NUM)
                        || (matches!(c.logical_type, LogicalType::Decimal { scale: 0, .. })
                            && ty.contains(SchemaType::LEX_INT))) =>
            {
                let LogicalType::Decimal { scale, .. } = c.logical_type else {
                    return false;
                };
                let sc_u8 = scale as u8;
                run(vs.len(), &|i| {
                    let Some(v) = Decimal128::new(vs[i], sc_u8) else {
                        return true;
                    };
                    sp.min.is_some_and(|lo| match v.cmp_exact(lo) {
                        Ordering::Less => true,
                        Ordering::Equal => sp.min_exclusive,
                        Ordering::Greater => false,
                    }) || sp.max.is_some_and(|hi| match v.cmp_exact(hi) {
                        Ordering::Greater => true,
                        Ordering::Equal => sp.max_exclusive,
                        Ordering::Less => false,
                    }) || sp
                        .multiple_of
                        .is_some_and(|m| v.is_multiple_of(m) != Some(true))
                })
            }
            ColumnData::FlatF64(vs)
                if sp.multiple_of.is_none() && ty.contains(SchemaType::JSON_NUM) =>
            {
                run(vs.len(), &|i| {
                    let v = vs[i];
                    !v.is_finite()
                        || sp.min.is_some_and(|lo| {
                            match cmp_decimal_vs_f64(lo.mantissa, lo.scale as i8, v) {
                                Some(Ordering::Greater) => true,
                                Some(Ordering::Equal) => sp.min_exclusive,
                                _ => false,
                            }
                        })
                        || sp.max.is_some_and(|hi| {
                            match cmp_decimal_vs_f64(hi.mantissa, hi.scale as i8, v) {
                                Some(Ordering::Less) => true,
                                Some(Ordering::Equal) => sp.max_exclusive,
                                _ => false,
                            }
                        })
                })
            }
            _ => false,
        }
    }
}

#[cfg(feature = "__columnar")]
fn validate_batch_impl(
    doc: &Doc,
    batch: &Batch<'_>,
    names: Option<&[&str]>,
    opts: &Opts,
    sc: &mut Sc,
) -> Rep {
    let stats = ValidationStats {
        rows_validated: batch.len(),
        ..ValidationStats::default()
    };
    let root_id = doc.deref_static(doc.root);
    let Some(&rnode) = (!doc.root.is_none() && !batch.is_empty())
        .then(|| doc.node(root_id))
        .flatten()
    else {
        return ok_report(ExecTier::Tier2TapeVec, stats);
    };
    let eff_obj = match rnode.kind {
        NodeKind::Object => Some((root_id, rnode.payload_a)),
        NodeKind::AllOf => match doc.node_list(rnode) {
            [f, rest @ ..]
                if doc.node(*f).is_some_and(|n| n.kind == NodeKind::Object)
                    && rest
                        .iter()
                        .all(|&c| doc.node(c).is_some_and(|n| n.kind == NodeKind::OpaqueCheck)) =>
            {
                Some((*f, doc.nodes[f.0 as usize].payload_a))
            }
            _ => None,
        },
        _ => None,
    };
    let raw_len = batch.raw_len();
    let sel_mask = batch.sel.as_deref().map(|sel| {
        let mut words = vec![0u64; raw_len.div_ceil(64)];
        for &r in sel {
            let r = r as usize;
            if r < raw_len {
                words[r >> 6] |= 1u64 << (r & 63);
            }
        }
        words
    });
    let mut ctx = BatchCtx {
        doc,
        opts,
        raw_len,
        sel: batch.sel.as_deref(),
        sel_mask,
        outliers: batch.outlier_mask.as_ref(),
        diag: Diag::new(opts, "columnar"),
        stats,
    };
    if batch.has_outliers() {
        for r in 0..ctx.raw_len {
            if ctx.diag.at_limit() {
                break;
            }
            if batch.is_outlier(r)
                && ctx.sel.is_none_or(|s| s.contains(&(r as u32)))
                && let Some(raw) = batch.outlier_raw_bytes(r as u32)
            {
                ctx.eval_row(raw, r, sc);
            }
        }
    }
    let cols: Vec<(Cow<'_, str>, &Col<'_>)> = match (names, eff_obj) {
        (Some(ns), _) => ns
            .iter()
            .map(|&s| Cow::Borrowed(s))
            .zip(&batch.columns)
            .collect(),
        (None, Some((_, oi))) => {
            let ps = &doc.obj_specs[oi as usize].props;
            batch
                .columns
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let name = ps
                        .get(i)
                        .and_then(|p| doc.sym(p.name))
                        .map(Cow::Borrowed)
                        .unwrap_or_else(|| {
                            let mut k = i;
                            loop {
                                let cand = format!("__extra_col_{k}");
                                if doc.symbols.lookup(&cand).is_none() {
                                    break Cow::Owned(cand);
                                }
                                k += 1;
                            }
                        });
                    (name, c)
                })
                .collect()
        }
        (None, None) => batch
            .columns
            .iter()
            .enumerate()
            .map(|(i, c)| (Cow::Owned(format!("c{i}")), c))
            .collect(),
    };
    if let Some((osid, oi)) = eff_obj {
        let obj = &doc.obj_specs[oi as usize];
        if obj.pattern_props.is_empty()
            && obj.dep_schemas.is_empty()
            && obj.unevaluated_props.is_none()
            && obj.property_names.is_none()
        {
            ctx.fast_obj(osid, obj, &cols, sc);
            return ctx.diag.finish(ExecTier::Tier2TapeVec, ctx.stats);
        }
    }
    let mut buf = Vec::new();
    ctx.for_rows(|s, row| {
        buf.clear();
        if cols.len() == 1 && eff_obj.is_none() && names.is_none() {
            BatchCtx::row_json(cols[0].1, row, &mut buf);
        } else {
            buf.push(b'{');
            for (cn, col) in cols.iter().filter(|(_, c)| !c.is_absent(row)) {
                if buf.len() > 1 {
                    buf.push(b',');
                }
                write_json_escaped_str(cn.as_bytes(), false, &mut buf);
                buf.push(b':');
                BatchCtx::row_json(col, row, &mut buf);
            }
            buf.push(b'}');
        }
        s.eval_row(&buf, row, sc);
    });
    ctx.diag
        .finish(doc.max_tier().max(ExecTier::Tier2TapeVec), ctx.stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "__columnar")]
    use crate::ops::schema::load_ddl_schema;
    use crate::ops::schema::{EmptyResolver, MapResolver, SchemaLoadOptions, load_json_schema};

    #[test]
    fn tier1_streaming_validates_skips_and_fails_fast() {
        let doc = load_json_schema(
            br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","required":["id","name"],"properties":{"id":{"type":"integer","minimum":1,"maximum":1000},"name":{"type":"string","minLength":2,"maxLength":10,"pattern":"^[a-z]+$"},"meta":{"type":"object"}}}"##,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        ).unwrap();
        let mut s = ValidateScratch::new();
        let rep = validate_json_bytes(
            &doc,
            br#"{"id":42,"name":"alice","meta":{"deep":[1,2,3]},"extra":{"a":1}}"#,
            &ValidateOptions::default(),
            &mut s,
        );
        assert!(
            rep.valid
                && rep.max_tier_used == ExecTier::Tier1Stream
                && rep.result.findings.is_empty()
                && rep.stats.skipped_subtrees >= 2
        );
        let rep_all = validate_json_bytes(
            &doc,
            br#"{"id":0,"name":"A"}"#,
            &ValidateOptions::default(),
            &mut s,
        );
        assert!(!rep_all.valid && rep_all.result.error_count >= 3);
        let rep_ff = validate_json_bytes(
            &doc,
            br#"{"id":0,"name":"A"}"#,
            &ValidateOptions::fail_fast(),
            &mut s,
        );
        assert!(!rep_ff.valid && rep_ff.result.error_count == 1 && rep_ff.truncated);
    }

    #[test]
    fn draft04_lex_int_vs_draft07_math_int_and_decimal128_multiple_of() {
        let d04 = load_json_schema(
            br#"{"$schema":"http://json-schema.org/draft-04/schema#","type":"integer"}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let d07 = load_json_schema(
            br#"{"$schema":"http://json-schema.org/draft-07/schema#","type":"integer"}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let mut s = ValidateScratch::new();
        assert!(validate_json_bytes(&d04, b"1", &ValidateOptions::default(), &mut s).valid);
        assert!(!validate_json_bytes(&d04, b"1.0", &ValidateOptions::default(), &mut s).valid);
        assert!(validate_json_bytes(&d07, b"1.0", &ValidateOptions::default(), &mut s).valid);
        assert!(!validate_json_bytes(&d07, b"1.5", &ValidateOptions::default(), &mut s).valid);
        let mult = load_json_schema(
            br#"{"type":"number","multipleOf":0.1}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        assert!(validate_json_bytes(&mult, b"0.3", &ValidateOptions::default(), &mut s).valid);
        assert!(!validate_json_bytes(&mult, b"0.35", &ValidateOptions::default(), &mut s).valid);
    }

    #[test]
    fn unicode_char_length_and_formats() {
        let schema = load_json_schema(
            br#"{"type":"string","minLength":2,"maxLength":2}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let mut s = ValidateScratch::new();
        assert!(
            validate_json_bytes(
                &schema,
                "\"🦀🔥\"".as_bytes(),
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
        assert!(
            !validate_json_bytes(
                &schema,
                "\"🦀\"".as_bytes(),
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
        for (fmt, good, bad) in [
            ("date-time", "2026-02-28T23:59:59Z", "2026-02-29T00:00:00Z"),
            ("date", "2024-02-29", "2025-02-29"),
            ("time", "23:59:60Z", "23:58:60Z"),
            ("duration", "P1Y2M3DT4H5M6S", "P"),
            ("email", "alice@example.com", "not-an-email"),
            ("hostname", "sub.example.com", "-bad.example.com"),
            ("ipv4", "192.168.0.1", "256.0.0.1"),
            ("ipv6", "2001:db8::1", "2001:::1"),
            (
                "uuid",
                "550e8400-e29b-41d4-a716-446655440000",
                "550e8400-e29b-41d4-a716-44665544000Z",
            ),
            ("uri", "https://example.com/a%20b", "no-scheme"),
            ("json-pointer", "/a/b~1c/0", "/bad~2esc"),
            ("regex", "^[a-z]+$", "[unclosed"),
        ] {
            let sc = load_json_schema(
                format!(r#"{{"type":"string","format":"{fmt}"}}"#).as_bytes(),
                &SchemaLoadOptions {
                    assert_format: Some(true),
                    ..SchemaLoadOptions::default()
                },
                &EmptyResolver,
            )
            .unwrap();
            assert!(
                validate_json_bytes(
                    &sc,
                    format!("\"{good}\"").as_bytes(),
                    &ValidateOptions::default(),
                    &mut s
                )
                .valid,
                "{fmt}:{good}"
            );
            assert!(
                !validate_json_bytes(
                    &sc,
                    format!("\"{bad}\"").as_bytes(),
                    &ValidateOptions::default(),
                    &mut s
                )
                .valid,
                "{fmt}:{bad}"
            );
        }
    }

    #[test]
    fn tier2_combinators_unique_items_contains_and_dependencies() {
        let doc = load_json_schema(
            br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"kind":{"enum":["a","b"]},"vals":{"type":"array","uniqueItems":true,"contains":{"type":"integer","minimum":10},"minContains":1,"maxContains":2},"x":{"oneOf":[{"type":"integer","multipleOf":2},{"type":"integer","multipleOf":3}]}},"dependentRequired":{"card":["cvv"]},"if":{"properties":{"kind":{"const":"a"}},"required":["kind"]},"then":{"required":["x"]},"else":{"not":{"required":["x"]}}}"##,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        ).unwrap();
        let mut s = ValidateScratch::new();
        assert!(
            validate_json_bytes(
                &doc,
                br#"{"kind":"a","x":4,"vals":[1,10,12]}"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
        assert!(
            !validate_json_bytes(
                &doc,
                br#"{"kind":"a","x":6}"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
        assert!(
            !validate_json_bytes(
                &doc,
                br#"{"kind":"b","vals":[1,1.0,10]}"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
        assert!(
            !validate_json_bytes(
                &doc,
                br#"{"kind":"b","vals":[10,11,12]}"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
        assert!(
            !validate_json_bytes(
                &doc,
                br#"{"kind":"b","card":"4111"}"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
    }

    #[test]
    fn tier3_dynamic_ref_bookending_and_unevaluated_cousin_isolation() {
        let mut resolver = MapResolver::new();
        resolver.insert("https://example.com/tree", br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","$id":"https://example.com/tree","$dynamicAnchor":"node","type":"object","properties":{"data":true,"children":{"type":"array","items":{"$dynamicRef":"#node"}}}}"##.to_vec());
        let doc = load_json_schema(br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","$id":"https://example.com/strict-tree","$dynamicAnchor":"node","$ref":"https://example.com/tree","unevaluatedProperties":false}"##, &SchemaLoadOptions::default(), &resolver).unwrap();
        let mut s = ValidateScratch::new();
        let r1 = validate_json_bytes(
            &doc,
            br#"{"data":1,"children":[{"data":2,"children":[]}]}"#,
            &ValidateOptions::default(),
            &mut s,
        );
        assert!(r1.valid && r1.max_tier_used == ExecTier::Tier3Dynamic);
        assert!(
            !validate_json_bytes(
                &doc,
                br#"{"data":1,"children":[{"data":2,"typo":true}]}"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );

        let cousin = load_json_schema(br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","allOf":[{"properties":{"a":{"type":"integer"}}},{"unevaluatedProperties":false}]}"##, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        assert!(
            !validate_json_bytes(&cousin, br#"{"a":1}"#, &ValidateOptions::default(), &mut s).valid
        );

        let c2020 = load_json_schema(br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","prefixItems":[{"type":"string"}],"contains":{"type":"integer"},"unevaluatedItems":false}"##, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        assert!(
            validate_json_bytes(&c2020, br#"["a",42]"#, &ValidateOptions::default(), &mut s).valid
        );
        assert!(
            !validate_json_bytes(
                &c2020,
                br#"["a",42,true]"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );

        let c2019 = load_json_schema(br##"{"$schema":"https://json-schema.org/draft/2019-09/schema","items":[{"type":"string"}],"contains":{"type":"integer"},"unevaluatedItems":false}"##, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        assert!(
            !validate_json_bytes(&c2019, br#"["a",42]"#, &ValidateOptions::default(), &mut s).valid
        );
    }

    #[test]
    fn tier1_localized_subtree_spooling_and_schema_false_annotation_discard() {
        let schema = load_json_schema(
            br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","required":["id","payload"],"properties":{"id":{"type":"integer"},"payload":{"oneOf":[{"type":"object","required":["a"],"properties":{"a":{"type":"integer"}}},{"type":"object","required":["b"],"properties":{"b":{"type":"string"}}}]}}}"##,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        ).unwrap();
        let mut s = ValidateScratch::new();
        let ok = validate_json_bytes(
            &schema,
            br#"{"id":1,"payload":{"a":7}}"#,
            &ValidateOptions::default(),
            &mut s,
        );
        assert!(ok.valid && ok.stats.spooled_subtrees == 1);
        let bad = validate_json_bytes(
            &schema,
            br#"{"id":1,"payload":{"a":7,"b":"x"}}"#,
            &ValidateOptions::default(),
            &mut s,
        );
        assert!(
            !bad.valid
                && bad.details[0].instance_path == "/payload"
                && bad.details[0].rule_id == "oneOf"
        );

        let discard = load_json_schema(br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","anyOf":[{"properties":{"foo":{"type":"string"}},"required":["missing_req"]},{"properties":{"bar":{"type":"integer"}}}],"unevaluatedProperties":false}"##, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        assert!(
            !validate_json_bytes(
                &discard,
                br#"{"foo":"hi","bar":1}"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
        assert!(
            validate_json_bytes(
                &discard,
                br#"{"bar":1}"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );

        let mut res = MapResolver::new();
        res.insert("https://example.com/inner", br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","$id":"https://example.com/inner","$defs":{"t":{"$anchor":"x","type":"string"}},"$dynamicRef":"#x"}"##.to_vec());
        let outer = load_json_schema(br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","$id":"https://example.com/outer","$defs":{"override":{"$dynamicAnchor":"x","type":"integer"}},"$ref":"https://example.com/inner"}"##, &SchemaLoadOptions::default(), &res).unwrap();
        assert!(validate_json_bytes(&outer, br#""ok""#, &ValidateOptions::default(), &mut s).valid);
        assert!(!validate_json_bytes(&outer, b"123", &ValidateOptions::default(), &mut s).valid);

        let low = ValidateOptions {
            max_steps: 1,
            ..ValidateOptions::default()
        };
        let trunc = validate_json_bytes(&schema, br#"{"id":1,"payload":{"a":7}}"#, &low, &mut s);
        assert!(!trunc.valid && trunc.truncated);
    }

    #[cfg(feature = "fmt-xml")]
    #[test]
    fn xsd10_validates_namespaces_counting_automaton_facets_and_xsi_nil() {
        use crate::ops::schema::load_xsd_schema;
        let xsd = br#"<?xml version="1.0"?><xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" targetNamespace="urn:ord" xmlns:t="urn:ord" elementFormDefault="qualified"><xs:simpleType name="Code"><xs:restriction base="xs:token"><xs:pattern value="[A-Z]{2}-[0-9]{2}"/></xs:restriction></xs:simpleType><xs:element name="order"><xs:complexType><xs:sequence><xs:element name="item" type="t:Code" minOccurs="2" maxOccurs="3"/><xs:element name="note" type="xs:string" minOccurs="0" nillable="true"/></xs:sequence><xs:attribute name="id" type="xs:positiveInteger" use="required"/></xs:complexType></xs:element></xs:schema>"#;
        let doc = load_xsd_schema(xsd, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
        let mut s = ValidateScratch::new();
        assert!(validate_xml_bytes(&doc, br#"<o:order xmlns:o="urn:ord" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" id="7"><o:item> AB-12 </o:item><o:item>CD-34</o:item><o:note xsi:nil="true"/></o:order>"#, &ValidateOptions::default(), &mut s).valid);
        assert!(
            !validate_xml_bytes(
                &doc,
                br#"<order xmlns="urn:ord" id="7"><item>AB-12</item></order>"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
        assert!(
            !validate_xml_bytes(
                &doc,
                br#"<order xmlns="urn:ord" id="0"><item>AB-12</item><item>CD-34</item></order>"#,
                &ValidateOptions::default(),
                &mut s
            )
            .valid
        );
        assert!(!validate_xml_bytes(&doc, br#"<order xmlns="urn:ord" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" id="1"><item>AB-12</item><item>CD-34</item><note xsi:nil="true">nope</note></order>"#, &ValidateOptions::default(), &mut s).valid);
    }

    #[cfg(feature = "__columnar")]
    #[test]
    fn vector_batch_pushdown_matches_tape_with_dict_bounds_and_dep_required() {
        use crate::model::columnar::{
            BufferBackingList, ColumnData, ColumnVector, LogicalType, StringView, ValidityBitmap,
            VectorBatch,
        };
        let doc = load_ddl_schema("CREATE TABLE t (id BIGINT NOT NULL CHECK (id >= 1 AND id <= 100), status VARCHAR(16) NOT NULL CHECK (status IN ('open','closed')))").unwrap();
        let dv = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    StringView::try_new_inline(b"open").unwrap(),
                    StringView::try_new_inline(b"closed").unwrap(),
                    StringView::try_new_inline(b"bad").unwrap(),
                ],
                buffers: BufferBackingList::Empty,
            },
        );
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![1, 50, 10, 200]),
                ),
                ColumnVector::wrap_dictionary(vec![0, 1, 2, 0], &dv),
            ],
            4,
            0,
        );
        let mut s = ValidateScratch::new();
        let rep = validate_batch_named(
            &doc,
            &batch,
            &["id", "status"],
            &ValidateOptions::default(),
            &mut s,
        );
        assert!(!rep.valid && rep.stats.rows_validated == 4 && rep.result.error_count == 2);

        let dep_doc = load_json_schema(
            br#"{"type":"object","dependentRequired":{"card":["cvv"]}}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let mut card = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2, 3]));
        let mut cvv =
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![111, 222, 333]));
        let mut abs = ValidityBitmap::all_null(3);
        abs.set_valid(1);
        cvv.set_validity_and_absent(None, Some(alloc::boxed::Box::new(abs)));
        card.set_absent(2);
        let dep_rep = validate_batch_named(
            &dep_doc,
            &VectorBatch::dense(vec![card, cvv], 3, 0),
            &["card", "cvv"],
            &ValidateOptions::default(),
            &mut s,
        );
        assert!(
            !dep_rep.valid
                && dep_rep.result.error_count == 1
                && dep_rep.details[0].rule_id == "dependentRequired"
                && dep_rep.details[0].instance_path == "/1"
        );
    }

    #[test]
    fn p0_1_p0_2_p0_3_p0_6_p1_1_p1_5_p1_6_regression_suite() {
        let mut s = ValidateScratch::new();
        let def = ValidateOptions::default();

        // P0-1: base64 underflow on "=" / "=="
        assert_eq!(decoded_b64_len(b"="), None);
        assert_eq!(decoded_b64_len(b"=="), None);
        assert_eq!(decoded_b64_len(b"==="), None);
        assert_eq!(decoded_b64_len(b"YQ=="), Some(1));

        // P0-2: Tier 1 rejects 1e100 against Numeric, Const, and Enum (matching Tier 2)
        for sch in [
            r#"{"type":"number","maximum":10}"#,
            r#"{"const":1}"#,
            r#"{"enum":[1,2]}"#,
        ] {
            let doc = load_json_schema(
                sch.as_bytes(),
                &SchemaLoadOptions::default(),
                &EmptyResolver,
            )
            .unwrap();
            let r1 = validate_json_bytes(&doc, b"1e100", &def, &mut s);
            let tape = json::build(b"1e100").unwrap();
            let r2 = validate_tape(&doc, &tape, &def, &mut s);
            assert!(!r1.valid && !r2.valid, "sch={sch}");
        }

        // P0-3: cousin isolation with $ref / anyOf + dual unevaluatedProperties/unevaluatedItems
        let ref_cousin = load_json_schema(
            br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","$defs":{"has_a":{"properties":{"a":true}}},"allOf":[{"$ref":"#/$defs/has_a"},{"unevaluatedProperties":false}]}"##,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        assert!(!validate_json_bytes(&ref_cousin, br#"{"a":1}"#, &def, &mut s).valid);

        let any_cousin = load_json_schema(
            br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","allOf":[{"unevaluatedProperties":false},{"anyOf":[{"properties":{"a":true}}]}]}"##,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        assert!(!validate_json_bytes(&any_cousin, br#"{"a":1}"#, &def, &mut s).valid);

        let dual_uneval = load_json_schema(
            br##"{"$schema":"https://json-schema.org/draft/2020-12/schema","allOf":[{"properties":{"a":true}}],"unevaluatedProperties":false,"unevaluatedItems":false}"##,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        assert!(validate_json_bytes(&dual_uneval, br#"{"a":1}"#, &def, &mut s).valid);
        assert!(!validate_json_bytes(&dual_uneval, br#"{"a":1,"b":2}"#, &def, &mut s).valid);
        assert!(!validate_json_bytes(&dual_uneval, br#"[1]"#, &def, &mut s).valid);

        // P1-1: lazy Tier 1 paths preserve RFC 6901 escaping and array indices
        let p_doc = load_json_schema(
            br#"{"type":"object","properties":{"a~b/c":{"type":"array","items":{"type":"integer"}}}}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let rep = validate_json_bytes(&p_doc, br#"{"a~b/c":[1,"bad"]}"#, &def, &mut s);
        assert!(!rep.valid && rep.details[0].instance_path == "/a~0b~1c/1");

        // P0-6: T1Sink::spool fails closed on out-of-bounds slice and invalid JSON syntax
        let sp_doc = load_json_schema(
            br#"{"oneOf":[{"type":"integer"},{"type":"string"}]}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let shallow = ValidateOptions {
            max_depth: 2,
            ..ValidateOptions::default()
        };
        {
            let mut sink = T1Sink {
                doc: &sp_doc,
                root: sp_doc.root,
                src: b"{bad",
                opts: &def,
                scratch: &mut s,
                diag: Diag::new(&def, "json"),
                frames: Vec::new(),
                stats: ValidationStats::default(),
                tier: ExecTier::Tier1Stream,
                root_pending: false,
            };
            sink.spool(10, 20, sp_doc.root);
            let r_oob = sink.diag.finish(sink.tier, sink.stats);
            assert!(!r_oob.valid && r_oob.truncated);
        }
        {
            let mut sink = T1Sink {
                doc: &sp_doc,
                root: sp_doc.root,
                src: b"{bad",
                opts: &def,
                scratch: &mut s,
                diag: Diag::new(&def, "json"),
                frames: Vec::new(),
                stats: ValidationStats::default(),
                tier: ExecTier::Tier1Stream,
                root_pending: false,
            };
            sink.spool(0, 4, sp_doc.root);
            let r_syn = sink.diag.finish(sink.tier, sink.stats);
            assert!(!r_syn.valid && r_syn.truncated);
        }

        // P1-5: depth cap in tape_eq_lit / tape_eq on deep tape
        let deep_tape = json::build(b"[[[[1]]]]").unwrap();
        let deep_c = load_json_schema(
            br#"{"const":[[[[1]]]]}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let dc_rep = validate_tape(&deep_c, &deep_tape, &shallow, &mut s);
        assert!(!dc_rep.valid && dc_rep.truncated);

        // P1-6: RFC / XSD format edge cases
        assert!(!validate_format(StringFormat::Time, "12:00:00z", true));
        assert!(!validate_format(StringFormat::Time, "12:00:00+14:01", true));
        assert!(validate_format(StringFormat::Time, "12:00:00+14:00", true));
        assert!(!validate_format(StringFormat::Time, "23:59:60Z", true));
        assert!(!validate_format(StringFormat::Date, "0000-01-01", true));
        assert!(validate_format(StringFormat::Date, "10000-01-01", true));
        assert!(!validate_format(StringFormat::Date, "00001-01-01", true));
        assert!(!validate_format(
            StringFormat::Uri,
            "https://a.com#a#b",
            false
        ));
        assert!(!validate_format(
            StringFormat::Uri,
            "https://a.com/[bad]",
            false
        ));
        assert!(validate_format(
            StringFormat::Uri,
            "https://[::1]:8080/ok",
            false
        ));
        assert!(!validate_format(
            StringFormat::Iri,
            "https://a.com/\u{0085}",
            false
        ));
    }

    #[cfg(feature = "fmt-xml")]
    #[test]
    fn p0_5_xsd10_list_facets_int_float_lex_global_any_and_steps() {
        use crate::ops::schema::load_xsd_schema;
        let mut s = ValidateScratch::new();
        let def = ValidateOptions::default();

        // NMTOKENS rejects empty string; list restriction maxLength enforced
        let x_list = load_xsd_schema(
            br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:simpleType><xs:restriction base="xs:NMTOKENS"><xs:maxLength value="2"/></xs:restriction></xs:simpleType></xs:element></xs:schema>"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        assert!(!validate_xml_bytes(&x_list, b"<r></r>", &def, &mut s).valid);
        assert!(validate_xml_bytes(&x_list, b"<r>a b</r>", &def, &mut s).valid);
        assert!(!validate_xml_bytes(&x_list, b"<r>a b c</r>", &def, &mut s).valid);

        // xs:integer rejects "1.0" and "1e2"
        let x_int = load_xsd_schema(
            br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r" type="xs:integer"/></xs:schema>"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        assert!(validate_xml_bytes(&x_int, b"<r>-42</r>", &def, &mut s).valid);
        assert!(!validate_xml_bytes(&x_int, b"<r>1.0</r>", &def, &mut s).valid);
        assert!(!validate_xml_bytes(&x_int, b"<r>1e2</r>", &def, &mut s).valid);

        // xs:double lexical space
        let x_dbl = load_xsd_schema(
            br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r" type="xs:double"/></xs:schema>"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        for ok in ["INF", "-INF", "NaN", "1.5e-2"] {
            assert!(
                validate_xml_bytes(&x_dbl, format!("<r>{ok}</r>").as_bytes(), &def, &mut s).valid,
                "{ok}"
            );
        }
        for bad in ["inf", "infinity", "nan", "+INF", "-NaN"] {
            assert!(
                !validate_xml_bytes(&x_dbl, format!("<r>{bad}</r>").as_bytes(), &def, &mut s).valid,
                "{bad}"
            );
        }

        // xs:any strict resolves ONLY global declarations, never local elements
        let x_any = load_xsd_schema(
            br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:sequence><xs:any processContents="strict"/></xs:sequence></xs:complexType></xs:element><xs:element name="other"><xs:complexType><xs:sequence><xs:element name="localOnly" type="xs:string"/></xs:sequence></xs:complexType></xs:element></xs:schema>"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        assert!(
            !validate_xml_bytes(&x_any, b"<r><localOnly>hi</localOnly></r>", &def, &mut s).valid
        );
        assert!(
            validate_xml_bytes(
                &x_any,
                b"<r><other><localOnly>hi</localOnly></other></r>",
                &def,
                &mut s
            )
            .valid
        );

        // max_steps respected inside xs:list loop
        let low = ValidateOptions {
            max_steps: 4,
            ..ValidateOptions::default()
        };
        let rep = validate_xml_bytes(&x_list, b"<r>a b c d e f</r>", &low, &mut s);
        assert!(!rep.valid && rep.truncated);
    }

    #[cfg(feature = "__columnar")]
    #[test]
    fn p0_4_and_p1_2_columnar_absent_f64_trailing_extra_sel_and_pushdowns() {
        use crate::model::columnar::{
            BufferBackingList, ColumnData, ColumnVector, LogicalType, StringView, ValidityBitmap,
            VectorBatch,
        };
        let mut s = ValidateScratch::new();
        let def = ValidateOptions::default();

        // P0-4a: absent optional cell with placeholder 0 must NOT be rejected by minimum: 10
        let opt_doc = load_json_schema(
            br#"{"type":"object","properties":{"x":{"type":"integer","minimum":10}}}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let mut x = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![15, 0, 20]));
        let mut abs = ValidityBitmap::all_null(3);
        abs.set_valid(1);
        x.set_validity_and_absent(None, Some(alloc::boxed::Box::new(abs)));
        assert!(
            validate_batch_named(
                &opt_doc,
                &VectorBatch::dense(vec![x], 3, 0),
                &["x"],
                &def,
                &mut s
            )
            .valid
        );

        // P0-4b: exact cmp_decimal_vs_f64 rejects 9007199254740992.0 against minimum: 9007199254740993
        let f64_doc = load_json_schema(
            br#"{"type":"object","properties":{"v":{"type":"number","minimum":9007199254740993}}}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let fcol = ColumnVector::new(
            LogicalType::Float64,
            ColumnData::FlatF64(vec![9007199254740992.0, 9007199254740994.0]),
        );
        let frep = validate_batch_named(
            &f64_doc,
            &VectorBatch::dense(vec![fcol], 2, 0),
            &["v"],
            &def,
            &mut s,
        );
        assert!(
            !frep.valid && frep.result.error_count == 1 && frep.details[0].instance_path == "/0/v"
        );

        // P0-4c: trailing validity bitmap words past raw_len do not skip value checks
        let mut tcol = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 5]));
        let mut big_vbm = ValidityBitmap::all_valid(128);
        big_vbm.set_null(70); // bit past raw_len=2
        tcol.set_validity_and_absent(Some(big_vbm), None);
        let trep = validate_batch_named(
            &opt_doc,
            &VectorBatch::dense(vec![tcol], 2, 0),
            &["x"],
            &def,
            &mut s,
        );
        assert!(!trep.valid && trep.result.error_count == 2);

        // P0-4d: extra unnamed columns past obj.props.len() rejected when additionalProperties: false
        let closed = load_json_schema(
            br#"{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":false}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let b_extra = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1])),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![2])),
            ],
            1,
            0,
        );
        assert!(!validate_batch(&closed, &b_extra, &def, &mut s).valid);

        // P1-2: StringView, FlatU64, FlatI128, multipleOf, and batch.sel pushdowns
        let p_doc = load_json_schema(
            br#"{"type":"object","properties":{"u":{"type":"integer","minimum":10,"multipleOf":5},"d":{"type":"number","minimum":1.5},"s":{"type":"string","minLength":3}}}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let mut batch = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::UInt64, ColumnData::FlatU64(vec![10, 12, 15])),
                ColumnVector::new(
                    LogicalType::Decimal {
                        precision: 10,
                        scale: 1,
                    },
                    ColumnData::FlatI128(vec![15, 10, 20]),
                ),
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: vec![
                            StringView::try_new_inline(b"abc").unwrap(),
                            StringView::try_new_inline(b"x").unwrap(),
                            StringView::try_new_inline(b"xyz").unwrap(),
                        ],
                        buffers: BufferBackingList::Empty,
                    },
                ),
            ],
            3,
            0,
        );
        // Select only rows 0 and 2 (both valid; row 1 has violations in all 3 cols!)
        batch.sel = Some(vec![0, 2]);
        assert!(validate_batch_named(&p_doc, &batch, &["u", "d", "s"], &def, &mut s).valid);
        batch.sel = Some(vec![1]);
        let bad_sel = validate_batch_named(&p_doc, &batch, &["u", "d", "s"], &def, &mut s);
        assert!(!bad_sel.valid && bad_sel.result.error_count == 3);

        // P0-4d: large dictionary (> MAX_DICT_PUSH) with null in values & col.validity() == None
        #[cfg(not(miri))]
        {
            let n = MAX_DICT_PUSH + 2;
            let mut dv = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1; n]));
            let mut dv_bm = ValidityBitmap::all_valid(n);
            dv_bm.set_null(n - 1);
            dv.set_validity_and_absent(Some(dv_bm), None);
            let dcol = ColumnVector::wrap_dictionary(vec![0, (n - 1) as u32], &dv);
            let int_doc = load_json_schema(
                br#"{"type":"object","properties":{"k":{"type":"integer"}}}"#,
                &SchemaLoadOptions::default(),
                &EmptyResolver,
            )
            .unwrap();
            let drep = validate_batch_named(
                &int_doc,
                &VectorBatch::dense(vec![dcol], 2, 0),
                &["k"],
                &def,
                &mut s,
            );
            assert!(
                !drep.valid
                    && drep.result.error_count == 1
                    && drep.details[0].instance_path == "/1/k"
            );
        }
    }

    #[test]
    fn p0_4_and_5_scalar_combinator_step_overflow_allof_rollback_and_unique_items_depth() {
        let mut s = ValidateScratch::default();

        // P0 #4a: `not` and `if`/`then`/`else` must never return `valid: true` when `max_steps`
        // overflows while `diag.silent == true`.
        let not_doc = load_json_schema(
            br#"{"type":"object","properties":{"x":{"not":{"type":"string"}}}}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        for limit in [1usize, 2, 3] {
            let opts = ValidateOptions {
                max_steps: limit,
                ..ValidateOptions::default()
            };
            let rep = validate_json_bytes(&not_doc, br#"{"x":"hello"}"#, &opts, &mut s);
            assert!(
                !rep.valid && rep.result.error_count >= 1,
                "not with max_steps={limit} must never return valid:true, got {rep:?}"
            );
        }

        let ite_doc = load_json_schema(
            br#"{"type":"object","properties":{"x":{"if":{"type":"string"},"then":{"minLength":99}}}}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        for limit in [1usize, 2, 3] {
            let opts = ValidateOptions {
                max_steps: limit,
                ..ValidateOptions::default()
            };
            let rep = validate_json_bytes(&ite_doc, br#"{"x":"hello"}"#, &opts, &mut s);
            assert!(
                !rep.valid && rep.result.error_count >= 1,
                "if-then-else with max_steps={limit} must never return valid:true, got {rep:?}"
            );
        }

        // P0 #4b: `allOf` where branch 0 fails and branch 1 falls back to `spool()` via max_depth
        // must NOT duplicate branch 0's error.
        let allof_doc = load_json_schema(
            br##"{
                "$defs": {
                    "r1": {"$ref": "#/$defs/r2"},
                    "r2": {"$ref": "#/$defs/r3"},
                    "r3": {"$ref": "#/$defs/r4"},
                    "r4": {"type": "integer"}
                },
                "type": "object",
                "properties": {
                    "x": {
                        "allOf": [
                            {"type": "integer", "minimum": 10},
                            {"$ref": "#/$defs/r1"}
                        ]
                    }
                }
            }"##,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let allof_opts = ValidateOptions {
            max_depth: 3,
            max_errors: 16,
            ..ValidateOptions::default()
        };
        let allof_rep = validate_json_bytes(&allof_doc, br#"{"x":5}"#, &allof_opts, &mut s);
        let min_errs = allof_rep
            .details
            .iter()
            .filter(|d| d.rule_id == "minimum")
            .count();
        assert!(
            !allof_rep.valid && min_errs == 1,
            "expected exactly 1 minimum error (no duplicate from spool fallback), got {allof_rep:?}"
        );

        // P0 #5: `finish_unique_large_or_container` must record an error and set `truncated = true`
        // when `json::build_with_options(sub, po)` fails (never silently pass `uniqueItems: true`).
        let uq_doc = load_json_schema(
            br#"{"type":"array","uniqueItems":true}"#,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .unwrap();
        let uq_src = br#"[[[1]],[[1]]]"#;
        let uq_opts = ValidateOptions {
            max_depth: 2,
            ..ValidateOptions::default()
        };
        let mut sink = T1Sink {
            doc: &uq_doc,
            root: uq_doc.root,
            src: uq_src,
            opts: &uq_opts,
            scratch: &mut s,
            diag: Diag::new(&uq_opts, "json"),
            frames: Vec::new(),
            stats: ValidationStats::default(),
            tier: ExecTier::Tier2TapeVec,
            root_pending: false,
        };
        sink.finish_unique_large_or_container(
            uq_doc.root,
            UniqueArrState {
                base: 0,
                arr_start: 0,
                has_container: true,
                dup_found: false,
            },
            uq_src.len() - 1,
        );
        let uq_rep = sink.diag.finish(sink.tier, sink.stats);
        assert!(
            !uq_rep.valid && uq_rep.truncated && uq_rep.result.error_count == 1,
            "finish_unique_large_or_container parse error must fail closed, got {uq_rep:?}"
        );
    }
}
