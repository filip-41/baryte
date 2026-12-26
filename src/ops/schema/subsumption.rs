//! 0%-FP Refutational Bounded-DNF Schema Subsumption Engine
//! (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`, `#[cfg(feature = "schema-tools")]`).
//!
//! Decides `L(s1) ⊆ L(s2)` with three-valued verdicts (`Yes`, `No(Counterexample)`, `Unknown`)
//! using bounded DNF expansion (capped at `max_dnf_branches`, default 32 — no ROBDD), Kleene
//! 3-valued union refutation, guarded co-inductive `$ref` cycle assumptions, exact `Decimal128`
//! interval + periodic `multipleOf` lattice, anchored `dense::DFA` product BFS, disjoint
//! key-partition object containment, aligned tuple/list array containment, XSD 1.0
//! `CountingAutomaton` product reachability, and a mandatory dual-sided validator verification
//! gate guaranteeing strictly 0% false positives on `No(Counterexample)`.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use regex_automata::dfa::{Automaton, StartKind, dense};
use regex_automata::nfa::thompson;
use regex_automata::util::primitives::StateID;
use regex_automata::util::{start, syntax};
use regex_automata::{Anchored, MatchKind};

use super::ir::{
    ArraySpec, Constraint, Decimal128, NodeKind, NormalizedPattern, NumSpec, ObjectSpec,
    POW10_U128, RegexCapability, SchemaDoc, SchemaLiteral, SchemaNodeId, SchemaType, StrSpec,
    StringFormat, WhiteSpaceMode, escape_json_pointer_seg,
};
use super::validate::{
    ValidateOptions, ValidateScratch, decode_string_format, escape_json_str,
    normalize_whitespace_cow, regex_matches_str, validate_format, validate_json_node,
};

#[cfg(feature = "fmt-xml")]
use super::ir::{
    CountingAutomaton, GlushkovMatch, XsdAttrUseKind, XsdContentModel, XsdSimpleVariety,
};
#[cfg(feature = "fmt-xml")]
use super::validate::{validate_xml_node, xsd_auto_accepts, xsd_auto_step};

/// Default DNF branch cap before degrading to [`UnknownReason::BranchLimitExceeded`].
pub const DEFAULT_MAX_DNF_BRANCHES: usize = 32;
/// Default recursion depth cap.
pub const DEFAULT_MAX_SUBSUMPTION_DEPTH: usize = 64;
/// Default recursive evaluation fuel cap.
pub const DEFAULT_MAX_FUEL: usize = 50_000;
/// Default memoization table entry cap.
pub const DEFAULT_MAX_MEMO: usize = 32_768;
/// Default DFA product BFS state cap.
pub const DEFAULT_MAX_DFA_PRODUCT_STATES: usize = 65_536;
const MAX_PRODUCT_DFA_BYTES: usize = 512 * 1024;
const MULTIPLE_OF_SCAN_CAP: usize = 10_000;

/// Options controlling bounded-DNF subsumption budgets and resource ceilings.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SubsumptionOptions {
    /// Maximum DNF conjunction branches per side before returning `Unknown(BranchLimitExceeded)` (default `32`).
    pub max_dnf_branches: usize,
    /// Maximum structural recursion depth (default `64`).
    pub max_depth: usize,
    /// Maximum recursive containment check steps (default `50_000`).
    pub max_fuel: usize,
    /// Maximum cached `(lhs, rhs)` memoization entries (default `32_768`).
    pub max_memo: usize,
    /// Maximum reachable product states in DFA / `CountingAutomaton` BFS (default `65_536`).
    pub max_dfa_product_states: usize,
}

impl Default for SubsumptionOptions {
    fn default() -> Self {
        Self {
            max_dnf_branches: DEFAULT_MAX_DNF_BRANCHES,
            max_depth: DEFAULT_MAX_SUBSUMPTION_DEPTH,
            max_fuel: DEFAULT_MAX_FUEL,
            max_memo: DEFAULT_MAX_MEMO,
            max_dfa_product_states: DEFAULT_MAX_DFA_PRODUCT_STATES,
        }
    }
}

/// Verified witness proving `L(s1) ⊄ L(s2)` (accepted by `s1`, rejected by `s2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Counterexample {
    /// Serialized instance witness (RFC 8259 JSON, or XML 1.0 for XSD schemas).
    pub witness_json: String,
    /// RFC 6901 JSON Pointer (or XML element path) where `s2` rejects the witness.
    pub failing_path: String,
    /// Primary constraint rule violated by the witness under `s2`.
    pub violated_rule: String,
}

/// Explicit reason why subsumption degraded to [`SubsumptionVerdict::Unknown`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnknownReason {
    /// DNF expansion exceeded [`SubsumptionOptions::max_dnf_branches`].
    BranchLimitExceeded,
    /// Pattern uses non-regular lookaround or backreferences.
    NonRegularRegex,
    /// Schema contains an opaque cross-column SQL `CHECK (...)` expression.
    OpaqueSqlCheck,
    /// Recursive fuel budget [`SubsumptionOptions::max_fuel`] exhausted.
    FuelExhausted,
    /// Structural recursion depth [`SubsumptionOptions::max_depth`] exceeded.
    DepthExceeded,
    /// Constraint combination is outside the decidable fragment.
    UnsupportedConstraint,
    /// DFA or `CountingAutomaton` product BFS exceeded state or memory budget.
    DfaProductLimitExceeded,
    /// `multipleOf` LCM period exceeded the 10,000-step periodic scan cap.
    MultipleOfPeriodLimitExceeded,
    /// Synthesized witness failed the mandatory dual-sided validator verification gate.
    WitnessVerificationInconclusive,
}

/// Three-valued refutational subsumption verdict for `L(s1) ⊆ L(s2)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubsumptionVerdict {
    /// Proven: every valid instance of `s1` is also a valid instance of `s2`.
    Yes,
    /// Refuted with a VM-verified counterexample accepted by `s1` and rejected by `s2`.
    No(Counterexample),
    /// Inconclusive within bounded decidable fragment / resource caps (0% false positives).
    Unknown(UnknownReason),
}

impl SubsumptionVerdict {
    /// Returns `true` iff the verdict is [`Self::Yes`].
    #[inline]
    #[must_use]
    pub const fn is_yes(&self) -> bool {
        matches!(self, Self::Yes)
    }
    /// Returns `true` iff the verdict is [`Self::No`].
    #[inline]
    #[must_use]
    pub const fn is_no(&self) -> bool {
        matches!(self, Self::No(_))
    }
    /// Returns `true` iff the verdict is [`Self::Unknown`].
    #[inline]
    #[must_use]
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown(_))
    }
}

type V = SubsumptionVerdict;
type U = UnknownReason;

fn ce(w: impl Into<String>, p: impl Into<String>, r: impl Into<String>) -> V {
    V::No(Counterexample {
        witness_json: w.into(),
        failing_path: p.into(),
        violated_rule: r.into(),
    })
}
use super::ir::SchemaNodeId as Id;
type Doc = SchemaDoc;
type Opts = SubsumptionOptions;
type Dfa = dense::DFA<Vec<u32>>;
fn unsup() -> V {
    V::Unknown(U::UnsupportedConstraint)
}
fn opt_ce(w: Option<String>, p: impl Into<String>, r: impl Into<String>) -> V {
    w.map_or_else(unsup, |w| ce(w, p, r))
}

/// Decides whether `s1` is a subschema of `s2` (`L(s1) ⊆ L(s2)`).
///
/// Every [`SubsumptionVerdict::No`] counterexample is verified against both `s1` and `s2` by the
/// validator before returning, guaranteeing 0% false positives.
#[must_use]
pub fn is_subschema(s1: &SchemaDoc, s2: &SchemaDoc, opts: &SubsumptionOptions) -> V {
    if s1.root.is_none() || s2.root.is_none() {
        return V::Yes;
    }
    let mut eng = Engine::new(s1, s2, opts);
    verify_vm_gate(
        s1,
        s1.root,
        s2,
        s2.root,
        eng.check_nodes(s1.root, s2.root, 0),
    )
}

#[cfg(feature = "cst")]
#[must_use]
pub(crate) fn is_subschema_nodes(s1: &Doc, n1: Id, s2: &Doc, n2: Id, opts: &Opts) -> V {
    let mut eng = Engine::new(s1, s2, opts);
    verify_vm_gate(s1, n1, s2, n2, eng.check_nodes(n1, n2, 0))
}
fn verify_vm_gate(s1: &Doc, n1: Id, s2: &Doc, n2: Id, v: V) -> V {
    let V::No(c) = v else { return v };
    let (mut sc, vo) = (ValidateScratch::new(), ValidateOptions::default());
    let run = |doc: &Doc, nid: Id, sc: &mut ValidateScratch| {
        #[cfg(feature = "fmt-xml")]
        if doc.dialect == super::SchemaDialect::Xsd10 {
            return validate_xml_node(doc, nid, c.witness_json.as_bytes(), &vo, sc);
        }
        validate_json_node(doc, nid, c.witness_json.as_bytes(), &vo, sc)
    };
    let r1 = run(s1, n1, &mut sc);
    if !r1.valid || r1.truncated {
        return V::Unknown(U::WitnessVerificationInconclusive);
    }
    let r2 = run(s2, n2, &mut sc);
    let r2_resource_trunc = r2.stats.steps > vo.max_steps
        || r2
            .details
            .iter()
            .any(|d| matches!(d.rule_id, "max-steps" | "max-depth" | "spool"))
        || (r2.truncated && r2.result.error_count < vo.max_errors);
    if !r2.valid && !r2_resource_trunc {
        V::No(c)
    } else {
        V::Unknown(U::WitnessVerificationInconclusive)
    }
}

#[derive(Clone, Debug, Default)]
struct DnfTerm {
    types: SchemaType,
    consts: Vec<SchemaLiteral>,
    enums: Vec<Vec<SchemaLiteral>>,
    nums: Vec<NumSpec>,
    strs: Vec<StrSpec>,
    objs: Vec<u32>,
    arrs: Vec<u32>,
    negated: Vec<Id>,
    opaque: Vec<String>,
    unsup: Option<U>,
}

impl DnfTerm {
    fn top(types: SchemaType) -> Self {
        Self {
            types,
            ..Self::default()
        }
    }
    fn intersect(&self, o: &Self) -> Option<Self> {
        let types = self.types.intersect(o.types);
        if types.is_empty() {
            return None;
        }
        let mut r = self.clone();
        r.types = types;
        r.consts.extend(o.consts.iter().cloned());
        r.enums.extend(o.enums.iter().cloned());
        r.nums.extend(o.nums.iter().cloned());
        r.strs.extend(o.strs.iter().cloned());
        r.objs.extend(&o.objs);
        r.arrs.extend(&o.arrs);
        r.negated.extend(&o.negated);
        r.opaque.extend(o.opaque.iter().cloned());
        r.unsup = r.unsup.or_else(|| o.unsup.clone());
        Some(r)
    }
    fn rhs_block(&self) -> Option<U> {
        self.unsup
            .clone()
            .or_else(|| (!self.opaque.is_empty()).then_some(U::OpaqueSqlCheck))
            .or_else(|| (!self.negated.is_empty()).then_some(U::UnsupportedConstraint))
    }
}

fn single(types: SchemaType, f: impl FnOnce(&mut DnfTerm)) -> Result<Vec<DnfTerm>, U> {
    if types.is_empty() {
        return Ok(Vec::new());
    }
    let mut t = DnfTerm::top(types);
    f(&mut t);
    Ok(vec![t])
}

fn any_false(doc: &SchemaDoc, ids: &[SchemaNodeId]) -> bool {
    ids.iter()
        .any(|&id| doc.node(id).is_some_and(|n| n.kind == NodeKind::False))
}

struct DnfCtx<'a> {
    doc: &'a SchemaDoc,
    cap: usize,
    max_d: usize,
    seen: BTreeSet<SchemaNodeId>,
}

impl DnfCtx<'_> {
    fn pos(&mut self, id: SchemaNodeId, d: usize) -> Result<Vec<DnfTerm>, U> {
        if d > self.max_d {
            return Err(U::DepthExceeded);
        }
        let Some(&node) = self.doc.node(id) else {
            return Ok(Vec::new());
        };
        let (doc, ty, pa) = (self.doc, node.types, node.payload_a);
        match node.kind {
            NodeKind::True | NodeKind::TypeGuard => single(ty, |_| {}),
            NodeKind::False => Ok(vec![]),
            NodeKind::Const => single(ty, |t| {
                t.consts.extend(doc.literals.get(pa as usize).cloned())
            }),
            NodeKind::Enum => match doc.constraint(id) {
                Constraint::Enum(ls) if !ls.is_empty() => single(ty, |t| t.enums.push(ls.to_vec())),
                _ => Ok(vec![]),
            },
            NodeKind::Numeric => single(ty, |t| t.nums.push(doc.num_specs[pa as usize].clone())),
            NodeKind::String => single(ty, |t| {
                let sp = doc.str_specs[pa as usize].clone();
                if sp.regex_id.is_some_and(|r| {
                    doc.regex_specs[r as usize].capability == RegexCapability::NonRegular
                }) {
                    t.unsup = Some(U::NonRegularRegex);
                }
                t.strs.push(sp);
            }),
            NodeKind::Object => single(ty, |t| {
                let sp = &doc.obj_specs[pa as usize];
                if sp.unevaluated_props.is_some() || !sp.dep_schemas.is_empty() {
                    t.unsup = Some(U::UnsupportedConstraint);
                }
                t.objs.push(pa);
            }),
            NodeKind::Array => single(ty, |t| {
                if doc.arr_specs[pa as usize].unevaluated_items.is_some() {
                    t.unsup = Some(U::UnsupportedConstraint);
                }
                t.arrs.push(pa);
            }),
            NodeKind::StaticRef => {
                let tgt = SchemaNodeId(pa);
                if !self.seen.insert(tgt) {
                    return Err(U::UnsupportedConstraint);
                }
                let r = self.pos(tgt, d + 1);
                self.seen.remove(&tgt);
                r
            }
            NodeKind::DynamicRef => Err(U::UnsupportedConstraint),
            NodeKind::OpaqueCheck => single(SchemaType::ANY_JSON, |t| {
                t.opaque.push(String::from(
                    doc.sym(super::ir::SymbolId(pa)).unwrap_or("").trim(),
                ));
            }),
            NodeKind::Binary
            | NodeKind::XsdElement
            | NodeKind::XsdComplex
            | NodeKind::XsdSimple => single(ty, |t| t.unsup = Some(U::UnsupportedConstraint)),
            NodeKind::AllOf => self.fold_and(ty, doc.node_list(node), d + 1, false),
            NodeKind::AnyOf => self.fold_or(doc.node_list(node), d + 1, false),
            NodeKind::OneOf => {
                let (ls, mut out) = (doc.node_list(node), Vec::new());
                for (i, &c) in ls.iter().enumerate() {
                    let mut br = self.pos(c, d + 1)?;
                    for (j, &o) in ls.iter().enumerate() {
                        if i != j && !br.is_empty() {
                            br = dnf_and(&br, &self.neg(o, d + 1)?, self.cap)?;
                        }
                    }
                    dnf_or(&mut out, br, self.cap)?;
                }
                Ok(out)
            }
            NodeKind::Not => self.neg(SchemaNodeId(pa), d + 1),
            NodeKind::IfThenElse => {
                let cs = doc.cond_specs[pa as usize];
                let (cp, cn) = (self.pos(cs.cond, d + 1)?, self.neg(cs.cond, d + 1)?);
                let mut tb = match cs.then_branch {
                    Some(th) => dnf_and(&cp, &self.pos(th, d + 1)?, self.cap)?,
                    None => cp,
                };
                let eb = match cs.else_branch {
                    Some(el) => dnf_and(&cn, &self.pos(el, d + 1)?, self.cap)?,
                    None => cn,
                };
                dnf_or(&mut tb, eb, self.cap)?;
                Ok(tb)
            }
        }
    }
    fn neg(&mut self, id: SchemaNodeId, d: usize) -> Result<Vec<DnfTerm>, U> {
        if d > self.max_d {
            return Err(U::DepthExceeded);
        }
        let Some(&node) = self.doc.node(id) else {
            return single(SchemaType::ANY_JSON, |_| {});
        };
        let (doc, pa) = (self.doc, node.payload_a);
        match node.kind {
            NodeKind::True => Ok(vec![]),
            NodeKind::False => single(SchemaType::ANY_JSON, |_| {}),
            NodeKind::TypeGuard => single(SchemaType::ANY_JSON.without(node.types), |_| {}),
            NodeKind::Not => self.pos(SchemaNodeId(pa), d + 1),
            NodeKind::StaticRef => {
                let tgt = SchemaNodeId(pa);
                if !self.seen.insert(tgt) {
                    return Err(U::UnsupportedConstraint);
                }
                let r = self.neg(tgt, d + 1);
                self.seen.remove(&tgt);
                r
            }
            NodeKind::AnyOf => {
                self.fold_and(SchemaType::ANY_JSON, doc.node_list(node), d + 1, true)
            }
            NodeKind::AllOf => self.fold_or(doc.node_list(node), d + 1, true),
            NodeKind::Numeric => {
                let sp = &doc.num_specs[pa as usize];
                if sp.multiple_of.is_some()
                    || sp.max_total_digits.is_some()
                    || sp.max_fraction_digits.is_some()
                {
                    return single(SchemaType::ANY_JSON, |t| t.negated.push(id));
                }
                let mut out = Vec::new();
                let other = SchemaType::ANY_JSON.without(node.types);
                if !other.is_empty() {
                    out.push(DnfTerm::top(other));
                }
                let nt = node.types.intersect(SchemaType::JSON_NUM);
                if !nt.is_empty() {
                    if let Some(lo) = sp.min {
                        let mut t = DnfTerm::top(nt);
                        t.nums.push(NumSpec {
                            max: Some(lo),
                            max_exclusive: !sp.min_exclusive,
                            ..NumSpec::default()
                        });
                        out.push(t);
                    }
                    if let Some(hi) = sp.max {
                        let mut t = DnfTerm::top(nt);
                        t.nums.push(NumSpec {
                            min: Some(hi),
                            min_exclusive: !sp.max_exclusive,
                            ..NumSpec::default()
                        });
                        out.push(t);
                    }
                }
                (out.len() <= self.cap)
                    .then_some(out)
                    .ok_or(U::BranchLimitExceeded)
            }
            _ => single(SchemaType::ANY_JSON, |t| t.negated.push(id)),
        }
    }
    fn fold_and(
        &mut self,
        ty: SchemaType,
        ls: &[Id],
        d: usize,
        inv: bool,
    ) -> Result<Vec<DnfTerm>, U> {
        let mut acc = vec![DnfTerm::top(ty)];
        for &c in ls {
            let sub = if inv {
                self.neg(c, d)?
            } else {
                self.pos(c, d)?
            };
            acc = dnf_and(&acc, &sub, self.cap)?;
            if acc.is_empty() {
                break;
            }
        }
        Ok(acc)
    }
    fn fold_or(&mut self, ls: &[SchemaNodeId], d: usize, inv: bool) -> Result<Vec<DnfTerm>, U> {
        let mut out = Vec::new();
        for &c in ls {
            let sub = if inv {
                self.neg(c, d)?
            } else {
                self.pos(c, d)?
            };
            dnf_or(&mut out, sub, self.cap)?;
        }
        Ok(out)
    }
}
fn dnf_or(out: &mut Vec<DnfTerm>, more: Vec<DnfTerm>, cap: usize) -> Result<(), U> {
    if out.len().saturating_add(more.len()) > cap {
        return Err(U::BranchLimitExceeded);
    }
    out.extend(more);
    Ok(())
}
fn dnf_and(a: &[DnfTerm], b: &[DnfTerm], cap: usize) -> Result<Vec<DnfTerm>, U> {
    let mut out = Vec::new();
    for ta in a {
        for tb in b {
            if let Some(inter) = ta.intersect(tb) {
                out.push(inter);
                if out.len() > cap {
                    return Err(U::BranchLimitExceeded);
                }
            }
        }
    }
    Ok(out)
}

// Core Subsumption Engine

struct Engine<'a> {
    s1: &'a SchemaDoc,
    s2: &'a SchemaDoc,
    opts: &'a SubsumptionOptions,
    assumptions: BTreeSet<(SchemaNodeId, SchemaNodeId)>,
    memo: BTreeMap<(SchemaNodeId, SchemaNodeId), V>,
    fuel: usize,
}

impl<'a> Engine<'a> {
    fn new(s1: &'a SchemaDoc, s2: &'a SchemaDoc, opts: &'a SubsumptionOptions) -> Self {
        Self {
            s1,
            s2,
            opts,
            assumptions: BTreeSet::new(),
            memo: BTreeMap::new(),
            fuel: opts.max_fuel,
        }
    }
    fn expand(&self, doc: &Doc, id: Id) -> Result<Vec<DnfTerm>, U> {
        DnfCtx {
            doc,
            cap: self.opts.max_dnf_branches,
            max_d: self.opts.max_depth,
            seen: BTreeSet::new(),
        }
        .pos(id, 0)
    }
    fn check_nodes(&mut self, n1: Id, n2: Id, depth: usize) -> V {
        if self.fuel == 0 {
            return V::Unknown(U::FuelExhausted);
        }
        self.fuel -= 1;
        if depth > self.opts.max_depth {
            return V::Unknown(U::DepthExceeded);
        }
        let (n1, n2) = (self.s1.deref_static(n1), self.s2.deref_static(n2));
        if self.s2.node(n2).is_some_and(|n| n.kind == NodeKind::True)
            || self.s1.node(n1).is_some_and(|n| n.kind == NodeKind::False)
            || (core::ptr::eq(self.s1, self.s2) && n1 == n2)
            || self.assumptions.contains(&(n1, n2))
        {
            return V::Yes;
        }
        if let Some(cached) = self.memo.get(&(n1, n2)) {
            return cached.clone();
        }
        #[cfg(feature = "fmt-xml")]
        if let (Some(a), Some(b)) = (self.s1.node(n1), self.s2.node(n2))
            && matches!(
                (a.kind, b.kind),
                (NodeKind::XsdElement, NodeKind::XsdElement)
                    | (NodeKind::XsdComplex, NodeKind::XsdComplex)
                    | (NodeKind::XsdSimple, NodeKind::XsdSimple)
            )
        {
            self.assumptions.insert((n1, n2));
            let res = self.check_xsd_nodes(n1, n2, depth);
            self.assumptions.remove(&(n1, n2));
            if self.assumptions.is_empty() && self.memo.len() < self.opts.max_memo {
                self.memo.insert((n1, n2), res.clone());
            }
            return res;
        }
        let dnf1 = match self.expand(self.s1, n1) {
            Ok(d) => d,
            Err(r) => return V::Unknown(r),
        };
        if dnf1.is_empty() {
            return V::Yes;
        }
        let dnf2 = match self.expand(self.s2, n2) {
            Ok(d) => d,
            Err(r) => return V::Unknown(r),
        };
        self.assumptions.insert((n1, n2));
        let mut res = V::Yes;
        for lhs in &dnf1 {
            match self.check_term(lhs, &dnf2, depth) {
                V::Yes => {}
                v @ V::No(_) => {
                    res = v;
                    break;
                }
                v @ V::Unknown(_) if res.is_yes() => res = v,
                _ => {}
            }
        }
        self.assumptions.remove(&(n1, n2));
        if self.assumptions.is_empty() && self.memo.len() < self.opts.max_memo {
            self.memo.insert((n1, n2), res.clone());
        }
        res
    }
    fn check_term(&mut self, lhs: &DnfTerm, rhs: &[DnfTerm], depth: usize) -> V {
        if lhs.types.is_empty() || self.is_uninhabited(lhs) {
            return V::Yes;
        }
        if let Some(ref r) = lhs.unsup {
            return V::Unknown(r.clone());
        }
        if !lhs.negated.is_empty() {
            return unsup();
        }
        if rhs.is_empty() {
            return if !lhs.opaque.is_empty() {
                V::Unknown(U::OpaqueSqlCheck)
            } else {
                opt_ce(self.synth_term(lhs, depth), "", "false")
            };
        }
        if rhs
            .iter()
            .all(|rt| rt.opaque.iter().any(|s| !lhs.opaque.contains(s)))
        {
            return V::Unknown(U::OpaqueSqlCheck);
        }
        if let Some(lits) = extract_finite_literals(lhs) {
            if !lhs.opaque.is_empty() {
                return V::Unknown(U::OpaqueSqlCheck);
            }
            let mut worst = V::Yes;
            for lit in lits {
                let bits: Vec<(SchemaType, String)> = match &lit {
                    SchemaLiteral::Number(d) if d.is_integer() => {
                        let mut bs = Vec::new();
                        if lhs.types.contains(SchemaType::LEX_INT) {
                            bs.push((SchemaType::LEX_INT, fmt_num(*d, SchemaType::LEX_INT)));
                        }
                        if lhs.types.contains(SchemaType::MATH_INT) {
                            bs.push((SchemaType::MATH_INT, fmt_num(*d, SchemaType::MATH_INT)));
                        }
                        bs
                    }
                    _ => vec![(lit_bit(&lit), fmt_lit(&lit))],
                };
                for (bit, wit) in bits {
                    match self.term_accepts_lit_bit(self.s1, lhs, &lit, bit) {
                        Some(false) => continue,
                        None => {
                            if worst.is_yes() {
                                worst = unsup();
                            }
                            continue;
                        }
                        Some(true) => {}
                    }
                    let (mut cov, mut unk) = (false, None);
                    for rt in rhs {
                        match self.term_accepts_lit_bit(self.s2, rt, &lit, bit) {
                            Some(true) => {
                                cov = true;
                                break;
                            }
                            Some(false) => {}
                            None => unk = Some(U::UnsupportedConstraint),
                        }
                    }
                    if !cov {
                        return unk.map_or_else(|| ce(wit, "", "enum"), V::Unknown);
                    }
                }
            }
            return worst;
        }
        let mut worst = V::Yes;
        for bit in [
            SchemaType::NULL,
            SchemaType::BOOL,
            SchemaType::LEX_INT,
            SchemaType::MATH_INT,
            SchemaType::NUMBER,
            SchemaType::STRING,
            SchemaType::ARRAY,
            SchemaType::OBJECT,
        ] {
            if !lhs.types.intersects(bit) {
                continue;
            }
            let mr: Vec<&DnfTerm> = rhs.iter().filter(|rt| rt.types.intersects(bit)).collect();
            let v = match bit {
                SchemaType::NULL => self.check_null_or_bool(&mr, &[SchemaLiteral::Null]),
                SchemaType::BOOL => self.check_null_or_bool(
                    &mr,
                    &[SchemaLiteral::Bool(false), SchemaLiteral::Bool(true)],
                ),
                SchemaType::LEX_INT | SchemaType::MATH_INT | SchemaType::NUMBER => {
                    self.check_num(lhs, bit, &mr)
                }
                SchemaType::STRING => self.check_str(lhs, &mr),
                SchemaType::ARRAY => self.check_arr(lhs, &mr, depth),
                SchemaType::OBJECT => self.check_obj(lhs, &mr, depth),
                _ => unsup(),
            };
            match v {
                V::Yes => {}
                V::No(c) => {
                    return if !lhs.opaque.is_empty() {
                        V::Unknown(U::OpaqueSqlCheck)
                    } else {
                        V::No(c)
                    };
                }
                v @ V::Unknown(_) if worst.is_yes() => worst = v,
                _ => {}
            }
        }
        worst
    }
    fn check_null_or_bool(&self, rhs: &[&DnfTerm], lits: &[SchemaLiteral]) -> V {
        for lit in lits {
            let (mut cov, mut unk) = (false, None);
            for rt in rhs {
                if let Some(r) = rt.rhs_block() {
                    unk = Some(r);
                } else if rt.consts.iter().all(|c| c == lit)
                    && rt.enums.iter().all(|e| e.contains(lit))
                {
                    cov = true;
                    break;
                }
            }
            if !cov {
                return unk.map_or_else(|| ce(fmt_lit(lit), "", "type"), V::Unknown);
            }
        }
        V::Yes
    }
    fn check_num(&self, lhs: &DnfTerm, bit: SchemaType, rhs: &[&DnfTerm]) -> V {
        let int_only = bit != SchemaType::NUMBER;
        let Some(ld) = NumDomain::from_specs(&lhs.nums, int_only) else {
            return V::Unknown(U::MultipleOfPeriodLimitExceeded);
        };
        match ld.is_empty() {
            Some(true) => return V::Yes,
            Some(false) => {}
            None => return V::Unknown(U::MultipleOfPeriodLimitExceeded),
        }
        let mut rds = Vec::new();
        for rt in rhs {
            if let Some(r) = rt.rhs_block() {
                return V::Unknown(r);
            }
            let Some(rd) = NumDomain::from_specs(&rt.nums, int_only) else {
                return V::Unknown(U::MultipleOfPeriodLimitExceeded);
            };
            let fin = extract_finite_literals(rt).map(|ls| {
                ls.into_iter()
                    .filter_map(|l| match l {
                        SchemaLiteral::Number(d) => Some(d),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            });
            rds.push((rd, fin));
        }
        if rds.iter().any(|(rd, f)| f.is_none() && ld.is_subset_of(rd)) {
            return V::Yes;
        }
        if rds.iter().all(|(rd, f)| {
            f.is_none()
                && rd.multiple_of.is_none()
                && rd.max_total_digits.is_none()
                && rd.max_fraction_digits.is_none()
        }) {
            let mut uncov = vec![(ld.lo, ld.lo_excl, ld.hi, ld.hi_excl)];
            for (rd, _) in &rds {
                let mut next = Vec::new();
                for seg in uncov {
                    subtract_interval(seg, (rd.lo, rd.lo_excl, rd.hi, rd.hi_excl), &mut next);
                }
                uncov = next;
                if uncov.is_empty() {
                    return V::Yes;
                }
            }
            let mut unresolved = false;
            for (lo, lo_excl, hi, hi_excl) in uncov {
                let sub = NumDomain {
                    lo,
                    lo_excl,
                    hi,
                    hi_excl,
                    ..ld
                };
                if sub.is_empty() == Some(true) {
                    continue;
                }
                if let Some(w) = sub.pick_witness(bit) {
                    return ce(fmt_num(w, bit), "", "minimum/maximum");
                }
                unresolved = true;
            }
            return if unresolved { unsup() } else { V::Yes };
        }
        match find_uncovered_num(&ld, &rds, bit) {
            Ok(None) => V::Yes,
            Ok(Some(v)) => ce(fmt_num(v, bit), "", "multipleOf"),
            Err(r) => V::Unknown(r),
        }
    }
    fn check_str(&self, lhs: &DnfTerm, rhs: &[&DnfTerm]) -> V {
        let ls = match MergedStr::from_specs(self.s1, &lhs.strs) {
            Ok(m) => m,
            Err(r) => return V::Unknown(r),
        };
        if ls.is_trivially_empty() {
            return V::Yes;
        }
        let mut rms = Vec::new();
        for rt in rhs {
            if let Some(r) = rt.rhs_block() {
                return V::Unknown(r);
            }
            let mut m = match MergedStr::from_specs(self.s2, &rt.strs) {
                Ok(m) => m,
                Err(r) => return V::Unknown(r),
            };
            if let Some(lits) = extract_finite_literals(rt) {
                let ss: Vec<String> = lits
                    .into_iter()
                    .filter_map(|l| match l {
                        SchemaLiteral::String(s) => Some(escape_regex_lit(&s)),
                        _ => None,
                    })
                    .collect();
                m.extra.push(if ss.is_empty() {
                    String::from(r"\A[^\s\S]\z")
                } else {
                    format!(r"\A(?:{})\z", ss.join("|"))
                });
            }
            rms.push(m);
        }
        if rms.is_empty() {
            return match ls.synth(self.opts.max_dfa_product_states) {
                Ok(Some(s)) => ce(fmt_str(&s), "", "type"),
                Ok(None) => V::Yes,
                Err(r) => V::Unknown(r),
            };
        }
        if rms.iter().any(|rm| {
            ls.min_len >= rm.min_len
                && rm
                    .max_len
                    .is_none_or(|rh| ls.max_len.is_some_and(|lh| lh <= rh))
                && rm.patterns.is_empty()
                && rm.extra.is_empty()
                && rm.formats.iter().all(|f| ls.formats.contains(f))
        }) {
            return V::Yes;
        }
        // Pure length-interval fast path (no regexes, literals, or unchecked formats):
        // decides `[ls.min_len, ls.max_len] ⊆ ⋃ [rm.min_len, rm.max_len]` in O(R log R) without
        // compiling huge Unicode `^.{m,n}$` DFAs.
        if ls.patterns.is_empty()
            && ls.extra.is_empty()
            && ls.formats.is_empty()
            && rms
                .iter()
                .all(|rm| rm.patterns.is_empty() && rm.extra.is_empty() && rm.formats.is_empty())
        {
            let mut ivs: Vec<(u64, u64)> = rms
                .iter()
                .filter(|rm| rm.max_len.is_none_or(|mx| rm.min_len <= mx))
                .map(|rm| {
                    (
                        u64::from(rm.min_len),
                        rm.max_len.map_or(u64::MAX, u64::from),
                    )
                })
                .collect();
            ivs.sort_unstable();
            let hi = ls.max_len.map_or(u64::MAX, u64::from);
            let mut cur = u64::from(ls.min_len);
            for (lo, rhi) in ivs {
                if lo > cur {
                    break;
                }
                if rhi >= cur {
                    if rhi >= hi {
                        return V::Yes;
                    }
                    cur = rhi + 1;
                }
            }
            if cur <= hi {
                return if cur <= 65_536 {
                    ce(fmt_str(&"a".repeat(cur as usize)), "", "length")
                } else {
                    unsup()
                };
            }
            return V::Yes;
        }
        if rms.iter().all(|rm| !rm.formats.is_empty())
            && ls.formats.is_empty()
            && let Ok(Some(w)) = ls.synth(self.opts.max_dfa_product_states)
            && rms
                .iter()
                .all(|rm| !rm.formats.iter().all(|&f| validate_format(f, &w, false)))
        {
            return ce(fmt_str(&w), "", "format");
        }
        if rms
            .iter()
            .all(|rm| rm.formats.iter().all(|f| ls.formats.contains(f)))
        {
            return check_str_dfa_product(&ls, &rms, self.opts);
        }
        unsup()
    }
    fn check_union_rhs(
        &mut self,
        rhs: &[&DnfTerm],
        mut f: impl FnMut(&mut Self, &DnfTerm) -> V,
    ) -> V {
        let (mut first_ce, mut unk) = (None, None);
        for rt in rhs {
            if let Some(r) = rt.rhs_block() {
                unk.get_or_insert(r);
                continue;
            }
            if !rt.consts.is_empty() || !rt.enums.is_empty() {
                unk.get_or_insert(U::UnsupportedConstraint);
                continue;
            }
            match f(self, rt) {
                V::Yes => return V::Yes,
                V::No(c) => {
                    first_ce.get_or_insert(c);
                }
                V::Unknown(r) => {
                    unk.get_or_insert(r);
                }
            }
        }
        first_ce.map_or_else(
            || V::Unknown(unk.unwrap_or(U::UnsupportedConstraint)),
            V::No,
        )
    }
    fn check_obj(&mut self, lhs: &DnfTerm, rhs: &[&DnfTerm], depth: usize) -> V {
        let Some(o1) = merge_objects(self.s1, &lhs.objs) else {
            return unsup();
        };
        if rhs.is_empty() {
            return opt_ce(
                self.synth_obj(&o1, &[], None, o1.min_props, depth),
                "",
                "type",
            );
        }
        self.check_union_rhs(rhs, |s, rt| match merge_objects(s.s2, &rt.objs) {
            Some(o2) => s.check_obj_pair(&o1, &o2, depth),
            None => unsup(),
        })
    }
    fn check_obj_pair(&mut self, o1: &MergedObj, o2: &MergedObj, depth: usize) -> V {
        if !o1.pattern_props.is_empty()
            || !o2.pattern_props.is_empty()
            || o1.property_names.is_some()
            || o2.property_names.is_some()
        {
            return unsup();
        }
        for req2 in &o2.required {
            if !o1.required.contains(req2) {
                let w = self.synth_obj(o1, &[], Some(req2), o1.min_props, depth);
                return opt_ce(w, "", format!("required:{req2}"));
            }
        }
        for (trig, reqs2) in &o2.dep_required {
            if !o1.key_allowed(self.s1, trig) {
                continue;
            }
            let reqs1 = o1.dep_required.get(trig);
            for r in reqs2 {
                if !o1.required.contains(r) && !reqs1.is_some_and(|s| s.contains(r)) {
                    let Some(tv) = self.synth_conj(self.s1, &o1.key_schema(trig), depth + 1) else {
                        return unsup();
                    };
                    let w = self.synth_obj(o1, &[(trig, &tv)], Some(r), o1.min_props, depth);
                    return opt_ce(w, "", format!("dependentRequired:{trig}->{r}"));
                }
            }
        }
        if o1.min_props.max(o1.required.len() as u32) < o2.min_props {
            let w = self.synth_obj(o1, &[], None, o1.min_props, depth);
            return opt_ce(w, "", "minProperties");
        }
        let closed1 = o1.additional_is_false(self.s1);
        let max1 = if closed1 {
            let k = o1
                .props
                .values()
                .filter(|ids| !any_false(self.s1, ids))
                .count() as u32;
            Some(o1.max_props.map_or(k, |m| m.min(k)))
        } else {
            o1.max_props
        };
        if let Some(m2) = o2.max_props
            && max1.is_none_or(|m1| m1 > m2)
        {
            let w = self.synth_obj(o1, &[], None, (m2 + 1).max(o1.min_props), depth);
            return opt_ce(w, "", "maxProperties");
        }
        let mut worst = V::Yes;
        for key in o1
            .props
            .keys()
            .chain(o2.props.keys())
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
        {
            let (s1n, s2n) = (o1.key_schema(key), o2.key_schema(key));
            if s2n.is_empty() || any_false(self.s1, &s1n) {
                continue;
            }
            match self.check_conj(&s1n, &s2n, depth + 1) {
                V::Yes => {}
                V::No(c) => {
                    return opt_ce(
                        self.synth_obj(o1, &[(key, &c.witness_json)], None, o1.min_props, depth),
                        format!("/{}{}", escape_json_pointer_seg(key), c.failing_path),
                        c.violated_rule,
                    );
                }
                v @ V::Unknown(_) if worst.is_yes() => worst = v,
                _ => {}
            }
        }
        if !closed1 && !o2.additional.is_empty() {
            match self.check_conj(&o1.additional, &o2.additional, depth + 1) {
                V::Yes => {}
                V::No(c) => {
                    let extra = (0usize..)
                        .map(|i| format!("__extra_{i}"))
                        .find(|k| !o1.props.contains_key(k) && !o2.props.contains_key(k))
                        .unwrap();
                    return opt_ce(
                        self.synth_obj(o1, &[(&extra, &c.witness_json)], None, o1.min_props, depth),
                        format!("/{extra}{}", c.failing_path),
                        c.violated_rule,
                    );
                }
                v @ V::Unknown(_) if worst.is_yes() => worst = v,
                _ => {}
            }
        }
        worst
    }
    fn check_arr(&mut self, lhs: &DnfTerm, rhs: &[&DnfTerm], depth: usize) -> V {
        let Some(a1) = merge_arrays(self.s1, &lhs.arrs) else {
            return unsup();
        };
        if rhs.is_empty() {
            return opt_ce(self.synth_arr(&a1, a1.min_items, None, depth), "", "type");
        }
        self.check_union_rhs(rhs, |s, rt| match merge_arrays(s.s2, &rt.arrs) {
            Some(a2) => s.check_arr_pair(&a1, &a2, depth),
            None => unsup(),
        })
    }
    fn check_arr_pair(&mut self, a1: &MergedArr, a2: &MergedArr, depth: usize) -> V {
        if a1.contains.is_some() || a2.contains.is_some() {
            return unsup();
        }
        if a1.min_items < a2.min_items {
            return opt_ce(
                self.synth_arr(a1, a1.min_items, None, depth),
                "",
                "minItems",
            );
        }
        if let Some(m2) = a2.max_items
            && a1.max_items.is_none_or(|m1| m1 > m2)
        {
            let w = self.synth_arr(a1, (m2 + 1).max(a1.min_items), None, depth);
            return opt_ce(w, "", "maxItems");
        }
        let (plen, mut worst) = (a1.prefix.len().max(a2.prefix.len()), V::Yes);
        for idx in 0..=plen {
            let is_tail = idx == plen;
            if a1.max_items.is_some_and(|m| idx >= m as usize) {
                break;
            }
            let (e1, e2) = if is_tail {
                (a1.tail.clone(), a2.tail.clone())
            } else {
                (a1.elem(idx), a2.elem(idx))
            };
            if any_false(self.s1, &e1) {
                break;
            }
            if e2.is_empty() {
                continue;
            }
            match self.check_conj(&e1, &e2, depth + 1) {
                V::Yes => {}
                V::No(c) => {
                    let w = self.synth_arr(
                        a1,
                        (idx as u32 + 1).max(a1.min_items),
                        Some((idx, &c.witness_json)),
                        depth,
                    );
                    return opt_ce(w, format!("/{idx}{}", c.failing_path), c.violated_rule);
                }
                v @ V::Unknown(_) if worst.is_yes() => worst = v,
                _ => {}
            }
        }
        if a2.unique_items
            && !a1.unique_items
            && a1.max_items.is_none_or(|m| m >= 2)
            && !any_false(self.s1, &a1.elem(0))
            && !any_false(self.s1, &a1.elem(1))
        {
            let mut both = a1.elem(0);
            let e1 = a1.elem(1);
            if both != e1 {
                both.extend(e1);
            }
            let synth_dup = self.synth_conj(self.s1, &both, depth + 1).and_then(|wi| {
                let mut items = vec![wi.clone(), wi];
                while items.len() < a1.min_items as usize {
                    items.push(self.synth_conj(self.s1, &a1.elem(items.len()), depth + 1)?);
                }
                Some(format!("[{}]", items.join(",")))
            });
            return opt_ce(synth_dup, "", "uniqueItems");
        }
        worst
    }
    fn check_conj(&mut self, l_ids: &[Id], r_ids: &[Id], depth: usize) -> V {
        if r_ids.is_empty() {
            return V::Yes;
        }
        if l_ids.len() == 1 && r_ids.len() == 1 {
            return self.check_nodes(l_ids[0], r_ids[0], depth);
        }
        let mut ld = vec![DnfTerm::top(SchemaType::ANY_JSON)];
        for &l in l_ids {
            let d = match self.expand(self.s1, l) {
                Ok(d) => d,
                Err(r) => return V::Unknown(r),
            };
            ld = match dnf_and(&ld, &d, self.opts.max_dnf_branches) {
                Ok(x) => x,
                Err(r) => return V::Unknown(r),
            };
        }
        let mut worst = V::Yes;
        for &r in r_ids {
            let rd = match self.expand(self.s2, r) {
                Ok(d) => d,
                Err(r) => return V::Unknown(r),
            };
            for lt in &ld {
                match self.check_term(lt, &rd, depth) {
                    V::Yes => {}
                    v @ V::No(_) => return v,
                    v @ V::Unknown(_) if worst.is_yes() => worst = v,
                    _ => {}
                }
            }
        }
        worst
    }

    #[cfg(feature = "fmt-xml")]
    fn check_xsd_nodes(&mut self, n1: SchemaNodeId, n2: SchemaNodeId, depth: usize) -> V {
        let (Some(&a), Some(&b)) = (self.s1.node(n1), self.s2.node(n2)) else {
            return unsup();
        };
        match (a.kind, b.kind) {
            (NodeKind::XsdElement, NodeKind::XsdElement) => {
                let (e1, e2) = (
                    &self.s1.xsd_elems[a.payload_a as usize],
                    &self.s2.xsd_elems[b.payload_a as usize],
                );
                if e1.abstract_elem {
                    return V::Yes;
                }
                if e2.abstract_elem {
                    return unsup();
                }
                let (q1, q2) = (
                    self.s1.qname(e1.qname).unwrap_or(("", "")),
                    self.s2.qname(e2.qname).unwrap_or(("", "")),
                );
                let ns_a = if q1.0.is_empty() {
                    String::new()
                } else {
                    format!(" xmlns=\"{}\"", q1.0)
                };
                if q1 != q2 {
                    return ce(
                        format!("<{}{ns_a}/>", q1.1),
                        format!("/{}", q1.1),
                        "xsd-qname",
                    );
                }
                if e1.nillable && !e2.nillable {
                    return ce(
                        format!(
                            "<{}{ns_a} xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xsi:nil=\"true\"/>",
                            q1.1
                        ),
                        format!("/{}", q1.1),
                        "xsd-nillable",
                    );
                }
                if e2.fixed_val.is_some()
                    && e1.fixed_val.and_then(|f| self.s1.sym(f))
                        != e2.fixed_val.and_then(|f| self.s2.sym(f))
                {
                    return unsup();
                }
                self.check_nodes(e1.default_type, e2.default_type, depth + 1)
            }
            (NodeKind::XsdComplex, NodeKind::XsdComplex) => {
                let (c1, c2) = (
                    &self.s1.xsd_complex[a.payload_a as usize],
                    &self.s2.xsd_complex[b.payload_a as usize],
                );
                if c1.attr_wildcard.is_some() || c2.attr_wildcard.is_some() {
                    return unsup();
                }
                for a2 in &c2.attrs {
                    let q2 = self.s2.qname(a2.qname);
                    match a2.use_kind {
                        XsdAttrUseKind::Required => {
                            if !c1.attrs.iter().any(|a1| {
                                a1.use_kind == XsdAttrUseKind::Required
                                    && self.s1.qname(a1.qname) == q2
                            }) {
                                return unsup();
                            }
                        }
                        XsdAttrUseKind::Prohibited => {
                            if c1.attrs.iter().any(|a1| {
                                a1.use_kind != XsdAttrUseKind::Prohibited
                                    && self.s1.qname(a1.qname) == q2
                            }) {
                                return unsup();
                            }
                        }
                        XsdAttrUseKind::Optional => {}
                    }
                }
                let attr_pairs: Vec<(Id, Id)> = {
                    let mut pairs = Vec::new();
                    for a1 in &c1.attrs {
                        if a1.use_kind == XsdAttrUseKind::Prohibited {
                            continue;
                        }
                        let q1 = self.s1.qname(a1.qname);
                        let Some(a2) = c2.attrs.iter().find(|a2| {
                            a2.use_kind != XsdAttrUseKind::Prohibited
                                && self.s2.qname(a2.qname) == q1
                        }) else {
                            return unsup();
                        };
                        if a2.fixed_val.is_some()
                            && a1.fixed_val.and_then(|f| self.s1.sym(f))
                                != a2.fixed_val.and_then(|f| self.s2.sym(f))
                        {
                            return unsup();
                        }
                        pairs.push((a1.ty, a2.ty));
                    }
                    pairs
                };
                for (t1, t2) in attr_pairs {
                    if !self.check_nodes(t1, t2, depth + 1).is_yes() {
                        return unsup();
                    }
                }
                let (ck1, ct1, ck2, ct2) = (
                    c1.content_kind,
                    c1.content_target,
                    c2.content_kind,
                    c2.content_target,
                );
                match (ck1, ck2) {
                    (XsdContentModel::ElementOnly, XsdContentModel::ElementOnly)
                    | (XsdContentModel::Mixed, XsdContentModel::Mixed) => {
                        let pairs = match check_xsd_auto_subset(
                            self.s1,
                            &self.s1.automata[ct1 as usize],
                            self.s2,
                            &self.s2.automata[ct2 as usize],
                            self.opts,
                        ) {
                            Ok(p) => p,
                            Err(v) => return v,
                        };
                        for (en1, en2) in pairs {
                            if !self.check_nodes(en1, en2, depth + 1).is_yes() {
                                return unsup();
                            }
                        }
                        V::Yes
                    }
                    (XsdContentModel::Empty, XsdContentModel::Empty) => V::Yes,
                    (XsdContentModel::Simple, XsdContentModel::Simple) => {
                        if self
                            .check_nodes(SchemaNodeId(ct1), SchemaNodeId(ct2), depth + 1)
                            .is_yes()
                        {
                            V::Yes
                        } else {
                            unsup()
                        }
                    }
                    _ => unsup(),
                }
            }
            (NodeKind::XsdSimple, NodeKind::XsdSimple) => {
                let (sp1, sp2) = (
                    &self.s1.xsd_simple[a.payload_a as usize],
                    &self.s2.xsd_simple[b.payload_a as usize],
                );
                if sp1.variety != sp2.variety
                    || sp1.variety != XsdSimpleVariety::Atomic
                    || sp1.whitespace != sp2.whitespace
                {
                    return unsup();
                }
                let (b1, b2, f1, f2) = (sp1.base, sp2.base, sp1.facets, sp2.facets);
                if let Some(base1) = b1 {
                    if b2.is_none() {
                        return if self.check_nodes(base1, n2, depth + 1).is_yes() {
                            V::Yes
                        } else {
                            unsup()
                        };
                    }
                    let Some(base2) = b2 else {
                        return unsup();
                    };
                    if !self.check_nodes(base1, base2, depth + 1).is_yes() {
                        return unsup();
                    }
                } else if b2.is_some() {
                    return unsup();
                } else {
                    let bn1 = sp1.builtin.and_then(|s| self.s1.sym(s));
                    let bn2 = sp2.builtin.and_then(|s| self.s2.sym(s));
                    let ok_bi = match (bn1, bn2) {
                        (Some(x), Some(y)) if x == y => true,
                        (Some(x), Some(y))
                            if is_xsd_int_builtin(x)
                                && (is_xsd_int_builtin(y) || y == "decimal") =>
                        {
                            true
                        }
                        _ => false,
                    };
                    if !ok_bi {
                        return unsup();
                    }
                }
                match (f1, f2) {
                    (Some(x1), Some(x2)) => {
                        if self.check_nodes(x1, x2, depth + 1).is_yes() {
                            V::Yes
                        } else {
                            unsup()
                        }
                    }
                    (_, None) => V::Yes,
                    (None, Some(_)) => unsup(),
                }
            }
            _ => unsup(),
        }
    }

    // Uninhabited Checks & Witness Synthesis
    fn is_uninhabited(&self, t: &DnfTerm) -> bool {
        if t.types.is_empty() {
            return true;
        }
        if let Some(lits) = extract_finite_literals(t) {
            return !lits
                .iter()
                .any(|l| self.term_accepts_lit(self.s1, t, l).unwrap_or(true));
        }
        if t.types.without(SchemaType::JSON_NUM).is_empty()
            && NumDomain::from_specs(&t.nums, !t.types.contains(SchemaType::NUMBER))
                .is_some_and(|d| d.is_empty() == Some(true))
        {
            return true;
        }
        t.types == SchemaType::STRING
            && MergedStr::from_specs(self.s1, &t.strs).is_ok_and(|m| m.is_trivially_empty())
    }
    fn term_accepts_lit(&self, doc: &SchemaDoc, t: &DnfTerm, lit: &SchemaLiteral) -> Option<bool> {
        let bits = match lit {
            SchemaLiteral::Number(d) if d.is_integer() => SchemaType::SEMANTIC_INT,
            _ => lit_bit(lit),
        };
        self.term_accepts_lit_bit(doc, t, lit, bits)
    }
    fn term_accepts_lit_bit(
        &self,
        doc: &SchemaDoc,
        t: &DnfTerm,
        lit: &SchemaLiteral,
        bit: SchemaType,
    ) -> Option<bool> {
        if t.rhs_block().is_some() {
            return None;
        }
        if !t.types.intersects(bit)
            || !t.consts.iter().all(|c| c == lit)
            || !t.enums.iter().all(|e| e.contains(lit))
        {
            return Some(false);
        }
        match lit {
            SchemaLiteral::Null | SchemaLiteral::Bool(_) => Some(true),
            SchemaLiteral::Number(d) => {
                let dom = NumDomain::from_specs(&t.nums, !t.types.contains(SchemaType::NUMBER))?;
                dom.contains_checked(*d)
            }
            SchemaLiteral::String(s) => {
                let mut sc = ValidateScratch::new();
                for sp in &t.strs {
                    let norm = normalize_whitespace_cow(s, sp.whitespace);
                    let clen = norm.chars().count();
                    if clen < sp.min_len_chars as usize
                        || sp.max_len_chars.is_some_and(|m| clen > m as usize)
                    {
                        return Some(false);
                    }
                    if let Some(rid) = sp.regex_id
                        && regex_matches_str(
                            &doc.regex_specs[rid as usize],
                            s,
                            sp.whitespace,
                            &mut sc,
                        ) != Some(true)
                    {
                        return Some(false);
                    }
                    if sp.assert_format
                        && let Some(f) = sp.format.and_then(decode_string_format)
                        && !validate_format(f, norm.as_ref(), false)
                    {
                        return Some(false);
                    }
                }
                Some(true)
            }
            _ => None,
        }
    }
    fn synth_term(&self, t: &DnfTerm, depth: usize) -> Option<String> {
        if depth > self.opts.max_depth || t.types.is_empty() {
            return None;
        }
        if let Some(ls) = extract_finite_literals(t) {
            return ls
                .into_iter()
                .find(|l| self.term_accepts_lit(self.s1, t, l) == Some(true))
                .map(|l| fmt_lit(&l));
        }
        if t.types.contains(SchemaType::NULL) {
            return Some(String::from("null"));
        }
        if t.types.contains(SchemaType::BOOL) {
            return Some(String::from("false"));
        }
        for bit in [
            SchemaType::LEX_INT,
            SchemaType::MATH_INT,
            SchemaType::NUMBER,
        ] {
            if t.types.intersects(bit)
                && let Some(v) = NumDomain::from_specs(&t.nums, bit != SchemaType::NUMBER)
                    .and_then(|d| d.pick_witness(bit))
            {
                return Some(fmt_num(v, bit));
            }
        }
        if t.types.contains(SchemaType::STRING)
            && let Ok(Some(s)) = MergedStr::from_specs(self.s1, &t.strs)
                .and_then(|m| m.synth(self.opts.max_dfa_product_states))
        {
            return Some(fmt_str(&s));
        }
        if t.types.contains(SchemaType::ARRAY)
            && let Some(a) = merge_arrays(self.s1, &t.arrs)
        {
            return self.synth_arr(&a, a.min_items, None, depth + 1);
        }
        if t.types.contains(SchemaType::OBJECT)
            && let Some(o) = merge_objects(self.s1, &t.objs)
        {
            return self.synth_obj(&o, &[], None, o.min_props, depth + 1);
        }
        None
    }
    fn synth_conj(&self, doc: &SchemaDoc, ids: &[SchemaNodeId], depth: usize) -> Option<String> {
        if depth > self.opts.max_depth {
            return None;
        }
        if ids.is_empty() {
            return Some(String::from("null"));
        }
        let mut acc = vec![DnfTerm::top(SchemaType::ANY_JSON)];
        for &id in ids {
            acc = dnf_and(
                &acc,
                &self.expand(doc, id).ok()?,
                self.opts.max_dnf_branches,
            )
            .ok()?;
        }
        acc.iter().find_map(|t| self.synth_term(t, depth + 1))
    }
    fn synth_obj(
        &self,
        o: &MergedObj,
        forced: &[(&str, &str)],
        excl: Option<&str>,
        mk: u32,
        d: usize,
    ) -> Option<String> {
        let mut es: Vec<(String, String)> = forced
            .iter()
            .map(|&(k, v)| (String::from(k), String::from(v)))
            .collect();
        for req in &o.required {
            if excl == Some(req.as_str()) {
                return None;
            }
            if !es.iter().any(|(k, _)| k == req) {
                es.push((
                    req.clone(),
                    self.synth_conj(self.s1, &o.key_schema(req), d + 1)?,
                ));
            }
        }
        let target = mk.max(o.min_props) as usize;
        for k in o.props.keys() {
            if es.len() >= target {
                break;
            }
            if excl != Some(k.as_str())
                && !es.iter().any(|(ek, _)| ek == k)
                && let Some(v) = self.synth_conj(self.s1, &o.key_schema(k), d + 1)
            {
                es.push((k.clone(), v));
            }
        }
        let mut pi = 0usize;
        while es.len() < target {
            if o.additional_is_false(self.s1) {
                return None;
            }
            let k = format!("__pad_{pi}");
            pi += 1;
            if excl != Some(k.as_str()) && !es.iter().any(|(ek, _)| ek == &k) {
                es.push((k, self.synth_conj(self.s1, &o.additional, d + 1)?));
            }
        }
        if o.max_props.is_some_and(|m| es.len() > m as usize) {
            return None;
        }
        Some(format!(
            "{{{}}}",
            es.iter()
                .map(|(k, v)| format!("{}:{v}", fmt_str(k)))
                .collect::<Vec<_>>()
                .join(",")
        ))
    }
    fn synth_arr(
        &self,
        a: &MergedArr,
        len: u32,
        over: Option<(usize, &str)>,
        d: usize,
    ) -> Option<String> {
        if a.max_items.is_some_and(|m| len > m) {
            return None;
        }
        let mut items = Vec::with_capacity(len as usize);
        for i in 0..len as usize {
            items.push(
                if let Some((pos, val)) = over
                    && i == pos
                {
                    String::from(val)
                } else {
                    self.synth_conj(self.s1, &a.elem(i), d + 1)?
                },
            );
        }
        Some(format!("[{}]", items.join(",")))
    }
}
fn extract_finite_literals(t: &DnfTerm) -> Option<Vec<SchemaLiteral>> {
    if t.consts.is_empty() && t.enums.is_empty() {
        return None;
    }
    let mut set: Option<Vec<SchemaLiteral>> = None;
    for c in &t.consts {
        set = Some(match set {
            None => vec![c.clone()],
            Some(p) => p.into_iter().filter(|x| x == c).collect(),
        });
    }
    for en in &t.enums {
        set = Some(match set {
            None => en.clone(),
            Some(p) => p.into_iter().filter(|x| en.contains(x)).collect(),
        });
    }
    set
}

// Exact Decimal128 Interval + Periodic multipleOf Lattice

enum GridPoint {
    Some(Decimal128),
    Empty,
    Overflow,
}

fn scale_pair(a: Decimal128, b: Decimal128) -> Option<(i128, i128, u8)> {
    let (a, b) = (a.normalize(), b.normalize());
    let s = a.scale.max(b.scale);
    let pa = i128::try_from(*POW10_U128.get(usize::from(s - a.scale))?).ok()?;
    let pb = i128::try_from(*POW10_U128.get(usize::from(s - b.scale))?).ok()?;
    Some((a.mantissa.checked_mul(pa)?, b.mantissa.checked_mul(pb)?, s))
}
fn decimal_lcm(a: Decimal128, b: Decimal128) -> Option<Decimal128> {
    if a.mantissa <= 0 || b.mantissa <= 0 {
        return None;
    }
    let (ma, mb, s) = scale_pair(a, b)?;
    let (ua, ub) = (ma.unsigned_abs(), mb.unsigned_abs());
    let (mut x, mut y) = (ua, ub);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    Decimal128::new(i128::try_from((ua / x).checked_mul(ub)?).ok()?, s)
}
fn decimal_add(a: Decimal128, b: Decimal128) -> Option<Decimal128> {
    let (ma, mb, s) = scale_pair(a, b)?;
    Decimal128::new(ma.checked_add(mb)?, s)
}

#[derive(Clone, Copy, Debug)]
struct NumDomain {
    lo: Option<Decimal128>,
    lo_excl: bool,
    hi: Option<Decimal128>,
    hi_excl: bool,
    multiple_of: Option<Decimal128>,
    int_only: bool,
    max_total_digits: Option<u8>,
    max_fraction_digits: Option<u8>,
}

impl NumDomain {
    fn from_specs(specs: &[NumSpec], int_only: bool) -> Option<Self> {
        let mut d = Self {
            lo: None,
            lo_excl: false,
            hi: None,
            hi_excl: false,
            multiple_of: int_only.then_some(Decimal128::from_i64(1)),
            int_only,
            max_total_digits: None,
            max_fraction_digits: int_only.then_some(0),
        };
        for sp in specs {
            if let Some(lo) = sp.min {
                match d.lo.map(|c| lo.cmp_exact(c)) {
                    None | Some(Ordering::Greater) => {
                        (d.lo, d.lo_excl) = (Some(lo), sp.min_exclusive)
                    }
                    Some(Ordering::Equal) => d.lo_excl |= sp.min_exclusive,
                    Some(Ordering::Less) => {}
                }
            }
            if let Some(hi) = sp.max {
                match d.hi.map(|c| hi.cmp_exact(c)) {
                    None | Some(Ordering::Less) => (d.hi, d.hi_excl) = (Some(hi), sp.max_exclusive),
                    Some(Ordering::Equal) => d.hi_excl |= sp.max_exclusive,
                    Some(Ordering::Greater) => {}
                }
            }
            if let Some(m) = sp.multiple_of {
                d.multiple_of = Some(match d.multiple_of {
                    None => m,
                    Some(c) => decimal_lcm(c, m)?,
                });
            }
            if let Some(td) = sp.max_total_digits {
                d.max_total_digits = Some(d.max_total_digits.map_or(td, |c| c.min(td)));
            }
            if let Some(fd) = sp.max_fraction_digits {
                d.max_fraction_digits = Some(d.max_fraction_digits.map_or(fd, |c| c.min(fd)));
            }
        }
        Some(d)
    }
    fn in_bounds(&self, v: Decimal128) -> bool {
        self.lo.is_none_or(|lo| {
            let o = v.cmp_exact(lo);
            o == Ordering::Greater || (!self.lo_excl && o == Ordering::Equal)
        }) && self.hi.is_none_or(|hi| {
            let o = v.cmp_exact(hi);
            o == Ordering::Less || (!self.hi_excl && o == Ordering::Equal)
        })
    }
    fn contains_checked(&self, v: Decimal128) -> Option<bool> {
        if (self.int_only && !v.is_integer())
            || !self.in_bounds(v)
            || self
                .max_total_digits
                .is_some_and(|td| v.total_digits() > td)
            || self
                .max_fraction_digits
                .is_some_and(|fd| v.fraction_digits() > fd)
        {
            return Some(false);
        }
        match self.multiple_of {
            None => Some(true),
            Some(m) => v.is_multiple_of(m),
        }
    }
    fn is_empty(&self) -> Option<bool> {
        let (Some(lo), Some(hi)) = (self.lo, self.hi) else {
            return Some(false);
        };
        match lo.cmp_exact(hi) {
            Ordering::Greater => Some(true),
            Ordering::Equal => {
                if self.lo_excl || self.hi_excl {
                    Some(true)
                } else {
                    self.contains_checked(lo).map(|ok| !ok)
                }
            }
            Ordering::Less => {
                if self.multiple_of.is_some() {
                    match self.first_grid_point() {
                        GridPoint::Some(_) => Some(false),
                        GridPoint::Empty => Some(true),
                        GridPoint::Overflow => None,
                    }
                } else {
                    Some(false)
                }
            }
        }
    }
    fn contains(&self, v: Decimal128) -> bool {
        self.contains_checked(v) == Some(true)
    }
    fn is_subset_of(&self, o: &Self) -> bool {
        o.lo.is_none_or(|rl| {
            self.lo.is_some_and(|ll| match ll.cmp_exact(rl) {
                Ordering::Greater => true,
                Ordering::Equal => !o.lo_excl || self.lo_excl,
                Ordering::Less => false,
            })
        }) && o.hi.is_none_or(|rh| {
            self.hi.is_some_and(|lh| match lh.cmp_exact(rh) {
                Ordering::Less => true,
                Ordering::Equal => !o.hi_excl || self.hi_excl,
                Ordering::Greater => false,
            })
        }) && o.multiple_of.is_none_or(|m2| {
            self.multiple_of
                .is_some_and(|m1| m1.is_multiple_of(m2) == Some(true))
        }) && o
            .max_total_digits
            .is_none_or(|t2| self.max_total_digits.is_some_and(|t1| t1 <= t2))
            && o.max_fraction_digits
                .is_none_or(|f2| self.max_fraction_digits.is_some_and(|f1| f1 <= f2))
    }
    fn first_grid_point(&self) -> GridPoint {
        let step = self
            .multiple_of
            .unwrap_or(Decimal128::from_i64(1))
            .normalize();
        if let Some((bd, is_lo, excl)) = self
            .lo
            .map(|x| (x, true, self.lo_excl))
            .or_else(|| self.hi.map(|x| (x, false, self.hi_excl)))
        {
            let Some((bm, sm, s)) = scale_pair(bd, step) else {
                return GridPoint::Overflow;
            };
            if sm <= 0 {
                return GridPoint::Overflow;
            }
            let r = bm.rem_euclid(sm);
            let q = if is_lo {
                bm.div_euclid(sm).checked_add(i128::from(excl || r != 0))
            } else {
                bm.div_euclid(sm).checked_sub(i128::from(excl && r == 0))
            };
            let Some(c) = q
                .and_then(|q| q.checked_mul(sm))
                .and_then(|m| Decimal128::new(m, s))
            else {
                return GridPoint::Overflow;
            };
            if !self.in_bounds(c) {
                GridPoint::Empty
            } else if self.contains(c) {
                GridPoint::Some(c)
            } else {
                GridPoint::Overflow
            }
        } else if self.contains(Decimal128::ZERO) {
            GridPoint::Some(Decimal128::ZERO)
        } else if self.contains(step) {
            GridPoint::Some(step)
        } else {
            GridPoint::Overflow
        }
    }
    fn pick_witness(&self, bit: SchemaType) -> Option<Decimal128> {
        let frac = bit == SchemaType::NUMBER;
        if let Some(m) = self.multiple_of {
            let GridPoint::Some(f) = self.first_grid_point() else {
                return None;
            };
            if frac
                && f.is_integer()
                && let Some(nx) = decimal_add(f, m)
                && self.contains(nx)
                && !nx.is_integer()
            {
                return Some(nx);
            }
            return Some(f);
        }
        let (half, nhalf, one, none) = (
            Decimal128::new(5, 1)?,
            Decimal128::new(-5, 1)?,
            Decimal128::from_i64(1),
            Decimal128::from_i64(-1),
        );
        let mut cs = vec![Decimal128::ZERO, one, half];
        for (bd, d1, d2) in [(self.lo, half, one), (self.hi, nhalf, none)] {
            if let Some(v) = bd {
                cs.extend(
                    [Some(v), decimal_add(v, d1), decimal_add(v, d2)]
                        .into_iter()
                        .flatten(),
                );
            }
        }
        if let (Some(lo), Some(hi)) = (self.lo, self.hi)
            && let Some((ml, mh, s)) = scale_pair(lo, hi)
            && s < 38
        {
            cs.extend(
                ml.checked_add(mh)
                    .and_then(|x| x.checked_mul(5))
                    .and_then(|x| Decimal128::new(x, s + 1)),
            );
        }
        if frac
            && let Some(c) = cs
                .iter()
                .copied()
                .find(|&c| !c.is_integer() && self.contains(c))
        {
            return Some(c);
        }
        cs.into_iter().find(|&c| self.contains(c))
    }
}

type Seg = (Option<Decimal128>, bool, Option<Decimal128>, bool);
fn subtract_interval(a: Seg, b: Seg, out: &mut Vec<Seg>) {
    let disj = |hi: Option<Decimal128>, he: bool, lo: Option<Decimal128>, le: bool| {
        hi.zip(lo).is_some_and(|(h, l)| {
            let o = h.cmp_exact(l);
            o == Ordering::Less || (o == Ordering::Equal && (he || le))
        })
    };
    if disj(a.2, a.3, b.0, b.1) || disj(b.2, b.3, a.0, a.1) {
        out.push(a);
        return;
    }
    if let Some(bl) = b.0
        && a.0.is_none_or(|al| match al.cmp_exact(bl) {
            Ordering::Less => true,
            Ordering::Equal => !a.1 && b.1,
            Ordering::Greater => false,
        })
    {
        out.push((a.0, a.1, Some(bl), !b.1));
    }
    if let Some(bh) = b.2
        && a.2.is_none_or(|ah| match ah.cmp_exact(bh) {
            Ordering::Greater => true,
            Ordering::Equal => !a.3 && b.3,
            Ordering::Less => false,
        })
    {
        out.push((Some(bh), !b.3, a.2, a.3));
    }
}
fn find_uncovered_num(
    lhs: &NumDomain,
    rhs: &[(NumDomain, Option<Vec<Decimal128>>)],
    bit: SchemaType,
) -> Result<Option<Decimal128>, U> {
    let cov = |v: Decimal128| {
        rhs.iter()
            .any(|(rd, f)| rd.contains(v) && f.as_ref().is_none_or(|ls| ls.contains(&v)))
    };
    let Some(step) = lhs.multiple_of else {
        return match lhs.pick_witness(bit) {
            Some(w) if !cov(w) => Ok(Some(w)),
            _ => Err(U::MultipleOfPeriodLimitExceeded),
        };
    };
    let mut cur = match lhs.first_grid_point() {
        GridPoint::Some(c) => c,
        GridPoint::Empty => return Ok(None),
        GridPoint::Overflow => return Err(U::MultipleOfPeriodLimitExceeded),
    };
    let step_norm = step.normalize();
    let dir_step = if lhs.lo.is_none() && lhs.hi.is_some() {
        Decimal128::new(
            step_norm
                .mantissa
                .checked_neg()
                .ok_or(U::MultipleOfPeriodLimitExceeded)?,
            step_norm.scale,
        )
        .ok_or(U::MultipleOfPeriodLimitExceeded)?
    } else {
        step_norm
    };
    let lhs_finite_unfaceted = lhs.lo.is_some()
        && lhs.hi.is_some()
        && lhs.max_total_digits.is_none()
        && lhs
            .max_fraction_digits
            .is_none_or(|fd| fd >= step_norm.scale);
    let mut period = None;
    if lhs.lo.is_none()
        && lhs.hi.is_none()
        && lhs.max_total_digits.is_none()
        && lhs
            .max_fraction_digits
            .is_none_or(|fd| fd >= step_norm.scale)
        && rhs.iter().all(|(rd, f)| {
            rd.lo.is_none()
                && rd.hi.is_none()
                && f.is_none()
                && rd.max_total_digits.is_none()
                && rd
                    .max_fraction_digits
                    .is_none_or(|fd| fd >= step_norm.scale)
        })
    {
        let mut lcm = step_norm;
        for (rd, _) in rhs {
            if let Some(m) = rd.multiple_of {
                lcm = decimal_lcm(lcm, m).ok_or(U::MultipleOfPeriodLimitExceeded)?;
            }
        }
        if let Some((ml, ms, _)) = scale_pair(lcm, step_norm)
            && ms > 0
        {
            let ratio = ml.unsigned_abs() / ms.unsigned_abs();
            if ratio > MULTIPLE_OF_SCAN_CAP as u128 {
                return Err(U::MultipleOfPeriodLimitExceeded);
            }
            period = Some(ratio as usize);
        }
    }
    for _ in 0..period.unwrap_or(MULTIPLE_OF_SCAN_CAP) {
        if !lhs.contains(cur) {
            return if lhs_finite_unfaceted {
                Ok(None)
            } else {
                Err(U::MultipleOfPeriodLimitExceeded)
            };
        }
        if !cov(cur) {
            return Ok(Some(cur));
        }
        match decimal_add(cur, dir_step) {
            Some(nx) => cur = nx,
            None => return Err(U::MultipleOfPeriodLimitExceeded),
        }
    }
    if period.is_some() {
        Ok(None)
    } else {
        Err(U::MultipleOfPeriodLimitExceeded)
    }
}
fn fmt_num(v: Decimal128, bit: SchemaType) -> String {
    let s = format!("{v}");
    if bit == SchemaType::MATH_INT && !s.contains('.') {
        format!("{s}.0")
    } else {
        s
    }
}

// Anchored dense::DFA Product BFS for String Containment & Shortest Witness

struct MergedStr<'a> {
    min_len: u32,
    max_len: Option<u32>,
    patterns: Vec<&'a NormalizedPattern>,
    extra: Vec<String>,
    formats: Vec<StringFormat>,
}

impl<'a> MergedStr<'a> {
    fn from_specs(doc: &'a SchemaDoc, specs: &[StrSpec]) -> Result<Self, U> {
        let mut m = Self {
            min_len: 0,
            max_len: None,
            patterns: Vec::new(),
            extra: Vec::new(),
            formats: Vec::new(),
        };
        for sp in specs {
            if sp.whitespace != WhiteSpaceMode::Preserve {
                return Err(U::UnsupportedConstraint);
            }
            m.min_len = m.min_len.max(sp.min_len_chars);
            if let Some(mx) = sp.max_len_chars {
                m.max_len = Some(m.max_len.map_or(mx, |c| c.min(mx)));
            }
            if let Some(rid) = sp.regex_id {
                let p = &doc.regex_specs[rid as usize];
                if p.capability == RegexCapability::NonRegular {
                    return Err(U::NonRegularRegex);
                }
                m.patterns.push(p);
            }
            if sp.assert_format
                && let Some(f) = sp.format.and_then(decode_string_format)
                && !matches!(f, StringFormat::None | StringFormat::Unknown)
                && !m.formats.contains(&f)
            {
                m.formats.push(f);
            }
        }
        Ok(m)
    }
    fn is_trivially_empty(&self) -> bool {
        self.max_len.is_some_and(|mx| self.min_len > mx)
    }
    fn build_dfas(&self) -> Result<Vec<dense::DFA<Vec<u32>>>, U> {
        let mut out = Vec::new();
        for p in &self.patterns {
            let pat = if p.anchored {
                p.normalized.clone()
            } else {
                format!(r"\A(?s:.*)(?:{})(?s:.*)\z", p.normalized)
            };
            out.push(compile_product_dfa(&pat)?);
        }
        for ep in &self.extra {
            out.push(compile_product_dfa(ep)?);
        }
        Ok(out)
    }
    fn synth(&self, max_states: usize) -> Result<Option<String>, U> {
        if self.is_trivially_empty() {
            return Ok(None);
        }
        if self.patterns.is_empty() && self.extra.is_empty() && self.formats.is_empty() {
            return Ok(Some("a".repeat(self.min_len as usize)));
        }
        if !self.formats.is_empty() {
            if let Some(s) = sample_for_format(self.formats[0]) {
                let (clen, mut sc) = (s.chars().count(), ValidateScratch::new());
                if clen >= self.min_len as usize
                    && self.max_len.is_none_or(|m| clen <= m as usize)
                    && self.formats.iter().all(|&f| validate_format(f, s, false))
                    && self.patterns.iter().all(|p| {
                        regex_matches_str(p, s, WhiteSpaceMode::Preserve, &mut sc) == Some(true)
                    })
                {
                    return Ok(Some(String::from(s)));
                }
            }
            return Err(U::UnsupportedConstraint);
        }
        let mut dfas = self.build_dfas()?;
        if let Some(ld) = build_len_dfa(self.min_len, self.max_len)? {
            dfas.push(ld);
        }
        product_bfs_witness(&dfas, &[], max_states)
    }
}
fn compile_product_dfa(pat: &str) -> Result<dense::DFA<Vec<u32>>, U> {
    dense::Builder::new()
        .configure(
            dense::Config::new()
                .start_kind(StartKind::Anchored)
                .match_kind(MatchKind::All)
                .dfa_size_limit(Some(MAX_PRODUCT_DFA_BYTES)),
        )
        .syntax(syntax::Config::new().unicode(true).nest_limit(128))
        .thompson(thompson::Config::new().nfa_size_limit(Some(2 * 1024 * 1024)))
        .build(pat)
        .map_err(|_| U::DfaProductLimitExceeded)
}
fn build_len_dfa(min_l: u32, max_l: Option<u32>) -> Result<Option<dense::DFA<Vec<u32>>>, U> {
    if min_l == 0 && max_l.is_none() {
        return Ok(None);
    }
    if min_l > 256 || max_l.is_some_and(|m| m > 256) {
        return Err(U::DfaProductLimitExceeded);
    }
    let pat = match max_l {
        Some(m) => format!(r"\A(?s:.){{{min_l},{m}}}\z"),
        None => format!(r"\A(?s:.){{{min_l},}}\z"),
    };
    Ok(Some(compile_product_dfa(&pat)?))
}
fn check_str_dfa_product(lhs: &MergedStr<'_>, rhs: &[MergedStr<'_>], opts: &Opts) -> V {
    let with_len = |m: &MergedStr<'_>, add_len: bool| -> Result<Vec<dense::DFA<Vec<u32>>>, U> {
        let mut ds = m.build_dfas()?;
        if add_len && let Some(ld) = build_len_dfa(m.min_len, m.max_len)? {
            ds.push(ld);
        }
        Ok(ds)
    };
    let need_llen = rhs.iter().any(|r| {
        !r.patterns.is_empty() || !r.extra.is_empty() || r.min_len > 0 || r.max_len.is_some()
    });
    let ldfas = match with_len(lhs, need_llen) {
        Ok(d) => d,
        Err(r) => return V::Unknown(r),
    };
    let mut rbr = Vec::with_capacity(rhs.len());
    for rm in rhs {
        match with_len(rm, true) {
            Ok(d) => rbr.push(d),
            Err(r) => return V::Unknown(r),
        }
    }
    if rbr.iter().any(Vec::is_empty) {
        return V::Yes;
    }
    match product_bfs_witness(&ldfas, &rbr, opts.max_dfa_product_states) {
        Ok(None) => V::Yes,
        Ok(Some(w)) => ce(fmt_str(&w), "", "pattern"),
        Err(r) => V::Unknown(r),
    }
}
fn product_bfs_witness(
    lhs: &[Dfa],
    rhs_br: &[Vec<Dfa>],
    max_states: usize,
) -> Result<Option<String>, U> {
    let all: Vec<_> = lhs
        .iter()
        .chain(rhs_br.iter().flat_map(|b| b.iter()))
        .collect();
    if all.is_empty() {
        return Ok(Some(String::new()));
    }
    let cfg = start::Config::new().anchored(Anchored::Yes);
    let init: Vec<u32> = all
        .iter()
        .map(|d| d.start_state(&cfg).map(|s| s.as_u32()))
        .collect::<Result<_, _>>()
        .map_err(|_| U::DfaProductLimitExceeded)?;
    let reps: Vec<u8> = if all.len() == 1 {
        all[0]
            .byte_classes()
            .representatives(..)
            .filter_map(|u| u.as_u8())
            .collect()
    } else {
        let mut seen = BTreeSet::new();
        (b'a'..=b'z')
            .chain(b'0'..=b'9')
            .chain(b'A'..=b'Z')
            .chain(0x20..=0x7E)
            .chain(0..0x20)
            .chain(0x7F..=0xFF)
            .filter(|&b| {
                seen.insert(
                    all.iter()
                        .map(|d| d.byte_classes().get(b))
                        .collect::<Vec<_>>(),
                )
            })
            .collect()
    };
    let sid = |v: u32| StateID::try_from(v).unwrap_or(StateID::ZERO);
    let acc = |st: &[u32]| {
        if !lhs
            .iter()
            .enumerate()
            .all(|(i, d)| d.is_match_state(d.next_eoi_state(sid(st[i]))))
        {
            return false;
        }
        let mut off = lhs.len();
        for br in rhs_br {
            let m = br.iter().all(|d| {
                let ok = d.is_match_state(d.next_eoi_state(sid(st[off])));
                off += 1;
                ok
            });
            if m {
                return false;
            }
        }
        true
    };
    if acc(&init) {
        return Ok(Some(String::new()));
    }
    let (mut vis, mut par, mut q) = (
        BTreeSet::from([init.clone()]),
        vec![(usize::MAX, 0u8)],
        VecDeque::from([(init, 0usize)]),
    );
    let mut saw_non_utf8 = false;
    while let Some((cur, ci)) = q.pop_front() {
        'byte: for &b in &reps {
            let mut nxt = Vec::with_capacity(all.len());
            for (i, d) in all.iter().enumerate() {
                let ns = d.next_state(sid(cur[i]), b);
                if i < lhs.len() && d.is_dead_state(ns) {
                    continue 'byte;
                }
                nxt.push(ns.as_u32());
            }
            if acc(&nxt) {
                let (mut bs, mut p) = (vec![b], ci);
                while p != 0 && p != usize::MAX {
                    bs.push(par[p].1);
                    p = par[p].0;
                }
                bs.reverse();
                match String::from_utf8(bs) {
                    Ok(s) => return Ok(Some(s)),
                    Err(_) => saw_non_utf8 = true,
                }
            }
            if vis.insert(nxt.clone()) {
                if vis.len() > max_states {
                    return Err(U::DfaProductLimitExceeded);
                }
                par.push((ci, b));
                q.push_back((nxt, par.len() - 1));
            }
        }
    }
    if saw_non_utf8 {
        Err(U::UnsupportedConstraint)
    } else {
        Ok(None)
    }
}

#[cfg(feature = "fmt-xml")]
fn is_xsd_int_builtin(name: &str) -> bool {
    matches!(
        name,
        "integer"
            | "nonPositiveInteger"
            | "negativeInteger"
            | "nonNegativeInteger"
            | "positiveInteger"
            | "long"
            | "int"
            | "short"
            | "byte"
            | "unsignedLong"
            | "unsignedInt"
            | "unsignedShort"
            | "unsignedByte"
    )
}

#[cfg(feature = "fmt-xml")]
fn check_xsd_auto_subset(
    s1: &Doc,
    a1: &CountingAutomaton,
    s2: &Doc,
    a2: &CountingAutomaton,
    opts: &Opts,
) -> Result<BTreeSet<(Id, Id)>, V> {
    if a1.is_all_group || a2.is_all_group {
        if !(a1.is_all_group && a2.is_all_group && (!a1.nullable || a2.nullable)) {
            return Err(unsup());
        }
        let mut pairs = BTreeSet::new();
        for &(q2, _, m2, _) in &a2.all_items {
            if m2 > 0
                && !a1
                    .all_items
                    .iter()
                    .any(|&(q1, _, m1, _)| s1.qname(q1) == s2.qname(q2) && m1 >= m2)
            {
                return Err(unsup());
            }
        }
        for &(q1, en1, _, mx1) in &a1.all_items {
            let Some(&(_, en2, _, mx2)) = a2
                .all_items
                .iter()
                .find(|&&(q2, _, _, _)| s2.qname(q2) == s1.qname(q1))
            else {
                return Err(unsup());
            };
            if mx2.is_some_and(|m2| mx1.is_none_or(|m1| m1 > m2)) {
                return Err(unsup());
            }
            pairs.insert((en1, en2));
        }
        return Ok(pairs);
    }
    if a1
        .counters
        .iter()
        .chain(&a2.counters)
        .any(|c| c.min > 64 || c.max.is_some_and(|m| m > 64))
    {
        return Err(V::Unknown(U::DfaProductLimitExceeded));
    }
    let mut alpha = Vec::<(String, String)>::new();
    for (doc, auto) in [(s1, a1), (s2, a2)] {
        for tr in &auto.transitions {
            match &tr.matcher {
                GlushkovMatch::Element { qname, .. } => {
                    if let Some((ns, l)) = doc.qname(*qname)
                        && !alpha.iter().any(|(a, b)| a == ns && b == l)
                    {
                        alpha.push((String::from(ns), String::from(l)));
                    }
                }
                GlushkovMatch::Wildcard(_) => return Err(unsup()),
            }
        }
    }
    let step = |doc, a, p, c: &[u32], act, (ns, l): &(String, String)| {
        let (mut nc, mut na) = (c.to_vec(), act);
        xsd_auto_step(doc, a, p, &mut nc, &mut na, ns, l, true).map(|(np, m)| {
            let en = match m {
                GlushkovMatch::Element { elem_node, .. } => Some(*elem_node),
                GlushkovMatch::Wildcard(_) => None,
            };
            (np, nc, na, en)
        })
    };
    let init = (
        0u16,
        vec![0u32; usize::from(a1.num_counters)],
        0u16,
        Some((0u16, vec![0u32; usize::from(a2.num_counters)], 0u16)),
    );
    let (mut vis, mut q, mut pairs) = (
        BTreeSet::from([init.clone()]),
        VecDeque::from([init]),
        BTreeSet::new(),
    );
    while let Some((p1, c1, act1, s2o)) = q.pop_front() {
        if xsd_auto_accepts(a1, p1, &c1, act1)
            && !s2o
                .as_ref()
                .is_some_and(|(p2, c2, act2)| xsd_auto_accepts(a2, *p2, c2, *act2))
        {
            return Err(unsup());
        }
        for sym in &alpha {
            let Some((np1, nc1, nact1, en1)) = step(s1, a1, p1, &c1, act1, sym) else {
                continue;
            };
            let s2_nxt = s2o
                .as_ref()
                .and_then(|(p2, c2, act2)| step(s2, a2, *p2, c2, *act2, sym));
            if let (Some(e1), Some((_, _, _, Some(e2)))) = (en1, &s2_nxt) {
                pairs.insert((e1, *e2));
            }
            let nxt = (np1, nc1, nact1, s2_nxt.map(|(p2, c2, a2, _)| (p2, c2, a2)));
            if vis.insert(nxt.clone()) {
                if vis.len() > opts.max_dfa_product_states {
                    return Err(V::Unknown(U::DfaProductLimitExceeded));
                }
                q.push_back(nxt);
            }
        }
    }
    Ok(pairs)
}

// Merged Object / Array Helpers & Formatting

#[derive(Default)]
struct MergedObj {
    props: BTreeMap<String, Vec<SchemaNodeId>>,
    required: BTreeSet<String>,
    additional: Vec<SchemaNodeId>,
    pattern_props: Vec<u32>,
    property_names: Option<SchemaNodeId>,
    dep_required: BTreeMap<String, BTreeSet<String>>,
    min_props: u32,
    max_props: Option<u32>,
}

impl MergedObj {
    fn additional_is_false(&self, doc: &SchemaDoc) -> bool {
        any_false(doc, &self.additional)
    }
    fn key_allowed(&self, doc: &SchemaDoc, k: &str) -> bool {
        self.props.get(k).map_or_else(
            || !self.additional_is_false(doc),
            |ids| !any_false(doc, ids),
        )
    }
    fn key_schema(&self, k: &str) -> Vec<SchemaNodeId> {
        self.props
            .get(k)
            .cloned()
            .unwrap_or_else(|| self.additional.clone())
    }
}
fn merge_objects(doc: &SchemaDoc, indices: &[u32]) -> Option<MergedObj> {
    let mut o = MergedObj::default();
    let mut all_keys = BTreeSet::new();
    for &idx in indices {
        let sp: &ObjectSpec = doc.obj_specs.get(idx as usize)?;
        for p in &sp.props {
            all_keys.insert(String::from(doc.sym(p.name)?));
        }
        for &r in &sp.required {
            o.required.insert(String::from(doc.sym(r)?));
        }
        o.additional.extend(sp.additional_props);
        o.pattern_props
            .extend(sp.pattern_props.iter().map(|p| p.regex_id));
        o.property_names = sp.property_names.or(o.property_names);
        for d in &sp.dep_required {
            let e = o
                .dep_required
                .entry(String::from(doc.sym(d.trigger)?))
                .or_default();
            for &r in &d.required {
                e.insert(String::from(doc.sym(r)?));
            }
        }
        o.min_props = o.min_props.max(sp.min_props);
        o.max_props = sp.max_props.map_or(o.max_props, |mx| {
            Some(o.max_props.map_or(mx, |c| c.min(mx)))
        });
    }
    for key in all_keys {
        let sym = doc.symbols.lookup(&key);
        let mut schemas = Vec::new();
        for &idx in indices {
            let sp = &doc.obj_specs[idx as usize];
            if let Some(s) = sym
                .and_then(|s| sp.find_prop(s))
                .map(|p| p.schema)
                .or(sp.additional_props)
            {
                schemas.push(s);
            }
        }
        o.props.insert(key, schemas);
    }
    Some(o)
}

#[derive(Default)]
struct MergedArr {
    prefix: Vec<Vec<SchemaNodeId>>,
    tail: Vec<SchemaNodeId>,
    min_items: u32,
    max_items: Option<u32>,
    unique_items: bool,
    contains: Option<SchemaNodeId>,
}

impl MergedArr {
    fn elem(&self, i: usize) -> Vec<SchemaNodeId> {
        self.prefix
            .get(i)
            .cloned()
            .unwrap_or_else(|| self.tail.clone())
    }
}
fn merge_arrays(doc: &SchemaDoc, indices: &[u32]) -> Option<MergedArr> {
    let mut a = MergedArr::default();
    for &idx in indices {
        let sp: &ArraySpec = doc.arr_specs.get(idx as usize)?;
        let pfx = doc.prefix_items(sp);
        if pfx.len() > a.prefix.len() {
            a.prefix.resize(pfx.len(), a.tail.clone());
        }
        for (i, &id) in pfx.iter().enumerate() {
            a.prefix[i].push(id);
        }
        if let Some(it) = sp.items {
            for slot in a.prefix.iter_mut().skip(pfx.len()) {
                slot.push(it);
            }
            a.tail.push(it);
        }
        a.min_items = a.min_items.max(sp.min_items);
        a.max_items = sp.max_items.map_or(a.max_items, |mx| {
            Some(a.max_items.map_or(mx, |c| c.min(mx)))
        });
        a.unique_items |= sp.unique_items;
        a.contains = sp.contains.or(a.contains);
    }
    Some(a)
}
fn lit_bit(lit: &SchemaLiteral) -> SchemaType {
    match lit {
        SchemaLiteral::Null => SchemaType::NULL,
        SchemaLiteral::Bool(_) => SchemaType::BOOL,
        SchemaLiteral::Number(d) if d.is_integer() => SchemaType::LEX_INT,
        SchemaLiteral::Number(_) => SchemaType::NUMBER,
        SchemaLiteral::String(_) => SchemaType::STRING,
        SchemaLiteral::Binary(_) => SchemaType::BINARY,
        SchemaLiteral::Array(_) => SchemaType::ARRAY,
        SchemaLiteral::Object(_) => SchemaType::OBJECT,
    }
}
fn fmt_lit(lit: &SchemaLiteral) -> String {
    match lit {
        SchemaLiteral::Null => String::from("null"),
        SchemaLiteral::Bool(b) => String::from(if *b { "true" } else { "false" }),
        SchemaLiteral::Number(d) => format!("{d}"),
        SchemaLiteral::String(s) => fmt_str(s),
        SchemaLiteral::Binary(_) => String::from("\"\""),
        SchemaLiteral::Array(xs) => {
            format!("[{}]", xs.iter().map(fmt_lit).collect::<Vec<_>>().join(","))
        }
        SchemaLiteral::Object(es) => format!(
            "{{{}}}",
            es.iter()
                .map(|(k, v)| format!("{}:{}", fmt_str(k), fmt_lit(v)))
                .collect::<Vec<_>>()
                .join(",")
        ),
    }
}

fn fmt_str(s: &str) -> String {
    format!("\"{}\"", escape_json_str(s))
}
fn escape_regex_lit(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        if "\\.+*?()|[]{}^$".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}
fn sample_for_format(fmt: StringFormat) -> Option<&'static str> {
    Some(match fmt {
        StringFormat::DateTime => "2025-01-01T00:00:00Z",
        StringFormat::Date => "2025-01-01",
        StringFormat::Time => "00:00:00Z",
        StringFormat::Duration => "P1D",
        StringFormat::Email | StringFormat::IdnEmail => "a@example.com",
        StringFormat::Hostname | StringFormat::IdnHostname => "example.com",
        StringFormat::Ipv4 => "127.0.0.1",
        StringFormat::Ipv6 => "::1",
        StringFormat::Uuid => "550e8400-e29b-41d4-a716-446655440000",
        StringFormat::Uri | StringFormat::Iri => "https://example.com",
        StringFormat::JsonPointer => "/a",
        StringFormat::Regex => "^a$",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::schema::{
        EmptyResolver, SchemaLoadOptions, load_ddl_schema, load_json_schema, validate_json_bytes,
    };

    fn load(s: &str) -> SchemaDoc {
        load_json_schema(s.as_bytes(), &SchemaLoadOptions::default(), &EmptyResolver).unwrap()
    }

    #[test]
    fn numeric_intervals_and_multiple_of_subsumption_with_vm_verified_witnesses() {
        let s1 = load(r#"{"type":"integer","minimum":10,"maximum":20,"multipleOf":6}"#);
        let s2 = load(r#"{"type":"integer","minimum":0,"maximum":100,"multipleOf":3}"#);
        assert_eq!(
            is_subschema(&s1, &s2, &SubsumptionOptions::default()),
            SubsumptionVerdict::Yes
        );

        let v = is_subschema(&s2, &s1, &SubsumptionOptions::default());
        let SubsumptionVerdict::No(c) = v else {
            panic!("expected No, got {v:?}");
        };
        let mut sc = ValidateScratch::new();
        assert!(
            validate_json_bytes(
                &s2,
                c.witness_json.as_bytes(),
                &ValidateOptions::default(),
                &mut sc
            )
            .valid
        );
        assert!(
            !validate_json_bytes(
                &s1,
                c.witness_json.as_bytes(),
                &ValidateOptions::default(),
                &mut sc
            )
            .valid
        );

        let u1 = load(r#"{"type":"number","minimum":0,"maximum":10}"#);
        let u2 = load(
            r#"{"anyOf":[{"type":"number","minimum":0,"maximum":5},{"type":"number","minimum":5,"maximum":10}]}"#,
        );
        assert_eq!(
            is_subschema(&u1, &u2, &SubsumptionOptions::default()),
            SubsumptionVerdict::Yes
        );

        let u3 = load(
            r#"{"anyOf":[{"type":"number","minimum":0,"maximum":4},{"type":"number","minimum":6,"maximum":10}]}"#,
        );
        assert!(is_subschema(&u1, &u3, &SubsumptionOptions::default()).is_no());
    }

    #[test]
    fn dfa_product_bfs_decides_regex_containment_and_synthesizes_shortest_witness() {
        let narrow = load(r#"{"type":"string","pattern":"^[a-z]{3}$"}"#);
        let wide = load(r#"{"type":"string","pattern":"^[a-z]+$"}"#);
        assert_eq!(
            is_subschema(&narrow, &wide, &SubsumptionOptions::default()),
            SubsumptionVerdict::Yes
        );

        let rev = is_subschema(&wide, &narrow, &SubsumptionOptions::default());
        let SubsumptionVerdict::No(c) = rev else {
            panic!("expected No, got {rev:?}");
        };
        assert_eq!(c.witness_json.len(), 3, "witness={}", c.witness_json);
    }

    #[test]
    fn object_and_array_subsumption_and_coinductive_recursive_refs() {
        let o1 = load(
            r#"{"type":"object","required":["id","name"],"properties":{"id":{"type":"integer","minimum":1},"name":{"type":"string"}},"additionalProperties":false}"#,
        );
        let o2 = load(
            r#"{"type":"object","required":["id"],"properties":{"id":{"type":"number","minimum":0}}}"#,
        );
        assert_eq!(
            is_subschema(&o1, &o2, &SubsumptionOptions::default()),
            SubsumptionVerdict::Yes
        );
        assert!(is_subschema(&o2, &o1, &SubsumptionOptions::default()).is_no());

        let a1 = load(
            r#"{"type":"array","prefixItems":[{"type":"integer"},{"type":"string"}],"items":false,"minItems":2,"maxItems":2}"#,
        );
        let a2 = load(r#"{"type":"array","prefixItems":[{"type":"number"}],"minItems":1}"#);
        assert_eq!(
            is_subschema(&a1, &a2, &SubsumptionOptions::default()),
            SubsumptionVerdict::Yes
        );
        assert!(is_subschema(&a2, &a1, &SubsumptionOptions::default()).is_no());

        let rec1 = load(
            r##"{"$defs":{"n":{"type":"object","properties":{"v":{"type":"integer"},"next":{"$ref":"#/$defs/n"}},"additionalProperties":false}},"$ref":"#/$defs/n"}"##,
        );
        let rec2 = load(
            r##"{"$defs":{"n":{"type":"object","properties":{"v":{"type":"number"},"next":{"$ref":"#/$defs/n"}}}},"$ref":"#/$defs/n"}"##,
        );
        assert_eq!(
            is_subschema(&rec1, &rec2, &SubsumptionOptions::default()),
            SubsumptionVerdict::Yes
        );
    }

    #[test]
    fn unknown_verdicts_on_dnf_cap_opaque_sql_and_non_regular_regex() {
        let parts: Vec<String> = (0..6)
            .map(|i| format!(r#"{{"anyOf":[{{"required":["a{i}"]}},{{"required":["b{i}"]}}]}}"#))
            .collect();
        let big = load(&format!(r#"{{"allOf":[{}]}}"#, parts.join(",")));
        let target = load(r#"{"type":"object","required":["z"]}"#);
        assert_eq!(
            is_subschema(&big, &target, &SubsumptionOptions::default()),
            SubsumptionVerdict::Unknown(UnknownReason::BranchLimitExceeded)
        );

        let nr = load(r#"{"type":"string","pattern":"(?=foo)foobar"}"#);
        let s = load(r#"{"type":"string","minLength":3}"#);
        assert_eq!(
            is_subschema(&nr, &s, &SubsumptionOptions::default()),
            SubsumptionVerdict::Unknown(UnknownReason::NonRegularRegex)
        );

        let ddl1 = load_ddl_schema("CREATE TABLE t (a INT NOT NULL, b INT NOT NULL)").unwrap();
        let ddl2 =
            load_ddl_schema("CREATE TABLE t (a INT NOT NULL, b INT NOT NULL, CHECK (b >= a))")
                .unwrap();
        assert_eq!(
            is_subschema(&ddl1, &ddl2, &SubsumptionOptions::default()),
            SubsumptionVerdict::Unknown(UnknownReason::OpaqueSqlCheck)
        );
    }

    #[test]
    fn uninhabited_lhs_draft04_vs_draft07_int_and_xsd_automata() {
        let empty = load(r#"{"type":"integer","minimum":10,"maximum":5}"#);
        let bottom = load(r#"false"#);
        assert_eq!(
            is_subschema(&empty, &bottom, &SubsumptionOptions::default()),
            SubsumptionVerdict::Yes
        );

        let d04 = load(r#"{"$schema":"http://json-schema.org/draft-04/schema#","type":"integer"}"#);
        let d07 = load(r#"{"$schema":"http://json-schema.org/draft-07/schema#","type":"integer"}"#);
        assert_eq!(
            is_subschema(&d04, &d07, &SubsumptionOptions::default()),
            SubsumptionVerdict::Yes
        );
        let SubsumptionVerdict::No(c) = is_subschema(&d07, &d04, &SubsumptionOptions::default())
        else {
            panic!("expected No");
        };
        assert!(c.witness_json.contains('.'), "witness={}", c.witness_json);

        let a_nonuniq = load(r#"{"type":"array","items":{"type":"integer"}}"#);
        let a_uniq = load(r#"{"type":"array","items":{"type":"integer"},"uniqueItems":true}"#);
        assert!(is_subschema(&a_nonuniq, &a_uniq, &SubsumptionOptions::default()).is_no());

        let o_nodep = load(
            r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}"#,
        );
        let o_dep = load(
            r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"dependentRequired":{"a":["b"]}}"#,
        );
        assert!(is_subschema(&o_nodep, &o_dep, &SubsumptionOptions::default()).is_no());

        #[cfg(feature = "fmt-xml")]
        {
            use crate::ops::schema::load_xsd_schema;
            let x1 = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:sequence><xs:element name="a" type="xs:int" minOccurs="2" maxOccurs="3"/></xs:sequence></xs:complexType></xs:element></xs:schema>"#;
            let x2 = br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:sequence><xs:element name="a" type="xs:int" minOccurs="1" maxOccurs="5"/></xs:sequence></xs:complexType></xs:element></xs:schema>"#;
            let xd1 = load_xsd_schema(x1, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
            let xd2 = load_xsd_schema(x2, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
            assert_eq!(
                is_subschema(&xd1, &xd2, &SubsumptionOptions::default()),
                SubsumptionVerdict::Yes
            );
        }
    }

    #[test]
    fn p0_7_and_p0_8_composite_lits_unsup_ref_cycles_and_memo_poisoning() {
        let opts = SubsumptionOptions::default();
        // P0-7: composite const/enum & unsup LHS must never return false Yes
        assert!(!is_subschema(&load(r#"{"const":[1,2]}"#), &load("false"), &opts).is_yes());
        assert!(
            !is_subschema(
                &load(r#"{"enum":[{"a":1}]}"#),
                &load(r#"{"type":"integer"}"#),
                &opts
            )
            .is_yes()
        );
        assert_eq!(
            is_subschema(
                &load(r#"{"const":"abc","pattern":"(?=a)abc"}"#),
                &load("false"),
                &opts
            ),
            SubsumptionVerdict::Unknown(UnknownReason::NonRegularRegex)
        );

        // P0-8a: unguarded RHS $ref cycle must not over-approximate to ANY_JSON
        let cyc = load(
            r##"{"$defs":{"a":{"anyOf":[{"type":"string"},{"$ref":"#/$defs/a"}]}},"$ref":"#/$defs/a"}"##,
        );
        assert_eq!(
            is_subschema(&load(r#"{"type":"integer"}"#), &cyc, &opts),
            SubsumptionVerdict::Unknown(UnknownReason::UnsupportedConstraint)
        );

        // P0-8b: co-inductive assumption must not poison memo for subsequent RHS branches
        let lhs = load(
            r##"{"$defs":{"a":{"type":"object","properties":{"c":{"$ref":"#/$defs/c"},"x":{"type":"integer"}},"additionalProperties":false},"c":{"type":"object","properties":{"a":{"$ref":"#/$defs/a"}},"additionalProperties":false}},"$ref":"#/$defs/a"}"##,
        );
        let rhs = load(
            r##"{"$defs":{"a2":{"type":"object","properties":{"c":{"$ref":"#/$defs/c2"},"x":{"type":"string"}},"additionalProperties":false},"c2":{"type":"object","properties":{"a":{"$ref":"#/$defs/a2"}},"additionalProperties":false},"wrap":{"type":"object","properties":{"c":{"$ref":"#/$defs/c2"},"x":{"type":"integer"}},"additionalProperties":false}},"anyOf":[{"$ref":"#/$defs/a2"},{"$ref":"#/$defs/wrap"}]}"##,
        );
        assert!(!is_subschema(&lhs, &rhs, &opts).is_yes());
    }

    #[test]
    fn p0_9_numeric_lattice_soundness_and_p0_10_p0_11_p0_13_p0_14() {
        let opts = SubsumptionOptions::default();
        // P0-9a: upper-bounded domain steps downward (finds witness 9)
        let ub = load(r#"{"type":"integer","maximum":10}"#);
        let lb_even = load(r#"{"type":"integer","minimum":10,"multipleOf":2}"#);
        assert!(is_subschema(&ub, &lb_even, &opts).is_no());

        // P0-9b: scale_pair overflow must return Unknown (or valid No), never false Yes
        let ovf = load(
            r#"{"type":"number","exclusiveMinimum":10000000000000000000000000,"exclusiveMaximum":10000000000000000000000001,"multipleOf":1e-20}"#,
        );
        assert!(is_subschema(&ovf, &load("false"), &opts).is_unknown());
        let ovf_int = load(r#"{"type":"number","minimum":1e30,"maximum":2e30,"multipleOf":1e-20}"#);
        assert!(!is_subschema(&ovf_int, &load("false"), &opts).is_yes());

        // P0-9c: uncovered open interval where witness synthesis fails returns Unknown, not Yes
        let tiny = load(r#"{"type":"number","exclusiveMinimum":1e-38,"exclusiveMaximum":2e-38}"#);
        assert!(
            is_subschema(&tiny, &load(r#"{"type":"number","maximum":1e-38}"#), &opts).is_unknown()
        );

        // P0-9d: periodic scan must not ignore max_total_digits
        let mut s2_td = SchemaDoc::new(crate::ops::schema::SchemaDialect::JsonDraft202012);
        s2_td.root = s2_td
            .push_num(
                SchemaType::SEMANTIC_INT,
                NumSpec {
                    max_total_digits: Some(2),
                    ..NumSpec::default()
                },
            )
            .unwrap();
        s2_td.compile().unwrap();
        assert!(is_subschema(&load(r#"{"type":"integer"}"#), &s2_td, &opts).is_no());

        // P0-10: uniqueItems on distinct prefixItems nodes never falls through to Yes
        let pfx = load(r#"{"type":"array","prefixItems":[{"type":"integer"},{"type":"integer"}]}"#);
        let uniq = load(r#"{"type":"array","uniqueItems":true}"#);
        assert!(is_subschema(&pfx, &uniq, &opts).is_no());

        // P0-11: allOf + additionalProperties: false merges additionalProperties onto every declared key
        let o1 = load(r#"{"properties":{"a":{"type":"integer"}},"additionalProperties":false}"#);
        let o2 = load(
            r#"{"allOf":[{"properties":{"a":{"type":"integer"}}},{"additionalProperties":false}]}"#,
        );
        assert!(is_subschema(&o1, &o2, &opts).is_no());

        // P0-13: Draft-07 const:1 accepts 1.0 (MATH_INT) which Draft-04 type:integer rejects
        let c1 = load(r#"{"$schema":"http://json-schema.org/draft-07/schema#","const":1}"#);
        let d04 = load(r#"{"$schema":"http://json-schema.org/draft-04/schema#","type":"integer"}"#);
        let SubsumptionVerdict::No(ce) = is_subschema(&c1, &d04, &opts) else {
            panic!("expected No for Draft-07 const:1 vs Draft-04 integer");
        };
        assert_eq!(ce.witness_json, "1.0");

        // P0-14: product_bfs_witness fails closed when only non-UTF-8 byte witness exists
        let non_utf8_dfa = dense::Builder::new()
            .configure(
                dense::Config::new()
                    .start_kind(StartKind::Anchored)
                    .match_kind(MatchKind::All),
            )
            .syntax(syntax::Config::new().utf8(false).unicode(false))
            .thompson(thompson::Config::new().utf8(false))
            .build(r"\A\xff\z")
            .unwrap();
        assert_eq!(
            product_bfs_witness(&[non_utf8_dfa], &[], 256),
            Err(UnknownReason::UnsupportedConstraint)
        );
    }

    #[cfg(feature = "fmt-xml")]
    #[test]
    fn p0_12_xsd_subsumption_checks_child_types_attrs_fixed_abstract_and_simple() {
        use crate::ops::schema::load_xsd_schema;
        let opts = SubsumptionOptions::default();
        let lx =
            |s: &[u8]| load_xsd_schema(s, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();

        // Child element type mismatch: string ⊄ integer
        let xs_str = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:sequence><xs:element name="a" type="xs:string"/></xs:sequence></xs:complexType></xs:element></xs:schema>"#);
        let xs_int = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:sequence><xs:element name="a" type="xs:integer"/></xs:sequence></xs:complexType></xs:element></xs:schema>"#);
        assert!(!is_subschema(&xs_str, &xs_int, &opts).is_yes());

        // Builtin mismatch: xs:double ⊄ xs:decimal
        let xs_dbl = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r" type="xs:double"/></xs:schema>"#);
        let xs_dec = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r" type="xs:decimal"/></xs:schema>"#);
        assert!(!is_subschema(&xs_dbl, &xs_dec, &opts).is_yes());

        // Variety mismatch: xs:string ⊄ xs:NMTOKENS (list)
        let xs_s = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r" type="xs:string"/></xs:schema>"#);
        let xs_list = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r" type="xs:NMTOKENS"/></xs:schema>"#);
        assert!(!is_subschema(&xs_s, &xs_list, &opts).is_yes());

        // Fixed value & abstract element on RHS
        let xs_free = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r" type="xs:string"/></xs:schema>"#);
        let xs_fix = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r" type="xs:string" fixed="ok"/></xs:schema>"#);
        let xs_abs = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r" type="xs:string" abstract="true"/></xs:schema>"#);
        assert!(!is_subschema(&xs_free, &xs_fix, &opts).is_yes());
        assert!(!is_subschema(&xs_free, &xs_abs, &opts).is_yes());

        // Undeclared optional attribute on RHS
        let xs_a1 = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType><xs:attribute name="k" type="xs:string"/></xs:complexType></xs:element></xs:schema>"#);
        let xs_a2 = lx(br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="r"><xs:complexType/></xs:element></xs:schema>"#);
        assert!(!is_subschema(&xs_a1, &xs_a2, &opts).is_yes());
    }
}
