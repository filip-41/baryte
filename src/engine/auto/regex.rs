//! Linear-time `no_std + alloc` regex engine (`regex-automata`, zero `meta::Regex` spin-locks):
//! 128 KiB dense DFA -> lazy hybrid DFA -> `onepass`/PikeVM, SIMD prefilter, LRU cache, RFC 9485, Grok.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use regex_automata::dfa::{Automaton, dense, onepass};
use regex_automata::hybrid;
use regex_automata::nfa::thompson::{
    self,
    pikevm::{self, PikeVM},
};
use regex_automata::util::{captures::Captures, prefilter::Prefilter, syntax};
use regex_automata::{Anchored, Input, MatchKind, PatternID};

use crate::ir::auto::{
    DEFAULT_GROK_MAX_DEPTH, DEFAULT_GROK_MAX_OUTPUT_BYTES, ExpandedGrok, GrokCapture, GrokError,
    RegexSpec, expand_grok_pattern,
};

/// Default dense DFA memory ceiling (`128 KiB`) before falling back to lazy `hybrid::dfa::DFA`.
pub const DEFAULT_DENSE_DFA_LIMIT: usize = 128 * 1024;
/// Default lazy hybrid DFA cache capacity (`256 KiB`) per caller-owned [`RegexScratch`].
pub const DEFAULT_HYBRID_CACHE_CAPACITY: usize = 256 * 1024;
/// Default one-pass capture DFA memory ceiling (`128 KiB`).
pub const DEFAULT_ONEPASS_LIMIT: usize = 128 * 1024;
/// Default Thompson NFA memory ceiling (`2 MiB`).
pub const DEFAULT_NFA_SIZE_LIMIT: usize = 2 * 1024 * 1024;
/// Default capacity of [`RegexCache`] (`100` compiled patterns).
pub const DEFAULT_REGEX_CACHE_CAPACITY: usize = 100;

/// Compilation and memory-cap options for [`CompiledRegex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegexOptions {
    /// Enables full Unicode mode (`false` = fast ASCII `(?-u)` default).
    pub unicode: bool,
    /// Case-insensitive matching (`(?i)`).
    pub case_insensitive: bool,
    /// Multi-line `^` and `$` anchors (`(?m)`).
    pub multi_line: bool,
    /// Allows `.` to match `\n` (`(?s)`).
    pub dot_matches_new_line: bool,
    /// Dense DFA size cap in bytes (default `128 KiB`).
    pub dense_dfa_limit: usize,
    /// Lazy hybrid DFA cache capacity per scratch (default `256 KiB`).
    pub hybrid_cache_capacity: usize,
    /// One-pass DFA size cap in bytes (default `128 KiB`).
    pub onepass_limit: usize,
    /// Thompson NFA size cap in bytes (default `2 MiB`).
    pub nfa_size_limit: usize,
    /// Maximum AST/HIR nesting depth.
    pub nest_limit: u32,
}

impl Default for RegexOptions {
    fn default() -> Self {
        Self {
            unicode: false,
            case_insensitive: false,
            multi_line: false,
            dot_matches_new_line: false,
            dense_dfa_limit: DEFAULT_DENSE_DFA_LIMIT,
            hybrid_cache_capacity: DEFAULT_HYBRID_CACHE_CAPACITY,
            onepass_limit: DEFAULT_ONEPASS_LIMIT,
            nfa_size_limit: DEFAULT_NFA_SIZE_LIMIT,
            nest_limit: 128,
        }
    }
}

impl RegexOptions {
    /// Builds [`RegexOptions`] from a [`RegexSpec`] embedded in a [`crate::ir::auto::PegProgram`].
    #[must_use]
    pub fn from_spec(s: &RegexSpec) -> Self {
        Self {
            unicode: s.unicode,
            case_insensitive: s.case_insensitive,
            multi_line: s.multiline,
            dot_matches_new_line: s.dot_all,
            ..Self::default()
        }
    }
}

/// Active forward-matching automaton tier chosen for a [`CompiledRegex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegexBackendKind {
    /// Pre-built dense DFA within `dense_dfa_limit` (`<= 128 KiB`).
    DenseDfa,
    /// Lazy bounded-cache `hybrid::dfa::DFA` fallback (dense DFA exceeded cap).
    HybridDfa,
    /// Direct bounded Thompson NFA `PikeVM` fallback.
    PikeVmOnly,
}

/// Active capture-extraction backend chosen for a [`CompiledRegex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CaptureBackendKind {
    /// Linear-time single-pass `onepass::DFA` capture engine.
    OnePass,
    /// Linear-time bounded `PikeVM` capture engine.
    PikeVm,
}

/// Error returned while validating or compiling a regex, I-Regexp, or Grok pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RegexError {
    /// Invalid regex syntax.
    Syntax(String),
    /// Pattern failed strict RFC 9485 I-Regexp validation at `(offset, message)`.
    InvalidIRegexp(usize, &'static str),
    /// Pattern exceeded NFA or compilation resource limits.
    CompileLimit(String),
    /// Grok fragment expansion error.
    Grok(GrokError),
}

impl fmt::Display for RegexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(m) => write!(f, "regex syntax error: {m}"),
            Self::InvalidIRegexp(o, m) => write!(f, "invalid RFC 9485 I-Regexp at byte {o}: {m}"),
            Self::CompileLimit(m) => write!(f, "regex compile limit exceeded: {m}"),
            Self::Grok(e) => fmt::Display::fmt(e, f),
        }
    }
}
impl core::error::Error for RegexError {}
impl From<GrokError> for RegexError {
    fn from(e: GrokError) -> Self {
        Self::Grok(e)
    }
}

enum DfaTier {
    Dense(dense::DFA<Vec<u32>>),
    Hybrid(hybrid::dfa::DFA),
}

/// Caller-owned mutable scratch caches for executing [`CompiledRegex`] (zero global state).
#[derive(Default)]
pub struct RegexScratch {
    fwd_hybrid: (Option<hybrid::dfa::Cache>, u64),
    rev_hybrid: (Option<hybrid::dfa::Cache>, u64),
    onepass: (Option<onepass::Cache>, u64),
    pikevm: (Option<pikevm::Cache>, u64),
    caps: (Option<Captures>, u64),
}

impl RegexScratch {
    /// Creates an empty scratch that lazily initializes per-engine caches on first use.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            fwd_hybrid: (None, 0),
            rev_hybrid: (None, 0),
            onepass: (None, 0),
            pikevm: (None, 0),
            caps: (None, 0),
        }
    }
}

fn owned_cache<T>(
    slot: &mut (Option<T>, u64),
    owner: u64,
    make: impl FnOnce() -> T,
    reset: impl FnOnce(&mut T),
) -> &mut T {
    let c = slot.0.get_or_insert_with(|| {
        slot.1 = owner;
        make()
    });
    if slot.1 != owner {
        reset(c);
        slot.1 = owner;
    }
    c
}

/// Immutable, thread-safe (`Send + Sync`), linear-time compiled regular expression.
pub struct CompiledRegex {
    owner: u64,
    fwd: Option<DfaTier>,
    rev: Option<DfaTier>,
    onepass: Option<onepass::DFA>,
    pikevm: PikeVM,
    prefilter: Option<Prefilter>,
    backend: RegexBackendKind,
    capture_backend: CaptureBackendKind,
}

fn regex_owner_hash(pattern: &str, o: &RegexOptions, is_iregexp: bool) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let flags = u64::from(is_iregexp)
        | (u64::from(o.unicode) << 1)
        | (u64::from(o.case_insensitive) << 2)
        | (u64::from(o.multi_line) << 3)
        | (u64::from(o.dot_matches_new_line) << 4);
    mix(&mut h, flags);
    mix(&mut h, o.dense_dfa_limit as u64);
    mix(&mut h, o.hybrid_cache_capacity as u64);
    mix(&mut h, o.onepass_limit as u64);
    mix(&mut h, o.nfa_size_limit as u64);
    mix(&mut h, u64::from(o.nest_limit));
    mix(&mut h, pattern.len() as u64);
    for &b in pattern.as_bytes() {
        mix(&mut h, u64::from(b));
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    if h == 0 { 1 } else { h }
}

impl fmt::Debug for CompiledRegex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledRegex")
            .field("backend", &self.backend)
            .field("capture_backend", &self.capture_backend)
            .field("has_prefilter", &self.prefilter.is_some())
            .finish()
    }
}

fn build_dfa_tier(
    nfa: &thompson::NFA,
    kind: MatchKind,
    pre: Option<Prefilter>,
    o: &RegexOptions,
) -> Option<DfaTier> {
    let dc = dense::Config::new()
        .match_kind(kind)
        .prefilter(pre.clone())
        .unicode_word_boundary(true)
        .dfa_size_limit(Some(o.dense_dfa_limit))
        .determinize_size_limit(Some(o.dense_dfa_limit.saturating_mul(2)));
    if let Ok(d) = dense::Builder::new().configure(dc).build_from_nfa(nfa) {
        return Some(DfaTier::Dense(d));
    }
    let hc = hybrid::dfa::Config::new()
        .match_kind(kind)
        .prefilter(pre)
        .unicode_word_boundary(true)
        .cache_capacity(o.hybrid_cache_capacity);
    hybrid::dfa::Builder::new()
        .configure(hc)
        .build_from_nfa(nfa.clone())
        .ok()
        .map(DfaTier::Hybrid)
}

impl CompiledRegex {
    /// Compiles `pattern` under `o` using dense DFA (`<= 128 KiB`) -> hybrid DFA -> `onepass`/PikeVM.
    pub fn compile(pattern: &str, o: &RegexOptions) -> Result<Self, RegexError> {
        Self::compile_inner(pattern, o, false)
    }

    fn compile_inner(
        pattern: &str,
        o: &RegexOptions,
        is_iregexp: bool,
    ) -> Result<Self, RegexError> {
        let owner = regex_owner_hash(pattern, o, is_iregexp);
        let sc = syntax::Config::new()
            .unicode(o.unicode)
            .utf8(true)
            .case_insensitive(o.case_insensitive)
            .multi_line(o.multi_line)
            .dot_matches_new_line(o.dot_matches_new_line)
            .nest_limit(o.nest_limit);
        let hir =
            syntax::parse_with(pattern, &sc).map_err(|e| RegexError::Syntax(e.to_string()))?;
        let pre = Prefilter::from_hir_prefix(MatchKind::LeftmostFirst, &hir);
        let nc = thompson::Config::new()
            .utf8(true)
            .nfa_size_limit(Some(o.nfa_size_limit));
        let lim_err = |e: thompson::BuildError| RegexError::CompileLimit(e.to_string());
        let nfa = thompson::Compiler::new()
            .configure(nc.clone())
            .build_from_hir(&hir)
            .map_err(lim_err)?;
        let pc = pikevm::Config::new().prefilter(pre.clone());
        let pikevm = PikeVM::builder()
            .configure(pc)
            .build_from_nfa(nfa.clone())
            .map_err(|e| RegexError::CompileLimit(e.to_string()))?;
        let oc = onepass::Config::new()
            .match_kind(MatchKind::LeftmostFirst)
            .size_limit(Some(o.onepass_limit));
        let onepass = onepass::Builder::new()
            .configure(oc)
            .build_from_nfa(nfa.clone())
            .ok();
        let capture_backend = if onepass.is_some() {
            CaptureBackendKind::OnePass
        } else {
            CaptureBackendKind::PikeVm
        };
        let fwd = build_dfa_tier(&nfa, MatchKind::LeftmostFirst, pre.clone(), o);
        let backend = match &fwd {
            Some(DfaTier::Dense(_)) => RegexBackendKind::DenseDfa,
            Some(DfaTier::Hybrid(_)) => RegexBackendKind::HybridDfa,
            None => RegexBackendKind::PikeVmOnly,
        };
        let rev = fwd.as_ref().and_then(|_| {
            let rc = nc
                .reverse(true)
                .which_captures(thompson::WhichCaptures::None);
            let rnfa = thompson::Compiler::new()
                .configure(rc)
                .build_from_hir(&hir)
                .ok()?;
            build_dfa_tier(&rnfa, MatchKind::All, None, o)
        });
        Ok(Self {
            owner,
            fwd,
            rev,
            onepass,
            pikevm,
            prefilter: pre,
            backend,
            capture_backend,
        })
    }

    /// Allocates a [`RegexScratch`] pre-sized for this regex's active backend.
    #[must_use]
    pub fn new_scratch(&self) -> RegexScratch {
        let mk = |t: &Option<DfaTier>| match t {
            Some(DfaTier::Hybrid(h)) => (Some(h.create_cache()), self.owner),
            _ => (None, 0),
        };
        RegexScratch {
            fwd_hybrid: mk(&self.fwd),
            rev_hybrid: mk(&self.rev),
            onepass: self
                .onepass
                .as_ref()
                .map_or((None, 0), |op| (Some(op.create_cache()), self.owner)),
            ..RegexScratch::new()
        }
    }

    /// Returns which forward automaton tier was compiled for this regex.
    #[must_use]
    pub const fn backend_kind(&self) -> RegexBackendKind {
        self.backend
    }
    /// Returns which capture backend (`OnePass` vs `PikeVm`) is active for this regex.
    #[must_use]
    pub const fn capture_backend_kind(&self) -> CaptureBackendKind {
        self.capture_backend
    }
    /// Returns `true` if a SIMD literal prefilter (`memchr`/`memmem`/Teddy) was extracted.
    #[must_use]
    pub const fn has_prefilter(&self) -> bool {
        self.prefilter.is_some()
    }
    /// Looks up a named capture group's 0-based group index.
    #[must_use]
    pub fn group_name_index(&self, name: &str) -> Option<usize> {
        self.pikevm
            .get_nfa()
            .group_info()
            .to_index(PatternID::ZERO, name)
    }

    /// Returns the capture group name for 0-based group `index`, if named.
    #[must_use]
    pub fn group_name(&self, index: usize) -> Option<&str> {
        self.pikevm
            .get_nfa()
            .group_info()
            .pattern_names(PatternID::ZERO)
            .nth(index)
            .flatten()
    }

    fn try_dfa(
        owner: u64,
        tier: &Option<DfaTier>,
        cache: &mut (Option<hybrid::dfa::Cache>, u64),
        inp: &Input<'_>,
        rev: bool,
    ) -> Result<Option<usize>, ()> {
        let r = match tier {
            Some(DfaTier::Dense(d)) => {
                if rev {
                    d.try_search_rev(inp)
                } else {
                    d.try_search_fwd(inp)
                }
            }
            Some(DfaTier::Hybrid(h)) => {
                let c = owned_cache(cache, owner, || h.create_cache(), |c| c.reset(h));
                if rev {
                    h.try_search_rev(c, inp)
                } else {
                    h.try_search_fwd(c, inp)
                }
            }
            None => return Err(()),
        };
        r.map(|m| m.map(|h| h.offset())).map_err(|_| ())
    }

    fn pv_cache<'a>(&self, sc: &'a mut RegexScratch) -> &'a mut pikevm::Cache {
        owned_cache(
            &mut sc.pikevm,
            self.owner,
            || self.pikevm.create_cache(),
            |c| c.reset(&self.pikevm),
        )
    }

    /// Forward-only `Anchored::Yes` match at `start`, returning exclusive end offset.
    pub fn match_anchored_end(
        &self,
        hay: &[u8],
        start: usize,
        sc: &mut RegexScratch,
    ) -> Option<usize> {
        if start > hay.len() {
            return None;
        }
        let inp = Input::new(hay)
            .span(start..hay.len())
            .anchored(Anchored::Yes);
        Self::try_dfa(self.owner, &self.fwd, &mut sc.fwd_hybrid, &inp, false)
            .unwrap_or_else(|()| self.pikevm.find(self.pv_cache(sc), inp).map(|m| m.end()))
    }

    /// Returns `true` if the pattern matches anywhere in `hay`.
    pub fn is_match(&self, hay: &[u8], sc: &mut RegexScratch) -> bool {
        let inp = Input::new(hay).earliest(true);
        Self::try_dfa(self.owner, &self.fwd, &mut sc.fwd_hybrid, &inp, false).map_or_else(
            |()| self.pikevm.is_match(self.pv_cache(sc), inp),
            |m| m.is_some(),
        )
    }

    /// Returns `true` if the pattern matches the entire `hay` (`0..hay.len()`).
    pub fn is_full_match(&self, hay: &[u8], sc: &mut RegexScratch) -> bool {
        match self.match_anchored_end(hay, 0, sc) {
            None => false,
            Some(end) if end == hay.len() => true,
            Some(_) => {
                let ri = Input::new(hay).span(0..hay.len()).anchored(Anchored::Yes);
                match Self::try_dfa(self.owner, &self.rev, &mut sc.rev_hybrid, &ri, true) {
                    Ok(m) => m == Some(0),
                    Err(()) => nfa_full_match(self.pikevm.get_nfa(), hay),
                }
            }
        }
    }

    /// Finds the leftmost-first match `(start, end)` anywhere in `hay`.
    pub fn find(&self, hay: &[u8], sc: &mut RegexScratch) -> Option<(usize, usize)> {
        self.find_at(hay, 0, sc)
    }

    /// Finds the leftmost-first match `(start, end)` in `hay[start..]`.
    pub fn find_at(
        &self,
        hay: &[u8],
        start: usize,
        sc: &mut RegexScratch,
    ) -> Option<(usize, usize)> {
        if start > hay.len() {
            return None;
        }
        let fi = Input::new(hay).span(start..hay.len());
        let pv = |s: &mut RegexScratch| {
            self.pikevm
                .find(self.pv_cache(s), fi.clone())
                .map(|m| (m.start(), m.end()))
        };
        let Ok(end_opt) = Self::try_dfa(self.owner, &self.fwd, &mut sc.fwd_hybrid, &fi, false)
        else {
            return pv(sc);
        };
        let end = end_opt?;
        let ri = Input::new(hay).span(start..end).anchored(Anchored::Yes);
        match Self::try_dfa(self.owner, &self.rev, &mut sc.rev_hybrid, &ri, true) {
            Ok(s) => Some((s.unwrap_or(start), end)),
            Err(()) => pv(sc),
        }
    }

    /// Extracts all capture group spans into `out`, preferring `onepass::DFA` and falling back to `PikeVM`.
    pub fn captures_at(
        &self,
        hay: &[u8],
        start: usize,
        anchored: bool,
        sc: &mut RegexScratch,
        out: &mut Vec<Option<(usize, usize)>>,
    ) -> bool {
        out.clear();
        if start > hay.len() {
            return false;
        }
        let span = if anchored {
            start..hay.len()
        } else {
            let Some((s, e)) = self.find_at(hay, start, sc) else {
                return false;
            };
            s..e
        };
        if sc.caps.0.is_none() || sc.caps.1 != self.owner {
            sc.caps = (Some(self.pikevm.create_captures()), self.owner);
        }
        let mut caps = sc.caps.0.take().unwrap();
        caps.clear();
        let inp = Input::new(hay).span(span).anchored(Anchored::Yes);
        let ran = self.onepass.as_ref().is_some_and(|op| {
            let c = owned_cache(
                &mut sc.onepass,
                self.owner,
                || op.create_cache(),
                |c| c.reset(op),
            );
            op.try_search(c, &inp, &mut caps).is_ok()
        });
        if !ran {
            self.pikevm.search(self.pv_cache(sc), &inp, &mut caps);
        }
        let hit = caps.is_match();
        if hit {
            out.extend((0..caps.group_len()).map(|i| caps.get_group(i).map(|s| (s.start, s.end))));
        }
        sc.caps.0 = Some(caps);
        hit
    }
}

/// Linear-time anchored full-match (`0..hay.len()`) directly on a compiled Thompson NFA.
/// Used only when the reverse DFA is absent (`PikeVmOnly`) or quits (Unicode `\b` / cache overflow).
fn nfa_full_match(nfa: &thompson::NFA, hay: &[u8]) -> bool {
    let lm = nfa.look_matcher();
    let mut seen = alloc::vec![0usize; nfa.states().len()];
    let (mut curr, mut next, mut stack) =
        (alloc::vec![nfa.start_anchored()], Vec::new(), Vec::new());
    for at in 0..=hay.len() {
        let stamp = at + 1;
        stack.append(&mut curr);
        while let Some(sid) = stack.pop() {
            if seen[sid.as_usize()] == stamp {
                continue;
            }
            seen[sid.as_usize()] = stamp;
            match nfa.state(sid) {
                thompson::State::Match { .. } if at == hay.len() => return true,
                thompson::State::Look { look, next: nx } if lm.matches(*look, hay, at) => {
                    stack.push(*nx);
                }
                thompson::State::Union { alternates } => stack.extend_from_slice(alternates),
                thompson::State::BinaryUnion { alt1, alt2 } => {
                    stack.push(*alt2);
                    stack.push(*alt1);
                }
                thompson::State::Capture { next: nx, .. } => stack.push(*nx),
                thompson::State::ByteRange { trans } if trans.matches(hay, at) => {
                    next.push(trans.next);
                }
                thompson::State::Sparse(sp) => {
                    if let Some(nx) = sp.matches(hay, at) {
                        next.push(nx);
                    }
                }
                thompson::State::Dense(dn) => {
                    if let Some(nx) = dn.matches(hay, at) {
                        next.push(nx);
                    }
                }
                _ => {}
            }
        }
        if at == hay.len() || next.is_empty() {
            return false;
        }
        core::mem::swap(&mut curr, &mut next);
    }
    false
}

/// Caller/context-owned LRU cache of compiled [`CompiledRegex`] automata (default 100 entries).
pub struct RegexCache {
    entries: Vec<(String, RegexOptions, Arc<CompiledRegex>, u64)>,
    capacity: usize,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl RegexCache {
    /// Creates an LRU cache holding up to `capacity` compiled regexes (clamped to `>= 1`).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            entries: Vec::with_capacity(cap.min(DEFAULT_REGEX_CACHE_CAPACITY)),
            capacity: cap,
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// Returns a cached [`Arc<CompiledRegex>`] or compiles, inserts (evicting LRU when full), and returns it.
    pub fn get_or_compile(
        &mut self,
        pat: &str,
        opts: &RegexOptions,
    ) -> Result<Arc<CompiledRegex>, RegexError> {
        self.tick = self.tick.wrapping_add(1);
        for (p, o, v, last) in &mut self.entries {
            if o == opts && p == pat {
                (*last, self.hits) = (self.tick, self.hits + 1);
                return Ok(Arc::clone(v));
            }
        }
        self.misses += 1;
        let val = Arc::new(CompiledRegex::compile(pat, opts)?);
        let ent = (pat.to_string(), *opts, Arc::clone(&val), self.tick);
        if self.entries.len() < self.capacity {
            self.entries.push(ent);
        } else if let Some((idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.3) {
            self.entries[idx] = ent;
        }
        Ok(val)
    }

    /// Returns the number of cached entries currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    /// Returns `true` if no entries are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// Returns total cache hits recorded.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }
    /// Returns total cache misses recorded.
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }
}

impl Default for RegexCache {
    fn default() -> Self {
        Self::new(DEFAULT_REGEX_CACHE_CAPACITY)
    }
}

/// Validates `pattern` against RFC 9485 I-Regexp ABNF and translates it to `regex-automata` syntax.
pub fn validate_and_translate_iregexp(pattern: &str) -> Result<String, RegexError> {
    let mut p = IRegexpParser {
        src: pattern,
        pos: 0,
        depth: 0,
        out: String::with_capacity(pattern.len() + 16),
    };
    p.parse_regexp()?;
    if p.pos != p.src.len() {
        return Err(p.err("trailing char"));
    }
    Ok(p.out)
}

/// Returns `true` iff `pattern` conforms strictly to RFC 9485 I-Regexp.
#[must_use]
pub fn is_valid_iregexp(pattern: &str) -> bool {
    validate_and_translate_iregexp(pattern).is_ok()
}

/// Validates an RFC 9485 I-Regexp and compiles it onto a Unicode-enabled [`CompiledRegex`].
pub fn compile_iregexp(pattern: &str) -> Result<CompiledRegex, RegexError> {
    let body = validate_and_translate_iregexp(pattern)?;
    let anchored = alloc::format!(r"\A(?:{body})\z");
    CompiledRegex::compile_inner(
        &anchored,
        &RegexOptions {
            unicode: true,
            ..RegexOptions::default()
        },
        true,
    )
}

struct IRegexpParser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
    out: String,
}

impl IRegexpParser<'_> {
    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }
    fn next_ch(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        Some(c)
    }
    fn err(&self, m: &'static str) -> RegexError {
        RegexError::InvalidIRegexp(self.pos, m)
    }
    fn esc(&mut self, c: char) {
        self.out.push('\\');
        self.out.push(c);
    }

    fn parse_regexp(&mut self) -> Result<(), RegexError> {
        self.parse_branch()?;
        while self.peek() == Some('|') {
            self.next_ch();
            self.out.push('|');
            self.parse_branch()?;
        }
        Ok(())
    }

    fn parse_branch(&mut self) -> Result<(), RegexError> {
        while self.peek().is_some_and(|c| c != '|' && c != ')') {
            self.parse_atom()?;
            match self.peek() {
                Some(q @ ('*' | '+' | '?')) => {
                    self.next_ch();
                    self.out.push(q);
                }
                Some('{') => {
                    self.next_ch();
                    let lo = self.parse_uint()?;
                    match self.next_ch() {
                        Some('}') => {
                            let _ = write!(self.out, "{{{lo}}}");
                        }
                        Some(',') if self.peek() == Some('}') => {
                            self.next_ch();
                            let _ = write!(self.out, "{{{lo},}}");
                        }
                        Some(',') => {
                            let hi = self.parse_uint()?;
                            if self.next_ch() != Some('}') || hi < lo {
                                return Err(self.err("invalid range"));
                            }
                            let _ = write!(self.out, "{{{lo},{hi}}}");
                        }
                        _ => return Err(self.err("invalid range")),
                    }
                }
                _ => continue,
            }
            if self.peek() == Some('?') {
                return Err(self.err("lazy quantifier forbidden"));
            }
        }
        Ok(())
    }

    fn parse_uint(&mut self) -> Result<u32, RegexError> {
        let (s, mut v) = (self.pos, 0u32);
        while let Some(c) = self.peek().filter(char::is_ascii_digit) {
            self.next_ch();
            v = v
                .checked_mul(10)
                .and_then(|x| x.checked_add(c as u32 - '0' as u32))
                .filter(|&x| x <= 4096)
                .ok_or_else(|| self.err("quantifier overflow"))?;
        }
        (self.pos > s)
            .then_some(v)
            .ok_or_else(|| self.err("expected uint"))
    }

    fn parse_atom(&mut self) -> Result<(), RegexError> {
        match self.peek() {
            Some('.') => {
                self.next_ch();
                self.out.push_str(r"[^\r\n]");
                Ok(())
            }
            Some('(') => {
                if self.depth >= 64 {
                    return Err(self.err("depth exceeded"));
                }
                self.next_ch();
                if self.peek() == Some('?') {
                    return Err(self.err("(?...) forbidden"));
                }
                self.depth += 1;
                self.out.push_str("(?:");
                self.parse_regexp()?;
                self.depth -= 1;
                if self.next_ch() != Some(')') {
                    return Err(self.err("unclosed '('"));
                }
                self.out.push(')');
                Ok(())
            }
            Some('[') => self.parse_char_class(),
            Some('\\') => self.parse_escape(),
            Some(c @ ('^' | '$')) => {
                self.next_ch();
                self.esc(c);
                Ok(())
            }
            Some('?' | '*' | '+' | '{' | '}' | ')' | '|' | ']') | None => {
                Err(self.err("unexpected metachar"))
            }
            Some(c) => {
                self.next_ch();
                self.out.push(c);
                Ok(())
            }
        }
    }

    fn parse_cc_char(&mut self) -> Result<char, RegexError> {
        match self.peek() {
            Some('\\') => self.parse_single_char_esc(),
            Some('[' | ']' | '-') | None => Err(self.err("invalid char in class")),
            Some(c) => {
                self.next_ch();
                Ok(c)
            }
        }
    }

    fn emit_cc_char(&mut self, c: char) {
        match c {
            '\n' => self.out.push_str(r"\n"),
            '\r' => self.out.push_str(r"\r"),
            '\t' => self.out.push_str(r"\t"),
            '\\' | '[' | ']' | '-' | '^' | '&' | '~' => self.esc(c),
            _ => self.out.push(c),
        }
    }

    fn parse_char_class(&mut self) -> Result<(), RegexError> {
        self.next_ch();
        self.out.push('[');
        if self.peek() == Some('^') {
            self.next_ch();
            self.out.push('^');
        }
        let mut n = 0usize;
        if self.peek() == Some('-') {
            self.next_ch();
            self.esc('-');
            n += 1;
        }
        while let Some(c) = self.peek() {
            match c {
                ']' if n > 0 => {
                    self.next_ch();
                    self.out.push(']');
                    return Ok(());
                }
                ']' => return Err(self.err("empty class")),
                '-' => {
                    self.next_ch();
                    if self.peek() == Some(']') {
                        self.esc('-');
                        self.next_ch();
                        self.out.push(']');
                        return Ok(());
                    }
                    return Err(self.err("invalid '-'"));
                }
                '[' => return Err(self.err("unescaped '['")),
                '\\' if matches!(self.src[self.pos + 1..].chars().next(), Some('p' | 'P')) => {
                    self.parse_escape()?;
                    n += 1;
                }
                _ => {
                    let lo = self.parse_cc_char()?;
                    self.emit_cc_char(lo);
                    if self.peek() == Some('-') {
                        if self.src[self.pos + 1..].starts_with(']') {
                            self.next_ch();
                            self.esc('-');
                            self.next_ch();
                            self.out.push(']');
                            return Ok(());
                        }
                        self.next_ch();
                        if self.peek() == Some('\\')
                            && matches!(self.src[self.pos + 1..].chars().next(), Some('p' | 'P'))
                        {
                            return Err(self.err("category escape in range"));
                        }
                        let hi = self.parse_cc_char()?;
                        if lo > hi {
                            return Err(self.err("reversed char range"));
                        }
                        self.out.push('-');
                        self.emit_cc_char(hi);
                    }
                    n += 1;
                }
            }
        }
        Err(self.err("unclosed '['"))
    }

    fn parse_single_char_esc(&mut self) -> Result<char, RegexError> {
        self.next_ch();
        match self.next_ch() {
            Some('n') => Ok('\n'),
            Some('r') => Ok('\r'),
            Some('t') => Ok('\t'),
            Some(c) if r"\|.-^?*+{}()[]".contains(c) => Ok(c),
            _ => Err(self.err("invalid escape")),
        }
    }

    fn parse_escape(&mut self) -> Result<(), RegexError> {
        const CATS: &str = "L Lu Ll Lt Lm Lo M Mn Mc Me N Nd Nl No P Pc Pd Ps Pe Pi Pf Po Z Zs Zl Zp S Sm Sc Sk So C Cc Cf Co Cn";
        if matches!(self.src[self.pos + 1..].chars().next(), Some('p' | 'P')) {
            self.next_ch();
            let p = self.next_ch().unwrap();
            if self.next_ch() != Some('{') {
                return Err(self.err("expected '{'"));
            }
            let s = self.pos;
            while self.peek().is_some_and(|c| c != '}') {
                self.next_ch();
            }
            let cat = &self.src[s..self.pos];
            if self.next_ch() != Some('}') || !CATS.split(' ').any(|x| x == cat) {
                return Err(self.err("invalid Unicode category"));
            }
            let _ = write!(self.out, "\\{p}{{{cat}}}");
            return Ok(());
        }
        let c = self.parse_single_char_esc()?;
        match c {
            '\n' => self.out.push_str(r"\n"),
            '\r' => self.out.push_str(r"\r"),
            '\t' => self.out.push_str(r"\t"),
            _ => self.esc(c),
        }
        Ok(())
    }
}

/// Registry of built-in and caller-supplied Grok pattern fragments (`%{FRAG:name:type}`).
#[derive(Debug, Clone)]
pub struct GrokRegistry {
    custom: BTreeMap<String, String>,
    max_depth: usize,
    max_output_bytes: usize,
}

impl Default for GrokRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl GrokRegistry {
    /// Creates a registry using the standard built-in Grok fragments with default caps.
    #[must_use]
    pub fn new() -> Self {
        Self {
            custom: BTreeMap::new(),
            max_depth: DEFAULT_GROK_MAX_DEPTH,
            max_output_bytes: DEFAULT_GROK_MAX_OUTPUT_BYTES,
        }
    }
    /// Registers or overrides a custom Grok fragment definition.
    pub fn add_fragment(&mut self, name: impl Into<String>, pattern: impl Into<String>) {
        self.custom.insert(name.into(), pattern.into());
    }
    /// Configures maximum expansion recursion depth.
    pub fn set_max_depth(&mut self, max_depth: usize) {
        self.max_depth = max_depth;
    }
    /// Configures maximum expanded regex pattern length in bytes.
    pub fn set_max_output_bytes(&mut self, max_output_bytes: usize) {
        self.max_output_bytes = max_output_bytes;
    }
    /// Expands `pattern` into a standard regex pattern + typed capture metadata.
    pub fn expand(&self, pattern: &str) -> Result<ExpandedGrok, GrokError> {
        let lk = |n: &str| self.custom.get(n).map(String::as_str);
        expand_grok_pattern(pattern, &lk, self.max_depth, self.max_output_bytes)
    }
    /// Expands and compiles a Grok pattern onto a linear-time [`CompiledRegex`].
    pub fn compile(&self, pattern: &str, opts: &RegexOptions) -> Result<CompiledGrok, RegexError> {
        let exp = self.expand(pattern)?;
        let regex = CompiledRegex::compile(&exp.pattern, opts)?;
        Ok(CompiledGrok {
            regex,
            captures: exp.captures,
            expanded_pattern: exp.pattern,
        })
    }
}

/// Compiled Grok matcher pairing a linear-time [`CompiledRegex`] with typed capture descriptors.
#[derive(Debug)]
pub struct CompiledGrok {
    /// Underlying linear-time compiled regex.
    pub regex: CompiledRegex,
    /// Named and typed captures discovered during Grok expansion.
    pub captures: Vec<GrokCapture>,
    /// Final expanded regular expression pattern.
    pub expanded_pattern: String,
}

impl CompiledGrok {
    /// Matches `hay` and returns `(field_name, byte_slice)` pairs for matched Grok captures.
    pub fn match_fields<'a>(
        &self,
        hay: &'a [u8],
        sc: &mut RegexScratch,
    ) -> Option<Vec<(&str, &'a [u8])>> {
        let mut raw = Vec::new();
        if !self.regex.captures_at(hay, 0, false, sc, &mut raw) {
            return None;
        }
        Some(
            self.captures
                .iter()
                .filter_map(|cap| {
                    let (lo, hi) = (*raw.get(self.regex.group_name_index(&cap.name)?)?)?;
                    Some((cap.name.as_str(), &hay[lo..hi]))
                })
                .collect(),
        )
    }
}
