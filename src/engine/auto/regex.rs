//! Linear-time `no_std + alloc` regex engine (`regex-automata`, zero `meta::Regex` spin-locks):
//! 128 KiB dense DFA -> lazy hybrid DFA -> `onepass`/PikeVM, SIMD prefilter, LRU cache, RFC 9485, Grok.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use regex_automata::dfa::{Automaton, dense, onepass};
use regex_automata::hybrid;
use regex_automata::nfa::thompson::{
    self,
    pikevm::{self, PikeVM},
};
use regex_automata::util::{captures::Captures, prefilter::Prefilter, syntax};
use regex_automata::{Anchored, Input, MatchKind, PatternID, Span};

use crate::host::{Executor, IoError, ReadAt, SyncLock};
use crate::ir::auto::{
    DEFAULT_GROK_MAX_DEPTH, DEFAULT_GROK_MAX_OUTPUT_BYTES, ExpandedGrok, GrokCapture, GrokError,
    RegexSpec, expand_grok_pattern,
};

/// Default dense DFA memory ceiling (`128 KiB`) before falling back to lazy `hybrid::dfa::DFA`.
pub(crate) const DEFAULT_DENSE_DFA_LIMIT: usize = 128 * 1024;
/// Default lazy hybrid DFA cache capacity (`256 KiB`) per caller-owned [`RegexScratch`].
pub(crate) const DEFAULT_HYBRID_CACHE_CAPACITY: usize = 256 * 1024;
/// Default one-pass capture DFA memory ceiling (`128 KiB`).
pub(crate) const DEFAULT_ONEPASS_LIMIT: usize = 128 * 1024;
/// Default Thompson NFA memory ceiling (`2 MiB`).
pub(crate) const DEFAULT_NFA_SIZE_LIMIT: usize = 2 * 1024 * 1024;
/// Default capacity of [`RegexCache`] (`100` compiled patterns).
pub(crate) const DEFAULT_REGEX_CACHE_CAPACITY: usize = 100;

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
    pub(crate) fn from_spec(s: &RegexSpec) -> Self {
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
impl core::error::Error for RegexError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Grok(e) => Some(e),
            _ => None,
        }
    }
}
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
    inner_prefilter: Option<Prefilter>,
    matches_empty: bool,
    backend: RegexBackendKind,
    capture_backend: CaptureBackendKind,
}

fn push_nfa_succs(states: &[thompson::State], u: usize, out: &mut Vec<usize>) {
    match &states[u] {
        thompson::State::ByteRange { trans } => out.push(trans.next.as_usize()),
        thompson::State::Sparse(sp) => {
            out.extend(sp.transitions.iter().map(|t| t.next.as_usize()));
        }
        thompson::State::Dense(dn) => {
            for &nx in &dn.transitions {
                let v = nx.as_usize();
                if !matches!(states[v], thompson::State::Fail) && !out.contains(&v) {
                    out.push(v);
                }
            }
        }
        thompson::State::Look { next, .. } | thompson::State::Capture { next, .. } => {
            out.push(next.as_usize());
        }
        thompson::State::BinaryUnion { alt1, alt2 } => {
            out.push(alt2.as_usize());
            out.push(alt1.as_usize());
        }
        thompson::State::Union { alternates } => {
            out.extend(alternates.iter().rev().map(|s| s.as_usize()));
        }
        thompson::State::Fail | thompson::State::Match { .. } => {}
    }
}

/// Extracts the longest required byte literal (`>= 3` bytes, no `\n`) from the compiled Thompson
/// NFA using dominators of `Match` from `start_anchored()`. Because the NFA is built from the
/// parsed HIR, all escapes (`\xHH`, `\uHHHH`, `\UHHHHHHHH`, `\pX`, `\PX`), flags (`(?i)`, `(?x)`),
/// character classes, and alternations are already resolved. Used to accelerate
/// [`CompiledRegex::count_matching_lines`] and [`CompiledRegex::for_each_matching_line`].
fn extract_required_inner_literal(
    nfa: &thompson::NFA,
    has_prefix_prefilter: bool,
) -> Option<Prefilter> {
    const MAX_NFA_STATES: usize = 4096;
    const UNDEF: usize = usize::MAX;

    let states = nfa.states();
    let n_states = states.len();
    if n_states == 0 || n_states > MAX_NFA_STATES {
        return None;
    }
    let start = nfa.start_anchored().as_usize();

    // 1. Iterative postorder DFS from `start_anchored()` -> reverse postorder (`rpo`).
    let mut visited = alloc::vec![false; n_states];
    let mut rpo = Vec::new();
    let mut stack = alloc::vec![(start, false)];
    let mut succs = Vec::new();
    while let Some((u, expanded)) = stack.pop() {
        if expanded {
            rpo.push(u);
            continue;
        }
        if visited[u] {
            continue;
        }
        visited[u] = true;
        stack.push((u, true));
        succs.clear();
        push_nfa_succs(states, u, &mut succs);
        for &v in &succs {
            if !visited[v] && !matches!(states[v], thompson::State::Fail) {
                stack.push((v, false));
            }
        }
    }
    rpo.reverse();
    let m = rpo.len();
    let mut rpo_idx = alloc::vec![UNDEF; n_states];
    for (ri, &sid) in rpo.iter().enumerate() {
        rpo_idx[sid] = ri;
    }

    // 2. Build predecessor lists in RPO space with virtual sink `m` fed by all reachable `Match`es.
    let mut preds: Vec<Vec<usize>> = (0..=m).map(|_| Vec::new()).collect();
    for (ri, &sid) in rpo.iter().enumerate() {
        if matches!(states[sid], thompson::State::Match { .. }) {
            preds[m].push(ri);
        } else {
            succs.clear();
            push_nfa_succs(states, sid, &mut succs);
            for &nx in &succs {
                let nri = rpo_idx[nx];
                if nri != UNDEF {
                    preds[nri].push(ri);
                }
            }
        }
    }
    if preds[m].is_empty() {
        return None;
    }

    // 3. Cooper-Harvey-Kennedy iterative immediate dominators.
    let mut idom = alloc::vec![UNDEF; m + 1];
    idom[0] = 0;
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
        while a != b {
            while a > b {
                a = idom[a];
            }
            while b > a {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for v in 1..=m {
            let mut new_idom = UNDEF;
            for &p in &preds[v] {
                if idom[p] != UNDEF {
                    new_idom = if new_idom == UNDEF {
                        p
                    } else {
                        intersect(p, new_idom, &idom)
                    };
                }
            }
            if new_idom != UNDEF && idom[v] != new_idom {
                idom[v] = new_idom;
                changed = true;
            }
        }
    }

    // 4. Collect dominators of the virtual sink in forward order (`start_anchored` -> `Match`).
    let mut doms = Vec::new();
    let mut cur_r = idom[m];
    while cur_r != UNDEF {
        doms.push(rpo[cur_r]);
        if cur_r == 0 {
            break;
        }
        cur_r = idom[cur_r];
    }
    doms.reverse();

    // 5. Follow forced deterministic single-byte chains from each dominator (splitting on `\n`).
    //    Track whether the best chain begins right at `start_anchored()` (skipping only Look/Capture),
    //    in which case `Prefilter::from_hir_prefix` already covers the exact required prefix.
    let mut prefix_start = start;
    let mut psteps = 0usize;
    while psteps < n_states {
        psteps += 1;
        match &states[prefix_start] {
            thompson::State::Capture { next, .. } | thompson::State::Look { next, .. } => {
                prefix_start = next.as_usize();
            }
            _ => break,
        }
    }
    let mut consumed = alloc::vec![false; n_states];
    let mut cur = Vec::new();
    let mut best = Vec::new();
    let mut best_is_prefix = false;
    for &dom_sid in &doms {
        if consumed[dom_sid] {
            continue;
        }
        let thompson::State::ByteRange { trans } = &states[dom_sid] else {
            continue;
        };
        if trans.start != trans.end || trans.start == b'\n' {
            continue;
        }
        cur.clear();
        let mut s = dom_sid;
        let mut steps = 0usize;
        while steps < n_states {
            steps += 1;
            match &states[s] {
                thompson::State::ByteRange { trans }
                    if trans.start == trans.end && trans.start != b'\n' =>
                {
                    if consumed[s] {
                        break;
                    }
                    consumed[s] = true;
                    cur.push(trans.start);
                    s = trans.next.as_usize();
                }
                thompson::State::Capture { next, .. } | thompson::State::Look { next, .. } => {
                    s = next.as_usize();
                }
                _ => break,
            }
        }
        if cur.len() > best.len() {
            best.clear();
            best.extend_from_slice(&cur);
            best_is_prefix = dom_sid == prefix_start;
        }
    }
    if best.len() < 3 || (best_is_prefix && has_prefix_prefilter) {
        return None;
    }
    Prefilter::new(MatchKind::LeftmostFirst, &[best.as_slice()])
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
        let inner_prefilter = extract_required_inner_literal(&nfa, pre.is_some());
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
        let matches_empty = {
            let inp = Input::new(b"").earliest(true);
            match &fwd {
                Some(DfaTier::Dense(d)) => d.try_search_fwd(&inp).map_or_else(
                    |_| pikevm.is_match(&mut pikevm.create_cache(), inp),
                    |m| m.is_some(),
                ),
                _ => pikevm.is_match(&mut pikevm.create_cache(), inp),
            }
        };
        Ok(Self {
            owner,
            fwd,
            rev,
            onepass,
            pikevm,
            prefilter: pre,
            inner_prefilter,
            matches_empty,
            backend,
            capture_backend,
        })
    }

    /// Default chunk size (`64 KiB`) for streaming [`ReadAt`] line scans.
    pub const READ_AT_CHUNK_BYTES: usize = 64 * 1024;
    /// Default tail overlap (`4 KiB`) for snapped [`ReadAt`] chunk scans.
    pub const READ_AT_OVERLAP_BYTES: usize = 4 * 1024;
    /// Maximum buffered bytes for one line-snapped `ReadAt` chunk or streamed line (`64 MiB`).
    pub const READ_AT_MAX_LINE_BYTES: usize = 64 * 1024 * 1024;

    /// Creates a lazy [`RegexScratch`] whose per-engine caches allocate only on first use.
    #[must_use]
    pub fn new_scratch(&self) -> RegexScratch {
        RegexScratch::new()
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
        self.is_match_from(hay, 0, sc)
    }

    #[inline(always)]
    fn is_match_from(&self, hay: &[u8], start: usize, sc: &mut RegexScratch) -> bool {
        let inp = Input::new(hay).span(start..hay.len()).earliest(true);
        Self::try_dfa(self.owner, &self.fwd, &mut sc.fwd_hybrid, &inp, false).map_or_else(
            |()| self.pikevm.is_match(self.pv_cache(sc), inp),
            |m| m.is_some(),
        )
    }

    /// Invokes `f` on each `\n`-delimited line in `buf` matching this regex with exact parity
    /// against line-by-line [`Self::is_match`], using SIMD literal prefilters to jump directly to
    /// candidate lines (`memrchr`/`memchr` for line bounds only on prefilter hits).
    ///
    /// Stops immediately and propagates the error if `f` returns `Err(e)`.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by `f`.
    pub fn for_each_matching_line<E>(
        &self,
        buf: &[u8],
        scratch: &mut RegexScratch,
        mut f: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        if buf.is_empty() {
            return Ok(());
        }
        let pre_choice = match (self.inner_prefilter.as_ref(), self.prefilter.as_ref()) {
            (Some(p), _) => Some((p, false)),
            (None, Some(p)) => Some((p, true)),
            (None, None) => None,
        };
        if let Some((pre, is_prefix)) = pre_choice
            && !self.matches_empty
        {
            let mut pos = 0usize;
            while pos < buf.len() {
                let Some(span) = pre.find(buf, Span::from(pos..buf.len())) else {
                    break;
                };
                let line_start =
                    memchr::memrchr(b'\n', &buf[pos..span.start]).map_or(pos, |r| pos + r + 1);
                let line_end =
                    memchr::memchr(b'\n', &buf[span.start..]).map_or(buf.len(), |r| span.start + r);
                let line = &buf[line_start..line_end];
                let verify_start = if is_prefix {
                    span.start - line_start
                } else {
                    0
                };
                if self.is_match_from(line, verify_start, scratch) {
                    f(line)?;
                }
                if line_end == buf.len() {
                    break;
                }
                pos = line_end + 1;
            }
            return Ok(());
        }
        let mut pos = 0usize;
        while pos < buf.len() {
            let nl = memchr::memchr(b'\n', &buf[pos..]).map_or(buf.len(), |r| pos + r);
            let line = &buf[pos..nl];
            if self.is_match(line, scratch) {
                f(line)?;
            }
            if nl == buf.len() {
                break;
            }
            pos = nl + 1;
        }
        Ok(())
    }

    /// Counts `\n`-delimited lines in `buf` matching this regex with exact parity against
    /// line-by-line [`Self::is_match`], using SIMD literal prefilters to jump directly to
    /// candidate lines (`memrchr`/`memchr` for line bounds only on prefilter hits).
    pub fn count_matching_lines(&self, buf: &[u8], scratch: &mut RegexScratch) -> usize {
        let mut count = 0usize;
        let _ = self.for_each_matching_line::<core::convert::Infallible>(buf, scratch, |_| {
            count += 1;
            Ok(())
        });
        count
    }

    /// Reads and line-snaps the chunk owning every line starting in `[start, end)` from `reader`
    /// using a `4 KiB` initial overhang and doubling growth capped at [`Self::READ_AT_MAX_LINE_BYTES`].
    ///
    /// Returns `Ok(None)` when a single line started before `start` spans all of `[start, end)`.
    ///
    /// # Errors
    ///
    /// Returns [`IoError`] on `ReadAt` failure or allocation/line-cap OOM.
    pub fn read_at_line_chunk<'a>(
        reader: &'a dyn ReadAt,
        start: u64,
        end: u64,
        buf: &'a mut Vec<u8>,
    ) -> Result<Option<&'a [u8]>, IoError> {
        if let Some(full) = reader.as_slice() {
            return Ok(
                crate::io::snap_line_chunk_slice(full, start, end)?.map(|sp| {
                    let base = sp.read_base as usize;
                    &full[base + sp.start..base + sp.end]
                }),
            );
        }
        Ok(crate::io::read_line_snapped_chunk(
            reader,
            start,
            end,
            Self::READ_AT_OVERLAP_BYTES,
            Self::READ_AT_MAX_LINE_BYTES,
            buf,
            |_| Ok(()),
            core::convert::identity,
        )?
        .map(|sp| &buf[sp.start..sp.end]))
    }

    /// Streams `\n`-delimited lines from `reader` in bounded `64 KiB` chunks (growing only for
    /// lines exceeding `64 KiB`) and invokes `f` on every matching line with exact parity against
    /// [`Self::for_each_matching_line`].
    ///
    /// # Errors
    ///
    /// Returns `Err(IoError)` on `ReadAt` failure/OOM, or `Ok(Err(e))` if `f` returns `Err(e)`.
    pub fn for_each_matching_line_read_at<E>(
        &self,
        reader: &dyn ReadAt,
        scratch: &mut RegexScratch,
        mut f: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<Result<(), E>, IoError> {
        if let Some(full) = reader.as_slice() {
            return Ok(self.for_each_matching_line(full, scratch, f));
        }
        let file_len = reader.len();
        if file_len == 0 {
            return Ok(Ok(()));
        }
        let init_cap = usize::try_from(file_len)
            .unwrap_or(Self::READ_AT_CHUNK_BYTES)
            .clamp(1, Self::READ_AT_CHUNK_BYTES);
        let mut buf = Vec::new();
        buf.try_reserve_exact(init_cap)
            .map_err(|_| IoError::OutOfMemory)?;
        buf.resize(init_cap, 0);
        let (mut offset, mut filled) = (0u64, 0usize);
        while offset < file_len {
            if filled == buf.len() {
                if buf.len() >= Self::READ_AT_MAX_LINE_BYTES {
                    return Err(IoError::OutOfMemory);
                }
                let extra = buf.len().max(Self::READ_AT_OVERLAP_BYTES);
                let new_len = buf
                    .len()
                    .checked_add(extra)
                    .ok_or(IoError::OutOfMemory)?
                    .min(Self::READ_AT_MAX_LINE_BYTES);
                buf.try_reserve(new_len - buf.len())
                    .map_err(|_| IoError::OutOfMemory)?;
                buf.resize(new_len, 0);
            }
            let want =
                (buf.len() - filled).min(usize::try_from(file_len - offset).unwrap_or(usize::MAX));
            let n = reader.read_at(offset, &mut buf[filled..filled + want])?;
            if n == 0 {
                break;
            }
            offset += n as u64;
            filled += n;
            if let Some(last_nl) = memchr::memrchr(b'\n', &buf[..filled]) {
                let cut = last_nl + 1;
                if let Err(e) = self.for_each_matching_line(&buf[..cut], scratch, &mut f) {
                    return Ok(Err(e));
                }
                buf.copy_within(cut..filled, 0);
                filled -= cut;
                if buf.len() > Self::READ_AT_CHUNK_BYTES * 4 && filled <= Self::READ_AT_CHUNK_BYTES
                {
                    buf.truncate(Self::READ_AT_CHUNK_BYTES);
                    buf.shrink_to_fit();
                }
            }
        }
        if filled > 0
            && let Err(e) = self.for_each_matching_line(&buf[..filled], scratch, &mut f)
        {
            return Ok(Err(e));
        }
        Ok(Ok(()))
    }

    /// Counts matching `\n`-delimited lines in `reader` using bounded `64 KiB` streaming reads.
    ///
    /// # Errors
    ///
    /// Returns [`IoError`] on `ReadAt` failure or allocation OOM.
    pub fn count_matching_lines_read_at(
        &self,
        reader: &dyn ReadAt,
        scratch: &mut RegexScratch,
    ) -> Result<usize, IoError> {
        let mut count = 0usize;
        let _ = self.for_each_matching_line_read_at::<core::convert::Infallible>(
            reader,
            scratch,
            |_| {
                count += 1;
                Ok(())
            },
        )?;
        Ok(count)
    }

    /// Counts matching `\n`-delimited lines in `reader` in parallel across `exec` using `64 KiB`
    /// line-snapped chunks with `4 KiB` tail overlap (`<= 68 KiB` working buffer per worker).
    ///
    /// # Errors
    ///
    /// Returns [`IoError`] on `ReadAt` failure or allocation OOM.
    pub fn count_matching_lines_read_at_parallel(
        &self,
        reader: &dyn ReadAt,
        exec: &dyn Executor,
    ) -> Result<usize, IoError> {
        let file_len = reader.len();
        if file_len == 0 {
            return Ok(0);
        }
        let chunk_bytes = Self::READ_AT_CHUNK_BYTES as u64;
        if exec.parallelism() <= 1 || file_len <= chunk_bytes {
            let mut sc = self.new_scratch();
            return self.count_matching_lines_read_at(reader, &mut sc);
        }
        let num_chunks =
            usize::try_from(file_len.div_ceil(chunk_bytes)).map_err(|_| IoError::OutOfMemory)?;
        let workers = exec.parallelism().min(num_chunks.max(1));
        let next_chunk = AtomicUsize::new(0);
        let total = AtomicUsize::new(0);
        let first_err: SyncLock<Option<IoError>> = SyncLock::new(None);
        let max_keep_cap = (Self::READ_AT_CHUNK_BYTES + Self::READ_AT_OVERLAP_BYTES + 1) * 4;
        exec.run_parallel(workers, &|_, _| {
            let mut sc = self.new_scratch();
            let mut buf = Vec::new();
            let mut local = 0usize;
            loop {
                let idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                if idx >= num_chunks {
                    break;
                }
                let start = (idx as u64).saturating_mul(chunk_bytes);
                let end = start.saturating_add(chunk_bytes).min(file_len);
                match Self::read_at_line_chunk(reader, start, end, &mut buf) {
                    Ok(Some(slice)) => local += self.count_matching_lines(slice, &mut sc),
                    Ok(None) => {}
                    Err(e) => {
                        first_err.with(|slot| {
                            if slot.is_none() {
                                *slot = Some(e);
                            }
                        });
                        next_chunk.store(num_chunks, Ordering::Relaxed);
                        break;
                    }
                }
                if buf.capacity() > max_keep_cap {
                    buf = Vec::new();
                }
            }
            total.fetch_add(local, Ordering::Relaxed);
        });
        if let Some(err) = first_err.into_inner() {
            return Err(err);
        }
        Ok(total.load(Ordering::Relaxed))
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

fn parse_iregexp_inner(pattern: &str, enforce_quant_cap: bool) -> Result<String, RegexError> {
    crate::engine::iregexp_syntax::parse_iregexp(pattern, enforce_quant_cap).map_err(|e| match e {
        crate::engine::iregexp_syntax::IRegexpSyntaxError::Invalid(pos, msg) => {
            RegexError::InvalidIRegexp(pos, msg)
        }
        crate::engine::iregexp_syntax::IRegexpSyntaxError::QuantLimit => {
            RegexError::CompileLimit(String::from("quantifier exceeds expansion cap"))
        }
    })
}

/// Validates `pattern` against RFC 9485 I-Regexp ABNF and translates it to `regex-automata` syntax.
pub(crate) fn validate_and_translate_iregexp(pattern: &str) -> Result<String, RegexError> {
    parse_iregexp_inner(pattern, true)
}

/// Returns `true` iff `pattern` conforms strictly to RFC 9485 I-Regexp.
#[must_use]
pub fn is_valid_iregexp(pattern: &str) -> bool {
    parse_iregexp_inner(pattern, false).is_ok()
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

#[cfg(test)]
mod tests {
    use super::*;

    fn line_by_line_count(re: &CompiledRegex, buf: &[u8]) -> usize {
        let mut sc = re.new_scratch();
        let (mut cnt, mut p) = (0usize, 0usize);
        while p < buf.len() {
            let nl = memchr::memchr(b'\n', &buf[p..]).map_or(buf.len(), |r| p + r);
            if re.is_match(&buf[p..nl], &mut sc) {
                cnt += 1;
            }
            p = (nl + 1).min(buf.len());
        }
        cnt
    }

    #[test]
    fn count_matching_lines_matches_line_by_line_is_match_all_edge_cases() {
        let corpora: &[&[u8]] = &[
            b"",
            b"\n",
            b"\n\n",
            b"foo",
            b"foo\n",
            b"foo\r\nbar\r\nfoo\r\n",
            b"alpha\n\"GET /api/v2/checkout/42 HTTP/1.1\" 502 \n\"POST /api/v2/checkout/7 HTTP/1.1\" 200 \n\"PUT /api/v2/checkout/9 HTTP/1.1\" 504 ",
            b"abc\ndef\r\n\n12345\nERROR-1\nerror-2\nab?cdef\nacdef\nabcdef\n",
        ];
        let specs: &[(&str, RegexOptions)] = &[
            (
                r#""[A-Z]+ /api/v2/checkout/[0-9]+ HTTP/1\.1" 50[0234] "#,
                RegexOptions::default(),
            ),
            (r"^$", RegexOptions::default()),
            (r"a*", RegexOptions::default()),
            (r"foo$", RegexOptions::default()),
            (r"foo\r?$", RegexOptions::default()),
            (r"foo|bar", RegexOptions::default()),
            (r"ab?cdef", RegexOptions::default()),
            (r"a{0,2}cdef", RegexOptions::default()),
            (r"[0-9]{3}", RegexOptions::default()),
            (
                r"error-[0-9]",
                RegexOptions {
                    case_insensitive: true,
                    ..RegexOptions::default()
                },
            ),
            (r"(?i)error-[0-9]", RegexOptions::default()),
            (r"foo\x20bar", RegexOptions::default()),
            (r"\x41bc", RegexOptions::default()),
            (r"\u0041bc", RegexOptions::default()),
            (r"\U00000041bc", RegexOptions::default()),
            (
                r"\pLabc",
                RegexOptions {
                    unicode: true,
                    ..RegexOptions::default()
                },
            ),
            (
                r"\PNabc",
                RegexOptions {
                    unicode: true,
                    ..RegexOptions::default()
                },
            ),
            (r"(?i)foo\x20bar", RegexOptions::default()),
            (r"(?i)foo(?-i)bar", RegexOptions::default()),
        ];
        let active_specs = if cfg!(miri) { &specs[1..3] } else { specs };
        let active_corpora = if cfg!(miri) { &corpora[..4] } else { corpora };
        for (pat, opts) in active_specs {
            if cfg!(miri) && opts.unicode {
                continue;
            }
            let re = CompiledRegex::compile(pat, opts).unwrap();
            let mut sc = re.new_scratch();
            for &buf in active_corpora {
                let got = re.count_matching_lines(buf, &mut sc);
                let want = line_by_line_count(&re, buf);
                assert_eq!(got, want, "parity mismatch for pat={pat:?}, buf={buf:?}");
            }
        }
    }

    #[test]
    fn count_matching_lines_escapes_and_case_insensitivity() {
        let cases: &[(&str, RegexOptions, &[u8], usize)] = &[
            (
                r"foo\x20bar",
                RegexOptions::default(),
                b"foo bar\nfoo20bar\n",
                1,
            ),
            (r"\x41bc", RegexOptions::default(), b"Abc\n41bc\n", 1),
            (r"\u0041bc", RegexOptions::default(), b"Abc\n0041bc\n", 1),
            (
                r"\U00000041bc",
                RegexOptions::default(),
                b"Abc\n00000041bc\n",
                1,
            ),
            (
                r"\pLabc",
                RegexOptions {
                    unicode: true,
                    ..RegexOptions::default()
                },
                b"xabc\n1abc\nLabc\n",
                2,
            ),
            (
                r"\PNabc",
                RegexOptions {
                    unicode: true,
                    ..RegexOptions::default()
                },
                b"xabc\n1abc\nNabc\n",
                2,
            ),
            (
                r"(?i)foo\x20bar",
                RegexOptions::default(),
                b"FOO BAR\nfoo bar\nfoo20bar\n",
                2,
            ),
            (
                r"foo\x20bar",
                RegexOptions {
                    case_insensitive: true,
                    ..RegexOptions::default()
                },
                b"FOO BAR\nFoo Bar\n",
                2,
            ),
            (
                r"(?i)foo(?-i)bar",
                RegexOptions::default(),
                b"FOObar\nFOOBAR\nfoobar\n",
                2,
            ),
        ];
        let active_cases = if cfg!(miri) { &cases[..2] } else { cases };
        for (pat, opts, buf, want) in active_cases {
            if cfg!(miri) && opts.unicode {
                continue;
            }
            let re = CompiledRegex::compile(pat, opts).unwrap();
            let mut sc = re.new_scratch();
            let got = re.count_matching_lines(buf, &mut sc);
            assert_eq!(got, *want, "count mismatch for pat={pat:?}");
            assert_eq!(got, line_by_line_count(&re, buf));
        }
    }

    #[test]
    fn regex_error_source_delegates_grok() {
        let grok_err = RegexError::Grok(GrokError::UnknownFragment(0, String::from("NO_SUCH_PAT")));
        assert!(core::error::Error::source(&grok_err).is_some());

        let syntax_err = RegexError::Syntax(String::from("unclosed group"));
        assert!(core::error::Error::source(&syntax_err).is_none());
    }

    struct NonSliceReadAt {
        data: Vec<u8>,
        max_step: usize,
    }

    impl ReadAt for NonSliceReadAt {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
            let off = usize::try_from(offset).unwrap_or(self.data.len());
            if off >= self.data.len() || buf.is_empty() {
                return Ok(0);
            }
            let n = (self.data.len() - off).min(buf.len()).min(self.max_step);
            buf[..n].copy_from_slice(&self.data[off..off + n]);
            Ok(n)
        }
        fn read_exact_at(&self, offset: u64, mut buf: &mut [u8]) -> Result<(), IoError> {
            let mut off = offset;
            while !buf.is_empty() {
                let n = self.read_at(off, buf)?;
                if n == 0 {
                    return Err(IoError::UnexpectedEof);
                }
                off += n as u64;
                buf = &mut buf[n..];
            }
            Ok(())
        }
    }

    struct SimParallelExec(usize);
    impl Executor for SimParallelExec {
        fn parallelism(&self) -> usize {
            self.0
        }
        fn run_parallel(&self, workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
            let active = workers.clamp(1, self.0);
            for wid in 0..active {
                task(wid, active);
            }
        }
    }

    #[test]
    fn new_scratch_is_lazy_on_line_scan() {
        let opts = RegexOptions {
            dense_dfa_limit: 64,
            ..RegexOptions::default()
        };
        let re = CompiledRegex::compile(r"([a-z]+)-([0-9]{2,4})-(foo|bar)", &opts).unwrap();
        let mut sc = re.new_scratch();
        assert!(sc.fwd_hybrid.0.is_none());
        assert!(sc.rev_hybrid.0.is_none());
        assert!(sc.onepass.0.is_none());
        assert!(sc.pikevm.0.is_none());
        assert_eq!(re.count_matching_lines(b"abc-123-foo\nzzz\n", &mut sc), 1);
        assert!(sc.rev_hybrid.0.is_none());
        assert!(sc.onepass.0.is_none());
    }

    #[test]
    fn read_at_line_scan_and_parallel_boundary_long_line_crlf_parity() {
        let mut corpus = Vec::new();
        // Leading empty lines + CRLF lines + boundary lines around 64 KiB + 150 KiB mega-line.
        corpus.extend_from_slice(b"\n\r\nmatch-0\r\nplain\n");
        let filler_target = if cfg!(miri) {
            256
        } else {
            CompiledRegex::READ_AT_CHUNK_BYTES - 10
        };
        while corpus.len() < filler_target {
            corpus.extend_from_slice(b"filler-line-without-hit\n");
        }
        corpus.extend_from_slice(b"boundary-match-1\n");
        corpus.extend_from_slice(b"boundary-match-2\r\n");
        // Mega line > 2 * 64 KiB with hit near the end (spans multiple 64 KiB chunks).
        let mega_pad = if cfg!(miri) {
            128
        } else {
            CompiledRegex::READ_AT_CHUNK_BYTES * 2 + 5000
        };
        corpus.resize(corpus.len() + mega_pad, b'x');
        corpus.extend_from_slice(b"mega-match-3\n");
        // Another hit immediately after the mega line, plus trailing line without '\n'.
        corpus.extend_from_slice(b"after-mega-match-4\ntail-match-5");

        let reader = NonSliceReadAt {
            data: corpus.clone(),
            max_step: if cfg!(miri) { 61 } else { 4093 },
        };
        let exec = SimParallelExec(4);
        let pats: &[&str] = if cfg!(miri) {
            &[r"match-[0-9]", r"^$"]
        } else {
            &[r"match-[0-9]", r"^$", r"a*", r"match-[0-9]\r?$"]
        };
        for &pat in pats {
            let re = CompiledRegex::compile(pat, &RegexOptions::default()).unwrap();
            let mut sc_mem = re.new_scratch();
            let mut sc_ra = re.new_scratch();
            let mut want = Vec::new();
            re.for_each_matching_line::<core::convert::Infallible>(&corpus, &mut sc_mem, |l| {
                want.push(l.to_vec());
                Ok(())
            })
            .unwrap();
            let mut got = Vec::new();
            re.for_each_matching_line_read_at::<core::convert::Infallible>(
                &reader,
                &mut sc_ra,
                |l| {
                    got.push(l.to_vec());
                    Ok(())
                },
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                got, want,
                "for_each_matching_line_read_at mismatch for {pat}"
            );
            assert_eq!(
                re.count_matching_lines_read_at(&reader, &mut sc_ra)
                    .unwrap(),
                want.len(),
                "count_matching_lines_read_at mismatch for {pat}"
            );
            assert_eq!(
                re.count_matching_lines_read_at_parallel(&reader, &exec)
                    .unwrap(),
                want.len(),
                "count_matching_lines_read_at_parallel mismatch for {pat}"
            );
        }
    }

    #[test]
    fn read_at_line_chunk_handles_concurrent_truncation_without_panic() {
        struct TruncatedReadAt {
            reported_len: u64,
            actual: Vec<u8>,
        }
        impl ReadAt for TruncatedReadAt {
            fn len(&self) -> u64 {
                self.reported_len
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
                let off = usize::try_from(offset).unwrap_or(self.actual.len());
                if off >= self.actual.len() || buf.is_empty() {
                    return Ok(0);
                }
                let n = (self.actual.len() - off).min(buf.len());
                buf[..n].copy_from_slice(&self.actual[off..off + n]);
                Ok(n)
            }
            fn read_exact_at(&self, _offset: u64, _buf: &mut [u8]) -> Result<(), IoError> {
                Err(IoError::UnexpectedEof)
            }
        }

        // Case 1: 0-byte read when start > 0 (previously panicked on &buf[1..0]).
        let mut buf = Vec::new();
        let zero = TruncatedReadAt {
            reported_len: 1000,
            actual: Vec::new(),
        };
        assert_eq!(
            CompiledRegex::read_at_line_chunk(&zero, 500, 1000, &mut buf).unwrap(),
            None
        );
        // Case 2: 1-byte read at read_base = start - 1.
        let one_nl = TruncatedReadAt {
            reported_len: 1000,
            actual: alloc::vec![b'\n'; 500],
        };
        assert_eq!(
            CompiledRegex::read_at_line_chunk(&one_nl, 500, 1000, &mut buf).unwrap(),
            None
        );
        // Case 3: partial read shorter than chunk window [501, 800) with newline inside.
        let mut partial_data = alloc::vec![b'a'; 500];
        partial_data.extend_from_slice(b"\nhello\nrest");
        let partial = TruncatedReadAt {
            reported_len: 2000,
            actual: partial_data,
        };
        assert_eq!(
            CompiledRegex::read_at_line_chunk(&partial, 501, 800, &mut buf).unwrap(),
            Some(&b"hello\nrest"[..])
        );
    }
}
