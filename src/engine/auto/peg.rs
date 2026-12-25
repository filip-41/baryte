//! Cut-bounded LPEG bytecode VM with fixed 256 KiB sliding-window Packrat cache, 2-phase
//! cut-reset diagnostic replay, L1 16-byte `CapSlot` tape, and `VectorBatch` + `TreeTape` sinks.

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::host::CancelToken;
use crate::ir::auto::{
    CharClass, CoerceKind, ConstVal, MAX_MEMO_SLOTS, PegInstr, PegProgram, UNNAMED_FIELD,
};
use crate::model::columnar::MorselSource;
use crate::model::columnar::parse_num::{
    parse_bool_word, parse_date32_ymd, parse_f64_fast, parse_i64_fast, parse_timestamp64_iso8601,
};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, ColumnData, ColumnVector, LogicalType, StringView, TimeUnit,
    VectorBatch,
};
use crate::model::{
    DemandSink, NodeIdx, NodeKind, NodeRole, SinkAction, TapeSink, TreeTape, node_flags,
};

use super::regex::{CompiledRegex, RegexError, RegexOptions, RegexScratch};

/// Sliding-window byte width of the fixed-size Packrat ring cache (`W = 4096`).
pub const PACKRAT_WINDOW_BYTES: usize = 4096;
/// Maximum memoized nonterminals per position in the Packrat ring cache (`8`).
pub const PACKRAT_SLOTS_PER_POS: usize = MAX_MEMO_SLOTS;
/// Exact fixed byte ceiling of the Packrat sliding-window table (`4096 * 8 * 8 B = 256 KiB`).
pub const PACKRAT_TABLE_BYTES: usize = PACKRAT_WINDOW_BYTES * PACKRAT_SLOTS_PER_POS * 8;
/// Default VM instruction step budget per parse call.
pub const DEFAULT_MAX_STEPS: u64 = 10_000_000;
/// Default maximum call-stack depth.
pub const DEFAULT_MAX_DEPTH: usize = 4096;
/// Default maximum capture events per match.
pub const DEFAULT_MAX_CAPTURES: usize = 1_048_576;

const PACKRAT_CELLS: usize = PACKRAT_WINDOW_BYTES * PACKRAT_SLOTS_PER_POS;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct MemoCell(u32, i32);
const _: () =
    assert!(core::mem::size_of::<MemoCell>() == 8 && PACKRAT_CELLS * 8 == PACKRAT_TABLE_BYTES);

/// Kind of event recorded in the L1 speculative [`CapSlot`] tape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CapEventKind {
    /// Named or unnamed scalar/typed capture (`lo..hi`, `payload = field_idx`).
    Capture = 0,
    /// Structured object open (`{ ... }`).
    OpenObj = 1,
    /// Structured array open (`@[ ... ]`).
    OpenArr = 2,
    /// Closes the innermost open object or array.
    CloseContainer = 3,
    /// Emits a constant field (`lo = byte_pos`, `hi = field_idx`, `payload = const_id`).
    Const = 4,
}

/// L1 speculative 16-byte capture event slot rolled back in O(1) on backtrack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct CapSlot {
    /// Inclusive start byte offset in input.
    pub lo: u32,
    /// Exclusive end byte offset in input (or `field_idx` for [`CapEventKind::Const`]).
    pub hi: u32,
    /// Field index (for `Capture`) or constant ID (for `Const`).
    pub payload: u32,
    /// [`CapEventKind`] discriminant.
    pub kind: u8,
    /// [`CoerceKind`] discriminant.
    pub coerce: u8,
    /// Reserved alignment padding.
    pub _pad: u16,
}
const _: () = assert!(core::mem::size_of::<CapSlot>() == 16);

impl CapSlot {
    const fn new(lo: u32, hi: u32, payload: u32, kind: CapEventKind, coerce: u8) -> Self {
        Self {
            lo,
            hi,
            payload,
            kind: kind as u8,
            coerce,
            _pad: 0,
        }
    }
}

/// Execution resource limits for [`PegEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PegLimits {
    /// Maximum VM instruction steps (`0` = [`DEFAULT_MAX_STEPS`]).
    pub max_steps: u64,
    /// Maximum rule call-stack depth (`0` = [`DEFAULT_MAX_DEPTH`]).
    pub max_depth: usize,
    /// Maximum capture slots (`0` = [`DEFAULT_MAX_CAPTURES`]).
    pub max_captures: usize,
}
impl Default for PegLimits {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            max_depth: DEFAULT_MAX_DEPTH,
            max_captures: DEFAULT_MAX_CAPTURES,
        }
    }
}
impl PegLimits {
    const fn resolved(self) -> Self {
        Self {
            max_steps: if self.max_steps == 0 {
                DEFAULT_MAX_STEPS
            } else {
                self.max_steps
            },
            max_depth: if self.max_depth == 0 {
                DEFAULT_MAX_DEPTH
            } else {
                self.max_depth
            },
            max_captures: if self.max_captures == 0 {
                DEFAULT_MAX_CAPTURES
            } else {
                self.max_captures
            },
        }
    }
}

/// Terminal execution status of a `~peg` VM run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PegStatus {
    /// Pattern matched cleanly.
    Ok,
    /// Input did not match the grammar.
    NoMatch,
    /// Step budget exceeded.
    StepsLimit,
    /// Call-stack depth budget exceeded.
    DepthLimit,
    /// Capture event budget exceeded.
    CapturesLimit,
    /// Unknown rule index requested.
    InvalidRule,
}

/// 1-based line/column source location paired with exact byte offset and length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceLoc {
    /// Zero-based byte offset in the input buffer.
    pub offset: usize,
    /// Byte length of the span.
    pub len: usize,
    /// 1-based line number.
    pub line: usize,
    /// 1-based UTF-8 codepoint column number.
    pub col: usize,
}

/// Detailed diagnostic returned by Phase-2 cut-reset failure replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PegFailure {
    /// Zero-based farthest byte offset reached after the last committed cut.
    pub offset: usize,
    /// 1-based line number at `offset`.
    pub line: usize,
    /// 1-based UTF-8 codepoint column at `offset`.
    pub col: usize,
    /// Name of the active rule at `offset`.
    pub rule: String,
    /// Expected terminals attempted at `offset`.
    pub expected: Vec<String>,
}
impl fmt::Display for PegFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PEG failure in '{}' at byte {} (line {}, col {})",
            self.rule, self.offset, self.line, self.col
        )?;
        if !self.expected.is_empty() {
            write!(f, ": expected {}", self.expected.join(" or "))?;
        }
        Ok(())
    }
}

/// Error returned by [`PegEngine`] execution or construction.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PegError {
    /// Embedded anchored regex failed to compile.
    Regex(RegexError),
    /// Grammar failed to match input (with Phase-2 diagnostic replay).
    NoMatch(PegFailure),
    /// VM hit step, depth, or capture resource cap.
    LimitExceeded(PegStatus),
    /// Requested rule name or index does not exist.
    InvalidRule,
    /// Tape construction failed.
    Tape(&'static str),
}
impl fmt::Display for PegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Regex(e) => fmt::Display::fmt(e, f),
            Self::NoMatch(fail) => fmt::Display::fmt(fail, f),
            Self::LimitExceeded(st) => write!(f, "PEG resource limit exceeded: {st:?}"),
            Self::InvalidRule => f.write_str("unknown PEG rule"),
            Self::Tape(m) => write!(f, "PEG tape error: {m}"),
        }
    }
}
impl core::error::Error for PegError {}
impl From<RegexError> for PegError {
    fn from(e: RegexError) -> Self {
        Self::Regex(e)
    }
}

/// Result of a successful `~peg` match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PegMatch {
    /// Exclusive end byte offset consumed by the match.
    pub end_pos: usize,
    /// VM steps executed.
    pub steps_used: u64,
}

/// Result of [`PegEngine::parse_to_tape`]: zero-copy [`TreeTape`] plus 1:1 per-node byte spans.
#[derive(Debug, Clone)]
pub struct PegTapeResult<'src> {
    /// Structured preorder tape borrowing `src`.
    pub tape: TreeTape<'src>,
    /// Per-node `(lo, hi)` byte spans in `src` (1:1 aligned with `tape.nodes()`).
    pub spans: Vec<(u32, u32)>,
    /// Exclusive end byte offset consumed by the match.
    pub end_pos: usize,
}
impl PegTapeResult<'_> {
    /// Returns the exact [`SourceLoc`] (`offset`, `len`, 1-based `line`, `col`) of `node_idx`.
    #[must_use]
    pub fn loc(&self, node_idx: NodeIdx) -> Option<SourceLoc> {
        let &(lo, hi) = self.spans.get(node_idx as usize)?;
        let (offset, len) = (lo as usize, (hi as usize).saturating_sub(lo as usize));
        let (line, col) = offset_to_line_col(self.tape.src(), offset);
        Some(SourceLoc {
            offset,
            len,
            line,
            col,
        })
    }
}

#[derive(Clone, Copy)]
struct CallFrame(u32, u32, u16, Option<u8>, bool);
const CHOICE_CUT: u8 = 0x80;
const CHOICE_PRED_MASK: u8 = 0x03;
#[derive(Clone, Copy)]
struct ChoiceFrame(u32, u32, u32, u32, u32, u16, u16, u8);
#[derive(Clone, Copy, PartialEq, Eq)]
enum CapMode {
    Emit,
    Validate,
    Container,
    Noop,
}
#[derive(Clone, Copy)]
struct OpenCap(u32, CapMode, CoerceKind);

#[derive(Clone, Copy, Default)]
enum ParsedCapVal {
    #[default]
    None,
    Int(i64),
    Float(f64),
    Bool(bool),
    Date(i32),
    Timestamp(i64),
}

const INLINE_COERCED_CAP: usize = 16;

/// Reusable caller-owned execution scratch for [`PegEngine`] (zero global state).
#[derive(Default)]
pub struct PegScratch {
    calls: Vec<CallFrame>,
    choices: Vec<ChoiceFrame>,
    caps: Vec<CapSlot>,
    cap_ends: Vec<u32>,
    coerced_vals: [(u32, ParsedCapVal); INLINE_COERCED_CAP],
    coerced_len: u8,
    open_caps: Vec<OpenCap>,
    memo: Vec<MemoCell>,
    memo_epoch: u16,
    regex_scratch: RegexScratch,
    batch_seen: Vec<Option<usize>>,
    batch_full_buf: Vec<Option<u32>>,
}

impl PegScratch {
    /// Creates an empty reusable [`PegScratch`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    /// Returns the committed 16-byte [`CapSlot`] slice produced by the most recent match.
    #[must_use]
    pub fn captures(&self) -> &[CapSlot] {
        &self.caps
    }
    /// Returns the current allocated byte size of the Packrat ring table (`0` or `262_144`).
    #[must_use]
    pub fn packrat_allocated_bytes(&self) -> usize {
        self.memo.len() * 8
    }

    fn reset(&mut self, use_memo: bool) {
        self.calls.clear();
        self.choices.clear();
        self.caps.clear();
        self.cap_ends.clear();
        self.coerced_len = 0;
        self.open_caps.clear();
        if !use_memo {
            return;
        }
        if self.memo.is_empty() {
            (self.memo, self.memo_epoch) = (vec![MemoCell::default(); PACKRAT_CELLS], 1);
        } else {
            self.memo_epoch = self.memo_epoch.wrapping_add(1) & 0x0FFF;
            if self.memo_epoch == 0 {
                self.memo.fill(MemoCell::default());
                self.memo_epoch = 1;
            }
        }
    }
    #[inline(always)]
    fn memo_tag(&self, pos: usize) -> Option<u32> {
        (!self.memo.is_empty() && pos <= i32::MAX as usize)
            .then_some((((pos >> 12) as u32) << 12) | u32::from(self.memo_epoch))
    }
    #[inline(always)]
    fn memo_get(&self, pos: usize, slot: u8) -> Option<i32> {
        let c = self.memo[((pos & 4095) << 3) | (slot as usize)];
        (c.0 == self.memo_tag(pos)?).then_some(c.1)
    }
    #[inline(always)]
    fn memo_put(&mut self, pos: usize, slot: u8, end_pos: i32) {
        if let Some(tag) = self.memo_tag(pos) {
            self.memo[((pos & 4095) << 3) | (slot as usize)] = MemoCell(tag, end_pos);
        }
    }
    fn open_slot(
        &mut self,
        lim: usize,
        emit: bool,
        s: CapSlot,
        mode: CapMode,
        c: CoerceKind,
    ) -> bool {
        let oc = if emit {
            if self.caps.len() >= lim {
                return false;
            }
            self.caps.push(s);
            self.cap_ends.push(self.caps.len() as u32);
            OpenCap((self.caps.len() - 1) as u32, mode, c)
        } else if mode == CapMode::Emit && !matches!(c, CoerceKind::None | CoerceKind::Str) {
            OpenCap(s.lo, CapMode::Validate, c)
        } else {
            OpenCap(0, CapMode::Noop, CoerceKind::None)
        };
        self.open_caps.push(oc);
        true
    }
    fn pop_restore(
        &mut self,
        base: usize,
        pos: &mut usize,
        rule: &mut u16,
        sup: &mut u16,
    ) -> Option<ChoiceFrame> {
        if self.choices.len() <= base {
            return None;
        }
        let ch = self.choices.pop().unwrap();
        (*pos, *rule, *sup) = (ch.0 as usize, ch.6, ch.5);
        self.caps.truncate(ch.3 as usize);
        self.cap_ends.truncate(ch.3 as usize);
        while self.coerced_len > 0 && self.coerced_vals[self.coerced_len as usize - 1].0 >= ch.3 {
            self.coerced_len -= 1;
        }
        self.open_caps.truncate(ch.4 as usize);
        Some(ch)
    }
}

/// Immutable, thread-safe (`Send + Sync`) cut-bounded `~peg` execution engine.
#[derive(Debug)]
pub struct PegEngine {
    program: PegProgram,
    regexes: Vec<CompiledRegex>,
}

struct VmCfg {
    entry: u16,
    partial: bool,
    emit: bool,
    memo: bool,
    lim: PegLimits,
    base: (usize, usize),
}
struct VmOut(PegStatus, usize, usize, u16, u32, u64);
struct Replay {
    pos: usize,
    cuts: u32,
    exp: Vec<String>,
}
struct Tracker<'a> {
    far_pos: usize,
    far_rule: u16,
    cuts: u32,
    far_cuts: u32,
    steps: u64,
    rp: Option<&'a mut Replay>,
}

impl<'a> Tracker<'a> {
    fn new(pos: usize, rule: u16, rp: Option<&'a mut Replay>) -> Self {
        Self {
            far_pos: pos,
            far_rule: rule,
            cuts: 0,
            far_cuts: 0,
            steps: 0,
            rp,
        }
    }
    fn done(&self, st: PegStatus, end: usize) -> VmOut {
        VmOut(
            st,
            end,
            self.far_pos,
            self.far_rule,
            self.far_cuts,
            self.steps,
        )
    }
    fn fail_at(&mut self, sup: u16, pos: usize, rule: u16, label: impl FnOnce() -> String) {
        if sup > 0 {
            return;
        }
        if pos >= self.far_pos {
            (self.far_pos, self.far_rule, self.far_cuts) = (pos, rule, self.cuts);
        }
        if let Some(r) = self.rp.as_deref_mut()
            && pos == r.pos
            && self.cuts == r.cuts
            && r.exp.len() < 16
        {
            let t = label();
            if !r.exp.iter().any(|e| e == &t) {
                r.exp.push(t);
            }
        }
    }
}

struct TapeOut<'src> {
    sink: TapeSink<'src>,
    r: <TapeSink<'src> as DemandSink>::Regs,
    spans: Vec<(u32, u32)>,
}
impl<'src> TapeOut<'src> {
    fn new(inp: &'src [u8], cap: usize) -> Self {
        let mut sink = TapeSink::new(inp);
        let r = sink.init_regs();
        Self {
            sink,
            r,
            spans: Vec::with_capacity(cap),
        }
    }
    fn check(
        &mut self,
        out: (<TapeSink<'src> as DemandSink>::Regs, SinkAction),
    ) -> Result<(), PegError> {
        self.r = out.0;
        if out.1 == SinkAction::Continue {
            Ok(())
        } else {
            self.sink.finish_regs(self.r);
            Err(PegError::Tape("sink aborted"))
        }
    }
    fn open(&mut self, pos: u32, hi: u32, nk: NodeKind) -> Result<(), PegError> {
        let o = self
            .sink
            .on_open(self.r, u64::from(pos), nk, NodeRole::Value);
        self.check(o)?;
        self.spans.push((pos, hi));
        Ok(())
    }
    fn close(&mut self, pos: u32, nk: NodeKind) -> Result<(), PegError> {
        let o = self.sink.on_close(self.r, u64::from(pos), nk);
        self.check(o)
    }
    fn key(&mut self, kb: &[u8], sp: (u32, u32)) -> Result<(), PegError> {
        let o =
            self.sink
                .on_scalar_bytes(self.r, kb, NodeKind::String, NodeRole::Key, ascii_flag(kb));
        self.check(o)?;
        self.spans.push(sp);
        Ok(())
    }
    fn emit_typed(
        &mut self,
        payload: u64,
        meta: u32,
        nk: NodeKind,
        sp: (u32, u32),
    ) -> Result<(), PegError> {
        let o = self
            .sink
            .on_typed_scalar(self.r, payload, meta, nk, NodeRole::Value, 0);
        self.check(o)?;
        self.spans.push(sp);
        Ok(())
    }
    fn emit_span(&mut self, lo: u32, hi: u32, nk: NodeKind, flags: u16) -> Result<(), PegError> {
        let o = self
            .sink
            .on_scalar(self.r, u64::from(lo), hi - lo, nk, NodeRole::Value, flags);
        self.check(o)?;
        self.spans.push((lo, hi));
        Ok(())
    }
    fn coerced(
        &mut self,
        inp: &'src [u8],
        lo: u32,
        hi: u32,
        c: CoerceKind,
    ) -> Result<(), PegError> {
        let sl = &inp[lo as usize..hi as usize];
        match c {
            CoerceKind::Int => self.emit_typed(
                parse_i64_fast(sl).unwrap_or(0) as u64,
                0,
                NodeKind::Int,
                (lo, hi),
            ),
            CoerceKind::Float => self.emit_typed(
                parse_f64_fast(sl).unwrap_or(0.0).to_bits(),
                0,
                NodeKind::Float,
                (lo, hi),
            ),
            CoerceKind::Date => self.emit_typed(
                i64::from(parse_date32_ymd(sl).unwrap_or(0)) as u64,
                0,
                NodeKind::Date32,
                (lo, hi),
            ),
            CoerceKind::Timestamp => self.emit_typed(
                parse_timestamp64_iso8601(sl, TimeUnit::Microsecond, false).unwrap_or(0) as u64,
                u32::from(TimeUnit::Microsecond as u8) << 16,
                NodeKind::Timestamp64,
                (lo, hi),
            ),
            CoerceKind::Bool => self.emit_span(
                lo,
                hi,
                if parse_bool_word(sl).unwrap_or(false) {
                    NodeKind::True
                } else {
                    NodeKind::False
                },
                0,
            ),
            CoerceKind::Null => self.emit_span(lo, hi, NodeKind::Null, 0),
            CoerceKind::None | CoerceKind::Str => {
                self.emit_span(lo, hi, NodeKind::String, ascii_flag(sl))
            }
        }
    }
    fn const_val(&mut self, cv: &ConstVal, pos: u32) -> Result<(), PegError> {
        match cv {
            ConstVal::Int(n) => self.emit_typed(*n as u64, 0, NodeKind::Int, (pos, pos)),
            ConstVal::Float(f) => self.emit_typed(f.to_bits(), 0, NodeKind::Float, (pos, pos)),
            ConstVal::Str(s) => {
                let b = s.as_bytes();
                let o = self.sink.on_scalar_bytes(
                    self.r,
                    b,
                    NodeKind::String,
                    NodeRole::Value,
                    ascii_flag(b),
                );
                self.check(o)?;
                self.spans.push((pos, pos));
                Ok(())
            }
            ConstVal::Bool(b) => self.emit_span(
                pos,
                pos,
                if *b { NodeKind::True } else { NodeKind::False },
                0,
            ),
            ConstVal::Null => self.emit_span(pos, pos, NodeKind::Null, 0),
        }
    }
    fn finish(mut self, end_pos: usize) -> Result<PegTapeResult<'src>, PegError> {
        self.sink.finish_regs(self.r);
        let tape = self
            .sink
            .finish(end_pos as u64)
            .map_err(|_| PegError::Tape("finalize failed"))?;
        Ok(PegTapeResult {
            tape,
            spans: self.spans,
            end_pos,
        })
    }
}

impl PegEngine {
    /// Builds a [`PegEngine`] from a compiled [`PegProgram`], precompiling embedded anchored DFAs.
    pub fn new(program: PegProgram) -> Result<Self, PegError> {
        let regexes = program
            .regexes
            .iter()
            .map(|s| CompiledRegex::compile(&s.pattern, &RegexOptions::from_spec(s)))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { program, regexes })
    }
    /// Returns `true` if `input` matches the entry rule in full with zero capture materialization.
    pub fn matches(&self, input: &[u8], sc: &mut PegScratch) -> bool {
        self.run_rule(
            input,
            self.program.entry_rule,
            false,
            false,
            false,
            &PegLimits::default(),
            sc,
        )
        .is_ok()
    }
    /// Runs the entry rule on `input`, returning [`PegMatch`] or [`PegError::NoMatch`] with Phase-2 diagnostics.
    pub fn parse(
        &self,
        input: &[u8],
        partial: bool,
        lim: &PegLimits,
        sc: &mut PegScratch,
    ) -> Result<PegMatch, PegError> {
        self.run_rule(input, self.program.entry_rule, partial, true, true, lim, sc)
    }
    /// Runs a specific rule (by name) on `input`.
    pub fn parse_with_rule(
        &self,
        input: &[u8],
        rule: &str,
        partial: bool,
        lim: &PegLimits,
        sc: &mut PegScratch,
    ) -> Result<PegMatch, PegError> {
        self.run_rule(
            input,
            self.program.find_rule(rule).ok_or(PegError::InvalidRule)?,
            partial,
            true,
            true,
            lim,
            sc,
        )
    }
    /// Executes the grammar on `input` and flushes captures into a zero-copy [`TreeTape`] with `loc()` spans.
    pub fn parse_to_tape<'src>(
        &self,
        input: &'src [u8],
        partial: bool,
        lim: &PegLimits,
        sc: &mut PegScratch,
    ) -> Result<PegTapeResult<'src>, PegError> {
        let m = self.parse(input, partial, lim, sc)?;
        self.caps_to_tape(input, m.end_pos, &sc.caps, &sc.cap_ends)
    }
    /// Parses newline-delimited records in `input` directly into typed columnar [`VectorBatch`]es.
    pub fn parse_lines_to_batches<'src>(
        &self,
        input: &'src [u8],
        opts: &PegBatchOptions,
        sc: &mut PegScratch,
    ) -> Result<Vec<VectorBatch<'src>>, PegError> {
        let (bsz, schema) = (
            opts.batch_size.clamp(1, BATCH_SIZE),
            self.batch_schema(opts.include_loc),
        );
        let (mut out, mut pos, mut lno, mut seq) = (Vec::new(), 0usize, 1usize, 0u64);
        while pos < input.len() {
            let mut b = VectorBatch::new_with_schema(&schema, bsz);
            if let Err(e) = self.fill_lines_batch(
                input,
                &mut pos,
                input.len(),
                &mut lno,
                bsz,
                opts,
                sc,
                &mut b,
                &crate::host::NeverCancel,
            ) {
                return Err(match e {
                    ScanErr::Peg(p) => p,
                    ScanErr::Cancel => PegError::LimitExceeded(PegStatus::StepsLimit),
                });
            }
            if b.raw_len > 0 {
                (b.batch_seq, seq) = (seq, seq + 1);
                out.push(b);
            }
        }
        Ok(out)
    }
    /// Returns the columnar output schema for [`Self::parse_lines_to_batches`] / [`PegBatchSource`].
    #[must_use]
    pub fn batch_schema(&self, include_loc: bool) -> Vec<LogicalType> {
        let mut s = self.program.schema();
        if include_loc {
            s.push(loc_struct_type());
        }
        s
    }

    #[allow(clippy::too_many_arguments)]
    fn run_rule(
        &self,
        inp: &[u8],
        rid: u16,
        partial: bool,
        emit: bool,
        diagnose: bool,
        lim: &PegLimits,
        sc: &mut PegScratch,
    ) -> Result<PegMatch, PegError> {
        if (rid as usize) >= self.program.rules.len() {
            return Err(PegError::InvalidRule);
        }
        let p1 = self.vm_exec(inp, rid, partial, emit, lim, sc, None);
        match p1.0 {
            PegStatus::Ok => Ok(PegMatch {
                end_pos: p1.1,
                steps_used: p1.5,
            }),
            PegStatus::NoMatch => {
                if !diagnose {
                    return Err(PegError::NoMatch(PegFailure {
                        offset: p1.2,
                        line: 0,
                        col: 0,
                        rule: String::new(),
                        expected: Vec::new(),
                    }));
                }
                let mut rp = Replay {
                    pos: p1.2,
                    cuts: p1.4,
                    exp: Vec::new(),
                };
                let _ = self.vm_exec(inp, rid, partial, false, lim, sc, Some(&mut rp));
                let (line, col) = offset_to_line_col(inp, p1.2);
                let rule = self
                    .program
                    .rules
                    .get(p1.3 as usize)
                    .map_or_else(String::new, |r| r.name.clone());
                Err(PegError::NoMatch(PegFailure {
                    offset: p1.2,
                    line,
                    col,
                    rule,
                    expected: rp.exp,
                }))
            }
            st => Err(PegError::LimitExceeded(st)),
        }
    }

    fn run_skip(
        &self,
        inp: &[u8],
        pos: usize,
        spc: u32,
        lim: PegLimits,
        sc: &mut PegScratch,
    ) -> usize {
        let base = (sc.calls.len(), sc.choices.len());
        let cfg = VmCfg {
            entry: 0,
            partial: true,
            emit: false,
            memo: false,
            lim,
            base,
        };
        let r = self.vm_loop(inp, pos, spc, 1, &cfg, sc, &mut Tracker::new(0, 0, None));
        sc.calls.truncate(base.0);
        sc.choices.truncate(base.1);
        if r.0 == PegStatus::Ok { r.1 } else { pos }
    }

    #[allow(clippy::too_many_arguments)]
    fn vm_exec(
        &self,
        inp: &[u8],
        entry: u16,
        partial: bool,
        emit: bool,
        lim: &PegLimits,
        sc: &mut PegScratch,
        rp: Option<&mut Replay>,
    ) -> VmOut {
        if inp.len() > u32::MAX as usize {
            return VmOut(PegStatus::StepsLimit, 0, 0, entry, 0, 0);
        }
        let cfg = VmCfg {
            entry,
            partial,
            emit,
            memo: self.program.memo_count > 0,
            lim: lim.resolved(),
            base: (0, 0),
        };
        sc.reset(cfg.memo);
        let mut pos = 0usize;
        if !self.program.rules[entry as usize].is_lexical
            && let Some(spc) = self.program.skip_pc
        {
            pos = self.run_skip(inp, pos, spc, cfg.lim, sc);
        }
        sc.calls
            .push(CallFrame(u32::MAX, pos as u32, entry, None, false));
        let mut tr = Tracker::new(pos, entry, rp);
        self.vm_loop(
            inp,
            pos,
            self.program.rules[entry as usize].entry_pc,
            0,
            &cfg,
            sc,
            &mut tr,
        )
    }

    #[inline(always)]
    fn match_term(
        &self,
        inst: PegInstr,
        inp: &[u8],
        pos: usize,
        rs: &mut RegexScratch,
    ) -> Option<usize> {
        match inst {
            PegInstr::Char(b) | PegInstr::TestChar(b, _) => {
                (inp.get(pos) == Some(&b)).then_some(pos + 1)
            }
            PegInstr::Charset(c) | PegInstr::TestCharset(c, _) => {
                match_class_at(inp, pos, &self.program.classes[c as usize]).map(|w| pos + w)
            }
            PegInstr::SimdSpan(c, m) => {
                let end = scan_ascii_class(inp, pos, &self.program.classes[c as usize]);
                (end - pos >= usize::from(m)).then_some(end)
            }
            PegInstr::Span(c, m) => {
                let (cls, mut cur, mut cnt) = (&self.program.classes[c as usize], pos, 0usize);
                while let Some(w) = match_class_at(inp, cur, cls) {
                    (cur, cnt) = (cur + w, cnt + 1);
                }
                (cnt >= usize::from(m)).then_some(cur)
            }
            PegInstr::Literal(o, l) => {
                let lit = self.program.literal_bytes(o, l);
                inp[pos..].starts_with(lit).then_some(pos + lit.len())
            }
            PegInstr::Any => utf8_char_width(inp, pos).map(|w| pos + w),
            PegInstr::RegexMatch(r) => self.regexes[r as usize].match_anchored_end(inp, pos, rs),
            _ => None,
        }
    }

    #[cold]
    fn inst_label(&self, inst: PegInstr) -> String {
        match inst {
            PegInstr::Char(b) | PegInstr::TestChar(b, _) => format!("'{}'", esc_byte(b)),
            PegInstr::Charset(c)
            | PegInstr::TestCharset(c, _)
            | PegInstr::Span(c, _)
            | PegInstr::SimdSpan(c, _) => self.program.classes[c as usize].raw.clone(),
            PegInstr::Literal(o, l) => format!(
                "'{}'",
                String::from_utf8_lossy(self.program.literal_bytes(o, l))
            ),
            PegInstr::Any => String::from("any character"),
            PegInstr::RegexMatch(r) => format!("/{}/", self.program.regexes[r as usize].pattern),
            _ => String::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn vm_loop(
        &self,
        inp: &[u8],
        mut pos: usize,
        mut pc: u32,
        mut sup: u16,
        cfg: &VmCfg,
        sc: &mut PegScratch,
        tr: &mut Tracker<'_>,
    ) -> VmOut {
        let (insts, rules, (bc, bch)) = (&self.program.insts, &self.program.rules, cfg.base);
        let (mut rule, mut fail) = (cfg.entry, false);
        loop {
            if fail {
                fail = false;
                let Some(ch) = sc.pop_restore(bch, &mut pos, &mut rule, &mut sup) else {
                    return tr.done(PegStatus::NoMatch, pos);
                };
                while sc.calls.len() > ch.2 as usize {
                    if let Some(CallFrame(_, sp, _, Some(sl), _)) = sc.calls.pop() {
                        sc.memo_put(sp as usize, sl, -1);
                    }
                }
                if (ch.7 & CHOICE_CUT) != 0 {
                    fail = true;
                    continue;
                }
                pc = ch.1;
                continue;
            }
            tr.steps += 1;
            if tr.steps > cfg.lim.max_steps {
                return tr.done(PegStatus::StepsLimit, pos);
            }
            let Some(&inst) = insts.get(pc as usize) else {
                return tr.done(PegStatus::InvalidRule, pos);
            };
            let (p32, emit) = (pos as u32, cfg.emit && sup == 0);
            match inst {
                PegInstr::TestChar(_, alt) | PegInstr::TestCharset(_, alt) => {
                    if self
                        .match_term(inst, inp, pos, &mut sc.regex_scratch)
                        .is_some()
                    {
                        pc += 1;
                    } else {
                        tr.fail_at(sup, pos, rule, || self.inst_label(inst));
                        pc = alt;
                    }
                }
                PegInstr::Char(_)
                | PegInstr::Charset(_)
                | PegInstr::SimdSpan(..)
                | PegInstr::Span(..)
                | PegInstr::Literal(..)
                | PegInstr::Any
                | PegInstr::RegexMatch(_) => {
                    if let Some(next) = self.match_term(inst, inp, pos, &mut sc.regex_scratch) {
                        (pos, pc) = (next, pc + 1);
                    } else {
                        tr.fail_at(sup, pos, rule, || self.inst_label(inst));
                        fail = true;
                    }
                }
                PegInstr::Choice(alt, pred) => {
                    if sc.choices.len() >= cfg.lim.max_depth * 4 {
                        return tr.done(PegStatus::DepthLimit, pos);
                    }
                    let s = sup;
                    sup = sup.saturating_add(u16::from(pred > 0));
                    sc.choices.push(ChoiceFrame(
                        p32,
                        alt,
                        sc.calls.len() as u32,
                        sc.caps.len() as u32,
                        sc.open_caps.len() as u32,
                        s,
                        rule,
                        pred,
                    ));
                    pc += 1;
                }
                PegInstr::Commit(t) => {
                    if sc.choices.len() > bch {
                        sup = sc.choices.pop().unwrap().5;
                    }
                    pc = t;
                }
                PegInstr::PartialCommit(t) => {
                    if sc.choices.len() > bch
                        && let Some(ch) = sc.choices.last_mut()
                        && pos > ch.0 as usize
                    {
                        ch.7 &= !CHOICE_CUT;
                        (ch.0, ch.3, ch.4, pc) =
                            (p32, sc.caps.len() as u32, sc.open_caps.len() as u32, t);
                    } else {
                        fail = true;
                    }
                }
                PegInstr::BackCommit(t) => {
                    let _ = sc.pop_restore(bch, &mut pos, &mut rule, &mut sup);
                    pc = t;
                }
                PegInstr::FailTwice => {
                    let _ = sc.pop_restore(bch, &mut pos, &mut rule, &mut sup);
                    fail = true;
                }
                PegInstr::Fail => fail = true,
                PegInstr::Cut => {
                    let d = sc.calls.len() as u32;
                    if sc.choices.len() > bch
                        && let Some(ch) = sc.choices.last_mut()
                        && ch.2 == d
                        && (ch.7 & CHOICE_PRED_MASK) == 0
                    {
                        ch.7 |= CHOICE_CUT;
                    }
                    if sup == 0 {
                        tr.cuts = tr.cuts.wrapping_add(1);
                        (tr.far_pos, tr.far_rule, tr.far_cuts) = (pos, rule, tr.cuts);
                    }
                    pc += 1;
                }
                PegInstr::Jump(t) => pc = t,
                PegInstr::Call(rid) => {
                    let info = &rules[rid as usize];
                    let allow_memo = cfg.memo && tr.rp.as_deref().is_none_or(|r| pos < r.pos);
                    let memo = allow_memo.then_some(info.memo_slot).flatten();
                    let ok_m = !info.emits_captures || !cfg.emit || sup > 0;
                    if let Some(sl) = memo
                        && let Some(c) = sc.memo_get(pos, sl)
                    {
                        if c < 0 {
                            fail = true;
                            continue;
                        }
                        if ok_m {
                            (pos, pc) = (c as usize, pc + 1);
                            continue;
                        }
                    }
                    if sc.calls.len() >= cfg.lim.max_depth {
                        return tr.done(PegStatus::DepthLimit, pos);
                    }
                    sc.calls.push(CallFrame(pc + 1, p32, rule, memo, ok_m));
                    (rule, pc) = (rid, info.entry_pc);
                }
                PegInstr::Return => {
                    if sc.calls.len() <= bc {
                        return tr.done(PegStatus::NoMatch, pos);
                    }
                    let cf = sc.calls.pop().unwrap();
                    if let Some(sl) = cf.3
                        && cf.4
                        && pos <= i32::MAX as usize
                    {
                        sc.memo_put(cf.1 as usize, sl, pos as i32);
                    }
                    rule = cf.2;
                    if cf.0 == u32::MAX {
                        if !rules[cfg.entry as usize].is_lexical
                            && let Some(spc) = self.program.skip_pc
                        {
                            pos = self.run_skip(inp, pos, spc, cfg.lim, sc);
                        }
                        if !cfg.partial && pos != inp.len() {
                            tr.fail_at(sup, pos, rule, || String::from("<eof>"));
                            if sc.choices.len() > bch {
                                sc.calls.push(cf);
                            }
                            fail = true;
                            continue;
                        }
                        return tr.done(PegStatus::Ok, pos);
                    }
                    pc = cf.0;
                }
                PegInstr::OpenCap(fi, c) => {
                    let s = CapSlot::new(p32, p32, u32::from(fi), CapEventKind::Capture, c as u8);
                    if !sc.open_slot(cfg.lim.max_captures, emit, s, CapMode::Emit, c) {
                        return tr.done(PegStatus::CapturesLimit, pos);
                    }
                    pc += 1;
                }
                PegInstr::CloseCap => {
                    if let Some(OpenCap(idx, mode, c)) = sc.open_caps.pop() {
                        let (lo, coerce) = match mode {
                            CapMode::Emit => {
                                sc.cap_ends[idx as usize] = sc.caps.len() as u32;
                                let s = &mut sc.caps[idx as usize];
                                s.hi = p32;
                                (s.lo as usize, c)
                            }
                            CapMode::Validate => (idx as usize, c),
                            CapMode::Noop | CapMode::Container => (pos, CoerceKind::None),
                        };
                        if !matches!(coerce, CoerceKind::None | CoerceKind::Str) {
                            let Some(parsed) = parse_coercion(&inp[lo..pos], coerce) else {
                                tr.fail_at(sup, lo, rule, || format!(":{coerce:?}"));
                                fail = true;
                                continue;
                            };
                            if mode == CapMode::Emit
                                && (sc.coerced_len as usize) < INLINE_COERCED_CAP
                            {
                                sc.coerced_vals[sc.coerced_len as usize] = (idx, parsed);
                                sc.coerced_len += 1;
                            }
                        }
                    }
                    pc += 1;
                }
                PegInstr::OpenObj | PegInstr::OpenArr => {
                    let k = if matches!(inst, PegInstr::OpenObj) {
                        CapEventKind::OpenObj
                    } else {
                        CapEventKind::OpenArr
                    };
                    let s = CapSlot::new(p32, p32, 0, k, 0);
                    if !sc.open_slot(
                        cfg.lim.max_captures,
                        emit,
                        s,
                        CapMode::Container,
                        CoerceKind::None,
                    ) {
                        return tr.done(PegStatus::CapturesLimit, pos);
                    }
                    pc += 1;
                }
                PegInstr::CloseContainer => {
                    if let Some(OpenCap(idx, CapMode::Container, _)) = sc.open_caps.pop() {
                        if sc.caps.len() >= cfg.lim.max_captures {
                            return tr.done(PegStatus::CapturesLimit, pos);
                        }
                        sc.caps[idx as usize].hi = p32;
                        sc.caps
                            .push(CapSlot::new(p32, p32, 0, CapEventKind::CloseContainer, 0));
                        let end_idx = sc.caps.len() as u32;
                        sc.cap_ends.push(end_idx);
                        sc.cap_ends[idx as usize] = end_idx;
                    }
                    pc += 1;
                }
                PegInstr::EmitConst(fi, cid) => {
                    if emit {
                        if sc.caps.len() >= cfg.lim.max_captures {
                            return tr.done(PegStatus::CapturesLimit, pos);
                        }
                        sc.caps.push(CapSlot::new(
                            p32,
                            u32::from(fi),
                            cid,
                            CapEventKind::Const,
                            0,
                        ));
                        sc.cap_ends.push(sc.caps.len() as u32);
                    }
                    pc += 1;
                }
                PegInstr::End => return tr.done(PegStatus::Ok, pos),
            }
        }
    }

    fn caps_to_tape<'src>(
        &self,
        inp: &'src [u8],
        end_pos: usize,
        caps: &[CapSlot],
        ends: &[u32],
    ) -> Result<PegTapeResult<'src>, PegError> {
        let mut tb = TapeBuilder {
            prog: &self.program,
            out: TapeOut::new(inp, caps.len() * 2 + 2),
            inp,
            caps,
            ends,
        };
        tb.build(end_pos as u32)?;
        tb.out.finish(end_pos)
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_lines_batch<'src>(
        &self,
        src: &'src [u8],
        pos: &mut usize,
        end: usize,
        lno: &mut usize,
        bsz: usize,
        opts: &PegBatchOptions,
        sc: &mut PegScratch,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<(), ScanErr> {
        let nf = self.program.fields.len();
        sc.batch_seen.resize(nf, None);
        sc.batch_full_buf.clear();
        sc.batch_full_buf.resize(nf, None);
        while *pos < end && out.raw_len < bsz {
            if cancel.is_cancelled() {
                return Err(ScanErr::Cancel);
            }
            let st = *pos;
            let nl = memchr::memchr(b'\n', &src[st..end]).map_or(end, |r| st + r);
            let line = &src[st..nl - usize::from(nl > st && src[nl - 1] == b'\r')];
            let cur_lno = *lno;
            (*lno, *pos) = (cur_lno + 1, (nl + 1).min(end));
            if line.is_empty() {
                continue;
            }
            match self.run_rule(
                line,
                self.program.entry_rule,
                opts.partial,
                true,
                !opts.skip_unmatched,
                &opts.limits,
                sc,
            ) {
                Ok(m) => {
                    let row = out.raw_len;
                    sc.batch_seen.fill(None);
                    for (ci, &s) in sc.caps.iter().enumerate() {
                        let fi = if s.kind == CapEventKind::Capture as u8
                            && s.payload != u32::from(UNNAMED_FIELD)
                        {
                            Some(s.payload as usize)
                        } else if s.kind == CapEventKind::Const as u8 {
                            Some(s.hi as usize)
                        } else {
                            None
                        };
                        if let Some(i) = fi
                            && i < nf
                        {
                            sc.batch_seen[i] = Some(ci);
                        }
                    }
                    for (fi, col) in out.columns.iter_mut().take(nf).enumerate() {
                        match sc.batch_seen[fi] {
                            Some(ci) => {
                                let s = sc.caps[ci];
                                if s.kind == CapEventKind::Const as u8 {
                                    append_const_col(
                                        col,
                                        row,
                                        &self.program.consts[s.payload as usize],
                                    );
                                } else {
                                    let cached = if s.coerce > CoerceKind::Str as u8 {
                                        sc.coerced_vals[..sc.coerced_len as usize]
                                            .iter()
                                            .rev()
                                            .find_map(|&(idx, v)| (idx == ci as u32).then_some(v))
                                            .unwrap_or(ParsedCapVal::None)
                                    } else {
                                        ParsedCapVal::None
                                    };
                                    append_slice_col(
                                        col,
                                        row,
                                        src,
                                        st + s.lo as usize,
                                        &src[st + s.lo as usize..st + s.hi as usize],
                                        cached,
                                        &mut sc.batch_full_buf[fi],
                                    );
                                }
                            }
                            None => append_null_col(col, row),
                        }
                    }
                    if opts.include_loc
                        && let Some(lc) = out.columns.get_mut(nf)
                        && let ColumnData::Struct { fields, len } = &mut lc.data
                    {
                        for (i, v) in [st as i64, m.end_pos as i64, cur_lno as i64, 1]
                            .into_iter()
                            .enumerate()
                        {
                            if let ColumnData::FlatI64(col) = &mut fields[i].1.data {
                                col.push(v);
                            }
                        }
                        *len = row + 1;
                    }
                    out.raw_len = row + 1;
                }
                Err(PegError::NoMatch(_)) if opts.skip_unmatched => {}
                Err(e) => return Err(ScanErr::Peg(e)),
            }
        }
        Ok(())
    }
}

enum ScanErr {
    Peg(PegError),
    Cancel,
}

/// Options for line-oriented columnar `~peg` parsing into [`VectorBatch`]es.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PegBatchOptions {
    /// Target rows per [`VectorBatch`] (clamped to `1..=2048`).
    pub batch_size: usize,
    /// When `true`, appends a trailing `_loc` `Struct { offset, len, line, col }` column.
    pub include_loc: bool,
    /// When `true`, skips unmatched lines instead of returning an error.
    pub skip_unmatched: bool,
    /// When `true`, allows partial line prefix matches.
    pub partial: bool,
    /// Per-line VM resource limits.
    pub limits: PegLimits,
}
impl Default for PegBatchOptions {
    fn default() -> Self {
        Self {
            batch_size: BATCH_SIZE,
            include_loc: false,
            skip_unmatched: false,
            partial: false,
            limits: PegLimits::default(),
        }
    }
}

fn loc_struct_type() -> LogicalType {
    LogicalType::Struct(Arc::from(
        ["offset", "len", "line", "col"].map(|n| (Box::<str>::from(n), LogicalType::Int64)),
    ))
}

fn append_slice_col<'src>(
    col: &mut ColumnVector<'src>,
    row: usize,
    full: &'src [u8],
    lo: usize,
    sl: &[u8],
    cached: ParsedCapVal,
    full_buf_idx: &mut Option<u32>,
) {
    let ok = match &mut col.data {
        ColumnData::FlatI64(v) => {
            let p = match (col.logical_type.clone(), cached) {
                (LogicalType::Int64, ParsedCapVal::Int(n)) => Some(n),
                (LogicalType::Int64, _) => parse_i64_fast(sl),
                (
                    LogicalType::Timestamp64 {
                        unit: TimeUnit::Microsecond,
                        ..
                    },
                    ParsedCapVal::Timestamp(ts),
                ) => Some(ts),
                (LogicalType::Timestamp64 { unit, .. }, _) => {
                    parse_timestamp64_iso8601(sl, unit, false)
                }
                _ => None,
            };
            (v.push(p.unwrap_or(0)), p.is_some()).1
        }
        ColumnData::FlatI32(v) => {
            let p = match cached {
                ParsedCapVal::Date(d) => Some(d),
                _ => parse_date32_ymd(sl),
            };
            (v.push(p.unwrap_or(0)), p.is_some()).1
        }
        ColumnData::FlatF64(v) => {
            let p = match cached {
                ParsedCapVal::Float(f) => Some(f),
                _ => parse_f64_fast(sl),
            };
            (v.push(p.unwrap_or(0.0)), p.is_some()).1
        }
        ColumnData::FlatBool(v) => {
            let p = match cached {
                ParsedCapVal::Bool(b) => Some(b),
                _ => parse_bool_word(sl),
            };
            (v.push(u8::from(p.unwrap_or(false))), p.is_some()).1
        }
        ColumnData::StringView { views, buffers } => {
            let sv = StringView::try_new_inline(sl).unwrap_or_else(|| {
                let bi = *full_buf_idx
                    .get_or_insert_with(|| buffers.push(BufferBacking::Borrowed(full)));
                u32::try_from(lo)
                    .ok()
                    .and_then(|off| StringView::try_new_outline(sl, bi, off))
                    .unwrap_or_else(|| {
                        let obi = buffers.push(BufferBacking::from_vec(sl.to_vec()));
                        StringView::new_outline(sl, obi, 0)
                    })
            });
            (views.push(sv), true).1
        }
        ColumnData::Constant { len, .. } => {
            *len = row + 1;
            return;
        }
        _ => {
            append_null_col(col, row);
            return;
        }
    };
    if ok {
        col.push_valid_row();
    } else {
        col.set_null(row);
    }
}

fn append_const_col<'src>(col: &mut ColumnVector<'src>, row: usize, cv: &ConstVal) {
    match (&mut col.data, cv) {
        (ColumnData::FlatI64(v), ConstVal::Int(n)) => v.push(*n),
        (ColumnData::FlatF64(v), ConstVal::Float(f)) => v.push(*f),
        (ColumnData::FlatBool(v), ConstVal::Bool(b)) => v.push(u8::from(*b)),
        (ColumnData::StringView { views, buffers }, ConstVal::Str(s)) => {
            let b = s.as_bytes();
            views.push(StringView::try_new_inline(b).unwrap_or_else(|| {
                let bi = buffers.push(BufferBacking::from_vec(b.to_vec()));
                StringView::new_outline(b, bi, 0)
            }));
        }
        (ColumnData::Constant { len, .. }, ConstVal::Null) => {
            *len = row + 1;
            return;
        }
        _ => {
            append_null_col(col, row);
            return;
        }
    }
    col.push_valid_row();
}

fn append_null_col(col: &mut ColumnVector<'_>, row: usize) {
    match &mut col.data {
        ColumnData::FlatI32(v) => v.push(0),
        ColumnData::FlatI64(v) => v.push(0),
        ColumnData::FlatU64(v) => v.push(0),
        ColumnData::FlatI128(v) => v.push(0),
        ColumnData::FlatF64(v) => v.push(0.0),
        ColumnData::FlatBool(v) => v.push(0),
        ColumnData::StringView { views, .. } => views.push(StringView::EMPTY),
        ColumnData::Constant { len, .. } => {
            *len = row + 1;
            return;
        }
        _ => {}
    }
    col.set_null(row);
}

/// Lock-free parallel [`MorselSource`] scanning line-delimited text with a compiled [`PegEngine`].
pub struct PegBatchSource<'src> {
    engine: Arc<PegEngine>,
    src: &'src [u8],
    opts: PegBatchOptions,
    schema: Vec<LogicalType>,
    morsels: Vec<(usize, usize, usize)>,
    next_morsel: AtomicUsize,
}

impl<'src> PegBatchSource<'src> {
    /// Creates a parallel [`PegBatchSource`] partitioning `src` into line-aligned ~256 KiB morsels.
    #[must_use]
    pub fn new(engine: Arc<PegEngine>, src: &'src [u8], opts: PegBatchOptions) -> Self {
        let (schema, mut morsels, mut pos, mut lno) = (
            engine.batch_schema(opts.include_loc),
            Vec::new(),
            0usize,
            1usize,
        );
        while pos < src.len() {
            let g = (pos + 256 * 1024).min(src.len());
            let end = if g >= src.len() {
                src.len()
            } else {
                memchr::memchr(b'\n', &src[g..]).map_or(src.len(), |r| g + r + 1)
            };
            morsels.push((pos, end, lno));
            if opts.include_loc {
                lno += memchr::memchr_iter(b'\n', &src[pos..end]).count();
            }
            pos = end;
        }
        Self {
            engine,
            src,
            opts,
            schema,
            morsels,
            next_morsel: AtomicUsize::new(0),
        }
    }
}

/// Per-morsel scan cursor for [`PegBatchSource`].
pub struct PegMorsel(usize, usize, usize, u64, u32);
/// Reusable worker-local scratch for [`PegBatchSource`].
pub struct PegWorkerState(PegScratch);

impl<'src> MorselSource<'src> for PegBatchSource<'src> {
    type Morsel = PegMorsel;
    type WorkerState = PegWorkerState;
    fn schema(&self) -> &[LogicalType] {
        &self.schema
    }
    fn suggested_parallelism(&self) -> usize {
        self.morsels.len().max(1)
    }
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        let i = self.next_morsel.fetch_add(1, Ordering::Relaxed);
        self.morsels
            .get(i)
            .map(|&(p, e, l)| PegMorsel(p, e, l, i as u64, 0))
    }
    fn new_worker_state(&self) -> Self::WorkerState {
        PegWorkerState(PegScratch::new())
    }
    fn next_batch(
        &self,
        m: &mut Self::Morsel,
        st: &mut Self::WorkerState,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, crate::model::SourceError> {
        let bsz = self.opts.batch_size.clamp(1, BATCH_SIZE);
        if out.columns.len() == self.schema.len()
            && out
                .columns
                .iter()
                .zip(&self.schema)
                .all(|(c, t)| c.logical_type == *t)
        {
            out.clear_for_reuse();
        } else {
            *out = VectorBatch::new_with_schema(&self.schema, bsz);
        }
        self.engine
            .fill_lines_batch(
                self.src, &mut m.0, m.1, &mut m.2, bsz, &self.opts, &mut st.0, out, cancel,
            )
            .map_err(|e| match e {
                ScanErr::Cancel => crate::model::SourceError::new(
                    "peg",
                    crate::model::SourceErrorKind::Cancelled,
                    "scan cancelled",
                ),
                ScanErr::Peg(p) => crate::model::SourceError::new(
                    "peg",
                    crate::model::SourceErrorKind::Corrupt,
                    p.to_string(),
                ),
            })?;
        if out.raw_len == 0 {
            return Ok(false);
        }
        out.batch_seq = (m.3 << 32) | u64::from(m.4);
        m.4 += 1;
        Ok(true)
    }
}

enum TapeWork {
    Val(usize, usize, u32, u32),
    Items(usize, usize, NodeKind, usize),
    CapVal(usize, usize),
    Close(u32, NodeKind),
}

struct TapeBuilder<'a, 'src> {
    prog: &'a PegProgram,
    out: TapeOut<'src>,
    inp: &'src [u8],
    caps: &'a [CapSlot],
    ends: &'a [u32],
}
impl TapeBuilder<'_, '_> {
    fn next_end(&self, k: usize, hi: usize) -> usize {
        (self.ends[k] as usize).min(hi).max(k + 1)
    }

    fn build(&mut self, end_pos: u32) -> Result<(), PegError> {
        let mut stack = vec![TapeWork::Val(0, self.caps.len(), 0, end_pos)];
        while let Some(task) = stack.pop() {
            match task {
                TapeWork::Val(lo, hi, lo_b, hi_b) => {
                    if lo >= hi {
                        self.out.coerced(self.inp, lo_b, hi_b, CoerceKind::None)?;
                        continue;
                    }
                    let (s0, e0) = (self.caps[lo], self.next_end(lo, hi));
                    if is_open_cap(s0.kind)
                        && e0 == hi
                        && self.caps[e0 - 1].kind == CapEventKind::CloseContainer as u8
                    {
                        let nk = container_kind(s0.kind);
                        self.out.open(s0.lo, s0.hi, nk)?;
                        stack.push(TapeWork::Close(s0.hi, nk));
                        stack.push(TapeWork::Items(lo + 1, e0 - 1, nk, 0));
                    } else if s0.kind == CapEventKind::Capture as u8
                        && s0.payload == u32::from(UNNAMED_FIELD)
                        && e0 == hi
                    {
                        stack.push(TapeWork::CapVal(lo, e0));
                    } else {
                        let (mut named, mut k) = (false, lo);
                        while k < hi {
                            if is_named_slot(self.caps[k]) {
                                named = true;
                                break;
                            }
                            k = self.next_end(k, hi);
                        }
                        let wk = if named {
                            NodeKind::Object
                        } else {
                            NodeKind::Array
                        };
                        self.out.open(lo_b, hi_b, wk)?;
                        stack.push(TapeWork::Close(hi_b, wk));
                        stack.push(TapeWork::Items(lo, hi, wk, 0));
                    }
                }
                TapeWork::Items(mut lo, hi, parent, mut anon) => {
                    while lo < hi {
                        let (s, next) = (self.caps[lo], self.next_end(lo, hi));
                        if s.kind == CapEventKind::CloseContainer as u8 {
                            lo += 1;
                            continue;
                        }
                        if is_named_slot(s) {
                            let (fi, sp) = if s.kind == CapEventKind::Const as u8 {
                                (s.hi as usize, (s.lo, s.lo))
                            } else {
                                (s.payload as usize, (s.lo, s.hi))
                            };
                            if parent == NodeKind::Array {
                                self.out.open(sp.0, sp.1, NodeKind::Object)?;
                            }
                            self.out.key(self.prog.fields[fi].name.as_bytes(), sp)?;
                            if s.kind == CapEventKind::Const as u8 {
                                self.out
                                    .const_val(&self.prog.consts[s.payload as usize], s.lo)?;
                                if parent == NodeKind::Array {
                                    self.out.close(sp.1, NodeKind::Object)?;
                                }
                                lo = next;
                                continue;
                            }
                            if next < hi {
                                stack.push(TapeWork::Items(next, hi, parent, anon));
                            }
                            if parent == NodeKind::Array {
                                stack.push(TapeWork::Close(sp.1, NodeKind::Object));
                            }
                            stack.push(TapeWork::CapVal(lo, next));
                            break;
                        }
                        if parent == NodeKind::Object {
                            let ak = format!("_{anon}");
                            anon += 1;
                            self.out.key(ak.as_bytes(), (s.lo, s.hi))?;
                        }
                        if next < hi {
                            stack.push(TapeWork::Items(next, hi, parent, anon));
                        }
                        if is_open_cap(s.kind) {
                            let nk = container_kind(s.kind);
                            let ih = next
                                - usize::from(
                                    self.caps[next - 1].kind == CapEventKind::CloseContainer as u8,
                                );
                            self.out.open(s.lo, s.hi, nk)?;
                            stack.push(TapeWork::Close(s.hi, nk));
                            stack.push(TapeWork::Items(lo + 1, ih, nk, 0));
                        } else {
                            stack.push(TapeWork::CapVal(lo, next));
                        }
                        break;
                    }
                }
                TapeWork::CapVal(idx, next) => {
                    let s = self.caps[idx];
                    if self.caps[idx + 1..next]
                        .iter()
                        .any(|&c| is_open_cap(c.kind) || is_named_slot(c))
                    {
                        stack.push(TapeWork::Val(idx + 1, next, s.lo, s.hi));
                        continue;
                    }
                    let mut c = CoerceKind::from_u8(s.coerce).unwrap_or(CoerceKind::None);
                    if c == CoerceKind::None
                        && idx + 1 < next
                        && self.caps[idx + 1].kind == CapEventKind::Capture as u8
                        && self.caps[idx + 1].payload == u32::from(UNNAMED_FIELD)
                        && self.caps[idx + 1].lo == s.lo
                        && self.caps[idx + 1].hi == s.hi
                    {
                        c = CoerceKind::from_u8(self.caps[idx + 1].coerce)
                            .unwrap_or(CoerceKind::None);
                    }
                    self.out.coerced(self.inp, s.lo, s.hi, c)?;
                }
                TapeWork::Close(hi_b, kind) => self.out.close(hi_b, kind)?,
            }
        }
        Ok(())
    }
}

fn is_open_cap(k: u8) -> bool {
    k == CapEventKind::OpenObj as u8 || k == CapEventKind::OpenArr as u8
}
fn container_kind(k: u8) -> NodeKind {
    if k == CapEventKind::OpenObj as u8 {
        NodeKind::Object
    } else {
        NodeKind::Array
    }
}
fn is_named_slot(s: CapSlot) -> bool {
    (s.kind == CapEventKind::Capture as u8 && s.payload != u32::from(UNNAMED_FIELD))
        || s.kind == CapEventKind::Const as u8
}
fn ascii_flag(b: &[u8]) -> u16 {
    if b.is_ascii() {
        node_flags::PURE_ASCII
    } else {
        0
    }
}

fn parse_coercion(sl: &[u8], c: CoerceKind) -> Option<ParsedCapVal> {
    match c {
        CoerceKind::None | CoerceKind::Str => Some(ParsedCapVal::None),
        CoerceKind::Int => parse_i64_fast(sl).map(ParsedCapVal::Int),
        CoerceKind::Float => parse_f64_fast(sl).map(ParsedCapVal::Float),
        CoerceKind::Bool => parse_bool_word(sl).map(ParsedCapVal::Bool),
        CoerceKind::Date => parse_date32_ymd(sl).map(ParsedCapVal::Date),
        CoerceKind::Timestamp => {
            parse_timestamp64_iso8601(sl, TimeUnit::Microsecond, false).map(ParsedCapVal::Timestamp)
        }
        CoerceKind::Null => (sl == b"null").then_some(ParsedCapVal::None),
    }
}

fn scan_ascii_class(inp: &[u8], mut pos: usize, cls: &CharClass) -> usize {
    while pos + 8 <= inp.len() {
        let w = u64::from_le_bytes(inp[pos..pos + 8].try_into().unwrap());
        if (w & 0x8080_8080_8080_8080) != 0 || !(0..8).all(|k| cls.matches_ascii(inp[pos + k])) {
            break;
        }
        pos += 8;
    }
    while pos < inp.len() && inp[pos] < 128 && cls.matches_ascii(inp[pos]) {
        pos += 1;
    }
    pos
}

fn match_class_at(inp: &[u8], pos: usize, cls: &CharClass) -> Option<usize> {
    let &b = inp.get(pos)?;
    if b < 128 {
        return cls.matches_ascii(b).then_some(1);
    }
    let w = utf8_char_width(inp, pos)?;
    let c = core::str::from_utf8(&inp[pos..pos + w])
        .ok()?
        .chars()
        .next()?;
    cls.matches_char(c).then_some(w)
}

fn utf8_char_width(inp: &[u8], pos: usize) -> Option<usize> {
    let w = match *inp.get(pos)? {
        0..=127 => return Some(1),
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => return None,
    };
    core::str::from_utf8(inp.get(pos..pos + w)?).ok().map(|_| w)
}

/// Maps byte `offset` in `src` to 1-based `(line, col)` counting UTF-8 codepoints.
#[must_use]
pub fn offset_to_line_col(src: &[u8], offset: usize) -> (usize, usize) {
    let (end, mut line, mut ls) = (offset.min(src.len()), 1usize, 0usize);
    for p in memchr::memchr_iter(b'\n', &src[..end]) {
        (line, ls) = (line + 1, p + 1);
    }
    let col = core::str::from_utf8(&src[ls..end]).map_or(end - ls + 1, |s| s.chars().count() + 1);
    (line, col)
}

fn esc_byte(b: u8) -> String {
    match b {
        b'\n' => String::from("\\n"),
        b'\r' => String::from("\\r"),
        b'\t' => String::from("\\t"),
        0x20..=0x7E => String::from(b as char),
        _ => format!("\\x{b:02X}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::NeverCancel;
    use crate::ir::auto::{CapField, FirstSet, PegRuleInfo};
    use crate::model::columnar::BufferBackingList;

    #[test]
    fn mixed_const_str_and_outline_capture_preserves_buffer_indices() {
        // Row 0 emits a >12B ConstVal::Str on 'A'; row 1 captures a >12B slice on 'B'.
        let long_const = "constant_string_exceeding_inline_len";
        let prog = PegProgram {
            rules: vec![PegRuleInfo {
                name: String::from("entry"),
                entry_pc: 0,
                is_lexical: true,
                is_silent: false,
                emits_captures: true,
                memo_slot: None,
                first: FirstSet::EMPTY,
            }],
            entry_rule: 0,
            skip_rule: None,
            skip_pc: None,
            insts: vec![
                PegInstr::Choice(4, 0),
                PegInstr::Char(b'A'),
                PegInstr::EmitConst(0, 0),
                PegInstr::Commit(10),
                PegInstr::Char(b'B'),
                PegInstr::OpenCap(0, CoerceKind::Str),
                PegInstr::Choice(9, 0),
                PegInstr::Any,
                PegInstr::PartialCommit(7),
                PegInstr::CloseCap,
                PegInstr::Return,
            ],
            bytes: Vec::new(),
            classes: Vec::new(),
            regexes: Vec::new(),
            fields: vec![CapField {
                name: String::from("v"),
                ty: LogicalType::Utf8,
                coerce: CoerceKind::Str,
            }],
            consts: vec![ConstVal::Str(String::from(long_const))],
            memo_count: 0,
            auto_cuts: 0,
        };
        let eng = Arc::new(PegEngine::new(prog).unwrap());
        let src = b"A\nBcaptured_slice_exceeding_inline_len\n";
        let bs = PegBatchSource::new(eng, src, PegBatchOptions::default());
        let mut m = bs.claim_morsel().unwrap();
        let mut st = bs.new_worker_state();
        let mut batch = VectorBatch::new_with_schema(bs.schema(), 16);
        assert!(
            bs.next_batch(&mut m, &mut st, &mut batch, &NeverCancel)
                .unwrap()
        );
        assert_eq!(batch.raw_len, 2);
        let ColumnData::StringView { views, buffers } = &batch.columns[0].data else {
            panic!("expected StringView");
        };
        let bufs: &[BufferBacking<'_>] = match buffers {
            BufferBackingList::Empty => &[],
            BufferBackingList::One(b) => core::slice::from_ref(b),
            BufferBackingList::Many(v) => v.as_slice(),
        };
        assert_eq!(views[0].as_bytes(bufs), long_const.as_bytes());
        assert_eq!(
            views[1].as_bytes(bufs),
            b"captured_slice_exceeding_inline_len"
        );
    }

    #[test]
    fn parse_to_tape_handles_deep_nesting_without_stack_overflow() {
        // Grammar: expr <- '(' @[ expr ] ')' / 'x'
        let prog = PegProgram {
            rules: vec![PegRuleInfo {
                name: String::from("expr"),
                entry_pc: 0,
                is_lexical: true,
                is_silent: false,
                emits_captures: true,
                memo_slot: None,
                first: FirstSet::EMPTY,
            }],
            entry_rule: 0,
            skip_rule: None,
            skip_pc: None,
            insts: vec![
                PegInstr::Choice(7, 0),
                PegInstr::Char(b'('),
                PegInstr::OpenArr,
                PegInstr::Call(0),
                PegInstr::CloseContainer,
                PegInstr::Char(b')'),
                PegInstr::Commit(8),
                PegInstr::Char(b'x'),
                PegInstr::Return,
            ],
            bytes: Vec::new(),
            classes: Vec::new(),
            regexes: Vec::new(),
            fields: Vec::new(),
            consts: Vec::new(),
            memo_count: 0,
            auto_cuts: 0,
        };
        let eng = PegEngine::new(prog).unwrap();
        let depth = 3_000usize;
        let mut input = Vec::with_capacity(depth * 2 + 1);
        input.resize(depth, b'(');
        input.push(b'x');
        input.resize(depth * 2 + 1, b')');
        let mut sc = PegScratch::new();
        let res = eng
            .parse_to_tape(&input, false, &PegLimits::default(), &mut sc)
            .unwrap();
        assert_eq!(res.end_pos, input.len());
        assert_eq!(res.tape.nodes()[0].kind(), Some(NodeKind::Array));
    }
}
