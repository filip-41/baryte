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

use crate::host::{CancelToken, IoError, ReadAt};
use crate::io::SlabPool;
use crate::ir::auto::{
    CharClass, CoerceKind, ConstVal, MAX_MEMO_SLOTS, PegInstr, PegProgram, UNNAMED_FIELD,
};
use crate::model::columnar::MorselSource;
use crate::model::columnar::parse_num::{
    parse_bool_word, parse_date32_ymd, parse_f64_fast, parse_i64_fast, parse_timestamp64_iso8601,
};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, ColumnData, ColumnVector, LogicalType, StringView,
    TimeUnit, TrackedBuf, VectorBatch,
};
use crate::model::{
    DemandSink, NodeIdx, NodeKind, NodeRole, SinkAction, SourceError, SourceErrorKind, TapeSink,
    TreeTape, node_flags,
};

use super::regex::{CompiledRegex, RegexError, RegexOptions, RegexScratch};

/// Sliding-window byte width of the fixed-size Packrat ring cache (`W = 4096`).
pub(crate) const PACKRAT_WINDOW_BYTES: usize = 4096;
/// Maximum memoized nonterminals per position in the Packrat ring cache (`8`).
pub(crate) const PACKRAT_SLOTS_PER_POS: usize = MAX_MEMO_SLOTS;
/// Exact fixed byte ceiling of the Packrat sliding-window table (`4096 * 8 * 8 B = 256 KiB`).
pub const PACKRAT_TABLE_BYTES: usize = PACKRAT_WINDOW_BYTES * PACKRAT_SLOTS_PER_POS * 8;
/// Default VM instruction step budget per parse call.
pub(crate) const DEFAULT_MAX_STEPS: u64 = 10_000_000;
/// Default maximum call-stack depth.
pub(crate) const DEFAULT_MAX_DEPTH: usize = 4096;
/// Default maximum capture events per match.
pub(crate) const DEFAULT_MAX_CAPTURES: usize = 1_048_576;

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
    /// Maximum VM instruction steps (`0` = `DEFAULT_MAX_STEPS`).
    pub max_steps: u64,
    /// Maximum rule call-stack depth (`0` = `DEFAULT_MAX_DEPTH`).
    pub max_depth: usize,
    /// Maximum capture slots (`0` = `DEFAULT_MAX_CAPTURES`).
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
        const fn nz(v: usize, d: usize) -> usize {
            if v == 0 { d } else { v }
        }
        Self {
            max_steps: if self.max_steps == 0 {
                DEFAULT_MAX_STEPS
            } else {
                self.max_steps
            },
            max_depth: nz(self.max_depth, DEFAULT_MAX_DEPTH),
            max_captures: nz(self.max_captures, DEFAULT_MAX_CAPTURES),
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
            Self::LimitExceeded(st) => write!(
                f,
                "PEG resource limit exceeded ({})",
                match st {
                    PegStatus::StepsLimit => "step budget",
                    PegStatus::DepthLimit => "call-stack depth",
                    PegStatus::CapturesLimit => "capture limit",
                    PegStatus::NoMatch => "no match",
                    PegStatus::InvalidRule => "unknown rule",
                    PegStatus::Ok => "ok",
                }
            ),
            Self::InvalidRule => f.write_str("unknown PEG rule"),
            Self::Tape(m) => write!(f, "PEG tape error: {m}"),
        }
    }
}
impl core::error::Error for PegError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Regex(e) => Some(e),
            _ => None,
        }
    }
}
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

/// Precomputed 16-byte Shufti nibble lookup tables for an ASCII [`CharClass`].
#[derive(Debug, Clone, Copy)]
struct ShuftiLut {
    lo: [u8; 16],
    hi: [u8; 16],
    /// Optional single contiguous ASCII range `(lo, len)` (`b.wrapping_sub(lo) <= len`) for fast
    /// `< 16 B` tails (e.g. `[0-9]`, `[A-Z]`).
    range: Option<(u8, u8)>,
}

#[derive(Debug, Clone, Copy)]
enum ExecInstr {
    Raw(PegInstr),
    ShuftiSpan(u32, u8),
    SkipToBytes(u8, [u8; 3], u8, u32),
    SkipLoop(u8, [u8; 3], u32),
}

const MAX_LINEAR_FIELDS: usize = 32;

#[derive(Debug, Clone, Copy)]
enum LinearOp {
    Char(u8),
    Literal(u32, u32),
    ShuftiSpan(u32, u8),
    Skip(u8, [u8; 3], u8, u32),
    OpenCap,
    CloseCap(u16, CoerceKind),
    CapShufti(u16, CoerceKind, u32, u8),
    CapSkip(u16, CoerceKind, u8, [u8; 3], u8, u32),
}

#[inline(always)]
fn memchr_small(n: u8, bs: [u8; 3], hay: &[u8]) -> Option<usize> {
    match n {
        1 => memchr::memchr(bs[0], hay),
        2 => memchr::memchr2(bs[0], bs[1], hay),
        _ => memchr::memchr3(bs[0], bs[1], bs[2], hay),
    }
}

/// Precompiled straight-line record plan bypassing VM stack/capture-slot overhead in batch scans.
#[derive(Debug)]
struct LinearPlan {
    ops: Vec<LinearOp>,
    step_count: u64,
    cap_count: usize,
    all_fields_present: bool,
}

/// Immutable, thread-safe (`Send + Sync`) cut-bounded `~peg` execution engine.
#[derive(Debug)]
pub struct PegEngine {
    program: PegProgram,
    regexes: Vec<CompiledRegex>,
    shufti: Vec<ShuftiLut>,
    exec_insts: Vec<ExecInstr>,
    linear_plan: Option<LinearPlan>,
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
    fn push(
        &mut self,
        out: (<TapeSink<'src> as DemandSink>::Regs, SinkAction),
        sp: (u32, u32),
    ) -> Result<(), PegError> {
        self.check(out)?;
        self.spans.push(sp);
        Ok(())
    }
    fn open(&mut self, pos: u32, hi: u32, nk: NodeKind) -> Result<(), PegError> {
        let o = self
            .sink
            .on_open(self.r, u64::from(pos), nk, NodeRole::Value);
        self.push(o, (pos, hi))
    }
    fn close(&mut self, pos: u32, nk: NodeKind) -> Result<(), PegError> {
        let o = self.sink.on_close(self.r, u64::from(pos), nk);
        self.check(o)
    }
    fn bytes_node(&mut self, b: &[u8], role: NodeRole, sp: (u32, u32)) -> Result<(), PegError> {
        let o = self
            .sink
            .on_scalar_bytes(self.r, b, NodeKind::String, role, ascii_flag(b));
        self.push(o, sp)
    }
    fn key(&mut self, kb: &[u8], sp: (u32, u32)) -> Result<(), PegError> {
        self.bytes_node(kb, NodeRole::Key, sp)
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
        self.push(o, sp)
    }
    fn emit_span(&mut self, lo: u32, hi: u32, nk: NodeKind, flags: u16) -> Result<(), PegError> {
        let o = self
            .sink
            .on_scalar(self.r, u64::from(lo), hi - lo, nk, NodeRole::Value, flags);
        self.push(o, (lo, hi))
    }
    fn emit_bool(&mut self, b: bool, sp: (u32, u32)) -> Result<(), PegError> {
        self.emit_span(
            sp.0,
            sp.1,
            if b { NodeKind::True } else { NodeKind::False },
            0,
        )
    }
    fn coerced(
        &mut self,
        inp: &'src [u8],
        lo: u32,
        hi: u32,
        c: CoerceKind,
    ) -> Result<(), PegError> {
        let (sl, sp) = (&inp[lo as usize..hi as usize], (lo, hi));
        match c {
            CoerceKind::Int => {
                self.emit_typed(parse_i64_fast(sl).unwrap_or(0) as u64, 0, NodeKind::Int, sp)
            }
            CoerceKind::Float => self.emit_typed(
                parse_f64_fast(sl).unwrap_or(0.0).to_bits(),
                0,
                NodeKind::Float,
                sp,
            ),
            CoerceKind::Date => self.emit_typed(
                i64::from(parse_date32_ymd(sl).unwrap_or(0)) as u64,
                0,
                NodeKind::Date32,
                sp,
            ),
            CoerceKind::Timestamp => self.emit_typed(
                parse_timestamp64_iso8601(sl, TimeUnit::Microsecond, false).unwrap_or(0) as u64,
                u32::from(TimeUnit::Microsecond as u8) << 16,
                NodeKind::Timestamp64,
                sp,
            ),
            CoerceKind::Bool => self.emit_bool(parse_bool_word(sl).unwrap_or(false), sp),
            CoerceKind::Null => self.emit_span(lo, hi, NodeKind::Null, 0),
            CoerceKind::None | CoerceKind::Str => {
                self.emit_span(lo, hi, NodeKind::String, ascii_flag(sl))
            }
        }
    }
    fn const_val(&mut self, cv: &ConstVal, pos: u32) -> Result<(), PegError> {
        let sp = (pos, pos);
        match cv {
            ConstVal::Int(n) => self.emit_typed(*n as u64, 0, NodeKind::Int, sp),
            ConstVal::Float(f) => self.emit_typed(f.to_bits(), 0, NodeKind::Float, sp),
            ConstVal::Str(s) => self.bytes_node(s.as_bytes(), NodeRole::Value, sp),
            ConstVal::Bool(b) => self.emit_bool(*b, sp),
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
    /// Builds a [`PegEngine`] from a compiled [`PegProgram`], precompiling embedded anchored DFAs,
    /// Shufti nibble lookup tables for ASCII character classes, and `memchr` skip instructions.
    pub fn new(program: PegProgram) -> Result<Self, PegError> {
        let regexes = program
            .regexes
            .iter()
            .map(|s| CompiledRegex::compile(&s.pattern, &RegexOptions::from_spec(s)))
            .collect::<Result<Vec<_>, _>>()?;
        let shufti: Vec<ShuftiLut> = program.classes.iter().map(build_shufti_lut).collect();
        let exec_insts = compile_exec_insts(&program);
        let linear_plan = compile_linear_plan(&program, &exec_insts);
        Ok(Self {
            program,
            regexes,
            shufti,
            exec_insts,
            linear_plan,
        })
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
    /// Executes a specific grammar rule (by name) on `input` and flushes captures into a
    /// zero-copy [`TreeTape`] with `loc()` spans.
    pub fn parse_to_tape_with_rule<'src>(
        &self,
        input: &'src [u8],
        rule: &str,
        partial: bool,
        lim: &PegLimits,
        sc: &mut PegScratch,
    ) -> Result<PegTapeResult<'src>, PegError> {
        let m = self.parse_with_rule(input, rule, partial, lim, sc)?;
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
                BatchBacking::Borrowed(input),
                0,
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
                let end = self.scan_shufti(c, inp, pos);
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

    #[inline(always)]
    fn scan_shufti(&self, c: u32, inp: &[u8], pos: usize) -> usize {
        let lut = &self.shufti[c as usize];
        let tail = &inp[pos..];
        if tail.len() >= 16 {
            return pos + crate::kern::utf8::scan_ascii_shufti(tail, &lut.lo, &lut.hi);
        }
        if let Some((lo, span)) = lut.range {
            let mut i = 0usize;
            while i < tail.len() && tail[i].wrapping_sub(lo) <= span {
                i += 1;
            }
            return pos + i;
        }
        pos + crate::kern::utf8::scan_ascii_shufti(tail, &lut.lo, &lut.hi)
    }

    #[inline(always)]
    fn scan_skip_bytes(
        &self,
        rel_opt: Option<usize>,
        inp: &[u8],
        pos: usize,
        min: u8,
        cls_idx: u32,
    ) -> Option<usize> {
        let tail = &inp[pos..];
        let rel = rel_opt.unwrap_or(tail.len());
        if tail[..rel].is_ascii() {
            return (rel >= usize::from(min)).then_some(pos + rel);
        }
        let cls = &self.program.classes[cls_idx as usize];
        let (mut cur, mut cnt) = (pos, 0usize);
        while let Some(w) = match_class_at(inp, cur, cls) {
            (cur, cnt) = (cur + w, cnt + 1);
        }
        (cnt >= usize::from(min)).then_some(cur)
    }

    #[inline(always)]
    fn scan_skip_loop(rel_opt: Option<usize>, inp: &[u8], pos: usize) -> usize {
        let tail = &inp[pos..];
        let rel = rel_opt.unwrap_or(tail.len());
        if tail[..rel].is_ascii() {
            return pos + rel;
        }
        let limit = pos + rel;
        let mut cur = pos;
        while cur < limit {
            let Some(w) = utf8_char_width(inp, cur) else {
                break;
            };
            cur += w;
        }
        cur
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
        let (exec_insts, rules, (bc, bch)) = (&self.exec_insts, &self.program.rules, cfg.base);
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
            let Some(&einst) = exec_insts.get(pc as usize) else {
                return tr.done(PegStatus::InvalidRule, pos);
            };
            let (p32, emit) = (pos as u32, cfg.emit && sup == 0);
            match einst {
                ExecInstr::ShuftiSpan(c, m) => {
                    let end = self.scan_shufti(c, inp, pos);
                    if end - pos >= usize::from(m) {
                        (pos, pc) = (end, pc + 1);
                    } else {
                        tr.fail_at(sup, pos, rule, || {
                            self.program.classes[c as usize].raw.clone()
                        });
                        fail = true;
                    }
                }
                ExecInstr::SkipToBytes(n, bs, m, c) => {
                    let rel = memchr_small(n, bs, &inp[pos..]);
                    if let Some(next) = self.scan_skip_bytes(rel, inp, pos, m, c) {
                        (pos, pc) = (next, pc + 1);
                    } else {
                        tr.fail_at(sup, pos, rule, || {
                            self.program.classes[c as usize].raw.clone()
                        });
                        fail = true;
                    }
                }
                ExecInstr::SkipLoop(n, bs, next_pc) => {
                    pos = Self::scan_skip_loop(memchr_small(n, bs, &inp[pos..]), inp, pos);
                    pc = next_pc;
                }
                ExecInstr::Raw(PegInstr::Char(b)) => {
                    if inp.get(pos) == Some(&b) {
                        (pos, pc) = (pos + 1, pc + 1);
                    } else {
                        tr.fail_at(sup, pos, rule, || format!("'{}'", esc_byte(b)));
                        fail = true;
                    }
                }
                ExecInstr::Raw(PegInstr::Literal(o, l)) => {
                    let lit = self.program.literal_bytes(o, l);
                    if inp[pos..].starts_with(lit) {
                        (pos, pc) = (pos + lit.len(), pc + 1);
                    } else {
                        tr.fail_at(sup, pos, rule, || {
                            format!("'{}'", String::from_utf8_lossy(lit))
                        });
                        fail = true;
                    }
                }
                ExecInstr::Raw(
                    inst @ (PegInstr::TestChar(_, alt) | PegInstr::TestCharset(_, alt)),
                ) => {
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
                ExecInstr::Raw(
                    inst @ (PegInstr::Charset(_)
                    | PegInstr::SimdSpan(..)
                    | PegInstr::Span(..)
                    | PegInstr::Any
                    | PegInstr::RegexMatch(_)),
                ) => {
                    if let Some(next) = self.match_term(inst, inp, pos, &mut sc.regex_scratch) {
                        (pos, pc) = (next, pc + 1);
                    } else {
                        tr.fail_at(sup, pos, rule, || self.inst_label(inst));
                        fail = true;
                    }
                }
                ExecInstr::Raw(PegInstr::Choice(alt, pred)) => {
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
                ExecInstr::Raw(PegInstr::Commit(t)) => {
                    if sc.choices.len() > bch {
                        sup = sc.choices.pop().unwrap().5;
                    }
                    pc = t;
                }
                ExecInstr::Raw(PegInstr::PartialCommit(t)) => {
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
                ExecInstr::Raw(PegInstr::BackCommit(t)) => {
                    let _ = sc.pop_restore(bch, &mut pos, &mut rule, &mut sup);
                    pc = t;
                }
                ExecInstr::Raw(PegInstr::FailTwice) => {
                    let _ = sc.pop_restore(bch, &mut pos, &mut rule, &mut sup);
                    fail = true;
                }
                ExecInstr::Raw(PegInstr::Fail) => fail = true,
                ExecInstr::Raw(PegInstr::Cut) => {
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
                ExecInstr::Raw(PegInstr::Jump(t)) => pc = t,
                ExecInstr::Raw(PegInstr::Call(rid)) => {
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
                ExecInstr::Raw(PegInstr::Return) => {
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
                ExecInstr::Raw(PegInstr::OpenCap(fi, c)) => {
                    let s = CapSlot::new(p32, p32, u32::from(fi), CapEventKind::Capture, c as u8);
                    if !sc.open_slot(cfg.lim.max_captures, emit, s, CapMode::Emit, c) {
                        return tr.done(PegStatus::CapturesLimit, pos);
                    }
                    pc += 1;
                }
                ExecInstr::Raw(PegInstr::CloseCap) => {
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
                ExecInstr::Raw(PegInstr::OpenObj | PegInstr::OpenArr) => {
                    let k = if matches!(einst, ExecInstr::Raw(PegInstr::OpenObj)) {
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
                ExecInstr::Raw(PegInstr::CloseContainer) => {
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
                ExecInstr::Raw(PegInstr::EmitConst(fi, cid)) => {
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
                ExecInstr::Raw(PegInstr::End) => return tr.done(PegStatus::Ok, pos),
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

    #[inline]
    fn exec_linear_line(
        &self,
        plan: &LinearPlan,
        line: &[u8],
        partial: bool,
        spans: &mut [(u32, u32); MAX_LINEAR_FIELDS],
        parsed: &mut [ParsedCapVal; MAX_LINEAR_FIELDS],
    ) -> Option<usize> {
        let mut pos = 0usize;
        let mut cap_lo = 0usize;
        for &op in &plan.ops {
            match op {
                LinearOp::Char(b) => {
                    if line.get(pos) != Some(&b) {
                        return None;
                    }
                    pos += 1;
                }
                LinearOp::Literal(o, l) => {
                    let lit = self.program.literal_bytes(o, l);
                    if !line[pos..].starts_with(lit) {
                        return None;
                    }
                    pos += lit.len();
                }
                LinearOp::ShuftiSpan(c, m) => {
                    let end = self.scan_shufti(c, line, pos);
                    if end - pos < usize::from(m) {
                        return None;
                    }
                    pos = end;
                }
                LinearOp::Skip(n, bs, m, c) => {
                    pos =
                        self.scan_skip_bytes(memchr_small(n, bs, &line[pos..]), line, pos, m, c)?;
                }
                LinearOp::OpenCap => cap_lo = pos,
                LinearOp::CloseCap(fi, coerce) => {
                    let f = fi as usize;
                    spans[f] = (cap_lo as u32, pos as u32);
                    if !matches!(coerce, CoerceKind::None | CoerceKind::Str) {
                        parsed[f] = parse_coercion(&line[cap_lo..pos], coerce)?;
                    }
                }
                LinearOp::CapShufti(fi, coerce, c, m) => {
                    let (lo, end) = (pos, self.scan_shufti(c, line, pos));
                    if end - lo < usize::from(m) {
                        return None;
                    }
                    let f = fi as usize;
                    spans[f] = (lo as u32, end as u32);
                    if !matches!(coerce, CoerceKind::None | CoerceKind::Str) {
                        parsed[f] = parse_coercion(&line[lo..end], coerce)?;
                    }
                    pos = end;
                }
                LinearOp::CapSkip(fi, coerce, n, bs, m, c) => {
                    let lo = pos;
                    let end =
                        self.scan_skip_bytes(memchr_small(n, bs, &line[lo..]), line, lo, m, c)?;
                    let f = fi as usize;
                    spans[f] = (lo as u32, end as u32);
                    if !matches!(coerce, CoerceKind::None | CoerceKind::Str) {
                        parsed[f] = parse_coercion(&line[lo..end], coerce)?;
                    }
                    pos = end;
                }
            }
        }
        if !partial && pos != line.len() {
            return None;
        }
        Some(pos)
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_lines_batch<'a, 'out>(
        &self,
        src: &[u8],
        backing: BatchBacking<'a, 'out>,
        file_off: usize,
        pos: &mut usize,
        end: usize,
        lno: &mut usize,
        bsz: usize,
        opts: &PegBatchOptions,
        sc: &mut PegScratch,
        out: &mut VectorBatch<'out>,
        cancel: &dyn CancelToken,
    ) -> Result<(), ScanErr> {
        let nf = self.program.fields.len();
        sc.batch_full_buf.clear();
        sc.batch_full_buf.resize(nf, None);
        let lim = opts.limits.resolved();
        let linear = self.linear_plan.as_ref().filter(|p| {
            p.all_fields_present && p.step_count <= lim.max_steps && p.cap_count <= lim.max_captures
        });
        let mut spans = [(0u32, 0u32); MAX_LINEAR_FIELDS];
        let mut parsed = [ParsedCapVal::None; MAX_LINEAR_FIELDS];
        if linear.is_none() {
            sc.batch_seen.resize(nf, None);
        }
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
            let row = out.raw_len;
            let matched_end = if let Some(plan) = linear {
                if line.len() <= u32::MAX as usize
                    && let Some(ep) =
                        self.exec_linear_line(plan, line, opts.partial, &mut spans, &mut parsed)
                {
                    for (fi, col) in out.columns.iter_mut().take(nf).enumerate() {
                        let (abs_lo, abs_hi) =
                            (st + spans[fi].0 as usize, st + spans[fi].1 as usize);
                        append_slice_col(
                            col,
                            row,
                            backing,
                            abs_lo,
                            &src[abs_lo..abs_hi],
                            parsed[fi],
                            &mut sc.batch_full_buf[fi],
                        );
                    }
                    Some(ep)
                } else if !opts.skip_unmatched {
                    self.run_rule(
                        line,
                        self.program.entry_rule,
                        opts.partial,
                        true,
                        true,
                        &opts.limits,
                        sc,
                    )
                    .map_err(ScanErr::Peg)?;
                    None
                } else {
                    None
                }
            } else {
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
                            if let Some(i) = fi.filter(|&i| i < nf) {
                                sc.batch_seen[i] = Some(ci);
                            }
                        }
                        for (fi, col) in out.columns.iter_mut().take(nf).enumerate() {
                            match sc.batch_seen[fi] {
                                Some(ci) if sc.caps[ci].kind == CapEventKind::Const as u8 => {
                                    append_const_col(
                                        col,
                                        row,
                                        &self.program.consts[sc.caps[ci].payload as usize],
                                    );
                                }
                                Some(ci) => {
                                    let s = sc.caps[ci];
                                    let cached = (CoerceKind::Int as u8
                                        ..=CoerceKind::Timestamp as u8)
                                        .contains(&s.coerce)
                                        .then(|| {
                                            sc.coerced_vals[..sc.coerced_len as usize]
                                                .iter()
                                                .rev()
                                                .find_map(|&(idx, v)| {
                                                    (idx == ci as u32).then_some(v)
                                                })
                                        })
                                        .flatten()
                                        .unwrap_or(ParsedCapVal::None);
                                    let (alo, ahi) = (st + s.lo as usize, st + s.hi as usize);
                                    append_slice_col(
                                        col,
                                        row,
                                        backing,
                                        alo,
                                        &src[alo..ahi],
                                        cached,
                                        &mut sc.batch_full_buf[fi],
                                    );
                                }
                                None => append_null_col(col, row),
                            }
                        }
                        Some(m.end_pos)
                    }
                    Err(PegError::NoMatch(_)) if opts.skip_unmatched => None,
                    Err(e) => return Err(ScanErr::Peg(e)),
                }
            };
            if let Some(end_pos) = matched_end {
                if opts.include_loc {
                    push_loc_row(out, nf, row, file_off.saturating_add(st), end_pos, cur_lno);
                }
                out.raw_len = row + 1;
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

fn push_loc_row(
    out: &mut VectorBatch<'_>,
    nf: usize,
    row: usize,
    st: usize,
    end_pos: usize,
    cur_lno: usize,
) {
    if let Some(lc) = out.columns.get_mut(nf)
        && let ColumnData::Struct { fields, len } = &mut lc.data
    {
        for (i, v) in [st as i64, end_pos as i64, cur_lno as i64, 1]
            .into_iter()
            .enumerate()
        {
            if let ColumnData::FlatI64(col) = &mut fields[i].1.data {
                col.push(v);
            }
        }
        *len = row + 1;
    }
}

fn loc_struct_type() -> LogicalType {
    LogicalType::Struct(Arc::from(
        ["offset", "len", "line", "col"].map(|n| (Box::<str>::from(n), LogicalType::Int64)),
    ))
}

#[derive(Clone, Copy)]
enum BatchBacking<'a, 'out> {
    Borrowed(&'out [u8]),
    Tracked(&'a Arc<TrackedBuf>),
}

impl<'out> BatchBacking<'_, 'out> {
    #[inline]
    fn to_buffer_backing(self) -> BufferBacking<'out> {
        match self {
            Self::Borrowed(s) => BufferBacking::Borrowed(s),
            Self::Tracked(t) => BufferBacking::from_tracked(Arc::clone(t)),
        }
    }
}

fn append_slice_col<'a, 'out>(
    col: &mut ColumnVector<'out>,
    row: usize,
    backing: BatchBacking<'a, 'out>,
    lo: usize,
    sl: &[u8],
    cached: ParsedCapVal,
    full_buf_idx: &mut Option<u32>,
) {
    let ok = match &mut col.data {
        ColumnData::FlatI64(v) => {
            let p = match (&col.logical_type, cached) {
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
                    parse_timestamp64_iso8601(sl, *unit, false)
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
                let bi =
                    *full_buf_idx.get_or_insert_with(|| buffers.push(backing.to_buffer_backing()));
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
                self.src,
                BatchBacking::Borrowed(self.src),
                0,
                &mut m.0,
                m.1,
                &mut m.2,
                bsz,
                &self.opts,
                &mut st.0,
                out,
                cancel,
            )
            .map_err(map_peg_scan_err)?;
        if out.raw_len == 0 {
            return Ok(false);
        }
        out.batch_seq = (m.3 << 32) | u64::from(m.4);
        m.4 += 1;
        Ok(true)
    }
}

fn map_peg_scan_err(e: ScanErr) -> SourceError {
    match e {
        ScanErr::Cancel => SourceError::new("peg", SourceErrorKind::Cancelled, "scan cancelled"),
        ScanErr::Peg(p) => SourceError::new("peg", SourceErrorKind::Corrupt, p.to_string()),
    }
}

/// Tail overhang read alongside each non-final `ReadAt` chunk so typical log lines terminate
/// inside the initial `pread` without a second syscall or buffer reallocation.
const PEG_READ_AT_OVERHANG: usize = 4096;
/// Maximum buffered bytes for one snapped `~peg` stream chunk (`64 MiB`).
const PEG_MAX_STREAM_CHUNK_BYTES: usize = 64 * 1024 * 1024;

struct PegSlabGuard<'a> {
    pool: &'a SlabPool,
    budget: Option<&'a Arc<dyn BudgetAccount>>,
    buf: Vec<u8>,
    slab_res: usize,
    extra_res: usize,
}

impl<'a> PegSlabGuard<'a> {
    fn acquire(
        pool: &'a SlabPool,
        budget: Option<&'a Arc<dyn BudgetAccount>>,
        use_pool: bool,
    ) -> Result<Self, SourceError> {
        let (buf, slab_res) = if use_pool {
            pool.acquire_raw().map_err(|_| {
                SourceError::new("peg", SourceErrorKind::OutOfMemory, "PEG slab OOM")
            })?
        } else {
            (Vec::new(), 0)
        };
        Ok(Self {
            pool,
            budget,
            buf,
            slab_res,
            extra_res: 0,
        })
    }

    fn ensure(&mut self, target: usize) -> Result<(), SourceError> {
        let total = self.slab_res.saturating_add(self.extra_res);
        let Some(a) = self.budget.filter(|_| target > total) else {
            return Ok(());
        };
        let delta = target - total;
        if !a.try_reserve(delta) {
            return Err(SourceError::new(
                "peg",
                SourceErrorKind::OutOfMemory,
                "PEG chunk OOM",
            ));
        }
        self.extra_res = self.extra_res.saturating_add(delta);
        Ok(())
    }

    fn commit(mut self) -> Arc<TrackedBuf> {
        let buf = core::mem::take(&mut self.buf);
        let len = buf.len();
        let total = core::mem::take(&mut self.slab_res)
            .saturating_add(core::mem::take(&mut self.extra_res));
        match self.budget {
            Some(a) => {
                if total > len {
                    a.release(total - len);
                }
                Arc::new(TrackedBuf::with_budget(buf, len, Arc::clone(a)))
            }
            None => Arc::new(TrackedBuf::new(buf)),
        }
    }
}

impl Drop for PegSlabGuard<'_> {
    fn drop(&mut self) {
        let extra = core::mem::take(&mut self.extra_res);
        if extra > 0
            && let Some(a) = self.budget
        {
            a.release(extra);
        }
        let (slab_res, buf) = (
            core::mem::take(&mut self.slab_res),
            core::mem::take(&mut self.buf),
        );
        if buf.capacity() > 0 || slab_res > 0 {
            self.pool.release_raw(buf, slab_res);
        }
    }
}

/// One claimed file-chunk morsel in a bounded-RAM [`PegReadAtSource`].
pub struct PegReadAtMorsel {
    chunk_seq: u64,
    raw_start: u64,
    raw_end: u64,
    file_off: u64,
    loaded: Option<Arc<TrackedBuf>>,
    pos: usize,
    lno: usize,
    sub_batch: u32,
    exhausted: bool,
}

/// Reusable worker-local scratch for [`PegReadAtSource`].
pub struct PegReadAtWorkerState(PegScratch);

/// Bounded-RAM lock-free parallel [`MorselSource`] scanning line-delimited text over [`ReadAt`]
/// with a compiled [`PegEngine`] using line-snapped pooled slabs (`64–120 KiB`).
pub struct PegReadAtSource {
    engine: Arc<PegEngine>,
    reader: Arc<dyn ReadAt>,
    file_len: u64,
    opts: PegBatchOptions,
    schema: Vec<LogicalType>,
    chunk_bytes: u64,
    num_chunks: usize,
    next_chunk: AtomicUsize,
    chunk_start_newlines: Vec<usize>,
    slab_pool: SlabPool,
    budget: Option<Arc<dyn BudgetAccount>>,
}

struct LoadedPegChunk {
    buf: Arc<TrackedBuf>,
    abs_base: u64,
    start_pos: usize,
    first_lno: usize,
}

impl PegReadAtSource {
    /// Creates a bounded-RAM parallel [`PegReadAtSource`] over `reader` with optional `budget`.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError`] on chunk-count overflow, I/O error (when `include_loc` indexes
    /// line starts), or allocation OOM.
    pub fn new(
        engine: Arc<PegEngine>,
        reader: Arc<dyn ReadAt>,
        opts: PegBatchOptions,
        budget: Option<Arc<dyn BudgetAccount>>,
    ) -> Result<Self, SourceError> {
        Self::with_chunk_bytes_inner(engine, reader, opts, budget, 64 * 1024)
    }

    fn with_chunk_bytes_inner(
        engine: Arc<PegEngine>,
        reader: Arc<dyn ReadAt>,
        opts: PegBatchOptions,
        budget: Option<Arc<dyn BudgetAccount>>,
        chunk_bytes: u64,
    ) -> Result<Self, SourceError> {
        let file_len = reader.len();
        let chunk_bytes = chunk_bytes.clamp(1, PEG_MAX_STREAM_CHUNK_BYTES as u64);
        let schema = engine.batch_schema(opts.include_loc);
        let num_chunks = usize::try_from(file_len.div_ceil(chunk_bytes)).map_err(|_| {
            SourceError::new(
                "peg",
                SourceErrorKind::OutOfMemory,
                "PEG chunk count exceeds addressable range",
            )
        })?;
        let chunk_start_newlines = if opts.include_loc && num_chunks > 0 {
            count_chunk_start_newlines(reader.as_ref(), file_len, chunk_bytes, num_chunks)?
        } else {
            Vec::new()
        };
        let overhang = usize::from(chunk_bytes >= 64 * 1024) * PEG_READ_AT_OVERHANG;
        let slab_pool = SlabPool::new(
            2,
            (chunk_bytes.min(file_len.max(64)) as usize)
                .saturating_add(overhang + 1)
                .max(64),
            budget.clone(),
        );
        Ok(Self {
            engine,
            reader,
            file_len,
            opts,
            schema,
            chunk_bytes,
            num_chunks,
            next_chunk: AtomicUsize::new(0),
            chunk_start_newlines,
            slab_pool,
            budget,
        })
    }

    fn load_snapped_chunk(
        &self,
        m: &PegReadAtMorsel,
        cancel: &dyn CancelToken,
    ) -> Result<Option<LoadedPegChunk>, SourceError> {
        if m.raw_start >= self.file_len {
            return Ok(None);
        }
        let read_base = m.raw_start.saturating_sub(1);
        let (lead, want, max_avail) = (
            (m.raw_start - read_base) as usize,
            usize::try_from(m.raw_end.saturating_sub(m.raw_start)).unwrap_or(usize::MAX),
            usize::try_from(self.file_len.saturating_sub(read_base)).unwrap_or(usize::MAX),
        );
        let mut step = 8192usize;
        let mut grow = |g: &mut PegSlabGuard<'_>,
                        target: Option<usize>|
         -> Result<bool, SourceError> {
            if cancel.is_cancelled() {
                return Err(SourceError::new(
                    "peg",
                    SourceErrorKind::Cancelled,
                    "scan cancelled",
                ));
            }
            let raw_next = target
                .unwrap_or_else(|| {
                    let n = g.buf.len().saturating_add(step);
                    step = step.saturating_mul(2);
                    n
                })
                .min(max_avail);
            if raw_next <= g.buf.len() {
                return Ok(false);
            }
            if raw_next > PEG_MAX_STREAM_CHUNK_BYTES
                && (target.is_some() || g.buf.len() >= PEG_MAX_STREAM_CHUNK_BYTES)
            {
                return Err(SourceError::new(
                    "peg",
                    SourceErrorKind::OutOfMemory,
                    "PEG line exceeds maximum stream chunk size",
                ));
            }
            let next = raw_next.min(PEG_MAX_STREAM_CHUNK_BYTES);
            let old = g.buf.len();
            g.ensure(next)?;
            g.buf.try_reserve(next - old).map_err(|_| {
                SourceError::new("peg", SourceErrorKind::OutOfMemory, "PEG chunk OOM")
            })?;
            g.buf.resize(next, 0);
            self.reader
                .read_exact_at(read_base + old as u64, &mut g.buf[old..next])
                .map_err(|e| SourceError::new("peg", SourceErrorKind::Io(e), "ReadAt failed"))?;
            Ok(true)
        };

        let (slice_full, mut guard) = if let Some(full) = self.reader.as_slice() {
            let rb = usize::try_from(read_base).map_err(|_| {
                SourceError::new("peg", SourceErrorKind::OutOfMemory, "PEG offset overflow")
            })?;
            (
                Some(&full[rb..]),
                PegSlabGuard::acquire(&self.slab_pool, self.budget.as_ref(), false)?,
            )
        } else {
            let overhang =
                usize::from(m.raw_end < self.file_len && want >= 64 * 1024) * PEG_READ_AT_OVERHANG;
            let init_len = lead
                .saturating_add(want)
                .saturating_add(overhang)
                .min(max_avail);
            let use_pool = self.budget.is_none() || init_len >= self.slab_pool.slab_size();
            let mut g = PegSlabGuard::acquire(&self.slab_pool, self.budget.as_ref(), use_pool)?;
            grow(&mut g, Some(init_len))?;
            (None, g)
        };

        let (start_in, skipped_nl) = if m.raw_start == 0 {
            (0usize, false)
        } else {
            let buf = slice_full.unwrap_or(&guard.buf);
            let end = want.min(buf.len());
            let Some(p) = memchr::memchr(b'\n', &buf[..end]) else {
                return Ok(None);
            };
            (p + 1, p > 0)
        };

        let mut from = (lead + want).saturating_sub(1);
        let end_in = if m.raw_end >= self.file_len {
            slice_full.map_or(guard.buf.len(), <[u8]>::len)
        } else {
            loop {
                let buf = slice_full.unwrap_or(&guard.buf);
                if let Some(rel) = memchr::memchr(b'\n', &buf[from..]) {
                    break from + rel + 1;
                }
                from = buf.len();
                if slice_full.is_some() || !grow(&mut guard, None)? {
                    break from;
                }
            }
        };
        if end_in <= start_in {
            return Ok(None);
        }
        let first_lno = if !self.opts.include_loc || m.raw_start == 0 {
            1usize
        } else {
            let before = self
                .chunk_start_newlines
                .get(m.chunk_seq as usize)
                .copied()
                .unwrap_or(0);
            1 + before + usize::from(skipped_nl)
        };
        if let Some(full) = slice_full {
            let s = &full[start_in..end_in];
            if s.len() > PEG_MAX_STREAM_CHUNK_BYTES {
                return Err(SourceError::new(
                    "peg",
                    SourceErrorKind::OutOfMemory,
                    "PEG line exceeds maximum stream chunk size",
                ));
            }
            guard.ensure(s.len())?;
            guard
                .buf
                .try_reserve_exact(s.len())
                .map_err(|_| SourceError::new("peg", SourceErrorKind::OutOfMemory, "PEG OOM"))?;
            guard.buf.extend_from_slice(s);
            Ok(Some(LoadedPegChunk {
                buf: guard.commit(),
                abs_base: read_base + start_in as u64,
                start_pos: 0,
                first_lno,
            }))
        } else {
            guard.buf.truncate(end_in);
            Ok(Some(LoadedPegChunk {
                buf: guard.commit(),
                abs_base: read_base,
                start_pos: start_in,
                first_lno,
            }))
        }
    }
}

fn count_chunk_start_newlines(
    reader: &dyn ReadAt,
    file_len: u64,
    chunk_bytes: u64,
    num_chunks: usize,
) -> Result<Vec<usize>, SourceError> {
    let mut out = Vec::new();
    out.try_reserve_exact(num_chunks)
        .map_err(|_| SourceError::new("peg", SourceErrorKind::OutOfMemory, "PEG line index OOM"))?;
    let mut total = 0usize;
    let mut off = 0u64;
    let mut next_chunk = 0usize;
    let mut buf = Vec::new();
    if let Some(full) = reader.as_slice() {
        for ci in 0..num_chunks {
            let target = (ci as u64).saturating_mul(chunk_bytes).min(file_len) as usize;
            let cur = off as usize;
            if target > cur {
                total += memchr::memchr_iter(b'\n', &full[cur..target]).count();
                off = target as u64;
            }
            out.push(total);
        }
        return Ok(out);
    }
    let step = (64 * 1024usize).min(usize::try_from(file_len).unwrap_or(64 * 1024).max(1));
    buf.try_reserve_exact(step)
        .map_err(|_| SourceError::new("peg", SourceErrorKind::OutOfMemory, "PEG line index OOM"))?;
    buf.resize(step, 0);
    while next_chunk < num_chunks {
        let target = (next_chunk as u64)
            .saturating_mul(chunk_bytes)
            .min(file_len);
        while off < target {
            let want = usize::try_from(target - off).unwrap_or(step).min(step);
            let n = reader
                .read_at(off, &mut buf[..want])
                .map_err(|e| SourceError::new("peg", SourceErrorKind::Io(e), "ReadAt failed"))?;
            if n == 0 {
                return Err(SourceError::new(
                    "peg",
                    SourceErrorKind::Io(IoError::UnexpectedEof),
                    "unexpected EOF indexing line numbers",
                ));
            }
            total += memchr::memchr_iter(b'\n', &buf[..n]).count();
            off += n as u64;
        }
        out.push(total);
        next_chunk += 1;
    }
    Ok(out)
}

impl MorselSource<'static> for PegReadAtSource {
    type Morsel = PegReadAtMorsel;
    type WorkerState = PegReadAtWorkerState;

    fn schema(&self) -> &[LogicalType] {
        &self.schema
    }

    fn suggested_parallelism(&self) -> usize {
        self.num_chunks.max(1)
    }

    fn claim_morsel(&self) -> Option<Self::Morsel> {
        let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
        if idx >= self.num_chunks {
            return None;
        }
        let raw_start = (idx as u64).saturating_mul(self.chunk_bytes);
        Some(PegReadAtMorsel {
            chunk_seq: idx as u64,
            raw_start,
            raw_end: raw_start
                .saturating_add(self.chunk_bytes)
                .min(self.file_len),
            file_off: 0,
            loaded: None,
            pos: 0,
            lno: 1,
            sub_batch: 0,
            exhausted: false,
        })
    }

    fn new_worker_state(&self) -> Self::WorkerState {
        PegReadAtWorkerState(PegScratch::new())
    }

    fn next_batch(
        &self,
        m: &mut Self::Morsel,
        st: &mut Self::WorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        if m.exhausted {
            return Ok(false);
        }
        let tracked = if let Some(ex) = &m.loaded {
            Arc::clone(ex)
        } else {
            if cancel.is_cancelled() {
                return Err(SourceError::new(
                    "peg",
                    SourceErrorKind::Cancelled,
                    "scan cancelled",
                ));
            }
            let Some(loaded) = self.load_snapped_chunk(m, cancel)? else {
                m.exhausted = true;
                return Ok(false);
            };
            (m.file_off, m.pos, m.lno) = (loaded.abs_base, loaded.start_pos, loaded.first_lno);
            m.loaded = Some(Arc::clone(&loaded.buf));
            loaded.buf
        };
        let chunk = tracked.as_slice();
        if m.pos >= chunk.len() {
            (m.loaded, m.exhausted) = (None, true);
            return Ok(false);
        }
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
        let file_off = usize::try_from(m.file_off).unwrap_or(0);
        self.engine
            .fill_lines_batch(
                chunk,
                BatchBacking::Tracked(&tracked),
                file_off,
                &mut m.pos,
                chunk.len(),
                &mut m.lno,
                bsz,
                &self.opts,
                &mut st.0,
                out,
                cancel,
            )
            .map_err(map_peg_scan_err)?;
        if m.pos >= chunk.len() {
            (m.loaded, m.exhausted) = (None, true);
        }
        if out.raw_len == 0 {
            (m.loaded, m.exhausted) = (None, true);
            return Ok(false);
        }
        out.batch_seq = (m.chunk_seq << 32) | u64::from(m.sub_batch);
        m.sub_batch += 1;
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

fn build_shufti_lut(cls: &CharClass) -> ShuftiLut {
    let mut lo = [0u8; 16];
    let hi: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];
    let (mut first, mut last, mut count) = (128u8, 0u8, 0u8);
    if cls.is_ascii_only() {
        for b in 0u8..128 {
            if cls.matches_ascii(b) {
                lo[(b & 0x0F) as usize] |= 1u8 << (b >> 4);
                if first == 128 {
                    first = b;
                }
                last = b;
                count += 1;
            }
        }
    }
    let range = (count > 0 && last - first + 1 == count).then(|| (first, last - first));
    ShuftiLut { lo, hi, range }
}

/// Extracts up to 3 raw ASCII bytes set in `cls.ascii` (ignoring `negated`), returning `None` if
/// `cls.ranges` is non-empty or the ASCII bitset has 0 or > 3 bytes.
fn extract_small_ascii_set(cls: &CharClass) -> Option<(u8, [u8; 3])> {
    if !cls.ranges.is_empty() {
        return None;
    }
    let mut out = [0u8; 3];
    let mut n = 0usize;
    for (word_idx, &mut_w) in cls.ascii.iter().enumerate() {
        let mut w = mut_w;
        while w != 0 {
            if n == 3 {
                return None;
            }
            let bit = w.trailing_zeros() as usize;
            out[n] = (word_idx * 64 + bit) as u8;
            n += 1;
            w &= w - 1;
        }
    }
    (n > 0).then_some((n as u8, out))
}

fn compile_exec_insts(prog: &PegProgram) -> Vec<ExecInstr> {
    let insts = &prog.insts;
    let mut out: Vec<ExecInstr> = insts
        .iter()
        .map(|&inst| match inst {
            PegInstr::SimdSpan(c, m) => ExecInstr::ShuftiSpan(c, m),
            PegInstr::Span(c, m) => {
                let cls = &prog.classes[c as usize];
                if cls.negated
                    && let Some((n, bs)) = extract_small_ascii_set(cls)
                {
                    ExecInstr::SkipToBytes(n, bs, m, c)
                } else {
                    ExecInstr::Raw(inst)
                }
            }
            other => ExecInstr::Raw(other),
        })
        .collect();

    let len = insts.len();
    for pc in 0..len.saturating_sub(5) {
        let p = pc as u32;
        if insts[pc] == PegInstr::Choice(p + 6, 0)
            && insts[pc + 1] == PegInstr::Choice(p + 4, 2)
            && insts[pc + 3] == PegInstr::FailTwice
            && insts[pc + 4] == PegInstr::Any
            && insts[pc + 5] == PegInstr::PartialCommit(p + 1)
        {
            match insts[pc + 2] {
                PegInstr::Char(b0) if b0 < 128 => {
                    out[pc] = ExecInstr::SkipLoop(1, [b0, 0, 0], p + 6)
                }
                PegInstr::Charset(c) => {
                    let cls = &prog.classes[c as usize];
                    if !cls.negated
                        && let Some((n, bs)) = extract_small_ascii_set(cls)
                    {
                        out[pc] = ExecInstr::SkipLoop(n, bs, p + 6);
                    }
                }
                _ => {}
            }
        }
    }
    out
}

fn compile_linear_plan(prog: &PegProgram, exec_insts: &[ExecInstr]) -> Option<LinearPlan> {
    let nf = prog.fields.len();
    if prog.skip_pc.is_some()
        || prog.memo_count > 0
        || nf == 0
        || nf > MAX_LINEAR_FIELDS
        || (prog.entry_rule as usize) >= prog.rules.len()
    {
        return None;
    }
    let mut pc = prog.rules[prog.entry_rule as usize].entry_pc as usize;
    let mut ops = Vec::new();
    let mut step_count = 0u64;
    let mut cap_count = 0usize;
    let mut open_field: Option<(u16, CoerceKind)> = None;
    let mut seen_mask = 0u32;

    while pc < exec_insts.len() {
        step_count += 1;
        match exec_insts[pc] {
            ExecInstr::Raw(PegInstr::Return) => {
                if open_field.is_some() {
                    return None;
                }
                let full_mask = if nf == 32 { u32::MAX } else { (1u32 << nf) - 1 };
                return Some(LinearPlan {
                    ops,
                    step_count,
                    cap_count,
                    all_fields_present: seen_mask == full_mask,
                });
            }
            ExecInstr::Raw(PegInstr::OpenCap(fi, coerce)) => {
                if open_field.is_some()
                    || fi == UNNAMED_FIELD
                    || (fi as usize) >= nf
                    || (seen_mask & (1u32 << fi)) != 0
                {
                    return None;
                }
                seen_mask |= 1u32 << fi;
                cap_count += 1;
                // Fuse `OpenCap + single span/skip + CloseCap` into one op.
                if pc + 2 < exec_insts.len()
                    && matches!(exec_insts[pc + 2], ExecInstr::Raw(PegInstr::CloseCap))
                {
                    let fused = match exec_insts[pc + 1] {
                        ExecInstr::ShuftiSpan(c, m) => Some(LinearOp::CapShufti(fi, coerce, c, m)),
                        ExecInstr::SkipToBytes(n, bs, m, c) => {
                            Some(LinearOp::CapSkip(fi, coerce, n, bs, m, c))
                        }
                        _ => None,
                    };
                    if let Some(fop) = fused {
                        ops.push(fop);
                        step_count += 2;
                        pc += 3;
                        continue;
                    }
                }
                open_field = Some((fi, coerce));
                ops.push(LinearOp::OpenCap);
                pc += 1;
            }
            ExecInstr::Raw(PegInstr::CloseCap) => {
                let (fi, coerce) = open_field.take()?;
                ops.push(LinearOp::CloseCap(fi, coerce));
                pc += 1;
            }
            ExecInstr::Raw(PegInstr::Char(b)) => {
                ops.push(LinearOp::Char(b));
                pc += 1;
            }
            ExecInstr::Raw(PegInstr::Literal(o, l)) => {
                ops.push(LinearOp::Literal(o, l));
                pc += 1;
            }
            ExecInstr::ShuftiSpan(c, m) => {
                ops.push(LinearOp::ShuftiSpan(c, m));
                pc += 1;
            }
            ExecInstr::SkipToBytes(n, bs, m, c) => {
                ops.push(LinearOp::Skip(n, bs, m, c));
                pc += 1;
            }
            _ => return None,
        }
    }
    None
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

pub use crate::model::offset_to_line_col;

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

    #[test]
    fn peg_error_source_and_display() {
        let re_err = PegError::Regex(RegexError::Syntax(String::from("bad")));
        assert!(core::error::Error::source(&re_err).is_some());
        let lim_err = PegError::LimitExceeded(PegStatus::StepsLimit);
        assert!(core::error::Error::source(&lim_err).is_none());
        let msg = alloc::format!("{lim_err}");
        assert!(msg.contains("step budget"), "unexpected display: {msg}");
    }

    struct TestReadAt {
        data: Vec<u8>,
        max_step: usize,
    }
    impl ReadAt for TestReadAt {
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

    struct TrackingBudget {
        limit: usize,
        used: AtomicUsize,
    }
    impl BudgetAccount for TrackingBudget {
        fn try_reserve(&self, bytes: usize) -> bool {
            loop {
                let cur = self.used.load(Ordering::Relaxed);
                let Some(next) = cur.checked_add(bytes) else {
                    return false;
                };
                if next > self.limit {
                    return false;
                }
                if self
                    .used
                    .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    return true;
                }
            }
        }
        fn release(&self, bytes: usize) {
            self.used.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    struct AlwaysCancel;
    impl CancelToken for AlwaysCancel {
        fn is_cancelled(&self) -> bool {
            true
        }
    }

    fn kv_test_engine() -> Arc<PegEngine> {
        // Grammar: k: [^=]+ '=' v: [0-9]+ :int
        let mut eq_cls = CharClass {
            negated: true,
            ..CharClass::default()
        };
        eq_cls.ascii[(b'=' >> 6) as usize] |= 1u64 << (b'=' & 63);
        let mut dig_cls = CharClass::default();
        for b in b'0'..=b'9' {
            dig_cls.ascii[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
        let prog = PegProgram {
            rules: vec![PegRuleInfo {
                name: String::from("line"),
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
                PegInstr::OpenCap(0, CoerceKind::Str),
                PegInstr::Span(0, 1),
                PegInstr::CloseCap,
                PegInstr::Char(b'='),
                PegInstr::OpenCap(1, CoerceKind::Int),
                PegInstr::SimdSpan(1, 1),
                PegInstr::CloseCap,
                PegInstr::Return,
            ],
            bytes: Vec::new(),
            classes: vec![eq_cls, dig_cls],
            regexes: Vec::new(),
            fields: vec![
                CapField {
                    name: String::from("k"),
                    ty: LogicalType::Utf8,
                    coerce: CoerceKind::Str,
                },
                CapField {
                    name: String::from("v"),
                    ty: LogicalType::Int64,
                    coerce: CoerceKind::Int,
                },
            ],
            consts: Vec::new(),
            memo_count: 0,
            auto_cuts: 0,
        };
        Arc::new(PegEngine::new(prog).unwrap())
    }

    type KvRow = (String, i64, Option<(i64, i64, i64)>);

    fn drain_kv_source<'s, S: MorselSource<'s>>(src: &S, include_loc: bool) -> Vec<KvRow> {
        let mut rows = Vec::new();
        let mut st = src.new_worker_state();
        let mut batch = VectorBatch::new_with_schema(src.schema(), 16);
        while let Some(mut m) = src.claim_morsel() {
            while src
                .next_batch(&mut m, &mut st, &mut batch, &NeverCancel)
                .unwrap()
            {
                let ColumnData::StringView { views, buffers } = &batch.columns[0].data else {
                    panic!("expected StringView");
                };
                let bufs: &[BufferBacking<'_>] = match buffers {
                    BufferBackingList::Empty => &[],
                    BufferBackingList::One(b) => core::slice::from_ref(b),
                    BufferBackingList::Many(v) => v.as_slice(),
                };
                let ColumnData::FlatI64(vals) = &batch.columns[1].data else {
                    panic!("expected FlatI64");
                };
                for r in 0..batch.raw_len {
                    let k = core::str::from_utf8(views[r].as_bytes(bufs))
                        .unwrap()
                        .to_string();
                    let loc = include_loc.then(|| {
                        let ColumnData::Struct { fields, .. } = &batch.columns[2].data else {
                            panic!("expected _loc Struct");
                        };
                        let ColumnData::FlatI64(offs) = &fields[0].1.data else {
                            panic!();
                        };
                        let ColumnData::FlatI64(lens) = &fields[1].1.data else {
                            panic!();
                        };
                        let ColumnData::FlatI64(lines) = &fields[2].1.data else {
                            panic!();
                        };
                        (offs[r], lens[r], lines[r])
                    });
                    rows.push((k, vals[r], loc));
                }
            }
        }
        rows
    }

    #[test]
    fn peg_read_at_source_matches_batch_source_across_chunk_boundaries_and_long_lines() {
        let eng = kv_test_engine();
        let long_key = "long_outline_key_spanning_many_tiny_chunks_".repeat(8);
        let data = format!(
            "short=1\r\n\n{long_key}=42\nnot_matching_line\nmid_outline_key_12345=99\ntail=7"
        )
        .into_bytes();

        for include_loc in [false, true] {
            let opts = PegBatchOptions {
                batch_size: 2,
                include_loc,
                skip_unmatched: true,
                ..PegBatchOptions::default()
            };
            let want = drain_kv_source(
                &PegBatchSource::new(Arc::clone(&eng), &data, opts),
                include_loc,
            );
            for chunk_sz in [17u64, 31, 64, 512, 65_536] {
                let reader: Arc<dyn ReadAt> = Arc::new(TestReadAt {
                    data: data.clone(),
                    max_step: 29,
                });
                let ra_src = PegReadAtSource::with_chunk_bytes_inner(
                    Arc::clone(&eng),
                    reader,
                    opts,
                    None,
                    chunk_sz,
                )
                .unwrap();
                let got = drain_kv_source(&ra_src, include_loc);
                assert_eq!(
                    got, want,
                    "PegReadAtSource mismatch for include_loc={include_loc}, chunk_sz={chunk_sz}"
                );
            }
        }
    }

    #[test]
    fn peg_read_at_source_budget_and_cancel_hygiene() {
        let eng = kv_test_engine();
        let data = b"outline_key_one_12345=10\noutline_key_two_67890=20\n".to_vec();
        let reader: Arc<dyn ReadAt> = Arc::new(TestReadAt {
            data: data.clone(),
            max_step: 64,
        });

        let budget = Arc::new(TrackingBudget {
            limit: 1024 * 1024,
            used: AtomicUsize::new(0),
        });
        {
            let src = PegReadAtSource::new(
                Arc::clone(&eng),
                Arc::clone(&reader),
                PegBatchOptions::default(),
                Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>),
            )
            .unwrap();
            let rows = drain_kv_source(&src, false);
            assert_eq!(rows.len(), 2);
        }
        assert_eq!(
            budget.used.load(Ordering::Relaxed),
            0,
            "all budget reservations must be released on drop"
        );

        let tiny_budget = Arc::new(TrackingBudget {
            limit: 8,
            used: AtomicUsize::new(0),
        });
        let src_oom = PegReadAtSource::new(
            Arc::clone(&eng),
            Arc::clone(&reader),
            PegBatchOptions::default(),
            Some(Arc::clone(&tiny_budget) as Arc<dyn BudgetAccount>),
        )
        .unwrap();
        let mut m = src_oom.claim_morsel().unwrap();
        let mut st = src_oom.new_worker_state();
        let mut batch = VectorBatch::new_with_schema(src_oom.schema(), 8);
        let err = src_oom
            .next_batch(&mut m, &mut st, &mut batch, &NeverCancel)
            .unwrap_err();
        assert_eq!(err.kind, SourceErrorKind::OutOfMemory);
        drop(src_oom);
        assert_eq!(tiny_budget.used.load(Ordering::Relaxed), 0);

        let src_cancel =
            PegReadAtSource::new(eng, reader, PegBatchOptions::default(), None).unwrap();
        let mut mc = src_cancel.claim_morsel().unwrap();
        let mut stc = src_cancel.new_worker_state();
        let err = src_cancel
            .next_batch(&mut mc, &mut stc, &mut batch, &AlwaysCancel)
            .unwrap_err();
        assert_eq!(err.kind, SourceErrorKind::Cancelled);
    }
}
