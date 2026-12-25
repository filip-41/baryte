//! Compact 64-bit bytecode instruction set for the resumable fork-stack `JqVm`.

use alloc::string::String;
use alloc::vec::Vec;

use super::{EvalDialect, WindowFrame};
use crate::model::columnar::{LogicalType, ScalarValue};

/// Total number of forward VM opcodes (`0..NUM_OPCODES`); backtrack opcodes occupy
/// `NUM_OPCODES..2 * NUM_OPCODES`.
pub(crate) const NUM_OPCODES: u8 = 63;

/// Instruction flag on [`Op::AccStep`] requesting an immediate backtrack after updating the
/// accumulator slot (used by `reduce`; unset for `foreach`).
pub const ACC_STEP_BACKTRACK: u8 = 1 << 0;

/// Instruction flag marking an optional step (`?` suffix) on [`Op::Index`], [`Op::Slice`],
/// [`Op::JqIter`], or [`Op::FactStep`].
pub const STEP_OPT: u8 = 1 << 0;

/// Instruction flag on [`Op::FactStep`] indicating an attribute step (`.&attr`) rather than a
/// semantic fact step (`.@fact`).
pub const FACT_ATTR: u8 = 1 << 1;

/// Instruction flag on [`Op::Embed`] indicating a second dynamic bindings argument is on the stack.
pub const EMBED_HAS_ARG2: u8 = 1 << 0;

/// Instruction flag on [`Op::Throw`] indicating the error message is a static string in
/// `key_consts[imm32]` instead of popping the top-of-stack error value.
pub const THROW_STATIC: u8 = 1 << 0;

/// Instruction flag on [`Op::Halt`] indicating a custom exit code (`flags & 0x7F`) was supplied
/// or popped (`HALT_DYNAMIC`).
pub const HALT_WITH_VALUE: u8 = 1 << 0;

macro_rules! define_jq_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident { $($(#[$vm:meta])* $var:ident = $val:literal),* $(,)? }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        pub enum $name { $($(#[$vm])* $var = $val,)* }

        impl $name {
            /// Decodes a raw `u8` discriminant.
            #[inline]
            #[must_use]
            pub const fn from_u8(v: u8) -> Option<Self> {
                match v { $($val => Some(Self::$var),)* _ => None }
            }
        }
    };
    (
        $(#[$meta:meta])*
        pub enum $name:ident { $($(#[$vm:meta])* $var:ident = $val:literal => $s:literal),* $(,)? }
    ) => {
        define_jq_enum! { $(#[$meta])* pub enum $name { $($(#[$vm])* $var = $val),* } }

        impl $name {
            /// Resolves a jq format name (without leading `@`).
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                match name { $($s => Some(Self::$var),)* _ => None }
            }

            /// Decodes a raw `u32` immediate.
            #[inline]
            #[must_use]
            pub const fn from_u32(v: u32) -> Option<Self> {
                if v <= u8::MAX as u32 { Self::from_u8(v as u8) } else { None }
            }
        }
    };
}

define_jq_enum! {
    /// Binary operator sub-code carried in [`Instr::flags`] for [`Op::BinOp`].
    pub enum JqBinOp {
        /// Addition / concatenation / object merge (`+`).
        Add = 0,
        /// Subtraction / array difference (`-`).
        Sub = 1,
        /// Multiplication / string repetition / recursive object merge (`*`).
        Mul = 2,
        /// Division / string split (`/`).
        Div = 3,
        /// Modulo (`%`).
        Mod = 4,
        /// Equality (`==`, with `NaN != NaN`).
        Eq = 5,
        /// Inequality (`!=`, with `NaN != NaN` yielding `true`).
        Ne = 6,
        /// Less-than (`<`).
        Lt = 7,
        /// Less-than-or-equal (`<=`).
        Le = 8,
        /// Greater-than (`>`).
        Gt = 9,
        /// Greater-than-or-equal (`>=`).
        Ge = 10,
        /// Lossless fidelity equality (`same`: semantic + attached facts/attrs + member order).
        Same = 11,
        /// View provenance identity (`is`: same `(doc_id, node_idx)` view origin).
        Is = 12,
        /// Membership test (`in`: element present in array / key in object).
        In = 13,
    }
}

define_jq_enum! {
    /// Format string operator kind for `@text`, `@json`, `@uri`, `@urid`, `@csv`, `@tsv`, `@html`,
    /// `@sh`, `@base64`, `@base64d`, `@base32`, and `@base32d`.
    pub enum JqFormatKind {
        /// `@text`
        Text = 0 => "text",
        /// `@json`
        Json = 1 => "json",
        /// `@uri`
        Uri = 2 => "uri",
        /// `@urid`
        Urid = 3 => "urid",
        /// `@csv`
        Csv = 4 => "csv",
        /// `@tsv`
        Tsv = 5 => "tsv",
        /// `@html`
        Html = 6 => "html",
        /// `@sh`
        Sh = 7 => "sh",
        /// `@base64`
        Base64 = 8 => "base64",
        /// `@base64d`
        Base64d = 9 => "base64d",
        /// `@base32`
        Base32 = 10 => "base32",
        /// `@base32d`
        Base32d = 11 => "base32d",
    }
}

/// Evaluation mode for cross-language `~lang{...}` / `~lang#{...}#` embedded queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum EmbedMode {
    /// Single value or stream of scalar/structured values (default for `~jq`, `~jsonpath`, etc.).
    #[default]
    Scalar = 0,
    /// Tabular / array-of-objects result (default for `~sql` and relational queries).
    Table = 1,
    /// Raw text / string output mode (e.g. `~peg` captures or text extraction).
    Text = 2,
}

/// Kind of a compiled `sq` pattern or grammar literal referenced by `ValueTag::Pattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SqPatternKind {
    /// Regular expression (`~r/.../flags`).
    Regex = 0,
    /// Glob pattern (`~g/.../`).
    Glob = 1,
    /// Structural value pattern (`~p{ ... }`).
    Struct = 2,
    /// Parsing Expression Grammar (`~peg{ ... }`).
    Peg = 3,
}

/// Specification of a compiled `sq` pattern literal inside [`JqProgram::patterns`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqPatternSpec {
    /// Pattern kind (`Regex`, `Glob`, `Struct`, `Peg`).
    pub kind: SqPatternKind,
    /// Expanded pattern/grammar source text (empty for `Struct`).
    pub source: String,
    /// Optional regex flags (`i`, `m`, `s`, `x`).
    pub flags: String,
    /// Optional typed capture coercions `(capture_name, type_tag)` from `%{frag:name:type}`.
    pub typed_captures: Vec<(String, String)>,
    /// Root node index in `SqSpecs::struct_pats` when `kind == SqPatternKind::Struct`.
    pub struct_pat: Option<u32>,
}

/// Compact typed structural pattern node (`~p{ ... }`) stored in [`SqSpecs::struct_pats`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SqStructPat {
    Any,
    Absent,
    LitJson(String),
    Glob(String),
    Regex { source: String, flags: String },
    Object(Vec<(String, u32)>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum SqPrimType {
    Bool,
    Int,
    Float,
    Number,
    String,
    Bytes,
    Date,
    Time,
    DateTime,
}

impl SqPrimType {
    #[inline]
    pub(crate) const fn name(self) -> &'static str {
        const NAMES: [&str; 9] = [
            "bool", "int", "float", "number", "string", "bytes", "date", "time", "datetime",
        ];
        NAMES[self as usize]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SqTypeSpec {
    Any,
    Prim(SqPrimType),
    Named(String),
    List(u32),
    Map(u32),
    /// `(fields: (name, optional, type_idx), open)`
    Object(Vec<(String, bool, u32)>, bool),
    Nullable(u32),
    Union(Vec<u32>),
}

/// `(desc, nulls_first)` sort direction entry.
pub(crate) type SqSortDir = (bool, Option<bool>);

/// `(key_names, active_key_index_sets)` group-by specification.
pub(crate) type SqGroupSpec = (Vec<String>, Vec<Vec<usize>>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SqWindowSpec {
    pub(crate) func: String,
    pub(crate) dirs: Vec<SqSortDir>,
    pub(crate) ignore_nulls: bool,
    pub(crate) frame: Option<WindowFrame>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SqFastMsgPart {
    Lit(String),
    Field(u8),
}

/// `(is_warn, cond_field, op, rhs, on_field, msg_parts)` fast-path `check` rule.
pub(crate) type SqFastCheckRule = (
    bool,
    u8,
    JqBinOp,
    ScalarValue,
    Option<u8>,
    Vec<SqFastMsgPart>,
);

/// `(fields, rules)` fast-path `check { for x in arr { assert/warn ... } }` specification.
pub(crate) type SqFastCheckSpec = (Vec<String>, Vec<SqFastCheckRule>);

/// Compact typed `sq` compiler metadata tables attached to [`JqProgram`].
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct SqSpecs {
    pub(crate) struct_pats: Vec<SqStructPat>,
    pub(crate) obj_pat_keys: Vec<Vec<String>>,
    pub(crate) types: Vec<SqTypeSpec>,
    pub(crate) shapes: Vec<(String, u32)>,
    pub(crate) sort_dirs: Vec<Vec<SqSortDir>>,
    pub(crate) windows: Vec<SqWindowSpec>,
    pub(crate) groups: Vec<SqGroupSpec>,
    pub(crate) fast_checks: Vec<SqFastCheckSpec>,
    pub(crate) static_root_sets: Option<Vec<(String, ScalarValue)>>,
}

impl SqSpecs {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            struct_pats: Vec::new(),
            obj_pat_keys: Vec::new(),
            types: Vec::new(),
            shapes: Vec::new(),
            sort_dirs: Vec::new(),
            windows: Vec::new(),
            groups: Vec::new(),
            fast_checks: Vec::new(),
            static_root_sets: None,
        }
    }
}

/// Specification of a compiled `~lang{...}` or `~lang#{...}#` embed slot inside a [`JqProgram`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JqEmbedSpec {
    /// Target query language tag (lowercase, e.g. `"sql"`, `"jsonpath"`, `"xpath"`, `"css"`, `"peg"`, `"jq"`).
    pub lang: String,
    /// Raw embedded query source body.
    pub body: String,
    /// Requested output projection mode ([`EmbedMode::Scalar`], [`EmbedMode::Table`], [`EmbedMode::Text`]).
    pub mode: EmbedMode,
    /// `true` when parsed from a raw `#`-delimited literal (`~lang#{...}#`).
    pub raw: bool,
}

/// Compiled `def` function metadata entry inside [`JqProgram::funcs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JqFuncMeta {
    /// Function name (for diagnostics and stack traces).
    pub name: String,
    /// Starting instruction index in [`JqProgram::code`].
    pub entry_pc: u32,
    /// Number of filter-closure parameters accepted by this function.
    pub num_params: u16,
    /// Number of local variable slots used by this function.
    pub num_locals: u16,
    /// Number of accumulator slots reserved in `acc_heap` per activation.
    pub num_accs: u16,
    /// Lexical parent hop count from the call site (unused for thunks).
    pub capture_depth: u16,
}

/// jq-compatible process exit code classification (`0..=5`, plus explicit `halt_error(n)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JqExitCode {
    /// `0`: normal completion with truthy output (or `halt`).
    Ok = 0,
    /// `1`: `--exit-status` last output was `false` or `null`.
    FalseOrNull = 1,
    /// `2`: CLI usage / system error.
    Usage = 2,
    /// `3`: compile / syntax / module error.
    Compile = 3,
    /// `4`: `--exit-status` produced no output.
    NoOutput = 4,
    /// `5`: runtime evaluation error (or uncaught `error(...)` / `halt_error`).
    Runtime = 5,
}

impl JqExitCode {
    /// Returns the numeric POSIX exit status (`0..=5`).
    #[inline]
    #[must_use]
    pub const fn code(self) -> i32 {
        self as i32
    }
}

/// Forward bytecode opcodes executed by the resumable fork-stack `JqVm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Op {
    /// Pushes constant `consts[imm32]` onto the VM value stack.
    PushConst = 0,
    /// Pushes the active row's input value onto the VM value stack.
    LoadInput = 1,
    /// Indexes the top-of-stack object by key constant `key_consts[imm32]`.
    Field = 2,
    /// 1:N generator (`.[]`) over top-of-stack array or object; pushes a backtrack `ForkFrame`
    /// when multiple elements remain.
    Iter = 3,
    /// Branch generator (`a, b`): pushes a backtrack frame targeting PC `imm32`, continues at
    /// `pc + 1`.
    Comma = 4,
    /// Pops `rhs`, `lhs` and pushes `lhs + rhs` under the program's [`EvalDialect`].
    Add = 5,
    /// Pops `rhs`, `lhs` and pushes `lhs > rhs` under the program's [`EvalDialect`].
    Gt = 6,
    /// Pops condition; backtracks when falsy, errors on non-bool under `Sql3vl`/`Sq`.
    Select = 7,
    /// Pops `new_val`, `obj`; COW-sets field `key_consts[imm32]` on `obj` and pushes updated
    /// `obj`.
    SetField = 8,
    /// Duplicates the top-of-stack value (marking arena containers `SHARED`).
    Dup = 9,
    /// Unconditional jump to instruction index `imm32`.
    Jump = 10,
    /// Yields the top-of-stack value to the output batch; suspends mid-row when `BATCH_SIZE` is
    /// reached.
    Ret = 11,
    /// Pops initial value into accumulator slot `reg_a` (persists across `BACKTRACK`).
    AccInit = 12,
    /// Pops updated value into accumulator slot `reg_a` (persists across `BACKTRACK`); backtracks
    /// immediately when [`ACC_STEP_BACKTRACK`] is set in `flags`.
    AccStep = 13,
    /// Pushes accumulator slot `reg_a` onto the value stack (marking arena containers `SHARED`).
    AccLoad = 14,
    /// Begins recording traversed [`Op::Field`]/[`Op::Iter`] steps onto the fork-safe path tape.
    PathBegin = 15,
    /// Pops the traversed value and matching path-tape mark, pushing an array of recorded path
    /// steps onto the value stack.
    PathEnd = 16,
    /// Pushes local slot `reg_a` from the active call frame onto the value stack.
    LoadLocal = 17,
    /// Pops top-of-stack value into local slot `reg_a` of the active call frame.
    StoreLocal = 18,
    /// Pops and discards the top-of-stack value.
    Pop = 19,
    /// Swaps the top two values on the stack.
    Swap = 20,
    /// Copies the value `reg_a` slots below the stack top onto the top (`0` == `Dup`).
    Pick = 21,
    /// Pushes an exact arbitrary-precision integer parsed from decimal string `key_consts[imm32]`.
    PushBigInt = 22,
    /// Immediately backtracks (`empty`).
    Empty = 23,
    /// Pops condition; jumps to `imm32` if falsy (`false` or `null` in jq).
    JumpIfFalse = 24,
    /// Pops condition; jumps to `imm32` if truthy.
    JumpIfTrue = 25,
    /// Arms a `try`/`catch` handler at PC `imm32` (`flags & STEP_OPT` marks optional `?` error
    /// suppression with no catch output).
    TryBegin = 26,
    /// Disarms the innermost armed `TryBegin` frame (`DisarmedTry` semantics: re-arms on normal
    /// backtrack into the `try` body, stays disarmed during downstream error unwind).
    TryEnd = 27,
    /// Pushes a `label $l` frame storing a unique label id in local `reg_a` and jumping to `imm32`
    /// (or backtracking) when `break $l` triggers.
    Label = 28,
    /// Unwinds forks past `Try` frames to the active `Label` whose id is in local `reg_a` (or
    /// `imm32` lexical hops up).
    Break = 29,
    /// Raises a catchable jq error from the top-of-stack value (or `key_consts[imm32]` when
    /// [`THROW_STATIC`] is set).
    Throw = 30,
    /// Terminates execution immediately (`halt` / `halt_error(n)`), uncatchable by `try/catch`.
    Halt = 31,
    /// Pops `rhs`, `lhs` and evaluates [`JqBinOp`] encoded in `flags`.
    BinOp = 32,
    /// Pops top-of-stack value and pushes unary negation (`-x`).
    Neg = 33,
    /// Pops top-of-stack value and pushes boolean negation (`not`).
    Not = 34,
    /// Pops `key`, `container` and indexes `container[key]` (records path step; `flags & STEP_OPT`
    /// suppresses type errors).
    Index = 35,
    /// Pops `end`, `start`, `container` and slices `container[start:end]` (records slice path step;
    /// `flags & STEP_OPT` suppresses type errors).
    Slice = 36,
    /// Strict jq `.[]` / `.[]?` container iterator (errors on non-iterable unless `flags & STEP_OPT`
    /// is set).
    JqIter = 37,
    /// Evaluates a semantic fact step `.@fact` (or attribute `.&attr` when [`FACT_ATTR`] is set)
    /// named by `key_consts[imm32]` (or dynamic key when `imm32 == u32::MAX`).
    FactStep = 38,
    /// Asserts that `PathBegin` is not active (or marks a non-path value inside `path(...)`).
    CheckPath = 39,
    /// Pops `val`, `path_arr`, `target` and pushes `setpath(path_arr; val)`.
    SetPath = 40,
    /// Pops `paths_arr`, `target` and pushes `delpaths(paths_arr)`.
    DelPaths = 41,
    /// Pops `path_arr`, `target` and pushes `getpath(path_arr)`.
    GetPath = 42,
    /// Pops `elem` and appends it to the array stored in accumulator slot `reg_a`, then backtracks.
    ArrayPush = 43,
    /// Pushes a fresh empty object `{}` onto the value stack.
    ObjInit = 44,
    /// Pops `val`, `key`, `obj` and COW-inserts `(key, val)` into `obj`, pushing the updated `obj`.
    ObjInsert = 45,
    /// Pushes global variable `globals[imm32]` (`$ENV`, `$DOCINDEX`, `--arg`, etc.).
    LoadGlobal = 46,
    /// Pushes local slot `reg_a` from `imm32` lexical environment frames up.
    LoadUpLocal = 47,
    /// Pushes a closure argument referencing `funcs[imm32]` captured in the current env (or
    /// `reg_a` hops up when `flags == 1` to forward a parameter closure).
    MakeClosure = 48,
    /// Calls `funcs[imm32]` with `reg_a` closure arguments from the closure-arg stack (`flags` =
    /// lexical hops to the defining environment).
    CallDef = 49,
    /// Tail-calls `funcs[imm32]` with `reg_a` closure arguments (reusing the current call frame).
    TailCallDef = 50,
    /// Invokes closure parameter `reg_a` located `imm32` lexical environment hops up.
    CallClosure = 51,
    /// Returns from the active function call frame to its saved return PC and environment.
    FuncRet = 52,
    /// Invokes native jq builtin `key_consts[imm32]` (or numeric builtin id `imm32`) with `reg_a`
    /// evaluated arguments popped from the stack (top = last arg, below args = input `.`).
    CallBuiltin = 53,
    /// Formats top-of-stack value using [`JqFormatKind`] `imm32`.
    Format = 54,
    /// Evaluates embedded query `embeds[imm32]` against top-of-stack input (and optional arg2
    /// bindings when [`EMBED_HAS_ARG2`] is set).
    Embed = 55,
    /// Pushes a first-class value closure (`ValueTag::Closure`) capturing `funcs[imm32]` and
    /// the active lexical environment onto the value stack.
    MakeValClosure = 56,
    /// Pops `reg_a` value arguments and a callee `ValueTag::Closure`, binds arguments into
    /// `locals[0..reg_a]` of a fresh activation parented at the closure's captured env, and jumps.
    CallValClosure = 57,
    /// Pops `reg_a` `(name_key, val)` pairs and a base value, attaching an immutable fact/attr
    /// overlay onto the base value (skipping `absent` entries; `flags` bitmask marks attributes).
    WithFacts = 58,
    /// Pops top-of-stack value; jumps to `imm32` if `ValueTag::Absent` (or pushes back when
    /// `flags & STEP_OPT != 0`, used by `??` and `yield` skip).
    JumpIfAbsent = 59,
    /// Pops `reg_a` values and the base input beneath them, constructing an object whose static
    /// keys live contiguously at `key_consts[imm32..imm32 + reg_a]` (`flags & 1 != 0` guarantees
    /// all keys are distinct and skips deduplication).
    MakeObject = 60,
    /// Pathless recursive lens update (`|=`) sub-operation encoded in `flags` (`0` = enter field,
    /// `1` = enter int index, `2` = enter iter, `3` = arm leaf, `4` = commit leaf, `5` = empty
    /// leaf, `6` = exit lens frame).
    ModifyLens = 61,
    /// Fused `select(.field)` (`flags == 0xFF`) or `select(.field <cmp> consts[reg_a])`
    /// (`flags` = `JqBinOp` comparison discriminant, `imm32` = `key_consts` index). Peeks top-of-stack
    /// and backtracks immediately when falsy without pushing/popping intermediate stack values.
    SelectField = 62,
}

/// Maps a forward [`Op`] to its dual backtrack opcode (`op as u8 + NUM_OPCODES`).
#[inline(always)]
#[must_use]
pub const fn on_backtrack(op: Op) -> u8 {
    (op as u8) + NUM_OPCODES
}

/// Strictly 64-bit bytecode instruction pairing [`Op`], `flags`, a 16-bit slot/register index
/// (`reg_a`), and a 32-bit immediate (`imm32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct Instr {
    /// Operation code.
    pub op: Op,
    /// Instruction-specific bitflags (for example [`ACC_STEP_BACKTRACK`]).
    pub flags: u8,
    /// Local variable, accumulator slot, arity, or parameter index.
    pub reg_a: u16,
    /// Immediate operand (constant index, key index, builtin id, or instruction PC).
    pub imm32: u32,
}

const _: () = assert!(core::mem::size_of::<Instr>() == 8);

impl Instr {
    /// Constructs a bytecode instruction with `flags = 0` and `reg_a = 0`.
    #[inline]
    #[must_use]
    pub const fn new(op: Op, imm32: u32) -> Self {
        Self {
            op,
            flags: 0,
            reg_a: 0,
            imm32,
        }
    }

    /// Constructs a bytecode instruction addressing slot `reg_a` with `flags = 0`.
    #[inline]
    #[must_use]
    pub const fn with_reg(op: Op, reg_a: u16, imm32: u32) -> Self {
        Self {
            op,
            flags: 0,
            reg_a,
            imm32,
        }
    }

    /// Constructs a bytecode instruction with explicit `flags`, `reg_a`, and `imm32`.
    #[inline]
    #[must_use]
    pub const fn with_flags(op: Op, flags: u8, reg_a: u16, imm32: u32) -> Self {
        Self {
            op,
            flags,
            reg_a,
            imm32,
        }
    }
}

/// Compiled bytecode program executed by `engine::vm::VectorVmOperator` and the jq evaluator.
#[derive(Debug, Clone, PartialEq)]
pub struct JqProgram {
    /// Flat instruction stream.
    pub code: Vec<Instr>,
    /// Constant pool indexed by [`Op::PushConst`].
    pub consts: Vec<ScalarValue>,
    /// String constant pool indexed by [`Op::Field`], [`Op::SetField`], [`Op::PushBigInt`],
    /// [`Op::FactStep`], [`Op::Throw`], and [`Op::CallBuiltin`].
    pub key_consts: Vec<String>,
    /// Evaluation dialect governing arithmetic, truthiness, and comparisons.
    pub dialect: EvalDialect,
    /// Optional pinned output [`LogicalType`] preventing per-batch schema drift across batches.
    pub output_type: Option<LogicalType>,
    /// Optional zero-based input column indices passed through directly without VM boxing
    /// (empty forwards all input columns).
    pub passthrough_cols: Vec<usize>,
    /// Compiled `def` and closure-thunk metadata indexed by [`Op::CallDef`]/[`Op::MakeClosure`].
    pub funcs: Vec<JqFuncMeta>,
    /// Global variable names indexed by [`Op::LoadGlobal`].
    pub globals: Vec<String>,
    /// Static global initializers (e.g. imported module data JSON strings or raw text).
    pub global_inits: Vec<Option<(bool, String)>>,
    /// Embedded `~lang{...}` / `~lang#{...}#` specifications indexed by [`Op::Embed`].
    pub embeds: Vec<JqEmbedSpec>,
    /// Compiled `sq` pattern/grammar specifications indexed by `ValueTag::Pattern`.
    pub patterns: Vec<SqPatternSpec>,
    pub(crate) sq_specs: SqSpecs,
    /// Module metadata entries `(module_name, json_metadata)` for `modulemeta`.
    pub module_meta: Vec<(String, String)>,
    /// Number of top-level local slots used by entry code.
    pub entry_locals: u16,
    /// Number of top-level accumulator slots used by entry code.
    pub entry_accs: u16,
}

impl JqProgram {
    /// Creates a new [`JqProgram`] with the given instructions, constants, key names, and dialect.
    #[inline]
    #[must_use]
    pub const fn new(
        code: Vec<Instr>,
        consts: Vec<ScalarValue>,
        key_consts: Vec<String>,
        dialect: EvalDialect,
    ) -> Self {
        Self {
            code,
            consts,
            key_consts,
            dialect,
            output_type: None,
            passthrough_cols: Vec::new(),
            funcs: Vec::new(),
            globals: Vec::new(),
            global_inits: Vec::new(),
            embeds: Vec::new(),
            patterns: Vec::new(),
            sq_specs: SqSpecs::new(),
            module_meta: Vec::new(),
            entry_locals: 0,
            entry_accs: 0,
        }
    }

    /// Pins every output batch materialized by this program to `ty` (e.g. [`LogicalType::Variant`]
    /// for polymorphic jq programs).
    #[inline]
    #[must_use]
    pub fn with_output_type(mut self, ty: LogicalType) -> Self {
        self.output_type = Some(ty);
        self
    }

    /// Selects the exact input column indices passed through zero-copy without VM boxing.
    #[inline]
    #[must_use]
    pub fn with_passthrough_cols(mut self, cols: Vec<usize>) -> Self {
        self.passthrough_cols = cols;
        self
    }
}

/// Canonical list of `"name/arity"` jq builtins exposed by `builtins/0`.
pub const JQ_BUILTIN_NAMES: &[&str] = &[
    "not/0",
    "IN/1",
    "IN/2",
    "INDEX/1",
    "INDEX/2",
    "JOIN/2",
    "JOIN/3",
    "JOIN/4",
    "abs/0",
    "acos/0",
    "acosh/0",
    "add/0",
    "add/1",
    "all/0",
    "all/1",
    "all/2",
    "any/0",
    "any/1",
    "any/2",
    "arrays/0",
    "ascii_downcase/0",
    "ascii_upcase/0",
    "asin/0",
    "asinh/0",
    "atan/0",
    "atan2/2",
    "atanh/0",
    "base64url_decode/0",
    "base64url_encode/0",
    "booleans/0",
    "bsearch/1",
    "builtins/0",
    "capture/1",
    "capture/2",
    "cbrt/0",
    "ceil/0",
    "combinations/0",
    "combinations/1",
    "contains/1",
    "copysign/2",
    "cos/0",
    "cosh/0",
    "debug/0",
    "debug/1",
    "del/1",
    "delpaths/1",
    "drem/2",
    "empty/0",
    "endswith/1",
    "env/0",
    "erf/0",
    "erfc/0",
    "error/0",
    "error/1",
    "exp/0",
    "exp10/0",
    "exp2/0",
    "explode/0",
    "expm1/0",
    "fabs/0",
    "fdim/2",
    "finites/0",
    "first/0",
    "first/1",
    "flatten/0",
    "flatten/1",
    "floor/0",
    "fma/3",
    "fmax/2",
    "fmin/2",
    "fmod/2",
    "format/1",
    "frexp/0",
    "from_entries/0",
    "fromdate/0",
    "fromdateiso8601/0",
    "fromjson/0",
    "fromstream/1",
    "gamma/0",
    "get_jq_origin/0",
    "get_prog_origin/0",
    "get_search_list/0",
    "getpath/1",
    "gmtime/0",
    "group_by/1",
    "gsub/2",
    "gsub/3",
    "halt/0",
    "halt_error/0",
    "halt_error/1",
    "has/1",
    "have_decnum/0",
    "have_literal_numbers/0",
    "hex_decode/0",
    "hex_encode/0",
    "hypot/2",
    "implode/0",
    "in/1",
    "index/1",
    "indices/1",
    "infinite/0",
    "input/0",
    "input_filename/0",
    "input_line_number/0",
    "inputs/0",
    "inside/1",
    "isempty/1",
    "isfinite/0",
    "isinfinite/0",
    "isnan/0",
    "isnormal/0",
    "iterables/0",
    "j0/0",
    "j1/0",
    "jn/2",
    "join/1",
    "keys/0",
    "keys_unsorted/0",
    "last/0",
    "last/1",
    "ldexp/2",
    "length/0",
    "lgamma/0",
    "lgamma_r/0",
    "limit/2",
    "localtime/0",
    "log/0",
    "log10/0",
    "log1p/0",
    "log2/0",
    "logb/0",
    "ltrim/0",
    "ltrimstr/1",
    "map/1",
    "map_values/1",
    "match/1",
    "match/2",
    "max/0",
    "max_by/1",
    "md5/0",
    "min/0",
    "min_by/1",
    "mktime/0",
    "modf/0",
    "modulemeta/0",
    "nan/0",
    "nearbyint/0",
    "nextafter/2",
    "nexttoward/2",
    "normals/0",
    "now/0",
    "nth/1",
    "nth/2",
    "nulls/0",
    "numbers/0",
    "objects/0",
    "path/1",
    "paths/0",
    "paths/1",
    "pick/1",
    "pow/2",
    "range/1",
    "range/2",
    "range/3",
    "recurse/0",
    "recurse/1",
    "recurse/2",
    "remainder/2",
    "repeat/1",
    "reverse/0",
    "rindex/1",
    "rint/0",
    "round/0",
    "rtrim/0",
    "rtrimstr/1",
    "scalars/0",
    "scalb/2",
    "scalbln/2",
    "scan/1",
    "scan/2",
    "select/1",
    "setpath/2",
    "sha256/0",
    "significand/0",
    "sin/0",
    "sinh/0",
    "skip/2",
    "sort/0",
    "sort_by/1",
    "split/1",
    "split/2",
    "splits/1",
    "splits/2",
    "sqrt/0",
    "startswith/1",
    "stderr/0",
    "strflocaltime/1",
    "strftime/1",
    "strings/0",
    "strptime/1",
    "sub/2",
    "sub/3",
    "tan/0",
    "tanh/0",
    "test/1",
    "test/2",
    "tgamma/0",
    "to_entries/0",
    "toboolean/0",
    "todate/0",
    "todateiso8601/0",
    "tojson/0",
    "tonumber/0",
    "tostream/0",
    "tostring/0",
    "transpose/0",
    "trim/0",
    "trimstr/1",
    "trunc/0",
    "truncate_stream/1",
    "type/0",
    "unique/0",
    "unique_by/1",
    "until/2",
    "utf8bytelength/0",
    "values/0",
    "walk/1",
    "while/2",
    "with_entries/1",
    "y0/0",
    "y1/0",
    "yn/2",
];
