//! Compact 64-bit bytecode instruction set for the resumable fork-stack `JqVm`.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use super::{EvalDialect, WindowFrame};
use crate::model::columnar::{LogicalType, ScalarValue};

pub(crate) const NUM_OPCODES: u8 = 63;

/// `Op::AccStep` flag: backtrack immediately after updating accumulator (`reduce`).
pub const ACC_STEP_BACKTRACK: u8 = 1 << 0;
/// Optional step (`?`) flag on `Index`, `Slice`, `JqIter`, `FactStep`, `TryBegin`, `JumpIfAbsent`.
pub(crate) const STEP_OPT: u8 = 1 << 0;
/// `Op::FactStep` flag: attribute step (`.&attr`) rather than semantic fact (`.@fact`).
pub(crate) const FACT_ATTR: u8 = 1 << 1;
/// `Op::Embed` flag: dynamic bindings argument is present on the stack.
pub(crate) const EMBED_HAS_ARG2: u8 = 1 << 0;
/// `Op::Throw` flag: static message in `key_consts[imm32]` instead of stack value.
pub(crate) const THROW_STATIC: u8 = 1 << 0;
/// `Op::Halt` flag: explicit exit code (`flags & 0x7F`) or dynamic value on stack.
pub(crate) const HALT_WITH_VALUE: u8 = 1 << 0;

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
        /// `+`
        Add = 0, /// `-`
        Sub = 1, /// `*`
        Mul = 2, /// `/`
        Div = 3, /// `%`
        Mod = 4, /// `==`
        Eq = 5, /// `!=`
        Ne = 6, /// `<`
        Lt = 7, /// `<=`
        Le = 8, /// `>`
        Gt = 9, /// `>=`
        Ge = 10, /// `same` (fidelity equality)
        Same = 11, /// `is` (view provenance identity)
        Is = 12, /// `in` (membership)
        In = 13,
    }
}

define_jq_enum! {
    /// Format string operator kind for `@text`, `@json`, `@uri`, `@urid`, `@csv`, `@tsv`, `@html`,
    /// `@sh`, `@base64`, `@base64d`, `@base32`, and `@base32d`.
    pub enum JqFormatKind {
        /// `@text`
        Text = 0 => "text", /// `@json`
        Json = 1 => "json", /// `@uri`
        Uri = 2 => "uri", /// `@urid`
        Urid = 3 => "urid", /// `@csv`
        Csv = 4 => "csv", /// `@tsv`
        Tsv = 5 => "tsv", /// `@html`
        Html = 6 => "html", /// `@sh`
        Sh = 7 => "sh", /// `@base64`
        Base64 = 8 => "base64", /// `@base64d`
        Base64d = 9 => "base64d", /// `@base32`
        Base32 = 10 => "base32", /// `@base32d`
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
pub(crate) enum SqPatternKind {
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
pub(crate) struct SqPatternSpec {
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
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SqStructPat {
    Any,
    Absent,
    LitJson(String),
    Glob(String),
    Regex { source: String, flags: String },
    Object(Vec<(String, u32)>),
}

#[allow(dead_code)]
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

#[allow(dead_code)]
impl SqPrimType {
    #[inline]
    pub(crate) const fn name(self) -> &'static str {
        const NAMES: [&str; 9] = [
            "bool", "int", "float", "number", "string", "bytes", "date", "time", "datetime",
        ];
        NAMES[self as usize]
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SqTypeSpec {
    Any,
    Prim(SqPrimType),
    Named(String),
    List(u32),
    Map(u32),
    Object(Vec<(String, bool, u32)>, bool),
    Nullable(u32),
    Union(Vec<u32>),
}

pub(crate) type SqSortDir = (bool, Option<bool>);
pub(crate) type SqGroupSpec = (Vec<String>, Vec<Vec<usize>>);

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SqWindowSpec {
    pub(crate) func: String,
    pub(crate) dirs: Vec<SqSortDir>,
    pub(crate) ignore_nulls: bool,
    pub(crate) frame: Option<WindowFrame>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SqFastMsgPart {
    Lit(String),
    Field(u8),
}

pub(crate) type SqFastCheckRule = (
    bool,
    u8,
    JqBinOp,
    ScalarValue,
    Option<u8>,
    Vec<SqFastMsgPart>,
);
pub(crate) type SqFastCheckSpec = (Vec<String>, Vec<SqFastCheckRule>);

/// Compact typed `sq` compiler metadata tables attached to [`JqProgram`].
#[allow(dead_code)]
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
}

#[allow(dead_code)]
impl SqSpecs {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.struct_pats.is_empty()
            && self.obj_pat_keys.is_empty()
            && self.types.is_empty()
            && self.shapes.is_empty()
            && self.sort_dirs.is_empty()
            && self.windows.is_empty()
            && self.groups.is_empty()
            && self.fast_checks.is_empty()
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
pub(crate) struct JqFuncMeta {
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
#[allow(missing_docs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Op {
    PushConst = 0,
    LoadInput = 1,
    Field = 2,
    Iter = 3,
    Comma = 4,
    Add = 5,
    Gt = 6,
    Select = 7,
    SetField = 8,
    Dup = 9,
    Jump = 10,
    Ret = 11,
    AccInit = 12,
    AccStep = 13,
    AccLoad = 14,
    PathBegin = 15,
    PathEnd = 16,
    LoadLocal = 17,
    StoreLocal = 18,
    Pop = 19,
    Swap = 20,
    Pick = 21,
    PushBigInt = 22,
    Empty = 23,
    JumpIfFalse = 24,
    JumpIfTrue = 25,
    TryBegin = 26,
    TryEnd = 27,
    Label = 28,
    Break = 29,
    Throw = 30,
    Halt = 31,
    BinOp = 32,
    Neg = 33,
    Not = 34,
    Index = 35,
    Slice = 36,
    JqIter = 37,
    FactStep = 38,
    CheckPath = 39,
    SetPath = 40,
    DelPaths = 41,
    GetPath = 42,
    ArrayPush = 43,
    ObjInit = 44,
    ObjInsert = 45,
    LoadGlobal = 46,
    LoadUpLocal = 47,
    MakeClosure = 48,
    CallDef = 49,
    TailCallDef = 50,
    CallClosure = 51,
    FuncRet = 52,
    CallBuiltin = 53,
    Format = 54,
    Embed = 55,
    MakeValClosure = 56,
    CallValClosure = 57,
    WithFacts = 58,
    JumpIfAbsent = 59,
    MakeObject = 60,
    ModifyLens = 61,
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

    /// Constructs an [`Op::CallBuiltin`] instruction dispatched by compact `u16` builtin ID.
    #[inline]
    #[must_use]
    pub(crate) const fn call_builtin_id(arity: u16, id: u16) -> Self {
        Self {
            op: Op::CallBuiltin,
            flags: Op::BUILTIN_BY_ID,
            reg_a: arity,
            imm32: id as u32,
        }
    }
}

macro_rules! define_builtin_ids {
    (
        $enum_name:ident, $id_fn:ident, $name_fn:ident, $names_const:ident;
        $($const_name:ident => $str_name:literal),* $(,)?
    ) => {
        #[repr(u16)]
        #[allow(non_camel_case_types)]
        enum $enum_name { $($const_name,)* }

        impl Op {
            const $names_const: &'static [&'static str] = &[$($str_name),*];
            $(#[allow(missing_docs, dead_code)] pub(crate) const $const_name: u16 = $enum_name::$const_name as u16;)*

            /// Resolves a builtin name to its compact `u16` dispatch ID.
            #[inline]
            #[must_use]
            pub(crate) fn $id_fn(name: &str) -> Option<u16> {
                match name {
                    $($str_name => Some(Self::$const_name),)*
                    _ => None,
                }
            }

            /// Returns the canonical name for a compact `u16` builtin ID.
            #[inline]
            #[must_use]
            pub(crate) const fn $name_fn(id: u16) -> Option<&'static str> {
                let idx = id as usize;
                if idx < Self::$names_const.len() {
                    Some(Self::$names_const[idx])
                } else {
                    None
                }
            }
        }
    };
}

impl Op {
    /// Flag on [`Op::CallBuiltin`] indicating `imm32` holds a compact `u16` builtin ID rather
    /// than a `key_consts` string index.
    pub(crate) const BUILTIN_BY_ID: u8 = 1 << 0;

    /// Returns `true` when jq builtin `id` preserves input provenance inside `path(...)`.
    #[inline]
    #[must_use]
    pub(crate) const fn jq_builtin_preserves_path(id: u16) -> bool {
        matches!(
            id,
            Self::JQ_BI_ARRAYS
                | Self::JQ_BI_BOOLEANS
                | Self::JQ_BI_ITERABLES
                | Self::JQ_BI_NULLS
                | Self::JQ_BI_NUMBERS
                | Self::JQ_BI_OBJECTS
                | Self::JQ_BI_SCALARS
                | Self::JQ_BI_STRINGS
                | Self::JQ_BI_VALUES
                | Self::JQ_BI_DEBUG
                | Self::JQ_BI_STDERR
        )
    }
}

#[rustfmt::skip]
define_builtin_ids!(
    JqBiId, jq_builtin_id, jq_builtin_name, JQ_BI_NAMES;
    // Generator / special VM builtins
    JQ_BI_INPUT => "input", JQ_BI_INPUTS => "inputs", JQ_BI_RANGE => "range",
    // Type predicates (path-preserving)
    JQ_BI_NULLS => "nulls", JQ_BI_BOOLEANS => "booleans", JQ_BI_NUMBERS => "numbers",
    JQ_BI_STRINGS => "strings", JQ_BI_ARRAYS => "arrays", JQ_BI_OBJECTS => "objects",
    JQ_BI_ITERABLES => "iterables", JQ_BI_SCALARS => "scalars", JQ_BI_VALUES => "values",
    // Core jq builtins
    JQ_BI_TYPE => "type", JQ_BI_LENGTH => "length", JQ_BI_UTF8BYTELENGTH => "utf8bytelength",
    JQ_BI_KEYS => "keys", JQ_BI_KEYS_UNSORTED => "keys_unsorted", JQ_BI_HAS => "has",
    JQ_BI_CONTAINS => "contains", JQ_BI_ADD => "add", JQ_BI_SORT => "sort",
    JQ_BI_SORT_BY_IMPL => "_sort_by_impl", JQ_BI_SORT_FIELD => "_sort_field",
    JQ_BI_UNIQUE => "unique", JQ_BI_UNIQUE_BY_IMPL => "_unique_by_impl",
    JQ_BI_GROUP_BY_IMPL => "_group_by_impl", JQ_BI_GROUP_FIELD => "_group_field",
    JQ_BI_UNIQUE_FIELD => "_unique_field", JQ_BI_MIN => "min", JQ_BI_MAX => "max",
    JQ_BI_MIN_BY_IMPL => "_min_by_impl", JQ_BI_MAX_BY_IMPL => "_max_by_impl",
    JQ_BI_MINMAX_FIELD => "_minmax_field", JQ_BI_MAP_FIELD_ADD => "_map_field_add",
    JQ_BI_REDUCE_FIELD_OP => "_reduce_field_op", JQ_BI_FLATTEN_IMPL => "_flatten",
    JQ_BI_BSEARCH => "bsearch", JQ_BI_TOSTRING => "tostring", JQ_BI_TOJSON => "tojson",
    JQ_BI_FROMJSON => "fromjson", JQ_BI_TONUMBER => "tonumber", JQ_BI_EXPLODE => "explode",
    JQ_BI_IMPLODE => "implode", JQ_BI_STARTSWITH => "startswith", JQ_BI_ENDSWITH => "endswith",
    JQ_BI_SPLIT => "split", JQ_BI_STRINDICES => "_strindices",
    JQ_BI_ASCII_DOWNCASE => "ascii_downcase", JQ_BI_ASCII_UPCASE => "ascii_upcase",
    JQ_BI_TRIM => "trim", JQ_BI_LTRIM => "ltrim", JQ_BI_RTRIM => "rtrim",
    JQ_BI_FORMAT => "format", JQ_BI_NAN => "nan", JQ_BI_INFINITE => "infinite",
    JQ_BI_ISNAN => "isnan", JQ_BI_ISINFINITE => "isinfinite", JQ_BI_ISNORMAL => "isnormal",
    JQ_BI_HAVE_DECNUM => "have_decnum", JQ_BI_HAVE_LITERAL_NUMBERS => "have_literal_numbers",
    JQ_BI_NOW => "now", JQ_BI_GMTIME => "gmtime", JQ_BI_LOCALTIME => "localtime",
    JQ_BI_MKTIME => "mktime", JQ_BI_STRFTIME => "strftime", JQ_BI_STRFLOCALTIME => "strflocaltime",
    JQ_BI_STRPTIME => "strptime", JQ_BI_FROMRFC3339 => "fromrfc3339", JQ_BI_TORFC3339 => "torfc3339",
    JQ_BI_UUID_V4 => "uuid_v4", JQ_BI_UUID_V7 => "uuid_v7", JQ_BI_DEBUG => "debug",
    JQ_BI_STDERR => "stderr", JQ_BI_BUILTINS => "builtins", JQ_BI_MODULEMETA => "modulemeta",
    JQ_BI_GET_SEARCH_LIST => "get_search_list", JQ_BI_GET_PROG_ORIGIN => "get_prog_origin",
    JQ_BI_GET_JQ_ORIGIN => "get_jq_origin", JQ_BI_INPUT_FILENAME => "input_filename",
    JQ_BI_INPUT_LINE_NUMBER => "input_line_number", JQ_BI_HEX_ENCODE => "hex_encode",
    JQ_BI_BASE64URL_ENCODE => "base64url_encode", JQ_BI_MD5 => "md5", JQ_BI_SHA256 => "sha256",
    JQ_BI_HEX_DECODE => "hex_decode", JQ_BI_BASE64URL_DECODE => "base64url_decode",
    JQ_BI_MATCH_IMPL => "_match_impl",
    // Math 0-arg
    JQ_BI_ACOS => "acos", JQ_BI_ACOSH => "acosh", JQ_BI_ASIN => "asin", JQ_BI_ASINH => "asinh",
    JQ_BI_ATAN => "atan", JQ_BI_ATANH => "atanh", JQ_BI_CBRT => "cbrt", JQ_BI_CEIL => "ceil",
    JQ_BI_COS => "cos", JQ_BI_COSH => "cosh", JQ_BI_ERF => "erf", JQ_BI_ERFC => "erfc",
    JQ_BI_EXP => "exp", JQ_BI_EXP10 => "exp10", JQ_BI_EXP2 => "exp2", JQ_BI_EXPM1 => "expm1",
    JQ_BI_FABS => "fabs", JQ_BI_FLOOR => "floor", JQ_BI_GAMMA => "gamma", JQ_BI_LGAMMA => "lgamma",
    JQ_BI_J0 => "j0", JQ_BI_J1 => "j1", JQ_BI_LOG => "log", JQ_BI_LOG10 => "log10",
    JQ_BI_LOG1P => "log1p", JQ_BI_LOG2 => "log2", JQ_BI_LOGB => "logb",
    JQ_BI_NEARBYINT => "nearbyint", JQ_BI_RINT => "rint", JQ_BI_ROUND => "round",
    JQ_BI_SIGNIFICAND => "significand", JQ_BI_SIN => "sin", JQ_BI_SINH => "sinh",
    JQ_BI_SQRT => "sqrt", JQ_BI_TAN => "tan", JQ_BI_TANH => "tanh", JQ_BI_TGAMMA => "tgamma",
    JQ_BI_TRUNC => "trunc", JQ_BI_Y0 => "y0", JQ_BI_Y1 => "y1", JQ_BI_FREXP => "frexp",
    JQ_BI_MODF => "modf", JQ_BI_LGAMMA_R => "lgamma_r",
    // Math 2-arg & 3-arg
    JQ_BI_ATAN2 => "atan2", JQ_BI_COPYSIGN => "copysign", JQ_BI_DREM => "drem",
    JQ_BI_REMAINDER => "remainder", JQ_BI_FDIM => "fdim", JQ_BI_FMAX => "fmax",
    JQ_BI_FMIN => "fmin", JQ_BI_FMOD => "fmod", JQ_BI_HYPOT => "hypot", JQ_BI_JN => "jn",
    JQ_BI_LDEXP => "ldexp", JQ_BI_SCALBLN => "scalbln", JQ_BI_NEXTAFTER => "nextafter",
    JQ_BI_NEXTTOWARD => "nexttoward", JQ_BI_POW => "pow", JQ_BI_YN => "yn",
    JQ_BI_SCALB => "scalb", JQ_BI_FMA => "fma",
);

#[rustfmt::skip]
define_builtin_ids!(
    SqBiId, sq_builtin_id, sq_builtin_name, SQ_BI_NAMES;
    // Internal compiler helpers
    SQ_BI_FSTR => "__sq_fstr", SQ_BI_OBJ_SPREAD => "__sq_obj_spread",
    SQ_BI_ITER_ARR => "__sq_iter_arr", SQ_BI_CAN_FAST_ITER => "__sq_can_fast_iter",
    SQ_BI_PACK => "__sq_pack", SQ_BI_INPUTS => "__sq_inputs", SQ_BI_PAT_LIT => "__sq_pat_lit",
    SQ_BI_MATCH_PAT => "__sq_match_pat", SQ_BI_PAT_ARR => "__sq_pat_arr",
    SQ_BI_PAT_OBJ => "__sq_pat_obj", SQ_BI_MATCH_FAIL => "__sq_match_fail",
    SQ_BI_LET_FAIL => "__sq_let_fail", SQ_BI_VALIDATE_TYPE => "__sq_validate_type",
    SQ_BI_SORT_BY_KEYS => "__sq_sort_by_keys", SQ_BI_GROUP_BY_KEYS => "__sq_group_by_keys",
    SQ_BI_EVAL_WINDOW => "__sq_eval_window", SQ_BI_CHECK_TREE_FOR => "__sq_check_tree_for",
    SQ_BI_FINDING => "__sq_finding", SQ_BI_EMIT_INTENT => "__sq_emit_intent",
    SQ_BI_BEGIN_DOC_UPDATE => "__sq_begin_doc_update",
    SQ_BI_FINISH_DOC_UPDATE => "__sq_finish_doc_update",
    SQ_BI_TREE_NODE_IDX => "__sq_tree_node_idx",
    // Aggregates, sketches, sequences, wrangling & statistics (contiguous range COUNT..=SUMMARY)
    SQ_BI_COUNT => "count", SQ_BI_COUNT_DISTINCT => "count_distinct",
    SQ_BI_APPROX_COUNT_DISTINCT => "approx_count_distinct",
    SQ_BI_APPROX_MEDIAN => "approx_median", SQ_BI_APPROX_QUANTILE => "approx_quantile",
    SQ_BI_APPROX_QUANTILE_REL => "approx_quantile_rel", SQ_BI_SUM => "sum", SQ_BI_MIN => "min",
    SQ_BI_MAX => "max", SQ_BI_FIRST => "first", SQ_BI_LAST => "last", SQ_BI_COLLECT => "collect",
    SQ_BI_ANY => "any", SQ_BI_ALL => "all", SQ_BI_DISTINCT => "distinct", SQ_BI_DEDUP => "dedup",
    SQ_BI_SORT => "sort", SQ_BI_REVERSE => "reverse", SQ_BI_FLATTEN => "flatten",
    SQ_BI_CHUNK => "chunk", SQ_BI_WINDOWS => "windows", SQ_BI_ZIP => "zip", SQ_BI_UNION => "union",
    SQ_BI_INTERSECT => "intersect", SQ_BI_EXCEPT => "except", SQ_BI_FROM_MEMBERS => "from_members",
    SQ_BI_FILL_FORWARD => "fill_forward", SQ_BI_FILL_BACKWARD => "fill_backward",
    SQ_BI_UNSPARSIFY => "unsparsify", SQ_BI_UNNEST => "unnest", SQ_BI_PIVOT => "pivot",
    SQ_BI_MELT => "melt", SQ_BI_AVG => "avg", SQ_BI_MEAN => "mean", SQ_BI_MEDIAN => "median",
    SQ_BI_VARIANCE => "variance", SQ_BI_STDDEV => "stddev",
    SQ_BI_SAMPLE_VARIANCE => "sample_variance", SQ_BI_SAMPLE_STDDEV => "sample_stddev",
    SQ_BI_IQR => "iqr", SQ_BI_MAD => "mad", SQ_BI_PERCENTILE => "percentile", SQ_BI_EWMA => "ewma",
    SQ_BI_COV => "cov", SQ_BI_CORR => "corr", SQ_BI_LINREG => "linreg",
    SQ_BI_MINMAX_SCALE => "minmax_scale", SQ_BI_CUMSUM => "cumsum", SQ_BI_CUMMIN => "cummin",
    SQ_BI_CUMMAX => "cummax", SQ_BI_DELTAS => "deltas", SQ_BI_ZSCORE => "zscore",
    SQ_BI_FRACTIONS => "fractions", SQ_BI_PCT_CHANGE => "pct_change",
    SQ_BI_MOVING_AVG => "moving_avg", SQ_BI_HISTOGRAM => "histogram", SQ_BI_SUMMARY => "summary",
    // Scalar, object & string
    SQ_BI_PRESENT => "present", SQ_BI_TYPE => "type", SQ_BI_IS_EMPTY => "is_empty",
    SQ_BI_NULLIF => "nullif", SQ_BI_KEYS => "keys", SQ_BI_VALUES => "values",
    SQ_BI_MEMBERS => "members", SQ_BI_HAS => "has", SQ_BI_DEEP_MERGE => "deep_merge",
    SQ_BI_MERGE_PATCH => "merge_patch", SQ_BI_PRUNE => "prune", SQ_BI_PRUNE_NULLS => "prune_nulls",
    SQ_BI_LOWER => "lower", SQ_BI_UPPER => "upper", SQ_BI_CLEAN_WHITESPACE => "clean_whitespace",
    SQ_BI_TO_SNAKE => "to_snake", SQ_BI_TO_CAMEL => "to_camel", SQ_BI_TO_KEBAB => "to_kebab",
    SQ_BI_TO_PASCAL => "to_pascal", SQ_BI_PAD_LEFT => "pad_left", SQ_BI_PAD_RIGHT => "pad_right",
    SQ_BI_TRIM => "trim", SQ_BI_LTRIM => "ltrim", SQ_BI_RTRIM => "rtrim", SQ_BI_SPLIT => "split",
    SQ_BI_STR_JOIN => "str_join", SQ_BI_REPLACE => "replace", SQ_BI_STARTS_WITH => "starts_with",
    SQ_BI_ENDS_WITH => "ends_with", SQ_BI_CONTAINS => "contains", SQ_BI_SUBSTR => "substr",
    SQ_BI_BYTE_LENGTH => "byte_length", SQ_BI_CODEPOINT_LENGTH => "codepoint_length",
    SQ_BI_GRAPHEME_LENGTH => "grapheme_length",
    // Math & casts & time (contiguous casts range TO_STRING..=DATE_PART)
    SQ_BI_ABS => "abs", SQ_BI_FLOOR => "floor", SQ_BI_CEIL => "ceil", SQ_BI_TRUNC => "trunc",
    SQ_BI_SQRT => "sqrt", SQ_BI_SIN => "sin", SQ_BI_COS => "cos", SQ_BI_TAN => "tan",
    SQ_BI_EXP => "exp", SQ_BI_LOG => "log", SQ_BI_LOG2 => "log2", SQ_BI_LOG10 => "log10",
    SQ_BI_CLAMP => "clamp", SQ_BI_ROUND => "round", SQ_BI_POW => "pow",
    SQ_BI_TO_STRING => "to_string", SQ_BI_TRY_STRING => "try_string", SQ_BI_TO_INT => "to_int",
    SQ_BI_TRY_INT => "try_int", SQ_BI_TO_FLOAT => "to_float", SQ_BI_TRY_FLOAT => "try_float",
    SQ_BI_TO_NUMBER => "to_number", SQ_BI_TRY_NUMBER => "try_number", SQ_BI_TO_BOOL => "to_bool",
    SQ_BI_TRY_BOOL => "try_bool", SQ_BI_TO_DATE => "to_date", SQ_BI_TRY_DATE => "try_date",
    SQ_BI_TO_DATETIME => "to_datetime", SQ_BI_TRY_DATETIME => "try_datetime",
    SQ_BI_DATE_PART => "date_part",
    // std/encode, std/crypto, std/net (contiguous extra range BASE32_ENCODE..=IP_IN_CIDR)
    SQ_BI_HEX_ENCODE => "hex_encode", SQ_BI_BASE64_ENCODE => "base64_encode",
    SQ_BI_BASE64URL_ENCODE => "base64url_encode", SQ_BI_HEX_DECODE => "hex_decode",
    SQ_BI_BASE64_DECODE => "base64_decode", SQ_BI_BASE64URL_DECODE => "base64url_decode",
    SQ_BI_URI_ENCODE => "uri_encode", SQ_BI_URL_ENCODE => "url_encode",
    SQ_BI_URI_DECODE => "uri_decode", SQ_BI_URL_DECODE => "url_decode",
    SQ_BI_HTML_ESCAPE => "html_escape", SQ_BI_MD5 => "md5", SQ_BI_SHA256 => "sha256",
    SQ_BI_BASE32_ENCODE => "base32_encode", SQ_BI_BASE58_ENCODE => "base58_encode",
    SQ_BI_SHA1 => "sha1", SQ_BI_SHA512 => "sha512", SQ_BI_BASE32_DECODE => "base32_decode",
    SQ_BI_BASE58_DECODE => "base58_decode", SQ_BI_HMAC_SHA256 => "hmac_sha256",
    SQ_BI_HMAC_SHA512 => "hmac_sha512", SQ_BI_CRC32 => "crc32", SQ_BI_FNV1A64 => "fnv1a64",
    SQ_BI_UUID_V7 => "uuid_v7", SQ_BI_PARSE_URL => "parse_url",
    SQ_BI_PARSE_QUERY => "parse_query", SQ_BI_PARSE_QUERY_STRING => "parse_query_string",
    SQ_BI_PARSE_QS => "parse_qs", SQ_BI_PARSE_LOGFMT => "parse_logfmt",
    SQ_BI_IP_VALID => "ip_valid", SQ_BI_IP_CANONICAL => "ip_canonical",
    SQ_BI_IP_CLASS => "ip_class", SQ_BI_IP_IN_CIDR => "ip_in_cidr",
    // Regex, glob, PEG & search
    SQ_BI_MATCHES => "matches", SQ_BI_REGEX_MATCH => "regex_match",
    SQ_BI_REGEX_CAPTURE => "regex_capture", SQ_BI_REGEX_REPLACE => "regex_replace",
    SQ_BI_REGEX_REPLACE_ALL => "regex_replace_all", SQ_BI_PARSE => "parse",
    SQ_BI_TRY_PARSE => "try_parse", SQ_BI_SEARCH => "search",
    // Facts & provenance
    SQ_BI_FACT => "fact", SQ_BI_ATTR => "attr", SQ_BI_FACTS => "facts",
    SQ_BI_COPY_FACTS => "copy_facts", SQ_BI_LOC => "loc", SQ_BI_RAW => "raw",
    SQ_BI_TEXT => "text", SQ_BI_SOURCE_FORMAT => "source_format",
);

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
    pub(crate) funcs: Vec<JqFuncMeta>,
    /// Global variable names indexed by [`Op::LoadGlobal`].
    pub globals: Vec<String>,
    /// Static global initializers (e.g. imported module data JSON strings or raw text).
    pub(crate) global_inits: Vec<Option<(bool, String)>>,
    /// Embedded `~lang{...}` / `~lang#{...}#` specifications indexed by [`Op::Embed`].
    pub(crate) embeds: Vec<JqEmbedSpec>,
    /// Compiled `sq` pattern/grammar specifications indexed by `ValueTag::Pattern`.
    pub(crate) patterns: Vec<SqPatternSpec>,
    pub(crate) sq_specs: Option<Box<SqSpecs>>,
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
            sq_specs: None,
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

    /// Returns borrowed `sq` compiler metadata when present.
    #[inline]
    pub(crate) fn sq_specs(&self) -> Option<&SqSpecs> {
        self.sq_specs.as_deref()
    }

    /// Resolves the canonical builtin name for an [`Op::CallBuiltin`] instruction, supporting both
    /// compact `u16` ID encoding and legacy `key_consts` string indices.
    #[inline]
    #[must_use]
    pub fn builtin_name(&self, ins: Instr) -> Option<&str> {
        if ins.op != Op::CallBuiltin {
            return None;
        }
        if (ins.flags & Op::BUILTIN_BY_ID) != 0 {
            let id = ins.imm32 as u16;
            if self.dialect == EvalDialect::Sq {
                Op::sq_builtin_name(id)
            } else {
                Op::jq_builtin_name(id)
            }
        } else {
            self.key_consts.get(ins.imm32 as usize).map(String::as_str)
        }
    }
}

/// Canonical list of `"name/arity"` jq builtins exposed by `builtins/0`.
#[rustfmt::skip]
pub(crate) const JQ_BUILTIN_NAMES: &[&str] = &[
    "not/0", "IN/1", "IN/2", "INDEX/1", "INDEX/2", "JOIN/2", "JOIN/3", "JOIN/4", "abs/0",
    "acos/0", "acosh/0", "add/0", "add/1", "all/0", "all/1", "all/2", "any/0", "any/1", "any/2",
    "arrays/0", "ascii_downcase/0", "ascii_upcase/0", "asin/0", "asinh/0", "atan/0", "atan2/2",
    "atanh/0", "base64url_decode/0", "base64url_encode/0", "booleans/0", "bsearch/1",
    "builtins/0", "capture/1", "capture/2", "cbrt/0", "ceil/0", "combinations/0",
    "combinations/1", "contains/1", "copysign/2", "cos/0", "cosh/0", "debug/0", "debug/1",
    "del/1", "delpaths/1", "drem/2", "empty/0", "endswith/1", "env/0", "erf/0", "erfc/0",
    "error/0", "error/1", "exp/0", "exp10/0", "exp2/0", "explode/0", "expm1/0", "fabs/0",
    "fdim/2", "finites/0", "first/0", "first/1", "flatten/0", "flatten/1", "floor/0", "fma/3",
    "fmax/2", "fmin/2", "fmod/2", "format/1", "frexp/0", "from_entries/0", "fromdate/0",
    "fromdateiso8601/0", "fromjson/0", "fromstream/1", "gamma/0", "get_jq_origin/0",
    "get_prog_origin/0", "get_search_list/0", "getpath/1", "gmtime/0", "group_by/1", "gsub/2",
    "gsub/3", "halt/0", "halt_error/0", "halt_error/1", "has/1", "have_decnum/0",
    "have_literal_numbers/0", "hex_decode/0", "hex_encode/0", "hypot/2", "implode/0", "in/1",
    "index/1", "indices/1", "infinite/0", "input/0", "input_filename/0", "input_line_number/0",
    "inputs/0", "inside/1", "isempty/1", "isfinite/0", "isinfinite/0", "isnan/0", "isnormal/0",
    "iterables/0", "j0/0", "j1/0", "jn/2", "join/1", "keys/0", "keys_unsorted/0", "last/0",
    "last/1", "ldexp/2", "length/0", "lgamma/0", "lgamma_r/0", "limit/2", "localtime/0", "log/0",
    "log10/0", "log1p/0", "log2/0", "logb/0", "ltrim/0", "ltrimstr/1", "map/1", "map_values/1",
    "match/1", "match/2", "max/0", "max_by/1", "md5/0", "min/0", "min_by/1", "mktime/0", "modf/0",
    "modulemeta/0", "nan/0", "nearbyint/0", "nextafter/2", "nexttoward/2", "normals/0", "now/0",
    "nth/1", "nth/2", "nulls/0", "numbers/0", "objects/0", "path/1", "paths/0", "paths/1",
    "pick/1", "pow/2", "range/1", "range/2", "range/3", "recurse/0", "recurse/1", "recurse/2",
    "remainder/2", "repeat/1", "reverse/0", "rindex/1", "rint/0", "round/0", "rtrim/0",
    "rtrimstr/1", "scalars/0", "scalb/2", "scalbln/2", "scan/1", "scan/2", "select/1",
    "setpath/2", "sha256/0", "significand/0", "sin/0", "sinh/0", "skip/2", "sort/0", "sort_by/1",
    "split/1", "split/2", "splits/1", "splits/2", "sqrt/0", "startswith/1", "stderr/0",
    "strflocaltime/1", "strftime/1", "strings/0", "strptime/1", "sub/2", "sub/3", "tan/0",
    "tanh/0", "test/1", "test/2", "tgamma/0", "to_entries/0", "toboolean/0", "todate/0",
    "todateiso8601/0", "tojson/0", "tonumber/0", "tostream/0", "tostring/0", "transpose/0",
    "trim/0", "trimstr/1", "trunc/0", "truncate_stream/1", "type/0", "unique/0", "unique_by/1",
    "until/2", "utf8bytelength/0", "values/0", "walk/1", "while/2", "with_entries/1", "y0/0",
    "y1/0", "yn/2",
];
