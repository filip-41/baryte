//! Flat arena-indexed expression IR ([`ExprArena`], [`ExprNode`], [`ExprId`]), typed AST
//! ([`Expr`]), and scan-predicate pushdown extraction.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use super::EvalDialect;
use super::plan::{FrameInterval, PlanId};
use crate::model::columnar::{CmpOp, LogicalType, PredicateOp, ScalarValue, ScanPredicate};

/// Interned zero-based column identifier inside [`ExprArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColId(pub u32);

/// Interned field/symbol identifier inside [`ExprArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SymId(pub u32);

/// Compact index referencing an [`ExprNode`] inside [`ExprArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprId(pub u32);

/// Scalar built-in function identifier evaluated directly by the shared `engine::stdlib`
/// dispatch table across SQL, `jq`, and `sq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum BuiltinId {
    // -- Strings --
    /// Character length for UTF-8 strings or byte length for binary columns (`Int64`).
    StrLen = 0,
    /// Unicode lowercase conversion for UTF-8 strings (`Utf8`).
    Lower = 1,
    /// Unicode uppercase conversion for UTF-8 strings (`Utf8`).
    Upper = 2,
    /// Numeric absolute value preserving input numeric type.
    Abs = 3,
    /// First non-null, non-absent argument per row.
    Coalesce = 4,
    /// Byte length of UTF-8 or binary value (`Int64`).
    OctetLen = 5,
    /// Trim whitespace or specified characters from both ends (`Utf8`).
    Trim = 6,
    /// Trim whitespace or specified characters from the left (`Utf8`).
    LTrim = 7,
    /// Trim whitespace or specified characters from the right (`Utf8`).
    RTrim = 8,
    /// Substring extraction (`substr(s, start[, len])`, dialect 1-based/0-based) (`Utf8`).
    Substr = 9,
    /// Replace all occurrences of a substring (`replace(s, from, to)`) (`Utf8`).
    Replace = 10,
    /// Split string by delimiter and return 1-based part (`split_part(s, delim, idx)`) (`Utf8`).
    SplitPart = 11,
    /// Split string by delimiter into a list of strings (`string_split(s, delim)`) (`List(Utf8)`).
    StringSplit = 12,
    /// Concatenate arguments skipping nulls (`concat(a, b, ...)`) (`Utf8`).
    Concat = 13,
    /// Concatenate non-null arguments with separator (`concat_ws(sep, a, b, ...)`) (`Utf8`).
    ConcatWs = 14,
    /// 1-based character position of needle in haystack (`instr`/`strpos`, `0` if absent) (`Int64`).
    Instr = 15,
    /// Prefix test (`starts_with(s, prefix)`) (`Bool`).
    StartsWith = 16,
    /// Suffix test (`ends_with(s, suffix)`) (`Bool`).
    EndsWith = 17,
    /// Substring membership test (`contains(s, needle)`) (`Bool`).
    Contains = 18,
    /// Leftmost `n` characters (`left(s, n)`) (`Utf8`).
    Left = 19,
    /// Rightmost `n` characters (`right(s, n)`) (`Utf8`).
    Right = 20,
    /// Left-pad string to width (`lpad(s, width[, pad])`) (`Utf8`).
    LPad = 21,
    /// Right-pad string to width (`rpad(s, width[, pad])`) (`Utf8`).
    RPad = 22,
    /// Reverse Unicode scalar values (`reverse(s)`) (`Utf8`).
    Reverse = 23,
    /// Repeat string `n` times (`repeat(s, n)`) (`Utf8`).
    Repeat = 24,
    /// SQL `LIKE` pattern match (`like(s, pat[, escape])`) (`Bool`).
    Like = 25,
    /// Case-insensitive SQL `ILIKE` pattern match (`ilike(s, pat[, escape])`) (`Bool`).
    ILike = 26,
    /// SQL `SIMILAR TO` pattern match (`similar_to(s, pat[, escape])`) (`Bool`).
    SimilarTo = 27,

    // -- Math (`libm`) --
    /// Ceiling (`Float64`).
    Ceil = 28,
    /// Floor (`Float64`).
    Floor = 29,
    /// Round half away from zero (`round(x[, digits])`) (`Float64`).
    Round = 30,
    /// Truncate toward zero (`trunc(x[, digits])`) (`Float64`).
    Trunc = 31,
    /// Square root (`Float64`).
    Sqrt = 32,
    /// Cube root (`Float64`).
    Cbrt = 33,
    /// Exponentiation (`pow(x, y)`) (`Float64`).
    Pow = 34,
    /// Natural exponential `e^x` (`Float64`).
    Exp = 35,
    /// Base-2 exponential `2^x` (`Float64`).
    Exp2 = 36,
    /// Natural logarithm (`Float64`).
    Ln = 37,
    /// Base-10 logarithm (`Float64`).
    Log10 = 38,
    /// Base-2 logarithm (`Float64`).
    Log2 = 39,
    /// Sine (`Float64`).
    Sin = 40,
    /// Cosine (`Float64`).
    Cos = 41,
    /// Tangent (`Float64`).
    Tan = 42,
    /// Arcsine (`Float64`).
    Asin = 43,
    /// Arccosine (`Float64`).
    Acos = 44,
    /// Arctangent (`Float64`).
    Atan = 45,
    /// Two-argument arctangent (`atan2(y, x)`) (`Float64`).
    Atan2 = 46,
    /// Hyperbolic sine (`Float64`).
    Sinh = 47,
    /// Hyperbolic cosine (`Float64`).
    Cosh = 48,
    /// Hyperbolic tangent (`Float64`).
    Tanh = 49,
    /// Euclidean hypotenuse `sqrt(x^2 + y^2)` (`Float64`).
    Hypot = 50,
    /// Sign of number (`-1`, `0`, `1`) (`Int64` or `Float64`).
    Sign = 51,
    /// Floating-point/integer modulo (`mod(x, y)`).
    Mod = 52,
    /// Mathematical constant pi (`Float64`).
    Pi = 53,
    /// NaN predicate (`isnan(x)`) (`Bool`).
    IsNan = 54,
    /// Infinity predicate (`isinfinite(x)`) (`Bool`).
    IsInfinite = 55,
    /// Error function (`erf(x)`) (`Float64`).
    Erf = 56,
    /// Complementary error function (`erfc(x)`) (`Float64`).
    Erfc = 57,
    /// Log-gamma function (`lgamma(x)`) (`Float64`).
    Lgamma = 58,
    /// Bessel function of the first kind order 0 (`j0(x)`) (`Float64`).
    J0 = 59,
    /// Bessel function of the first kind order 1 (`j1(x)`) (`Float64`).
    J1 = 60,
    /// Bessel function of the first kind order `n` (`jn(n, x)`) (`Float64`).
    Jn = 61,
    /// Bessel function of the second kind order 0 (`y0(x)`) (`Float64`).
    Y0 = 62,
    /// Bessel function of the second kind order 1 (`y1(x)`) (`Float64`).
    Y1 = 63,
    /// Bessel function of the second kind order `n` (`yn(n, x)`) (`Float64`).
    Yn = 64,

    // -- UTC Civil Date/Time --
    /// Parse ISO-8601 `YYYY-MM-DD` into [`LogicalType::Date32`].
    ParseDate = 65,
    /// Parse ISO-8601 timestamp into UTC microsecond [`LogicalType::Timestamp64`].
    ParseTimestamp = 66,
    /// Format a `Date32` or `Timestamp64` using glibc-consistent `strftime` specifiers (`Utf8`).
    Strftime = 67,
    /// Parse a string into UTC microsecond `Timestamp64` using `strptime` specifiers.
    Strptime = 68,
    /// Extract a date/time field (`extract(part, ts)`) (`Int64` or `Float64` for `epoch`).
    Extract = 69,
    /// Truncate a `Date32` or `Timestamp64` to unit (`date_trunc(part, ts)`).
    DateTrunc = 70,
    /// Add an interval or `(unit, count)` to a `Date32`/`Timestamp64` (`date_add`).
    DateAdd = 71,
    /// Signed difference in `unit` between two dates/timestamps (`date_diff(unit, start, end)`) (`Int64`).
    DateDiff = 72,
    /// Convert Unix epoch seconds (`f64`/`i64`) to UTC microsecond `Timestamp64`.
    ToTimestamp = 73,
    /// Construct a `Date32` from `(year, month, day)`.
    MakeDate = 74,
    /// Construct a UTC microsecond `Timestamp64` from `(year, month, day, hour, minute, second)`.
    MakeTimestamp = 75,
    /// Add a [`FrameInterval`] to a date or timestamp.
    IntervalAdd = 76,
    /// Subtract a [`FrameInterval`] from a date or timestamp.
    IntervalSub = 77,

    // -- Encodings & Digests --
    /// Hex-encode bytes/UTF-8 to lowercase hex (`Utf8`).
    ToHex = 78,
    /// Decode hex string to bytes (`Binary`).
    FromHex = 79,
    /// Standard Base64 encode (`Utf8`).
    Base64Encode = 80,
    /// Standard Base64 decode (`Binary`).
    Base64Decode = 81,
    /// URL-safe Base64 encode (`Utf8`).
    Base64UrlEncode = 82,
    /// URL-safe Base64 decode (`Binary`).
    Base64UrlDecode = 83,
    /// RFC 3986 percent-encoding (`Utf8`).
    UrlEncode = 84,
    /// RFC 3986 percent-decoding (`Utf8`).
    UrlDecode = 85,
    /// HTML entity escaping (`&`, `<`, `>`, `"`, `'`) (`Utf8`).
    HtmlEscape = 86,
    /// SHA-256 lowercase hex digest (`Utf8`).
    Sha256 = 87,
    /// MD5 lowercase hex digest (`Utf8`).
    Md5 = 88,
    /// FNV-1a 64-bit hash (`UInt64`).
    Fnv1a64 = 89,

    // -- Conditional / Type / Stats --
    /// Return `NULL` when `a == b`, otherwise `a` (`nullif(a, b)`).
    NullIf = 90,
    /// Return `b` when `a` is null/absent, otherwise `a` (`ifnull(a, b)`).
    IfNull = 91,
    /// SQL/engine runtime type name string (`typeof(x)`) (`Utf8`).
    TypeOf = 92,
    /// Greatest non-null value across arguments (`greatest(a, b, ...)`).
    Greatest = 93,
    /// Least non-null value across arguments (`least(a, b, ...)`).
    Least = 94,
    /// Strict null-propagating string concatenation (`a || b || ...`) (`Utf8`).
    ConcatStrict = 95,
}

impl BuiltinId {
    /// Total number of registered built-in functions.
    pub const COUNT: usize = 96;

    /// Resolves a case-insensitive function name (including standard SQL aliases) to a [`BuiltinId`].
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        let mut buf = [0u8; 32];
        if name.len() > buf.len() {
            return None;
        }
        for (i, b) in name.bytes().enumerate() {
            buf[i] = b.to_ascii_lowercase();
        }
        let lower = core::str::from_utf8(&buf[..name.len()]).ok()?;
        Some(match lower {
            "length" | "char_length" | "character_length" | "strlen" => Self::StrLen,
            "octet_length" | "byte_length" => Self::OctetLen,
            "lower" | "lcase" => Self::Lower,
            "upper" | "ucase" => Self::Upper,
            "trim" | "btrim" => Self::Trim,
            "ltrim" => Self::LTrim,
            "rtrim" => Self::RTrim,
            "substr" | "substring" => Self::Substr,
            "replace" => Self::Replace,
            "split_part" => Self::SplitPart,
            "string_split" | "str_split" => Self::StringSplit,
            "concat" => Self::Concat,
            "concat_ws" => Self::ConcatWs,
            "instr" | "strpos" => Self::Instr,
            "starts_with" | "prefix" => Self::StartsWith,
            "ends_with" | "suffix" => Self::EndsWith,
            "contains" => Self::Contains,
            "left" => Self::Left,
            "right" => Self::Right,
            "lpad" => Self::LPad,
            "rpad" => Self::RPad,
            "reverse" => Self::Reverse,
            "repeat" => Self::Repeat,
            "like" => Self::Like,
            "ilike" => Self::ILike,
            "similar_to" => Self::SimilarTo,
            "abs" => Self::Abs,
            "ceil" | "ceiling" => Self::Ceil,
            "floor" => Self::Floor,
            "round" => Self::Round,
            "trunc" | "truncate" => Self::Trunc,
            "sqrt" => Self::Sqrt,
            "cbrt" => Self::Cbrt,
            "pow" | "power" => Self::Pow,
            "exp" => Self::Exp,
            "exp2" => Self::Exp2,
            "ln" => Self::Ln,
            "log10" | "log" => Self::Log10,
            "log2" => Self::Log2,
            "sin" => Self::Sin,
            "cos" => Self::Cos,
            "tan" => Self::Tan,
            "asin" => Self::Asin,
            "acos" => Self::Acos,
            "atan" => Self::Atan,
            "atan2" => Self::Atan2,
            "sinh" => Self::Sinh,
            "cosh" => Self::Cosh,
            "tanh" => Self::Tanh,
            "hypot" => Self::Hypot,
            "sign" => Self::Sign,
            "mod" => Self::Mod,
            "pi" => Self::Pi,
            "isnan" => Self::IsNan,
            "isinfinite" | "isinf" => Self::IsInfinite,
            "erf" => Self::Erf,
            "erfc" => Self::Erfc,
            "lgamma" => Self::Lgamma,
            "j0" => Self::J0,
            "j1" => Self::J1,
            "jn" => Self::Jn,
            "y0" => Self::Y0,
            "y1" => Self::Y1,
            "yn" => Self::Yn,
            "parse_date" | "date" => Self::ParseDate,
            "parse_timestamp" | "timestamp" => Self::ParseTimestamp,
            "strftime" => Self::Strftime,
            "strptime" => Self::Strptime,
            "extract" | "date_part" => Self::Extract,
            "date_trunc" => Self::DateTrunc,
            "date_add" => Self::DateAdd,
            "date_diff" | "datediff" => Self::DateDiff,
            "to_timestamp" => Self::ToTimestamp,
            "make_date" => Self::MakeDate,
            "make_timestamp" => Self::MakeTimestamp,
            "to_hex" | "hex" => Self::ToHex,
            "from_hex" | "unhex" => Self::FromHex,
            "base64_encode" | "base64" | "to_base64" => Self::Base64Encode,
            "base64_decode" | "from_base64" => Self::Base64Decode,
            "base64url_encode" => Self::Base64UrlEncode,
            "base64url_decode" => Self::Base64UrlDecode,
            "url_encode" => Self::UrlEncode,
            "url_decode" => Self::UrlDecode,
            "html_escape" => Self::HtmlEscape,
            "sha256" => Self::Sha256,
            "md5" => Self::Md5,
            "fnv1a64" => Self::Fnv1a64,
            "coalesce" => Self::Coalesce,
            "nullif" => Self::NullIf,
            "ifnull" | "nvl" => Self::IfNull,
            "typeof" => Self::TypeOf,
            "greatest" => Self::Greatest,
            "least" => Self::Least,
            _ => return None,
        })
    }

    /// Returns the fixed output [`LogicalType`] when independent of input argument types.
    #[must_use]
    pub fn fixed_return_type(self) -> Option<LogicalType> {
        use crate::model::columnar::TimeUnit;
        Some(match self {
            Self::StrLen | Self::OctetLen | Self::Instr | Self::DateDiff => LogicalType::Int64,
            Self::Lower
            | Self::Upper
            | Self::Trim
            | Self::LTrim
            | Self::RTrim
            | Self::Substr
            | Self::Replace
            | Self::SplitPart
            | Self::Concat
            | Self::ConcatWs
            | Self::ConcatStrict
            | Self::Left
            | Self::Right
            | Self::LPad
            | Self::RPad
            | Self::Reverse
            | Self::Repeat
            | Self::Strftime
            | Self::ToHex
            | Self::Base64Encode
            | Self::Base64UrlEncode
            | Self::UrlEncode
            | Self::UrlDecode
            | Self::HtmlEscape
            | Self::Sha256
            | Self::Md5
            | Self::TypeOf => LogicalType::Utf8,
            Self::StringSplit => LogicalType::List(Box::new(LogicalType::Utf8)),
            Self::StartsWith
            | Self::EndsWith
            | Self::Contains
            | Self::Like
            | Self::ILike
            | Self::SimilarTo
            | Self::IsNan
            | Self::IsInfinite => LogicalType::Bool,
            Self::ParseDate | Self::MakeDate => LogicalType::Date32,
            Self::ParseTimestamp | Self::Strptime | Self::ToTimestamp | Self::MakeTimestamp => {
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 0,
                }
            }
            Self::FromHex | Self::Base64Decode | Self::Base64UrlDecode => LogicalType::Binary,
            Self::Fnv1a64 => LogicalType::UInt64,
            Self::Ceil
            | Self::Floor
            | Self::Round
            | Self::Trunc
            | Self::Sqrt
            | Self::Cbrt
            | Self::Pow
            | Self::Exp
            | Self::Exp2
            | Self::Ln
            | Self::Log10
            | Self::Log2
            | Self::Sin
            | Self::Cos
            | Self::Tan
            | Self::Asin
            | Self::Acos
            | Self::Atan
            | Self::Atan2
            | Self::Sinh
            | Self::Cosh
            | Self::Tanh
            | Self::Hypot
            | Self::Pi
            | Self::Erf
            | Self::Erfc
            | Self::Lgamma
            | Self::J0
            | Self::J1
            | Self::Jn
            | Self::Y0
            | Self::Y1
            | Self::Yn => LogicalType::Float64,
            _ => return None,
        })
    }

    /// Returns `true` if repeated calls with identical arguments always yield identical results.
    #[inline]
    #[must_use]
    pub const fn is_deterministic(self) -> bool {
        true
    }
}

/// Binary operator for arithmetic, comparison, and boolean logic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BinaryOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Remainder / modulo (`%`).
    Mod,
    /// Equality (`=`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Logical conjunction (`AND`).
    And,
    /// Logical disjunction (`OR`).
    Or,
}

impl BinaryOp {
    /// Converts comparison operators into [`CmpOp`], returning `None` for non-comparisons.
    #[inline]
    #[must_use]
    pub const fn to_cmp_op(self) -> Option<CmpOp> {
        match self {
            Self::Eq => Some(CmpOp::Eq),
            Self::Ne => Some(CmpOp::Ne),
            Self::Lt => Some(CmpOp::Lt),
            Self::Le => Some(CmpOp::Le),
            Self::Gt => Some(CmpOp::Gt),
            Self::Ge => Some(CmpOp::Ge),
            _ => None,
        }
    }

    /// Flips operand direction for a comparison operator (`a < b` becomes `b > a`).
    #[inline]
    #[must_use]
    pub const fn flip_cmp(self) -> Option<CmpOp> {
        match self {
            Self::Eq => Some(CmpOp::Eq),
            Self::Ne => Some(CmpOp::Ne),
            Self::Lt => Some(CmpOp::Gt),
            Self::Le => Some(CmpOp::Ge),
            Self::Gt => Some(CmpOp::Lt),
            Self::Ge => Some(CmpOp::Le),
            _ => None,
        }
    }
}

/// Unary operator for negation, boolean inversion, and null tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Logical negation (`NOT x`).
    Not,
    /// Null check (`x IS NULL`).
    IsNull,
    /// Non-null check (`x IS NOT NULL`).
    IsNotNull,
    /// Presence check (`present(x)`: `true` for valid or explicit `null`, `false` for `absent`).
    IsPresent,
}

/// Logical subquery predicate kind eliminated during top-down subquery unnesting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubqueryKind {
    /// Scalar subquery returning at most one row / one column.
    Scalar,
    /// Existential subquery (`EXISTS` or `NOT EXISTS`).
    Exists {
        /// `true` for `NOT EXISTS`.
        negated: bool,
    },
    /// Membership subquery (`expr [NOT] IN (subquery)`).
    In {
        /// Left-hand expression compared against subquery output column 0.
        expr: ExprId,
        /// `true` for `NOT IN`.
        negated: bool,
    },
    /// Quantified comparison (`expr op ANY|ALL (subquery)`).
    Quantified {
        /// Comparison operator (`Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`).
        op: BinaryOp,
        /// Left-hand expression.
        expr: ExprId,
        /// `true` for `ALL`, `false` for `ANY`/`SOME`.
        all: bool,
    },
}

/// Logical subquery descriptor stored inside [`ExprArena`] prior to decorrelation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubqueryExpr {
    /// Subquery evaluation mode (`Scalar`, `Exists`, `In`, `Quantified`).
    pub kind: SubqueryKind,
    /// Root [`PlanId`] of the inner query block inside the enclosing `PlanArena`.
    pub plan_id: PlanId,
    /// Outer columns referenced via [`ExprNode::OuterCol`] inside `plan_id`.
    pub outer_cols: Vec<ColId>,
}

/// Flat, `Copy` expression node stored inside [`ExprArena`] without per-node heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExprNode {
    /// Column reference by zero-based [`ColId`].
    Col(ColId),
    /// Scalar literal index into [`ExprArena`]'s literal pool.
    Lit(u32),
    /// Binary operation `(op, lhs, rhs)`.
    Binary(BinaryOp, ExprId, ExprId),
    /// Unary operation `(op, arg)`.
    Unary(UnaryOp, ExprId),
    /// Range comparison `(arg, lo, hi, lo_inclusive, hi_inclusive)`.
    Between(ExprId, ExprId, ExprId, bool, bool),
    /// Membership test `(arg, list_start, list_len)` referencing [`ExprArena::args`].
    InList(ExprId, u32, u32),
    /// Explicit cast `(arg, ty_idx)` referencing [`ExprArena::logical_type`].
    Cast(ExprId, u32),
    /// Scoped per-row error capture `(body, fallback)`.
    TryCatch(ExprId, ExprId),
    /// Built-in call `(builtin, args_start, args_len)` referencing [`ExprArena::args`].
    Call(BuiltinId, u32, u32),
    /// Field path traversal `(base, path_start, path_len)` referencing [`ExprArena::path`].
    PathGet(ExprId, u32, u32),
    /// Searched `CASE WHEN c0 THEN v0 ... ELSE e END` where `arg_pool[start .. start + 2*pairs]`
    /// holds alternating `(cond, result)` pairs.
    Case(u32, u32, Option<ExprId>),
    /// Null-safe distinctness comparison `(lhs, rhs, negated)` where `negated = true` is
    /// `IS NOT DISTINCT FROM`.
    IsDistinctFrom(ExprId, ExprId, bool),
    /// Calendar/duration interval literal index into [`ExprArena::interval`].
    Interval(u32),
    /// Query parameter reference (`$name` or `$1`) indexing [`ExprArena::param_name`].
    Param(u32),
    /// Correlated outer-scope column reference `(depth, col)` eliminated by decorrelation.
    OuterCol(u32, ColId),
    /// Logical subquery expression indexing [`ExprArena::subquery`], eliminated by decorrelation.
    Subquery(u32),
}

/// Contiguous flat arena storing [`ExprNode`]s, interned [`SymId`]s, argument lists, literals,
/// intervals, parameters, subqueries, and cast target types without recursive `Box` indirection.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExprArena {
    nodes: Vec<ExprNode>,
    arg_pool: Vec<ExprId>,
    sym_pool: Vec<SymId>,
    syms: Vec<String>,
    lits: Vec<ScalarValue>,
    types: Vec<LogicalType>,
    intervals: Vec<FrameInterval>,
    params: Vec<String>,
    subqueries: Vec<SubqueryExpr>,
}

impl ExprArena {
    /// Creates an empty [`ExprArena`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            arg_pool: Vec::new(),
            sym_pool: Vec::new(),
            syms: Vec::new(),
            lits: Vec::new(),
            types: Vec::new(),
            intervals: Vec::new(),
            params: Vec::new(),
            subqueries: Vec::new(),
        }
    }
    /// Returns the number of expression nodes in this arena.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    /// Returns `true` if this arena contains zero expression nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
    /// Returns all expression nodes stored in this arena.
    #[must_use]
    pub fn nodes(&self) -> &[ExprNode] {
        &self.nodes
    }
    /// Replaces the [`ExprNode`] stored at `id` in place.
    pub fn set_node(&mut self, id: ExprId, node: ExprNode) {
        if let Some(slot) = self.nodes.get_mut(id.0 as usize) {
            *slot = node;
        }
    }
    /// Interns `name`, returning an existing [`SymId`] or inserting a new one.
    pub fn intern_sym(&mut self, name: &str) -> SymId {
        if let Some(pos) = self.syms.iter().position(|s| s == name) {
            return SymId(pos as u32);
        }
        let id = SymId(u32::try_from(self.syms.len()).expect("ExprArena symbols overflow"));
        self.syms.push(String::from(name));
        id
    }
    /// Resolves an interned [`SymId`] back to its string slice.
    #[must_use]
    pub fn sym(&self, id: SymId) -> Option<&str> {
        self.syms.get(id.0 as usize).map(String::as_str)
    }
    /// Appends a raw [`ExprNode`] to the arena and returns its [`ExprId`].
    pub fn add_expr(&mut self, node: ExprNode) -> ExprId {
        let id = ExprId(u32::try_from(self.nodes.len()).expect("ExprArena nodes overflow"));
        self.nodes.push(node);
        id
    }
    /// Returns the [`ExprNode`] at `id`.
    #[must_use]
    pub fn node(&self, id: ExprId) -> Option<ExprNode> {
        self.nodes.get(id.0 as usize).copied()
    }
    /// Returns a pooled argument slice (`InList` items, `Call` arguments, or `Case` pairs).
    #[must_use]
    pub fn args(&self, start: u32, len: u32) -> &[ExprId] {
        self.arg_pool
            .get(start as usize..start as usize + len as usize)
            .unwrap_or(&[])
    }
    /// Returns a pooled [`SymId`] path slice for [`ExprNode::PathGet`].
    #[must_use]
    pub fn path(&self, start: u32, len: u32) -> &[SymId] {
        self.sym_pool
            .get(start as usize..start as usize + len as usize)
            .unwrap_or(&[])
    }
    /// Returns the [`ScalarValue`] literal at `idx`.
    #[must_use]
    pub fn lit(&self, idx: u32) -> Option<&ScalarValue> {
        self.lits.get(idx as usize)
    }
    /// Returns the [`LogicalType`] cast target at `idx`.
    #[must_use]
    pub fn logical_type(&self, idx: u32) -> Option<&LogicalType> {
        self.types.get(idx as usize)
    }
    /// Returns the [`FrameInterval`] literal at `idx`.
    #[must_use]
    pub fn interval(&self, idx: u32) -> Option<FrameInterval> {
        self.intervals.get(idx as usize).copied()
    }
    /// Returns the query parameter name at `idx`.
    #[must_use]
    pub fn param_name(&self, idx: u32) -> Option<&str> {
        self.params.get(idx as usize).map(String::as_str)
    }
    /// Returns the [`SubqueryExpr`] descriptor at `idx`.
    #[must_use]
    pub fn subquery(&self, idx: u32) -> Option<&SubqueryExpr> {
        self.subqueries.get(idx as usize)
    }
    /// Inserts a column reference node.
    pub fn col(&mut self, col: ColId) -> ExprId {
        self.add_expr(ExprNode::Col(col))
    }
    /// Inserts a scalar literal node.
    pub fn lit_expr(&mut self, value: ScalarValue) -> ExprId {
        let idx = u32::try_from(self.lits.len()).expect("ExprArena literals overflow");
        self.lits.push(value);
        self.add_expr(ExprNode::Lit(idx))
    }
    /// Inserts a binary operation node.
    pub fn binary(&mut self, op: BinaryOp, lhs: ExprId, rhs: ExprId) -> ExprId {
        self.add_expr(ExprNode::Binary(op, lhs, rhs))
    }
    /// Inserts a unary operation node.
    pub fn unary(&mut self, op: UnaryOp, arg: ExprId) -> ExprId {
        self.add_expr(ExprNode::Unary(op, arg))
    }
    /// Inserts a range `BETWEEN` node.
    pub fn between(
        &mut self,
        arg: ExprId,
        lo: ExprId,
        hi: ExprId,
        lo_inclusive: bool,
        hi_inclusive: bool,
    ) -> ExprId {
        self.add_expr(ExprNode::Between(arg, lo, hi, lo_inclusive, hi_inclusive))
    }
    /// Inserts an `IN (...)` list membership node.
    pub fn in_list(&mut self, arg: ExprId, items: &[ExprId]) -> ExprId {
        let start = u32::try_from(self.arg_pool.len()).expect("ExprArena arg_pool overflow");
        self.arg_pool.extend_from_slice(items);
        self.add_expr(ExprNode::InList(arg, start, items.len() as u32))
    }
    /// Inserts an explicit cast node.
    pub fn cast(&mut self, arg: ExprId, to: LogicalType) -> ExprId {
        let ti = u32::try_from(self.types.len()).expect("ExprArena types overflow");
        self.types.push(to);
        self.add_expr(ExprNode::Cast(arg, ti))
    }
    /// Inserts a `TRY_CAST(arg AS to)` node (`TryCatch(Cast(arg, to), Lit(Null))`).
    pub fn try_cast(&mut self, arg: ExprId, to: LogicalType) -> ExprId {
        let c = self.cast(arg, to);
        let null = self.lit_expr(ScalarValue::Null);
        self.add_expr(ExprNode::TryCatch(c, null))
    }
    /// Inserts a scoped `TryCatch(body, fallback)` node.
    pub fn try_catch(&mut self, body: ExprId, fallback: ExprId) -> ExprId {
        self.add_expr(ExprNode::TryCatch(body, fallback))
    }
    /// Inserts a built-in function call node.
    pub fn call(&mut self, builtin: BuiltinId, args: &[ExprId]) -> ExprId {
        let start = u32::try_from(self.arg_pool.len()).expect("ExprArena arg_pool overflow");
        self.arg_pool.extend_from_slice(args);
        self.add_expr(ExprNode::Call(builtin, start, args.len() as u32))
    }
    /// Inserts a [`ExprNode::PathGet`] field traversal node from interned [`SymId`]s.
    pub fn path_get(&mut self, base: ExprId, path: &[SymId]) -> ExprId {
        let start = u32::try_from(self.sym_pool.len()).expect("ExprArena sym_pool overflow");
        self.sym_pool.extend_from_slice(path);
        self.add_expr(ExprNode::PathGet(base, start, path.len() as u32))
    }
    /// Inserts a searched `CASE WHEN ... THEN ... ELSE ... END` node.
    pub fn case_expr(
        &mut self,
        when_then: &[(ExprId, ExprId)],
        else_expr: Option<ExprId>,
    ) -> ExprId {
        let start = u32::try_from(self.arg_pool.len()).expect("ExprArena arg_pool overflow");
        for &(c, v) in when_then {
            self.arg_pool.push(c);
            self.arg_pool.push(v);
        }
        self.add_expr(ExprNode::Case(start, when_then.len() as u32, else_expr))
    }
    /// Inserts an `IS [NOT] DISTINCT FROM` comparison node.
    pub fn is_distinct_from(&mut self, lhs: ExprId, rhs: ExprId, negated: bool) -> ExprId {
        self.add_expr(ExprNode::IsDistinctFrom(lhs, rhs, negated))
    }
    /// Inserts a [`FrameInterval`] literal node.
    pub fn interval_expr(&mut self, interval: FrameInterval) -> ExprId {
        let idx = u32::try_from(self.intervals.len()).expect("ExprArena intervals overflow");
        self.intervals.push(interval);
        self.add_expr(ExprNode::Interval(idx))
    }
    /// Inserts a `$param` parameter reference node.
    pub fn param_expr(&mut self, name: &str) -> ExprId {
        let idx = if let Some(pos) = self.params.iter().position(|p| p == name) {
            pos as u32
        } else {
            let idx = u32::try_from(self.params.len()).expect("ExprArena params overflow");
            self.params.push(String::from(name));
            idx
        };
        self.add_expr(ExprNode::Param(idx))
    }
    /// Inserts a correlated outer-scope column reference node.
    pub fn outer_col(&mut self, depth: u32, col: ColId) -> ExprId {
        self.add_expr(ExprNode::OuterCol(depth, col))
    }
    /// Inserts a logical subquery expression node.
    pub fn subquery_expr(&mut self, sub: SubqueryExpr) -> ExprId {
        let idx = u32::try_from(self.subqueries.len()).expect("ExprArena subqueries overflow");
        self.subqueries.push(sub);
        self.add_expr(ExprNode::Subquery(idx))
    }
    /// Visits every [`ExprId`] in the subtree rooted at `root` in preorder.
    pub fn visit_expr(&self, root: ExprId, f: &mut impl FnMut(ExprId, ExprNode)) {
        let Some(node) = self.node(root) else { return };
        f(root, node);
        match node {
            ExprNode::Binary(_, l, r)
            | ExprNode::TryCatch(l, r)
            | ExprNode::IsDistinctFrom(l, r, _) => {
                self.visit_expr(l, f);
                self.visit_expr(r, f);
            }
            ExprNode::Unary(_, a) | ExprNode::Cast(a, _) | ExprNode::PathGet(a, _, _) => {
                self.visit_expr(a, f)
            }
            ExprNode::Between(a, l, h, _, _) => {
                self.visit_expr(a, f);
                self.visit_expr(l, f);
                self.visit_expr(h, f);
            }
            ExprNode::InList(a, s, n) => {
                self.visit_expr(a, f);
                for &x in self.args(s, n) {
                    self.visit_expr(x, f);
                }
            }
            ExprNode::Call(_, s, n) => {
                for &x in self.args(s, n) {
                    self.visit_expr(x, f);
                }
            }
            ExprNode::Case(s, n, el) => {
                for &x in self.args(s, n * 2) {
                    self.visit_expr(x, f);
                }
                if let Some(e) = el {
                    self.visit_expr(e, f);
                }
            }
            _ => {}
        }
    }

    /// Rewrites an expression subtree bottom-up, invoking `f` on every node first.
    pub fn rewrite_expr(
        &mut self,
        id: ExprId,
        f: &mut impl FnMut(&mut Self, ExprId, ExprNode) -> Option<ExprId>,
    ) -> ExprId {
        let Some(node) = self.node(id) else { return id };
        if let Some(rep) = f(self, id, node) {
            return rep;
        }
        match node {
            ExprNode::Binary(op, l, r) => {
                let (nl, nr) = (self.rewrite_expr(l, f), self.rewrite_expr(r, f));
                if nl == l && nr == r {
                    id
                } else {
                    self.binary(op, nl, nr)
                }
            }
            ExprNode::Unary(op, a) => {
                let na = self.rewrite_expr(a, f);
                if na == a { id } else { self.unary(op, na) }
            }
            ExprNode::Between(a, l, h, li, hi) => {
                let (na, nl, nh) = (
                    self.rewrite_expr(a, f),
                    self.rewrite_expr(l, f),
                    self.rewrite_expr(h, f),
                );
                if na == a && nl == l && nh == h {
                    id
                } else {
                    self.between(na, nl, nh, li, hi)
                }
            }
            ExprNode::InList(a, s, n) => {
                let na = self.rewrite_expr(a, f);
                let orig = self.args(s, n).to_vec();
                let mut ch = na != a;
                let next: Vec<ExprId> = orig
                    .into_iter()
                    .map(|x| {
                        let nx = self.rewrite_expr(x, f);
                        ch |= nx != x;
                        nx
                    })
                    .collect();
                if ch { self.in_list(na, &next) } else { id }
            }
            ExprNode::Cast(a, ti) => {
                let na = self.rewrite_expr(a, f);
                if na == a {
                    id
                } else {
                    self.add_expr(ExprNode::Cast(na, ti))
                }
            }
            ExprNode::TryCatch(b, fb) => {
                let (nb, nf) = (self.rewrite_expr(b, f), self.rewrite_expr(fb, f));
                if nb == b && nf == fb {
                    id
                } else {
                    self.try_catch(nb, nf)
                }
            }
            ExprNode::Call(bi, s, n) => {
                let orig = self.args(s, n).to_vec();
                let mut ch = false;
                let next: Vec<ExprId> = orig
                    .into_iter()
                    .map(|x| {
                        let nx = self.rewrite_expr(x, f);
                        ch |= nx != x;
                        nx
                    })
                    .collect();
                if ch { self.call(bi, &next) } else { id }
            }
            ExprNode::PathGet(b, s, n) => {
                let nb = self.rewrite_expr(b, f);
                if nb == b {
                    id
                } else {
                    self.add_expr(ExprNode::PathGet(nb, s, n))
                }
            }
            ExprNode::Case(s, n, el) => {
                let raw = self.args(s, n * 2).to_vec();
                let mut ch = false;
                let mut pairs = Vec::with_capacity(n as usize);
                for c in raw.chunks_exact(2) {
                    let (nc, nv) = (self.rewrite_expr(c[0], f), self.rewrite_expr(c[1], f));
                    ch |= nc != c[0] || nv != c[1];
                    pairs.push((nc, nv));
                }
                let nel = el.map(|e| {
                    let ne = self.rewrite_expr(e, f);
                    ch |= ne != e;
                    ne
                });
                if ch { self.case_expr(&pairs, nel) } else { id }
            }
            ExprNode::IsDistinctFrom(l, r, neg) => {
                let (nl, nr) = (self.rewrite_expr(l, f), self.rewrite_expr(r, f));
                if nl == l && nr == r {
                    id
                } else {
                    self.is_distinct_from(nl, nr, neg)
                }
            }
            _ => id,
        }
    }

    /// Clones the subtree rooted at `root` from `src` into `self`, remapping columns via `map_col`.
    pub fn import_subtree(
        &mut self,
        src: &ExprArena,
        root: ExprId,
        map_col: &mut impl FnMut(ColId) -> ColId,
    ) -> ExprId {
        let Some(node) = src.node(root) else {
            return self.lit_expr(ScalarValue::Null);
        };
        match node {
            ExprNode::Col(c) => self.col(map_col(c)),
            ExprNode::Lit(i) => self.lit_expr(src.lit(i).cloned().unwrap_or(ScalarValue::Null)),
            ExprNode::Binary(op, l, r) => {
                let nl = self.import_subtree(src, l, map_col);
                let nr = self.import_subtree(src, r, map_col);
                self.binary(op, nl, nr)
            }
            ExprNode::Unary(op, a) => {
                let na = self.import_subtree(src, a, map_col);
                self.unary(op, na)
            }
            ExprNode::Between(a, l, h, li, hi) => {
                let na = self.import_subtree(src, a, map_col);
                let nl = self.import_subtree(src, l, map_col);
                let nh = self.import_subtree(src, h, map_col);
                self.between(na, nl, nh, li, hi)
            }
            ExprNode::InList(a, s, n) => {
                let na = self.import_subtree(src, a, map_col);
                let items: Vec<ExprId> = src
                    .args(s, n)
                    .iter()
                    .map(|&id| self.import_subtree(src, id, map_col))
                    .collect();
                self.in_list(na, &items)
            }
            ExprNode::Cast(a, ti) => {
                let na = self.import_subtree(src, a, map_col);
                let ty = src.logical_type(ti).cloned().unwrap_or(LogicalType::Null);
                self.cast(na, ty)
            }
            ExprNode::TryCatch(b, f) => {
                let nb = self.import_subtree(src, b, map_col);
                let nf = self.import_subtree(src, f, map_col);
                self.try_catch(nb, nf)
            }
            ExprNode::Call(bi, s, n) => {
                let args: Vec<ExprId> = src
                    .args(s, n)
                    .iter()
                    .map(|&id| self.import_subtree(src, id, map_col))
                    .collect();
                self.call(bi, &args)
            }
            ExprNode::PathGet(b, s, n) => {
                let nb = self.import_subtree(src, b, map_col);
                let syms: Vec<SymId> = src
                    .path(s, n)
                    .iter()
                    .map(|&sym| self.intern_sym(src.sym(sym).unwrap_or("")))
                    .collect();
                self.path_get(nb, &syms)
            }
            ExprNode::Case(s, n, el) => {
                let raw = src.args(s, n * 2);
                let mut pairs = Vec::with_capacity(n as usize);
                for ch in raw.chunks_exact(2) {
                    let nc = self.import_subtree(src, ch[0], map_col);
                    let nv = self.import_subtree(src, ch[1], map_col);
                    pairs.push((nc, nv));
                }
                let nel = el.map(|e| self.import_subtree(src, e, map_col));
                self.case_expr(&pairs, nel)
            }
            ExprNode::IsDistinctFrom(l, r, neg) => {
                let nl = self.import_subtree(src, l, map_col);
                let nr = self.import_subtree(src, r, map_col);
                self.is_distinct_from(nl, nr, neg)
            }
            ExprNode::Interval(i) => self.interval_expr(src.interval(i).unwrap_or_default()),
            ExprNode::Param(i) => self.param_expr(src.param_name(i).unwrap_or("")),
            ExprNode::OuterCol(d, c) => self.outer_col(d, c),
            ExprNode::Subquery(i) => {
                if let Some(sub) = src.subquery(i).cloned() {
                    let kind = match sub.kind {
                        SubqueryKind::Scalar => SubqueryKind::Scalar,
                        SubqueryKind::Exists { negated } => SubqueryKind::Exists { negated },
                        SubqueryKind::In { expr, negated } => SubqueryKind::In {
                            expr: self.import_subtree(src, expr, map_col),
                            negated,
                        },
                        SubqueryKind::Quantified { op, expr, all } => SubqueryKind::Quantified {
                            op,
                            expr: self.import_subtree(src, expr, map_col),
                            all,
                        },
                    };
                    self.subquery_expr(SubqueryExpr {
                        kind,
                        plan_id: sub.plan_id,
                        outer_cols: sub.outer_cols,
                    })
                } else {
                    self.lit_expr(ScalarValue::Null)
                }
            }
        }
    }
    /// Lowers a boxed [`Expr`] tree into flat [`ExprNode`] entries in this arena.
    pub fn lower_expr(&mut self, expr: &Expr) -> ExprId {
        match expr {
            Expr::Col(idx) => self.col(ColId(*idx as u32)),
            Expr::Lit(val) => self.lit_expr(val.clone()),
            Expr::Binary { op, lhs, rhs } => {
                let (l, r) = (self.lower_expr(lhs), self.lower_expr(rhs));
                self.binary(*op, l, r)
            }
            Expr::Unary { op, arg } => {
                let a = self.lower_expr(arg);
                self.unary(*op, a)
            }
            Expr::Between {
                arg,
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
            } => {
                let (a, l, h) = (
                    self.lower_expr(arg),
                    self.lower_expr(lo),
                    self.lower_expr(hi),
                );
                self.add_expr(ExprNode::Between(a, l, h, *lo_inclusive, *hi_inclusive))
            }
            Expr::InList { arg, list } => {
                let a = self.lower_expr(arg);
                let ids: Vec<ExprId> = list.iter().map(|i| self.lower_expr(i)).collect();
                let start = u32::try_from(self.arg_pool.len()).expect("arg_pool overflow");
                self.arg_pool.extend_from_slice(&ids);
                self.add_expr(ExprNode::InList(a, start, ids.len() as u32))
            }
            Expr::Cast { arg, to } => {
                let (a, ti) = (
                    self.lower_expr(arg),
                    u32::try_from(self.types.len()).expect("types overflow"),
                );
                self.types.push(to.clone());
                self.add_expr(ExprNode::Cast(a, ti))
            }
            Expr::TryCatch { body, fallback } => {
                let (b, f) = (self.lower_expr(body), self.lower_expr(fallback));
                self.add_expr(ExprNode::TryCatch(b, f))
            }
        }
    }
}

/// Typed scalar expression tree evaluated over columnar batches.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Expr {
    /// Reference to a zero-based column index in the current batch.
    Col(usize),
    /// Constant scalar literal.
    Lit(ScalarValue),
    /// Binary operation over two sub-expressions.
    Binary {
        /// Binary operator.
        op: BinaryOp,
        /// Left-hand operand.
        lhs: Box<Expr>,
        /// Right-hand operand.
        rhs: Box<Expr>,
    },
    /// Unary operation over one sub-expression.
    Unary {
        /// Unary operator.
        op: UnaryOp,
        /// Operand expression.
        arg: Box<Expr>,
    },
    /// Range comparison (`lo <=/< arg <=/< hi`).
    Between {
        /// Tested value expression.
        arg: Box<Expr>,
        /// Lower bound expression.
        lo: Box<Expr>,
        /// Upper bound expression.
        hi: Box<Expr>,
        /// `true` for `>= lo`, `false` for `> lo`.
        lo_inclusive: bool,
        /// `true` for `<= hi`, `false` for `< hi`.
        hi_inclusive: bool,
    },
    /// Membership test (`arg IN (list...)`).
    InList {
        /// Tested value expression.
        arg: Box<Expr>,
        /// Candidate expressions.
        list: Vec<Expr>,
    },
    /// Explicit type conversion.
    Cast {
        /// Source expression.
        arg: Box<Expr>,
        /// Target logical type.
        to: LogicalType,
    },
    /// Scoped per-row error capture (`try body catch fallback`): evaluates `body` capturing row
    /// errors into a transient error mask and substitutes `fallback` for errored rows before
    /// returning a clean column vector.
    TryCatch {
        /// Expression evaluated with per-row error capture.
        body: Box<Expr>,
        /// Fallback expression substituted wherever `body` errored.
        fallback: Box<Expr>,
    },
}

impl Expr {
    /// Creates a column reference expression.
    #[inline]
    #[must_use]
    pub const fn col(index: usize) -> Self {
        Self::Col(index)
    }

    /// Creates a scalar literal expression.
    #[inline]
    #[must_use]
    pub const fn lit(value: ScalarValue) -> Self {
        Self::Lit(value)
    }

    /// Creates a binary expression.
    #[inline]
    #[must_use]
    pub fn binary(op: BinaryOp, lhs: Expr, rhs: Expr) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    /// Creates a unary expression.
    #[inline]
    #[must_use]
    pub fn unary(op: UnaryOp, arg: Expr) -> Self {
        Self::Unary {
            op,
            arg: Box::new(arg),
        }
    }

    /// Creates a range `BETWEEN` expression.
    #[inline]
    #[must_use]
    pub fn between(arg: Expr, lo: Expr, hi: Expr, lo_inclusive: bool, hi_inclusive: bool) -> Self {
        Self::Between {
            arg: Box::new(arg),
            lo: Box::new(lo),
            hi: Box::new(hi),
            lo_inclusive,
            hi_inclusive,
        }
    }

    /// Creates a membership `IN` list expression.
    #[inline]
    #[must_use]
    pub fn in_list(arg: Expr, list: Vec<Expr>) -> Self {
        Self::InList {
            arg: Box::new(arg),
            list,
        }
    }

    /// Creates a type cast expression.
    #[inline]
    #[must_use]
    pub fn cast(arg: Expr, to: LogicalType) -> Self {
        Self::Cast {
            arg: Box::new(arg),
            to,
        }
    }

    /// Creates a scoped `try body catch fallback` expression.
    #[inline]
    #[must_use]
    pub fn try_catch(body: Expr, fallback: Expr) -> Self {
        Self::TryCatch {
            body: Box::new(body),
            fallback: Box::new(fallback),
        }
    }
}

/// Attempts to lower a single non-`And` arena conjunct into a [`ScanPredicate`].
fn try_lower_arena_conjunct(arena: &ExprArena, id: ExprId) -> Option<ScanPredicate> {
    match arena.node(id)? {
        ExprNode::Binary(op, lhs, rhs) => match (arena.node(lhs)?, arena.node(rhs)?) {
            (ExprNode::Col(col), ExprNode::Lit(li)) => Some(ScanPredicate {
                col: col.0 as usize,
                op: PredicateOp::Cmp(op.to_cmp_op()?, arena.lit(li)?.clone()),
            }),
            (ExprNode::Lit(li), ExprNode::Col(col)) => Some(ScanPredicate {
                col: col.0 as usize,
                op: PredicateOp::Cmp(op.flip_cmp()?, arena.lit(li)?.clone()),
            }),
            _ => None,
        },
        ExprNode::Between(arg, lo, hi, lo_inclusive, hi_inclusive) => {
            match (arena.node(arg)?, arena.node(lo)?, arena.node(hi)?) {
                (ExprNode::Col(col), ExprNode::Lit(li), ExprNode::Lit(hi_i)) => {
                    Some(ScanPredicate {
                        col: col.0 as usize,
                        op: PredicateOp::Between {
                            lo: arena.lit(li)?.clone(),
                            hi: arena.lit(hi_i)?.clone(),
                            lo_inclusive,
                            hi_inclusive,
                        },
                    })
                }
                _ => None,
            }
        }
        ExprNode::InList(arg, list_start, list_len) => {
            let ExprNode::Col(col) = arena.node(arg)? else {
                return None;
            };
            let vals = arena
                .args(list_start, list_len)
                .iter()
                .map(|&item_id| match arena.node(item_id)? {
                    ExprNode::Lit(li) => arena.lit(li).cloned(),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            Some(ScanPredicate {
                col: col.0 as usize,
                op: PredicateOp::InList(vals),
            })
        }
        ExprNode::Unary(op, arg) => {
            let ExprNode::Col(col) = arena.node(arg)? else {
                return None;
            };
            match op {
                UnaryOp::IsNull => Some(ScanPredicate {
                    col: col.0 as usize,
                    op: PredicateOp::IsNull,
                }),
                UnaryOp::IsNotNull => Some(ScanPredicate {
                    col: col.0 as usize,
                    op: PredicateOp::IsNotNull,
                }),
                UnaryOp::Neg | UnaryOp::Not | UnaryOp::IsPresent => None,
            }
        }
        _ => None,
    }
}

fn collect_conjuncts<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let Expr::Binary {
        op: BinaryOp::And,
        lhs,
        rhs,
    } = expr
    {
        collect_conjuncts(lhs, out);
        collect_conjuncts(rhs, out);
    } else {
        out.push(expr);
    }
}

/// Returns `true` if `scalar` can be handled natively by SQL 3VL [`ScanPredicate`] evaluation
/// against a column of `logical_type` without cross-family coercion.
fn predicate_scalar_compatible(logical_type: &LogicalType, scalar: &ScalarValue) -> bool {
    let base = match logical_type {
        LogicalType::Dict { value_type, .. } => value_type.as_ref(),
        other => other,
    };
    if scalar.is_absent() {
        return false;
    }
    if scalar.is_null() {
        return true;
    }
    match base {
        LogicalType::Bool => matches!(scalar, ScalarValue::Bool(_)),
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Int64
        | LogicalType::UInt64
        | LogicalType::Timestamp64 { .. } => {
            matches!(
                scalar,
                ScalarValue::Int32(_)
                    | ScalarValue::Int64(_)
                    | ScalarValue::UInt64(_)
                    | ScalarValue::Int128(_)
                    | ScalarValue::Date32(_)
                    | ScalarValue::Timestamp64 { .. }
                    | ScalarValue::Decimal128 { scale: 0, .. }
            )
        }
        LogicalType::Decimal {
            scale: col_scale, ..
        } => match scalar {
            ScalarValue::Decimal128 { scale, .. } => *scale == *col_scale,
            ScalarValue::Int32(_)
            | ScalarValue::Int64(_)
            | ScalarValue::UInt64(_)
            | ScalarValue::Int128(_) => *col_scale == 0,
            _ => false,
        },
        LogicalType::Float64 => {
            matches!(
                scalar,
                ScalarValue::Float64(_)
                    | ScalarValue::Int32(_)
                    | ScalarValue::Int64(_)
                    | ScalarValue::UInt64(_)
            )
        }
        LogicalType::Utf8 | LogicalType::Binary => {
            matches!(scalar, ScalarValue::Utf8(_) | ScalarValue::Binary(_))
        }
        LogicalType::Null => true,
        LogicalType::Dict { .. }
        | LogicalType::Variant
        | LogicalType::Struct(_)
        | LogicalType::List(_) => false,
    }
}

/// Returns `true` if `op` has identical semantics under `dialect` and SQL 3VL scan-predicate
/// evaluation (in particular, never matching `NULL` rows under `dialect` when SQL 3VL drops them).
fn predicate_safe_for_dialect(op: &PredicateOp, dialect: EvalDialect) -> bool {
    match op {
        PredicateOp::IsNull => dialect != EvalDialect::Sq,
        PredicateOp::IsNotNull => true,
        PredicateOp::Cmp(cmp, val) => match dialect {
            EvalDialect::Sql3vl => !val.is_absent(),
            EvalDialect::Sq => !val.is_null_or_absent() && *cmp == CmpOp::Eq,
            EvalDialect::Jq2vl => {
                !val.is_null_or_absent() && matches!(cmp, CmpOp::Eq | CmpOp::Gt | CmpOp::Ge)
            }
        },
        PredicateOp::Between { lo, hi, .. } => match dialect {
            EvalDialect::Sql3vl => !lo.is_absent() && !hi.is_absent(),
            EvalDialect::Sq => false,
            EvalDialect::Jq2vl => !lo.is_null_or_absent() && !hi.is_null_or_absent(),
        },
        PredicateOp::InList(vals) => match dialect {
            EvalDialect::Sql3vl => vals.iter().all(|v| !v.is_absent()),
            EvalDialect::Sq => false,
            EvalDialect::Jq2vl => vals.iter().all(|v| !v.is_null_or_absent()),
        },
    }
}

fn validate_pred_for_col<'a>(
    pred: ScanPredicate,
    col_type: impl Fn(usize) -> Option<&'a LogicalType>,
    dialect: EvalDialect,
) -> Option<ScanPredicate> {
    if !predicate_safe_for_dialect(&pred.op, dialect) {
        return None;
    }
    let col_ty = col_type(pred.col)?;
    let compat = match &pred.op {
        PredicateOp::IsNull | PredicateOp::IsNotNull => true,
        PredicateOp::Cmp(_, val) => predicate_scalar_compatible(col_ty, val),
        PredicateOp::Between { lo, hi, .. } => {
            predicate_scalar_compatible(col_ty, lo) && predicate_scalar_compatible(col_ty, hi)
        }
        PredicateOp::InList(vals) => vals.iter().all(|v| predicate_scalar_compatible(col_ty, v)),
    };
    compat.then_some(pred)
}

/// Lowers a single non-`And` arena conjunct into a [`ScanPredicate`] validated against a
/// column-type lookup `col_type` and `dialect`.
#[cfg_attr(not(feature = "engine-vec"), allow(dead_code))]
pub(crate) fn try_lower_arena_conjunct_with<'a>(
    arena: &ExprArena,
    id: ExprId,
    col_type: impl Fn(usize) -> Option<&'a LogicalType>,
    dialect: EvalDialect,
) -> Option<ScanPredicate> {
    validate_pred_for_col(try_lower_arena_conjunct(arena, id)?, col_type, dialect)
}

fn try_lower_compatible_conjunct(
    expr: &Expr,
    schema: Option<&[LogicalType]>,
    dialect: EvalDialect,
) -> Option<ScanPredicate> {
    let mut arena = ExprArena::new();
    let id = arena.lower_expr(expr);
    match schema {
        Some(cols) => try_lower_arena_conjunct_with(&arena, id, |c| cols.get(c), dialect),
        None => {
            let pred = try_lower_arena_conjunct(&arena, id)?;
            predicate_safe_for_dialect(&pred.op, dialect).then_some(pred)
        }
    }
}

/// Splits top-level `AND` conjuncts of `expr` into schema- and dialect-verified [`ScanPredicate`]s
/// suitable for SQL 3VL format scan pushdown, leaving type-mismatched or non-3VL null-matching
/// conjuncts in the residual [`Expr`].
#[must_use]
pub fn extract_scan_predicates_for(
    expr: &Expr,
    schema: &[LogicalType],
    dialect: EvalDialect,
) -> (Vec<ScanPredicate>, Option<Expr>) {
    extract_scan_predicates_inner(expr, Some(schema), dialect)
}

/// Splits top-level `AND` conjuncts of `expr` into [`ScanPredicate`]s suitable for format scan
/// pushdown under [`EvalDialect::Sql3vl`], plus any residual [`Expr`] that must be evaluated in
/// the vectorized filter.
///
/// Pushable forms:
/// - `Col op Lit` and flipped `Lit op Col` (`=`, `!=`, `<`, `<=`, `>`, `>=`)
/// - `Between` with a `Col` target and `Lit` bounds
/// - `InList` with a `Col` target and all-`Lit` items
/// - `IsNull(Col)` and `IsNotNull(Col)`
#[must_use]
pub fn extract_scan_predicates(expr: &Expr) -> (Vec<ScanPredicate>, Option<Expr>) {
    extract_scan_predicates_inner(expr, None, EvalDialect::Sql3vl)
}

fn extract_scan_predicates_inner(
    expr: &Expr,
    schema: Option<&[LogicalType]>,
    dialect: EvalDialect,
) -> (Vec<ScanPredicate>, Option<Expr>) {
    let mut conjuncts = Vec::new();
    collect_conjuncts(expr, &mut conjuncts);

    let mut pushed = Vec::new();
    let mut residual: Option<Expr> = None;

    for conj in conjuncts {
        if let Some(pred) = try_lower_compatible_conjunct(conj, schema, dialect) {
            pushed.push(pred);
        } else {
            let owned = conj.clone();
            residual = Some(match residual {
                None => owned,
                Some(prev) => Expr::binary(BinaryOp::And, prev, owned),
            });
        }
    }

    (pushed, residual)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec;

    #[test]
    fn extract_splits_all_pushable_forms_and_preserves_residuals() {
        let e = Expr::binary(
            BinaryOp::And,
            Expr::binary(
                BinaryOp::And,
                Expr::binary(
                    BinaryOp::Ge,
                    Expr::col(0),
                    Expr::lit(ScalarValue::Int64(10)),
                ),
                Expr::binary(BinaryOp::Lt, Expr::lit(ScalarValue::Int64(5)), Expr::col(1)),
            ),
            Expr::binary(
                BinaryOp::And,
                Expr::between(
                    Expr::col(2),
                    Expr::lit(ScalarValue::Float64(1.0)),
                    Expr::lit(ScalarValue::Float64(9.0)),
                    true,
                    false,
                ),
                Expr::binary(
                    BinaryOp::And,
                    Expr::in_list(
                        Expr::col(3),
                        vec![
                            Expr::lit(ScalarValue::Utf8(String::from("a"))),
                            Expr::lit(ScalarValue::Utf8(String::from("b"))),
                        ],
                    ),
                    Expr::binary(
                        BinaryOp::And,
                        Expr::unary(UnaryOp::IsNotNull, Expr::col(4)),
                        Expr::binary(
                            BinaryOp::And,
                            Expr::unary(UnaryOp::IsNull, Expr::col(5)),
                            Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::col(1)),
                        ),
                    ),
                ),
            ),
        );

        let (preds, residual) = extract_scan_predicates(&e);
        assert_eq!(preds.len(), 6);
        assert_eq!(
            preds[0],
            ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(10)),
            }
        );
        // Flipped: 5 < col1 => col1 > 5
        assert_eq!(
            preds[1],
            ScanPredicate {
                col: 1,
                op: PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(5)),
            }
        );
        assert_eq!(
            preds[2],
            ScanPredicate {
                col: 2,
                op: PredicateOp::Between {
                    lo: ScalarValue::Float64(1.0),
                    hi: ScalarValue::Float64(9.0),
                    lo_inclusive: true,
                    hi_inclusive: false,
                },
            }
        );
        assert_eq!(
            preds[3],
            ScanPredicate {
                col: 3,
                op: PredicateOp::InList(vec![
                    ScalarValue::Utf8(String::from("a")),
                    ScalarValue::Utf8(String::from("b")),
                ]),
            }
        );
        assert_eq!(
            preds[4],
            ScanPredicate {
                col: 4,
                op: PredicateOp::IsNotNull,
            }
        );
        assert_eq!(
            preds[5],
            ScanPredicate {
                col: 5,
                op: PredicateOp::IsNull,
            }
        );
        assert_eq!(
            residual,
            Some(Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::col(1)))
        );
    }

    #[test]
    fn non_pushable_expressions_stay_residual() {
        let or_expr = Expr::binary(
            BinaryOp::Or,
            Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Int64(1))),
            Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Int64(2))),
        );
        let (preds, residual) = extract_scan_predicates(&or_expr);
        assert!(preds.is_empty());
        assert_eq!(residual, Some(or_expr));

        let dyn_in = Expr::in_list(
            Expr::col(0),
            vec![Expr::lit(ScalarValue::Int64(1)), Expr::col(1)],
        );
        let (preds2, residual2) = extract_scan_predicates(&dyn_in);
        assert!(preds2.is_empty());
        assert_eq!(residual2, Some(dyn_in));
    }

    #[test]
    fn expr_arena_interns_symbols_and_lowers_calls_and_paths() {
        let mut arena = ExprArena::new();
        let s_user = arena.intern_sym("user");
        let s_name = arena.intern_sym("name");
        assert_eq!(arena.intern_sym("user"), s_user);
        assert_eq!(arena.sym(s_user), Some("user"));
        assert_eq!(arena.sym(s_name), Some("name"));

        let base = arena.col(ColId(0));
        let path_id = arena.path_get(base, &[s_user, s_name]);
        let len_id = arena.call(BuiltinId::StrLen, &[path_id]);
        assert_eq!(arena.len(), 3);
        assert_eq!(
            arena.node(len_id),
            Some(ExprNode::Call(BuiltinId::StrLen, 0, 1))
        );
        assert_eq!(arena.args(0, 1), &[path_id]);
        assert_eq!(arena.path(0, 2), &[s_user, s_name]);
        let lower_id = arena.call(BuiltinId::Lower, &[path_id]);
        assert!(arena.node(lower_id).is_some());
    }

    #[test]
    fn sq_dialect_blocks_unsound_null_ordering_between_and_inlist_pushdown() {
        let schema = [LogicalType::Int64];
        let residual_cases = [
            Expr::unary(UnaryOp::IsNull, Expr::col(0)),
            Expr::binary(BinaryOp::Lt, Expr::col(0), Expr::lit(ScalarValue::Int64(5))),
            Expr::binary(BinaryOp::Le, Expr::col(0), Expr::lit(ScalarValue::Int64(5))),
            Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::lit(ScalarValue::Int64(5))),
            Expr::binary(BinaryOp::Ge, Expr::col(0), Expr::lit(ScalarValue::Int64(5))),
            Expr::between(
                Expr::col(0),
                Expr::lit(ScalarValue::Int64(1)),
                Expr::lit(ScalarValue::Int64(5)),
                true,
                true,
            ),
            Expr::in_list(
                Expr::col(0),
                vec![
                    Expr::lit(ScalarValue::Int64(1)),
                    Expr::lit(ScalarValue::Int64(2)),
                ],
            ),
        ];
        for expr in &residual_cases {
            let (preds, residual) = extract_scan_predicates_for(expr, &schema, EvalDialect::Sq);
            assert!(preds.is_empty(), "Sq must not push {expr:?}");
            assert!(residual.is_some());
        }
        let eq_expr = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Int64(5)));
        let (eq_preds, eq_res) = extract_scan_predicates_for(&eq_expr, &schema, EvalDialect::Sq);
        assert_eq!(eq_preds.len(), 1);
        assert!(eq_res.is_none());
        let not_null = Expr::unary(UnaryOp::IsNotNull, Expr::col(0));
        let (nn_preds, nn_res) = extract_scan_predicates_for(&not_null, &schema, EvalDialect::Sq);
        assert_eq!(nn_preds.len(), 1);
        assert!(nn_res.is_none());
    }
}
