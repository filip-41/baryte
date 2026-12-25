//! Flat arena-indexed expression IR ([`ExprArena`], [`ExprNode`], [`ExprId`]), typed AST
//! ([`Expr`]), and scan-predicate pushdown extraction.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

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

macro_rules! define_builtins {
    (
        $(
            $(#[doc = $doc:literal])+
            $var:ident = $id:literal => $ret:tt : [$($alias:literal),* $(,)?]
        ),* $(,)?
    ) => {
        /// Scalar built-in function identifier evaluated directly by the shared `engine::stdlib`
        /// dispatch table across SQL, `jq`, and `sq`.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u16)]
        pub enum BuiltinId {
            $(
                $(#[doc = $doc])+
                $var = $id,
            )*
        }

        impl BuiltinId {
            /// Total number of registered built-in functions.
            pub const COUNT: usize = 0usize $(+ { let _ = Self::$var; 1 })*;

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
                match lower {
                    $($( $alias => Some(Self::$var), )*)*
                    _ => None,
                }
            }

            /// Returns the fixed output [`LogicalType`] when independent of input argument types.
            #[must_use]
            pub fn fixed_return_type(self) -> Option<LogicalType> {
                use crate::model::columnar::TimeUnit;
                match self {
                    $(Self::$var => define_builtins!(@ret $ret),)*
                }
            }

            /// Returns `true` if repeated calls with identical arguments always yield identical results.
            #[inline]
            #[must_use]
            pub const fn is_deterministic(self) -> bool {
                true
            }
        }
    };
    (@ret None) => { None };
    (@ret ListUtf8) => { Some(LogicalType::List(Box::new(LogicalType::Utf8))) };
    (@ret TsUs) => { Some(LogicalType::Timestamp64 { unit: TimeUnit::Microsecond, tz_id: 0 }) };
    (@ret $ty:ident) => { Some(LogicalType::$ty) };
}

define_builtins! {
    /// Character length for UTF-8 strings or byte length for binary columns (`Int64`).
    StrLen = 0 => Int64 : ["length", "char_length", "character_length", "strlen"],
    /// Unicode lowercase conversion for UTF-8 strings (`Utf8`).
    Lower = 1 => Utf8 : ["lower", "lcase"],
    /// Unicode uppercase conversion for UTF-8 strings (`Utf8`).
    Upper = 2 => Utf8 : ["upper", "ucase"],
    /// Numeric absolute value preserving input numeric type.
    Abs = 3 => None : ["abs"],
    /// First non-null, non-absent argument per row.
    Coalesce = 4 => None : ["coalesce"],
    /// Byte length of UTF-8 or binary value (`Int64`).
    OctetLen = 5 => Int64 : ["octet_length", "byte_length"],
    /// Trim whitespace or specified characters from both ends (`Utf8`).
    Trim = 6 => Utf8 : ["trim", "btrim"],
    /// Trim whitespace or specified characters from the left (`Utf8`).
    LTrim = 7 => Utf8 : ["ltrim"],
    /// Trim whitespace or specified characters from the right (`Utf8`).
    RTrim = 8 => Utf8 : ["rtrim"],
    /// Substring extraction (`substr(s, start[, len])`, dialect 1-based/0-based) (`Utf8`).
    Substr = 9 => Utf8 : ["substr", "substring"],
    /// Replace all occurrences of a substring (`replace(s, from, to)`) (`Utf8`).
    Replace = 10 => Utf8 : ["replace"],
    /// Split string by delimiter and return 1-based part (`split_part(s, delim, idx)`) (`Utf8`).
    SplitPart = 11 => Utf8 : ["split_part"],
    /// Split string by delimiter into a list of strings (`string_split(s, delim)`) (`List(Utf8)`).
    StringSplit = 12 => ListUtf8 : ["string_split", "str_split"],
    /// Concatenate arguments skipping nulls (`concat(a, b, ...)`) (`Utf8`).
    Concat = 13 => Utf8 : ["concat"],
    /// Concatenate non-null arguments with separator (`concat_ws(sep, a, b, ...)`) (`Utf8`).
    ConcatWs = 14 => Utf8 : ["concat_ws"],
    /// 1-based character position of needle in haystack (`instr`/`strpos`, `0` if absent) (`Int64`).
    Instr = 15 => Int64 : ["instr", "strpos"],
    /// Prefix test (`starts_with(s, prefix)`) (`Bool`).
    StartsWith = 16 => Bool : ["starts_with", "prefix"],
    /// Suffix test (`ends_with(s, suffix)`) (`Bool`).
    EndsWith = 17 => Bool : ["ends_with", "suffix"],
    /// Substring membership test (`contains(s, needle)`) (`Bool`).
    Contains = 18 => Bool : ["contains"],
    /// Leftmost `n` characters (`left(s, n)`) (`Utf8`).
    Left = 19 => Utf8 : ["left"],
    /// Rightmost `n` characters (`right(s, n)`) (`Utf8`).
    Right = 20 => Utf8 : ["right"],
    /// Left-pad string to width (`lpad(s, width[, pad])`) (`Utf8`).
    LPad = 21 => Utf8 : ["lpad"],
    /// Right-pad string to width (`rpad(s, width[, pad])`) (`Utf8`).
    RPad = 22 => Utf8 : ["rpad"],
    /// Reverse Unicode scalar values (`reverse(s)`) (`Utf8`).
    Reverse = 23 => Utf8 : ["reverse"],
    /// Repeat string `n` times (`repeat(s, n)`) (`Utf8`).
    Repeat = 24 => Utf8 : ["repeat"],
    /// SQL `LIKE` pattern match (`like(s, pat[, escape])`) (`Bool`).
    Like = 25 => Bool : ["like"],
    /// Case-insensitive SQL `ILIKE` pattern match (`ilike(s, pat[, escape])`) (`Bool`).
    ILike = 26 => Bool : ["ilike"],
    /// SQL `SIMILAR TO` pattern match (`similar_to(s, pat[, escape])`) (`Bool`).
    SimilarTo = 27 => Bool : ["similar_to"],
    /// Ceiling (`Float64`).
    Ceil = 28 => Float64 : ["ceil", "ceiling"],
    /// Floor (`Float64`).
    Floor = 29 => Float64 : ["floor"],
    /// Round half away from zero (`round(x[, digits])`) (`Float64`).
    Round = 30 => Float64 : ["round"],
    /// Truncate toward zero (`trunc(x[, digits])`) (`Float64`).
    Trunc = 31 => Float64 : ["trunc", "truncate"],
    /// Square root (`Float64`).
    Sqrt = 32 => Float64 : ["sqrt"],
    /// Cube root (`Float64`).
    Cbrt = 33 => Float64 : ["cbrt"],
    /// Exponentiation (`pow(x, y)`) (`Float64`).
    Pow = 34 => Float64 : ["pow", "power"],
    /// Natural exponential `e^x` (`Float64`).
    Exp = 35 => Float64 : ["exp"],
    /// Base-2 exponential `2^x` (`Float64`).
    Exp2 = 36 => Float64 : ["exp2"],
    /// Natural logarithm (`Float64`).
    Ln = 37 => Float64 : ["ln"],
    /// Base-10 logarithm (`Float64`).
    Log10 = 38 => Float64 : ["log10", "log"],
    /// Base-2 logarithm (`Float64`).
    Log2 = 39 => Float64 : ["log2"],
    /// Sine (`Float64`).
    Sin = 40 => Float64 : ["sin"],
    /// Cosine (`Float64`).
    Cos = 41 => Float64 : ["cos"],
    /// Tangent (`Float64`).
    Tan = 42 => Float64 : ["tan"],
    /// Arcsine (`Float64`).
    Asin = 43 => Float64 : ["asin"],
    /// Arccosine (`Float64`).
    Acos = 44 => Float64 : ["acos"],
    /// Arctangent (`Float64`).
    Atan = 45 => Float64 : ["atan"],
    /// Two-argument arctangent (`atan2(y, x)`) (`Float64`).
    Atan2 = 46 => Float64 : ["atan2"],
    /// Hyperbolic sine (`Float64`).
    Sinh = 47 => Float64 : ["sinh"],
    /// Hyperbolic cosine (`Float64`).
    Cosh = 48 => Float64 : ["cosh"],
    /// Hyperbolic tangent (`Float64`).
    Tanh = 49 => Float64 : ["tanh"],
    /// Euclidean hypotenuse `sqrt(x^2 + y^2)` (`Float64`).
    Hypot = 50 => Float64 : ["hypot"],
    /// Sign of number (`-1`, `0`, `1`) (`Int64` or `Float64`).
    Sign = 51 => None : ["sign"],
    /// Floating-point/integer modulo (`mod(x, y)`).
    Mod = 52 => None : ["mod"],
    /// Mathematical constant pi (`Float64`).
    Pi = 53 => Float64 : ["pi"],
    /// NaN predicate (`isnan(x)`) (`Bool`).
    IsNan = 54 => Bool : ["isnan"],
    /// Infinity predicate (`isinfinite(x)`) (`Bool`).
    IsInfinite = 55 => Bool : ["isinfinite", "isinf"],
    /// Error function (`erf(x)`) (`Float64`).
    Erf = 56 => Float64 : ["erf"],
    /// Complementary error function (`erfc(x)`) (`Float64`).
    Erfc = 57 => Float64 : ["erfc"],
    /// Log-gamma function (`lgamma(x)`) (`Float64`).
    Lgamma = 58 => Float64 : ["lgamma"],
    /// Bessel function of the first kind order 0 (`j0(x)`) (`Float64`).
    J0 = 59 => Float64 : ["j0"],
    /// Bessel function of the first kind order 1 (`j1(x)`) (`Float64`).
    J1 = 60 => Float64 : ["j1"],
    /// Bessel function of the first kind order `n` (`jn(n, x)`) (`Float64`).
    Jn = 61 => Float64 : ["jn"],
    /// Bessel function of the second kind order 0 (`y0(x)`) (`Float64`).
    Y0 = 62 => Float64 : ["y0"],
    /// Bessel function of the second kind order 1 (`y1(x)`) (`Float64`).
    Y1 = 63 => Float64 : ["y1"],
    /// Bessel function of the second kind order `n` (`yn(n, x)`) (`Float64`).
    Yn = 64 => Float64 : ["yn"],
    /// Parse ISO-8601 `YYYY-MM-DD` into [`LogicalType::Date32`].
    ParseDate = 65 => Date32 : ["parse_date", "date"],
    /// Parse ISO-8601 timestamp into UTC microsecond [`LogicalType::Timestamp64`].
    ParseTimestamp = 66 => TsUs : ["parse_timestamp", "timestamp"],
    /// Format a `Date32` or `Timestamp64` using glibc-consistent `strftime` specifiers (`Utf8`).
    Strftime = 67 => Utf8 : ["strftime"],
    /// Parse a string into UTC microsecond `Timestamp64` using `strptime` specifiers.
    Strptime = 68 => TsUs : ["strptime"],
    /// Extract a date/time field (`extract(part, ts)`) (`Int64` or `Float64` for `epoch`).
    Extract = 69 => None : ["extract", "date_part"],
    /// Truncate a `Date32` or `Timestamp64` to unit (`date_trunc(part, ts)`).
    DateTrunc = 70 => None : ["date_trunc"],
    /// Add an interval or `(unit, count)` to a `Date32`/`Timestamp64` (`date_add`).
    DateAdd = 71 => None : ["date_add"],
    /// Signed difference in `unit` between two dates/timestamps (`date_diff(unit, start, end)`) (`Int64`).
    DateDiff = 72 => Int64 : ["date_diff", "datediff"],
    /// Convert Unix epoch seconds (`f64`/`i64`) to UTC microsecond `Timestamp64`.
    ToTimestamp = 73 => TsUs : ["to_timestamp"],
    /// Construct a `Date32` from `(year, month, day)`.
    MakeDate = 74 => Date32 : ["make_date"],
    /// Construct a UTC microsecond `Timestamp64` from `(year, month, day, hour, minute, second)`.
    MakeTimestamp = 75 => TsUs : ["make_timestamp"],
    /// Add a [`FrameInterval`] to a date or timestamp.
    IntervalAdd = 76 => None : [],
    /// Subtract a [`FrameInterval`] from a date or timestamp.
    IntervalSub = 77 => None : [],
    /// Hex-encode bytes/UTF-8 to lowercase hex (`Utf8`).
    ToHex = 78 => Utf8 : ["to_hex", "hex"],
    /// Decode hex string to bytes (`Binary`).
    FromHex = 79 => Binary : ["from_hex", "unhex"],
    /// Standard Base64 encode (`Utf8`).
    Base64Encode = 80 => Utf8 : ["base64_encode", "base64", "to_base64"],
    /// Standard Base64 decode (`Binary`).
    Base64Decode = 81 => Binary : ["base64_decode", "from_base64"],
    /// URL-safe Base64 encode (`Utf8`).
    Base64UrlEncode = 82 => Utf8 : ["base64url_encode"],
    /// URL-safe Base64 decode (`Binary`).
    Base64UrlDecode = 83 => Binary : ["base64url_decode"],
    /// RFC 3986 percent-encoding (`Utf8`).
    UrlEncode = 84 => Utf8 : ["url_encode"],
    /// RFC 3986 percent-decoding (`Utf8`).
    UrlDecode = 85 => Utf8 : ["url_decode"],
    /// HTML entity escaping (`&`, `<`, `>`, `"`, `'`) (`Utf8`).
    HtmlEscape = 86 => Utf8 : ["html_escape"],
    /// SHA-256 lowercase hex digest (`Utf8`).
    Sha256 = 87 => Utf8 : ["sha256"],
    /// MD5 lowercase hex digest (`Utf8`).
    Md5 = 88 => Utf8 : ["md5"],
    /// FNV-1a 64-bit hash (`UInt64`).
    Fnv1a64 = 89 => UInt64 : ["fnv1a64"],
    /// Return `NULL` when `a == b`, otherwise `a` (`nullif(a, b)`).
    NullIf = 90 => None : ["nullif"],
    /// Return `b` when `a` is null/absent, otherwise `a` (`ifnull(a, b)`).
    IfNull = 91 => None : ["ifnull", "nvl"],
    /// SQL/engine runtime type name string (`typeof(x)`) (`Utf8`).
    TypeOf = 92 => Utf8 : ["typeof"],
    /// Greatest non-null value across arguments (`greatest(a, b, ...)`).
    Greatest = 93 => None : ["greatest"],
    /// Least non-null value across arguments (`least(a, b, ...)`).
    Least = 94 => None : ["least"],
    /// Strict null-propagating string concatenation (`a || b || ...`) (`Utf8`).
    ConcatStrict = 95 => Utf8 : [],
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
    /// Regular-expression test (`haystack =~ spec`), returning `Bool`.
    ///
    /// The right-hand operand is a UTF-8 string encoded via [`Self::encode_regex_spec`] (a
    /// 1-byte ASCII flag header `'0'..='7'` followed directly by the translated regex pattern).
    RegexMatch,
}

impl BinaryOp {
    /// Case-insensitive regex flag bit (`(?i)` / jq `"i"`).
    pub const REGEX_FLAG_CI: u8 = 1;
    /// Dot-matches-newline regex flag bit (`(?s)` / jq `"m"` or `"p"`).
    pub const REGEX_FLAG_DOT_ALL: u8 = 2;
    /// Unicode regex flag bit (`(?u)` / jq default).
    pub const REGEX_FLAG_UNICODE: u8 = 4;

    /// Encodes a regex flag mask (`0..=7`) and translated pattern into a UTF-8 literal for
    /// [`Self::RegexMatch`].
    #[must_use]
    pub fn encode_regex_spec(flags: u8, pattern: &str) -> String {
        let mut out = String::with_capacity(1 + pattern.len());
        out.push((b'0' + (flags & 0x07)) as char);
        out.push_str(pattern);
        out
    }

    /// Decodes a [`Self::RegexMatch`] right-hand literal produced by [`Self::encode_regex_spec`]
    /// into `(flags, pattern)`.
    #[inline]
    #[must_use]
    pub fn decode_regex_spec(spec: &str) -> Option<(u8, &str)> {
        let &first = spec.as_bytes().first()?;
        (b'0'..=b'7')
            .contains(&first)
            .then(|| (first - b'0', &spec[1..]))
    }

    /// Parses jq regex modifier characters (`g`, `n`, `i`, `m`, `p`, `x`, `s`, `l`) into
    /// `(global, ignore_empty, case_insensitive, dot_all, extended)`.
    ///
    /// Returns `None` if `flags` contains any invalid modifier character.
    #[must_use]
    pub fn parse_jq_regex_flags(flags: &str) -> Option<(bool, bool, bool, bool, bool)> {
        let (mut global, mut ignore_empty, mut ci, mut dot_all, mut extended) =
            (false, false, false, false, false);
        for ch in flags.chars() {
            match ch {
                'g' => global = true,
                'n' => ignore_empty = true,
                'i' => ci = true,
                'm' | 'p' => dot_all = true,
                'x' => extended = true,
                's' | 'l' => {}
                _ => return None,
            }
        }
        Some((global, ignore_empty, ci, dot_all, extended))
    }

    /// Translates Oniguruma-specific escapes (`\R`, `\h`, `\H`, `\p{...}`, `\P{...}`, and `x`
    /// extended mode) to `regex-automata` syntax, borrowing `pat` with zero heap allocation when
    /// no translation is required.
    #[must_use]
    pub fn translate_onig_pattern<'a>(pat: &'a str, extended: bool) -> Cow<'a, str> {
        if !extended && !needs_onig_translation(pat) {
            return Cow::Borrowed(pat);
        }
        Cow::Owned(translate_onig_pattern_owned(pat, extended))
    }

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

fn needs_onig_translation(pat: &str) -> bool {
    if pat.contains("{,") {
        return true;
    }
    let b = pat.as_bytes();
    let mut i = 0;
    while let Some(rel) = memchr::memchr(b'\\', &b[i..]) {
        let p = i + rel;
        match b.get(p + 1) {
            Some(b'R' | b'h' | b'H' | b'p' | b'P') => return true,
            Some(_) => i = p + 2,
            None => break,
        }
    }
    false
}

fn translate_onig_pattern_owned(pat: &str, extended: bool) -> String {
    let mut out = String::with_capacity(pat.len() + 8);
    if extended {
        out.push_str("(?x)");
    }
    let b = pat.as_bytes();
    let (mut i, mut depth, mut first) = (0usize, 0usize, false);
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            first = false;
            match b[i + 1] {
                b'R' => {
                    out.push_str(if depth > 0 {
                        "R"
                    } else {
                        "(?:\\r\\n|[\\n\\x0B\\x0C\\r\\u{0085}\\u{2028}\\u{2029}])"
                    });
                    i += 2;
                    continue;
                }
                b'h' => {
                    out.push_str(if depth > 0 {
                        "0-9A-Fa-f"
                    } else {
                        "[0-9A-Fa-f]"
                    });
                    i += 2;
                    continue;
                }
                b'H' => {
                    out.push_str(if depth > 0 { "H" } else { "[^0-9A-Fa-f]" });
                    i += 2;
                    continue;
                }
                b'p' | b'P' if pat[i + 2..].starts_with('{') && pat[i + 3..].contains('}') => {
                    let rel = pat[i + 3..].find('}').unwrap();
                    let (neg, raw) = (b[i + 1] == b'P', &pat[i + 3..i + 3 + rel]);
                    let (en, prop) = raw.strip_prefix('^').map_or((neg, raw), |p| (!neg, p));
                    match (en, prop) {
                        (false, "Word") => out.push_str("\\w"),
                        (true, "Word") => out.push_str("\\W"),
                        (false, "In_Basic_Latin") => out.push_str("[\\x00-\\x7F]"),
                        (true, "In_Basic_Latin") => out.push_str("[^\\x00-\\x7F]"),
                        (false, "ASCII_Hex_Digit") => out.push_str("[0-9A-Fa-f]"),
                        (true, "ASCII_Hex_Digit") => out.push_str("[^0-9A-Fa-f]"),
                        _ => {
                            let _ = write!(out, "\\{}{{{prop}}}", if en { 'P' } else { 'p' });
                        }
                    }
                    i += 4 + rel;
                    continue;
                }
                _ => {
                    out.push('\\');
                    let ch = pat[i + 1..].chars().next().unwrap();
                    out.push(ch);
                    i += 1 + ch.len_utf8();
                    continue;
                }
            }
        }
        if depth > 0 {
            if b[i] == b'['
                && b.get(i + 1) == Some(&b':')
                && let Some(end) = pat[i + 2..].find(":]")
            {
                out.push_str(&pat[i..i + 4 + end]);
                (i, first) = (i + 4 + end, false);
                continue;
            }
            if b[i] == b'[' {
                (depth, first) = (depth + 1, true);
            } else if b[i] == b']' && !first {
                depth -= 1;
            } else if !(first && b[i] == b'^') {
                first = false;
            }
        } else if b[i] == b'[' {
            (depth, first) = (1, true);
        } else if b[i] == b'{' && b.get(i + 1) == Some(&b',') {
            out.push_str("\\{");
            i += 1;
            continue;
        }
        let ch = pat[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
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
    fn push_pool<T>(vec: &mut Vec<T>, item: T, name: &'static str) -> u32 {
        let idx = u32::try_from(vec.len()).expect(name);
        vec.push(item);
        idx
    }

    fn extend_pool<T: Copy>(vec: &mut Vec<T>, items: &[T], name: &'static str) -> (u32, u32) {
        let start = u32::try_from(vec.len()).expect(name);
        vec.extend_from_slice(items);
        (start, items.len() as u32)
    }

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
    crate::model::ref_getters! {
        /// Returns the number of expression nodes in this arena.
        fn len -> usize = |s| s.nodes.len();
        /// Returns `true` if this arena contains zero expression nodes.
        fn is_empty -> bool = |s| s.nodes.is_empty();
        /// Returns all expression nodes stored in this arena.
        fn nodes -> &[ExprNode] = |s| &s.nodes;
    }
    /// Replaces the [`ExprNode`] stored at `id` in place.
    pub fn set_node(&mut self, id: ExprId, node: ExprNode) {
        if let Some(slot) = self.nodes.get_mut(id.0 as usize) {
            *slot = node;
        }
    }
    /// Interns `name`, returning an existing [`SymId`] or inserting a new one.
    pub fn intern_sym(&mut self, name: &str) -> SymId {
        SymId(self.syms.iter().position(|s| s == name).map_or_else(
            || Self::push_pool(&mut self.syms, String::from(name), "syms"),
            |p| p as u32,
        ))
    }
    /// Resolves an interned [`SymId`] back to its string slice.
    #[must_use]
    pub fn sym(&self, id: SymId) -> Option<&str> {
        self.syms.get(id.0 as usize).map(String::as_str)
    }
    /// Appends a raw [`ExprNode`] to the arena and returns its [`ExprId`].
    pub fn add_expr(&mut self, node: ExprNode) -> ExprId {
        ExprId(Self::push_pool(&mut self.nodes, node, "ExprArena nodes"))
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
        let idx = Self::push_pool(&mut self.lits, value, "ExprArena literals");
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
        let (s, n) = Self::extend_pool(&mut self.arg_pool, items, "ExprArena arg_pool");
        self.add_expr(ExprNode::InList(arg, s, n))
    }
    /// Inserts an explicit cast node.
    pub fn cast(&mut self, arg: ExprId, to: LogicalType) -> ExprId {
        let ti = Self::push_pool(&mut self.types, to, "ExprArena types");
        self.add_expr(ExprNode::Cast(arg, ti))
    }
    /// Inserts a `TRY_CAST(arg AS to)` node (`TryCatch(Cast(arg, to), Lit(Null))`).
    pub fn try_cast(&mut self, arg: ExprId, to: LogicalType) -> ExprId {
        let (c, null) = (self.cast(arg, to), self.lit_expr(ScalarValue::Null));
        self.add_expr(ExprNode::TryCatch(c, null))
    }
    /// Inserts a scoped `TryCatch(body, fallback)` node.
    pub fn try_catch(&mut self, body: ExprId, fallback: ExprId) -> ExprId {
        self.add_expr(ExprNode::TryCatch(body, fallback))
    }
    /// Inserts a built-in function call node.
    pub fn call(&mut self, builtin: BuiltinId, args: &[ExprId]) -> ExprId {
        let (s, n) = Self::extend_pool(&mut self.arg_pool, args, "ExprArena arg_pool");
        self.add_expr(ExprNode::Call(builtin, s, n))
    }
    /// Inserts a [`ExprNode::PathGet`] field traversal node from interned [`SymId`]s.
    pub fn path_get(&mut self, base: ExprId, path: &[SymId]) -> ExprId {
        let (s, n) = Self::extend_pool(&mut self.sym_pool, path, "ExprArena sym_pool");
        self.add_expr(ExprNode::PathGet(base, s, n))
    }
    /// Inserts a searched `CASE WHEN ... THEN ... ELSE ... END` node.
    pub fn case_expr(
        &mut self,
        when_then: &[(ExprId, ExprId)],
        else_expr: Option<ExprId>,
    ) -> ExprId {
        let start = u32::try_from(self.arg_pool.len()).expect("ExprArena arg_pool");
        for &(c, v) in when_then {
            self.arg_pool.extend_from_slice(&[c, v]);
        }
        self.add_expr(ExprNode::Case(start, when_then.len() as u32, else_expr))
    }
    /// Inserts an `IS [NOT] DISTINCT FROM` comparison node.
    pub fn is_distinct_from(&mut self, lhs: ExprId, rhs: ExprId, negated: bool) -> ExprId {
        self.add_expr(ExprNode::IsDistinctFrom(lhs, rhs, negated))
    }
    /// Inserts a [`FrameInterval`] literal node.
    pub fn interval_expr(&mut self, interval: FrameInterval) -> ExprId {
        let idx = Self::push_pool(&mut self.intervals, interval, "ExprArena intervals");
        self.add_expr(ExprNode::Interval(idx))
    }
    /// Inserts a `$param` parameter reference node.
    pub fn param_expr(&mut self, name: &str) -> ExprId {
        let idx = self.params.iter().position(|p| p == name).map_or_else(
            || Self::push_pool(&mut self.params, String::from(name), "params"),
            |p| p as u32,
        );
        self.add_expr(ExprNode::Param(idx))
    }
    /// Inserts a correlated outer-scope column reference node.
    pub fn outer_col(&mut self, depth: u32, col: ColId) -> ExprId {
        self.add_expr(ExprNode::OuterCol(depth, col))
    }
    /// Inserts a logical subquery expression node.
    pub fn subquery_expr(&mut self, sub: SubqueryExpr) -> ExprId {
        let idx = Self::push_pool(&mut self.subqueries, sub, "ExprArena subqueries");
        self.add_expr(ExprNode::Subquery(idx))
    }
    /// Invokes `f` on every direct child [`ExprId`] of `id`.
    pub fn for_each_child(&self, id: ExprId, mut f: impl FnMut(ExprId)) {
        let Some(node) = self.node(id) else { return };
        match node {
            ExprNode::Binary(_, l, r)
            | ExprNode::TryCatch(l, r)
            | ExprNode::IsDistinctFrom(l, r, _) => {
                f(l);
                f(r);
            }
            ExprNode::Unary(_, a) | ExprNode::Cast(a, _) | ExprNode::PathGet(a, _, _) => f(a),
            ExprNode::Between(a, l, h, _, _) => {
                f(a);
                f(l);
                f(h);
            }
            ExprNode::InList(a, s, n) => {
                f(a);
                for &x in self.args(s, n) {
                    f(x);
                }
            }
            ExprNode::Call(_, s, n) => {
                for &x in self.args(s, n) {
                    f(x);
                }
            }
            ExprNode::Case(s, n, el) => {
                for &x in self.args(s, n * 2) {
                    f(x);
                }
                if let Some(e) = el {
                    f(e);
                }
            }
            ExprNode::Subquery(idx) => {
                if let Some(SubqueryExpr {
                    kind: SubqueryKind::In { expr, .. } | SubqueryKind::Quantified { expr, .. },
                    ..
                }) = self.subquery(idx)
                {
                    f(*expr);
                }
            }
            _ => {}
        }
    }

    /// Visits every [`ExprId`] in the subtree rooted at `root` in preorder.
    pub fn visit_expr(&self, root: ExprId, f: &mut impl FnMut(ExprId, ExprNode)) {
        let Some(node) = self.node(root) else { return };
        f(root, node);
        self.for_each_child(root, |c| self.visit_expr(c, f));
    }

    /// Rewrites every [`ExprNode::Col`] inside `id` using `f`.
    pub fn remap_cols(&mut self, id: ExprId, mut f: impl FnMut(usize) -> usize) -> ExprId {
        self.rewrite_expr(id, &mut |a, _, n| match n {
            ExprNode::Col(ColId(c)) => {
                let nc = f(c as usize) as u32;
                (nc != c).then(|| a.col(ColId(nc)))
            }
            _ => None,
        })
    }

    /// Splits top-level `AND` conjuncts of `id` into `out`.
    pub fn split_and(&self, id: ExprId, out: &mut Vec<ExprId>) {
        if let Some(ExprNode::Binary(BinaryOp::And, l, r)) = self.node(id) {
            self.split_and(l, out);
            self.split_and(r, out);
        } else {
            out.push(id);
        }
    }

    /// Splits top-level `AND` conjuncts of `root` into pushable [`ScanPredicate`]s and an optional
    /// residual [`ExprId`].
    pub fn extract_scan_predicates_arena(
        &mut self,
        root: ExprId,
        schema: Option<&[LogicalType]>,
        dialect: EvalDialect,
    ) -> (Vec<ScanPredicate>, Option<ExprId>) {
        let mut conjuncts = Vec::new();
        self.split_and(root, &mut conjuncts);
        let (mut pushed, mut residual) = (Vec::new(), None);
        for cid in conjuncts {
            let pred = try_lower_arena_conjunct(self, cid).and_then(|p| match schema {
                Some(cols) => validate_pred_for_col(p, |c| cols.get(c), dialect),
                None => predicate_safe_for_dialect(&p.op, dialect).then_some(p),
            });
            if let Some(p) = pred {
                pushed.push(p);
            } else {
                residual = Some(match residual {
                    None => cid,
                    Some(prev) => self.binary(BinaryOp::And, prev, cid),
                });
            }
        }
        (pushed, residual)
    }

    fn lift_expr(&self, id: ExprId) -> Option<Expr> {
        Some(match self.node(id)? {
            ExprNode::Col(c) => Expr::col(c.0 as usize),
            ExprNode::Lit(i) => Expr::lit(self.lit(i)?.clone()),
            ExprNode::Binary(op, l, r) => Expr::binary(op, self.lift_expr(l)?, self.lift_expr(r)?),
            ExprNode::Unary(op, a) => Expr::unary(op, self.lift_expr(a)?),
            ExprNode::Between(a, l, h, li, hi) => Expr::between(
                self.lift_expr(a)?,
                self.lift_expr(l)?,
                self.lift_expr(h)?,
                li,
                hi,
            ),
            ExprNode::InList(a, s, n) => Expr::in_list(
                self.lift_expr(a)?,
                self.args(s, n)
                    .iter()
                    .map(|&x| self.lift_expr(x))
                    .collect::<Option<_>>()?,
            ),
            ExprNode::Cast(a, ti) => Expr::cast(self.lift_expr(a)?, self.logical_type(ti)?.clone()),
            ExprNode::TryCatch(b, f) => Expr::try_catch(self.lift_expr(b)?, self.lift_expr(f)?),
            _ => return None,
        })
    }

    fn rewrite_slice(
        &mut self,
        s: u32,
        n: u32,
        f: &mut impl FnMut(&mut Self, ExprId, ExprNode) -> Option<ExprId>,
    ) -> (bool, Vec<ExprId>) {
        let orig = self.args(s, n).to_vec();
        let mut ch = false;
        let next = orig
            .into_iter()
            .map(|x| {
                let nx = self.rewrite_expr(x, f);
                ch |= nx != x;
                nx
            })
            .collect();
        (ch, next)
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
        macro_rules! rew1 {
            ($a:expr, |$na:ident| $build:expr) => {{
                let $na = self.rewrite_expr($a, f);
                if $na == $a { id } else { $build }
            }};
        }
        macro_rules! rew2 {
            ($l:expr, $r:expr, |$nl:ident, $nr:ident| $build:expr) => {{
                let ($nl, $nr) = (self.rewrite_expr($l, f), self.rewrite_expr($r, f));
                if ($nl, $nr) == ($l, $r) { id } else { $build }
            }};
        }
        match node {
            ExprNode::Binary(op, l, r) => rew2!(l, r, |nl, nr| self.binary(op, nl, nr)),
            ExprNode::Unary(op, a) => rew1!(a, |na| self.unary(op, na)),
            ExprNode::Between(a, l, h, li, hi) => {
                let (na, nl, nh) = (
                    self.rewrite_expr(a, f),
                    self.rewrite_expr(l, f),
                    self.rewrite_expr(h, f),
                );
                if (na, nl, nh) == (a, l, h) {
                    id
                } else {
                    self.between(na, nl, nh, li, hi)
                }
            }
            ExprNode::InList(a, s, n) => {
                let (na, (ch, next)) = (self.rewrite_expr(a, f), self.rewrite_slice(s, n, f));
                if ch || na != a {
                    self.in_list(na, &next)
                } else {
                    id
                }
            }
            ExprNode::Cast(a, ti) => rew1!(a, |na| self.add_expr(ExprNode::Cast(na, ti))),
            ExprNode::TryCatch(b, fb) => rew2!(b, fb, |nb, nf| self.try_catch(nb, nf)),
            ExprNode::Call(bi, s, n) => {
                let (ch, next) = self.rewrite_slice(s, n, f);
                if ch { self.call(bi, &next) } else { id }
            }
            ExprNode::PathGet(b, s, n) => rew1!(b, |nb| self.add_expr(ExprNode::PathGet(nb, s, n))),
            ExprNode::Case(s, n, el) => {
                let (mut ch, next) = self.rewrite_slice(s, n * 2, f);
                let nel = el.map(|e| {
                    let ne = self.rewrite_expr(e, f);
                    ch |= ne != e;
                    ne
                });
                if ch {
                    let pairs: Vec<_> = next.chunks_exact(2).map(|c| (c[0], c[1])).collect();
                    self.case_expr(&pairs, nel)
                } else {
                    id
                }
            }
            ExprNode::IsDistinctFrom(l, r, neg) => {
                rew2!(l, r, |nl, nr| self.is_distinct_from(nl, nr, neg))
            }
            ExprNode::Subquery(idx) => {
                let Some(sub) = self.subquery(idx).cloned() else {
                    return id;
                };
                let next_kind = match sub.kind {
                    SubqueryKind::In { expr, negated } => {
                        let ne = self.rewrite_expr(expr, f);
                        (ne != expr).then_some(SubqueryKind::In { expr: ne, negated })
                    }
                    SubqueryKind::Quantified { op, expr, all } => {
                        let ne = self.rewrite_expr(expr, f);
                        (ne != expr).then_some(SubqueryKind::Quantified { op, expr: ne, all })
                    }
                    _ => None,
                };
                next_kind.map_or(id, |kind| self.subquery_expr(SubqueryExpr { kind, ..sub }))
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
        macro_rules! imp {
            ($x:expr) => {
                self.import_subtree(src, $x, map_col)
            };
        }
        let imp_args = |this: &mut Self, s: u32, n: u32, map_col: &mut _| -> Vec<ExprId> {
            src.args(s, n)
                .iter()
                .map(|&id| this.import_subtree(src, id, map_col))
                .collect()
        };
        match node {
            ExprNode::Col(c) => self.col(map_col(c)),
            ExprNode::Lit(i) => self.lit_expr(src.lit(i).cloned().unwrap_or(ScalarValue::Null)),
            ExprNode::Binary(op, l, r) => {
                let (nl, nr) = (imp!(l), imp!(r));
                self.binary(op, nl, nr)
            }
            ExprNode::Unary(op, a) => {
                let na = imp!(a);
                self.unary(op, na)
            }
            ExprNode::Between(a, l, h, li, hi) => {
                let (na, nl, nh) = (imp!(a), imp!(l), imp!(h));
                self.between(na, nl, nh, li, hi)
            }
            ExprNode::InList(a, s, n) => {
                let (na, items) = (imp!(a), imp_args(self, s, n, map_col));
                self.in_list(na, &items)
            }
            ExprNode::Cast(a, ti) => {
                let na = imp!(a);
                self.cast(
                    na,
                    src.logical_type(ti).cloned().unwrap_or(LogicalType::Null),
                )
            }
            ExprNode::TryCatch(b, f) => {
                let (nb, nf) = (imp!(b), imp!(f));
                self.try_catch(nb, nf)
            }
            ExprNode::Call(bi, s, n) => {
                let args = imp_args(self, s, n, map_col);
                self.call(bi, &args)
            }
            ExprNode::PathGet(b, s, n) => {
                let nb = imp!(b);
                let syms: Vec<SymId> = src
                    .path(s, n)
                    .iter()
                    .map(|&sym| self.intern_sym(src.sym(sym).unwrap_or("")))
                    .collect();
                self.path_get(nb, &syms)
            }
            ExprNode::Case(s, n, el) => {
                let flat = imp_args(self, s, n * 2, map_col);
                let pairs: Vec<_> = flat.chunks_exact(2).map(|c| (c[0], c[1])).collect();
                let nel = el.map(|e| imp!(e));
                self.case_expr(&pairs, nel)
            }
            ExprNode::IsDistinctFrom(l, r, neg) => {
                let (nl, nr) = (imp!(l), imp!(r));
                self.is_distinct_from(nl, nr, neg)
            }
            ExprNode::Interval(i) => self.interval_expr(src.interval(i).unwrap_or_default()),
            ExprNode::Param(i) => self.param_expr(src.param_name(i).unwrap_or("")),
            ExprNode::OuterCol(d, c) => self.outer_col(d, c),
            ExprNode::Subquery(i) => match src.subquery(i).cloned() {
                Some(sub) => {
                    let kind = match sub.kind {
                        SubqueryKind::In { expr, negated } => SubqueryKind::In {
                            expr: imp!(expr),
                            negated,
                        },
                        SubqueryKind::Quantified { op, expr, all } => SubqueryKind::Quantified {
                            op,
                            expr: imp!(expr),
                            all,
                        },
                        other => other,
                    };
                    self.subquery_expr(SubqueryExpr { kind, ..sub })
                }
                None => self.lit_expr(ScalarValue::Null),
            },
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
                self.between(a, l, h, *lo_inclusive, *hi_inclusive)
            }
            Expr::InList { arg, list } => {
                let a = self.lower_expr(arg);
                let ids: Vec<ExprId> = list.iter().map(|i| self.lower_expr(i)).collect();
                self.in_list(a, &ids)
            }
            Expr::Cast { arg, to } => {
                let a = self.lower_expr(arg);
                self.cast(a, to.clone())
            }
            Expr::TryCatch { body, fallback } => {
                let (b, f) = (self.lower_expr(body), self.lower_expr(fallback));
                self.try_catch(b, f)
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

macro_rules! expr_builders {
    ($( $(#[$m:meta])* fn $name:ident($($arg:ident: $ty:ty),+) -> $body:expr; )*) => {
        $(
            $(#[$m])*
            #[inline]
            #[must_use]
            pub fn $name($($arg: $ty),+) -> Self {
                $body
            }
        )*
    };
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
    expr_builders! {
        /// Creates a binary expression.
        fn binary(op: BinaryOp, lhs: Expr, rhs: Expr) -> Self::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) };
        /// Creates a unary expression.
        fn unary(op: UnaryOp, arg: Expr) -> Self::Unary { op, arg: Box::new(arg) };
        /// Creates a range `BETWEEN` expression.
        fn between(arg: Expr, lo: Expr, hi: Expr, lo_inclusive: bool, hi_inclusive: bool) -> Self::Between {
            arg: Box::new(arg), lo: Box::new(lo), hi: Box::new(hi), lo_inclusive, hi_inclusive
        };
        /// Creates a membership `IN` list expression.
        fn in_list(arg: Expr, list: Vec<Expr>) -> Self::InList { arg: Box::new(arg), list };
        /// Creates a type cast expression.
        fn cast(arg: Expr, to: LogicalType) -> Self::Cast { arg: Box::new(arg), to };
        /// Creates a scoped `try body catch fallback` expression.
        fn try_catch(body: Expr, fallback: Expr) -> Self::TryCatch { body: Box::new(body), fallback: Box::new(fallback) };
    }
}

/// Attempts to lower a single non-`And` arena conjunct into a [`ScanPredicate`].
fn try_lower_arena_conjunct(arena: &ExprArena, id: ExprId) -> Option<ScanPredicate> {
    let pred = |col: ColId, op| {
        Some(ScanPredicate {
            col: col.0 as usize,
            op,
        })
    };
    match arena.node(id)? {
        ExprNode::Binary(op, lhs, rhs) => match (arena.node(lhs)?, arena.node(rhs)?) {
            (ExprNode::Col(col), ExprNode::Lit(li)) => pred(
                col,
                PredicateOp::Cmp(op.to_cmp_op()?, arena.lit(li)?.clone()),
            ),
            (ExprNode::Lit(li), ExprNode::Col(col)) => pred(
                col,
                PredicateOp::Cmp(op.flip_cmp()?, arena.lit(li)?.clone()),
            ),
            _ => None,
        },
        ExprNode::Between(arg, lo, hi, lo_inclusive, hi_inclusive) => {
            let (ExprNode::Col(col), ExprNode::Lit(li), ExprNode::Lit(hi_i)) =
                (arena.node(arg)?, arena.node(lo)?, arena.node(hi)?)
            else {
                return None;
            };
            pred(
                col,
                PredicateOp::Between {
                    lo: arena.lit(li)?.clone(),
                    hi: arena.lit(hi_i)?.clone(),
                    lo_inclusive,
                    hi_inclusive,
                },
            )
        }
        ExprNode::InList(arg, s, n) => {
            let ExprNode::Col(col) = arena.node(arg)? else {
                return None;
            };
            let vals = arena
                .args(s, n)
                .iter()
                .map(|&item_id| match arena.node(item_id)? {
                    ExprNode::Lit(li) => arena.lit(li).cloned(),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            pred(col, PredicateOp::InList(vals))
        }
        ExprNode::Unary(op, arg) => {
            let ExprNode::Col(col) = arena.node(arg)? else {
                return None;
            };
            match op {
                UnaryOp::IsNull => pred(col, PredicateOp::IsNull),
                UnaryOp::IsNotNull => pred(col, PredicateOp::IsNotNull),
                UnaryOp::Neg | UnaryOp::Not | UnaryOp::IsPresent => None,
            }
        }
        _ => None,
    }
}

/// Returns `true` if `scalar` can be handled natively by SQL 3VL [`ScanPredicate`] evaluation
/// against a column of `logical_type` without cross-family coercion.
fn predicate_scalar_compatible(logical_type: &LogicalType, scalar: &ScalarValue) -> bool {
    if scalar.is_absent() {
        return false;
    }
    if scalar.is_null() {
        return true;
    }
    match logical_type.unwrap_dict() {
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

/// Splits top-level `AND` conjuncts of `expr` into schema- and dialect-verified [`ScanPredicate`]s
/// suitable for SQL 3VL format scan pushdown, leaving type-mismatched or non-3VL null-matching
/// conjuncts in the residual [`Expr`].
#[must_use]
pub fn extract_scan_predicates_for(
    expr: &Expr,
    schema: &[LogicalType],
    dialect: EvalDialect,
) -> (Vec<ScanPredicate>, Option<Expr>) {
    let mut arena = ExprArena::new();
    let root = arena.lower_expr(expr);
    let (pushed, res) = arena.extract_scan_predicates_arena(root, Some(schema), dialect);
    (pushed, res.and_then(|id| arena.lift_expr(id)))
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
    let mut arena = ExprArena::new();
    let root = arena.lower_expr(expr);
    let (pushed, res) = arena.extract_scan_predicates_arena(root, None, EvalDialect::Sql3vl);
    (pushed, res.and_then(|id| arena.lift_expr(id)))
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
