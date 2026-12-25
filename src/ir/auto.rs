//! Dialect-neutral bytecode IR for cut-bounded `~peg` grammars and shared Grok fragment expansion.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(all(feature = "engine-peg", feature = "lang-peg")),
    allow(dead_code)
)]

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use crate::model::columnar::{LogicalType, TimeUnit};

/// Sentinel `field_idx` for unnamed coercion captures.
pub(crate) const UNNAMED_FIELD: u16 = u16::MAX;
/// Maximum memoized nonterminals supported by the fixed 256 KiB Packrat ring window.
pub(crate) const MAX_MEMO_SLOTS: usize = 8;
/// Default maximum Grok fragment expansion depth.
pub(crate) const DEFAULT_GROK_MAX_DEPTH: usize = 16;
/// Default maximum expanded Grok regex pattern length in bytes.
pub(crate) const DEFAULT_GROK_MAX_OUTPUT_BYTES: usize = 32 * 1024;

/// Typed capture coercion attached to a `~peg` capture or Grok `%{FRAG:name:type}` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum CoerceKind {
    /// Uncoerced raw UTF-8 slice.
    #[default]
    None = 0,
    /// Signed 64-bit decimal integer (`:int`).
    Int = 1,
    /// IEEE-754 64-bit floating-point number (`:float`).
    Float = 2,
    /// Boolean literal (`:bool`).
    Bool = 3,
    /// ISO-8601 date `YYYY-MM-DD` (`:date` -> `Date32`).
    Date = 4,
    /// ISO-8601 / RFC 3339 timestamp (`:timestamp` -> `Timestamp64(Microsecond, 0)`).
    Timestamp = 5,
    /// Explicit null coercion (`:null`).
    Null = 6,
    /// Explicit string coercion (`:str`).
    Str = 7,
}

impl CoerceKind {
    /// Parses a coercion type name from `~peg` or Grok syntax.
    #[must_use]
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "int" | "i64" => Self::Int,
            "float" | "f64" => Self::Float,
            "bool" => Self::Bool,
            "date" => Self::Date,
            "timestamp" | "ts" => Self::Timestamp,
            "null" => Self::Null,
            "str" | "string" => Self::Str,
            _ => return None,
        })
    }
    /// Reconstructs a [`CoerceKind`] from its `u8` wire discriminant.
    #[must_use]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::None,
            1 => Self::Int,
            2 => Self::Float,
            3 => Self::Bool,
            4 => Self::Date,
            5 => Self::Timestamp,
            6 => Self::Null,
            7 => Self::Str,
            _ => return None,
        })
    }
    /// Maps this coercion kind to its columnar [`LogicalType`].
    #[must_use]
    pub const fn logical_type(self) -> LogicalType {
        match self {
            Self::None | Self::Str => LogicalType::Utf8,
            Self::Int => LogicalType::Int64,
            Self::Float => LogicalType::Float64,
            Self::Bool => LogicalType::Bool,
            Self::Date => LogicalType::Date32,
            Self::Timestamp => LogicalType::Timestamp64 {
                unit: TimeUnit::Microsecond,
                tz_id: 0,
            },
            Self::Null => LogicalType::Null,
        }
    }
}

/// 256-bit leading-byte `FIRST` set plus nullability flag for LL(1) cut synthesis and safety checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FirstSet {
    /// Bit `b` is set iff byte `b` (`0..=255`) can begin a match of the expression.
    pub bits: [u64; 4],
    /// `true` iff the expression can match the empty string.
    pub nullable: bool,
}

impl FirstSet {
    /// Empty non-nullable `FIRST` set.
    pub(crate) const EMPTY: Self = Self {
        bits: [0; 4],
        nullable: false,
    };
    /// Empty nullable `FIRST` set (accepts zero bytes).
    pub(crate) const NULLABLE: Self = Self {
        bits: [0; 4],
        nullable: true,
    };
    /// `FIRST` set matching any valid UTF-8 leading byte (`0x00..=0x7F` and `0xC2..=0xF4`).
    pub(crate) const ANY_UTF8: Self = Self {
        bits: [!0, !0, 0, ((1u64 << 53) - 1) << 2],
        nullable: false,
    };
    /// Constructs a singleton `FIRST` set containing only byte `b`.
    #[must_use]
    pub(crate) const fn from_byte(b: u8) -> Self {
        let mut bits = [0u64; 4];
        bits[(b >> 6) as usize] = 1u64 << (b & 63);
        Self {
            bits,
            nullable: false,
        }
    }
    /// Inserts byte `b` into this `FIRST` set.
    pub(crate) fn insert(&mut self, b: u8) {
        self.bits[(b >> 6) as usize] |= 1u64 << (b & 63);
    }
    /// Unions the leading byte bits of `o` into `self`.
    pub(crate) fn union_bits(&mut self, o: Self) {
        for (a, b) in self.bits.iter_mut().zip(o.bits) {
            *a |= b;
        }
    }
    /// Returns `true` iff `self` and `o` share no leading byte.
    #[must_use]
    pub(crate) fn is_disjoint(self, o: Self) -> bool {
        self.bits.iter().zip(o.bits).all(|(a, b)| a & b == 0)
    }
    /// Returns `true` if `self` contains no bytes at all.
    #[must_use]
    pub(crate) fn is_empty_bits(self) -> bool {
        self.bits == [0; 4]
    }
    /// If `self` contains exactly one byte, returns `Some(byte)`.
    #[must_use]
    pub(crate) fn single_byte(self) -> Option<u8> {
        let n: u32 = self.bits.iter().map(|w| w.count_ones()).sum();
        let (i, &w) = self.bits.iter().enumerate().find(|(_, w)| **w != 0)?;
        (n == 1).then_some((i as u32 * 64 + w.trailing_zeros()) as u8)
    }
}

/// Compiled PEG character class supporting fast 128-bit ASCII checks plus Unicode ranges.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CharClass {
    /// 128-bit bitmap for ASCII bytes `0..=127` (before applying `negated`).
    pub ascii: [u64; 2],
    /// Inclusive non-ASCII Unicode scalar ranges (`>= '\u{80}'`, before applying `negated`).
    pub ranges: Vec<(char, char)>,
    /// When `true`, membership is inverted (`[^...]`).
    pub negated: bool,
    /// Original source spelling including `[` and `]` for failure diagnostics.
    pub raw: String,
}

impl CharClass {
    /// Returns `true` if this class matches only ASCII bytes (`0..=127`).
    #[must_use]
    pub(crate) fn is_ascii_only(&self) -> bool {
        !self.negated && self.ranges.is_empty()
    }
    /// Returns `true` if ASCII byte `b` (`< 128`) matches this character class.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn matches_ascii(&self, b: u8) -> bool {
        ((self.ascii[(b >> 6) as usize] & (1u64 << (b & 63))) != 0) != self.negated
    }
    /// Returns `true` if Unicode scalar `c` matches this character class.
    #[must_use]
    pub(crate) fn matches_char(&self, c: char) -> bool {
        if (c as u32) < 128 {
            return self.matches_ascii(c as u8);
        }
        self.ranges.iter().any(|&(lo, hi)| c >= lo && c <= hi) != self.negated
    }
    /// Computes the leading-byte [`FirstSet`] for this character class.
    #[must_use]
    pub(crate) fn first_set(&self) -> FirstSet {
        let mut fs = FirstSet::EMPTY;
        if self.negated {
            (fs.bits[0], fs.bits[1]) = (!self.ascii[0], !self.ascii[1]);
            if !self
                .ranges
                .iter()
                .any(|&(l, h)| l <= '\u{80}' && h >= char::MAX)
            {
                fs.bits[3] = FirstSet::ANY_UTF8.bits[3];
            }
        } else {
            (fs.bits[0], fs.bits[1]) = (self.ascii[0], self.ascii[1]);
            let mut b = [0u8; 4];
            for &(lo, hi) in &self.ranges {
                let s = lo.encode_utf8(&mut b).as_bytes()[0];
                let e = hi.encode_utf8(&mut b).as_bytes()[0];
                (s..=e).for_each(|x| fs.insert(x));
            }
        }
        fs
    }
}

/// Typed capture field descriptor in a [`PegProgram`]'s output schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapField {
    /// Capture field name.
    pub name: String,
    /// Columnar [`LogicalType`] derived from `coerce`.
    pub ty: LogicalType,
    /// Coercion semantics applied to the captured source span.
    pub coerce: CoerceKind,
}

/// Constant value emitted by a `field = literal` constructor inside a `~peg` object rule.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstVal {
    /// `null` constant.
    Null,
    /// Boolean constant.
    Bool(bool),
    /// Signed 64-bit integer constant.
    Int(i64),
    /// IEEE-754 64-bit floating-point constant.
    Float(f64),
    /// String constant.
    Str(String),
}

/// Deferred anchored regex specification stored in a [`PegProgram`] constant pool.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct RegexSpec {
    /// Pattern source string.
    pub pattern: String,
    /// Case-insensitive flag (`i`).
    pub case_insensitive: bool,
    /// Multi-line `^`/`$` flag (`m`).
    pub multiline: bool,
    /// Dot matches newline flag (`s`).
    pub dot_all: bool,
    /// Full Unicode mode (`true`) vs ASCII default (`false`).
    pub unicode: bool,
}

/// Metadata for a single compiled `~peg` nonterminal rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PegRuleInfo {
    /// Rule identifier name.
    pub name: String,
    /// Entry instruction index in [`PegProgram::insts`].
    pub entry_pc: u32,
    /// `true` for lexical rules (`:=`), suppressing automatic `%skip` insertion.
    pub is_lexical: bool,
    /// `true` for silent rules (`%skip` or leading `_`).
    pub is_silent: bool,
    /// Assigned Packrat sliding-window slot (`0..8`) if selectively memoized.
    pub memo_slot: Option<u8>,
    /// `true` if executing this rule (or any callee) may emit capture events.
    pub emits_captures: bool,
    /// Computed `FIRST` byte set and nullability of this rule.
    pub first: FirstSet,
}

/// Compact LPEG-style bytecode instruction for the cut-bounded `~peg` VM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PegInstr {
    /// Peephole single-byte test without consuming: `(byte, alt_pc)`.
    TestChar(u8, u32),
    /// Peephole character-class test without consuming: `(class_id, alt_pc)`.
    TestCharset(u32, u32),
    /// Matches and consumes a single exact byte.
    Char(u8),
    /// Matches and consumes one UTF-8 scalar matching `classes[class_id]`.
    Charset(u32),
    /// Greedy class repetition `(class_id, min_count)`.
    Span(u32, u8),
    /// Fast ASCII-only greedy class span `(class_id, min_count)`.
    SimdSpan(u32, u8),
    /// Matches and consumes exact byte slice `(off, len)` in [`PegProgram::bytes`].
    Literal(u32, u32),
    /// Matches and consumes any single valid UTF-8 codepoint.
    Any,
    /// Matches an anchored forward-DFA regex from [`PegProgram::regexes`]`[idx]`.
    RegexMatch(u32),
    /// Pushes a backtrack choice frame `(alt_pc, suppress)` (`0` normal, `1` `&e`, `2` `!e`).
    Choice(u32, u8),
    /// Pops top choice frame and jumps to target PC.
    Commit(u32),
    /// Updates top choice frame in place (failing if position did not advance) and jumps.
    PartialCommit(u32),
    /// Restores choice state, pops choice frame, and jumps (completes `&e`).
    BackCommit(u32),
    /// Pops top choice frame, restores predicate start position, and fails (completes `!e`).
    FailTwice,
    /// Unconditional backtrack trigger.
    Fail,
    /// Local cut: commits innermost non-predicate choice in current call frame & resets failure pos.
    Cut,
    /// Unconditional jump to target PC.
    Jump(u32),
    /// Calls nonterminal rule `rule_id`.
    Call(u16),
    /// Returns from the current rule call (recording Packrat memo if active).
    Return,
    /// Opens a typed capture slot `(field_idx, coerce)`.
    OpenCap(u16, CoerceKind),
    /// Closes the innermost open capture slot and validates coercion.
    CloseCap,
    /// Opens a structured object container (`{ ... }`).
    OpenObj,
    /// Opens a structured array container (`@[ ... ]`).
    OpenArr,
    /// Closes the innermost open object or array container.
    CloseContainer,
    /// Emits a constant field `(field_idx, const_id)`.
    EmitConst(u16, u32),
    /// Terminates execution with a successful match.
    End,
}

/// Immutable compiled `~peg` bytecode program (safe to share across threads).
#[derive(Debug, Clone, PartialEq)]
pub struct PegProgram {
    /// Bytecode instruction stream.
    pub insts: Vec<PegInstr>,
    /// Interned literal byte pool indexed by [`PegInstr::Literal`].
    pub bytes: Vec<u8>,
    /// Character class pool indexed by `Charset`/`TestCharset`/`Span`/`SimdSpan`.
    pub classes: Vec<CharClass>,
    /// Anchored regex specifications indexed by [`PegInstr::RegexMatch`].
    pub regexes: Vec<RegexSpec>,
    /// Distinct named/typed capture fields in deterministic declaration order.
    pub fields: Vec<CapField>,
    /// Constant values indexed by [`PegInstr::EmitConst`].
    pub consts: Vec<ConstVal>,
    /// Compiled nonterminal rules.
    pub rules: Vec<PegRuleInfo>,
    /// Entry rule index in [`Self::rules`].
    pub entry_rule: u16,
    /// Optional `%skip` rule index in [`Self::rules`].
    pub skip_rule: Option<u16>,
    /// Optional compiled `%skip*` helper PC ending in [`PegInstr::End`].
    pub skip_pc: Option<u32>,
    /// Number of assigned Packrat memoization slots (`0..=8`).
    pub memo_count: u8,
    /// Number of automatically synthesized LL(1) [`PegInstr::Cut`] instructions.
    pub auto_cuts: u32,
}

impl PegProgram {
    /// Looks up a compiled rule index by name.
    #[must_use]
    pub(crate) fn find_rule(&self, name: &str) -> Option<u16> {
        self.rules
            .iter()
            .position(|r| r.name == name)
            .map(|i| i as u16)
    }
    /// Returns the literal byte slice for `Literal(off, len)`.
    #[must_use]
    pub(crate) fn literal_bytes(&self, off: u32, len: u32) -> &[u8] {
        &self.bytes[off as usize..(off + len) as usize]
    }
    /// Returns the columnar output [`LogicalType`] schema derived from [`Self::fields`].
    #[must_use]
    pub fn schema(&self) -> Vec<LogicalType> {
        self.fields.iter().map(|f| f.ty.clone()).collect()
    }
}

/// Error returned while expanding Grok `%{FRAG:name:type}` patterns.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GrokError {
    /// Unterminated `%{...` directive at byte offset.
    Unterminated(usize),
    /// Unknown Grok fragment name at `(offset, name)`.
    UnknownFragment(usize, String),
    /// Unknown Grok type suffix at `(offset, type_name)`.
    UnknownType(usize, String),
    /// Invalid Grok capture group name at `(offset, name)`.
    InvalidCaptureName(usize, String),
    /// Cyclic Grok fragment reference detected.
    Cycle(String),
    /// Grok expansion exceeded maximum recursion depth.
    DepthExceeded,
    /// Expanded Grok pattern exceeded the maximum byte cap.
    OutputLimitExceeded,
}

impl fmt::Display for GrokError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unterminated(o) => write!(f, "unterminated Grok at byte {o}"),
            Self::UnknownFragment(o, n) => write!(f, "unknown Grok fragment '{n}' at byte {o}"),
            Self::UnknownType(o, t) => write!(f, "unknown Grok type '{t}' at byte {o}"),
            Self::InvalidCaptureName(o, n) => {
                write!(f, "invalid Grok capture name '{n}' at byte {o}")
            }
            Self::Cycle(n) => write!(f, "cyclic Grok fragment '{n}'"),
            Self::DepthExceeded => f.write_str("Grok depth exceeded"),
            Self::OutputLimitExceeded => f.write_str("expanded Grok exceeded byte limit"),
        }
    }
}
impl core::error::Error for GrokError {}

/// Capture metadata recorded while expanding a Grok pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrokCapture {
    /// Capture group name.
    pub name: String,
    /// Coercion type (`CoerceKind::Str` when omitted).
    pub coerce: CoerceKind,
}

/// Result of expanding a Grok pattern string into a standard regex pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedGrok {
    /// Spliced regular expression pattern string.
    pub pattern: String,
    /// Ordered list of named/typed captures discovered in `%{FRAG:name[:type]}` directives.
    pub captures: Vec<GrokCapture>,
}

/// Looks up one of the standard built-in Grok fragment definitions by name.
#[must_use]
pub(crate) fn builtin_grok_fragment(name: &str) -> Option<&'static str> {
    Some(match name {
        "INT" => r"(?:[+-]?(?:[0-9]+))",
        "POSINT" => r"\b(?:[1-9][0-9]*)\b",
        "NONNEGINT" => r"\b(?:[0-9]+)\b",
        "BASE10NUM" => r"(?:[+-]?(?:(?:[0-9]+(?:\.[0-9]+)?)|(?:\.[0-9]+)))",
        "NUMBER" => r"(?:%{BASE10NUM})",
        "IPV4" => {
            r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
        }
        "IPV6" => {
            r"(?:(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|(?:[0-9A-Fa-f]{1,4}:){1,7}:|:(?::[0-9A-Fa-f]{1,4}){1,7}|(?:[0-9A-Fa-f]{1,4}:){1,6}:[0-9A-Fa-f]{1,4})"
        }
        "IP" => r"(?:%{IPV6}|%{IPV4})",
        "UUID" => r"[A-Fa-f0-9]{8}-(?:[A-Fa-f0-9]{4}-){3}[A-Fa-f0-9]{12}",
        "YEAR" => r"(?:[0-9]{4})",
        "MONTHNUM" => r"(?:0?[1-9]|1[0-2])",
        "MONTHDAY" => r"(?:(?:0[1-9])|(?:[12][0-9])|(?:3[01])|[1-9])",
        "MONTH" => {
            r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b"
        }
        "DATE" => r"%{YEAR}-%{MONTHNUM}-%{MONTHDAY}",
        "TIME" => {
            r"(?:(?:2[0123]|[01]?[0-9]):(?:[0-5][0-9]):(?:(?:[0-5]?[0-9]|60)(?:[.,][0-9]+)?))"
        }
        "TIMESTAMP_ISO8601" => {
            r"%{YEAR}-%{MONTHNUM}-%{MONTHDAY}[T ]%{TIME}(?:Z|[+-][0-9]{2}:?[0-9]{2})?"
        }
        "HTTPDATE" => r"%{MONTHDAY}/%{MONTH}/%{YEAR}:%{TIME} [+-][0-9]{4}",
        "SYSLOGTIMESTAMP" => r"%{MONTH} +%{MONTHDAY} %{TIME}",
        "WORD" => r"\b\w+\b",
        "NOTSPACE" => r"\S+",
        "SPACE" => r"\s*",
        "DATA" => r".*?",
        "GREEDYDATA" => r".*",
        "LOGLEVEL" => {
            r"(?:ALERT|TRACE|DEBUG|NOTICE|INFO|WARN(?:ING)?|ERR(?:OR)?|CRIT(?:ICAL)?|FATAL|SEVERE|EMERG(?:ENCY)?)"
        }
        "URIPATH" => r"(?:/[A-Za-z0-9$.+!*'(){},~:;=@#%&_\-]*)+",
        "QS" => r"(?:\?[A-Za-z0-9$.+!*'|(){},~@#%&/=:;_?\-\[\]<>]*)",
        "URIPATHPARAM" => r"%{URIPATH}(?:%{QS})?",
        "HOSTNAME" => {
            r"\b(?:[0-9A-Za-z][0-9A-Za-z-]{0,62})(?:\.(?:[0-9A-Za-z][0-9A-Za-z-]{0,62}))*\.?\b"
        }
        "IPORHOST" => r"(?:%{IP}|%{HOSTNAME})",
        "QUOTEDSTRING" => r#"(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"#,
        "USERNAME" => r"[a-zA-Z0-9._-]+",
        "PATH" => r#"(?:/[^ \t\r\n"']*)"#,
        _ => return None,
    })
}

/// Validates an ASCII identifier capture name (`[A-Za-z_][A-Za-z0-9_]*`).
pub(crate) fn is_valid_capture_name(name: &str) -> bool {
    let b = name.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

/// Splits a Grok `FRAG[:name[:type]]` directive body into `(frag, name, type)`.
pub(crate) fn split_grok_body(body: &str) -> Option<(&str, Option<&str>, Option<&str>)> {
    let mut p = body.split(':');
    let frag = p.next().filter(|s| !s.is_empty())?;
    let name = p.next().filter(|s| !s.is_empty());
    let ty = p.next().filter(|s| !s.is_empty());
    p.next().is_none().then_some((frag, name, ty))
}

/// Expands Grok `%{FRAG[:name[:type]]}` directives with cycle detection, depth cap, and byte cap.
pub(crate) fn expand_grok_pattern<'a, F: Fn(&str) -> Option<&'a str>>(
    pattern: &str,
    lookup: &'a F,
    max_depth: usize,
    max_bytes: usize,
) -> Result<ExpandedGrok, GrokError> {
    struct Ctx<'a, F> {
        lk: &'a F,
        md: usize,
        mb: usize,
        stk: Vec<String>,
        out: String,
        caps: Vec<GrokCapture>,
    }
    impl<'a, F: Fn(&str) -> Option<&'a str>> Ctx<'a, F> {
        fn add(&mut self, s: &str) -> Result<(), GrokError> {
            if self.out.len().saturating_add(s.len()) > self.mb {
                return Err(GrokError::OutputLimitExceeded);
            }
            self.out.push_str(s);
            Ok(())
        }
        fn go(&mut self, src: &str, d: usize) -> Result<(), GrokError> {
            if d > self.md {
                return Err(GrokError::DepthExceeded);
            }
            let (b, mut i) = (src.as_bytes(), 0);
            while i < b.len() {
                if b[i] == b'\\' && i + 1 < b.len() {
                    let n = i + 1 + src[i + 1..].chars().next().map_or(0, char::len_utf8);
                    self.add(&src[i..n])?;
                    i = n;
                    continue;
                }
                if !b[i..].starts_with(b"%{") {
                    let n = i + src[i..].chars().next().unwrap().len_utf8();
                    self.add(&src[i..n])?;
                    i = n;
                    continue;
                }
                let rel = src[i + 2..].find('}').ok_or(GrokError::Unterminated(i))?;
                let body = &src[i + 2..i + 2 + rel];
                let (frag, name, ty) = split_grok_body(body)
                    .ok_or_else(|| GrokError::UnknownFragment(i, body.to_string()))?;
                let coerce = match ty {
                    Some(t) => CoerceKind::from_name(t)
                        .ok_or_else(|| GrokError::UnknownType(i, t.to_string()))?,
                    None => CoerceKind::Str,
                };
                let def = (self.lk)(frag)
                    .or_else(|| builtin_grok_fragment(frag))
                    .ok_or_else(|| GrokError::UnknownFragment(i, frag.to_string()))?;
                if self.stk.iter().any(|s| s == frag) {
                    return Err(GrokError::Cycle(frag.to_string()));
                }
                if let Some(n) = name {
                    if !is_valid_capture_name(n) {
                        return Err(GrokError::InvalidCaptureName(i, n.to_string()));
                    }
                    self.add("(?P<")?;
                    self.add(n)?;
                    self.add(">")?;
                    self.caps.push(GrokCapture {
                        name: n.to_string(),
                        coerce,
                    });
                } else {
                    self.add("(?:")?;
                }
                self.stk.push(frag.to_string());
                self.go(def, d + 1)?;
                self.stk.pop();
                self.add(")")?;
                i += 3 + rel;
            }
            Ok(())
        }
    }
    let mut c = Ctx {
        lk: lookup,
        md: max_depth,
        mb: max_bytes,
        stk: Vec::new(),
        out: String::new(),
        caps: Vec::new(),
    };
    c.go(pattern, 0)?;
    Ok(ExpandedGrok {
        pattern: c.out,
        captures: c.caps,
    })
}
