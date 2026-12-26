//! Frozen arena-indexed Schema IR (`SchemaDoc`), `Decimal128`, Tarjan SCC `TierClassifier`,
//! peephole fusion, and cross-dialect regex normalization (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::collections::btree_map::Entry;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::{self, Write as _};

use regex_automata::dfa::dense;
use regex_automata::nfa::thompson::{self, pikevm::PikeVM};
use regex_automata::util::syntax;
use regex_automata::{MatchKind, dfa::StartKind};

use super::{SchemaDialect, SchemaError};

/// Maximum compiled dense DFA memory budget per pattern (256 KiB).
pub const MAX_REGEX_DFA_BYTES: usize = 256 * 1024;
/// Maximum Thompson NFA memory budget per pattern (2 MiB).
pub const MAX_REGEX_NFA_BYTES: usize = 2 * 1024 * 1024;
macro_rules! id_newtype {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
        #[repr(transparent)]
        pub struct $name(pub u32);
        impl $name {
            /// Sentinel representing an absent handle.
            pub const NONE: Self = Self(u32::MAX);
            /// Returns `true` when this handle equals [`Self::NONE`].
            #[must_use]
            pub const fn is_none(self) -> bool { self.0 == u32::MAX }
        }
    };
}
id_newtype!(
    /// 32-bit typed index into [`SchemaDoc::nodes`] (`u32::MAX` is [`Self::NONE`]).
    SchemaNodeId
);
impl SchemaNodeId {
    /// Returns the index as `usize`, or `None` for [`Self::NONE`].
    #[must_use]
    pub fn index(self) -> Option<usize> {
        (!self.is_none()).then_some(self.0 as usize)
    }
}
id_newtype!(
    /// 32-bit interned symbol index into [`SymbolPool`].
    SymbolId
);
id_newtype!(
    /// 32-bit interned XML QName handle indexing `(namespace_uri: SymbolId, local_name: SymbolId)`.
    QNameId
);
/// Static execution tier assigned per node by the Tarjan SCC classifier.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u8)]
pub enum ExecTier {
    /// Tier 1: O(1)-state-per-depth `DemandSink` streaming push validation.
    Tier1Stream = 1,
    /// Tier 2: `TreeTape` branching / XML XSD 1.0 / `VectorBatch` columnar pushdown.
    Tier2TapeVec = 2,
    /// Tier 3: dynamic scope (`$dynamicRef`/`$recursiveRef`) and `unevaluated*` annotation lattice.
    Tier3Dynamic = 3,
}
/// Alias for [`ExecTier`].
pub type ValidationTier = ExecTier;
/// Cross-dialect value type bitmask (`LEX_INT` vs `MATH_INT` cleanly separates Draft-04 from Draft-07+).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(transparent)]
pub struct SchemaType(pub u16);

impl SchemaType {
    /// Empty type mask (uninhabited).
    pub const EMPTY: Self = Self(0);
    /// JSON / SQL `null`.
    pub const NULL: Self = Self(1 << 0);
    /// Boolean (`true` / `false`).
    pub const BOOL: Self = Self(1 << 1);
    /// Draft-04 lexical integer token (no `.` and no negative exponent).
    pub const LEX_INT: Self = Self(1 << 2);
    /// Draft-07+ non-lexical mathematical integer (`1.0`, `1e2`, zero fractional part).
    pub const MATH_INT: Self = Self(1 << 3);
    /// Non-integer fractional real/decimal number.
    pub const NUMBER: Self = Self(1 << 4);
    /// UTF-8 string value.
    pub const STRING: Self = Self(1 << 5);
    /// Ordered array / list value.
    pub const ARRAY: Self = Self(1 << 6);
    /// Key-value object / struct / relational row.
    pub const OBJECT: Self = Self(1 << 7);
    /// XML element node.
    pub const XML_ELEM: Self = Self(1 << 8);
    /// XML attribute node.
    pub const XML_ATTR: Self = Self(1 << 9);
    /// Raw or encoded binary byte sequence (SQL `BYTEA`, XSD `hexBinary`/`base64Binary`, `.sty` binary).
    pub const BINARY: Self = Self(1 << 10);
    /// Semantic integer mask matching both lexical and zero-fraction integers (`Draft-07+`, SQL, `.sty`).
    pub const SEMANTIC_INT: Self = Self(Self::LEX_INT.0 | Self::MATH_INT.0);
    /// Any JSON numeric value (`LEX_INT | MATH_INT | NUMBER`).
    pub const JSON_NUM: Self = Self(Self::LEX_INT.0 | Self::MATH_INT.0 | Self::NUMBER.0);
    /// Any standard JSON value (`NULL..=OBJECT`).
    pub const ANY_JSON: Self = Self(0x00FF);
    /// All known value kinds across JSON, XML, SQL, and binary formats.
    pub const ANY: Self = Self(0x07FF);
    /// Returns `true` when zero type bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
    /// Returns `true` if `self` contains every bit in `other`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
    /// Returns `true` if `self` and `other` share at least one type bit.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
    /// Bitwise union of two type masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    /// Bitwise intersection of two type masks.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
    /// Bitwise difference (`self & !other`).
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}
/// Bitflags stored in [`SchemaNode::flags`].
pub mod node_flags {
    /// Node carries metadata annotations (`title`, `description`, `default`, etc.).
    pub const HAS_META_ANNOT: u32 = 1 << 0;
    /// Draft 2020-12 `contains` marks matched indices as evaluated for `unevaluatedItems`.
    pub const CONTAINS_ANNOTATES: u32 = 1 << 1;
    /// XSD element allows `xsi:nil="true"`.
    pub const NILLABLE: u32 = 1 << 2;
    /// String `format` keyword is enforced as an assertion rather than annotation-only.
    pub const FORMAT_ASSERT: u32 = 1 << 3;
    /// Column or property declared `UNIQUE` in SQL DDL.
    pub const UNIQUE_COLUMN: u32 = 1 << 4;
    /// Column declared `PRIMARY KEY` in SQL DDL.
    pub const PRIMARY_KEY: u32 = 1 << 5;
    /// Node is the root of a schema resource scope (`$id` or document root).
    pub const IS_RESOURCE_ROOT: u32 = 1 << 6;
    /// Node declares a `$dynamicAnchor` or `$recursiveAnchor: true`.
    pub const HAS_DYNAMIC_ANCHOR: u32 = 1 << 7;
    /// Compiler-synthesized single-schema conjunction (allows same-schema `unevaluated*` visibility).
    pub const SYNTH_ALL_OF: u32 = 1 << 8;
}
/// Discriminant tag for a 16-byte [`SchemaNode`].
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum NodeKind {
    /// Top schema (`true` / `{}` / `xs:anyType`).
    True = 0,
    /// Uninhabited bottom schema (`false`).
    False = 1,
    /// Pure [`SchemaType`] mask check.
    TypeGuard = 2,
    /// Exact literal equality (`payload_a` = index into [`SchemaDoc::literals`]).
    Const = 3,
    /// Finite literal set (`payload_a` = index into [`SchemaDoc::literal_sets`]).
    Enum = 4,
    /// Numeric bounds/scale/multipleOf (`payload_a` = index into [`SchemaDoc::num_specs`]).
    Numeric = 5,
    /// String length/regex/format/whitespace (`payload_a` = index into [`SchemaDoc::str_specs`]).
    String = 6,
    /// Binary byte length/encoding (`payload_a` = index into [`SchemaDoc::bin_specs`]).
    Binary = 7,
    /// Object / row structural schema (`payload_a` = index into [`SchemaDoc::obj_specs`]).
    Object = 8,
    /// Array / tuple / list structural schema (`payload_a` = index into [`SchemaDoc::arr_specs`]).
    Array = 9,
    /// Conjunction (`payload_a` = start in `node_lists`, `payload_b` = len).
    AllOf = 10,
    /// Disjunction (`payload_a` = start in `node_lists`, `payload_b` = len).
    AnyOf = 11,
    /// Exclusive disjunction (`payload_a` = start in `node_lists`, `payload_b` = len).
    OneOf = 12,
    /// Logical negation (`payload_a` = child [`SchemaNodeId`]).
    Not = 13,
    /// Conditional applicator (`payload_a` = index into [`SchemaDoc::cond_specs`]).
    IfThenElse = 14,
    /// Static lexical reference (`payload_a` = target [`SchemaNodeId`], `payload_b` = resource id or `u32::MAX`).
    StaticRef = 15,
    /// Dynamic reference (`payload_a` = index into [`SchemaDoc::dyn_refs`]).
    DynamicRef = 16,
    /// XSD 1.0 element declaration (`payload_a` = index into [`SchemaDoc::xsd_elems`]).
    XsdElement = 17,
    /// XSD 1.0 complex type (`payload_a` = index into [`SchemaDoc::xsd_complex`]).
    XsdComplex = 18,
    /// XSD 1.0 simple type (`payload_a` = index into [`SchemaDoc::xsd_simple`]).
    XsdSimple = 19,
    /// Complex/cross-column SQL `CHECK (...)` expression (`payload_a` = SQL text [`SymbolId`]).
    OpaqueCheck = 20,
}
/// Exact 16-byte cache-aligned arena node (four nodes per 64-byte cache line).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct SchemaNode {
    /// Semantic node kind.
    pub kind: NodeKind,
    /// Assigned execution tier (populated by [`SchemaDoc::compile`]).
    pub tier: ExecTier,
    /// Allowed value type bitmask.
    pub types: SchemaType,
    /// Node metadata and dialect semantic flags (see [`node_flags`]).
    pub flags: u32,
    /// Primary payload handle or slice start index.
    pub payload_a: u32,
    /// Secondary payload handle, resource ID, or slice length.
    pub payload_b: u32,
}

impl SchemaNode {
    /// Constructs a [`SchemaNode`] with default [`ExecTier::Tier1Stream`] and zero flags.
    #[must_use]
    pub const fn new(kind: NodeKind, types: SchemaType, payload_a: u32, payload_b: u32) -> Self {
        Self {
            kind,
            tier: ExecTier::Tier1Stream,
            types,
            flags: 0,
            payload_a,
            payload_b,
        }
    }
    /// Returns a copy with `flags` set.
    #[must_use]
    pub const fn with_flags(mut self, flags: u32) -> Self {
        self.flags = flags;
        self
    }
}
const _: () = assert!(core::mem::size_of::<SchemaNode>() == 16);
/// Exact base-10 decimal (`mantissa * 10^(-scale)`, `scale <= 38`).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(C)]
pub struct Decimal128 {
    /// Signed 128-bit integer mantissa.
    pub mantissa: i128,
    /// Base-10 fractional digit count (`0..=38`).
    pub scale: u8,
}
pub(crate) const POW10_U128: [u128; 39] = {
    let mut tbl = [1u128; 39];
    let mut i = 1usize;
    while i < 39 {
        tbl[i] = tbl[i - 1] * 10;
        i += 1;
    }
    tbl
};
#[inline]
const fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let mask = u64::MAX as u128;
    let (a_lo, a_hi, b_lo, b_hi) = (a & mask, a >> 64, b & mask, b >> 64);
    let (p0, p1, p2, p3) = (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi);
    let mid = (p0 >> 64) + (p1 & mask) + (p2 & mask);
    (
        p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64),
        (p0 & mask) | (mid << 64),
    )
}
const fn rem_u256_by_u128(hi: u128, lo: u128, d: u128) -> u128 {
    let mut r = hi % d;
    let mut i = 128u32;
    while i > 0 {
        i -= 1;
        let bit = (lo >> i) & 1;
        let shifted = if r >= d - r { r - (d - r) } else { r + r };
        let next = shifted + bit;
        r = if next >= d { next - d } else { next };
    }
    r
}

impl Decimal128 {
    /// Zero (`0`).
    pub const ZERO: Self = Self {
        mantissa: 0,
        scale: 0,
    };
    /// Constructs a normalized decimal from an exact `i128`.
    #[must_use]
    pub const fn from_i128(v: i128) -> Self {
        Self {
            mantissa: v,
            scale: 0,
        }
    }
    /// Constructs a normalized decimal from an `i64`.
    #[must_use]
    pub const fn from_i64(v: i64) -> Self {
        Self {
            mantissa: v as i128,
            scale: 0,
        }
    }
    /// Constructs a decimal with `scale <= 38` and strips trailing fractional zeros.
    #[must_use]
    pub const fn new(mantissa: i128, scale: u8) -> Option<Self> {
        if scale > 38 {
            None
        } else {
            Some(Self { mantissa, scale }.normalize())
        }
    }
    /// Removes trailing fractional zeros; canonicalizes zero to `(0, 0)`.
    #[must_use]
    pub const fn normalize(self) -> Self {
        if self.mantissa == 0 {
            return Self::ZERO;
        }
        let (mut m, mut s) = (self.mantissa, self.scale);
        while s > 0 && m % 10 == 0 {
            m /= 10;
            s -= 1;
        }
        Self {
            mantissa: m,
            scale: s,
        }
    }
    /// Returns `true` when the value has zero fractional part.
    #[must_use]
    pub const fn is_integer(self) -> bool {
        self.normalize().scale == 0
    }
    /// Returns `true` when `self` equals zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.mantissa == 0
    }
    /// Returns total significant decimal digits (XSD `totalDigits`).
    #[must_use]
    pub const fn total_digits(self) -> u8 {
        let n = self.normalize();
        if n.mantissa == 0 {
            return 1;
        }
        let (mut v, mut d) = (n.mantissa.unsigned_abs(), 0u8);
        while v > 0 {
            d += 1;
            v /= 10;
        }
        if d < n.scale { n.scale } else { d }
    }
    /// Returns canonical fractional digit count (XSD `fractionDigits`).
    #[must_use]
    pub const fn fraction_digits(self) -> u8 {
        self.normalize().scale
    }
    /// Parses an exact base-10 decimal literal (with optional sign, fraction, and exponent).
    #[must_use]
    pub fn from_str_exact(s: &str) -> Option<Self> {
        let s = s.trim();
        let (mant_str, exp, exp_overflow) = match s.find(['e', 'E']) {
            Some(pos) => {
                let eb = &s.as_bytes()[pos + 1..];
                let (eneg, es) = match *eb.first()? {
                    b'-' => (true, 1),
                    b'+' => (false, 1),
                    _ => (false, 0),
                };
                if es >= eb.len() {
                    return None;
                }
                let (mut ev, mut ovf) = (0i128, false);
                for &b in &eb[es..] {
                    if !b.is_ascii_digit() {
                        return None;
                    }
                    if ev > i128::MAX / 20 {
                        ovf = true;
                    } else {
                        ev = ev * 10 + i128::from(b - b'0');
                    }
                }
                (&s[..pos], if eneg { -ev } else { ev }, ovf)
            }
            None => (s, 0i128, false),
        };
        let bytes = mant_str.as_bytes();
        let (neg, start) = match *bytes.first()? {
            b'-' => (true, 1),
            b'+' => (false, 1),
            _ => (false, 0),
        };
        let (mut seen_dot, mut seen_dig, mut frac, mut mag, mut tz) =
            (false, false, 0i128, 0u128, 0i128);
        for &b in &bytes[start..] {
            match b {
                b'0'..=b'9' => {
                    seen_dig = true;
                    let d = u128::from(b - b'0');
                    frac += i128::from(seen_dot);
                    if d == 0 {
                        tz += i128::from(mag != 0);
                    } else {
                        if tz > 0 {
                            mag = mag.checked_mul(*POW10_U128.get(usize::try_from(tz).ok()?)?)?;
                            tz = 0;
                        }
                        mag = mag.checked_mul(10)?.checked_add(d)?;
                    }
                }
                b'.' if !seen_dot => seen_dot = true,
                _ => return None,
            }
        }
        if !seen_dig {
            return None;
        }
        if mag == 0 {
            return Some(Self::ZERO);
        }
        if exp_overflow {
            return None;
        }
        let eff = exp - frac + tz;
        let scale = if eff >= 0 {
            mag = mag.checked_mul(*POW10_U128.get(usize::try_from(eff).ok()?)?)?;
            0
        } else {
            u8::try_from(eff.unsigned_abs()).ok().filter(|&s| s <= 38)?
        };
        let mantissa = if neg {
            if mag == (i128::MAX as u128) + 1 {
                i128::MIN
            } else {
                -(i128::try_from(mag).ok()?)
            }
        } else {
            i128::try_from(mag).ok()?
        };
        Some(Self { mantissa, scale }.normalize())
    }
    /// Exact divisibility check (`self / divisor` is an exact integer).
    #[must_use]
    pub fn is_multiple_of(self, divisor: Self) -> Option<bool> {
        let (a, b) = (self.normalize(), divisor.normalize());
        if b.mantissa == 0 {
            return None;
        }
        if a.mantissa == 0 {
            return Some(true);
        }
        let (a_mag, b_mag) = (a.mantissa.unsigned_abs(), b.mantissa.unsigned_abs());
        if a.scale == b.scale {
            Some(a_mag % b_mag == 0)
        } else if a.scale < b.scale {
            let mult = *POW10_U128.get(usize::from(b.scale - a.scale))?;
            let (hi, lo) = mul_u128_wide(a_mag, mult);
            Some(rem_u256_by_u128(hi, lo, b_mag) == 0)
        } else {
            // Normalized `a` with `a.scale > b.scale >= 0` has `a_mag % 10 != 0`, so it can never
            // be divisible by `b_mag * 10^(a.scale - b.scale)`.
            Some(false)
        }
    }
    /// Computes canonical exact numeric comparison without overflow.
    #[must_use]
    pub fn cmp_exact(self, other: Self) -> Ordering {
        let (a, b) = (self.normalize(), other.normalize());
        let (sa, sb) = (a.mantissa.signum(), b.mantissa.signum());
        if sa != sb {
            return sa.cmp(&sb);
        }
        if sa == 0 {
            return Ordering::Equal;
        }
        let (am, bm) = (a.mantissa.unsigned_abs(), b.mantissa.unsigned_abs());
        let ord = match a.scale.cmp(&b.scale) {
            Ordering::Equal => am.cmp(&bm),
            Ordering::Less => match POW10_U128.get(usize::from(b.scale - a.scale)) {
                Some(&p) => mul_u128_wide(am, p).cmp(&(0, bm)),
                None => Ordering::Greater,
            },
            Ordering::Greater => match POW10_U128.get(usize::from(a.scale - b.scale)) {
                Some(&p) => (0, am).cmp(&mul_u128_wide(bm, p)),
                None => Ordering::Less,
            },
        };
        if sa < 0 { ord.reverse() } else { ord }
    }
    /// Converts to `f64` (lossy beyond 53 bits of significand).
    #[must_use]
    pub fn to_f64_lossy(self) -> f64 {
        let n = self.normalize();
        if n.scale == 0 {
            n.mantissa as f64
        } else {
            (n.mantissa as f64) / libm::pow(10.0, f64::from(n.scale))
        }
    }
}

impl PartialOrd for Decimal128 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Decimal128 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_exact(*other)
    }
}

impl fmt::Display for Decimal128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.normalize();
        if n.scale == 0 {
            return write!(f, "{}", n.mantissa);
        }
        if n.mantissa < 0 {
            f.write_char('-')?;
        }
        let digits = format!("{}", n.mantissa.unsigned_abs());
        let scale = usize::from(n.scale);
        if digits.len() <= scale {
            f.write_str("0.")?;
            for _ in 0..(scale - digits.len()) {
                f.write_char('0')?;
            }
            f.write_str(&digits)
        } else {
            let split = digits.len() - scale;
            write!(f, "{}.{}", &digits[..split], &digits[split..])
        }
    }
}
/// Canonical literal value stored in [`SchemaDoc::literals`] for `const`, `enum`, and defaults.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum SchemaLiteral {
    /// `null` literal.
    Null,
    /// Boolean literal.
    Bool(bool),
    /// Exact normalized base-10 number (`1 == 1.0`).
    Number(Decimal128),
    /// UTF-8 string literal.
    String(String),
    /// Raw binary bytes literal.
    Binary(Vec<u8>),
    /// Ordered array literal.
    Array(Vec<SchemaLiteral>),
    /// Key-sorted object literal.
    Object(Vec<(String, SchemaLiteral)>),
}

/// SplitMix64 finalizer shared by literal and tape structural hashing.
#[inline]
pub(crate) const fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic SplitMix64 byte-slice hash.
#[inline]
pub(crate) fn splitmix64_bytes(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64 ^ (bytes.len() as u64), |h, &b| {
            splitmix64(h ^ u64::from(b))
        })
}

/// Appends an RFC 6901 escaped JSON Pointer segment (prefixed with `'/'`) to `out`.
pub(crate) fn push_json_pointer_seg(out: &mut String, seg: &str) {
    out.push('/');
    if seg.contains(['~', '/']) {
        for ch in seg.chars() {
            match ch {
                '~' => out.push_str("~0"),
                '/' => out.push_str("~1"),
                c => out.push(c),
            }
        }
    } else {
        out.push_str(seg);
    }
}

/// Escapes a single RFC 6901 JSON Pointer segment (`~` -> `~0`, `/` -> `~1`).
pub(crate) fn escape_json_pointer_seg(seg: &str) -> String {
    if !seg.contains(['~', '/']) {
        return String::from(seg);
    }
    let mut out = String::with_capacity(seg.len() + 2);
    for ch in seg.chars() {
        match ch {
            '~' => out.push_str("~0"),
            '/' => out.push_str("~1"),
            c => out.push(c),
        }
    }
    out
}

impl SchemaLiteral {
    /// Constructs a canonical [`SchemaLiteral::Object`] with entries sorted by key.
    #[must_use]
    pub fn object(mut entries: Vec<(String, Self)>) -> Self {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Self::Object(entries)
    }
    /// Deterministic SplitMix64 structural hash (`1 == 1.0`, object-key-order-independent).
    #[must_use]
    pub fn structural_hash(&self) -> u64 {
        match self {
            Self::Null => splitmix64(0x01),
            Self::Bool(b) => splitmix64(if *b { 0x03 } else { 0x02 }),
            Self::Number(d) => {
                let n = d.normalize();
                splitmix64(
                    0x04 ^ splitmix64(n.mantissa as u64)
                        ^ splitmix64(((n.mantissa >> 64) as u64).rotate_left(17))
                        ^ u64::from(n.scale),
                )
            }
            Self::String(s) => splitmix64(0x05 ^ splitmix64_bytes(s.as_bytes())),
            Self::Binary(b) => splitmix64(0x06 ^ splitmix64_bytes(b)),
            Self::Array(items) => items
                .iter()
                .fold(splitmix64(0x07 ^ (items.len() as u64)), |h, item| {
                    splitmix64(h.rotate_left(13) ^ item.structural_hash())
                }),
            Self::Object(entries) => {
                let h =
                    entries
                        .iter()
                        .fold(splitmix64(0x08 ^ (entries.len() as u64)), |h, (k, v)| {
                            h.wrapping_add(splitmix64(
                                splitmix64_bytes(k.as_bytes()) ^ v.structural_hash().rotate_left(7),
                            ))
                        });
                splitmix64(h)
            }
        }
    }
}
/// Deterministic `no_std` string interner mapping UTF-8 strings to dense [`SymbolId`] handles.
#[derive(Clone, Default, Debug)]
pub struct SymbolPool {
    strings: Vec<String>,
    index: BTreeMap<String, SymbolId>,
}

impl SymbolPool {
    /// Creates an empty symbol pool.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            strings: Vec::new(),
            index: BTreeMap::new(),
        }
    }
    /// Interns `s` and returns its stable [`SymbolId`].
    pub fn intern(&mut self, s: &str) -> SymbolId {
        if let Some(&id) = self.index.get(s) {
            return id;
        }
        let id = SymbolId(u32::try_from(self.strings.len()).unwrap_or(u32::MAX - 1));
        let owned = String::from(s);
        self.strings.push(owned.clone());
        self.index.insert(owned, id);
        id
    }
    /// Looks up an already-interned string without allocating.
    #[must_use]
    pub fn lookup(&self, s: &str) -> Option<SymbolId> {
        self.index.get(s).copied()
    }
    /// Resolves `id` back to its interned string slice.
    #[must_use]
    pub fn get(&self, id: SymbolId) -> Option<&str> {
        (!id.is_none()).then(|| self.strings.get(id.0 as usize).map(String::as_str))?
    }
    /// Number of distinct interned symbols.
    #[must_use]
    pub fn len(&self) -> usize {
        self.strings.len()
    }
    /// Returns `true` when zero symbols have been interned.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }
}
/// Lexical resource scope established by a root schema or embedded `$id` / `id`.
#[derive(Clone, Debug)]
pub struct ResourceScope {
    /// Canonical base URI of this schema resource.
    pub base_uri: SymbolId,
    /// Root node of this resource.
    pub root_node: SchemaNodeId,
    /// Static `$anchor` (or Draft-04/07 `#fragment` id) table sorted by [`SymbolId`].
    pub static_anchors: Vec<(SymbolId, SchemaNodeId)>,
    /// Dynamic `$dynamicAnchor` / `$recursiveAnchor` table sorted by [`SymbolId`].
    pub dynamic_anchors: Vec<(SymbolId, SchemaNodeId)>,
}

impl ResourceScope {
    /// Binary-searches for a static anchor in this resource.
    #[must_use]
    pub fn find_static_anchor(&self, sym: SymbolId) -> Option<SchemaNodeId> {
        self.static_anchors
            .binary_search_by_key(&sym, |&(s, _)| s)
            .ok()
            .map(|i| self.static_anchors[i].1)
    }
    /// Binary-searches for a dynamic anchor in this resource.
    #[must_use]
    pub fn find_dynamic_anchor(&self, sym: SymbolId) -> Option<SchemaNodeId> {
        self.dynamic_anchors
            .binary_search_by_key(&sym, |&(s, _)| s)
            .ok()
            .map(|i| self.dynamic_anchors[i].1)
    }
}
/// Sparse optional metadata attached to a [`SchemaNodeId`] (annotations, defaults, codegen names).
#[derive(Clone, Default, Debug)]
pub struct NodeMeta {
    /// Optional human-readable `title`.
    pub title: Option<SymbolId>,
    /// Optional human-readable `description`.
    pub description: Option<SymbolId>,
    /// Optional `default` literal index into [`SchemaDoc::literals`].
    pub default_literal: Option<u32>,
    /// Optional nominal type/definition name hint (for codegen hoisting and diagnostics).
    pub name_hint: Option<SymbolId>,
    /// JSON Schema `deprecated` annotation.
    pub deprecated: bool,
    /// JSON Schema `readOnly` annotation.
    pub read_only: bool,
    /// JSON Schema `writeOnly` annotation.
    pub write_only: bool,
}
/// Numeric constraint specification (`minimum`, `maximum`, `multipleOf`, XSD/SQL precision/scale).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct NumSpec {
    /// Lower bound, if any.
    pub min: Option<Decimal128>,
    /// Upper bound, if any.
    pub max: Option<Decimal128>,
    /// Whether `min` is strictly exclusive (`>`).
    pub min_exclusive: bool,
    /// Whether `max` is strictly exclusive (`<`).
    pub max_exclusive: bool,
    /// Required exact base-10 divisor (`multipleOf` or SQL `NUMERIC(p, s)` quantum).
    pub multiple_of: Option<Decimal128>,
    /// Maximum total significant decimal digits (XSD `totalDigits` / SQL `NUMERIC(p, s)`).
    pub max_total_digits: Option<u8>,
    /// Maximum fractional decimal digits (XSD `fractionDigits` / SQL `NUMERIC(p, s)`).
    pub max_fraction_digits: Option<u8>,
}
/// XSD whitespace normalization policy applied before string/lexical checks.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(u8)]
pub enum WhiteSpaceMode {
    /// Keep all whitespace verbatim (JSON, SQL, `xs:string`).
    #[default]
    Preserve = 0,
    /// Replace `\t`, `\r`, `\n` with ASCII space (`xs:normalizedString`).
    Replace = 1,
    /// Replace, collapse consecutive spaces to one, and trim leading/trailing spaces (`xs:token`, etc.).
    Collapse = 2,
}
/// Known string `format` and XSD lexical format identifiers stored in [`StrSpec::format`].
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u16)]
pub enum StringFormat {
    /// No format constraint.
    None = 0,
    /// RFC 3339 / ISO 8601 `date-time`.
    DateTime = 1,
    /// RFC 3339 `date`.
    Date = 2,
    /// RFC 3339 `time`.
    Time = 3,
    /// RFC 3339 / ISO 8601 `duration`.
    Duration = 4,
    /// RFC 5321 `email`.
    Email = 5,
    /// RFC 6531 `idn-email`.
    IdnEmail = 6,
    /// RFC 1123 `hostname`.
    Hostname = 7,
    /// RFC 5890 `idn-hostname`.
    IdnHostname = 8,
    /// Dotted-quad `ipv4`.
    Ipv4 = 9,
    /// RFC 4291 `ipv6`.
    Ipv6 = 10,
    /// RFC 3986 `uri`.
    Uri = 11,
    /// RFC 3986 `uri-reference`.
    UriReference = 12,
    /// RFC 3987 `iri`.
    Iri = 13,
    /// RFC 3987 `iri-reference`.
    IriReference = 14,
    /// RFC 4122 `uuid`.
    Uuid = 15,
    /// RFC 6570 `uri-template`.
    UriTemplate = 16,
    /// RFC 6901 `json-pointer`.
    JsonPointer = 17,
    /// Relative JSON Pointer.
    RelativeJsonPointer = 18,
    /// ECMA-262 `regex`.
    Regex = 19,
    /// XSD `xs:anyURI`.
    AnyUri = 20,
    /// XSD `xs:QName`.
    QName = 21,
    /// XSD `xs:hexBinary`.
    HexBinary = 22,
    /// XSD `xs:base64Binary`.
    Base64Binary = 23,
    /// XSD `xs:gYear`.
    GYear = 24,
    /// XSD `xs:gYearMonth`.
    GYearMonth = 25,
    /// XSD `xs:gMonthDay`.
    GMonthDay = 26,
    /// XSD `xs:gDay`.
    GDay = 27,
    /// XSD `xs:gMonth`.
    GMonth = 28,
    /// XSD `xs:language` (BCP 47).
    Language = 29,
    /// XSD `xs:Name`.
    XmlName = 30,
    /// XSD `xs:NCName`.
    XmlNCName = 31,
    /// XSD `xs:NMTOKEN`.
    XmlNMToken = 32,
    /// Unrecognized custom format name.
    Unknown = 0xFFFF,
}

impl StringFormat {
    /// Parses a JSON Schema `format` keyword string into a [`StringFormat`].
    #[must_use]
    pub fn from_json_name(name: &str) -> Self {
        match name {
            "date-time" => Self::DateTime,
            "date" => Self::Date,
            "time" => Self::Time,
            "duration" => Self::Duration,
            "email" => Self::Email,
            "idn-email" => Self::IdnEmail,
            "hostname" => Self::Hostname,
            "idn-hostname" => Self::IdnHostname,
            "ipv4" => Self::Ipv4,
            "ipv6" => Self::Ipv6,
            "uri" => Self::Uri,
            "uri-reference" => Self::UriReference,
            "iri" => Self::Iri,
            "iri-reference" => Self::IriReference,
            "uuid" => Self::Uuid,
            "uri-template" => Self::UriTemplate,
            "json-pointer" => Self::JsonPointer,
            "relative-json-pointer" => Self::RelativeJsonPointer,
            "regex" => Self::Regex,
            _ => Self::Unknown,
        }
    }
}
/// String constraint specification (character lengths, regex, format, XSD whitespace).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct StrSpec {
    /// Minimum Unicode scalar-value count (`minLength`).
    pub min_len_chars: u32,
    /// Optional maximum Unicode scalar-value count (`maxLength`).
    pub max_len_chars: Option<u32>,
    /// Optional handle into [`SchemaDoc::regex_specs`].
    pub regex_id: Option<u32>,
    /// Optional [`StringFormat`] discriminant (`format` keyword or XSD lexical format).
    pub format: Option<u16>,
    /// Whether `format` is enforced as an assertion (`true`) or recorded as annotation-only (`false`).
    pub assert_format: bool,
    /// Whitespace normalization applied before checking length/pattern/format.
    pub whitespace: WhiteSpaceMode,
}
/// Wire/lexical encoding for binary byte strings.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(u8)]
pub enum BinaryEncoding {
    /// Raw byte sequence (SQL `BYTEA`, `.sty` binary).
    #[default]
    Raw = 0,
    /// Hexadecimal text (`xs:hexBinary`).
    Hex = 1,
    /// Base64 text (`xs:base64Binary`).
    Base64 = 2,
}
/// Binary constraint specification (byte length bounds and encoding).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct BinSpec {
    /// Minimum decoded byte length.
    pub min_bytes: u32,
    /// Optional maximum decoded byte length.
    pub max_bytes: Option<u32>,
    /// Expected binary encoding.
    pub encoding: BinaryEncoding,
}
/// Declared object property binding stored sorted by [`Self::name`].
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct PropEntry {
    /// Interned property key name.
    pub name: SymbolId,
    /// Subschema applied to the property's value.
    pub schema: SchemaNodeId,
    /// Bit slot index assigned during [`SchemaDoc::compile`] for O(1) `required` bitset checks.
    pub bit_slot: u16,
}
/// Regex-keyed `patternProperties` binding.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct PatternPropEntry {
    /// Handle into [`SchemaDoc::regex_specs`].
    pub regex_id: u32,
    /// Subschema applied to matching properties.
    pub schema: SchemaNodeId,
}
/// `dependentRequired` trigger rule.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DepRequiredEntry {
    /// Property key whose presence activates this rule.
    pub trigger: SymbolId,
    /// Property slot of `trigger` (or `u16::MAX` if undeclared in `props`).
    pub trigger_slot: u16,
    /// Required sibling property keys.
    pub required: Vec<SymbolId>,
    /// Start word offset into [`SchemaDoc::u64_pool`] for packed required bitmask.
    pub req_mask_offset: u32,
    /// Number of `u64` words in the packed required bitmask.
    pub req_mask_words: u16,
}
/// `dependentSchemas` trigger rule.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct DepSchemaEntry {
    /// Property key whose presence activates `schema`.
    pub trigger: SymbolId,
    /// Subschema applied to the enclosing object when `trigger` is present.
    pub schema: SchemaNodeId,
}
/// Object / relational row constraint specification.
#[derive(Clone, Default, Debug)]
pub struct ObjectSpec {
    /// Declared properties (sorted by [`PropEntry::name`] after [`SchemaDoc::compile`]).
    pub props: Vec<PropEntry>,
    /// Required property names (sorted by [`SymbolId`] after [`SchemaDoc::compile`]).
    pub required: Vec<SymbolId>,
    /// Start offset in [`SchemaDoc::u64_pool`] for the packed required-slot bitset.
    pub required_bitset_start: u32,
    /// Word length of the packed required-slot bitset.
    pub required_bitset_words: u16,
    /// Total count of required properties (`required.len()`).
    pub required_count: u32,
    /// `patternProperties` entries.
    pub pattern_props: Vec<PatternPropEntry>,
    /// Optional `propertyNames` subschema.
    pub property_names: Option<SchemaNodeId>,
    /// Optional `additionalProperties` subschema.
    pub additional_props: Option<SchemaNodeId>,
    /// Optional `unevaluatedProperties` subschema (triggers Tier 3).
    pub unevaluated_props: Option<SchemaNodeId>,
    /// `dependentRequired` entries (triggers Tier 2).
    pub dep_required: Vec<DepRequiredEntry>,
    /// `dependentSchemas` entries (triggers Tier 2).
    pub dep_schemas: Vec<DepSchemaEntry>,
    /// Minimum property count (`minProperties`).
    pub min_props: u32,
    /// Optional maximum property count (`maxProperties`).
    pub max_props: Option<u32>,
}
/// Alias for [`ObjectSpec`].
pub type ObjSpec = ObjectSpec;

impl ObjectSpec {
    /// Binary-searches declared properties by interned key [`SymbolId`].
    #[must_use]
    pub fn find_prop(&self, sym: SymbolId) -> Option<&PropEntry> {
        self.props
            .binary_search_by_key(&sym, |p| p.name)
            .ok()
            .map(|i| &self.props[i])
    }
}
/// Array / tuple / list constraint specification.
#[derive(Clone, Default, Debug)]
pub struct ArraySpec {
    /// Start offset in [`SchemaDoc::node_lists`] for positional `prefixItems` schemas.
    pub prefix_items_start: u32,
    /// Number of positional `prefixItems` schemas.
    pub prefix_items_len: u32,
    /// Schema applied to elements at index `>= prefix_items_len`.
    pub items: Option<SchemaNodeId>,
    /// Optional `contains` subschema.
    pub contains: Option<SchemaNodeId>,
    /// Minimum matches for `contains` (default `1` when `contains` is `Some`; `0` allowed in 2019-09+).
    pub min_contains: u32,
    /// Optional maximum matches for `contains`.
    pub max_contains: Option<u32>,
    /// Optional `unevaluatedItems` subschema (triggers Tier 3).
    pub unevaluated_items: Option<SchemaNodeId>,
    /// Minimum array length (`minItems`).
    pub min_items: u32,
    /// Optional maximum array length (`maxItems`).
    pub max_items: Option<u32>,
    /// Whether all array items must be pairwise distinct (`uniqueItems`).
    pub unique_items: bool,
}
/// Alias for [`ArraySpec`].
pub type ArrSpec = ArraySpec;
/// Conditional `if` / `then` / `else` specification.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CondSpec {
    /// Condition subschema (`if`).
    pub cond: SchemaNodeId,
    /// Optional `then` branch subschema.
    pub then_branch: Option<SchemaNodeId>,
    /// Optional `else` branch subschema.
    pub else_branch: Option<SchemaNodeId>,
}
/// Dynamic reference (`$dynamicRef` / Draft 2019-09 `$recursiveRef`) specification.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct DynRefSpec {
    /// Lexical target resource index in [`SchemaDoc::resources`].
    pub init_res: u32,
    /// Static lexical fallback target node.
    pub fallback: SchemaNodeId,
    /// Dynamic anchor name (`"__recursive_root__"` for Draft 2019-09 `$recursiveRef`).
    pub anchor: SymbolId,
    /// Draft 2020-12 bookending flag (`true` iff `init_res` declares a matching `$dynamicAnchor`).
    pub bookended: bool,
}
/// XSD 1.0 attribute use requirement.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(u8)]
pub enum XsdAttrUseKind {
    /// Attribute is optional.
    #[default]
    Optional = 0,
    /// Attribute must appear on the element.
    Required = 1,
    /// Attribute is explicitly prohibited.
    Prohibited = 2,
}
/// XSD 1.0 attribute declaration/use attached to a complex type.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct XsdAttrUse {
    /// Interned attribute QName `(ns_uri, local_name)`.
    pub qname: QNameId,
    /// Simple type schema node validating the attribute's lexical value.
    pub ty: SchemaNodeId,
    /// Required / optional / prohibited mode.
    pub use_kind: XsdAttrUseKind,
    /// Optional default attribute value string.
    pub default_val: Option<SymbolId>,
    /// Optional fixed attribute value string.
    pub fixed_val: Option<SymbolId>,
}
/// XSD 1.0 wildcard namespace constraint (`xs:any` / `xs:anyAttribute`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum XsdWildcardNs {
    /// `##any` — matches any namespace (including absent namespace).
    Any,
    /// `##other` — matches any namespace other than `target_ns` and absent namespace.
    Other {
        /// Enclosing schema `targetNamespace` (`""` if absent).
        target_ns: SymbolId,
    },
    /// Explicit whitespace-separated namespace URI list (`""` represents `##local`).
    List(Vec<SymbolId>),
}

impl XsdWildcardNs {
    /// Returns `true` if `ns_uri` matches this namespace constraint.
    #[must_use]
    pub fn matches(&self, ns_uri: SymbolId, empty_sym: SymbolId) -> bool {
        match self {
            Self::Any => true,
            Self::Other { target_ns } => ns_uri != *target_ns && ns_uri != empty_sym,
            Self::List(list) => list.contains(&ns_uri),
        }
    }
    /// Returns `true` if there exists at least one namespace URI accepted by both wildcards.
    #[must_use]
    pub fn overlaps(&self, other: &Self, empty_sym: SymbolId) -> bool {
        match (self, other) {
            (Self::Any, _) | (_, Self::Any) | (Self::Other { .. }, Self::Other { .. }) => true,
            (Self::Other { target_ns }, Self::List(list))
            | (Self::List(list), Self::Other { target_ns }) => {
                list.iter().any(|&ns| ns != *target_ns && ns != empty_sym)
            }
            (Self::List(a), Self::List(b)) => a.iter().any(|ns| b.contains(ns)),
        }
    }
}
/// XSD 1.0 wildcard validation strictness (`processContents`).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(u8)]
pub enum XsdProcessContents {
    /// Matching element/attribute must have a global declaration and validate against it.
    #[default]
    Strict = 0,
    /// Validate if a global declaration exists; otherwise accept.
    Lax = 1,
    /// Accept without validating subtree content.
    Skip = 2,
}
/// XSD 1.0 wildcard specification (`xs:any` / `xs:anyAttribute`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct XsdWildcard {
    /// Permitted namespace constraint.
    pub ns: XsdWildcardNs,
    /// Validation strictness for matched nodes.
    pub process: XsdProcessContents,
}
/// Content model category of an XSD 1.0 complex type.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(u8)]
pub enum XsdContentModel {
    /// Empty content (no child elements or non-empty character data).
    #[default]
    Empty = 0,
    /// Simple text content (`content_target` is a [`SchemaNodeId`]).
    Simple = 1,
    /// Element-only content (`content_target` is an index into [`SchemaDoc::automata`]).
    ElementOnly = 2,
    /// Mixed element and character content (`content_target` is an index into [`SchemaDoc::automata`]).
    Mixed = 3,
}
/// XSD 1.0 element declaration specification.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct XsdElemSpec {
    /// Element QName `(namespace_uri, local_name)`.
    pub qname: QNameId,
    /// Governing type schema node (`XsdComplex`, `XsdSimple`, `True`, etc.).
    pub default_type: SchemaNodeId,
    /// Optional substitution group head element QName.
    pub subst_head: Option<QNameId>,
    /// Optional default lexical value.
    pub default_val: Option<SymbolId>,
    /// Optional fixed lexical value.
    pub fixed_val: Option<SymbolId>,
    /// Whether `xsi:nil="true"` is allowed.
    pub nillable: bool,
    /// Whether this element is abstract and cannot appear directly in instances.
    pub abstract_elem: bool,
    /// XSD `block` bitflags (`1 = extension`, `2 = restriction`, `4 = substitution`).
    pub block_flags: u8,
}
/// XSD 1.0 complex type specification.
#[derive(Clone, Default, Debug)]
pub struct XsdComplexSpec {
    /// Enclosing schema `targetNamespace`.
    pub target_ns: Option<SymbolId>,
    /// Declared attributes (sorted by [`XsdAttrUse::qname`] after [`SchemaDoc::compile`]).
    pub attrs: Vec<XsdAttrUse>,
    /// Optional `xs:anyAttribute` wildcard.
    pub attr_wildcard: Option<XsdWildcard>,
    /// Content model category.
    pub content_kind: XsdContentModel,
    /// `SchemaNodeId` when `Simple`, or index into [`SchemaDoc::automata`] when `ElementOnly`/`Mixed`.
    pub content_target: u32,
    /// Optional base type for derivation chains.
    pub base_type: Option<SchemaNodeId>,
    /// Whether `mixed="true"` is active.
    pub is_mixed: bool,
}
/// XSD 1.0 simple type variety.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(u8)]
pub enum XsdSimpleVariety {
    /// Atomic scalar simple type.
    #[default]
    Atomic = 0,
    /// Whitespace-separated list of `item_type`.
    List = 1,
    /// Ordered union of `member_types`.
    Union = 2,
}
/// XSD 1.0 simple type specification.
#[derive(Clone, Default, Debug)]
pub struct XsdSimpleSpec {
    /// Atomic, list, or union variety.
    pub variety: XsdSimpleVariety,
    /// Effective XSD whitespace facet normalization mode.
    pub whitespace: WhiteSpaceMode,
    /// Optional base type node.
    pub base: Option<SchemaNodeId>,
    /// Item type for [`XsdSimpleVariety::List`].
    pub item_type: Option<SchemaNodeId>,
    /// Member types for [`XsdSimpleVariety::Union`].
    pub member_types: Vec<SchemaNodeId>,
    /// Optional compiled facet constraint node (`Numeric`, `String`, `Binary`, `Enum`, `AllOf`, etc.).
    pub facets: Option<SchemaNodeId>,
    /// Optional built-in XSD 1.0 datatype name (e.g. `"integer"`, `"dateTime"`).
    pub builtin: Option<SymbolId>,
}
/// Counter operation performed on a [`CountingAutomaton`] transition edge.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum CounterOp {
    /// Leave counter unchanged.
    None = 0,
    /// Reset counter to `1` upon entering a counted particle.
    Reset = 1,
    /// Increment counter by `1` (must be `< max`).
    Inc = 2,
    /// Require counter to be `>= min` before exiting the counted particle.
    CheckRange = 3,
}
/// Occurrence bounds for one counter in a [`CountingAutomaton`].
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CounterBound {
    /// Minimum occurrences (`minOccurs`).
    pub min: u32,
    /// Maximum occurrences (`None` means `unbounded`).
    pub max: Option<u32>,
}
/// Particle label matched by a [`GlushkovTransition`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum GlushkovMatch {
    /// Concrete element particle with its governing [`XsdElemSpec`] node.
    Element {
        /// Expected element QName.
        qname: QNameId,
        /// Element schema node (`NodeKind::XsdElement`).
        elem_node: SchemaNodeId,
    },
    /// Wildcard particle (`xs:any`).
    Wildcard(XsdWildcard),
}
/// Guarded edge in a Counting Glushkov automaton (`from_pos == 0` is the initial start position).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GlushkovTransition {
    /// Source Glushkov position (`0` = initial start state).
    pub from_pos: u16,
    /// Target Glushkov position (`1..=num_positions`).
    pub to_pos: u16,
    /// Element or wildcard matcher for this transition.
    pub matcher: GlushkovMatch,
    /// Counter operations evaluated/applied on this transition (`(counter_idx, op)`).
    pub counter_ops: Vec<(u8, CounterOp)>,
}
/// Counting Glushkov automaton representing an XSD 1.0 complex content model without occurrence unfolding.
#[derive(Clone, Default, Debug)]
pub struct CountingAutomaton {
    /// Number of leaf positions (`1..=num_positions`; `0` is start).
    pub num_positions: u16,
    /// Number of live occurrence counters (`<= 15`).
    pub num_counters: u8,
    /// `true` when compiled from an `xs:all` group (uses `all_items` counter vector).
    pub is_all_group: bool,
    /// `true` when the empty element sequence is accepted.
    pub nullable: bool,
    /// Accepting leaf positions (subject to counter minimum bounds).
    pub accept_positions: Vec<u16>,
    /// Per-leaf accepting counter guards `(leaf_pos, counter_ops)` preserving `CheckRange` checks
    /// required when ending the sequence at `leaf_pos`.
    pub accept_ops: Vec<(u16, Vec<(u8, CounterOp)>)>,
    /// Counter occurrence bounds indexed by counter id `0..num_counters`.
    pub counters: Vec<CounterBound>,
    /// Guarded Glushkov transitions.
    pub transitions: Vec<GlushkovTransition>,
    /// Unordered element particles for `xs:all` groups: `(qname, elem_node, min_occurs, max_occurs)`.
    pub all_items: Vec<(QNameId, SchemaNodeId, u32, Option<u32>)>,
}
/// Frozen typed semantic constraint view returned by [`SchemaDoc::constraint`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Constraint<'a> {
    /// Top schema (`true`).
    True,
    /// Bottom schema (`false`).
    False,
    /// Pure type mask constraint.
    TypeOnly(SchemaType),
    /// Exact literal equality (`const`).
    Const(&'a SchemaLiteral),
    /// Finite literal set (`enum`).
    Enum(&'a [SchemaLiteral]),
    /// Numeric range, multipleOf, and decimal digit constraints.
    Numeric(&'a NumSpec),
    /// String length, regex, format, and whitespace constraints.
    String(&'a StrSpec),
    /// Binary length and encoding constraints.
    Binary(&'a BinSpec),
    /// Object / row property and structural constraints.
    Object(&'a ObjectSpec),
    /// Array / tuple / list structural constraints.
    Array(&'a ArraySpec),
    /// Logical conjunction (`allOf`).
    AllOf(&'a [SchemaNodeId]),
    /// Logical disjunction (`anyOf`).
    AnyOf(&'a [SchemaNodeId]),
    /// Exclusive disjunction (`oneOf`).
    OneOf(&'a [SchemaNodeId]),
    /// Logical negation (`not`).
    Not(SchemaNodeId),
    /// Conditional applicator (`if` / `then` / `else`).
    IfThenElse {
        /// Condition subschema.
        cond: SchemaNodeId,
        /// Optional `then` branch.
        then_id: Option<SchemaNodeId>,
        /// Optional `else` branch.
        else_id: Option<SchemaNodeId>,
    },
    /// Static lexical reference (`$ref`).
    StaticRef {
        /// Resolved target node.
        target: SchemaNodeId,
        /// Optional target resource scope index.
        resource: Option<u32>,
    },
    /// Dynamic reference (`$dynamicRef` / `$recursiveRef`).
    DynamicRef {
        /// Initial lexical resource scope index.
        init_res: u32,
        /// Static fallback target node.
        fallback: SchemaNodeId,
        /// Dynamic anchor symbol name.
        anchor: SymbolId,
        /// Draft 2020-12 bookending flag.
        bookended: bool,
    },
    /// XSD 1.0 element declaration.
    XsdElement(&'a XsdElemSpec),
    /// XSD 1.0 complex type.
    XsdComplex(&'a XsdComplexSpec),
    /// XSD 1.0 simple type.
    XsdSimple(&'a XsdSimpleSpec),
    /// Opaque / cross-column SQL `CHECK (...)` expression.
    OpaqueCheck {
        /// Interned raw SQL predicate expression.
        sql: SymbolId,
    },
}
/// Compiled arena-indexed schema document shared across validation, subsumption, inference, impact, and codegen.
#[derive(Clone, Default, Debug)]
pub struct SchemaDoc {
    /// Entry-point root schema node.
    pub root: SchemaNodeId,
    /// Primary source dialect of this schema.
    pub dialect: SchemaDialect,
    /// Flat cache-aligned arena of 16-byte [`SchemaNode`] records.
    pub nodes: Vec<SchemaNode>,
    /// Flat pool of child [`SchemaNodeId`] lists (`AllOf`, `AnyOf`, `OneOf`, `prefixItems`).
    pub node_lists: Vec<SchemaNodeId>,
    /// Interned UTF-8 symbol table.
    pub symbols: SymbolPool,
    /// Interned XML QNames `(namespace_uri, local_name)`.
    pub qnames: Vec<(SymbolId, SymbolId)>,
    /// Reverse lookup index for [`Self::qnames`] (O(log N) interning).
    #[doc(hidden)]
    pub qname_index: BTreeMap<(SymbolId, SymbolId), QNameId>,
    /// Resource scopes indexed by resource ID (`0` is always the root document scope).
    pub resources: Vec<ResourceScope>,
    /// Flat pool of canonical literals for `Const`, `Enum`, and defaults.
    pub literals: Vec<SchemaLiteral>,
    /// `(start, len)` slices into [`Self::literals`] for `Enum` nodes.
    pub literal_sets: Vec<(u32, u32)>,
    /// Numeric constraint side table.
    pub num_specs: Vec<NumSpec>,
    /// String constraint side table.
    pub str_specs: Vec<StrSpec>,
    /// Binary constraint side table.
    pub bin_specs: Vec<BinSpec>,
    /// Object constraint side table.
    pub obj_specs: Vec<ObjectSpec>,
    /// Array constraint side table.
    pub arr_specs: Vec<ArraySpec>,
    /// Conditional applicator side table.
    pub cond_specs: Vec<CondSpec>,
    /// Dynamic reference side table.
    pub dyn_refs: Vec<DynRefSpec>,
    /// XSD 1.0 element declaration side table.
    pub xsd_elems: Vec<XsdElemSpec>,
    /// XSD 1.0 complex type side table.
    pub xsd_complex: Vec<XsdComplexSpec>,
    /// XSD 1.0 simple type side table.
    pub xsd_simple: Vec<XsdSimpleSpec>,
    /// XSD 1.0 Counting Glushkov automata side table.
    pub automata: Vec<CountingAutomaton>,
    /// Normalized & compiled regex side table.
    pub regex_specs: Vec<NormalizedPattern>,
    /// Packed `u64` bitset word pool (`required` and `dependentRequired` masks).
    pub u64_pool: Vec<u64>,
    /// Sparse per-node metadata side table (`title`, `description`, `default`, `name_hint`).
    pub meta: BTreeMap<SchemaNodeId, NodeMeta>,
    /// `true` once [`Self::compile`] has completed sorting, bitset packing, fusion, SCC tiering, and regex build.
    pub compiled: bool,
}
fn slice_range<T>(slice: &[T], start: u32, len: usize) -> &[T] {
    let s = start as usize;
    slice.get(s..s.saturating_add(len)).unwrap_or(&[])
}
macro_rules! push_side {
    ($fn_name:ident, $field:ident, $spec:ty, $kind:path) => {
        pub(crate) fn $fn_name(
            &mut self,
            types: SchemaType,
            spec: $spec,
        ) -> Result<SchemaNodeId, SchemaError> {
            let idx = to_u32(self.$field.len(), concat!(stringify!($field), " overflow"))?;
            self.$field.push(spec);
            self.push_node(SchemaNode::new($kind, types, idx, 0))
        }
    };
    ($fn_name:ident, $field:ident, $spec:ty, $kind:path, flags) => {
        pub(crate) fn $fn_name(
            &mut self,
            types: SchemaType,
            spec: $spec,
            flags: u32,
        ) -> Result<SchemaNodeId, SchemaError> {
            let idx = to_u32(self.$field.len(), concat!(stringify!($field), " overflow"))?;
            self.$field.push(spec);
            self.push_node(SchemaNode::new($kind, types, idx, 0).with_flags(flags))
        }
    };
}

impl SchemaDoc {
    /// Creates a new uncompiled [`SchemaDoc`] for `dialect`.
    #[must_use]
    pub fn new(dialect: SchemaDialect) -> Self {
        Self {
            root: SchemaNodeId::NONE,
            dialect,
            ..Self::default()
        }
    }
    /// Interns a symbol string and returns its [`SymbolId`].
    pub fn intern(&mut self, s: &str) -> SymbolId {
        self.symbols.intern(s)
    }
    /// Resolves a [`SymbolId`] to its string slice.
    #[must_use]
    pub fn sym(&self, id: SymbolId) -> Option<&str> {
        self.symbols.get(id)
    }
    /// Interns an XML QName `(namespace_uri, local_name)` and returns its [`QNameId`].
    pub fn intern_qname(&mut self, ns_uri: &str, local: &str) -> QNameId {
        let (ns, loc) = (self.intern(ns_uri), self.intern(local));
        if self.qname_index.len() != self.qnames.len() {
            self.qname_index.clear();
            for (i, &q) in self.qnames.iter().enumerate() {
                if let Ok(u) = u32::try_from(i) {
                    self.qname_index.insert(q, QNameId(u));
                }
            }
        }
        if let Some(&id) = self.qname_index.get(&(ns, loc)) {
            return id;
        }
        let id = QNameId(u32::try_from(self.qnames.len()).unwrap_or(u32::MAX - 1));
        self.qnames.push((ns, loc));
        self.qname_index.insert((ns, loc), id);
        id
    }
    /// Resolves a [`QNameId`] into `(namespace_uri, local_name)`.
    #[must_use]
    pub fn qname(&self, id: QNameId) -> Option<(&str, &str)> {
        let (ns, loc) = *self.qnames.get((!id.is_none()).then_some(id.0 as usize)?)?;
        Some((self.sym(ns)?, self.sym(loc)?))
    }
    /// Appends a [`SchemaNode`] to the arena and returns its [`SchemaNodeId`].
    pub fn push_node(&mut self, node: SchemaNode) -> Result<SchemaNodeId, SchemaError> {
        let id = u32::try_from(self.nodes.len())
            .ok()
            .filter(|&n| n < u32::MAX)
            .ok_or(SchemaError::LimitExceeded {
                limit: "max schema nodes",
            })?;
        self.nodes
            .try_reserve(1)
            .map_err(|_| SchemaError::OutOfMemory)?;
        self.nodes.push(node);
        Ok(SchemaNodeId(id))
    }
    /// Appends a slice of child node IDs to [`Self::node_lists`], returning `(start, len)`.
    pub fn push_node_list(&mut self, items: &[SchemaNodeId]) -> Result<(u32, u32), SchemaError> {
        let (s, l) = (
            to_u32(self.node_lists.len(), "node_lists overflow")?,
            to_u32(items.len(), "node_lists overflow")?,
        );
        self.node_lists
            .try_reserve(items.len())
            .map_err(|_| SchemaError::OutOfMemory)?;
        self.node_lists.extend_from_slice(items);
        Ok((s, l))
    }
    /// Appends a `True` node to the arena.
    pub fn push_true(&mut self) -> Result<SchemaNodeId, SchemaError> {
        self.push_node(SchemaNode::new(NodeKind::True, SchemaType::ANY, 0, 0))
    }
    /// Appends a `False` node to the arena.
    pub fn push_false(&mut self) -> Result<SchemaNodeId, SchemaError> {
        self.push_node(SchemaNode::new(NodeKind::False, SchemaType::EMPTY, 0, 0))
    }
    pub(crate) fn push_type(&mut self, types: SchemaType) -> Result<SchemaNodeId, SchemaError> {
        self.push_node(SchemaNode::new(NodeKind::TypeGuard, types, 0, 0))
    }
    push_side!(push_num, num_specs, NumSpec, NodeKind::Numeric);
    push_side!(push_bin, bin_specs, BinSpec, NodeKind::Binary);
    push_side!(push_obj, obj_specs, ObjectSpec, NodeKind::Object);
    push_side!(push_arr, arr_specs, ArraySpec, NodeKind::Array, flags);
    push_side!(push_cond, cond_specs, CondSpec, NodeKind::IfThenElse);
    push_side!(push_dyn_ref, dyn_refs, DynRefSpec, NodeKind::DynamicRef);
    #[cfg(feature = "fmt-xml")]
    push_side!(
        push_xsd_simple,
        xsd_simple,
        XsdSimpleSpec,
        NodeKind::XsdSimple
    );
    #[cfg(feature = "fmt-xml")]
    push_side!(
        push_xsd_complex,
        xsd_complex,
        XsdComplexSpec,
        NodeKind::XsdComplex
    );
    pub(crate) fn push_str(
        &mut self,
        types: SchemaType,
        spec: StrSpec,
    ) -> Result<SchemaNodeId, SchemaError> {
        let fl = if spec.assert_format && spec.format.is_some() {
            node_flags::FORMAT_ASSERT
        } else {
            0
        };
        let idx = to_u32(self.str_specs.len(), "str_specs overflow")?;
        self.str_specs.push(spec);
        self.push_node(SchemaNode::new(NodeKind::String, types, idx, 0).with_flags(fl))
    }
    pub(crate) fn push_list_node(
        &mut self,
        kind: NodeKind,
        types: SchemaType,
        items: &[SchemaNodeId],
    ) -> Result<SchemaNodeId, SchemaError> {
        let (s, l) = self.push_node_list(items)?;
        self.push_node(SchemaNode::new(kind, types, s, l))
    }
    pub(crate) fn push_const(
        &mut self,
        types: SchemaType,
        lit: SchemaLiteral,
    ) -> Result<SchemaNodeId, SchemaError> {
        let id = to_u32(self.literals.len(), "literals overflow")?;
        self.literals.push(lit);
        self.push_node(SchemaNode::new(NodeKind::Const, types, id, 0))
    }
    pub(crate) fn push_enum(
        &mut self,
        types: SchemaType,
        lits: Vec<SchemaLiteral>,
    ) -> Result<SchemaNodeId, SchemaError> {
        let (s, l) = (
            to_u32(self.literals.len(), "literals overflow")?,
            to_u32(lits.len(), "literals overflow")?,
        );
        self.literals.extend(lits);
        let idx = to_u32(self.literal_sets.len(), "literal_sets overflow")?;
        self.literal_sets.push((s, l));
        self.push_node(SchemaNode::new(NodeKind::Enum, types, idx, 0))
    }
    pub(crate) fn push_not(&mut self, inner: SchemaNodeId) -> Result<SchemaNodeId, SchemaError> {
        self.push_node(SchemaNode::new(
            NodeKind::Not,
            SchemaType::ANY_JSON,
            inner.0,
            0,
        ))
    }
    /// Appends a normalized pattern to [`Self::regex_specs`] and returns its `u32` handle.
    pub fn push_regex(&mut self, pat: NormalizedPattern) -> Result<u32, SchemaError> {
        let id = to_u32(self.regex_specs.len(), "regex_specs overflow")?;
        self.regex_specs.push(pat);
        Ok(id)
    }
    /// Returns a reference to node `id`, or `None` if out of bounds.
    #[must_use]
    pub fn node(&self, id: SchemaNodeId) -> Option<&SchemaNode> {
        self.nodes.get(id.index()?)
    }
    /// Follows up to 64 chained [`NodeKind::StaticRef`] indirections to the target node.
    #[inline]
    #[must_use]
    pub(crate) fn deref_static(&self, mut id: SchemaNodeId) -> SchemaNodeId {
        for _ in 0..64 {
            match self.node(id) {
                Some(n) if n.kind == NodeKind::StaticRef => id = SchemaNodeId(n.payload_a),
                _ => break,
            }
        }
        id
    }
    /// Returns the child [`SchemaNodeId`] slice referenced by `node.payload_a..payload_a+payload_b`.
    #[inline]
    #[must_use]
    pub(crate) fn node_list(&self, node: SchemaNode) -> &[SchemaNodeId] {
        let s = node.payload_a as usize;
        self.node_lists
            .get(s..s.saturating_add(node.payload_b as usize))
            .unwrap_or(&[])
    }
    /// Returns the execution tier assigned to node `id`.
    #[must_use]
    pub fn node_tier(&self, id: SchemaNodeId) -> ExecTier {
        self.node(id).map_or(ExecTier::Tier1Stream, |n| n.tier)
    }
    /// Returns the highest execution tier required across the entire compiled schema.
    #[must_use]
    pub fn max_tier(&self) -> ExecTier {
        self.nodes
            .iter()
            .map(|n| n.tier)
            .max()
            .unwrap_or(ExecTier::Tier1Stream)
    }
    /// Returns the `prefixItems` slice of an [`ArraySpec`].
    #[must_use]
    pub fn prefix_items(&self, arr: &ArraySpec) -> &[SchemaNodeId] {
        slice_range(
            &self.node_lists,
            arr.prefix_items_start,
            arr.prefix_items_len as usize,
        )
    }
    /// Returns the packed required-property `u64` bitset words for an [`ObjectSpec`].
    #[must_use]
    pub fn required_bitset(&self, obj: &ObjectSpec) -> &[u64] {
        slice_range(
            &self.u64_pool,
            obj.required_bitset_start,
            usize::from(obj.required_bitset_words),
        )
    }
    /// Returns the packed `dependentRequired` `u64` bitset words for a [`DepRequiredEntry`].
    #[must_use]
    pub fn dep_required_bitset(&self, dep: &DepRequiredEntry) -> &[u64] {
        slice_range(
            &self.u64_pool,
            dep.req_mask_offset,
            usize::from(dep.req_mask_words),
        )
    }
    /// Returns the frozen typed [`Constraint`] view for node `id`.
    #[must_use]
    pub fn constraint(&self, id: SchemaNodeId) -> Constraint<'_> {
        let Some(n) = self.node(id) else {
            return Constraint::False;
        };
        let (a, b) = (n.payload_a as usize, n.payload_b as usize);
        let nl = || self.node_lists.get(a..a.saturating_add(b)).unwrap_or(&[]);
        macro_rules! get {
            ($v:expr, $c:path) => {
                $v.get(a).map_or(Constraint::False, $c)
            };
        }
        match n.kind {
            NodeKind::True => Constraint::True,
            NodeKind::False => Constraint::False,
            NodeKind::TypeGuard => Constraint::TypeOnly(n.types),
            NodeKind::Const => get!(self.literals, Constraint::Const),
            NodeKind::Enum => self
                .literal_sets
                .get(a)
                .and_then(|&(s, l)| {
                    self.literals
                        .get(s as usize..(s as usize).saturating_add(l as usize))
                })
                .map_or(Constraint::Enum(&[]), Constraint::Enum),
            NodeKind::Numeric => get!(self.num_specs, Constraint::Numeric),
            NodeKind::String => get!(self.str_specs, Constraint::String),
            NodeKind::Binary => get!(self.bin_specs, Constraint::Binary),
            NodeKind::Object => get!(self.obj_specs, Constraint::Object),
            NodeKind::Array => get!(self.arr_specs, Constraint::Array),
            NodeKind::AllOf => Constraint::AllOf(nl()),
            NodeKind::AnyOf => Constraint::AnyOf(nl()),
            NodeKind::OneOf => Constraint::OneOf(nl()),
            NodeKind::Not => Constraint::Not(SchemaNodeId(n.payload_a)),
            NodeKind::IfThenElse => {
                self.cond_specs
                    .get(a)
                    .map_or(Constraint::True, |c| Constraint::IfThenElse {
                        cond: c.cond,
                        then_id: c.then_branch,
                        else_id: c.else_branch,
                    })
            }
            NodeKind::StaticRef => Constraint::StaticRef {
                target: SchemaNodeId(n.payload_a),
                resource: (n.payload_b != u32::MAX).then_some(n.payload_b),
            },
            NodeKind::DynamicRef => {
                self.dyn_refs
                    .get(a)
                    .map_or(Constraint::False, |d| Constraint::DynamicRef {
                        init_res: d.init_res,
                        fallback: d.fallback,
                        anchor: d.anchor,
                        bookended: d.bookended,
                    })
            }
            NodeKind::XsdElement => get!(self.xsd_elems, Constraint::XsdElement),
            NodeKind::XsdComplex => get!(self.xsd_complex, Constraint::XsdComplex),
            NodeKind::XsdSimple => get!(self.xsd_simple, Constraint::XsdSimple),
            NodeKind::OpaqueCheck => Constraint::OpaqueCheck {
                sql: SymbolId(n.payload_a),
            },
        }
    }
    /// Finalizes the schema IR: sorts lookup tables, packs required/dependent bitsets, runs
    /// peephole scalar fusion, compiles regex DFAs, and classifies execution tiers via Tarjan SCC.
    pub fn compile(&mut self) -> Result<(), SchemaError> {
        self.sort_and_pack_tables()?;
        self.peephole_fuse();
        for pat in &mut self.regex_specs {
            pat.compile_automaton()?;
        }
        self.classify_tiers_tarjan();
        self.compiled = true;
        Ok(())
    }
    fn sort_and_pack_tables(&mut self) -> Result<(), SchemaError> {
        const MAX_U64_POOL_WORDS: usize = 1 << 20;
        const MAX_BIT_SLOTS: usize = (u16::MAX as usize) - 1;
        self.u64_pool.clear();
        for res in &mut self.resources {
            res.static_anchors.sort_by_key(|&(s, _)| s);
            res.static_anchors.dedup_by_key(|e| e.0);
            res.dynamic_anchors.sort_by_key(|&(s, _)| s);
            res.dynamic_anchors.dedup_by_key(|e| e.0);
        }
        for cx in &mut self.xsd_complex {
            cx.attrs.sort_by_key(|a| a.qname);
        }
        for obj in &mut self.obj_specs {
            obj.props.sort_by_key(|p| p.name);
            obj.required.sort();
            obj.required.dedup();
            if obj.props.len() > MAX_BIT_SLOTS {
                return Err(SchemaError::LimitExceeded {
                    limit: "max object properties (65534)",
                });
            }
            let mut slot_map: BTreeMap<SymbolId, u16> = BTreeMap::new();
            for (idx, prop) in obj.props.iter_mut().enumerate() {
                prop.bit_slot = idx as u16;
                slot_map.insert(prop.name, prop.bit_slot);
            }
            let mut next_slot = obj.props.len();
            for &req in obj
                .required
                .iter()
                .chain(obj.dep_required.iter().flat_map(|d| &d.required))
            {
                if let Entry::Vacant(e) = slot_map.entry(req) {
                    if next_slot >= u16::MAX as usize {
                        return Err(SchemaError::LimitExceeded {
                            limit: "max object property bitset slots (65534)",
                        });
                    }
                    e.insert(next_slot as u16);
                    next_slot += 1;
                }
            }
            let words = next_slot.div_ceil(64);
            let words_u16 = u16::try_from(words).map_err(|_| SchemaError::LimitExceeded {
                limit: "object bitset word count",
            })?;
            let pack = |pool: &mut Vec<u64>, syms: &[SymbolId]| -> Result<u32, SchemaError> {
                let new_len = pool
                    .len()
                    .checked_add(words)
                    .filter(|&n| n <= MAX_U64_POOL_WORDS)
                    .ok_or(SchemaError::LimitExceeded {
                        limit: "schema bitset pool cap",
                    })?;
                let start = to_u32(pool.len(), "u64_pool overflow")?;
                pool.try_reserve(words)
                    .map_err(|_| SchemaError::OutOfMemory)?;
                pool.resize(new_len, 0u64);
                for &sym in syms {
                    if let Some(&slot) = slot_map.get(&sym) {
                        pool[start as usize + usize::from(slot) / 64] |= 1u64 << (slot % 64);
                    }
                }
                Ok(start)
            };
            obj.required_bitset_start = pack(&mut self.u64_pool, &obj.required)?;
            obj.required_bitset_words = words_u16;
            obj.required_count = to_u32(obj.required.len(), "required count overflow")?;
            for dep in &mut obj.dep_required {
                dep.required.sort();
                dep.required.dedup();
                dep.trigger_slot = slot_map.get(&dep.trigger).copied().unwrap_or(u16::MAX);
                dep.req_mask_offset = pack(&mut self.u64_pool, &dep.required)?;
                dep.req_mask_words = words_u16;
            }
        }
        Ok(())
    }
    fn peephole_fuse(&mut self) {
        for idx in 0..self.nodes.len() {
            let node = self.nodes[idx];
            match node.kind {
                NodeKind::AnyOf if node.payload_b == 2 => {
                    let s = node.payload_a as usize;
                    if let Some(fused) = self.try_fuse_nullable(
                        self.node_lists[s],
                        self.node_lists[s + 1],
                        node.flags,
                    ) {
                        self.nodes[idx] = fused;
                    }
                }
                NodeKind::AllOf => {
                    let (s, len) = (node.payload_a as usize, node.payload_b as usize);
                    if len == 0 {
                        self.nodes[idx] = SchemaNode::new(NodeKind::True, SchemaType::ANY, 0, 0)
                            .with_flags(node.flags);
                        continue;
                    }
                    let children: Vec<SchemaNodeId> = self.node_lists[s..s + len].to_vec();
                    if children
                        .iter()
                        .any(|&c| self.node(c).is_some_and(|n| n.kind == NodeKind::False))
                    {
                        self.nodes[idx] = SchemaNode::new(NodeKind::False, SchemaType::EMPTY, 0, 0)
                            .with_flags(node.flags);
                    } else if let Some(fused) = self.try_fuse_all_of(&children, node.flags) {
                        self.nodes[idx] = fused;
                    }
                }
                _ => {}
            }
        }
    }
    fn try_fuse_nullable(
        &self,
        a_id: SchemaNodeId,
        b_id: SchemaNodeId,
        flags: u32,
    ) -> Option<SchemaNode> {
        let (a, b) = (*self.node(a_id)?, *self.node(b_id)?);
        let is_null = |n: SchemaNode| n.kind == NodeKind::TypeGuard && n.types == SchemaType::NULL;
        let is_scalar = |n: SchemaNode| {
            matches!(
                n.kind,
                NodeKind::TypeGuard | NodeKind::Numeric | NodeKind::String | NodeKind::Binary
            ) && !n.types.intersects(SchemaType::NULL)
        };
        let sc = if is_null(a) && is_scalar(b) {
            b
        } else if is_null(b) && is_scalar(a) {
            a
        } else {
            return None;
        };
        Some(
            SchemaNode::new(
                sc.kind,
                sc.types.union(SchemaType::NULL),
                sc.payload_a,
                sc.payload_b,
            )
            .with_flags(sc.flags | flags),
        )
    }
    fn try_fuse_all_of(
        &mut self,
        children: &[SchemaNodeId],
        parent_flags: u32,
    ) -> Option<SchemaNode> {
        let (mut types, mut flags) = (SchemaType::ANY, parent_flags);
        let (mut num_acc, mut str_cand, mut str_cnt): (Option<NumSpec>, Option<(u32, u32)>, usize) =
            (None, None, 0);
        for &cid in children {
            let cn = *self.node(cid)?;
            flags |= cn.flags;
            match cn.kind {
                NodeKind::True => {}
                NodeKind::TypeGuard => types = types.intersect(cn.types),
                NodeKind::Numeric => {
                    types = types.intersect(cn.types);
                    let spec = self.num_specs.get(cn.payload_a as usize)?.clone();
                    match &mut num_acc {
                        None => num_acc = Some(spec),
                        Some(acc) => {
                            if !merge_num_spec(acc, &spec) {
                                return None;
                            }
                        }
                    }
                }
                NodeKind::String => {
                    types = types.intersect(cn.types);
                    str_cnt += 1;
                    str_cand = Some((cn.payload_a, cn.payload_b));
                }
                _ => return None,
            }
        }
        if types.is_empty() {
            return Some(
                SchemaNode::new(NodeKind::False, SchemaType::EMPTY, 0, 0).with_flags(flags),
            );
        }
        if num_acc.is_some()
            && str_cnt > 0
            && types.intersects(SchemaType::JSON_NUM)
            && types.intersects(SchemaType::STRING)
        {
            return None;
        }
        if let Some(ref acc) = num_acc
            && types.intersects(SchemaType::JSON_NUM)
            && str_cnt == 0
        {
            if is_num_spec_empty(acc) {
                return types.without(SchemaType::JSON_NUM).is_empty().then_some(
                    SchemaNode::new(NodeKind::False, SchemaType::EMPTY, 0, 0).with_flags(flags),
                );
            }
            let id = u32::try_from(self.num_specs.len()).ok()?;
            self.num_specs.push(acc.clone());
            return Some(SchemaNode::new(NodeKind::Numeric, types, id, 0).with_flags(flags));
        }
        if str_cnt == 1
            && num_acc.is_none()
            && let Some((pa, pb)) = str_cand
        {
            return Some(SchemaNode::new(NodeKind::String, types, pa, pb).with_flags(flags));
        }
        (num_acc.is_none() && str_cnt == 0)
            .then_some(SchemaNode::new(NodeKind::TypeGuard, types, 0, 0).with_flags(flags))
    }
    /// Iterative O(|V| + |E|) Tarjan SCC classifier assigning [`ExecTier`] bottom-up across the
    /// in-place applicator condensation DAG (never propagating upward across property/item edges).
    fn classify_tiers_tarjan(&mut self) {
        let n = self.nodes.len();
        if n == 0 {
            return;
        }
        let has_dyn = !self.dyn_refs.is_empty();
        let regex_needs_t2 = |rid: u32| {
            self.regex_specs.get(rid as usize).is_some_and(|p| {
                matches!(
                    p.capability,
                    RegexCapability::NonRegular | RegexCapability::PikeVmOnly
                )
            })
        };
        let is_composite =
            |lit: &SchemaLiteral| matches!(lit, SchemaLiteral::Array(_) | SchemaLiteral::Object(_));
        let mut intrinsic = vec![ExecTier::Tier1Stream; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, node) in self.nodes.iter().enumerate() {
            let mut t = match node.kind {
                NodeKind::DynamicRef => ExecTier::Tier3Dynamic,
                NodeKind::String
                    if self.str_specs[node.payload_a as usize]
                        .regex_id
                        .is_some_and(regex_needs_t2) =>
                {
                    ExecTier::Tier2TapeVec
                }
                NodeKind::Const
                    if self
                        .literals
                        .get(node.payload_a as usize)
                        .is_some_and(is_composite) =>
                {
                    ExecTier::Tier2TapeVec
                }
                NodeKind::Enum
                    if self
                        .literal_sets
                        .get(node.payload_a as usize)
                        .is_some_and(|&(s, l)| {
                            slice_range(&self.literals, s, l as usize)
                                .iter()
                                .any(is_composite)
                        }) =>
                {
                    ExecTier::Tier2TapeVec
                }
                NodeKind::Object => {
                    let s = &self.obj_specs[node.payload_a as usize];
                    if s.unevaluated_props.is_some() {
                        ExecTier::Tier3Dynamic
                    } else if !s.dep_required.is_empty()
                        || !s.dep_schemas.is_empty()
                        || s.pattern_props.iter().any(|pp| regex_needs_t2(pp.regex_id))
                    {
                        ExecTier::Tier2TapeVec
                    } else {
                        ExecTier::Tier1Stream
                    }
                }
                NodeKind::Array => {
                    let s = &self.arr_specs[node.payload_a as usize];
                    if s.unevaluated_items.is_some() {
                        ExecTier::Tier3Dynamic
                    } else if s.unique_items {
                        ExecTier::Tier2TapeVec
                    } else {
                        ExecTier::Tier1Stream
                    }
                }
                NodeKind::AllOf
                | NodeKind::AnyOf
                | NodeKind::OneOf
                | NodeKind::Not
                | NodeKind::IfThenElse
                | NodeKind::OpaqueCheck
                | NodeKind::XsdElement
                | NodeKind::XsdComplex
                | NodeKind::XsdSimple => ExecTier::Tier2TapeVec,
                _ => ExecTier::Tier1Stream,
            };
            if has_dyn && (node.flags & node_flags::HAS_DYNAMIC_ANCHOR) != 0 {
                t = ExecTier::Tier3Dynamic;
            }
            intrinsic[i] = t;
            let mut push = |id: SchemaNodeId| {
                if let Some(ci) = id.index().filter(|&ci| ci < n) {
                    adj[i].push(ci);
                }
            };
            match node.kind {
                NodeKind::AllOf | NodeKind::AnyOf | NodeKind::OneOf => {
                    for &c in slice_range(&self.node_lists, node.payload_a, node.payload_b as usize)
                    {
                        push(c);
                    }
                }
                NodeKind::Not | NodeKind::StaticRef => push(SchemaNodeId(node.payload_a)),
                NodeKind::IfThenElse => {
                    if let Some(cs) = self.cond_specs.get(node.payload_a as usize) {
                        for id in [Some(cs.cond), cs.then_branch, cs.else_branch]
                            .into_iter()
                            .flatten()
                        {
                            push(id);
                        }
                    }
                }
                NodeKind::DynamicRef => {
                    if let Some(dr) = self.dyn_refs.get(node.payload_a as usize) {
                        push(dr.fallback);
                    }
                }
                _ => {}
            }
        }
        if has_dyn {
            for res in &self.resources {
                if !res.dynamic_anchors.is_empty()
                    && let Some(ri) = res.root_node.index().filter(|&ri| ri < n)
                {
                    intrinsic[ri] = ExecTier::Tier3Dynamic;
                }
            }
        }
        let (mut idx_of, mut low, mut on_stk) = (vec![u32::MAX; n], vec![0u32; n], vec![false; n]);
        let (mut tstk, mut cstk, mut scc_id) = (Vec::new(), Vec::new(), vec![0usize; n]);
        let (mut scc_tier, mut cur_idx) = (Vec::new(), 0u32);
        for start in 0..n {
            if idx_of[start] != u32::MAX {
                continue;
            }
            idx_of[start] = cur_idx;
            low[start] = cur_idx;
            cur_idx += 1;
            tstk.push(start);
            on_stk[start] = true;
            cstk.push((start, 0usize));
            while let Some((v, ne)) = cstk.last_mut() {
                let v = *v;
                if *ne < adj[v].len() {
                    let w = adj[v][*ne];
                    *ne += 1;
                    if idx_of[w] == u32::MAX {
                        idx_of[w] = cur_idx;
                        low[w] = cur_idx;
                        cur_idx += 1;
                        tstk.push(w);
                        on_stk[w] = true;
                        cstk.push((w, 0));
                    } else if on_stk[w] {
                        low[v] = low[v].min(idx_of[w]);
                    }
                } else {
                    cstk.pop();
                    if let Some(&(p, _)) = cstk.last() {
                        low[p] = low[p].min(low[v]);
                    }
                    if low[v] == idx_of[v] {
                        let cid = scc_tier.len();
                        let mut comp = Vec::new();
                        while let Some(w) = tstk.pop() {
                            on_stk[w] = false;
                            scc_id[w] = cid;
                            comp.push(w);
                            if w == v {
                                break;
                            }
                        }
                        let mut t = ExecTier::Tier1Stream;
                        for &u in &comp {
                            t = t.max(intrinsic[u]);
                            for &w in &adj[u] {
                                if scc_id[w] != cid {
                                    t = t.max(scc_tier[scc_id[w]]);
                                }
                            }
                        }
                        scc_tier.push(t);
                        for u in comp {
                            self.nodes[u].tier = t;
                        }
                    }
                }
            }
        }
    }
}
pub(crate) fn to_u32(len: usize, limit: &'static str) -> Result<u32, SchemaError> {
    u32::try_from(len).map_err(|_| SchemaError::LimitExceeded { limit })
}
fn merge_num_spec(acc: &mut NumSpec, other: &NumSpec) -> bool {
    if let Some(om) = other.min {
        match acc.min.map(|am| om.cmp_exact(am)) {
            None | Some(Ordering::Greater) => {
                acc.min = Some(om);
                acc.min_exclusive = other.min_exclusive;
            }
            Some(Ordering::Equal) => acc.min_exclusive |= other.min_exclusive,
            Some(Ordering::Less) => {}
        }
    }
    if let Some(om) = other.max {
        match acc.max.map(|am| om.cmp_exact(am)) {
            None | Some(Ordering::Less) => {
                acc.max = Some(om);
                acc.max_exclusive = other.max_exclusive;
            }
            Some(Ordering::Equal) => acc.max_exclusive |= other.max_exclusive,
            Some(Ordering::Greater) => {}
        }
    }
    if let Some(d) = other.max_total_digits {
        acc.max_total_digits = Some(acc.max_total_digits.map_or(d, |a| a.min(d)));
    }
    if let Some(d) = other.max_fraction_digits {
        acc.max_fraction_digits = Some(acc.max_fraction_digits.map_or(d, |a| a.min(d)));
    }
    match (acc.multiple_of, other.multiple_of) {
        (None, Some(m)) => acc.multiple_of = Some(m),
        (Some(a), Some(b)) if a.cmp_exact(b) != Ordering::Equal => {
            if b.is_multiple_of(a) == Some(true) {
                acc.multiple_of = Some(b);
            } else if a.is_multiple_of(b) != Some(true) {
                return false;
            }
        }
        _ => {}
    }
    true
}
fn is_num_spec_empty(spec: &NumSpec) -> bool {
    let (Some(lo), Some(hi)) = (spec.min, spec.max) else {
        return false;
    };
    match lo.cmp_exact(hi) {
        Ordering::Greater => true,
        Ordering::Equal => spec.min_exclusive || spec.max_exclusive,
        Ordering::Less => false,
    }
}
/// Source regex syntax dialect.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum RegexDialect {
    /// ECMA-262 regular expression (`pattern`, `patternProperties`).
    Ecma262 = 0,
    /// W3C XML Schema 1.0 regular expression (`xs:pattern`).
    Xsd10 = 1,
    /// RFC 9485 I-Regexp (delegated to `crate::engine::iregexp_syntax`).
    IRegexp = 2,
    /// SQL `LIKE` pattern.
    SqlLike = 3,
    /// Case-insensitive SQL `ILIKE` pattern.
    SqlILike = 4,
    /// SQL:1999 `SIMILAR TO` pattern.
    SqlSimilarTo = 5,
}
/// Compilation tier achieved for a [`NormalizedPattern`].
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum RegexCapability {
    /// Full anchored `dense::DFA` (usable for Tier 1 byte streaming and DFA product subsumption).
    AnchoredDfa = 0,
    /// Unanchored `dense::DFA` (`StartKind::Both`).
    UnanchoredDfa = 1,
    /// Exceeded dense DFA memory limit; backed by `PikeVM`.
    PikeVmOnly = 2,
    /// Contains lookaround or backreferences outside regular languages.
    NonRegular = 3,
}
/// Normalized and optionally compiled regex pattern stored in [`SchemaDoc::regex_specs`].
#[derive(Clone)]
pub struct NormalizedPattern {
    /// Original pattern text as authored in the schema.
    pub raw: String,
    /// Normalized `regex-automata` pattern string.
    pub normalized: String,
    /// Source regex dialect.
    pub dialect: RegexDialect,
    /// `true` when the pattern matches the entire string (`\A...\z`).
    pub anchored: bool,
    /// Regularity and DFA compilation capability.
    pub capability: RegexCapability,
    /// Compiled safe `dense::DFA` (zero `unsafe`, zero global state).
    pub dfa: Option<Arc<dense::DFA<Vec<u32>>>>,
    /// Fallback Thompson `PikeVM` when dense DFA exceeds [`MAX_REGEX_DFA_BYTES`].
    pub pikevm: Option<Arc<PikeVM>>,
}

impl fmt::Debug for NormalizedPattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NormalizedPattern")
            .field("raw", &self.raw)
            .field("normalized", &self.normalized)
            .field("dialect", &self.dialect)
            .field("anchored", &self.anchored)
            .field("capability", &self.capability)
            .field("has_dfa", &self.dfa.is_some())
            .field("has_pikevm", &self.pikevm.is_some())
            .finish()
    }
}

impl NormalizedPattern {
    fn uncompiled(
        raw: &str,
        normalized: String,
        dialect: RegexDialect,
        anchored: bool,
        capability: RegexCapability,
    ) -> Self {
        Self {
            raw: String::from(raw),
            normalized,
            dialect,
            anchored,
            capability,
            dfa: None,
            pikevm: None,
        }
    }
    /// Compiles the normalized pattern into a safe `dense::DFA` (falling back to `PikeVM`).
    pub fn compile_automaton(&mut self) -> Result<(), SchemaError> {
        if self.capability == RegexCapability::NonRegular
            || self.dfa.is_some()
            || self.pikevm.is_some()
        {
            return Ok(());
        }
        let dfa_cfg = dense::Config::new()
            .start_kind(if self.anchored {
                StartKind::Anchored
            } else {
                StartKind::Both
            })
            .match_kind(MatchKind::All)
            .dfa_size_limit(Some(MAX_REGEX_DFA_BYTES));
        let syn_cfg = syntax::Config::new().unicode(true).nest_limit(128);
        let th_cfg = thompson::Config::new().nfa_size_limit(Some(MAX_REGEX_NFA_BYTES));
        if let Ok(dfa) = dense::Builder::new()
            .configure(dfa_cfg)
            .syntax(syn_cfg)
            .thompson(th_cfg.clone())
            .build(&self.normalized)
        {
            self.dfa = Some(Arc::new(dfa));
            self.capability = if self.anchored {
                RegexCapability::AnchoredDfa
            } else {
                RegexCapability::UnanchoredDfa
            };
            return Ok(());
        }
        let vm = PikeVM::builder()
            .syntax(syn_cfg)
            .thompson(th_cfg)
            .build(&self.normalized)
            .map_err(|e| SchemaError::InvalidRegex {
                pattern: self.raw.clone(),
                message: format!("{e}"),
            })?;
        self.pikevm = Some(Arc::new(vm));
        self.capability = RegexCapability::PikeVmOnly;
        Ok(())
    }
}
/// Normalizes a pattern from `dialect` into a [`NormalizedPattern`] ready for `regex-automata`.
pub fn normalize_pattern(
    raw: &str,
    dialect: RegexDialect,
    sql_escape: Option<char>,
) -> Result<NormalizedPattern, SchemaError> {
    let anc = |norm| {
        NormalizedPattern::uncompiled(raw, norm, dialect, true, RegexCapability::AnchoredDfa)
    };
    match dialect {
        RegexDialect::IRegexp => {
            let body = crate::engine::iregexp_syntax::parse_iregexp(raw, true).map_err(|e| {
                SchemaError::InvalidRegex {
                    pattern: String::from(raw),
                    message: format!("invalid RFC 9485 I-Regexp: {e:?}"),
                }
            })?;
            Ok(anc(format!(r"\A(?:{body})\z")))
        }
        RegexDialect::Xsd10 => Ok(anc(format!(r"\A(?:{})\z", normalize_xsd10_regex(raw)?))),
        RegexDialect::Ecma262 => normalize_ecma262_regex(raw),
        RegexDialect::SqlLike => Ok(anc(normalize_sql_like(raw, sql_escape, false))),
        RegexDialect::SqlILike => Ok(anc(normalize_sql_like(raw, sql_escape, true))),
        RegexDialect::SqlSimilarTo => Ok(anc(normalize_sql_similar_to(raw, sql_escape)?)),
    }
}
const XML10_NAME_START: &str = r":A-Z_a-z\u{C0}-\u{D6}\u{D8}-\u{F6}\u{F8}-\u{2FF}\u{370}-\u{37D}\u{37F}-\u{1FFF}\u{200C}-\u{200D}\u{2070}-\u{218F}\u{2C00}-\u{2FEF}\u{3001}-\u{D7FF}\u{F900}-\u{FDCF}\u{FDF0}-\u{FFFD}\u{10000}-\u{EFFFF}";
const XML10_NAME_CONT: &str = r"\-.0-9\u{B7}\u{0300}-\u{036F}\u{203F}-\u{2040}";
const ECMA_WS_CLASS: &str = r" \t\n\r\x0B\x0C\u{00A0}\u{2028}\u{2029}\u{FEFF}\p{Zs}";
fn normalize_xsd10_regex(raw: &str) -> Result<String, SchemaError> {
    let mut p = XsdRegexParser {
        src: raw,
        pos: 0,
        depth: 0,
    };
    let out = p.parse_expr(false)?;
    if p.pos != p.src.len() {
        return Err(p.err("unexpected trailing character in XSD regex"));
    }
    Ok(out)
}
struct XsdRegexParser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
}

impl XsdRegexParser<'_> {
    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }
    fn next_ch(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        Some(c)
    }
    fn err(&self, msg: &str) -> SchemaError {
        SchemaError::InvalidRegex {
            pattern: String::from(self.src),
            message: String::from(msg),
        }
    }
    fn parse_expr(&mut self, in_group: bool) -> Result<String, SchemaError> {
        let mut out = String::new();
        while let Some(c) = self.peek() {
            match c {
                ')' if in_group => break,
                ')' => return Err(self.err("unmatched ')'")),
                '(' => {
                    if self.depth >= 64 {
                        return Err(self.err("regex group nesting depth exceeded"));
                    }
                    self.next_ch();
                    self.depth += 1;
                    out.push_str("(?:");
                    out.push_str(&self.parse_expr(true)?);
                    self.depth -= 1;
                    if self.next_ch() != Some(')') {
                        return Err(self.err("unclosed '('"));
                    }
                    out.push(')');
                }
                '[' => out.push_str(&self.parse_char_class()?),
                '.' => {
                    self.next_ch();
                    out.push_str(r"[^\r\n]");
                }
                '^' | '$' => {
                    self.next_ch();
                    out.push('\\');
                    out.push(c);
                }
                '\\' => self.emit_escape(&mut out, false)?,
                _ => {
                    self.next_ch();
                    out.push(c);
                }
            }
        }
        Ok(out)
    }
    /// Rewrites XSD `[G-[C]]` -> `[[G]--[C]]` and `[^G-[C]]` -> `[[^G]--[C]]` so negation binds before subtraction.
    fn parse_char_class(&mut self) -> Result<String, SchemaError> {
        if self.depth >= 64 || self.next_ch() != Some('[') {
            return Err(self.err("invalid or deeply nested '['"));
        }
        self.depth += 1;
        let negated = self.peek() == Some('^');
        if negated {
            self.next_ch();
        }
        let (mut base, mut subtracted) = (String::new(), None);
        while let Some(c) = self.peek() {
            if c == ']' {
                self.next_ch();
                self.depth -= 1;
                let inner = if negated {
                    format!("[^{base}]")
                } else {
                    format!("[{base}]")
                };
                return Ok(match subtracted {
                    Some(sub) => format!("[{inner}--{sub}]"),
                    None => inner,
                });
            }
            if c == '-' && self.src[self.pos + 1..].starts_with('[') {
                self.next_ch();
                subtracted = Some(self.parse_char_class()?);
                if self.peek() != Some(']') {
                    return Err(self.err("expected ']' after character class subtraction"));
                }
                continue;
            }
            if c == '\\' {
                self.emit_escape(&mut base, true)?;
            } else {
                self.next_ch();
                if matches!(c, '[' | '&' | '~') {
                    base.push('\\');
                }
                base.push(c);
            }
        }
        Err(self.err("unclosed '['"))
    }
    fn emit_escape(&mut self, out: &mut String, in_class: bool) -> Result<(), SchemaError> {
        self.next_ch();
        let c = self
            .next_ch()
            .ok_or_else(|| self.err("trailing backslash"))?;
        let lit = match c {
            'n' | 'r' | 't' | '\\' | '|' | '.' | '-' | '^' | '?' | '*' | '+' | '{' | '}' | '('
            | ')' | '[' | ']' => {
                out.push('\\');
                out.push(c);
                return Ok(());
            }
            'd' => r"\p{Nd}",
            'D' => r"\P{Nd}",
            'w' => r"[^\p{P}\p{Z}\p{C}]",
            'W' => r"[\p{P}\p{Z}\p{C}]",
            's' | 'S' | 'i' | 'I' | 'c' | 'C' => {
                let neg = c.is_ascii_uppercase();
                let (a, b) = match c.to_ascii_lowercase() {
                    's' => (r" \t\r\n", ""),
                    'i' => (XML10_NAME_START, ""),
                    _ => (XML10_NAME_START, XML10_NAME_CONT),
                };
                let _ = if !neg && in_class {
                    write!(out, "{a}{b}")
                } else {
                    write!(out, "[{}{a}{b}]", if neg { "^" } else { "" })
                };
                return Ok(());
            }
            'p' | 'P' => {
                if self.next_ch() != Some('{') {
                    return Err(self.err("expected '{' after \\p or \\P"));
                }
                let start = self.pos;
                while self.peek().is_some_and(|ch| ch != '}') {
                    self.next_ch();
                }
                let name = &self.src[start..self.pos];
                if self.next_ch() != Some('}') {
                    return Err(self.err("unclosed Unicode property escape"));
                }
                let _ = match xsd_unicode_block_range(name) {
                    Some(r) => write!(out, "[{}{r}]", if c == 'P' { "^" } else { "" }),
                    None => write!(out, "\\{c}{{{name}}}"),
                };
                return Ok(());
            }
            _ => return Err(self.err("unsupported XSD regex escape")),
        };
        out.push_str(lit);
        Ok(())
    }
}
const XSD_UNICODE_BLOCKS: &[(&str, &str)] = &[
    ("IsBasicLatin", r"\u{0000}-\u{007F}"),
    ("IsLatin-1Supplement", r"\u{0080}-\u{00FF}"),
    ("IsLatinExtended-A", r"\u{0100}-\u{017F}"),
    ("IsLatinExtended-B", r"\u{0180}-\u{024F}"),
    ("IsGreek", r"\u{0370}-\u{03FF}"),
    ("IsGreekandCoptic", r"\u{0370}-\u{03FF}"),
    ("IsCyrillic", r"\u{0400}-\u{04FF}"),
    ("IsHebrew", r"\u{0590}-\u{05FF}"),
    ("IsArabic", r"\u{0600}-\u{06FF}"),
    ("IsGeneralPunctuation", r"\u{2000}-\u{206F}"),
    ("IsCurrencySymbols", r"\u{20A0}-\u{20CF}"),
    ("IsArrows", r"\u{2190}-\u{21FF}"),
    ("IsMathematicalOperators", r"\u{2200}-\u{22FF}"),
    ("IsHiragana", r"\u{3040}-\u{309F}"),
    ("IsKatakana", r"\u{30A0}-\u{30FF}"),
    ("IsCJKUnifiedIdeographs", r"\u{4E00}-\u{9FFF}"),
];
fn xsd_unicode_block_range(name: &str) -> Option<&'static str> {
    XSD_UNICODE_BLOCKS
        .iter()
        .find(|&&(k, _)| k == name)
        .map(|&(_, v)| v)
}
#[derive(Copy, Clone, PartialEq, Eq)]
enum ClsState {
    Start,
    Atom,
    AfterDash,
}
impl ClsState {
    fn on_atom(self) -> Self {
        if self == Self::AfterDash {
            Self::Start
        } else {
            Self::Atom
        }
    }
    fn emit_class_char(&mut self, out: &mut String, c: char, next: Option<char>, esc_bs: bool) {
        if c == '-' {
            if *self == Self::Atom && next.is_some_and(|nc| nc != ']') {
                out.push('-');
                *self = Self::AfterDash;
            } else {
                out.push_str(r"\-");
                *self = self.on_atom();
            }
        } else {
            if matches!(c, '[' | '&' | '~') || (esc_bs && c == '\\') {
                out.push('\\');
            }
            out.push(c);
            *self = self.on_atom();
        }
    }
}
fn normalize_ecma262_regex(raw: &str) -> Result<NormalizedPattern, SchemaError> {
    let chars: Vec<char> = raw.chars().collect();
    let non_reg = || {
        Ok(NormalizedPattern::uncompiled(
            raw,
            String::from(raw),
            RegexDialect::Ecma262,
            false,
            RegexCapability::NonRegular,
        ))
    };
    let (mut in_cls, mut depth, mut has_top_alt, mut i) = (false, 0usize, false, 0usize);
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' {
            if !in_cls
                && let Some(&nx) = chars.get(i + 1)
                && ((nx.is_ascii_digit() && nx != '0')
                    || (nx == 'k' && chars.get(i + 2) == Some(&'<')))
            {
                return non_reg();
            }
            i += 2;
            continue;
        }
        if in_cls {
            in_cls = c != ']';
        } else if c == '[' {
            in_cls = true;
        } else if c == '(' {
            depth += 1;
            if chars.get(i + 1) == Some(&'?')
                && (matches!(chars.get(i + 2), Some('=' | '!'))
                    || (chars.get(i + 2) == Some(&'<')
                        && matches!(chars.get(i + 3), Some('=' | '!'))))
            {
                return non_reg();
            }
        } else if c == ')' {
            depth = depth.saturating_sub(1);
        } else if c == '|' && depth == 0 {
            has_top_alt = true;
        }
        i += 1;
    }
    let ends_dollar = chars.last() == Some(&'$')
        && chars[..chars.len() - 1]
            .iter()
            .rev()
            .take_while(|&&c| c == '\\')
            .count()
            % 2
            == 0;
    let anchored = !has_top_alt && chars.first() == Some(&'^') && ends_dollar && chars.len() >= 2;
    let slice = if anchored {
        &chars[1..chars.len() - 1]
    } else {
        &chars[..]
    };
    let mut out = String::with_capacity(raw.len() + 16);
    if anchored {
        out.push_str(r"\A(?:");
    }
    in_cls = false;
    let (mut cls_st, mut k) = (ClsState::Start, 0usize);
    while k < slice.len() {
        let c = slice[k];
        if c == '\\'
            && let Some(&nx) = slice.get(k + 1)
        {
            match nx {
                'd' | 'D' | 'w' | 'W' | 's' | 'S' => {
                    match nx {
                        'd' => out.push_str(if in_cls { "0-9" } else { "[0-9]" }),
                        'D' => out.push_str("[^0-9]"),
                        'w' => out.push_str(if in_cls { "A-Za-z0-9_" } else { "[A-Za-z0-9_]" }),
                        'W' => out.push_str("[^A-Za-z0-9_]"),
                        's' => {
                            if !in_cls {
                                out.push('[');
                            }
                            out.push_str(ECMA_WS_CLASS);
                            if !in_cls {
                                out.push(']');
                            }
                        }
                        _ => {
                            let _ = write!(out, "[^{ECMA_WS_CLASS}]");
                        }
                    }
                    cls_st = ClsState::Start;
                }
                '0' if !slice.get(k + 2).is_some_and(char::is_ascii_digit) => {
                    out.push_str(r"\x00");
                    cls_st = cls_st.on_atom();
                }
                '/' => {
                    out.push('/');
                    cls_st = cls_st.on_atom();
                }
                'u' if slice.get(k + 2) == Some(&'{') => {
                    out.push_str(r"\u{");
                    k += 3;
                    while k < slice.len() && slice[k] != '}' {
                        out.push(slice[k]);
                        k += 1;
                    }
                    if k < slice.len() {
                        out.push('}');
                        k += 1;
                    }
                    cls_st = cls_st.on_atom();
                    continue;
                }
                'u' if k + 5 < slice.len()
                    && slice[k + 2..k + 6].iter().all(char::is_ascii_hexdigit) =>
                {
                    out.push_str(r"\u{");
                    out.extend(&slice[k + 2..k + 6]);
                    out.push('}');
                    cls_st = cls_st.on_atom();
                    k += 6;
                    continue;
                }
                _ => {
                    out.push('\\');
                    out.push(nx);
                    cls_st = cls_st.on_atom();
                }
            }
            k += 2;
            continue;
        }
        if !in_cls && c == '[' {
            if slice.get(k + 1) == Some(&']') {
                out.push_str(r"[^\s\S]");
                k += 2;
                continue;
            }
            if slice.get(k + 1) == Some(&'^') && slice.get(k + 2) == Some(&']') {
                out.push_str(r"[\s\S]");
                k += 3;
                continue;
            }
            in_cls = true;
            cls_st = ClsState::Start;
            out.push('[');
            k += 1;
            if slice.get(k) == Some(&'^') {
                out.push('^');
                k += 1;
            }
            continue;
        }
        if in_cls {
            if c == ']' {
                in_cls = false;
                out.push(']');
            } else {
                cls_st.emit_class_char(&mut out, c, slice.get(k + 1).copied(), false);
            }
            k += 1;
            continue;
        }
        match c {
            '^' => out.push_str(r"\A"),
            '$' => out.push_str(r"\z"),
            '.' => out.push_str(r"[^\n\r\u{2028}\u{2029}]"),
            _ => out.push(c),
        }
        k += 1;
    }
    if anchored {
        out.push_str(r")\z");
    }
    let cap = if anchored {
        RegexCapability::AnchoredDfa
    } else {
        RegexCapability::UnanchoredDfa
    };
    Ok(NormalizedPattern::uncompiled(
        raw,
        out,
        RegexDialect::Ecma262,
        anchored,
        cap,
    ))
}
fn push_escaped_regex_literal(out: &mut String, c: char) {
    if matches!(
        c,
        '\\' | '.'
            | '+'
            | '*'
            | '?'
            | '('
            | ')'
            | '|'
            | '['
            | ']'
            | '{'
            | '}'
            | '^'
            | '$'
            | '#'
            | '-'
            | '&'
            | '~'
    ) {
        out.push('\\');
    }
    out.push(c);
}
fn normalize_sql_like(raw: &str, escape: Option<char>, ci: bool) -> String {
    let mut out = String::from(if ci { r"\A(?i:(?:" } else { r"\A(?:" });
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if escape == Some(c) {
            if let Some(lit) = chars.next() {
                push_escaped_regex_literal(&mut out, lit);
            }
        } else if c == '%' {
            out.push_str("(?s:.*)");
        } else if c == '_' {
            out.push_str("(?s:.)");
        } else {
            push_escaped_regex_literal(&mut out, c);
        }
    }
    out.push_str(if ci { r"))\z" } else { r")\z" });
    out
}
fn normalize_sql_similar_to(raw: &str, escape: Option<char>) -> Result<String, SchemaError> {
    let mut out = String::from(r"\A(?:");
    let chars: Vec<char> = raw.chars().collect();
    let (mut in_class, mut cls_st, mut k) = (false, ClsState::Start, 0usize);
    while k < chars.len() {
        let c = chars[k];
        if escape == Some(c) {
            let Some(&lit) = chars.get(k + 1) else {
                return Err(SchemaError::InvalidRegex {
                    pattern: String::from(raw),
                    message: String::from("trailing escape in SQL SIMILAR TO pattern"),
                });
            };
            push_escaped_regex_literal(&mut out, lit);
            if in_class {
                cls_st = cls_st.on_atom();
            }
            k += 2;
            continue;
        }
        if in_class {
            if c == ']' {
                in_class = false;
                out.push(']');
            } else {
                cls_st.emit_class_char(&mut out, c, chars.get(k + 1).copied(), true);
            }
            k += 1;
            continue;
        }
        match c {
            '%' => out.push_str("(?s:.*)"),
            '_' => out.push_str("(?s:.)"),
            '[' => {
                in_class = true;
                cls_st = ClsState::Start;
                out.push('[');
                if chars.get(k + 1) == Some(&'^') {
                    out.push('^');
                    k += 1;
                }
            }
            '|' | '*' | '+' | '?' | '(' | ')' | '{' | '}' => out.push(c),
            '.' | '^' | '$' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            _ => out.push(c),
        }
        k += 1;
    }
    if in_class {
        return Err(SchemaError::InvalidRegex {
            pattern: String::from(raw),
            message: String::from("unclosed '[' in SQL SIMILAR TO pattern"),
        });
    }
    out.push_str(r")\z");
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    use regex_automata::dfa::Automaton;
    use regex_automata::{Anchored, Input};

    fn dfa_matches(pat: &NormalizedPattern, s: &str) -> bool {
        let dfa = pat.dfa.as_ref().expect("compiled dense DFA");
        let input = if pat.anchored {
            Input::new(s.as_bytes()).anchored(Anchored::Yes)
        } else {
            Input::new(s.as_bytes())
        };
        dfa.try_search_fwd(&input).unwrap().is_some()
    }

    #[test]
    fn decimal128_exact_parse_order_and_multiple_of() {
        let a = Decimal128::from_str_exact("1.00").unwrap();
        let b = Decimal128::from_str_exact("1").unwrap();
        assert_eq!(a, b);
        assert!(a.is_integer());
        assert_eq!(
            Decimal128::from_str_exact("1e2").unwrap(),
            Decimal128::from_i64(100)
        );
        assert_eq!(
            Decimal128::from_str_exact("-0.00").unwrap(),
            Decimal128::ZERO
        );
        let (p, q) = (
            Decimal128::from_str_exact("0.3").unwrap(),
            Decimal128::from_str_exact("0.1").unwrap(),
        );
        assert_eq!(p.is_multiple_of(q), Some(true));
        assert_eq!(
            Decimal128::from_str_exact("0.35")
                .unwrap()
                .is_multiple_of(q),
            Some(false)
        );
        assert!(
            Decimal128::from_str_exact("-1.5").unwrap()
                < Decimal128::from_str_exact("-1.25").unwrap()
        );
        assert_eq!(
            Decimal128::from_str_exact("12.340").unwrap().total_digits(),
            4
        );
        assert_eq!(
            Decimal128::from_str_exact("12.340")
                .unwrap()
                .fraction_digits(),
            2
        );
    }

    #[test]
    fn xsd10_char_class_negation_nested_subtraction_and_xml_names() {
        let mut pat = normalize_pattern("[^abc-[ad]]", RegexDialect::Xsd10, None).unwrap();
        assert_eq!(pat.normalized, r"\A(?:[[^abc]--[ad]])\z");
        pat.compile_automaton().unwrap();
        for ch in ["a", "b", "c", "d"] {
            assert!(!dfa_matches(&pat, ch));
        }
        assert!(dfa_matches(&pat, "e"));

        let mut nested = normalize_pattern("[a-z-[d-f-[e]]]", RegexDialect::Xsd10, None).unwrap();
        nested.compile_automaton().unwrap();
        assert!(dfa_matches(&nested, "e"));
        assert!(!dfa_matches(&nested, "d"));
        assert!(!dfa_matches(&nested, "f"));

        let mut name = normalize_pattern(r"\i\c*", RegexDialect::Xsd10, None).unwrap();
        name.compile_automaton().unwrap();
        assert!(dfa_matches(&name, "ns:tag-1.0"));
        assert!(!dfa_matches(&name, "1bad"));
    }

    #[test]
    fn regex_norm_all_dialects() {
        let mut ir = normalize_pattern("[a-z]+", RegexDialect::IRegexp, None).unwrap();
        ir.compile_automaton().unwrap();
        assert!(dfa_matches(&ir, "hello"));
        assert!(!dfa_matches(&ir, "hello1"));

        let mut ecma = normalize_pattern(r"^\d{3}-\w+$", RegexDialect::Ecma262, None).unwrap();
        assert!(ecma.anchored);
        ecma.compile_automaton().unwrap();
        assert!(dfa_matches(&ecma, "123-abc_9"));
        assert!(!dfa_matches(&ecma, "12-abc"));

        let nonreg = normalize_pattern(r"(?=foo)foobar", RegexDialect::Ecma262, None).unwrap();
        assert_eq!(nonreg.capability, RegexCapability::NonRegular);

        let mut like = normalize_pattern("foo_%!%", RegexDialect::SqlLike, Some('!')).unwrap();
        like.compile_automaton().unwrap();
        assert!(dfa_matches(&like, "fooXanything%"));
        assert!(!dfa_matches(&like, "foo%"));

        let mut ilike = normalize_pattern("abc%", RegexDialect::SqlILike, None).unwrap();
        ilike.compile_automaton().unwrap();
        assert!(dfa_matches(&ilike, "AbCdef"));

        let mut sim = normalize_pattern("(a|b)+_%", RegexDialect::SqlSimilarTo, None).unwrap();
        sim.compile_automaton().unwrap();
        assert!(dfa_matches(&sim, "abbaXrest"));
        assert!(!dfa_matches(&sim, "cX"));
    }

    #[test]
    fn tarjan_scc_tier_classification_cycles_and_peephole_fusion() {
        let mut doc = SchemaDoc::new(SchemaDialect::JsonDraft202012);
        let null_g = doc.push_type(SchemaType::NULL).unwrap();
        let num_node = doc
            .push_num(
                SchemaType::SEMANTIC_INT,
                NumSpec {
                    min: Some(Decimal128::ZERO),
                    ..NumSpec::default()
                },
            )
            .unwrap();
        let nullable_num = doc
            .push_list_node(NodeKind::AnyOf, SchemaType::ANY_JSON, &[null_g, num_node])
            .unwrap();

        // Cyclic StaticRef pair over Tier 1 nodes must stay Tier 1!
        let cyc_a = doc.push_true().unwrap();
        let cyc_b = doc
            .push_node(SchemaNode::new(
                NodeKind::StaticRef,
                SchemaType::ANY_JSON,
                cyc_a.0,
                u32::MAX,
            ))
            .unwrap();
        doc.nodes[cyc_a.0 as usize] =
            SchemaNode::new(NodeKind::StaticRef, SchemaType::ANY_JSON, cyc_b.0, u32::MAX);

        // Outer Tier 1 object holding a Tier 3 child property must STAY Tier 1!
        let dyn_idx = doc.dyn_refs.len() as u32;
        let anchor_sym = doc.intern("node");
        doc.dyn_refs.push(DynRefSpec {
            init_res: 0,
            fallback: nullable_num,
            anchor: anchor_sym,
            bookended: true,
        });
        let dyn_node = doc
            .push_node(SchemaNode::new(
                NodeKind::DynamicRef,
                SchemaType::ANY_JSON,
                dyn_idx,
                0,
            ))
            .unwrap();
        let (k_a, k_b) = (doc.intern("a"), doc.intern("b"));
        let obj_idx = doc.obj_specs.len() as u32;
        doc.obj_specs.push(ObjectSpec {
            props: vec![
                PropEntry {
                    name: k_b,
                    schema: dyn_node,
                    bit_slot: 0,
                },
                PropEntry {
                    name: k_a,
                    schema: nullable_num,
                    bit_slot: 0,
                },
            ],
            required: vec![k_a],
            ..ObjectSpec::default()
        });
        let root = doc
            .push_node(SchemaNode::new(
                NodeKind::Object,
                SchemaType::OBJECT,
                obj_idx,
                0,
            ))
            .unwrap();
        doc.root = root;
        doc.compile().unwrap();

        assert_eq!(doc.node(nullable_num).unwrap().kind, NodeKind::Numeric);
        assert!(
            doc.node(nullable_num)
                .unwrap()
                .types
                .contains(SchemaType::NULL)
        );
        assert_eq!(doc.node_tier(nullable_num), ExecTier::Tier1Stream);
        assert_eq!(doc.node_tier(cyc_a), ExecTier::Tier1Stream);
        assert_eq!(doc.node_tier(cyc_b), ExecTier::Tier1Stream);
        assert_eq!(doc.node_tier(dyn_node), ExecTier::Tier3Dynamic);
        assert_eq!(doc.node_tier(root), ExecTier::Tier1Stream);
        assert_eq!(doc.max_tier(), ExecTier::Tier3Dynamic);
    }

    #[test]
    fn decimal128_extreme_exponents_and_zero_folding_p0_9() {
        let tiny_one = format!("0.{}1e10001", "0".repeat(10_000));
        assert_eq!(
            Decimal128::from_str_exact(&tiny_one),
            Some(Decimal128::from_i64(1))
        );
        let big_one = format!("1{}e-10001", "0".repeat(10_001));
        assert_eq!(
            Decimal128::from_str_exact(&big_one),
            Some(Decimal128::from_i64(1))
        );
        assert_eq!(
            Decimal128::from_str_exact("0e99999999999999999999"),
            Some(Decimal128::ZERO)
        );
        assert_eq!(
            Decimal128::from_str_exact("-0.000e-99999999999999999999"),
            Some(Decimal128::ZERO)
        );
        assert_eq!(Decimal128::from_str_exact("1e99999999999999999999"), None);
        assert_eq!(Decimal128::from_str_exact("0e"), None);
        assert_eq!(Decimal128::from_str_exact("0e+"), None);
        // Normalized `a.scale > b.scale` is never a multiple.
        assert_eq!(
            Decimal128::from_str_exact("1.5")
                .unwrap()
                .is_multiple_of(Decimal128::from_i64(1)),
            Some(false)
        );
        // Out-of-invariant scale never panics in cmp_exact.
        let weird = Decimal128 {
            mantissa: 1,
            scale: 50,
        };
        assert_eq!(weird.cmp_exact(Decimal128::from_i64(1)), Ordering::Less);
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Safe-Rust 35k/65k limit-cap scale test; runs natively & under ASan.
    fn sort_and_pack_tables_caps_pool_and_property_slots_p0_5() {
        // Pool cap test: 2048 required keys (32 words) * 35_000 dep_required entries > 1M words cap.
        let mut doc = SchemaDoc::new(SchemaDialect::JsonDraft202012);
        let mut obj = ObjectSpec::default();
        let reqs: Vec<SymbolId> = (0..2048).map(|i| doc.intern(&format!("k{i}"))).collect();
        obj.required = reqs.clone();
        for i in 0..35_000usize {
            let trig = reqs[i % reqs.len()];
            obj.dep_required.push(DepRequiredEntry {
                trigger: trig,
                trigger_slot: u16::MAX,
                required: vec![reqs[0]],
                req_mask_offset: 0,
                req_mask_words: 0,
            });
        }
        doc.root = doc.push_obj(SchemaType::OBJECT, obj).unwrap();
        assert!(matches!(
            doc.compile(),
            Err(SchemaError::LimitExceeded { .. })
        ));

        // > 65_534 properties returns clean LimitExceeded instead of truncating bit_slot.
        let mut doc2 = SchemaDoc::new(SchemaDialect::JsonDraft202012);
        let t = doc2.push_true().unwrap();
        let mut obj2 = ObjectSpec::default();
        for i in 0..65_535usize {
            let name = doc2.intern(&format!("p{i}"));
            obj2.props.push(PropEntry {
                name,
                schema: t,
                bit_slot: 0,
            });
        }
        doc2.root = doc2.push_obj(SchemaType::OBJECT, obj2).unwrap();
        assert!(matches!(
            doc2.compile(),
            Err(SchemaError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn tier_classifier_promotes_res_root_nonreg_unique_and_composite_p1_10() {
        let mut doc = SchemaDoc::new(SchemaDialect::JsonDraft202012);
        let nr_rid = doc
            .push_regex(normalize_pattern(r"(?=a)ab", RegexDialect::Ecma262, None).unwrap())
            .unwrap();
        let str_nr = doc
            .push_str(
                SchemaType::STRING,
                StrSpec {
                    regex_id: Some(nr_rid),
                    ..StrSpec::default()
                },
            )
            .unwrap();
        let true_id = doc.push_true().unwrap();
        let pp_obj = doc
            .push_obj(
                SchemaType::OBJECT,
                ObjectSpec {
                    pattern_props: vec![PatternPropEntry {
                        regex_id: nr_rid,
                        schema: true_id,
                    }],
                    ..ObjectSpec::default()
                },
            )
            .unwrap();
        let uniq_arr = doc
            .push_arr(
                SchemaType::ARRAY,
                ArraySpec {
                    unique_items: true,
                    ..ArraySpec::default()
                },
                0,
            )
            .unwrap();
        let comp_const = doc
            .push_const(
                SchemaType::ARRAY,
                SchemaLiteral::Array(vec![SchemaLiteral::Number(Decimal128::from_i64(1))]),
            )
            .unwrap();
        let scalar_const = doc
            .push_const(
                SchemaType::STRING,
                SchemaLiteral::String(String::from("ok")),
            )
            .unwrap();
        let comp_enum = doc
            .push_enum(
                SchemaType::OBJECT,
                vec![SchemaLiteral::object(vec![(
                    String::from("a"),
                    SchemaLiteral::Bool(true),
                )])],
            )
            .unwrap();
        // Resource root with dynamic_anchors (even if root itself has no HAS_DYNAMIC_ANCHOR)
        // must be promoted to Tier3Dynamic when doc has dyn_refs.
        let anc_sym = doc.intern("n");
        let target = doc.push_type(SchemaType::STRING).unwrap();
        let dyn_ref = doc
            .push_dyn_ref(
                SchemaType::ANY_JSON,
                DynRefSpec {
                    init_res: 0,
                    fallback: target,
                    anchor: anc_sym,
                    bookended: true,
                },
            )
            .unwrap();
        let res_root = doc
            .push_node(
                SchemaNode::new(NodeKind::TypeGuard, SchemaType::OBJECT, 0, 0)
                    .with_flags(node_flags::IS_RESOURCE_ROOT),
            )
            .unwrap();
        let uri_sym = doc.intern("urn:test");
        doc.resources.push(ResourceScope {
            base_uri: uri_sym,
            root_node: res_root,
            static_anchors: vec![(anc_sym, target)],
            dynamic_anchors: vec![(anc_sym, target)],
        });
        doc.root = res_root;
        doc.compile().unwrap();

        assert_eq!(doc.node_tier(str_nr), ExecTier::Tier2TapeVec);
        assert_eq!(doc.node_tier(pp_obj), ExecTier::Tier2TapeVec);
        assert_eq!(doc.node_tier(uniq_arr), ExecTier::Tier2TapeVec);
        assert_eq!(doc.node_tier(comp_const), ExecTier::Tier2TapeVec);
        assert_eq!(doc.node_tier(scalar_const), ExecTier::Tier1Stream);
        assert_eq!(doc.node_tier(comp_enum), ExecTier::Tier2TapeVec);
        assert_eq!(doc.node_tier(dyn_ref), ExecTier::Tier3Dynamic);
        assert_eq!(doc.node_tier(res_root), ExecTier::Tier3Dynamic);
    }

    #[test]
    fn ecma262_and_sql_similar_to_normalization_fixes_p1_11_p1_12() {
        // ECMA-262 dot excludes \n, \r, \u{2028}, \u{2029}
        let mut dot = normalize_pattern("^.$", RegexDialect::Ecma262, None).unwrap();
        dot.compile_automaton().unwrap();
        assert!(dfa_matches(&dot, "a"));
        for lt in ["\n", "\r", "\u{2028}", "\u{2029}"] {
            assert!(!dfa_matches(&dot, lt), "dot must reject {lt:?}");
        }
        // ECMA-262 \s includes \u{2028}, \u{2029}
        let mut ws = normalize_pattern(r"^\s$", RegexDialect::Ecma262, None).unwrap();
        ws.compile_automaton().unwrap();
        assert!(dfa_matches(&ws, "\u{2028}"));
        assert!(dfa_matches(&ws, "\u{2029}"));
        // ECMA-262 char class escaping of [, &&, ~~, --, \0, [], [^]
        let mut lbr = normalize_pattern("^[a[b]$", RegexDialect::Ecma262, None).unwrap();
        lbr.compile_automaton().unwrap();
        assert!(dfa_matches(&lbr, "["));
        let mut amp = normalize_pattern("^[a&&b]$", RegexDialect::Ecma262, None).unwrap();
        amp.compile_automaton().unwrap();
        assert!(dfa_matches(&amp, "a"));
        assert!(dfa_matches(&amp, "&"));
        assert!(dfa_matches(&amp, "b"));
        let mut til = normalize_pattern("^[a~~b]$", RegexDialect::Ecma262, None).unwrap();
        til.compile_automaton().unwrap();
        assert!(dfa_matches(&til, "~"));
        let mut nul = normalize_pattern(r"^\0$", RegexDialect::Ecma262, None).unwrap();
        nul.compile_automaton().unwrap();
        assert!(dfa_matches(&nul, "\0"));
        let mut empty_cls = normalize_pattern("^[]$", RegexDialect::Ecma262, None).unwrap();
        empty_cls.compile_automaton().unwrap();
        assert!(!dfa_matches(&empty_cls, "a"));
        assert!(!dfa_matches(&empty_cls, ""));
        let mut any_cls = normalize_pattern("^[^]$", RegexDialect::Ecma262, None).unwrap();
        any_cls.compile_automaton().unwrap();
        assert!(dfa_matches(&any_cls, "\n"));
        assert!(dfa_matches(&any_cls, "x"));
        // [a--b] must NOT silently act as set difference (invalid range in ECMA-262)
        let mut bad_dash = normalize_pattern("^[a--b]$", RegexDialect::Ecma262, None).unwrap();
        assert!(bad_dash.compile_automaton().is_err());

        // SQL SIMILAR TO char-class escaping (P1-12)
        let mut sim_dash =
            normalize_pattern("[a!-z]", RegexDialect::SqlSimilarTo, Some('!')).unwrap();
        sim_dash.compile_automaton().unwrap();
        assert!(dfa_matches(&sim_dash, "a"));
        assert!(dfa_matches(&sim_dash, "-"));
        assert!(dfa_matches(&sim_dash, "z"));
        assert!(!dfa_matches(&sim_dash, "m"));

        let mut sim_ops =
            normalize_pattern(r"[a&&b~~c[d\e]", RegexDialect::SqlSimilarTo, None).unwrap();
        sim_ops.compile_automaton().unwrap();
        for ch in ["a", "&", "b", "~", "c", "[", "d", "\\", "e"] {
            assert!(dfa_matches(&sim_ops, ch), "SIMILAR TO must match {ch:?}");
        }
    }

    #[test]
    fn intern_qname_indexed_dedup_p1_20() {
        let mut doc = SchemaDoc::new(SchemaDialect::Xsd10);
        let mut ids = Vec::new();
        for i in 0..500 {
            ids.push(doc.intern_qname("urn:ns", &format!("e{i}")));
        }
        assert_eq!(doc.qnames.len(), 500);
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(doc.intern_qname("urn:ns", &format!("e{i}")), id);
        }
        assert_eq!(doc.qnames.len(), 500);
    }
}
