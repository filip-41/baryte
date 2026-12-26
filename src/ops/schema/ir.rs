//! Frozen arena-indexed Schema IR (`SchemaDoc`), `Decimal128`, Tarjan SCC `TierClassifier`,
//! peephole fusion, and cross-dialect regex normalization (`#![no_std] + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::{self, Write as _};

use regex_automata::dfa::{Automaton as _, StartKind, dense};
use regex_automata::nfa::thompson::{self, pikevm::PikeVM};
use regex_automata::util::primitives::StateID;
use regex_automata::util::{start, syntax};
use regex_automata::{Anchored, MatchKind};

use super::{SchemaDialect, SchemaError};

const MAX_REGEX_DFA_BYTES: usize = 256 * 1024;
const MAX_REGEX_NFA_BYTES: usize = 2 * 1024 * 1024;

macro_rules! id_newtype {
    ($(#[$meta:meta])* $vis:vis $name:ident) => {
        $(#[$meta])*
        #[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
        #[repr(transparent)]
        $vis struct $name(
            /// Raw 32-bit arena index.
            pub u32,
        );
        #[allow(dead_code)]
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
    /// 32-bit typed index into `SchemaDoc`'s node arena (`u32::MAX` is [`Self::NONE`]).
    pub SchemaNodeId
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
    pub SymbolId
);
id_newtype!(pub(crate) QNameId);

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

/// Cross-dialect value type bitmask (`LEX_INT` vs `MATH_INT` separates Draft-04 from Draft-07+).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(transparent)]
pub(crate) struct SchemaType(pub(crate) u16);

#[allow(dead_code)]
impl SchemaType {
    pub(crate) const EMPTY: Self = Self(0);
    pub(crate) const NULL: Self = Self(1 << 0);
    pub(crate) const BOOL: Self = Self(1 << 1);
    pub(crate) const LEX_INT: Self = Self(1 << 2);
    pub(crate) const MATH_INT: Self = Self(1 << 3);
    pub(crate) const NUMBER: Self = Self(1 << 4);
    pub(crate) const STRING: Self = Self(1 << 5);
    pub(crate) const ARRAY: Self = Self(1 << 6);
    pub(crate) const OBJECT: Self = Self(1 << 7);
    pub(crate) const XML_ELEM: Self = Self(1 << 8);
    pub(crate) const XML_ATTR: Self = Self(1 << 9);
    pub(crate) const BINARY: Self = Self(1 << 10);
    pub(crate) const SEMANTIC_INT: Self = Self(Self::LEX_INT.0 | Self::MATH_INT.0);
    pub(crate) const JSON_NUM: Self = Self(Self::LEX_INT.0 | Self::MATH_INT.0 | Self::NUMBER.0);
    pub(crate) const ANY_JSON: Self = Self(0x00FF);
    pub(crate) const ANY: Self = Self(0x07FF);
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.0 == 0
    }
    #[must_use]
    pub(crate) const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
    #[must_use]
    pub(crate) const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
    #[must_use]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    #[must_use]
    pub(crate) const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
    #[must_use]
    pub(crate) const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

#[allow(dead_code)]
pub(crate) mod node_flags {
    pub(crate) const HAS_META_ANNOT: u32 = 1 << 0;
    pub(crate) const CONTAINS_ANNOTATES: u32 = 1 << 1;
    pub(crate) const NILLABLE: u32 = 1 << 2;
    pub(crate) const FORMAT_ASSERT: u32 = 1 << 3;
    pub(crate) const UNIQUE_COLUMN: u32 = 1 << 4;
    pub(crate) const PRIMARY_KEY: u32 = 1 << 5;
    pub(crate) const IS_RESOURCE_ROOT: u32 = 1 << 6;
    pub(crate) const HAS_DYNAMIC_ANCHOR: u32 = 1 << 7;
    pub(crate) const SYNTH_ALL_OF: u32 = 1 << 8;
    pub(crate) const CAN_STREAM: u32 = 1 << 9;
    pub(crate) const IS_TRUE: u32 = 1 << 10;
    pub(crate) const UNCONSTRAINED_OBJ: u32 = 1 << 11;
    pub(crate) const UNCONSTRAINED_ARR: u32 = 1 << 12;
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
#[cfg_attr(not(feature = "fmt-xml"), allow(dead_code))]
pub(crate) enum NodeKind {
    True = 0,
    False = 1,
    TypeGuard = 2,
    Const = 3,
    Enum = 4,
    Numeric = 5,
    String = 6,
    Binary = 7,
    Object = 8,
    Array = 9,
    AllOf = 10,
    AnyOf = 11,
    OneOf = 12,
    Not = 13,
    IfThenElse = 14,
    StaticRef = 15,
    DynamicRef = 16,
    XsdElement = 17,
    XsdComplex = 18,
    XsdSimple = 19,
    OpaqueCheck = 20,
}

/// Exact 16-byte cache-aligned arena node (four nodes per 64-byte cache line).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct SchemaNode {
    pub(crate) kind: NodeKind,
    /// Assigned execution tier (populated by [`SchemaDoc::compile`]).
    pub tier: ExecTier,
    pub(crate) types: SchemaType,
    pub(crate) flags: u32,
    pub(crate) payload_a: u32,
    pub(crate) payload_b: u32,
}

impl SchemaNode {
    #[must_use]
    pub(crate) const fn new(
        kind: NodeKind,
        types: SchemaType,
        payload_a: u32,
        payload_b: u32,
    ) -> Self {
        Self {
            kind,
            tier: ExecTier::Tier1Stream,
            types,
            flags: 0,
            payload_a,
            payload_b,
        }
    }
    #[must_use]
    pub(crate) const fn with_flags(mut self, flags: u32) -> Self {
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
    let (mut r, mut i) = (hi % d, 128u32);
    while i > 0 {
        i -= 1;
        let shifted = if r >= d - r { r - (d - r) } else { r + r };
        let next = shifted + ((lo >> i) & 1);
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
        Self::from_i128(v as i128)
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
        let (mant_str, exp, exp_ovf) = match s.find(['e', 'E']) {
            Some(pos) => {
                let eb = &s.as_bytes()[pos + 1..];
                let (eneg, es) = match *eb.first()? {
                    b'-' => (true, 1),
                    b'+' => (false, 1),
                    _ => (false, 0),
                };
                if es >= eb.len() || !eb[es..].iter().all(u8::is_ascii_digit) {
                    return None;
                }
                let (mut ev, mut ovf) = (0i128, false);
                for &b in &eb[es..] {
                    if ev > i128::MAX / 20 {
                        ovf = true;
                    } else {
                        ev = ev * 10 + i128::from(b - b'0');
                    }
                }
                (&s[..pos], if eneg { -ev } else { ev }, ovf)
            }
            None => (s, 0, false),
        };
        let bytes = mant_str.as_bytes();
        let (neg, start) = match *bytes.first()? {
            b'-' => (true, 1),
            b'+' => (false, 1),
            _ => (false, 0),
        };
        let (mut dot, mut dig, mut frac, mut mag, mut tz) = (false, false, 0i128, 0u128, 0i128);
        for &b in &bytes[start..] {
            match b {
                b'0'..=b'9' => {
                    dig = true;
                    let d = u128::from(b - b'0');
                    frac += i128::from(dot);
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
                b'.' if !dot => dot = true,
                _ => return None,
            }
        }
        if !dig {
            return None;
        }
        if mag == 0 {
            return Some(Self::ZERO);
        }
        if exp_ovf {
            return None;
        }
        let eff = exp - frac + tz;
        let scale = if eff >= 0 {
            mag = mag.checked_mul(*POW10_U128.get(usize::try_from(eff).ok()?)?)?;
            0
        } else {
            u8::try_from(eff.unsigned_abs()).ok().filter(|&s| s <= 38)?
        };
        let mantissa = if neg && mag == (i128::MAX as u128) + 1 {
            i128::MIN
        } else {
            let m = i128::try_from(mag).ok()?;
            if neg { -m } else { m }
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
            write!(f, "0.{:0>width$}", digits, width = scale)
        } else {
            let split = digits.len() - scale;
            write!(f, "{}.{}", &digits[..split], &digits[split..])
        }
    }
}

/// Canonical literal value stored for `const`, `enum`, and defaults.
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

impl SchemaLiteral {
    /// Constructs a canonical [`SchemaLiteral::Object`] with entries sorted by key.
    #[must_use]
    pub fn object(mut entries: Vec<(String, Self)>) -> Self {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Self::Object(entries)
    }
}

/// SplitMix64 finalizer shared by tape structural hashing.
#[inline]
pub(crate) const fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
#[inline]
pub(crate) fn splitmix64_bytes(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64 ^ (bytes.len() as u64), |h, &b| {
            splitmix64(h ^ u64::from(b))
        })
}
pub(crate) fn escape_json_pointer_seg(seg: &str) -> Cow<'_, str> {
    if seg.contains(['~', '/']) {
        Cow::Owned(seg.replace('~', "~0").replace('/', "~1"))
    } else {
        Cow::Borrowed(seg)
    }
}
pub(crate) fn push_json_pointer_seg(out: &mut String, seg: &str) {
    out.push('/');
    out.push_str(&escape_json_pointer_seg(seg));
}
#[cfg(feature = "schema-tools")]
pub(crate) fn quote_json_str(s: &str) -> String {
    let mut out = Vec::with_capacity(s.len() + 2);
    crate::model::write::write_json_escaped_str(s.as_bytes(), false, &mut out);
    String::from_utf8(out).unwrap_or_default()
}
#[cfg(feature = "schema-tools")]
pub(crate) fn format_literal_json(
    lit: &SchemaLiteral,
    enc: BinaryEncoding,
    spaced: bool,
) -> String {
    let (sep, kv) = if spaced { (", ", ": ") } else { (",", ":") };
    match lit {
        SchemaLiteral::Null => String::from("null"),
        SchemaLiteral::Bool(b) => String::from(if *b { "true" } else { "false" }),
        SchemaLiteral::Number(d) => format!("{d}"),
        SchemaLiteral::String(s) => quote_json_str(s),
        SchemaLiteral::Binary(b) => {
            let mut s = String::new();
            match enc {
                BinaryEncoding::Hex => crate::model::write::encode_hex_lower(b, &mut s),
                BinaryEncoding::Base64 => crate::model::write::encode_base64_std(b, &mut s),
                BinaryEncoding::Raw => {}
            }
            quote_json_str(&s)
        }
        SchemaLiteral::Array(xs) => format!(
            "[{}]",
            xs.iter()
                .map(|e| format_literal_json(e, enc, spaced))
                .collect::<Vec<_>>()
                .join(sep)
        ),
        SchemaLiteral::Object(es) => {
            let mut pairs: Vec<(&str, String)> = es
                .iter()
                .map(|(k, v)| (k.as_str(), format_literal_json(v, enc, spaced)))
                .collect();
            if spaced {
                pairs.sort_by(|a, b| a.0.cmp(b.0));
            }
            format!(
                "{{{}}}",
                pairs
                    .into_iter()
                    .map(|(k, v)| format!("{}{kv}{v}", quote_json_str(k)))
                    .collect::<Vec<_>>()
                    .join(sep)
            )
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
        self.strings.push(String::from(s));
        self.index.insert(String::from(s), id);
        id
    }
    /// Looks up an already-interned string without allocating.
    #[must_use]
    pub fn lookup(&self, s: &str) -> Option<SymbolId> {
        self.index.get(s).copied()
    }
    /// Resolves `id` back to its interned string slice.
    #[inline]
    #[must_use]
    pub fn get(&self, id: SymbolId) -> Option<&str> {
        (!id.is_none()).then(|| self.strings.get(id.0 as usize).map(String::as_str))?
    }
    /// Resolves `id` back to its interned UTF-8 byte slice.
    #[inline]
    #[must_use]
    pub(crate) fn get_bytes(&self, id: SymbolId) -> Option<&[u8]> {
        (!id.is_none()).then(|| self.strings.get(id.0 as usize).map(String::as_bytes))?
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

#[derive(Clone, Debug)]
pub(crate) struct ResourceScope {
    pub(crate) base_uri: SymbolId,
    pub(crate) root_node: SchemaNodeId,
    pub(crate) static_anchors: Vec<(SymbolId, SchemaNodeId)>,
    pub(crate) dynamic_anchors: Vec<(SymbolId, SchemaNodeId)>,
}

impl ResourceScope {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn find_static_anchor(&self, sym: SymbolId) -> Option<SchemaNodeId> {
        self.static_anchors
            .binary_search_by_key(&sym, |&(s, _)| s)
            .ok()
            .map(|i| self.static_anchors[i].1)
    }
    #[must_use]
    pub(crate) fn find_dynamic_anchor(&self, sym: SymbolId) -> Option<SchemaNodeId> {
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
    /// Optional `default` literal index.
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

#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(crate) struct NumSpec {
    pub(crate) min: Option<Decimal128>,
    pub(crate) max: Option<Decimal128>,
    pub(crate) min_exclusive: bool,
    pub(crate) max_exclusive: bool,
    pub(crate) multiple_of: Option<Decimal128>,
    pub(crate) max_total_digits: Option<u8>,
    pub(crate) max_fraction_digits: Option<u8>,
}

/// Pre-normalized, fast-path numeric bounds built during [`SchemaDoc::compile`].
#[derive(Copy, Clone, Default, Debug)]
pub(crate) struct CompiledNum {
    pub(crate) min: Option<Decimal128>,
    pub(crate) max: Option<Decimal128>,
    pub(crate) fast_min_i64: Option<i64>,
    pub(crate) fast_max_i64: Option<i64>,
    pub(crate) min_exclusive: bool,
    pub(crate) max_exclusive: bool,
    pub(crate) simple_bounds: bool,
    pub(crate) i64_fast_ok: bool,
}

impl CompiledNum {
    pub(crate) fn from_spec(spec: &NumSpec) -> Self {
        let min = spec.min.map(Decimal128::normalize);
        let max = spec.max.map(Decimal128::normalize);
        let fast_min_i64 = min.and_then(|lo| {
            if lo.scale != 0 {
                return None;
            }
            let v = i64::try_from(lo.mantissa).ok()?;
            if spec.min_exclusive {
                v.checked_add(1)
            } else {
                Some(v)
            }
        });
        let fast_max_i64 = max.and_then(|hi| {
            if hi.scale != 0 {
                return None;
            }
            let v = i64::try_from(hi.mantissa).ok()?;
            if spec.max_exclusive {
                v.checked_sub(1)
            } else {
                Some(v)
            }
        });
        let simple_bounds = spec.multiple_of.is_none()
            && spec.max_total_digits.is_none()
            && spec.max_fraction_digits.is_none();
        let i64_fast_ok = simple_bounds
            && (min.is_none() || fast_min_i64.is_some())
            && (max.is_none() || fast_max_i64.is_some());
        Self {
            min,
            max,
            fast_min_i64,
            fast_max_i64,
            min_exclusive: spec.min_exclusive,
            max_exclusive: spec.max_exclusive,
            simple_bounds,
            i64_fast_ok,
        }
    }
}

/// Seeded 64-bit SplitMix-based hash folded to 32 bits for JSON object property key probing.
#[inline]
pub(crate) fn key_hash32(bytes: &[u8], seed: u64) -> u32 {
    let mut h = seed ^ (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut chunks = bytes.chunks_exact(8);
    for c in chunks.by_ref() {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h = (h ^ w).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h ^ tail).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    (h ^ (h >> 32)) as u32
}

const MAX_PROP_PROBE: usize = 16;

#[inline]
fn mix_obj_seed(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct PropHashSlot {
    pub(crate) hash: u32,
    pub(crate) sym: SymbolId,
    pub(crate) schema: SchemaNodeId,
    pub(crate) req_idx: u32,
}

impl Default for PropHashSlot {
    fn default() -> Self {
        Self {
            hash: 0,
            sym: SymbolId::NONE,
            schema: SchemaNodeId::NONE,
            req_idx: u32::MAX,
        }
    }
}

/// Precompiled open-addressed key lookup (with sorted binary-search fallback when probe chains
/// exceed `MAX_PROP_PROBE`) and required-mask acceleration table for [`ObjectSpec`].
#[derive(Clone, Default, Debug)]
pub(crate) struct CompiledObj {
    pub(crate) table: Vec<PropHashSlot>,
    pub(crate) mask: usize,
    pub(crate) seed: u64,
    pub(crate) req_mask_u64: u64,
    pub(crate) req_len_le64: bool,
    pub(crate) add_props: Option<SchemaNodeId>,
    pub(crate) add_props_is_true: bool,
}

impl CompiledObj {
    #[cold]
    fn lookup_sorted(&self, symbols: &SymbolPool, key: &[u8]) -> Option<(SchemaNodeId, u32)> {
        let idx = self
            .table
            .binary_search_by(|slot| symbols.get_bytes(slot.sym).unwrap_or(&[]).cmp(key))
            .ok()?;
        let slot = self.table[idx];
        Some((slot.schema, slot.req_idx))
    }

    #[inline]
    pub(crate) fn lookup_bytes(
        &self,
        symbols: &SymbolPool,
        key: &[u8],
    ) -> Option<(SchemaNodeId, u32)> {
        if self.table.is_empty() {
            return None;
        }
        if self.mask == 0 {
            return self.lookup_sorted(symbols, key);
        }
        let h = key_hash32(key, self.seed);
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.table[idx];
            if slot.sym.is_none() {
                return None;
            }
            if slot.hash == h && symbols.get_bytes(slot.sym) == Some(key) {
                return Some((slot.schema, slot.req_idx));
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(u8)]
#[cfg_attr(not(feature = "fmt-xml"), allow(dead_code))]
pub(crate) enum WhiteSpaceMode {
    #[default]
    Preserve = 0,
    Replace = 1,
    Collapse = 2,
}

macro_rules! string_formats {
    ($($(#[$m:meta])* $v:ident = $n:literal $($json:literal)?;)*) => {
        /// Known string `format` and XSD lexical format identifiers.
        #[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
        #[repr(u16)]
        pub enum StringFormat { $($(#[$m])* $v = $n,)* }
        impl StringFormat {
            /// Parses a JSON Schema `format` keyword string into a [`StringFormat`].
            #[must_use]
            pub fn from_json_name(name: &str) -> Self {
                match name { $($($json => Self::$v,)?)* _ => Self::Unknown }
            }
            /// Decodes a stored format discriminant.
            #[must_use]
            pub const fn from_u16(raw: u16) -> Option<Self> {
                match raw { $($n => Some(Self::$v),)* _ => None }
            }
            /// Returns the JSON Schema `format` keyword name (`None` for XSD-only formats).
            #[must_use]
            pub const fn as_json_name(self) -> Option<&'static str> {
                match self { $(Self::$v => string_formats!(@json $($json)?),)* }
            }
        }
    };
    (@json) => { None };
    (@json $j:literal) => { Some($j) };
}
string_formats! {
    /// No format constraint.
    None = 0;
    /// RFC 3339 / ISO 8601 `date-time`.
    DateTime = 1 "date-time";
    /// RFC 3339 `date`.
    Date = 2 "date";
    /// RFC 3339 `time`.
    Time = 3 "time";
    /// RFC 3339 / ISO 8601 `duration`.
    Duration = 4 "duration";
    /// RFC 5321 `email`.
    Email = 5 "email";
    /// RFC 6531 `idn-email`.
    IdnEmail = 6 "idn-email";
    /// RFC 1123 `hostname`.
    Hostname = 7 "hostname";
    /// RFC 5890 `idn-hostname`.
    IdnHostname = 8 "idn-hostname";
    /// Dotted-quad `ipv4`.
    Ipv4 = 9 "ipv4";
    /// RFC 4291 `ipv6`.
    Ipv6 = 10 "ipv6";
    /// RFC 3986 `uri`.
    Uri = 11 "uri";
    /// RFC 3986 `uri-reference`.
    UriReference = 12 "uri-reference";
    /// RFC 3987 `iri`.
    Iri = 13 "iri";
    /// RFC 3987 `iri-reference`.
    IriReference = 14 "iri-reference";
    /// RFC 4122 `uuid`.
    Uuid = 15 "uuid";
    /// RFC 6570 `uri-template`.
    UriTemplate = 16 "uri-template";
    /// RFC 6901 `json-pointer`.
    JsonPointer = 17 "json-pointer";
    /// Relative JSON Pointer.
    RelativeJsonPointer = 18 "relative-json-pointer";
    /// ECMA-262 `regex`.
    Regex = 19 "regex";
    /// XSD `xs:anyURI`.
    AnyUri = 20;
    /// XSD `xs:QName`.
    QName = 21;
    /// XSD `xs:hexBinary`.
    HexBinary = 22;
    /// XSD `xs:base64Binary`.
    Base64Binary = 23;
    /// XSD `xs:gYear`.
    GYear = 24;
    /// XSD `xs:gYearMonth`.
    GYearMonth = 25;
    /// XSD `xs:gMonthDay`.
    GMonthDay = 26;
    /// XSD `xs:gDay`.
    GDay = 27;
    /// XSD `xs:gMonth`.
    GMonth = 28;
    /// XSD `xs:language` (BCP 47).
    Language = 29;
    /// XSD `xs:Name`.
    XmlName = 30;
    /// XSD `xs:NCName`.
    XmlNCName = 31;
    /// XSD `xs:NMTOKEN`.
    XmlNMToken = 32;
    /// Unrecognized custom format name.
    Unknown = 0xFFFF;
}

#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(crate) struct StrSpec {
    pub(crate) min_len_chars: u32,
    pub(crate) max_len_chars: Option<u32>,
    pub(crate) regex_id: Option<u32>,
    pub(crate) format: Option<u16>,
    pub(crate) assert_format: bool,
    pub(crate) whitespace: WhiteSpaceMode,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
#[repr(u8)]
#[cfg_attr(not(feature = "fmt-xml"), allow(dead_code))]
pub(crate) enum BinaryEncoding {
    #[default]
    Raw = 0,
    Hex = 1,
    Base64 = 2,
}

#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub(crate) struct BinSpec {
    pub(crate) min_bytes: u32,
    pub(crate) max_bytes: Option<u32>,
    pub(crate) encoding: BinaryEncoding,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) struct PropEntry {
    pub(crate) name: SymbolId,
    pub(crate) schema: SchemaNodeId,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) struct PatternPropEntry {
    pub(crate) regex_id: u32,
    pub(crate) schema: SchemaNodeId,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct DepRequiredEntry {
    pub(crate) trigger: SymbolId,
    pub(crate) required: Vec<SymbolId>,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) struct DepSchemaEntry {
    pub(crate) trigger: SymbolId,
    pub(crate) schema: SchemaNodeId,
}

#[derive(Clone, Default, Debug)]
pub(crate) struct ObjectSpec {
    pub(crate) props: Vec<PropEntry>,
    pub(crate) required: Vec<SymbolId>,
    pub(crate) pattern_props: Vec<PatternPropEntry>,
    pub(crate) property_names: Option<SchemaNodeId>,
    pub(crate) additional_props: Option<SchemaNodeId>,
    pub(crate) unevaluated_props: Option<SchemaNodeId>,
    pub(crate) dep_required: Vec<DepRequiredEntry>,
    pub(crate) dep_schemas: Vec<DepSchemaEntry>,
    pub(crate) min_props: u32,
    pub(crate) max_props: Option<u32>,
}

impl ObjectSpec {
    #[must_use]
    pub(crate) fn find_prop(&self, sym: SymbolId) -> Option<&PropEntry> {
        self.props
            .binary_search_by_key(&sym, |p| p.name)
            .ok()
            .map(|i| &self.props[i])
    }
}

#[derive(Clone, Default, Debug)]
pub(crate) struct ArraySpec {
    pub(crate) prefix_items_start: u32,
    pub(crate) prefix_items_len: u32,
    pub(crate) items: Option<SchemaNodeId>,
    pub(crate) contains: Option<SchemaNodeId>,
    pub(crate) min_contains: u32,
    pub(crate) max_contains: Option<u32>,
    pub(crate) unevaluated_items: Option<SchemaNodeId>,
    pub(crate) min_items: u32,
    pub(crate) max_items: Option<u32>,
    pub(crate) unique_items: bool,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) struct CondSpec {
    pub(crate) cond: SchemaNodeId,
    pub(crate) then_branch: Option<SchemaNodeId>,
    pub(crate) else_branch: Option<SchemaNodeId>,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) struct DynRefSpec {
    pub(crate) init_res: u32,
    pub(crate) fallback: SchemaNodeId,
    pub(crate) anchor: SymbolId,
    pub(crate) bookended: bool,
}

#[cfg_attr(not(feature = "fmt-xml"), allow(dead_code))]
mod xsd_types {
    use super::{QNameId, SchemaNodeId, SymbolId, WhiteSpaceMode};
    use alloc::vec::Vec;
    #[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
    #[repr(u8)]
    pub(crate) enum XsdAttrUseKind {
        #[default]
        Optional = 0,
        Required = 1,
        Prohibited = 2,
    }

    #[derive(Copy, Clone, PartialEq, Eq, Debug)]
    pub(crate) struct XsdAttrUse {
        pub(crate) qname: QNameId,
        pub(crate) ty: SchemaNodeId,
        pub(crate) use_kind: XsdAttrUseKind,
        pub(crate) fixed_val: Option<SymbolId>,
    }

    #[derive(Clone, PartialEq, Eq, Debug)]
    pub(crate) enum XsdWildcardNs {
        Any,
        Other { target_ns: SymbolId },
        List(Vec<SymbolId>),
    }

    #[cfg(feature = "fmt-xml")]
    impl XsdWildcardNs {
        #[must_use]
        pub(crate) fn matches(&self, ns_uri: SymbolId, empty_sym: SymbolId) -> bool {
            match self {
                Self::Any => true,
                Self::Other { target_ns } => ns_uri != *target_ns && ns_uri != empty_sym,
                Self::List(list) => list.contains(&ns_uri),
            }
        }
        #[must_use]
        pub(crate) fn overlaps(&self, other: &Self, empty_sym: SymbolId) -> bool {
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

    #[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
    #[repr(u8)]
    pub(crate) enum XsdProcessContents {
        #[default]
        Strict = 0,
        Lax = 1,
        Skip = 2,
    }

    #[derive(Clone, PartialEq, Eq, Debug)]
    pub(crate) struct XsdWildcard {
        pub(crate) ns: XsdWildcardNs,
        pub(crate) process: XsdProcessContents,
    }

    #[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
    #[repr(u8)]
    pub(crate) enum XsdContentModel {
        #[default]
        Empty = 0,
        Simple = 1,
        ElementOnly = 2,
        Mixed = 3,
    }

    #[derive(Clone, PartialEq, Eq, Debug)]
    pub(crate) struct XsdElemSpec {
        pub(crate) qname: QNameId,
        pub(crate) default_type: SchemaNodeId,
        pub(crate) fixed_val: Option<SymbolId>,
        pub(crate) nillable: bool,
        pub(crate) abstract_elem: bool,
    }

    #[derive(Clone, Default, Debug)]
    pub(crate) struct XsdComplexSpec {
        pub(crate) attrs: Vec<XsdAttrUse>,
        pub(crate) attr_wildcard: Option<XsdWildcard>,
        pub(crate) content_kind: XsdContentModel,
        pub(crate) content_target: u32,
        pub(crate) is_mixed: bool,
    }

    #[derive(Copy, Clone, PartialEq, Eq, Hash, Default, Debug)]
    #[repr(u8)]
    pub(crate) enum XsdSimpleVariety {
        #[default]
        Atomic = 0,
        List = 1,
        Union = 2,
    }

    #[derive(Clone, Default, Debug)]
    pub(crate) struct XsdSimpleSpec {
        pub(crate) variety: XsdSimpleVariety,
        pub(crate) whitespace: WhiteSpaceMode,
        pub(crate) base: Option<SchemaNodeId>,
        pub(crate) item_type: Option<SchemaNodeId>,
        pub(crate) member_types: Vec<SchemaNodeId>,
        pub(crate) facets: Option<SchemaNodeId>,
        pub(crate) builtin: Option<SymbolId>,
    }

    #[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
    #[repr(u8)]
    pub(crate) enum CounterOp {
        Reset = 1,
        Inc = 2,
        CheckRange = 3,
    }

    #[derive(Copy, Clone, PartialEq, Eq, Debug)]
    pub(crate) struct CounterBound {
        pub(crate) min: u32,
        pub(crate) max: Option<u32>,
    }

    #[derive(Clone, PartialEq, Eq, Debug)]
    pub(crate) enum GlushkovMatch {
        Element {
            qname: QNameId,
            elem_node: SchemaNodeId,
        },
        Wildcard(XsdWildcard),
    }

    #[derive(Clone, PartialEq, Eq, Debug)]
    pub(crate) struct GlushkovTransition {
        pub(crate) from_pos: u16,
        pub(crate) to_pos: u16,
        pub(crate) matcher: GlushkovMatch,
        pub(crate) counter_ops: Vec<(u8, CounterOp)>,
    }

    #[derive(Clone, Default, Debug)]
    pub(crate) struct CountingAutomaton {
        pub(crate) num_positions: u16,
        pub(crate) num_counters: u8,
        pub(crate) is_all_group: bool,
        pub(crate) nullable: bool,
        pub(crate) accept_positions: Vec<u16>,
        #[cfg_attr(not(test), allow(dead_code))]
        pub(crate) accept_ops: Vec<(u16, Vec<(u8, CounterOp)>)>,
        pub(crate) counters: Vec<CounterBound>,
        pub(crate) transitions: Vec<GlushkovTransition>,
        pub(crate) all_items: Vec<(QNameId, SchemaNodeId, u32, Option<u32>)>,
    }
}
pub(crate) use xsd_types::*;

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) enum Constraint<'a> {
    True,
    False,
    TypeOnly(SchemaType),
    Const(&'a SchemaLiteral),
    Enum(&'a [SchemaLiteral]),
    Numeric(&'a NumSpec),
    String(&'a StrSpec),
    Binary(&'a BinSpec),
    Object(&'a ObjectSpec),
    Array(&'a ArraySpec),
    AllOf(&'a [SchemaNodeId]),
    AnyOf(&'a [SchemaNodeId]),
    OneOf(&'a [SchemaNodeId]),
    Not(SchemaNodeId),
    IfThenElse {
        cond: SchemaNodeId,
        then_id: Option<SchemaNodeId>,
        else_id: Option<SchemaNodeId>,
    },
    StaticRef {
        target: SchemaNodeId,
        resource: Option<u32>,
    },
    DynamicRef {
        init_res: u32,
        fallback: SchemaNodeId,
        anchor: SymbolId,
        bookended: bool,
    },
    XsdElement(&'a XsdElemSpec),
    XsdComplex(&'a XsdComplexSpec),
    XsdSimple(&'a XsdSimpleSpec),
    OpaqueCheck {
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
    /// Interned UTF-8 symbol table.
    pub symbols: SymbolPool,
    /// Sparse per-node metadata side table (`title`, `description`, `default`, `name_hint`).
    pub meta: BTreeMap<SchemaNodeId, NodeMeta>,
    pub(crate) nodes: Vec<SchemaNode>,
    pub(crate) node_lists: Vec<SchemaNodeId>,
    #[cfg_attr(not(feature = "fmt-xml"), allow(dead_code))]
    pub(crate) qnames: Vec<(SymbolId, SymbolId)>,
    #[cfg_attr(not(feature = "fmt-xml"), allow(dead_code))]
    pub(crate) qname_index: BTreeMap<(SymbolId, SymbolId), QNameId>,
    pub(crate) resources: Vec<ResourceScope>,
    pub(crate) literals: Vec<SchemaLiteral>,
    pub(crate) literal_sets: Vec<(u32, u32)>,
    pub(crate) num_specs: Vec<NumSpec>,
    pub(crate) str_specs: Vec<StrSpec>,
    pub(crate) bin_specs: Vec<BinSpec>,
    pub(crate) obj_specs: Vec<ObjectSpec>,
    pub(crate) arr_specs: Vec<ArraySpec>,
    pub(crate) cond_specs: Vec<CondSpec>,
    pub(crate) dyn_refs: Vec<DynRefSpec>,
    pub(crate) xsd_elems: Vec<XsdElemSpec>,
    pub(crate) xsd_complex: Vec<XsdComplexSpec>,
    pub(crate) xsd_simple: Vec<XsdSimpleSpec>,
    #[cfg_attr(not(feature = "fmt-xml"), allow(dead_code))]
    pub(crate) automata: Vec<CountingAutomaton>,
    pub(crate) regex_specs: Vec<NormalizedPattern>,
    pub(crate) compiled_nums: Vec<CompiledNum>,
    pub(crate) compiled_objs: Vec<CompiledObj>,
    /// `true` once [`Self::compile`] has completed sorting, fusion, SCC tiering, and regex build.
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
    #[cfg(any(test, feature = "fmt-xml"))]
    pub(crate) fn intern_qname(&mut self, ns_uri: &str, local: &str) -> QNameId {
        let (ns, loc) = (self.intern(ns_uri), self.intern(local));
        *self.qname_index.entry((ns, loc)).or_insert_with(|| {
            let id = QNameId(u32::try_from(self.qnames.len()).unwrap_or(u32::MAX - 1));
            self.qnames.push((ns, loc));
            id
        })
    }
    #[cfg(any(test, feature = "fmt-xml"))]
    #[must_use]
    pub(crate) fn qname(&self, id: QNameId) -> Option<(&str, &str)> {
        let (ns, loc) = *self.qnames.get((!id.is_none()).then_some(id.0 as usize)?)?;
        Some((self.sym(ns)?, self.sym(loc)?))
    }
    pub(crate) fn check_node_budget(&self, max_nodes: usize) -> Result<(), SchemaError> {
        if self.nodes.len() >= max_nodes {
            return Err(SchemaError::LimitExceeded {
                limit: "max_nodes exceeded",
            });
        }
        Ok(())
    }
    pub(crate) fn push_node(&mut self, node: SchemaNode) -> Result<SchemaNodeId, SchemaError> {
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
    pub(crate) fn push_node_list(
        &mut self,
        items: &[SchemaNodeId],
    ) -> Result<(u32, u32), SchemaError> {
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
    pub(crate) fn push_true(&mut self) -> Result<SchemaNodeId, SchemaError> {
        self.push_node(SchemaNode::new(NodeKind::True, SchemaType::ANY, 0, 0))
    }
    pub(crate) fn push_false(&mut self) -> Result<SchemaNodeId, SchemaError> {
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
    pub(crate) fn push_regex(&mut self, pat: NormalizedPattern) -> Result<u32, SchemaError> {
        let id = to_u32(self.regex_specs.len(), "regex_specs overflow")?;
        self.regex_specs.push(pat);
        Ok(id)
    }
    /// Returns a reference to node `id`, or `None` if out of bounds.
    #[must_use]
    pub fn node(&self, id: SchemaNodeId) -> Option<&SchemaNode> {
        self.nodes.get(id.index()?)
    }
    #[inline]
    #[must_use]
    pub(crate) fn deref_static(&self, id: SchemaNodeId) -> SchemaNodeId {
        self.deref(id, false)
    }
    #[must_use]
    pub(crate) fn deref(&self, mut id: SchemaNodeId, dynamic: bool) -> SchemaNodeId {
        for _ in 0..64 {
            id = match self.node(id) {
                Some(n) if n.kind == NodeKind::StaticRef => SchemaNodeId(n.payload_a),
                Some(n) if dynamic && n.kind == NodeKind::DynamicRef => {
                    match self.dyn_refs.get(n.payload_a as usize) {
                        Some(d) => d.fallback,
                        None => break,
                    }
                }
                _ => break,
            }
        }
        id
    }
    #[inline]
    #[must_use]
    pub(crate) fn node_list(&self, node: SchemaNode) -> &[SchemaNodeId] {
        slice_range(&self.node_lists, node.payload_a, node.payload_b as usize)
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
    #[must_use]
    pub(crate) fn prefix_items(&self, arr: &ArraySpec) -> &[SchemaNodeId] {
        slice_range(
            &self.node_lists,
            arr.prefix_items_start,
            arr.prefix_items_len as usize,
        )
    }
    #[must_use]
    pub(crate) fn constraint(&self, id: SchemaNodeId) -> Constraint<'_> {
        let Some(n) = self.node(id) else {
            return Constraint::False;
        };
        let a = n.payload_a as usize;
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
                .map_or(Constraint::Enum(&[]), |&(s, l)| {
                    Constraint::Enum(slice_range(&self.literals, s, l as usize))
                }),
            NodeKind::Numeric => get!(self.num_specs, Constraint::Numeric),
            NodeKind::String => get!(self.str_specs, Constraint::String),
            NodeKind::Binary => get!(self.bin_specs, Constraint::Binary),
            NodeKind::Object => get!(self.obj_specs, Constraint::Object),
            NodeKind::Array => get!(self.arr_specs, Constraint::Array),
            NodeKind::AllOf => Constraint::AllOf(self.node_list(*n)),
            NodeKind::AnyOf => Constraint::AnyOf(self.node_list(*n)),
            NodeKind::OneOf => Constraint::OneOf(self.node_list(*n)),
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
    /// Finalizes the schema IR: sorts lookup tables, runs peephole scalar fusion, compiles regex
    /// DFAs, classifies execution tiers via Tarjan SCC, and builds fast-path validation tables.
    pub fn compile(&mut self) -> Result<(), SchemaError> {
        self.sort_tables();
        self.peephole_fuse();
        for pat in &mut self.regex_specs {
            pat.compile_automaton()?;
        }
        self.classify_tiers_tarjan();
        self.build_fast_tables();
        self.compiled = true;
        Ok(())
    }
    fn build_fast_tables(&mut self) {
        self.compiled_nums = self.num_specs.iter().map(CompiledNum::from_spec).collect();

        let is_c =
            |l: &SchemaLiteral| matches!(l, SchemaLiteral::Array(_) | SchemaLiteral::Object(_));
        let is_true_id = |doc: &Self, id: SchemaNodeId| -> bool {
            let d = doc.deref_static(id);
            doc.node(d).is_some_and(|n| n.kind == NodeKind::True)
        };
        let n_nodes = self.nodes.len();
        let mut extra_flags = vec![0u32; n_nodes];
        for (i, slot) in extra_flags.iter_mut().enumerate() {
            let id = SchemaNodeId(i as u32);
            let deref_id = self.deref_static(id);
            let Some(&dn) = self.node(deref_id) else {
                continue;
            };
            let mut fl = 0u32;
            if dn.kind == NodeKind::True {
                fl |= node_flags::IS_TRUE;
            }
            let can_stream = match dn.kind {
                NodeKind::True
                | NodeKind::False
                | NodeKind::TypeGuard
                | NodeKind::Numeric
                | NodeKind::String
                | NodeKind::Binary => dn.tier == ExecTier::Tier1Stream,
                NodeKind::Const => {
                    dn.tier == ExecTier::Tier1Stream
                        && self
                            .literals
                            .get(dn.payload_a as usize)
                            .is_none_or(|l| !is_c(l))
                }
                NodeKind::Enum => {
                    dn.tier == ExecTier::Tier1Stream
                        && !matches!(self.constraint(deref_id), Constraint::Enum(ls) if ls.iter().any(is_c))
                }
                NodeKind::Object => {
                    dn.tier == ExecTier::Tier1Stream && {
                        let o = &self.obj_specs[dn.payload_a as usize];
                        o.dep_required.is_empty()
                            && o.dep_schemas.is_empty()
                            && o.unevaluated_props.is_none()
                            && o.pattern_props.is_empty()
                            && o.property_names.is_none()
                    }
                }
                NodeKind::Array => {
                    let a = &self.arr_specs[dn.payload_a as usize];
                    a.contains.is_none()
                        && a.unevaluated_items.is_none()
                        && (dn.tier == ExecTier::Tier1Stream
                            || (a.unique_items && dn.tier == ExecTier::Tier2TapeVec))
                }
                _ => false,
            };
            if can_stream {
                fl |= node_flags::CAN_STREAM;
            }
            for (bit, is_obj) in [
                (node_flags::UNCONSTRAINED_OBJ, true),
                (node_flags::UNCONSTRAINED_ARR, false),
            ] {
                let want = if is_obj {
                    SchemaType::OBJECT
                } else {
                    SchemaType::ARRAY
                };
                if dn.types.contains(want) || dn.kind == NodeKind::True {
                    let unc = match dn.kind {
                        NodeKind::True
                        | NodeKind::TypeGuard
                        | NodeKind::Numeric
                        | NodeKind::String
                        | NodeKind::Binary => true,
                        NodeKind::Object => {
                            !is_obj || {
                                let o = &self.obj_specs[dn.payload_a as usize];
                                o.props.is_empty()
                                    && o.required.is_empty()
                                    && o.pattern_props.is_empty()
                                    && o.property_names.is_none()
                                    && o.additional_props.is_none_or(|x| is_true_id(self, x))
                                    && o.unevaluated_props.is_none()
                                    && o.dep_required.is_empty()
                                    && o.dep_schemas.is_empty()
                                    && o.min_props == 0
                                    && o.max_props.is_none()
                            }
                        }
                        NodeKind::Array => {
                            is_obj || {
                                let a = &self.arr_specs[dn.payload_a as usize];
                                a.prefix_items_len == 0
                                    && a.items.is_none_or(|x| is_true_id(self, x))
                                    && a.contains.is_none()
                                    && a.unevaluated_items.is_none()
                                    && a.min_items == 0
                                    && a.max_items.is_none()
                                    && !a.unique_items
                            }
                        }
                        _ => false,
                    };
                    if unc {
                        fl |= bit;
                    }
                }
            }
            *slot = fl;
        }
        for (node, fl) in self.nodes.iter_mut().zip(extra_flags) {
            node.flags |= fl;
        }

        let mut compiled_objs = Vec::with_capacity(self.obj_specs.len());
        for (obj_idx, obj) in self.obj_specs.iter().enumerate() {
            let total_keys = obj.props.len() + obj.required.len();
            let mut table = Vec::new();
            let mut mask = 0usize;
            let mut seed = mix_obj_seed(
                (obj_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (total_keys as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    ^ (self.nodes.len() as u64),
            );
            if total_keys > 0 {
                let cap = (total_keys * 2).max(4).next_power_of_two();
                let try_mask = cap - 1;
                let mut built = false;
                for attempt in 0..2u64 {
                    let cur_seed = if attempt == 0 {
                        seed
                    } else {
                        mix_obj_seed(seed ^ 0x94D0_49BB_1331_11EB)
                    };
                    let mut cand = vec![PropHashSlot::default(); cap];
                    let mut ok = true;
                    let mut insert_slot =
                        |sym: SymbolId, schema: SchemaNodeId, req_idx: u32| -> bool {
                            let Some(bytes) = self.symbols.get_bytes(sym) else {
                                return true;
                            };
                            let h = key_hash32(bytes, cur_seed);
                            let mut idx = (h as usize) & try_mask;
                            for _ in 0..MAX_PROP_PROBE {
                                if cand[idx].sym.is_none() {
                                    cand[idx] = PropHashSlot {
                                        hash: h,
                                        sym,
                                        schema,
                                        req_idx,
                                    };
                                    return true;
                                }
                                if cand[idx].sym == sym {
                                    if !schema.is_none() {
                                        cand[idx].schema = schema;
                                    }
                                    if req_idx != u32::MAX {
                                        cand[idx].req_idx = req_idx;
                                    }
                                    return true;
                                }
                                idx = (idx + 1) & try_mask;
                            }
                            false
                        };
                    for p in &obj.props {
                        let resolved = self.deref_static(p.schema);
                        let req_idx = obj
                            .required
                            .binary_search(&p.name)
                            .ok()
                            .map_or(u32::MAX, |r| r as u32);
                        if !insert_slot(p.name, resolved, req_idx) {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        for (ri, &sym) in obj.required.iter().enumerate() {
                            if !insert_slot(sym, SchemaNodeId::NONE, ri as u32) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        table = cand;
                        mask = try_mask;
                        seed = cur_seed;
                        built = true;
                        break;
                    }
                }
                if !built {
                    let mut sorted = Vec::with_capacity(total_keys);
                    for p in &obj.props {
                        let resolved = self.deref_static(p.schema);
                        let req_idx = obj
                            .required
                            .binary_search(&p.name)
                            .ok()
                            .map_or(u32::MAX, |r| r as u32);
                        sorted.push(PropHashSlot {
                            hash: 0,
                            sym: p.name,
                            schema: resolved,
                            req_idx,
                        });
                    }
                    for (ri, &sym) in obj.required.iter().enumerate() {
                        sorted.push(PropHashSlot {
                            hash: 0,
                            sym,
                            schema: SchemaNodeId::NONE,
                            req_idx: ri as u32,
                        });
                    }
                    sorted.sort_unstable_by(|a, b| {
                        self.symbols
                            .get_bytes(a.sym)
                            .unwrap_or(&[])
                            .cmp(self.symbols.get_bytes(b.sym).unwrap_or(&[]))
                    });
                    let mut deduped: Vec<PropHashSlot> = Vec::with_capacity(sorted.len());
                    for slot in sorted {
                        if let Some(last) = deduped.last_mut()
                            && last.sym == slot.sym
                        {
                            if !slot.schema.is_none() {
                                last.schema = slot.schema;
                            }
                            if slot.req_idx != u32::MAX {
                                last.req_idx = slot.req_idx;
                            }
                        } else {
                            deduped.push(slot);
                        }
                    }
                    table = deduped;
                    mask = 0;
                }
            }
            let req_len_le64 = obj.required.len() <= 64;
            let req_mask_u64 = if !req_len_le64 || obj.required.is_empty() {
                0
            } else if obj.required.len() == 64 {
                u64::MAX
            } else {
                (1u64 << obj.required.len()) - 1
            };
            let add_props = obj.additional_props.map(|id| self.deref_static(id));
            let add_props_is_true = add_props.is_none_or(|id| {
                self.node(id)
                    .is_some_and(|n| (n.flags & node_flags::IS_TRUE) != 0)
            });
            compiled_objs.push(CompiledObj {
                table,
                mask,
                seed,
                req_mask_u64,
                req_len_le64,
                add_props,
                add_props_is_true,
            });
        }
        self.compiled_objs = compiled_objs;
    }
    fn sort_tables(&mut self) {
        for res in &mut self.resources {
            for anchors in [&mut res.static_anchors, &mut res.dynamic_anchors] {
                anchors.sort_by_key(|&(s, _)| s);
                anchors.dedup_by_key(|e| e.0);
            }
        }
        for cx in &mut self.xsd_complex {
            cx.attrs.sort_by_key(|a| a.qname);
        }
        for obj in &mut self.obj_specs {
            obj.props.sort_by_key(|p| p.name);
            obj.required.sort();
            obj.required.dedup();
            for dep in &mut obj.dep_required {
                dep.required.sort();
                dep.required.dedup();
            }
        }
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
                    let children = self.node_lists[s..s + len].to_vec();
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
        let sc = match (is_null(a) && is_scalar(b), is_null(b) && is_scalar(a)) {
            (true, _) => b,
            (_, true) => a,
            _ => return None,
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
                    for &c in self.node_list(*node) {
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
        let mut tier: Vec<Option<ExecTier>> = vec![None; n];
        tarjan_scc(&adj, |comp| {
            let t = comp
                .iter()
                .flat_map(|&u| adj[u].iter().filter_map(|&w| tier[w]))
                .chain(comp.iter().map(|&u| intrinsic[u]))
                .max()
                .unwrap_or(ExecTier::Tier1Stream);
            for &u in comp {
                tier[u] = Some(t);
                self.nodes[u].tier = t;
            }
        });
    }
}

/// Iterative O(|V| + |E|) Tarjan SCC over `adj`, calling `on_scc` once per component in reverse
/// topological order (every component reachable from `comp` is reported before `comp`).
pub(crate) fn tarjan_scc(adj: &[Vec<usize>], mut on_scc: impl FnMut(&[usize])) {
    let n = adj.len();
    let (mut idx_of, mut low, mut on_stk) = (vec![u32::MAX; n], vec![0u32; n], vec![false; n]);
    let (mut tstk, mut cstk, mut comp, mut cur) = (Vec::new(), Vec::new(), Vec::new(), 0u32);
    for start in 0..n {
        if idx_of[start] != u32::MAX {
            continue;
        }
        cstk.push((start, 0usize));
        (idx_of[start], low[start], on_stk[start], cur) = (cur, cur, true, cur + 1);
        tstk.push(start);
        while let Some((v, ne)) = cstk.last_mut() {
            let v = *v;
            if let Some(&w) = adj[v].get(*ne) {
                *ne += 1;
                if idx_of[w] == u32::MAX {
                    (idx_of[w], low[w], on_stk[w], cur) = (cur, cur, true, cur + 1);
                    tstk.push(w);
                    cstk.push((w, 0));
                } else if on_stk[w] {
                    low[v] = low[v].min(idx_of[w]);
                }
                continue;
            }
            cstk.pop();
            if let Some(&(p, _)) = cstk.last() {
                low[p] = low[p].min(low[v]);
            }
            if low[v] == idx_of[v] {
                comp.clear();
                while let Some(w) = tstk.pop() {
                    on_stk[w] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                on_scc(&comp);
            }
        }
    }
}

pub(crate) fn to_u32(len: usize, limit: &'static str) -> Result<u32, SchemaError> {
    u32::try_from(len).map_err(|_| SchemaError::LimitExceeded { limit })
}

pub(crate) fn merge_num_bounds(
    min: &mut Option<Decimal128>,
    min_excl: &mut bool,
    max: &mut Option<Decimal128>,
    max_excl: &mut bool,
    td: &mut Option<u8>,
    fd: &mut Option<u8>,
    other: &NumSpec,
) {
    if let Some(om) = other.min {
        match min.map(|am| om.cmp_exact(am)) {
            None | Some(Ordering::Greater) => (*min, *min_excl) = (Some(om), other.min_exclusive),
            Some(Ordering::Equal) => *min_excl |= other.min_exclusive,
            Some(Ordering::Less) => {}
        }
    }
    if let Some(om) = other.max {
        match max.map(|am| om.cmp_exact(am)) {
            None | Some(Ordering::Less) => (*max, *max_excl) = (Some(om), other.max_exclusive),
            Some(Ordering::Equal) => *max_excl |= other.max_exclusive,
            Some(Ordering::Greater) => {}
        }
    }
    if let Some(d) = other.max_total_digits {
        *td = Some(td.map_or(d, |a| a.min(d)));
    }
    if let Some(d) = other.max_fraction_digits {
        *fd = Some(fd.map_or(d, |a| a.min(d)));
    }
}

fn merge_num_spec(acc: &mut NumSpec, other: &NumSpec) -> bool {
    merge_num_bounds(
        &mut acc.min,
        &mut acc.min_exclusive,
        &mut acc.max,
        &mut acc.max_exclusive,
        &mut acc.max_total_digits,
        &mut acc.max_fraction_digits,
        other,
    );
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

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
#[cfg_attr(not(feature = "fmt-xml"), allow(dead_code))]
pub(crate) enum RegexDialect {
    Ecma262 = 0,
    Xsd10 = 1,
    #[cfg_attr(not(test), allow(dead_code))]
    IRegexp = 2,
    SqlLike = 3,
    SqlILike = 4,
    SqlSimilarTo = 5,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub(crate) enum RegexCapability {
    AnchoredDfa = 0,
    UnanchoredDfa = 1,
    PikeVmOnly = 2,
    NonRegular = 3,
}

#[derive(Clone)]
pub(crate) struct NormalizedPattern {
    pub(crate) raw: String,
    pub(crate) normalized: String,
    pub(crate) dialect: RegexDialect,
    pub(crate) anchored: bool,
    pub(crate) capability: RegexCapability,
    pub(crate) dfa: Option<Arc<dense::DFA<Vec<u32>>>>,
    pub(crate) anchored_start: Option<StateID>,
    pub(crate) pikevm: Option<Arc<PikeVM>>,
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
            anchored_start: None,
            pikevm: None,
        }
    }
    pub(crate) fn compile_automaton(&mut self) -> Result<(), SchemaError> {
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
            self.anchored_start = if self.anchored {
                dfa.start_state(&start::Config::new().anchored(Anchored::Yes))
                    .ok()
            } else {
                None
            };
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

pub(crate) fn normalize_pattern(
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
                    let inner = self.parse_expr(true)?;
                    self.depth -= 1;
                    if self.next_ch() != Some(')') {
                        return Err(self.err("unclosed '('"));
                    }
                    let _ = write!(out, "(?:{inner})");
                }
                '[' => out.push_str(&self.parse_char_class()?),
                '.' => {
                    self.next_ch();
                    out.push_str(r"[^\r\n]");
                }
                '^' | '$' => {
                    self.next_ch();
                    let _ = write!(out, "\\{c}");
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
                let inner = format!("[{}{base}]", if negated { "^" } else { "" });
                return Ok(subtracted.map_or(inner.clone(), |sub| format!("[{inner}--{sub}]")));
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
        match c {
            'n' | 'r' | 't' | '\\' | '|' | '.' | '-' | '^' | '?' | '*' | '+' | '{' | '}' | '('
            | ')' | '[' | ']' => {
                out.push('\\');
                out.push(c);
            }
            'd' => out.push_str(r"\p{Nd}"),
            'D' => out.push_str(r"\P{Nd}"),
            'w' => out.push_str(r"[^\p{P}\p{Z}\p{C}]"),
            'W' => out.push_str(r"[\p{P}\p{Z}\p{C}]"),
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
                let _ = match XSD_UNICODE_BLOCKS.iter().find(|&&(k, _)| k == name) {
                    Some(&(_, r)) => write!(out, "[{}{r}]", if c == 'P' { "^" } else { "" }),
                    None => write!(out, "\\{c}{{{name}}}"),
                };
            }
            _ => return Err(self.err("unsupported XSD regex escape")),
        }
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
    let (mut in_cls, mut depth, mut has_top_alt, mut i) = (false, 0usize, false, 0usize);
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                if !in_cls
                    && let Some(&nx) = chars.get(i + 1)
                    && ((nx.is_ascii_digit() && nx != '0')
                        || (nx == 'k' && chars.get(i + 2) == Some(&'<')))
                {
                    return Ok(NormalizedPattern::uncompiled(
                        raw,
                        String::from(raw),
                        RegexDialect::Ecma262,
                        false,
                        RegexCapability::NonRegular,
                    ));
                }
                i += 2;
                continue;
            }
            c if in_cls => in_cls = c != ']',
            '[' => in_cls = true,
            '(' => {
                depth += 1;
                if chars.get(i + 1) == Some(&'?')
                    && (matches!(chars.get(i + 2), Some('=' | '!'))
                        || (chars.get(i + 2) == Some(&'<')
                            && matches!(chars.get(i + 3), Some('=' | '!'))))
                {
                    return Ok(NormalizedPattern::uncompiled(
                        raw,
                        String::from(raw),
                        RegexDialect::Ecma262,
                        false,
                        RegexCapability::NonRegular,
                    ));
                }
            }
            ')' => depth = depth.saturating_sub(1),
            '|' if depth == 0 => has_top_alt = true,
            _ => {}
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
                    let body = match nx.to_ascii_lowercase() {
                        'd' => "0-9",
                        'w' => "A-Za-z0-9_",
                        _ => ECMA_WS_CLASS,
                    };
                    let neg = nx.is_ascii_uppercase();
                    let _ = if !neg && in_cls {
                        out.write_str(body)
                    } else {
                        write!(out, "[{}{body}]", if neg { "^" } else { "" })
                    };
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
                    let _ = write!(out, "\\{nx}");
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
            (in_cls, cls_st) = (true, ClsState::Start);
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
        } else {
            match c {
                '^' => out.push_str(r"\A"),
                '$' => out.push_str(r"\z"),
                '.' => out.push_str(r"[^\n\r\u{2028}\u{2029}]"),
                _ => out.push(c),
            }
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
pub(crate) fn push_escaped_regex_literal(out: &mut String, c: char) {
    if r"\.+*?()|[]{}^$#-&~".contains(c) {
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
                },
                PropEntry {
                    name: k_a,
                    schema: nullable_num,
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
