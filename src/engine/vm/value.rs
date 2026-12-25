//! Engine-private 16-byte `Copy + 'static` [`ValueHandle`] and COW [`ValueArena`] with lazy
//! open-addressed hash indexing (`> 16` entries) for `ArenaObject`.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::{self, Write as _};
use core::mem::{align_of, size_of};

use crate::host::Rng;
use crate::model::columnar::hash::{hash_bytes, runtime_hash_seed};
use crate::model::columnar::{StringView, TimeUnit};

/// Discriminant tag stored in byte 0 of every 16-byte [`ValueHandle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ValueTag {
    /// Explicit JSON/SQL `null`.
    Null = 0,
    /// Absent / missing field sentinel.
    Absent = 1,
    /// Boolean scalar.
    Bool = 2,
    /// Inline signed 64-bit integer.
    Int = 3,
    /// Inline IEEE-754 64-bit float.
    Float = 4,
    /// Inline days since Unix epoch.
    Date32 = 5,
    /// Inline 64-bit timestamp.
    Timestamp64 = 6,
    /// Inline 64-bit scaled decimal.
    Decimal64 = 7,
    /// Inline UTF-8 string (`0..=12` bytes).
    StrInline = 8,
    /// Out-of-line UTF-8 string span `(buf_id, offset, len)`.
    StrSpan = 9,
    /// Inline binary bytes (`0..=12` bytes).
    BytesInline = 10,
    /// Out-of-line binary span `(buf_id, offset, len)`.
    BytesSpan = 11,
    /// Tape node reference `(doc_id, node_idx)`.
    TreeNode = 12,
    /// Parquet VARIANT v1 encoded span `(buf_id, offset, len)`.
    VariantRef = 13,
    /// Cold [`ValueArena`] array slot.
    ArenaArr = 14,
    /// Cold [`ValueArena`] object slot.
    ArenaObj = 15,
    /// Cold [`ValueArena`] 128-bit scaled decimal slot.
    ArenaDecimal128 = 16,
    /// Cold [`ValueArena`] arbitrary-precision integer slot.
    ArenaBigInt = 17,
    /// Inline unsigned 64-bit integer.
    UInt = 18,
    /// Inline first-class value closure `(func_id: u32, env_id: u32)`.
    Closure = 19,
    /// Inline compiled pattern/grammar handle `(pat_kind: u8, slot: u32)`.
    Pattern = 20,
    /// Cold [`ValueArena`] fact/attribute annotated value slot.
    Annotated = 21,
}

#[inline(always)]
const fn put_u32(raw: &mut [u8; 16], off: usize, v: u32) {
    let b = v.to_le_bytes();
    (raw[off], raw[off + 1], raw[off + 2], raw[off + 3]) = (b[0], b[1], b[2], b[3]);
}

#[inline(always)]
const fn get_u32(raw: &[u8; 16], off: usize) -> u32 {
    u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
}

/// Exact 16-byte `Copy + 'static` engine-private logical value handle used by `JqVm`.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub struct ValueHandle {
    raw: [u8; 16],
}

const _: () = assert!(size_of::<ValueHandle>() == 16 && align_of::<ValueHandle>() == 8);

impl fmt::Debug for ValueHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ValueHandle({:?})", self.tag())
    }
}

impl Default for ValueHandle {
    #[inline]
    fn default() -> Self {
        Self::NULL
    }
}

macro_rules! vh_methods {
    (
        ctors: $(#[doc = $cd:expr] $cn:ident($($ca:ident : $ct:ty),*) => $cb:expr),* $(,)?;
        getters: $(#[doc = $gd:expr] $gn:ident($gs:ident) -> $gr:ty : $gp:pat => $gb:expr),* $(,)?
    ) => {
        $(
            #[doc = $cd]
            #[inline(always)]
            #[must_use]
            pub const fn $cn($($ca: $ct),*) -> Self { $cb }
        )*
        $(
            #[doc = $gd]
            #[inline(always)]
            #[must_use]
            pub const fn $gn(self) -> Option<$gr> {
                if matches!(self.tag(), $gp) { let $gs = self; Some($gb) } else { None }
            }
        )*
    };
}

impl ValueHandle {
    /// Constant `null` handle.
    pub const NULL: Self = Self { raw: [0; 16] };
    /// Constant `absent` handle.
    pub const ABSENT: Self = Self::from_words(ValueTag::Absent, 0, 0, 0);
    /// Maximum inline string/bytes length, matching [`StringView`]'s 12-byte inline limit.
    pub const MAX_INLINE_LEN: usize = 12;

    /// Returns the discriminant [`ValueTag`] of this handle.
    #[inline(always)]
    #[must_use]
    pub const fn tag(self) -> ValueTag {
        use ValueTag::*;
        const TAGS: [ValueTag; 22] = [
            Null,
            Absent,
            Bool,
            Int,
            Float,
            Date32,
            Timestamp64,
            Decimal64,
            StrInline,
            StrSpan,
            BytesInline,
            BytesSpan,
            TreeNode,
            VariantRef,
            ArenaArr,
            ArenaObj,
            ArenaDecimal128,
            ArenaBigInt,
            UInt,
            Closure,
            Pattern,
            Annotated,
        ];
        if (self.raw[0] as usize) < TAGS.len() {
            TAGS[self.raw[0] as usize]
        } else {
            Null
        }
    }

    #[inline(always)]
    const fn from_words(tag: ValueTag, w0: u32, w1: u32, w2: u32) -> Self {
        let mut raw = [0u8; 16];
        raw[0] = tag as u8;
        put_u32(&mut raw, 4, w0);
        put_u32(&mut raw, 8, w1);
        put_u32(&mut raw, 12, w2);
        Self { raw }
    }

    #[inline(always)]
    const fn from_bits_u64(tag: ValueTag, b1: u8, b2: u8, b3: u8, v: u64) -> Self {
        let mut raw = [0u8; 16];
        (raw[0], raw[1], raw[2], raw[3]) = (tag as u8, b1, b2, b3);
        put_u32(&mut raw, 8, v as u32);
        put_u32(&mut raw, 12, (v >> 32) as u32);
        Self { raw }
    }

    #[inline(always)]
    const fn get_u64(self) -> u64 {
        (get_u32(&self.raw, 8) as u64) | ((get_u32(&self.raw, 12) as u64) << 32)
    }

    #[inline]
    fn try_inline(tag: ValueTag, bytes: &[u8]) -> Option<Self> {
        if bytes.len() > Self::MAX_INLINE_LEN {
            return None;
        }
        let mut raw = [0u8; 16];
        (raw[0], raw[1]) = (tag as u8, bytes.len() as u8);
        raw[4..4 + bytes.len()].copy_from_slice(bytes);
        Some(Self { raw })
    }

    vh_methods! {
        ctors:
            /// Creates a boolean handle.
            from_bool(b: bool) => Self::from_bits_u64(ValueTag::Bool, b as u8, 0, 0, 0),
            /// Creates a signed 64-bit integer handle.
            from_i64(v: i64) => Self::from_bits_u64(ValueTag::Int, 0, 0, 0, v as u64),
            /// Creates an unsigned 64-bit integer handle.
            from_u64(v: u64) => Self::from_bits_u64(ValueTag::UInt, 0, 0, 0, v),
            /// Creates an IEEE-754 64-bit float handle.
            from_f64(v: f64) => Self::from_bits_u64(ValueTag::Float, 0, 0, 0, v.to_bits()),
            /// Creates a `Date32` handle (days since Unix epoch).
            from_date32(days: i32) => Self::from_words(ValueTag::Date32, days as u32, 0, 0),
            /// Creates a `Timestamp64` handle preserving `ticks`, `tz_id`, and `unit`.
            from_timestamp64(ticks: i64, tz_id: u16, unit: TimeUnit) => {
                let [lo, hi] = tz_id.to_le_bytes();
                Self::from_bits_u64(ValueTag::Timestamp64, unit as u8, lo, hi, ticks as u64)
            },
            /// Creates a `Decimal64` handle preserving `val`, `prec`, and `scale`.
            from_decimal64(val: i64, prec: u8, scale: i8) => Self::from_bits_u64(ValueTag::Decimal64, prec, scale as u8, 0, val as u64),
            /// Creates a `TreeNode` handle referencing `(doc_id, node_idx)`.
            from_tree_node(doc_id: u32, node_idx: u32) => Self::from_words(ValueTag::TreeNode, doc_id, node_idx, 0),
            /// Creates an out-of-line UTF-8 string span referencing `VmStore.buffers`.
            from_str_span(buf_id: u32, offset: u32, len: u32) => Self::from_words(ValueTag::StrSpan, buf_id, offset, len),
            /// Creates an out-of-line binary span referencing `VmStore.buffers`.
            from_bytes_span(buf_id: u32, offset: u32, len: u32) => Self::from_words(ValueTag::BytesSpan, buf_id, offset, len),
            /// Creates a Parquet VARIANT v1 span handle referencing `VmStore.buffers`.
            from_variant_ref(buf_id: u32, offset: u32, len: u32) => Self::from_words(ValueTag::VariantRef, buf_id, offset, len),
            /// Creates a cold-arena handle for an array container slot.
            from_arena_array(slot: u32) => Self::from_words(ValueTag::ArenaArr, slot, 0, 0),
            /// Creates a cold-arena handle for an object container slot.
            from_arena_object(slot: u32) => Self::from_words(ValueTag::ArenaObj, slot, 0, 0),
            /// Creates a cold-arena handle for a 128-bit decimal slot.
            from_arena_decimal128(slot: u32) => Self::from_words(ValueTag::ArenaDecimal128, slot, 0, 0),
            /// Creates a cold-arena handle for a big-integer slot.
            from_arena_bigint(slot: u32) => Self::from_words(ValueTag::ArenaBigInt, slot, 0, 0),
            /// Creates an inline first-class closure handle `(func_id, env_id)`.
            from_closure(func_id: u32, env_id: u32) => Self::from_words(ValueTag::Closure, func_id, env_id, 0),
            /// Creates an inline compiled pattern/grammar handle `(kind, slot)`.
            from_pattern(kind: u8, slot: u32) => {
                let mut h = Self::from_words(ValueTag::Pattern, slot, 0, 0);
                h.raw[1] = kind;
                h
            },
            /// Creates a cold-arena handle for a fact/attribute annotated value slot.
            from_annotated(slot: u32) => Self::from_words(ValueTag::Annotated, slot, 0, 0);
        getters:
            /// Extracts a boolean value if tagged [`ValueTag::Bool`].
            as_bool(s) -> bool : ValueTag::Bool => s.raw[1] != 0,
            /// Extracts an `i64` if tagged [`ValueTag::Int`].
            as_i64(s) -> i64 : ValueTag::Int => s.get_u64() as i64,
            /// Extracts a `u64` if tagged [`ValueTag::UInt`].
            as_u64(s) -> u64 : ValueTag::UInt => s.get_u64(),
            /// Extracts an `f64` if tagged [`ValueTag::Float`].
            as_f64(s) -> f64 : ValueTag::Float => f64::from_bits(s.get_u64()),
            /// Extracts `days: i32` if tagged [`ValueTag::Date32`].
            as_date32(s) -> i32 : ValueTag::Date32 => get_u32(&s.raw, 4) as i32,
            /// Extracts `(ticks, tz_id, unit)` if tagged [`ValueTag::Timestamp64`].
            as_timestamp64(s) -> (i64, u16, TimeUnit) : ValueTag::Timestamp64 => (
                s.get_u64() as i64,
                u16::from_le_bytes([s.raw[2], s.raw[3]]),
                match s.raw[1] { 0 => TimeUnit::Second, 1 => TimeUnit::Millisecond, 3 => TimeUnit::Nanosecond, _ => TimeUnit::Microsecond }
            ),
            /// Extracts `(val, prec, scale)` if tagged [`ValueTag::Decimal64`].
            as_decimal64(s) -> (i64, u8, i8) : ValueTag::Decimal64 => (s.get_u64() as i64, s.raw[1], s.raw[2] as i8),
            /// Extracts `(doc_id, node_idx)` if tagged [`ValueTag::TreeNode`].
            as_tree_node(s) -> (u32, u32) : ValueTag::TreeNode => (get_u32(&s.raw, 4), get_u32(&s.raw, 8)),
            /// Extracts `(buf_id, offset, len)` for `StrSpan`, `BytesSpan`, or `VariantRef`.
            as_span(s) -> (u32, u32, u32) : ValueTag::StrSpan | ValueTag::BytesSpan | ValueTag::VariantRef => (get_u32(&s.raw, 4), get_u32(&s.raw, 8), get_u32(&s.raw, 12)),
            /// Extracts `(func_id, env_id)` if tagged [`ValueTag::Closure`].
            as_closure(s) -> (u32, u32) : ValueTag::Closure => (get_u32(&s.raw, 4), get_u32(&s.raw, 8)),
            /// Extracts `(kind, slot)` if tagged [`ValueTag::Pattern`].
            as_pattern(s) -> (u8, u32) : ValueTag::Pattern => (s.raw[1], get_u32(&s.raw, 4)),
            /// Extracts the [`ValueArena`] slot index for any `Arena*` or `Annotated` handle.
            arena_slot(s) -> u32 : ValueTag::ArenaArr | ValueTag::ArenaObj | ValueTag::ArenaDecimal128 | ValueTag::ArenaBigInt | ValueTag::Annotated => get_u32(&s.raw, 4),
    }

    /// Packs a UTF-8 string of `<= 12` bytes inline, or returns `None` if longer.
    #[inline]
    #[must_use]
    pub fn try_str_inline(bytes: &[u8]) -> Option<Self> {
        Self::try_inline(ValueTag::StrInline, bytes)
    }
    /// Packs raw bytes of `<= 12` bytes inline, or returns `None` if longer.
    #[inline]
    #[must_use]
    pub fn try_bytes_inline(bytes: &[u8]) -> Option<Self> {
        Self::try_inline(ValueTag::BytesInline, bytes)
    }
    /// Converts an inline [`StringView`] (`<= 12 B`) directly into an inline [`ValueHandle`].
    #[inline]
    #[must_use]
    pub fn from_inline_string_view(sv: StringView, is_binary: bool) -> Option<Self> {
        Self::try_inline(
            if is_binary {
                ValueTag::BytesInline
            } else {
                ValueTag::StrInline
            },
            sv.inline_bytes()?,
        )
    }
    #[inline]
    pub(super) const fn with_arena_slot(self, slot: u32) -> Self {
        Self::from_words(self.tag(), slot, 0, 0)
    }

    /// Returns inline bytes if tagged [`ValueTag::StrInline`] or [`ValueTag::BytesInline`].
    #[inline]
    #[must_use]
    pub fn inline_bytes(&self) -> Option<&[u8]> {
        matches!(self.tag(), ValueTag::StrInline | ValueTag::BytesInline)
            .then(|| &self.raw[4..4 + (self.raw[1] as usize).min(Self::MAX_INLINE_LEN)])
    }
}

/// Maximum `u64` magnitude limbs permitted in [`BigIntVal`] (`4096` limbs ≈ 262,144 bits).
pub const MAX_BIGINT_LIMBS: usize = 4096;

/// Arbitrary-precision signed integer stored in [`ValueArena`] (little-endian `u64` limbs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BigIntVal {
    /// `true` if strictly negative (canonical zero has `neg = false` and empty `limbs`).
    pub neg: bool,
    /// Little-endian 64-bit unsigned magnitude limbs with no trailing zero limbs.
    pub limbs: Vec<u64>,
}

impl BigIntVal {
    /// Constructs a canonical [`BigIntVal`] from a signed 128-bit integer.
    #[must_use]
    pub fn from_i128(v: i128) -> Self {
        let m = v.unsigned_abs();
        let limbs = match (m as u64, (m >> 64) as u64) {
            (0, 0) => Vec::new(),
            (lo, 0) => vec![lo],
            (lo, hi) => vec![lo, hi],
        };
        Self {
            neg: v < 0 && !limbs.is_empty(),
            limbs,
        }
    }

    /// Parses an arbitrary-length signed base-10 ASCII integer (`-?[0-9]+`), rejecting inputs
    /// that exceed `MAX_BIGINT_LIMBS`.
    #[must_use]
    pub fn parse_decimal_ascii(s: &str) -> Option<Self> {
        let bytes = s.as_bytes();
        let (neg, digits) = match bytes.first() {
            Some(b'-') => (true, &bytes[1..]),
            Some(b'+') => (false, &bytes[1..]),
            Some(_) => (false, bytes),
            None => return None,
        };
        if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
            return None;
        }
        let trimmed = digits
            .iter()
            .position(|&b| b != b'0')
            .map_or(&digits[digits.len()..], |p| &digits[p..]);
        if trimmed.len() > MAX_BIGINT_LIMBS * 20 {
            return None;
        }
        let mut limbs: Vec<u64> = Vec::new();
        for chunk in trimmed.chunks(9) {
            let mut val = 0u64;
            for &b in chunk {
                val = val * 10 + u64::from(b - b'0');
            }
            let factor = u128::from(10u64.pow(chunk.len() as u32));
            let mut carry = u128::from(val);
            for limb in &mut limbs {
                let p = u128::from(*limb) * factor + carry;
                (*limb, carry) = (p as u64, p >> 64);
            }
            if carry != 0 {
                if limbs.len() >= MAX_BIGINT_LIMBS {
                    return None;
                }
                limbs.push(carry as u64);
            }
        }
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        Some(Self {
            neg: neg && !limbs.is_empty(),
            limbs,
        })
    }

    /// Attempts lossless conversion to `i128`.
    #[must_use]
    pub fn to_i128(&self) -> Option<i128> {
        let mag = match self.limbs.as_slice() {
            [] => return Some(0),
            &[lo] => u128::from(lo),
            &[lo, hi] => u128::from(lo) | (u128::from(hi) << 64),
            _ => return None,
        };
        if !self.neg {
            i128::try_from(mag).ok()
        } else if mag == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else {
            i128::try_from(mag).ok().map(|v| -v)
        }
    }

    fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
        a.len()
            .cmp(&b.len())
            .then_with(|| a.iter().rev().cmp(b.iter().rev()))
    }

    /// Compares two canonical [`BigIntVal`]s in exact integer order.
    #[must_use]
    pub fn cmp_exact(&self, other: &Self) -> Ordering {
        if self.limbs.is_empty() && other.limbs.is_empty() {
            return Ordering::Equal;
        }
        if self.neg != other.neg {
            return other.neg.cmp(&self.neg);
        }
        let ord = Self::cmp_mag(&self.limbs, &other.limbs);
        if self.neg { ord.reverse() } else { ord }
    }

    fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
        let (n, mut carry) = (a.len().max(b.len()), 0u128);
        let mut out = Vec::with_capacity(n + 1);
        for i in 0..n {
            let s = u128::from(a.get(i).copied().unwrap_or(0))
                + u128::from(b.get(i).copied().unwrap_or(0))
                + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        out
    }

    fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
        let (mut out, mut borrow) = (Vec::with_capacity(a.len()), 0u64);
        for (i, &av) in a.iter().enumerate() {
            let (d1, c1) = av.overflowing_sub(b.get(i).copied().unwrap_or(0));
            let (d2, c2) = d1.overflowing_sub(borrow);
            out.push(d2);
            borrow = u64::from(c1 || c2);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    /// Exact arbitrary-precision signed addition.
    #[must_use]
    pub fn add_exact(&self, other: &Self) -> Self {
        if self.limbs.is_empty() {
            return other.clone();
        }
        if other.limbs.is_empty() {
            return self.clone();
        }
        let (neg, limbs) = if self.neg == other.neg {
            (self.neg, Self::add_mag(&self.limbs, &other.limbs))
        } else {
            match Self::cmp_mag(&self.limbs, &other.limbs) {
                Ordering::Equal => (false, Vec::new()),
                Ordering::Greater => (self.neg, Self::sub_mag(&self.limbs, &other.limbs)),
                Ordering::Less => (other.neg, Self::sub_mag(&other.limbs, &self.limbs)),
            }
        };
        Self {
            neg: neg && !limbs.is_empty(),
            limbs,
        }
    }

    /// Exact unary negation.
    #[must_use]
    pub fn negate(&self) -> Self {
        Self {
            neg: !self.neg && !self.limbs.is_empty(),
            limbs: self.limbs.clone(),
        }
    }

    /// Exact arbitrary-precision signed addition, enforcing `MAX_BIGINT_LIMBS`.
    pub fn try_add_exact(&self, other: &Self) -> Result<Self, &'static str> {
        if self.limbs.len().max(other.limbs.len()) > MAX_BIGINT_LIMBS {
            return Err("BigInt exceeds maximum precision limit");
        }
        let res = self.add_exact(other);
        if res.limbs.len() > MAX_BIGINT_LIMBS {
            return Err("BigInt exceeds maximum precision limit");
        }
        Ok(res)
    }

    /// Exact arbitrary-precision signed subtraction (`self - other`), enforcing `MAX_BIGINT_LIMBS`.
    pub fn try_sub_exact(&self, other: &Self) -> Result<Self, &'static str> {
        self.try_add_exact(&other.negate())
    }

    /// Exact arbitrary-precision signed multiplication (`self * other`), enforcing `MAX_BIGINT_LIMBS`.
    pub fn try_mul_exact(&self, other: &Self) -> Result<Self, &'static str> {
        if self.limbs.is_empty() || other.limbs.is_empty() {
            return Ok(Self {
                neg: false,
                limbs: Vec::new(),
            });
        }
        if self.limbs.len().saturating_add(other.limbs.len()) > MAX_BIGINT_LIMBS + 1 {
            return Err("BigInt multiplication exceeds maximum precision limit");
        }
        let res = self.mul_exact(other);
        if res.limbs.len() > MAX_BIGINT_LIMBS {
            return Err("BigInt multiplication exceeds maximum precision limit");
        }
        Ok(res)
    }

    /// Exact truncated remainder (`self % other`), enforcing `MAX_BIGINT_LIMBS`.
    pub fn try_rem_exact(&self, other: &Self) -> Result<Option<Self>, &'static str> {
        if self.limbs.len() > MAX_BIGINT_LIMBS || other.limbs.len() > MAX_BIGINT_LIMBS {
            return Err("BigInt remainder exceeds maximum precision limit");
        }
        Ok(self.rem_exact(other))
    }

    /// Exact arbitrary-precision signed multiplication (`self * other`).
    #[must_use]
    pub fn mul_exact(&self, other: &Self) -> Self {
        if self.limbs.is_empty() || other.limbs.is_empty() {
            return Self {
                neg: false,
                limbs: Vec::new(),
            };
        }
        let mut out = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = u128::from(a) * u128::from(b) + u128::from(out[i + j]) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            out[i + other.limbs.len()] = carry as u64;
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        Self {
            neg: (self.neg != other.neg) && !out.is_empty(),
            limbs: out,
        }
    }

    /// Exact truncated remainder (`self % other`), returning `None` if `other` is zero.
    #[must_use]
    pub fn rem_exact(&self, other: &Self) -> Option<Self> {
        if other.limbs.is_empty() {
            return None;
        }
        if self.limbs.is_empty() {
            return Some(Self {
                neg: false,
                limbs: Vec::new(),
            });
        }
        if Self::cmp_mag(&self.limbs, &other.limbs) == Ordering::Less {
            return Some(self.clone());
        }
        // Single-limb fast path.
        if other.limbs.len() == 1 {
            let d = u128::from(other.limbs[0]);
            let mut rem = 0u128;
            for &limb in self.limbs.iter().rev() {
                rem = ((rem << 64) | u128::from(limb)) % d;
            }
            let limbs = if rem == 0 {
                Vec::new()
            } else {
                vec![rem as u64]
            };
            return Some(Self {
                neg: self.neg && !limbs.is_empty(),
                limbs,
            });
        }
        // Binary long division on magnitude for multi-limb divisors.
        let mut rem = Self {
            neg: false,
            limbs: Vec::new(),
        };
        let div_abs = Self {
            neg: false,
            limbs: other.limbs.clone(),
        };
        let total_bits = self.limbs.len() * 64;
        for bit in (0..total_bits).rev() {
            // rem <<= 1
            let mut carry = (self.limbs[bit / 64] >> (bit % 64)) & 1;
            for l in &mut rem.limbs {
                let nc = *l >> 63;
                *l = (*l << 1) | carry;
                carry = nc;
            }
            if carry != 0 {
                rem.limbs.push(carry);
            }
            if Self::cmp_mag(&rem.limbs, &div_abs.limbs) != Ordering::Less {
                rem.limbs = Self::sub_mag(&rem.limbs, &div_abs.limbs);
            }
        }
        Some(Self {
            neg: self.neg && !rem.limbs.is_empty(),
            limbs: rem.limbs,
        })
    }

    /// Attempts lossless conversion to `i64`.
    #[must_use]
    pub fn to_i64(&self) -> Option<i64> {
        self.to_i128().and_then(|v| i64::try_from(v).ok())
    }

    #[must_use]
    pub(crate) fn mul_pow10(&self, mut exp: u32) -> Self {
        if self.limbs.is_empty() || exp == 0 {
            return self.clone();
        }
        let mut limbs = self.limbs.clone();
        while exp > 0 {
            let step = exp.min(9);
            let factor = u128::from(10u64.pow(step));
            let mut carry = 0u128;
            for limb in &mut limbs {
                let p = u128::from(*limb) * factor + carry;
                (*limb, carry) = (p as u64, p >> 64);
            }
            if carry != 0 {
                limbs.push(carry as u64);
            }
            exp -= step;
        }
        Self {
            neg: self.neg,
            limbs,
        }
    }

    #[must_use]
    pub(crate) fn cmp_f64(&self, f: f64) -> Option<Ordering> {
        if f.is_nan() {
            return None;
        }
        let sign = |neg: bool| {
            if neg {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        };
        if f.is_infinite() {
            return Some(sign(f.is_sign_positive()));
        }
        if self.limbs.is_empty() {
            return Some(if f == 0.0 {
                Ordering::Equal
            } else {
                sign(f.is_sign_positive())
            });
        }
        if f == 0.0 || self.neg != f.is_sign_negative() {
            return Some(sign(self.neg));
        }
        let bits = f.to_bits();
        let (er, frac) = (((bits >> 52) & 0x7FF) as i32, bits & ((1u64 << 52) - 1));
        let (mant, exp2) = if er == 0 {
            (frac, -1074)
        } else {
            ((1u64 << 52) | frac, er - 1075)
        };
        let sb = (self.limbs.len() - 1) * 64
            + (64 - self.limbs.last().unwrap().leading_zeros() as usize);
        let fb = exp2 + (64 - mant.leading_zeros() as i32);
        let mag_ord = if fb <= 0 {
            Ordering::Greater
        } else if (sb as i64) != i64::from(fb) {
            (sb as i64).cmp(&i64::from(fb))
        } else if exp2 < 0 {
            (self.limbs[0] as f64)
                .partial_cmp(&f.abs())
                .unwrap_or(Ordering::Equal)
        } else {
            let (w, b) = ((exp2 as usize) / 64, (exp2 as usize) % 64);
            let f_hi = if b > 0 { mant >> (64 - b) } else { 0 };
            self.limbs
                .get(w + 1)
                .copied()
                .unwrap_or(0)
                .cmp(&f_hi)
                .then_with(|| self.limbs.get(w).copied().unwrap_or(0).cmp(&(mant << b)))
                .then_with(|| {
                    self.limbs[..w.min(self.limbs.len())]
                        .iter()
                        .any(|&x| x != 0)
                        .cmp(&false)
                })
        };
        Some(if self.neg { mag_ord.reverse() } else { mag_ord })
    }

    #[must_use]
    pub(crate) fn to_f64(&self) -> f64 {
        let acc = self.limbs.iter().rev().fold(0.0f64, |a, &l| {
            a * 18_446_744_073_709_551_616.0 + (l as f64)
        });
        if self.neg { -acc } else { acc }
    }

    /// Formats this integer as a canonical base-10 ASCII string (`"0"`, `"-123..."`, etc.),
    /// returning `Err` if limb count exceeds `MAX_BIGINT_LIMBS`.
    pub fn try_to_decimal_string(&self) -> Result<String, &'static str> {
        if self.limbs.len() > MAX_BIGINT_LIMBS {
            return Err("BigInt exceeds maximum precision limit");
        }
        Ok(self.to_decimal_string())
    }

    /// Formats this integer as a canonical base-10 ASCII string (`"0"`, `"-123..."`, etc.).
    #[must_use]
    pub fn to_decimal_string(&self) -> String {
        if self.limbs.is_empty() {
            return String::from("0");
        }
        if self.limbs.len() > MAX_BIGINT_LIMBS {
            return String::from("0");
        }
        let (mut work, mut chunks) = (self.limbs.clone(), Vec::new());
        while !work.is_empty() {
            let mut rem = 0u128;
            for limb in work.iter_mut().rev() {
                let cur = (rem << 64) | u128::from(*limb);
                (*limb, rem) = ((cur / 1_000_000_000) as u64, cur % 1_000_000_000);
            }
            while work.last() == Some(&0) {
                work.pop();
            }
            chunks.push(rem as u32);
        }
        let mut out = String::with_capacity(chunks.len() * 9 + 1);
        if self.neg {
            out.push('-');
        }
        if let Some((&first, rest)) = chunks.split_last() {
            let _ = write!(&mut out, "{first}");
            for &c in rest.iter().rev() {
                let _ = write!(&mut out, "{c:09}");
            }
        }
        out
    }
}

/// Bitflag marking an arena slot as DAG-shared (must clone on mutation).
pub const ARENA_FLAG_SHARED: u8 = 1 << 0;
/// Bitflag marking an arena slot as allocated before the current chunk boundary.
pub const ARENA_FLAG_OLD: u8 = 1 << 1;
const ARENA_FLAG_DIRTY: u8 = 1 << 2;
const OBJ_HASH_THRESHOLD: usize = 16;

#[inline]
fn key_bytes<'k, 's: 'k>(
    k: &'k ValueHandle,
    span: &impl Fn(u32, u32, u32) -> &'s [u8],
) -> &'k [u8] {
    k.inline_bytes()
        .or_else(|| k.as_span().map(|(b, o, l)| span(b, o, l)))
        .unwrap_or(&[])
}

/// Ordered object container with lazy O(1) open-addressed hash index when `entries.len() > 16`.
#[derive(Debug, Clone)]
pub struct ArenaObject {
    /// Ordered `(key, value)` entries in insertion order.
    pub entries: Vec<(ValueHandle, ValueHandle)>,
    index: Option<(u64, Vec<u32>)>,
}

impl PartialEq for ArenaObject {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}
impl Eq for ArenaObject {}

impl ArenaObject {
    /// Creates an [`ArenaObject`] from insertion-ordered `entries`.
    #[inline]
    #[must_use]
    pub fn new(entries: Vec<(ValueHandle, ValueHandle)>) -> Self {
        Self {
            entries,
            index: None,
        }
    }

    /// Returns `true` if the open-addressed hash index is currently materialized.
    #[inline]
    #[must_use]
    pub const fn has_hash_index(&self) -> bool {
        self.index.is_some()
    }

    fn build_index<'s>(
        entries: &[(ValueHandle, ValueHandle)],
        seed: u64,
        span: &impl Fn(u32, u32, u32) -> &'s [u8],
    ) -> (u64, Vec<u32>) {
        let cap = (entries.len() * 2).max(32).next_power_of_two();
        let (mask, mut buckets) = (cap - 1, vec![u32::MAX; cap]);
        for (i, (k, _)) in entries.iter().enumerate() {
            let mut s = (hash_bytes(key_bytes(k, span), seed) as usize) & mask;
            while buckets[s] != u32::MAX {
                s = (s + 1) & mask;
            }
            buckets[s] = i as u32;
        }
        (seed, buckets)
    }

    pub(crate) fn lookup_or_index<'s>(
        &mut self,
        key: &[u8],
        seed: u64,
        span: impl Fn(u32, u32, u32) -> &'s [u8],
    ) -> Option<usize> {
        if self.entries.len() > OBJ_HASH_THRESHOLD && self.index.is_none() {
            self.index = Some(Self::build_index(&self.entries, seed, &span));
        }
        let Some((sd, buckets)) = &self.index else {
            return self
                .entries
                .iter()
                .position(|(k, _)| key_bytes(k, &span) == key);
        };
        let mask = buckets.len() - 1;
        let mut s = (hash_bytes(key, *sd) as usize) & mask;
        while buckets[s] != u32::MAX {
            let e = buckets[s] as usize;
            if key_bytes(&self.entries[e].0, &span) == key {
                return Some(e);
            }
            s = (s + 1) & mask;
        }
        None
    }

    pub(crate) fn set_entry<'s>(
        &mut self,
        kb: &[u8],
        kh: ValueHandle,
        val: ValueHandle,
        seed: u64,
        span: impl Fn(u32, u32, u32) -> &'s [u8],
    ) {
        if let Some(pos) = self.lookup_or_index(kb, seed, &span) {
            self.entries[pos].1 = val;
            return;
        }
        let new_idx = self.entries.len();
        self.entries.push((kh, val));
        if self.entries.len() > OBJ_HASH_THRESHOLD {
            if let Some((sd, buckets)) = &mut self.index
                && (self.entries.len() + 1) * 2 <= buckets.len()
            {
                let mask = buckets.len() - 1;
                let mut s = (hash_bytes(kb, *sd) as usize) & mask;
                while buckets[s] != u32::MAX {
                    s = (s + 1) & mask;
                }
                buckets[s] = new_idx as u32;
            } else {
                self.index = Some(Self::build_index(&self.entries, seed, &span));
            }
        }
    }

    #[inline]
    pub(crate) fn invalidate_index(&mut self) {
        self.index = None;
    }
    #[inline]
    pub(crate) fn estimated_bytes(&self) -> usize {
        self.entries
            .len()
            .saturating_mul(32)
            .saturating_add(self.index.as_ref().map_or(0, |(_, b)| b.len() * 4))
    }
}

/// Immutable fact and attribute overlay attached to a [`ValueHandle`] via `with { ... }`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactOverlay {
    /// Underlying semantic value (never `ValueTag::Annotated`).
    pub inner: ValueHandle,
    /// Ordered `(fact_name, value)` semantic fact annotations.
    pub facts: Vec<(String, ValueHandle)>,
    /// Ordered `(attr_name, value)` markup attribute annotations.
    pub attrs: Vec<(String, ValueHandle)>,
}

/// Payload stored inside one slot of a [`ValueArena`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArenaSlotKind {
    /// Ordered array of [`ValueHandle`] elements.
    Array(Vec<ValueHandle>),
    /// Ordered `(key, value)` object with lazy O(1) hash index above 16 entries.
    Object(ArenaObject),
    /// Lossless 128-bit scaled decimal.
    Decimal128 {
        /// Unscaled 128-bit mantissa.
        value: i128,
        /// Total decimal precision (`1..=38`).
        precision: u8,
        /// Fractional decimal scale.
        scale: i8,
    },
    /// Lossless arbitrary-precision signed integer.
    BigInt(BigIntVal),
    /// Immutable fact/attribute overlay wrapping an inner value.
    Annotated(Box<FactOverlay>),
}

/// One arena slot pairing COW/generation flags with its [`ArenaSlotKind`] payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaSlot {
    /// Bitwise combination of `ARENA_FLAG_*`.
    pub flags: u8,
    /// Stored slot payload.
    pub kind: ArenaSlotKind,
}

/// Cold container/wide-scalar arena backing [`ValueHandle`]s with `SHARED` COW and dirty tracking.
#[derive(Debug, Clone)]
pub struct ValueArena {
    slots: Vec<ArenaSlot>,
    alloc_watermark: usize,
    dirty_old_slots: Vec<u32>,
    hash_seed: u64,
    live_bytes: usize,
    /// `true` once any container or wide-scalar slot has been allocated.
    pub has_live_containers: bool,
    /// Count of COW container clones triggered by mutating `ARENA_FLAG_SHARED` slots.
    pub cow_clones: u64,
}

impl Default for ValueArena {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

macro_rules! arena_alloc {
    ($(#[doc = $d:expr] $fn_name:ident($($arg:ident : $ty:ty),*) => $ctor:ident($kind:expr)),* $(,)?) => {
        $(
            #[doc = $d]
            #[inline]
            pub fn $fn_name(&mut self, $($arg: $ty),*) -> ValueHandle {
                ValueHandle::$ctor(self.push_slot($kind))
            }
        )*
    };
}

impl ValueArena {
    /// Creates an empty [`ValueArena`] with a runtime-randomized object-index hash seed.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::with_seed(runtime_hash_seed(0x243f_6a88_85a3_08d3))
    }
    /// Creates an empty [`ValueArena`] using an explicit 64-bit object-index hash `seed`.
    #[inline]
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        Self {
            slots: Vec::new(),
            alloc_watermark: 0,
            dirty_old_slots: Vec::new(),
            hash_seed: seed,
            live_bytes: 0,
            has_live_containers: false,
            cow_clones: 0,
        }
    }
    #[inline]
    fn slot_bytes(kind: &ArenaSlotKind) -> usize {
        size_of::<ArenaSlot>().saturating_add(match kind {
            ArenaSlotKind::Array(v) => v.len().saturating_mul(16),
            ArenaSlotKind::Object(o) => o.estimated_bytes(),
            ArenaSlotKind::Decimal128 { .. } => 24,
            ArenaSlotKind::BigInt(b) => b.limbs.len().saturating_mul(8),
            ArenaSlotKind::Annotated(ov) => 48 + (ov.facts.len() + ov.attrs.len()) * 40,
        })
    }
    /// Returns the 64-bit hash seed used for lazy [`ArenaObject`] hash indices.
    #[inline]
    #[must_use]
    pub const fn hash_seed(&self) -> u64 {
        self.hash_seed
    }
    /// Updates the object-index hash seed from a caller-provided [`Rng`].
    pub fn seed_from_rng(&mut self, rng: &mut impl Rng) {
        self.set_hash_seed(rng.next_u64());
    }
    /// Sets an explicit object-index hash `seed`, invalidating any cached indices.
    pub fn set_hash_seed(&mut self, seed: u64) {
        self.hash_seed = seed;
        self.slots.iter_mut().for_each(|s| {
            if let ArenaSlotKind::Object(o) = &mut s.kind {
                let before = o.estimated_bytes();
                o.invalidate_index();
                let after = o.estimated_bytes();
                self.live_bytes = self.live_bytes.saturating_sub(before.saturating_sub(after));
            }
        });
    }
    #[inline]
    fn push_slot(&mut self, kind: ArenaSlotKind) -> u32 {
        self.has_live_containers = true;
        self.live_bytes = self.live_bytes.saturating_add(Self::slot_bytes(&kind));
        let id = self.slots.len() as u32;
        self.slots.push(ArenaSlot { flags: 0, kind });
        id
    }
    #[inline]
    pub(crate) fn note_bytes_delta(&mut self, before: usize, after: usize) {
        if after >= before {
            self.live_bytes = self.live_bytes.saturating_add(after - before);
        } else {
            self.live_bytes = self.live_bytes.saturating_sub(before - after);
        }
    }
    #[inline]
    pub(crate) fn is_shared(&self, slot: u32) -> bool {
        self.slots
            .get(slot as usize)
            .is_some_and(|s| (s.flags & ARENA_FLAG_SHARED) != 0)
    }
    arena_alloc! {
        /// Allocates an array slot and returns its [`ValueHandle`].
        alloc_array(elems: Vec<ValueHandle>) => from_arena_array(ArenaSlotKind::Array(elems)),
        /// Allocates an object slot and returns its [`ValueHandle`].
        alloc_object(entries: Vec<(ValueHandle, ValueHandle)>) => from_arena_object(ArenaSlotKind::Object(ArenaObject::new(entries))),
        /// Allocates a 128-bit scaled decimal slot and returns its [`ValueHandle`].
        alloc_decimal128(value: i128, precision: u8, scale: i8) => from_arena_decimal128(ArenaSlotKind::Decimal128 { value, precision, scale }),
        /// Allocates an arbitrary-precision integer slot and returns its [`ValueHandle`].
        alloc_bigint(value: BigIntVal) => from_arena_bigint(ArenaSlotKind::BigInt(value)),
        /// Allocates an immutable fact-annotated value slot and returns its [`ValueHandle`].
        alloc_annotated(overlay: FactOverlay) => from_annotated(ArenaSlotKind::Annotated(Box::new(overlay))),
    }
    /// Marks the slot referenced by `handle` (if any) as [`ARENA_FLAG_SHARED`].
    #[inline]
    pub fn mark_shared(&mut self, handle: ValueHandle) {
        if let Some(s) = handle
            .arena_slot()
            .and_then(|id| self.slots.get_mut(id as usize))
        {
            s.flags |= ARENA_FLAG_SHARED;
        }
    }
    /// Returns an immutable reference to `slot`.
    #[inline]
    #[must_use]
    pub fn slot(&self, slot: u32) -> Option<&ArenaSlot> {
        self.slots.get(slot as usize)
    }
    pub(crate) fn slot_mut(&mut self, slot: u32) -> Option<&mut ArenaSlot> {
        self.slots.get_mut(slot as usize)
    }
    /// Returns the total number of allocated slots.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }
    /// Returns `true` if no slots are allocated.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
    pub(crate) const fn alloc_watermark(&self) -> usize {
        self.alloc_watermark
    }

    pub(crate) fn take_dirty_old_slots(&mut self) -> Vec<u32> {
        let dirty = core::mem::take(&mut self.dirty_old_slots);
        dirty.iter().for_each(|&id| {
            if let Some(s) = self.slots.get_mut(id as usize) {
                s.flags &= !ARENA_FLAG_DIRTY;
            }
        });
        dirty
    }

    pub(crate) fn seal_chunk(&mut self) {
        let _ = self.take_dirty_old_slots();
        self.slots[self.alloc_watermark..]
            .iter_mut()
            .for_each(|s| s.flags = (s.flags | ARENA_FLAG_OLD) & !ARENA_FLAG_DIRTY);
        self.alloc_watermark = self.slots.len();
    }

    pub(crate) fn prepare_container_write(&mut self, slot: u32, is_array: bool) -> u32 {
        let Some(flags) = self.slots.get(slot as usize).map(|s| s.flags) else {
            return slot;
        };
        if (flags & ARENA_FLAG_SHARED) != 0 {
            self.cow_clones += 1;
            let kind = if is_array {
                let cloned = match &self.slots[slot as usize].kind {
                    ArenaSlotKind::Array(v) => v.clone(),
                    _ => Vec::new(),
                };
                cloned.iter().for_each(|&v| self.mark_shared(v));
                ArenaSlotKind::Array(cloned)
            } else {
                let cloned = match &self.slots[slot as usize].kind {
                    ArenaSlotKind::Object(o) => o.clone(),
                    _ => ArenaObject::new(Vec::new()),
                };
                cloned
                    .entries
                    .iter()
                    .for_each(|&(_, v)| self.mark_shared(v));
                ArenaSlotKind::Object(cloned)
            };
            return self.push_slot(kind);
        }
        if (flags & ARENA_FLAG_OLD) != 0 && (flags & ARENA_FLAG_DIRTY) == 0 {
            self.slots[slot as usize].flags |= ARENA_FLAG_DIRTY;
            self.dirty_old_slots.push(slot);
        }
        slot
    }

    pub(crate) fn prepare_object_write(&mut self, slot: u32) -> u32 {
        self.prepare_container_write(slot, false)
    }

    pub(crate) fn prepare_array_write(&mut self, slot: u32) -> u32 {
        self.prepare_container_write(slot, true)
    }

    pub(crate) fn replace_compacted(&mut self, new_slots: Vec<ArenaSlot>) {
        self.live_bytes = new_slots
            .iter()
            .map(|s| Self::slot_bytes(&s.kind))
            .fold(0usize, usize::saturating_add);
        (self.has_live_containers, self.slots, self.alloc_watermark) =
            (!new_slots.is_empty(), new_slots, 0);
        self.dirty_old_slots.clear();
    }

    #[inline]
    pub(crate) const fn estimated_bytes(&self) -> usize {
        self.live_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_handle_all_tags_and_arena_cow_dirty_reset() {
        assert_eq!(ValueHandle::from_i64(-42).as_i64(), Some(-42));
        assert_eq!(ValueHandle::from_f64(3.5).as_f64(), Some(3.5));
        assert_eq!(ValueHandle::from_date32(19_782).as_date32(), Some(19_782));
        assert_eq!(
            ValueHandle::from_timestamp64(1_700_000_000_000, 1, TimeUnit::Microsecond)
                .as_timestamp64(),
            Some((1_700_000_000_000, 1, TimeUnit::Microsecond))
        );
        assert_eq!(
            ValueHandle::from_decimal64(-123_456, 10, 2).as_decimal64(),
            Some((-123_456, 10, 2))
        );
        assert_eq!(
            ValueHandle::from_tree_node(3, 99).as_tree_node(),
            Some((3, 99))
        );
        assert_eq!(
            ValueHandle::from_variant_ref(2, 16, 40).as_span(),
            Some((2, 16, 40))
        );
        assert_eq!(
            ValueHandle::try_str_inline(b"0123456789ab")
                .and_then(|h| h.inline_bytes().map(<[u8]>::to_vec)),
            Some(b"0123456789ab".to_vec())
        );
        assert!(ValueHandle::try_str_inline(b"0123456789abc").is_none());

        let mut a = ValueArena::new();
        let obj = a.alloc_object(alloc::vec![(
            ValueHandle::try_str_inline(b"k").unwrap(),
            ValueHandle::from_i64(1)
        )]);
        let s = obj.arena_slot().unwrap();
        for _ in 0..2 {
            a.seal_chunk();
            assert_eq!(a.prepare_object_write(s), s);
            assert_eq!(a.take_dirty_old_slots(), alloc::vec![s]);
        }
        a.mark_shared(obj);
        assert_ne!(a.prepare_object_write(s), s);
        assert_eq!(a.cow_clones, 1);
    }
}
