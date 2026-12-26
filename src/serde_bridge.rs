//! Opt-in `serde` compatibility bridge (`#[cfg(feature = "serde")]`, `no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use serde::de::{
    self, DeserializeSeed, EnumAccess, IntoDeserializer, MapAccess, SeqAccess, VariantAccess,
    Visitor,
};
#[cfg(feature = "fmt-json")]
use serde::ser::{
    self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};

#[cfg(feature = "fmt-json")]
use crate::formats::json::{JsonCursor, JsonEncoder, JsonKind, ParseOptions, SturyDecode as _};
use crate::model::write::{
    write_date32_bytes, write_decimal128_bytes, write_timestamp64_raw_bytes,
};
use crate::model::{Node, NodeKind, ParseError, ParseErrorKind, TreeTape, node_flags};

/// Default maximum container nesting depth for recursive [`TapeDeserializer`] calls.
pub const DEFAULT_TAPE_MAX_DEPTH: usize = 128;
const MAX_TAPE_RECURSIVE_DEPTH: usize = 256;

/// Error returned by `serde` serialization or deserialization through [`crate::serde_bridge`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeError {
    message: String,
    offset: Option<u64>,
    source: Option<ParseError>,
}

impl BridgeError {
    /// Creates a [`BridgeError`] with `message` and no byte offset.
    #[inline]
    #[must_use]
    pub fn custom_msg(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            offset: None,
            source: None,
        }
    }
    /// Creates a [`BridgeError`] from a [`ParseError`], preserving its kind and offset.
    #[inline]
    #[must_use]
    pub fn from_parse(err: ParseError) -> Self {
        Self {
            message: err.to_string(),
            offset: Some(err.offset),
            source: Some(err),
        }
    }
    /// Returns the human-readable error message.
    #[inline]
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
    /// Returns the zero-based byte offset in the input, if known.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> Option<u64> {
        self.offset
    }
    /// Returns the underlying [`ParseErrorKind`] when this error originated from a parser.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> Option<ParseErrorKind> {
        match self.source {
            Some(e) => Some(e.kind),
            None => None,
        }
    }
}

fn msg(s: &str) -> BridgeError {
    BridgeError::custom_msg(s)
}
fn depth_err() -> BridgeError {
    BridgeError::from_parse(ParseError::new(0, ParseErrorKind::DepthExceeded))
}
impl From<ParseError> for BridgeError {
    #[inline]
    fn from(e: ParseError) -> Self {
        Self::from_parse(e)
    }
}
impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl core::error::Error for BridgeError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        self.source.as_ref().map(|e| e as _)
    }
}
impl de::Error for BridgeError {
    fn custom<T: fmt::Display>(m: T) -> Self {
        Self::custom_msg(m.to_string())
    }
}
impl serde::ser::Error for BridgeError {
    fn custom<T: fmt::Display>(m: T) -> Self {
        Self::custom_msg(m.to_string())
    }
}

fn visit_ascii_number<'de, V: Visitor<'de>>(
    raw: &[u8],
    has_frac_or_exp: bool,
    offset: Option<u64>,
    visitor: V,
) -> Result<V::Value, BridgeError> {
    let err = |m: &str| BridgeError {
        message: String::from(m),
        offset,
        source: None,
    };
    let utf8 = || core::str::from_utf8(raw).map_err(|_| err("invalid UTF-8 in number"));
    if !has_frac_or_exp {
        if raw == b"-0" {
            return visitor.visit_f64(-0.0);
        }
        #[cfg(feature = "fmt-json")]
        let (iv, uv) = (
            crate::formats::json::cursor::parse_i64_raw(raw),
            crate::formats::json::cursor::parse_u64_digits(raw),
        );
        #[cfg(not(feature = "fmt-json"))]
        let (iv, uv) = (
            utf8().ok().and_then(|s| s.parse::<i64>().ok()),
            utf8().ok().and_then(|s| s.parse::<u64>().ok()),
        );
        if raw.first() == Some(&b'-') {
            if let Some(v) = iv {
                return visitor.visit_i64(v);
            }
            if let Ok(v) = utf8()?.parse::<i128>() {
                return visitor.visit_i128(v);
            }
        } else {
            if let Some(v) = uv {
                return visitor.visit_u64(v);
            }
            if let Ok(v) = utf8()?.parse::<u128>() {
                return visitor.visit_u128(v);
            }
        }
    }
    let f = utf8()?.parse::<f64>().map_err(|_| err("invalid number"))?;
    if f.is_finite() {
        visitor.visit_f64(f)
    } else {
        Err(err("number out of f64 range"))
    }
}

#[inline]
fn visit_cow_str<'de, V: Visitor<'de>>(s: Cow<'de, str>, v: V) -> Result<V::Value, BridgeError> {
    match s {
        Cow::Borrowed(b) => v.visit_borrowed_str(b),
        Cow::Owned(o) => v.visit_string(o),
    }
}
fn visit_enum_str<'de, V: Visitor<'de>>(s: Cow<'de, str>, v: V) -> Result<V::Value, BridgeError> {
    match s {
        Cow::Borrowed(b) => v.visit_enum(b.into_deserializer()),
        Cow::Owned(o) => v.visit_enum(o.into_deserializer()),
    }
}
fn format_date_ts_dec(kind: NodeKind, lo: u64, n: u32) -> String {
    let mut s = String::new();
    match kind {
        NodeKind::Date32 => write_date32_bytes(lo as i32, &mut s),
        NodeKind::Timestamp64 => write_timestamp64_raw_bytes(
            lo as i64,
            ((n >> 16) & 3) as u8,
            (n & 0xFFFF) as u16,
            &mut s,
        ),
        _ => write_decimal128_bytes(i128::from(lo as i64), ((n >> 8) & 0xFF) as i8, &mut s),
    }
    s
}

macro_rules! de_small {
    ($($fn_name:ident ($($a:ty),*) => |$s:ident, $v:ident| $body:expr),* $(,)?) => {$(
        #[inline] fn $fn_name<V: Visitor<'de>>(self, $(_: $a,)* visitor: V) -> Result<V::Value, BridgeError> { let ($s, $v) = (self, visitor); $body }
    )*};
}
macro_rules! impl_enum_access {
    ($ty:ty, |$s:ident| key => $k:expr, unit => $u:expr, de => $d:expr) => {
        impl<'de> EnumAccess<'de> for $ty {
            type Error = BridgeError;
            type Variant = Self;
            fn variant_seed<V: DeserializeSeed<'de>>(
                self,
                seed: V,
            ) -> Result<(V::Value, Self::Variant), BridgeError> {
                #[allow(unused_mut)]
                let mut $s = self;
                let k = seed.deserialize($k)?;
                Ok((k, $s))
            }
        }
        impl<'de> VariantAccess<'de> for $ty {
            type Error = BridgeError;
            #[allow(unused_variables)]
            fn unit_variant(self) -> Result<(), BridgeError> {
                let $s = self;
                $u
            }
            fn newtype_variant_seed<T: DeserializeSeed<'de>>(
                self,
                seed: T,
            ) -> Result<T::Value, BridgeError> {
                let $s = self;
                seed.deserialize($d)
            }
            fn tuple_variant<V: Visitor<'de>>(
                self,
                _: usize,
                v: V,
            ) -> Result<V::Value, BridgeError> {
                let $s = self;
                de::Deserializer::deserialize_seq($d, v)
            }
            fn struct_variant<V: Visitor<'de>>(
                self,
                _: &'static [&'static str],
                v: V,
            ) -> Result<V::Value, BridgeError> {
                let $s = self;
                de::Deserializer::deserialize_map($d, v)
            }
        }
    };
}

// 1. Direct zero-DOM JSON Deserializer backed by JsonCursor<'de>

/// Deserializes any `serde::Deserialize<'de>` value directly from UTF-8 JSON bytes (zero DOM).
#[cfg(feature = "fmt-json")]
#[inline]
pub fn from_json_slice<'de, T: serde::Deserialize<'de>>(
    bytes: &'de [u8],
) -> Result<T, BridgeError> {
    from_json_slice_with_options(bytes, ParseOptions::default())
}
/// Deserializes any `serde::Deserialize<'de>` value directly from UTF-8 JSON bytes with options.
#[cfg(feature = "fmt-json")]
pub fn from_json_slice_with_options<'de, T: serde::Deserialize<'de>>(
    bytes: &'de [u8],
    opts: ParseOptions,
) -> Result<T, BridgeError> {
    let mut de = JsonDeserializer::with_options(bytes, opts);
    if de.cur.is_eof() {
        return Err(ParseError::new(de.cur.pos(), ParseErrorKind::Empty).into());
    }
    let val = T::deserialize(&mut de)?;
    if opts.allow_trailing {
        de.cur.check_root_follow()?;
    } else {
        de.cur.finish()?;
    }
    Ok(val)
}

/// Zero-DOM `serde::Deserializer<'de>` backed directly by [`JsonCursor`].
#[cfg(feature = "fmt-json")]
#[derive(Debug, Clone)]
pub struct JsonDeserializer<'de> {
    cur: JsonCursor<'de>,
}
#[cfg(feature = "fmt-json")]
impl<'de> JsonDeserializer<'de> {
    /// Creates a new [`JsonDeserializer`] over `src` with default [`ParseOptions`].
    #[inline]
    #[must_use]
    pub fn new(src: &'de [u8]) -> Self {
        Self {
            cur: JsonCursor::new(src),
        }
    }
    /// Creates a new [`JsonDeserializer`] over `src` with custom [`ParseOptions`].
    #[inline]
    #[must_use]
    pub fn with_options(src: &'de [u8], opts: ParseOptions) -> Self {
        Self {
            cur: JsonCursor::with_options(src, opts),
        }
    }
    /// Returns a reference to the underlying [`JsonCursor`].
    #[inline]
    #[must_use]
    pub const fn cursor(&self) -> &JsonCursor<'de> {
        &self.cur
    }
}

#[cfg(feature = "fmt-json")]
macro_rules! json_de_prims { ($($df:ident => $vf:ident ($ty:ty)),* $(,)?) => {$(#[inline] fn $df<V: Visitor<'de>>(self, v: V) -> Result<V::Value, BridgeError> { v.$vf(<$ty>::decode_json(&mut self.cur)?) })*}; }
#[cfg(feature = "fmt-json")]
impl<'de> de::Deserializer<'de> for &mut JsonDeserializer<'de> {
    type Error = BridgeError;
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, BridgeError> {
        match self.cur.peek_kind()? {
            JsonKind::Null => {
                self.cur.next_null()?;
                visitor.visit_unit()
            }
            JsonKind::Bool => visitor.visit_bool(self.cur.next_bool()?),
            JsonKind::Number => {
                let off = self.cur.pos() as u64;
                let (raw, flags) = self.cur.next_number_raw()?;
                visit_ascii_number(
                    raw,
                    (flags & node_flags::HAS_FRAC_OR_EXP) != 0,
                    Some(off),
                    visitor,
                )
            }
            JsonKind::String => visit_cow_str(self.cur.next_str()?, visitor),
            JsonKind::Array => self.deserialize_seq(visitor),
            JsonKind::Object => self.deserialize_map(visitor),
        }
    }
    json_de_prims!(deserialize_bool => visit_bool(bool), deserialize_char => visit_char(char), deserialize_i8 => visit_i8(i8), deserialize_i16 => visit_i16(i16), deserialize_i32 => visit_i32(i32), deserialize_i64 => visit_i64(i64), deserialize_i128 => visit_i128(i128), deserialize_u8 => visit_u8(u8), deserialize_u16 => visit_u16(u16), deserialize_u32 => visit_u32(u32), deserialize_u64 => visit_u64(u64), deserialize_u128 => visit_u128(u128), deserialize_f32 => visit_f32(f32), deserialize_f64 => visit_f64(f64));
    de_small! {
        deserialize_str() => |s, v| visit_cow_str(s.cur.next_str()?, v),
        deserialize_string() => |s, v| visit_cow_str(s.cur.next_str()?, v),
        deserialize_identifier() => |s, v| visit_cow_str(s.cur.next_str()?, v),
        deserialize_bytes() => |s, v| match s.cur.peek_byte()? {
            b'"' => match s.cur.next_str()? { Cow::Borrowed(b) => v.visit_borrowed_bytes(b.as_bytes()), Cow::Owned(o) => v.visit_byte_buf(o.into_bytes()) },
            b'[' => v.visit_byte_buf(s.cur.next_bytes()?),
            _ => Err(ParseError::new(s.cur.pos(), ParseErrorKind::UnexpectedByte).into()),
        },
        deserialize_byte_buf() => |s, v| v.visit_byte_buf(s.cur.next_bytes()?),
        deserialize_unit() => |s, v| { s.cur.next_null()?; v.visit_unit() },
        deserialize_unit_struct(&'static str) => |s, v| { s.cur.next_null()?; v.visit_unit() },
        deserialize_option() => |s, v| if s.cur.peek_byte()? == b'n' { s.cur.next_null()?; v.visit_none() } else { v.visit_some(s) },
        deserialize_newtype_struct(&'static str) => |s, v| v.visit_newtype_struct(s),
        deserialize_seq() => |s, v| { s.cur.begin_array()?; let val = v.visit_seq(JsonAccess { de: s, first: true })?; s.cur.end_array()?; Ok(val) },
        deserialize_tuple(usize) => |s, v| s.deserialize_seq(v),
        deserialize_tuple_struct(&'static str, usize) => |s, v| s.deserialize_seq(v),
        deserialize_map() => |s, v| { s.cur.begin_object()?; let val = v.visit_map(JsonAccess { de: s, first: true })?; s.cur.end_object()?; Ok(val) },
        deserialize_struct(&'static str, &'static [&'static str]) => |s, v| s.deserialize_map(v),
        deserialize_ignored_any() => |s, v| { s.cur.skip_value()?; v.visit_unit() },
        deserialize_enum(&'static str, &'static [&'static str]) => |s, v| match s.cur.peek_byte()? {
            b'"' => visit_enum_str(s.cur.next_str()?, v),
            b'{' => {
                s.cur.begin_object()?;
                let mut first = true;
                let key = s.cur.next_key(&mut first)?.ok_or_else(|| msg("empty enum object"))?;
                let val = v.visit_enum(JsonEnumAccess { de: s, key: Some(key) })?;
                if s.cur.next_key(&mut first)?.is_some() { return Err(msg("extra keys in enum object")); }
                s.cur.end_object()?;
                Ok(val)
            }
            _ => Err(msg("expected string or object for enum")),
        },
    }
}

#[cfg(feature = "fmt-json")]
struct JsonAccess<'a, 'de> {
    de: &'a mut JsonDeserializer<'de>,
    first: bool,
}
#[cfg(feature = "fmt-json")]
impl<'de> SeqAccess<'de> for JsonAccess<'_, 'de> {
    type Error = BridgeError;
    #[inline]
    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, BridgeError> {
        if !self.de.cur.has_next(&mut self.first)? {
            return Ok(None);
        }
        seed.deserialize(&mut *self.de).map(Some)
    }
}
impl<'de> MapAccess<'de> for JsonAccess<'_, 'de> {
    type Error = BridgeError;
    #[inline]
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, BridgeError> {
        let Some(k) = self.de.cur.next_key(&mut self.first)? else {
            return Ok(None);
        };
        seed.deserialize(StrKeyDe(k)).map(Some)
    }
    #[inline]
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, BridgeError> {
        seed.deserialize(&mut *self.de)
    }
}

#[cfg(feature = "fmt-json")]
struct StrKeyDe<'de>(Cow<'de, str>);
#[cfg(feature = "fmt-json")]
macro_rules! str_key_ints { ($($df:ident => $vf:ident),* $(,)?) => {$(fn $df<V: Visitor<'de>>(self, v: V) -> Result<V::Value, BridgeError> { v.$vf(self.0.parse().map_err(|_| msg("invalid int map key"))?) })*}; }
#[cfg(feature = "fmt-json")]
impl<'de> de::Deserializer<'de> for StrKeyDe<'de> {
    type Error = BridgeError;
    #[inline]
    fn deserialize_any<V: Visitor<'de>>(self, v: V) -> Result<V::Value, BridgeError> {
        visit_cow_str(self.0, v)
    }
    str_key_ints!(deserialize_i8 => visit_i8, deserialize_i16 => visit_i16, deserialize_i32 => visit_i32, deserialize_i64 => visit_i64, deserialize_i128 => visit_i128, deserialize_u8 => visit_u8, deserialize_u16 => visit_u16, deserialize_u32 => visit_u32, deserialize_u64 => visit_u64, deserialize_u128 => visit_u128);
    de_small! {
        deserialize_identifier() => |s, v| visit_cow_str(s.0, v), deserialize_str() => |s, v| visit_cow_str(s.0, v), deserialize_string() => |s, v| visit_cow_str(s.0, v),
        deserialize_bool() => |s, v| match s.0.as_ref() { "true" => v.visit_bool(true), "false" => v.visit_bool(false), _ => Err(msg("invalid bool map key")) },
        deserialize_newtype_struct(&'static str) => |s, v| v.visit_newtype_struct(s),
        deserialize_enum(&'static str, &'static [&'static str]) => |s, v| visit_enum_str(s.0, v),
    }
    serde::forward_to_deserialize_any! { f32 f64 char bytes byte_buf option unit unit_struct seq tuple tuple_struct map struct ignored_any }
}

#[cfg(feature = "fmt-json")]
struct JsonEnumAccess<'a, 'de> {
    de: &'a mut JsonDeserializer<'de>,
    key: Option<Cow<'de, str>>,
}
#[cfg(feature = "fmt-json")]
impl_enum_access!(JsonEnumAccess<'_, 'de>, |s|
    key => StrKeyDe(s.key.take().ok_or_else(|| msg("missing enum key"))?),
    unit => { s.de.cur.next_null()?; Ok(()) },
    de => &mut *s.de
);

// 2. Multi-format TreeTape Deserializer

/// Deserializes any `serde::Deserialize<'de>` value from the root of a [`TreeTape`].
#[inline]
pub fn from_tape<'de, T: serde::Deserialize<'de>>(
    tape: &'de TreeTape<'de>,
) -> Result<T, BridgeError> {
    from_tape_at(tape, 0)
}
/// Deserializes any `serde::Deserialize<'de>` value from node `idx` of a [`TreeTape`].
#[inline]
pub fn from_tape_at<'de, T: serde::Deserialize<'de>>(
    tape: &'de TreeTape<'de>,
    idx: usize,
) -> Result<T, BridgeError> {
    T::deserialize(TapeDeserializer::new(tape, idx))
}

/// Format-agnostic `serde::Deserializer<'de>` walking a [`TreeTape`] directly.
#[derive(Debug, Clone, Copy)]
pub struct TapeDeserializer<'de> {
    tape: &'de TreeTape<'de>,
    idx: usize,
    depth: u16,
    max_depth: u16,
}

impl<'de> TapeDeserializer<'de> {
    /// Creates a [`TapeDeserializer`] positioned at preorder node index `idx` with default depth cap.
    #[inline]
    #[must_use]
    pub const fn new(tape: &'de TreeTape<'de>, idx: usize) -> Self {
        Self::with_max_depth(tape, idx, DEFAULT_TAPE_MAX_DEPTH)
    }
    /// Creates a [`TapeDeserializer`] with an explicit recursion depth cap (clamped to `<= 256`).
    #[inline]
    #[must_use]
    pub const fn with_max_depth(tape: &'de TreeTape<'de>, idx: usize, max_depth: usize) -> Self {
        Self {
            tape,
            idx,
            depth: 0,
            max_depth: if max_depth > MAX_TAPE_RECURSIVE_DEPTH {
                MAX_TAPE_RECURSIVE_DEPTH
            } else {
                max_depth
            } as u16,
        }
    }
    #[inline]
    fn child(&self, idx: usize) -> Result<Self, BridgeError> {
        if self.depth >= self.max_depth {
            return Err(depth_err());
        }
        Ok(Self {
            idx,
            depth: self.depth + 1,
            ..*self
        })
    }
    #[inline]
    fn subtree_end(&self, idx: usize, node: Node) -> usize {
        idx.saturating_add(node.n() as usize)
            .min(self.tape.nodes().len())
    }
    #[inline]
    fn enter_iter(&self, idx: usize, node: Node) -> Result<TapeIter<'de>, BridgeError> {
        Ok(TapeIter {
            de: self.child(idx)?,
            cur: idx + 1,
            end: self.subtree_end(idx, node),
            val: None,
        })
    }
    #[inline]
    fn resolve(&self) -> Result<(usize, Node), BridgeError> {
        let node = *self
            .tape
            .nodes()
            .get(self.idx)
            .ok_or_else(|| msg("tape index OOB"))?;
        if node.kind() == Some(NodeKind::Document) {
            let (end, mut cur) = (self.subtree_end(self.idx, node), self.idx + 1);
            while cur < end {
                if self.tape.nodes()[cur].kind() == Some(NodeKind::Element) {
                    return Ok((cur, self.tape.nodes()[cur]));
                }
                cur = self.tape.next_sibling(cur);
            }
        }
        Ok((self.idx, node))
    }
    fn decode_node_str(&self, node: Node) -> Result<Cow<'de, str>, BridgeError> {
        match node.kind() {
            Some(NodeKind::String | NodeKind::Text | NodeKind::Attr)
                if (node.flags() & node_flags::NEEDS_DECODE) == 0 =>
            {
                core::str::from_utf8(
                    self.tape
                        .raw_bytes(node)
                        .ok_or_else(|| msg("bad string span"))?,
                )
                .map(Cow::Borrowed)
                .map_err(|_| msg("invalid UTF-8"))
            }
            Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
                let mut out = Vec::new();
                self.tape
                    .decode_string(node, &mut out)
                    .ok_or_else(|| msg("bad string span"))?
                    .map_err(|k| msg(k.as_str()))?;
                String::from_utf8(out)
                    .map(Cow::Owned)
                    .map_err(|_| msg("invalid UTF-8"))
            }
            Some(k @ (NodeKind::Date32 | NodeKind::Timestamp64 | NodeKind::Decimal64)) => {
                Ok(Cow::Owned(format_date_ts_dec(k, node.lo(), node.n())))
            }
            _ => Err(msg("expected string node in tape")),
        }
    }
    fn decode_float<T: core::str::FromStr>(
        &self,
        node: Node,
        ff: fn(f64) -> T,
        fi: fn(i64) -> T,
        fu: fn(u64) -> T,
    ) -> Result<Option<T>, BridgeError> {
        Ok(Some(match node.kind() {
            Some(NodeKind::Float) => ff(f64::from_bits(node.lo())),
            Some(NodeKind::Int) => fi(node.lo() as i64),
            Some(NodeKind::Uint) => fu(node.lo()),
            Some(NodeKind::Number) => core::str::from_utf8(
                self.tape
                    .raw_bytes(node)
                    .ok_or_else(|| msg("bad number span"))?,
            )
            .ok()
            .and_then(|s| s.parse::<T>().ok())
            .ok_or_else(|| msg("invalid number"))?,
            Some(NodeKind::Decimal64) => {
                format_date_ts_dec(NodeKind::Decimal64, node.lo(), node.n())
                    .parse::<T>()
                    .map_err(|_| msg("invalid decimal"))?
            }
            _ => return Ok(None),
        }))
    }
    fn deserialize_seq_or_bytes<V: Visitor<'de>>(self, v: V) -> Result<V::Value, BridgeError> {
        let (idx, node) = self.resolve()?;
        match node.kind() {
            Some(NodeKind::Array) => v.visit_seq(self.enter_iter(idx, node)?),
            Some(NodeKind::Bytes) => {
                v.visit_seq(de::value::SeqDeserializer::<_, BridgeError>::new(
                    self.tape
                        .raw_bytes(node)
                        .ok_or_else(|| msg("bad bytes span"))?
                        .iter()
                        .copied(),
                ))
            }
            _ => Err(msg("expected array node in tape")),
        }
    }
}

impl<'de> de::Deserializer<'de> for TapeDeserializer<'de> {
    type Error = BridgeError;
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, BridgeError> {
        let (idx, node) = self.resolve()?;
        match node.kind() {
            Some(NodeKind::Null) => visitor.visit_unit(),
            Some(NodeKind::False) => visitor.visit_bool(false),
            Some(NodeKind::True) => visitor.visit_bool(true),
            Some(NodeKind::Int) => visitor.visit_i64(node.lo() as i64),
            Some(NodeKind::Uint) => visitor.visit_u64(node.lo()),
            Some(NodeKind::Float) => visitor.visit_f64(f64::from_bits(node.lo())),
            Some(NodeKind::Number) => visit_ascii_number(
                self.tape
                    .raw_bytes(node)
                    .ok_or_else(|| msg("bad number span"))?,
                (node.flags() & node_flags::HAS_FRAC_OR_EXP) != 0,
                None,
                visitor,
            ),
            Some(NodeKind::Decimal64) => {
                let s = format_date_ts_dec(NodeKind::Decimal64, node.lo(), node.n());
                if let Ok(f) = s.parse::<f64>()
                    && f.is_finite()
                {
                    visitor.visit_f64(f)
                } else {
                    visitor.visit_string(s)
                }
            }
            Some(
                NodeKind::String
                | NodeKind::Text
                | NodeKind::Attr
                | NodeKind::Date32
                | NodeKind::Timestamp64,
            ) => visit_cow_str(self.decode_node_str(node)?, visitor),
            Some(NodeKind::Bytes) => visitor.visit_borrowed_bytes(
                self.tape
                    .raw_bytes(node)
                    .ok_or_else(|| msg("bad bytes span"))?,
            ),
            Some(NodeKind::Array) => visitor.visit_seq(self.enter_iter(idx, node)?),
            Some(NodeKind::Object) => visitor.visit_map(self.enter_iter(idx, node)?),
            Some(NodeKind::Element) => {
                match TapeElementMap::build(self.child(idx)?, idx, self.subtree_end(idx, node)) {
                    Ok(m) => visitor.visit_map(m),
                    Err(t) => visitor.visit_string(t),
                }
            }
            _ => visitor.visit_unit(),
        }
    }
    serde::forward_to_deserialize_any! { bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 char bytes byte_buf unit unit_struct map struct identifier }
    de_small! {
        deserialize_str() => |s, v| match s.resolve()?.1 { n if n.kind() == Some(NodeKind::Decimal64) => v.visit_string(format_date_ts_dec(NodeKind::Decimal64, n.lo(), n.n())), _ => s.deserialize_any(v) },
        deserialize_string() => |s, v| s.deserialize_str(v),
        deserialize_f64() => |s, v| match s.decode_float(s.resolve()?.1, |x| x, |x| x as f64, |x| x as f64)? { Some(f) if f.is_finite() => v.visit_f64(f), Some(_) => Err(msg("number out of f64 range")), None => s.deserialize_any(v) },
        deserialize_f32() => |s, v| match s.decode_float(s.resolve()?.1, |x| x as f32, |x| x as f32, |x| x as f32)? { Some(f) if f.is_finite() => v.visit_f32(f), Some(_) => Err(msg("number out of f32 range")), None => s.deserialize_any(v) },
        deserialize_option() => |s, v| if s.resolve()?.1.kind() == Some(NodeKind::Null) { v.visit_none() } else { v.visit_some(s) },
        deserialize_newtype_struct(&'static str) => |s, v| v.visit_newtype_struct(s),
        deserialize_ignored_any() => |s, v| { let _ = s.resolve()?; v.visit_unit() },
        deserialize_seq() => |s, v| s.deserialize_seq_or_bytes(v),
        deserialize_tuple(usize) => |s, v| s.deserialize_seq_or_bytes(v),
        deserialize_tuple_struct(&'static str, usize) => |s, v| s.deserialize_seq_or_bytes(v),
        deserialize_enum(&'static str, &'static [&'static str]) => |s, v| {
            let (idx, node) = s.resolve()?;
            match node.kind() {
                Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => visit_enum_str(s.decode_node_str(node)?, v),
                Some(NodeKind::Object) => {
                    let (end, ki) = (s.subtree_end(idx, node), idx + 1);
                    let vi = s.tape.next_sibling(ki);
                    if ki >= end || vi >= end || s.tape.next_sibling(vi) < end { return Err(msg("expected single-entry enum object")); }
                    v.visit_enum(TapeEnumAccess { key: s.child(ki)?, val: s.child(vi)? })
                }
                Some(NodeKind::Element) => {
                    let cde = s.child(idx)?;
                    match TapeElementMap::build(cde, idx, s.subtree_end(idx, node)) {
                        Err(t) => visit_enum_str(Cow::Owned(t), v),
                        Ok(mut m) if m.entries.len() == 1 => { let (key, val) = m.entries.next().unwrap(); v.visit_enum(TapeElemEnumAccess { de: cde, key, val }) }
                        Ok(_) => Err(msg("expected single-entry enum element")),
                    }
                }
                _ => Err(msg("expected string or object for enum")),
            }
        },
    }
}

struct TapeIter<'de> {
    de: TapeDeserializer<'de>,
    cur: usize,
    end: usize,
    val: Option<usize>,
}
enum ElemVal {
    Node(usize),
    Seq(Vec<usize>),
    Text(String),
}
struct TapeElementMap<'de> {
    de: TapeDeserializer<'de>,
    entries: alloc::vec::IntoIter<(String, ElemVal)>,
    pending: Option<ElemVal>,
}
struct ElemValDe<'de>(TapeDeserializer<'de>, ElemVal);
struct TapeIdxSeq<'de>(TapeDeserializer<'de>, alloc::vec::IntoIter<usize>);
struct TapeEnumAccess<'de> {
    key: TapeDeserializer<'de>,
    val: TapeDeserializer<'de>,
}
struct TapeElemEnumAccess<'de> {
    de: TapeDeserializer<'de>,
    key: String,
    val: ElemVal,
}

impl<'de> SeqAccess<'de> for TapeIter<'de> {
    type Error = BridgeError;
    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, BridgeError> {
        if self.cur >= self.end {
            return Ok(None);
        }
        let idx = self.cur;
        self.cur = self.de.tape.next_sibling(idx);
        seed.deserialize(TapeDeserializer { idx, ..self.de })
            .map(Some)
    }
}
impl<'de> MapAccess<'de> for TapeIter<'de> {
    type Error = BridgeError;
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, BridgeError> {
        if self.cur >= self.end {
            return Ok(None);
        }
        let (ki, vi) = (self.cur, self.de.tape.next_sibling(self.cur));
        if vi >= self.end {
            return Ok(None);
        }
        self.val = Some(vi);
        self.cur = self.de.tape.next_sibling(vi);
        seed.deserialize(TapeDeserializer { idx: ki, ..self.de })
            .map(Some)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, BridgeError> {
        seed.deserialize(TapeDeserializer {
            idx: self
                .val
                .take()
                .ok_or_else(|| msg("next_value before next_key"))?,
            ..self.de
        })
    }
}
impl<'de> SeqAccess<'de> for TapeIdxSeq<'de> {
    type Error = BridgeError;
    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, BridgeError> {
        self.1
            .next()
            .map(|idx| seed.deserialize(TapeDeserializer { idx, ..self.0 }))
            .transpose()
    }
}
impl<'de> MapAccess<'de> for TapeElementMap<'de> {
    type Error = BridgeError;
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, BridgeError> {
        let Some((k, v)) = self.entries.next() else {
            return Ok(None);
        };
        self.pending = Some(v);
        seed.deserialize(k.into_deserializer()).map(Some)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, BridgeError> {
        match self
            .pending
            .take()
            .ok_or_else(|| msg("next_value before next_key"))?
        {
            ElemVal::Node(idx) => seed.deserialize(TapeDeserializer { idx, ..self.de }),
            other => seed.deserialize(ElemValDe(self.de, other)),
        }
    }
}

impl<'de> TapeElementMap<'de> {
    fn build(de: TapeDeserializer<'de>, idx: usize, end: usize) -> Result<Self, String> {
        let tape = de.tape;
        let (mut entries, mut kids, mut raw, mut non_ws, mut cur) = (
            Vec::new(),
            Vec::<(String, Vec<usize>)>::new(),
            String::new(),
            String::new(),
            idx + 2,
        );
        let lossy = |n| {
            tape.raw_bytes(n)
                .map_or_else(String::new, |b| String::from_utf8_lossy(b).into_owned())
        };
        while cur < end {
            let n = tape.nodes()[cur];
            match n.kind() {
                Some(NodeKind::String)
                    if cur + 1 < end && tape.nodes()[cur + 1].kind() == Some(NodeKind::Attr) =>
                {
                    entries.push((alloc::format!("@{}", lossy(n)), ElemVal::Node(cur + 1)));
                    cur += 2;
                }
                Some(NodeKind::Element) => {
                    let tag = tape
                        .nodes()
                        .get(cur + 1)
                        .map_or_else(String::new, |&t| lossy(t));
                    if let Some((_, l)) = kids.iter_mut().find(|(t, _)| *t == tag) {
                        l.push(cur);
                    } else {
                        kids.push((tag, alloc::vec![cur]));
                    }
                    cur = tape.next_sibling(cur);
                }
                Some(NodeKind::Text) => {
                    let s = de
                        .decode_node_str(n)
                        .map(Cow::into_owned)
                        .unwrap_or_else(|_| lossy(n));
                    raw.push_str(&s);
                    if !n.is_ws_only() {
                        non_ws.push_str(&s);
                    }
                    cur += 1;
                }
                _ => cur = tape.next_sibling(cur),
            }
        }
        if entries.is_empty() && kids.is_empty() {
            return Err(raw);
        }
        if !non_ws.is_empty() {
            entries.push((String::from("#text"), ElemVal::Text(non_ws)));
        }
        entries.extend(kids.into_iter().map(|(t, l)| {
            (
                t,
                if l.len() == 1 {
                    ElemVal::Node(l[0])
                } else {
                    ElemVal::Seq(l)
                },
            )
        }));
        Ok(Self {
            de,
            entries: entries.into_iter(),
            pending: None,
        })
    }
}

impl<'de> de::Deserializer<'de> for ElemValDe<'de> {
    type Error = BridgeError;
    fn deserialize_any<V: Visitor<'de>>(self, v: V) -> Result<V::Value, BridgeError> {
        match self.1 {
            ElemVal::Node(idx) => TapeDeserializer { idx, ..self.0 }.deserialize_any(v),
            ElemVal::Seq(l) => v.visit_seq(TapeIdxSeq(self.0, l.into_iter())),
            ElemVal::Text(s) => v.visit_string(s),
        }
    }
    serde::forward_to_deserialize_any! { bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier ignored_any }
}

impl_enum_access!(TapeEnumAccess<'de>, |s|
    key => s.key,
    unit => if s.val.resolve()?.1.kind() == Some(NodeKind::Null) { Ok(()) } else { Err(msg("expected null for unit variant")) },
    de => s.val
);
impl_enum_access!(TapeElemEnumAccess<'de>, |s|
    key => IntoDeserializer::<BridgeError>::into_deserializer(s.key.clone()),
    unit => match s.val {
        ElemVal::Text(ref t) if t.is_empty() => Ok(()),
        ElemVal::Node(i) if s.de.tape.nodes().get(i).copied().and_then(Node::kind) == Some(NodeKind::Null) => Ok(()),
        _ => Err(msg("expected empty/null unit variant")),
    },
    de => ElemValDe(s.de, s.val)
);

// 3. Direct compact JSON Serializer backed by JsonEncoder (SIMD escaping)

/// Serializes any `serde::Serialize` value into compact UTF-8 JSON bytes.
#[cfg(feature = "fmt-json")]
pub fn to_json_vec<T: serde::Serialize + ?Sized>(val: &T) -> Result<Vec<u8>, BridgeError> {
    let mut ser = JsonSerializer::new();
    val.serialize(&mut ser)?;
    Ok(ser.into_bytes())
}
/// Compact RFC 8259 `serde::Serializer` backed by [`JsonEncoder`].
#[cfg(feature = "fmt-json")]
#[derive(Debug, Default, Clone)]
pub struct JsonSerializer {
    enc: JsonEncoder,
}
#[cfg(feature = "fmt-json")]
impl JsonSerializer {
    /// Creates an empty [`JsonSerializer`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            enc: JsonEncoder::with_capacity(64),
        }
    }
    /// Consumes this serializer and returns the encoded JSON bytes.
    #[inline]
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.enc.into_bytes()
    }
    #[inline]
    fn open_var(&mut self, var: &str) {
        self.enc.begin_object();
        let mut f = true;
        self.enc.object_key(var, &mut f);
    }
    #[inline]
    fn begin_var(&mut self, var: &str, is_obj: bool) -> JsonCompound<'_> {
        self.open_var(var);
        if is_obj {
            self.enc.begin_object();
        } else {
            self.enc.begin_array();
        }
        JsonCompound {
            ser: self,
            first: true,
            close_outer: true,
        }
    }
}

#[cfg(feature = "fmt-json")]
macro_rules! json_ser_methods {
    (scalars: $($fn_name:ident ($ty:ty) => $m:ident ($conv:expr)),*; nulls: $($nf:ident ($($na:ty),*)),*;
     vars: $($vf:ident => $is_obj:expr),+; wraps: $($wf:ident ($($wa:ty),*)),+; fwds: $($ff:ident ($($fa:ty),*) -> $ret:ty => $body:expr),*;) => {
        $(#[inline] fn $fn_name(self, v: $ty) -> Result<(), BridgeError> { self.enc.$m($conv(v)); Ok(()) })*
        $(#[inline] fn $nf(self, $(_: $na),*) -> Result<(), BridgeError> { self.enc.write_null(); Ok(()) })*
        $(#[inline] fn $vf(self, _: &'static str, _: u32, var: &'static str, _: usize) -> Result<JsonCompound<'a>, BridgeError> { Ok(self.begin_var(var, $is_obj)) })+
        $(#[inline] fn $wf<T: serde::Serialize + ?Sized>(self, $(_: $wa,)* v: &T) -> Result<(), BridgeError> { v.serialize(self) })+
        $(#[inline] fn $ff(self, $(_: $fa),*) -> Result<$ret, BridgeError> { $body(self) })*
        #[inline] fn serialize_char(self, v: char) -> Result<(), BridgeError> { let mut b = [0u8; 4]; self.enc.write_str(v.encode_utf8(&mut b)); Ok(()) }
        #[inline] fn serialize_unit_variant(self, _: &'static str, _: u32, var: &'static str) -> Result<(), BridgeError> { self.enc.write_str(var); Ok(()) }
        #[inline] fn serialize_newtype_variant<T: serde::Serialize + ?Sized>(self, _: &'static str, _: u32, var: &'static str, v: &T) -> Result<(), BridgeError> {
            self.open_var(var); v.serialize(&mut *self)?; self.enc.end_object(); Ok(())
        }
    };
}
#[cfg(feature = "fmt-json")]
impl<'a> ser::Serializer for &'a mut JsonSerializer {
    type Ok = ();
    type Error = BridgeError;
    type SerializeSeq = JsonCompound<'a>;
    type SerializeTuple = JsonCompound<'a>;
    type SerializeTupleStruct = JsonCompound<'a>;
    type SerializeTupleVariant = JsonCompound<'a>;
    type SerializeMap = JsonCompound<'a>;
    type SerializeStruct = JsonCompound<'a>;
    type SerializeStructVariant = JsonCompound<'a>;
    json_ser_methods! {
        scalars: serialize_bool(bool) => write_bool(|v| v), serialize_i8(i8) => write_i64(i64::from), serialize_i16(i16) => write_i64(i64::from), serialize_i32(i32) => write_i64(i64::from), serialize_i64(i64) => write_i64(|v| v), serialize_i128(i128) => write_i128(|v| v), serialize_u8(u8) => write_u64(u64::from), serialize_u16(u16) => write_u64(u64::from), serialize_u32(u32) => write_u64(u64::from), serialize_u64(u64) => write_u64(|v| v), serialize_u128(u128) => write_u128(|v| v), serialize_f32(f32) => write_f32(|v| v), serialize_f64(f64) => write_f64(|v| v), serialize_str(&str) => write_str(|v| v), serialize_bytes(&[u8]) => write_bytes(|v| v);
        nulls: serialize_none(), serialize_unit(), serialize_unit_struct(&'static str);
        vars: serialize_tuple_variant => false, serialize_struct_variant => true;
        wraps: serialize_some(), serialize_newtype_struct(&'static str);
        fwds:
            serialize_seq(Option<usize>) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| { s.enc.begin_array(); Ok(JsonCompound { ser: s, first: true, close_outer: false }) },
            serialize_tuple(usize) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| s.serialize_seq(None),
            serialize_tuple_struct(&'static str, usize) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| s.serialize_seq(None),
            serialize_map(Option<usize>) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| { s.enc.begin_object(); Ok(JsonCompound { ser: s, first: true, close_outer: false }) },
            serialize_struct(&'static str, usize) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| s.serialize_map(None);
    }
}

/// Compound serializer state for sequences, tuples, maps, structs, and externally tagged variants.
#[cfg(feature = "fmt-json")]
#[derive(Debug)]
pub struct JsonCompound<'a> {
    ser: &'a mut JsonSerializer,
    first: bool,
    close_outer: bool,
}
#[cfg(feature = "fmt-json")]
macro_rules! impl_json_compound {
    (arr: $($tr:ident :: $m:ident),*; obj: $($otr:ident),+) => {
        $(impl $tr for JsonCompound<'_> { type Ok = (); type Error = BridgeError; #[inline] fn $m<T: serde::Serialize + ?Sized>(&mut self, v: &T) -> Result<(), BridgeError> { self.ser.enc.array_sep(&mut self.first); v.serialize(&mut *self.ser) } #[inline] fn end(self) -> Result<(), BridgeError> { self.ser.enc.end_array(); if self.close_outer { self.ser.enc.end_object(); } Ok(()) } })*
        $(impl $otr for JsonCompound<'_> { type Ok = (); type Error = BridgeError; #[inline] fn serialize_field<T: serde::Serialize + ?Sized>(&mut self, key: &'static str, v: &T) -> Result<(), BridgeError> { self.ser.enc.object_key(key, &mut self.first); v.serialize(&mut *self.ser) } #[inline] fn end(self) -> Result<(), BridgeError> { self.ser.enc.end_object(); if self.close_outer { self.ser.enc.end_object(); } Ok(()) } })+
        impl SerializeMap for JsonCompound<'_> {
            type Ok = (); type Error = BridgeError;
            #[inline] fn serialize_key<T: serde::Serialize + ?Sized>(&mut self, key: &T) -> Result<(), BridgeError> { key.serialize(MapKeySerializer(&mut self.ser.enc, &mut self.first)) }
            #[inline] fn serialize_value<T: serde::Serialize + ?Sized>(&mut self, v: &T) -> Result<(), BridgeError> { v.serialize(&mut *self.ser) }
            #[inline] fn end(self) -> Result<(), BridgeError> { self.ser.enc.end_object(); Ok(()) }
        }
    };
}
#[cfg(feature = "fmt-json")]
impl_json_compound! { arr: SerializeSeq::serialize_element, SerializeTuple::serialize_element, SerializeTupleStruct::serialize_field, SerializeTupleVariant::serialize_field; obj: SerializeStruct, SerializeStructVariant }

#[cfg(feature = "fmt-json")]
struct MapKeySerializer<'a>(&'a mut JsonEncoder, &'a mut bool);
#[cfg(feature = "fmt-json")]
macro_rules! key_ser_methods {
    (raw: $($f:ident ($ty:ty) => $m:ident ($conv:expr)),*; err: $($e:ident ($($a:ty),*) -> $r:ty),*) => {
        $(fn $f(self, v: $ty) -> Result<(), BridgeError> { self.0.object_key_raw(self.1, |enc| enc.$m($conv(v))); Ok(()) })*
        $(fn $e(self, $(_: $a),*) -> Result<$r, BridgeError> { Err(msg("JSON object key must be a string")) })*
        fn serialize_str(self, v: &str) -> Result<(), BridgeError> { self.0.object_key(v, self.1); Ok(()) }
        fn serialize_char(self, v: char) -> Result<(), BridgeError> { let mut b = [0u8; 4]; self.0.object_key(v.encode_utf8(&mut b), self.1); Ok(()) }
        fn serialize_some<T: serde::Serialize + ?Sized>(self, v: &T) -> Result<(), BridgeError> { v.serialize(self) }
        fn serialize_unit_variant(self, _: &'static str, _: u32, v: &'static str) -> Result<(), BridgeError> { self.0.object_key(v, self.1); Ok(()) }
        fn serialize_newtype_struct<T: serde::Serialize + ?Sized>(self, _: &'static str, v: &T) -> Result<(), BridgeError> { v.serialize(self) }
        fn serialize_newtype_variant<T: serde::Serialize + ?Sized>(self, _: &'static str, _: u32, _: &'static str, _: &T) -> Result<(), BridgeError> { Err(msg("JSON object key must be a string")) }
    };
}
#[cfg(feature = "fmt-json")]
impl ser::Serializer for MapKeySerializer<'_> {
    type Ok = ();
    type Error = BridgeError;
    type SerializeSeq = ser::Impossible<(), BridgeError>;
    type SerializeTuple = ser::Impossible<(), BridgeError>;
    type SerializeTupleStruct = ser::Impossible<(), BridgeError>;
    type SerializeTupleVariant = ser::Impossible<(), BridgeError>;
    type SerializeMap = ser::Impossible<(), BridgeError>;
    type SerializeStruct = ser::Impossible<(), BridgeError>;
    type SerializeStructVariant = ser::Impossible<(), BridgeError>;
    key_ser_methods! {
        raw: serialize_bool(bool) => write_bool(|v| v), serialize_i8(i8) => write_i64(i64::from), serialize_i16(i16) => write_i64(i64::from), serialize_i32(i32) => write_i64(i64::from), serialize_i64(i64) => write_i64(|v| v), serialize_i128(i128) => write_i128(|v| v), serialize_u8(u8) => write_u64(u64::from), serialize_u16(u16) => write_u64(u64::from), serialize_u32(u32) => write_u64(u64::from), serialize_u64(u64) => write_u64(|v| v), serialize_u128(u128) => write_u128(|v| v);
        err: serialize_f32(f32) -> (), serialize_f64(f64) -> (), serialize_bytes(&[u8]) -> (), serialize_none() -> (), serialize_unit() -> (), serialize_unit_struct(&'static str) -> (), serialize_seq(Option<usize>) -> Self::SerializeSeq, serialize_tuple(usize) -> Self::SerializeTuple, serialize_tuple_struct(&'static str, usize) -> Self::SerializeTupleStruct, serialize_tuple_variant(&'static str, u32, &'static str, usize) -> Self::SerializeTupleVariant, serialize_map(Option<usize>) -> Self::SerializeMap, serialize_struct(&'static str, usize) -> Self::SerializeStruct, serialize_struct_variant(&'static str, u32, &'static str, usize) -> Self::SerializeStructVariant
    }
}

// 4. serde::Serialize & serde::Deserialize for ScalarValue

#[cfg(feature = "__columnar")]
fn ser_fmt_str<S: serde::Serializer>(s: S, f: impl FnOnce(&mut String)) -> Result<S::Ok, S::Error> {
    let mut b = String::new();
    f(&mut b);
    s.serialize_str(&b)
}

#[cfg(feature = "__columnar")]
struct VariantSer<'a>(
    &'a [u8],
    Option<crate::model::columnar::VariantRef<'a>>,
    usize,
);
#[cfg(feature = "__columnar")]
impl serde::Serialize for VariantSer<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use crate::model::columnar::{MAX_VARIANT_DEPTH, VariantRef};
        use serde::ser::{Error as _, SerializeMap as _, SerializeSeq as _};
        let Some(vr) = self.1 else {
            return s.serialize_unit();
        };
        if self.2 >= MAX_VARIANT_DEPTH {
            return Err(S::Error::custom("variant depth limit exceeded"));
        }
        match vr {
            VariantRef::Null => s.serialize_unit(),
            VariantRef::Bool(b) => s.serialize_bool(b),
            VariantRef::Int8(v) => s.serialize_i8(v),
            VariantRef::Int16(v) => s.serialize_i16(v),
            VariantRef::Int32(v) => s.serialize_i32(v),
            VariantRef::Int64(v) => s.serialize_i64(v),
            VariantRef::Float64(f) => s.serialize_f64(f),
            VariantRef::Decimal4 { value, scale } => {
                ser_fmt_str(s, |b| write_decimal128_bytes(i128::from(value), scale, b))
            }
            VariantRef::Decimal8 { value, scale } => {
                ser_fmt_str(s, |b| write_decimal128_bytes(i128::from(value), scale, b))
            }
            VariantRef::Decimal16 { value, scale } => {
                ser_fmt_str(s, |b| write_decimal128_bytes(value, scale, b))
            }
            VariantRef::Date32(d) => ser_fmt_str(s, |b| write_date32_bytes(d, b)),
            VariantRef::Timestamp64 { ticks, tz_id, unit } => ser_fmt_str(s, |b| {
                crate::model::write::format_timestamp64(ticks, unit, tz_id, b)
            }),
            VariantRef::Str(b) => s.serialize_str(&String::from_utf8_lossy(b)),
            VariantRef::Binary(b) => s.serialize_bytes(b),
            VariantRef::Array(a) => {
                let mut seq = s.serialize_seq(Some(a.len()))?;
                for i in 0..a.len() {
                    seq.serialize_element(&VariantSer(self.0, a.get(i), self.2 + 1))?;
                }
                seq.end()
            }
            VariantRef::Object(o) => {
                let mut map = s.serialize_map(Some(o.len()))?;
                for i in 0..o.len() {
                    let k = o.get_key_at(i).unwrap_or(&[]);
                    let v = VariantSer(
                        self.0,
                        o.get_raw_at(i)
                            .and_then(|(_, r)| VariantRef::decode(self.0, r)),
                        self.2 + 1,
                    );
                    map.serialize_entry(&String::from_utf8_lossy(k), &v)?;
                }
                map.end()
            }
        }
    }
}

#[cfg(feature = "__columnar")]
impl serde::Serialize for crate::model::columnar::ScalarValue {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use crate::model::columnar::{ScalarValue as SV, VariantRef, decode_variant_framed};
        use serde::ser::{SerializeMap as _, SerializeSeq as _};
        match self {
            SV::Null | SV::Absent => s.serialize_unit(),
            SV::Bool(b) => s.serialize_bool(*b),
            SV::Int32(v) => s.serialize_i32(*v),
            SV::Int64(v) => s.serialize_i64(*v),
            SV::UInt64(v) => s.serialize_u64(*v),
            SV::Int128(v) => s.serialize_i128(*v),
            SV::Float64(f) => s.serialize_f64(*f),
            SV::Decimal128 { value, scale, .. } => {
                ser_fmt_str(s, |b| write_decimal128_bytes(*value, *scale, b))
            }
            SV::Date32(d) => ser_fmt_str(s, |b| write_date32_bytes(*d, b)),
            SV::Timestamp64 { ticks, tz_id, unit } => ser_fmt_str(s, |b| {
                crate::model::write::format_timestamp64(*ticks, *unit, *tz_id, b)
            }),
            SV::Utf8(st) => s.serialize_str(st),
            SV::Binary(b) => s.serialize_bytes(b),
            SV::Variant(raw) => match decode_variant_framed(raw) {
                Some((m, v)) => VariantSer(m, VariantRef::decode(m, v), 0).serialize(s),
                None => s.serialize_unit(),
            },
            SV::List(items) => {
                let mut seq = s.serialize_seq(Some(items.len()))?;
                for x in items {
                    seq.serialize_element(x)?;
                }
                seq.end()
            }
            SV::Struct(fields) => {
                let mut map = s.serialize_map(Some(fields.len()))?;
                for (k, v) in fields {
                    map.serialize_entry(k.as_ref(), v)?;
                }
                map.end()
            }
        }
    }
}

#[cfg(feature = "__columnar")]
struct ScalarKey(String);
#[cfg(feature = "__columnar")]
impl<'de> serde::Deserialize<'de> for ScalarKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct KV;
        macro_rules! kv { (tos: $($m:ident ($ty:ty)),*; null: $($nm:ident),+) => {
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("map key") }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<ScalarKey, E> { Ok(ScalarKey(String::from(v))) }
            fn visit_string<E: de::Error>(self, v: String) -> Result<ScalarKey, E> { Ok(ScalarKey(v)) }
            fn visit_some<D: serde::Deserializer<'de>>(self, d: D) -> Result<ScalarKey, D::Error> { d.deserialize_any(self) }
            $(fn $m<E: de::Error>(self, v: $ty) -> Result<ScalarKey, E> { Ok(ScalarKey(v.to_string())) })*
            $(fn $nm<E: de::Error>(self) -> Result<ScalarKey, E> { Ok(ScalarKey(String::from("null"))) })+
        }; }
        impl<'de> Visitor<'de> for KV {
            type Value = ScalarKey;
            kv!(tos: visit_bool(bool), visit_i64(i64), visit_u64(u64), visit_i128(i128), visit_u128(u128), visit_f64(f64); null: visit_unit, visit_none);
        }
        d.deserialize_any(KV)
    }
}

#[cfg(feature = "__columnar")]
impl<'de> serde::Deserialize<'de> for crate::model::columnar::ScalarValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use crate::model::columnar::ScalarValue as SV;
        struct ScalarVisitor;
        macro_rules! sv_visit { (val: $($m:ident ($ty:ty) => $e:expr),*; null: $($nm:ident),+) => {
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("any value") }
            fn visit_some<D: serde::Deserializer<'de>>(self, d: D) -> Result<SV, D::Error> { d.deserialize_any(self) }
            $(fn $m<E: de::Error>(self, v: $ty) -> Result<SV, E> { Ok($e(v)) })*
            $(fn $nm<E: de::Error>(self) -> Result<SV, E> { Ok(SV::Null) })+
        }; }
        impl<'de> Visitor<'de> for ScalarVisitor {
            type Value = SV;
            sv_visit! {
                val: visit_bool(bool) => SV::Bool, visit_i64(i64) => SV::Int64, visit_u64(u64) => |v| i64::try_from(v).map_or(SV::UInt64(v), SV::Int64),
                visit_i128(i128) => |v| i64::try_from(v).map(SV::Int64).or_else(|_| u64::try_from(v).map(SV::UInt64)).unwrap_or(SV::Int128(v)),
                visit_u128(u128) => |v| i64::try_from(v).map(SV::Int64).or_else(|_| u64::try_from(v).map(SV::UInt64)).or_else(|_| i128::try_from(v).map(SV::Int128)).unwrap_or(SV::Float64(v as f64)),
                visit_f64(f64) => SV::Float64, visit_str(&str) => |v: &str| SV::Utf8(String::from(v)), visit_string(String) => SV::Utf8,
                visit_bytes(&[u8]) => |v: &[u8]| SV::Binary(v.to_vec()), visit_byte_buf(Vec<u8>) => SV::Binary;
                null: visit_unit, visit_none
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<SV, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1024));
                while let Some(el) = seq.next_element()? {
                    items.push(el);
                }
                Ok(SV::List(items))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<SV, A::Error> {
                let mut fields = Vec::with_capacity(map.size_hint().unwrap_or(0).min(1024));
                while let Some((ScalarKey(k), v)) = map.next_entry::<ScalarKey, SV>()? {
                    fields.push((k.into_boxed_str(), v));
                }
                Ok(SV::Struct(fields))
            }
        }
        deserializer.deserialize_any(ScalarVisitor)
    }
}
