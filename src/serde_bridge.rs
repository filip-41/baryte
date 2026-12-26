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
use crate::formats::json::{JsonCursor, JsonEncoder, JsonKind, ParseOptions};
use crate::model::write::{
    write_date32_bytes, write_decimal128_bytes, write_timestamp64_raw_bytes,
};
use crate::model::{Node, NodeKind, ParseError, TreeTape, node_flags, unescape_json_string};

/// Error returned by `serde` serialization or deserialization through [`crate::serde_bridge`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeError {
    message: String,
    offset: Option<u64>,
}

impl BridgeError {
    /// Creates a [`BridgeError`] with `message` and no byte offset.
    #[inline]
    #[must_use]
    pub fn custom_msg(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            offset: None,
        }
    }
    /// Creates a [`BridgeError`] from a [`ParseError`].
    #[inline]
    #[must_use]
    pub fn from_parse(err: ParseError) -> Self {
        Self {
            message: err.to_string(),
            offset: Some(err.offset),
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
}

fn msg(s: &str) -> BridgeError {
    BridgeError::custom_msg(s)
}
impl From<ParseError> for BridgeError {
    #[inline]
    fn from(err: ParseError) -> Self {
        Self::from_parse(err)
    }
}
impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl core::error::Error for BridgeError {}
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
    let s = core::str::from_utf8(raw).map_err(|_| msg("invalid UTF-8 in number"))?;
    if !has_frac_or_exp {
        if raw.first() == Some(&b'-') {
            if let Ok(v) = s.parse::<i64>() {
                return visitor.visit_i64(v);
            }
            if let Ok(v) = s.parse::<i128>() {
                return visitor.visit_i128(v);
            }
        } else {
            if let Ok(v) = s.parse::<u64>() {
                return visitor.visit_u64(v);
            }
            if let Ok(v) = s.parse::<u128>() {
                return visitor.visit_u128(v);
            }
        }
    }
    let err = |m: &str| BridgeError {
        message: String::from(m),
        offset,
    };
    let f = s.parse::<f64>().map_err(|_| err("invalid number"))?;
    if !f.is_finite() {
        return Err(err("number out of f64 range"));
    }
    visitor.visit_f64(f)
}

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
        return Err(ParseError::new(de.cur.pos(), crate::model::ParseErrorKind::Empty).into());
    }
    let val = T::deserialize(&mut de)?;
    if !opts.allow_trailing {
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

macro_rules! de_small {
    ($($fn_name:ident ($($a:ty),*) => |$s:ident, $v:ident| $body:expr),* $(,)?) => {$(
        fn $fn_name<V: Visitor<'de>>(self, $(_: $a,)* visitor: V) -> Result<V::Value, BridgeError> {
            let ($s, $v) = (self, visitor);
            $body
        }
    )*};
}

macro_rules! impl_variant_access {
    ($ty:ty, |$s:ident| unit => $u:expr, de => $d:expr) => {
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
            JsonKind::Array => {
                self.cur.begin_array()?;
                let val = visitor.visit_seq(JsonAccess {
                    de: self,
                    first: true,
                })?;
                self.cur.end_array()?;
                Ok(val)
            }
            JsonKind::Object => {
                self.cur.begin_object()?;
                let val = visitor.visit_map(JsonAccess {
                    de: self,
                    first: true,
                })?;
                self.cur.end_object()?;
                Ok(val)
            }
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f64 char str string
        unit unit_struct seq tuple tuple_struct map struct identifier
    }

    de_small! {
        deserialize_f32() => |s, v| v.visit_f32(s.cur.next_f32()?),
        deserialize_bytes() => |s, v| v.visit_byte_buf(s.cur.next_bytes()?),
        deserialize_byte_buf() => |s, v| v.visit_byte_buf(s.cur.next_bytes()?),
        deserialize_option() => |s, v| if s.cur.peek_byte()? == b'n' { s.cur.next_null()?; v.visit_none() } else { v.visit_some(s) },
        deserialize_newtype_struct(&'static str) => |s, v| v.visit_newtype_struct(s),
        deserialize_ignored_any() => |s, v| { s.cur.skip_value()?; v.visit_unit() },
    }
    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        v: V,
    ) -> Result<V::Value, BridgeError> {
        match self.cur.peek_byte()? {
            b'"' => visit_enum_str(self.cur.next_str()?, v),
            b'{' => {
                self.cur.begin_object()?;
                let mut first = true;
                let key = self
                    .cur
                    .next_key(&mut first)?
                    .ok_or_else(|| msg("empty enum object"))?;
                let val = v.visit_enum(JsonEnumAccess {
                    de: self,
                    key: Some(key),
                })?;
                if self.cur.next_key(&mut first)?.is_some() {
                    return Err(msg("extra keys in enum object"));
                }
                self.cur.end_object()?;
                Ok(val)
            }
            _ => Err(msg("expected string or object for enum")),
        }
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
#[cfg(feature = "fmt-json")]
impl<'de> MapAccess<'de> for JsonAccess<'_, 'de> {
    type Error = BridgeError;
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, BridgeError> {
        let Some(key) = self.de.cur.next_key(&mut self.first)? else {
            return Ok(None);
        };
        deserialize_cow_key(seed, key).map(Some)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, BridgeError> {
        seed.deserialize(&mut *self.de)
    }
}

#[cfg(feature = "fmt-json")]
fn deserialize_cow_key<'de, K: DeserializeSeed<'de>>(
    seed: K,
    key: Cow<'de, str>,
) -> Result<K::Value, BridgeError> {
    match key {
        Cow::Borrowed(s) => {
            seed.deserialize(de::value::BorrowedStrDeserializer::<BridgeError>::new(s))
        }
        Cow::Owned(s) => seed.deserialize(IntoDeserializer::<BridgeError>::into_deserializer(s)),
    }
}

#[cfg(feature = "fmt-json")]
struct JsonEnumAccess<'a, 'de> {
    de: &'a mut JsonDeserializer<'de>,
    key: Option<Cow<'de, str>>,
}
#[cfg(feature = "fmt-json")]
impl<'de> EnumAccess<'de> for JsonEnumAccess<'_, 'de> {
    type Error = BridgeError;
    type Variant = Self;
    fn variant_seed<V: DeserializeSeed<'de>>(
        mut self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), BridgeError> {
        let key = self.key.take().ok_or_else(|| msg("missing enum key"))?;
        Ok((deserialize_cow_key(seed, key)?, self))
    }
}

#[cfg(feature = "fmt-json")]
impl_variant_access!(JsonEnumAccess<'_, 'de>, |s| unit => { s.de.cur.next_null()?; Ok(()) }, de => &mut *s.de);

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
}

impl<'de> TapeDeserializer<'de> {
    /// Creates a [`TapeDeserializer`] positioned at preorder node index `idx`.
    #[inline]
    #[must_use]
    pub const fn new(tape: &'de TreeTape<'de>, idx: usize) -> Self {
        Self { tape, idx }
    }

    #[inline]
    fn subtree_end(&self, idx: usize, node: Node) -> usize {
        idx.saturating_add(node.n() as usize)
            .min(self.tape.nodes().len())
    }
    #[inline]
    fn iter(&self, idx: usize, node: Node) -> TapeIter<'de> {
        TapeIter {
            tape: self.tape,
            cur: idx + 1,
            end: self.subtree_end(idx, node),
            val: None,
        }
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
            Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
                let raw = self
                    .tape
                    .raw_bytes(node)
                    .ok_or_else(|| msg("bad string span"))?;
                if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
                    core::str::from_utf8(raw)
                        .map(Cow::Borrowed)
                        .map_err(|_| msg("invalid UTF-8"))
                } else {
                    let mut out = Vec::new();
                    unescape_json_string(raw, &mut out).map_err(|k| msg(k.as_str()))?;
                    String::from_utf8(out)
                        .map(Cow::Owned)
                        .map_err(|_| msg("invalid UTF-8"))
                }
            }
            Some(NodeKind::Date32 | NodeKind::Timestamp64 | NodeKind::Decimal64) => {
                let mut s = String::new();
                match node.kind() {
                    Some(NodeKind::Date32) => write_date32_bytes(node.lo() as i32, &mut s),
                    Some(NodeKind::Timestamp64) => write_timestamp64_raw_bytes(
                        node.lo() as i64,
                        ((node.n() >> 16) & 3) as u8,
                        (node.n() & 0xFFFF) as u16,
                        &mut s,
                    ),
                    _ => write_decimal128_bytes(
                        i128::from(node.lo() as i64),
                        ((node.n() >> 8) & 0xFF) as i8,
                        &mut s,
                    ),
                }
                Ok(Cow::Owned(s))
            }
            _ => Err(msg("expected string node in tape")),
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
            Some(NodeKind::Number) => {
                let raw = self
                    .tape
                    .raw_bytes(node)
                    .ok_or_else(|| msg("bad number span"))?;
                visit_ascii_number(
                    raw,
                    (node.flags() & node_flags::HAS_FRAC_OR_EXP) != 0,
                    None,
                    visitor,
                )
            }
            Some(
                NodeKind::String
                | NodeKind::Text
                | NodeKind::Attr
                | NodeKind::Date32
                | NodeKind::Timestamp64
                | NodeKind::Decimal64,
            ) => visit_cow_str(self.decode_node_str(node)?, visitor),
            Some(NodeKind::Bytes) => visitor.visit_borrowed_bytes(
                self.tape
                    .raw_bytes(node)
                    .ok_or_else(|| msg("bad bytes span"))?,
            ),
            Some(NodeKind::Array) => visitor.visit_seq(self.iter(idx, node)),
            Some(NodeKind::Object) => visitor.visit_map(self.iter(idx, node)),
            Some(NodeKind::Element) => {
                match TapeElementMap::build(self.tape, idx, self.subtree_end(idx, node)) {
                    Ok(map) => visitor.visit_map(map),
                    Err(text) => visitor.visit_string(text),
                }
            }
            _ => visitor.visit_unit(),
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct tuple tuple_struct map struct identifier
    }

    de_small! {
        deserialize_option() => |s, v| if s.resolve()?.1.kind() == Some(NodeKind::Null) { v.visit_none() } else { v.visit_some(s) },
        deserialize_newtype_struct(&'static str) => |s, v| v.visit_newtype_struct(s),
        deserialize_ignored_any() => |_s, v| v.visit_unit(),
        deserialize_seq() => |s, v| {
            let (idx, node) = s.resolve()?;
            match node.kind() {
                Some(NodeKind::Array) => v.visit_seq(s.iter(idx, node)),
                Some(NodeKind::Bytes) => {
                    let raw = s.tape.raw_bytes(node).ok_or_else(|| msg("bad bytes span"))?;
                    v.visit_seq(de::value::SeqDeserializer::<_, BridgeError>::new(raw.iter().copied()))
                }
                _ => Err(msg("expected array node in tape")),
            }
        },
        deserialize_enum(&'static str, &'static [&'static str]) => |s, v| {
            let (idx, node) = s.resolve()?;
            match node.kind() {
                Some(NodeKind::String) => visit_enum_str(s.decode_node_str(node)?, v),
                Some(NodeKind::Object) => {
                    let (end, ki) = (s.subtree_end(idx, node), idx + 1);
                    let vi = s.tape.next_sibling(ki);
                    if ki >= end || vi >= end || s.tape.next_sibling(vi) < end {
                        return Err(msg("expected single-entry enum object"));
                    }
                    v.visit_enum(TapeEnumAccess { tape: s.tape, key_idx: ki, val_idx: vi })
                }
                _ => Err(msg("expected string or object for enum")),
            }
        },
    }
}

struct TapeIter<'de> {
    tape: &'de TreeTape<'de>,
    cur: usize,
    end: usize,
    val: Option<usize>,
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
        self.cur = self.tape.next_sibling(idx);
        seed.deserialize(TapeDeserializer::new(self.tape, idx))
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
        let ki = self.cur;
        let vi = self.tape.next_sibling(ki);
        if vi >= self.end {
            return Ok(None);
        }
        self.val = Some(vi);
        self.cur = self.tape.next_sibling(vi);
        seed.deserialize(TapeDeserializer::new(self.tape, ki))
            .map(Some)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, BridgeError> {
        let vi = self
            .val
            .take()
            .ok_or_else(|| msg("next_value before next_key"))?;
        seed.deserialize(TapeDeserializer::new(self.tape, vi))
    }
}

enum ElemVal {
    Node(usize),
    Text(String),
}
struct TapeElementMap<'de> {
    tape: &'de TreeTape<'de>,
    entries: alloc::vec::IntoIter<(String, ElemVal)>,
    pending: Option<ElemVal>,
}
impl<'de> TapeElementMap<'de> {
    fn build(tape: &'de TreeTape<'de>, idx: usize, end: usize) -> Result<Self, String> {
        let (mut entries, mut raw, mut non_ws, mut cur) =
            (Vec::new(), String::new(), String::new(), idx + 2);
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
                    entries.push((tag, ElemVal::Node(cur)));
                    cur = tape.next_sibling(cur);
                }
                Some(NodeKind::Text) => {
                    let s = lossy(n);
                    raw.push_str(&s);
                    if !n.is_ws_only() {
                        non_ws.push_str(&s);
                    }
                    cur += 1;
                }
                _ => cur = tape.next_sibling(cur),
            }
        }
        if entries.is_empty() {
            return Err(raw);
        }
        if !non_ws.is_empty() {
            entries.push((String::from("#text"), ElemVal::Text(non_ws)));
        }
        Ok(Self {
            tape,
            entries: entries.into_iter(),
            pending: None,
        })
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
            ElemVal::Node(ni) => seed.deserialize(TapeDeserializer::new(self.tape, ni)),
            ElemVal::Text(s) => seed.deserialize(s.into_deserializer()),
        }
    }
}

struct TapeEnumAccess<'de> {
    tape: &'de TreeTape<'de>,
    key_idx: usize,
    val_idx: usize,
}
impl<'de> EnumAccess<'de> for TapeEnumAccess<'de> {
    type Error = BridgeError;
    type Variant = Self;
    fn variant_seed<V: DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), BridgeError> {
        Ok((
            seed.deserialize(TapeDeserializer::new(self.tape, self.key_idx))?,
            self,
        ))
    }
}
impl_variant_access!(TapeEnumAccess<'de>, |s| unit => Ok(()), de => TapeDeserializer::new(s.tape, s.val_idx));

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
        let mut first = true;
        self.enc.object_key(var, &mut first);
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
    (scalars: $($fn_name:ident ($ty:ty) => $m:ident ($conv:expr)),* $(,)?;
     nulls: $($nf:ident ($($na:ty),*)),* $(,)?;
     vars: $($vf:ident => $is_obj:expr),+ $(,)?;
     wraps: $($wf:ident ($($wa:ty),*)),+ $(,)?;
     fwds: $($ff:ident ($($fa:ty),*) -> $ret:ty => $body:expr),* $(,)?;) => {
        $(fn $fn_name(self, v: $ty) -> Result<(), BridgeError> { self.enc.$m($conv(v)); Ok(()) })*
        $(fn $nf(self, $(_: $na),*) -> Result<(), BridgeError> { self.enc.write_null(); Ok(()) })*
        $(fn $vf(self, _: &'static str, _: u32, var: &'static str, _: usize) -> Result<JsonCompound<'a>, BridgeError> { Ok(self.begin_var(var, $is_obj)) })+
        $(fn $wf<T: serde::Serialize + ?Sized>(self, $(_: $wa,)* v: &T) -> Result<(), BridgeError> { v.serialize(self) })+
        $(fn $ff(self, $(_: $fa),*) -> Result<$ret, BridgeError> { $body(self) })*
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
        scalars:
            serialize_bool(bool) => write_bool(|v| v),
            serialize_i8(i8) => write_i64(i64::from), serialize_i16(i16) => write_i64(i64::from),
            serialize_i32(i32) => write_i64(i64::from), serialize_i64(i64) => write_i64(|v| v),
            serialize_i128(i128) => write_i128(|v| v),
            serialize_u8(u8) => write_u64(u64::from), serialize_u16(u16) => write_u64(u64::from),
            serialize_u32(u32) => write_u64(u64::from), serialize_u64(u64) => write_u64(|v| v),
            serialize_u128(u128) => write_u128(|v| v),
            serialize_f32(f32) => write_f32(|v| v), serialize_f64(f64) => write_f64(|v| v),
            serialize_str(&str) => write_str(|v| v), serialize_bytes(&[u8]) => write_bytes(|v| v);
        nulls: serialize_none(), serialize_unit(), serialize_unit_struct(&'static str);
        vars: serialize_tuple_variant => false, serialize_struct_variant => true;
        wraps: serialize_some(), serialize_newtype_struct(&'static str);
        fwds:
            serialize_seq(Option<usize>) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| {
                s.enc.begin_array();
                Ok(JsonCompound { ser: s, first: true, close_outer: false })
            },
            serialize_tuple(usize) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| s.serialize_seq(None),
            serialize_tuple_struct(&'static str, usize) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| s.serialize_seq(None),
            serialize_map(Option<usize>) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| {
                s.enc.begin_object();
                Ok(JsonCompound { ser: s, first: true, close_outer: false })
            },
            serialize_struct(&'static str, usize) -> JsonCompound<'a> => |s: &'a mut JsonSerializer| s.serialize_map(None);
    }

    fn serialize_char(self, v: char) -> Result<(), BridgeError> {
        let mut buf = [0u8; 4];
        self.enc.write_str(v.encode_utf8(&mut buf));
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        var: &'static str,
    ) -> Result<(), BridgeError> {
        self.enc.write_str(var);
        Ok(())
    }
    fn serialize_newtype_variant<T: serde::Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        var: &'static str,
        v: &T,
    ) -> Result<(), BridgeError> {
        self.open_var(var);
        v.serialize(&mut *self)?;
        self.enc.end_object();
        Ok(())
    }
}

/// Compound serializer state for sequences, tuples, maps, structs, and externally tagged variants.
#[cfg(feature = "fmt-json")]
pub struct JsonCompound<'a> {
    ser: &'a mut JsonSerializer,
    first: bool,
    close_outer: bool,
}
#[cfg(feature = "fmt-json")]
macro_rules! impl_json_compound {
    (arr: $($tr:ident :: $m:ident),* $(,)?; obj: $($otr:ident),+ $(,)?) => {
        $(impl $tr for JsonCompound<'_> {
            type Ok = (); type Error = BridgeError;
            fn $m<T: serde::Serialize + ?Sized>(&mut self, v: &T) -> Result<(), BridgeError> { self.ser.enc.array_sep(&mut self.first); v.serialize(&mut *self.ser) }
            fn end(self) -> Result<(), BridgeError> { self.ser.enc.end_array(); if self.close_outer { self.ser.enc.end_object(); } Ok(()) }
        })*
        $(impl $otr for JsonCompound<'_> {
            type Ok = (); type Error = BridgeError;
            fn serialize_field<T: serde::Serialize + ?Sized>(&mut self, key: &'static str, v: &T) -> Result<(), BridgeError> { self.ser.enc.object_key(key, &mut self.first); v.serialize(&mut *self.ser) }
            fn end(self) -> Result<(), BridgeError> { self.ser.enc.end_object(); if self.close_outer { self.ser.enc.end_object(); } Ok(()) }
        })+
    };
}
#[cfg(feature = "fmt-json")]
impl_json_compound! {
    arr: SerializeSeq::serialize_element, SerializeTuple::serialize_element, SerializeTupleStruct::serialize_field, SerializeTupleVariant::serialize_field;
    obj: SerializeStruct, SerializeStructVariant
}
#[cfg(feature = "fmt-json")]
impl SerializeMap for JsonCompound<'_> {
    type Ok = ();
    type Error = BridgeError;
    fn serialize_key<T: serde::Serialize + ?Sized>(&mut self, key: &T) -> Result<(), BridgeError> {
        let mut k = String::new();
        key.serialize(MapKeySerializer(&mut k))?;
        self.ser.enc.object_key(&k, &mut self.first);
        Ok(())
    }
    fn serialize_value<T: serde::Serialize + ?Sized>(&mut self, v: &T) -> Result<(), BridgeError> {
        v.serialize(&mut *self.ser)
    }
    fn end(self) -> Result<(), BridgeError> {
        self.ser.enc.end_object();
        Ok(())
    }
}

#[cfg(feature = "fmt-json")]
struct MapKeySerializer<'a>(&'a mut String);
#[cfg(feature = "fmt-json")]
macro_rules! key_ser_methods {
    (fmt: $($f:ident ($ty:ty)),* $(,)?; err: $($e:ident ($($a:ty),*) -> $r:ty),* $(,)?) => {
        $(fn $f(self, v: $ty) -> Result<(), BridgeError> { use core::fmt::Write as _; let _ = write!(self.0, "{v}"); Ok(()) })*
        $(fn $e(self, $(_: $a),*) -> Result<$r, BridgeError> { Err(msg("JSON object key must be a string")) })*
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
        fmt: serialize_bool(bool), serialize_i8(i8), serialize_i16(i16), serialize_i32(i32), serialize_i64(i64), serialize_i128(i128), serialize_u8(u8), serialize_u16(u16), serialize_u32(u32), serialize_u64(u64), serialize_u128(u128), serialize_char(char), serialize_str(&str);
        err: serialize_f32(f32) -> (), serialize_f64(f64) -> (), serialize_bytes(&[u8]) -> (), serialize_none() -> (), serialize_unit() -> (), serialize_unit_struct(&'static str) -> (), serialize_seq(Option<usize>) -> Self::SerializeSeq, serialize_tuple(usize) -> Self::SerializeTuple, serialize_tuple_struct(&'static str, usize) -> Self::SerializeTupleStruct, serialize_tuple_variant(&'static str, u32, &'static str, usize) -> Self::SerializeTupleVariant, serialize_map(Option<usize>) -> Self::SerializeMap, serialize_struct(&'static str, usize) -> Self::SerializeStruct, serialize_struct_variant(&'static str, u32, &'static str, usize) -> Self::SerializeStructVariant
    }
    fn serialize_some<T: serde::Serialize + ?Sized>(self, v: &T) -> Result<(), BridgeError> {
        v.serialize(self)
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        v: &'static str,
    ) -> Result<(), BridgeError> {
        self.0.push_str(v);
        Ok(())
    }
    fn serialize_newtype_struct<T: serde::Serialize + ?Sized>(
        self,
        _: &'static str,
        v: &T,
    ) -> Result<(), BridgeError> {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: serde::Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<(), BridgeError> {
        Err(msg("JSON object key must be a string"))
    }
}

// 4. serde::Serialize & serde::Deserialize for ScalarValue

#[cfg(feature = "__columnar")]
impl serde::Serialize for crate::model::columnar::ScalarValue {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use crate::model::columnar::ScalarValue as SV;
        use serde::ser::{SerializeMap as _, SerializeSeq as _};

        match self {
            SV::Null | SV::Absent => s.serialize_unit(),
            SV::Bool(b) => s.serialize_bool(*b),
            SV::Int32(v) => s.serialize_i32(*v),
            SV::Int64(v) => s.serialize_i64(*v),
            SV::UInt64(v) => s.serialize_u64(*v),
            SV::Int128(v) => s.serialize_i128(*v),
            SV::Float64(f) => s.serialize_f64(*f),
            SV::Decimal128 { .. } | SV::Date32(_) | SV::Timestamp64 { .. } => {
                let mut buf = String::new();
                match self {
                    SV::Decimal128 { value, scale, .. } => {
                        write_decimal128_bytes(*value, *scale, &mut buf)
                    }
                    SV::Date32(d) => write_date32_bytes(*d, &mut buf),
                    SV::Timestamp64 { ticks, tz_id, unit } => {
                        crate::model::write::format_timestamp64(*ticks, *unit, *tz_id, &mut buf);
                    }
                    _ => unreachable!(),
                }
                s.serialize_str(&buf)
            }
            SV::Utf8(st) => s.serialize_str(st),
            SV::Binary(b) => s.serialize_bytes(b),
            SV::Variant(raw) => crate::model::write::variant_to_scalar(raw).serialize(s),
            SV::List(items) => {
                let mut seq = s.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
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
impl<'de> serde::Deserialize<'de> for crate::model::columnar::ScalarValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use crate::model::columnar::ScalarValue as SV;
        struct ScalarVisitor;
        macro_rules! sv_visit {
            (val: $($m:ident ($ty:ty) => $e:expr),* $(,)?; null: $($nm:ident),+ $(,)?) => {
                $(fn $m<E: de::Error>(self, v: $ty) -> Result<SV, E> { Ok($e(v)) })*
                $(fn $nm<E: de::Error>(self) -> Result<SV, E> { Ok(SV::Null) })+
            };
        }
        impl<'de> Visitor<'de> for ScalarVisitor {
            type Value = SV;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any value")
            }
            sv_visit! {
                val: visit_bool(bool) => SV::Bool, visit_i64(i64) => SV::Int64,
                visit_u64(u64) => |v| i64::try_from(v).map_or(SV::UInt64(v), SV::Int64),
                visit_i128(i128) => |v| i64::try_from(v).map_or(SV::Int128(v), SV::Int64),
                visit_f64(f64) => SV::Float64,
                visit_str(&str) => |v: &str| SV::Utf8(String::from(v)), visit_string(String) => SV::Utf8,
                visit_bytes(&[u8]) => |v: &[u8]| SV::Binary(v.to_vec()), visit_byte_buf(Vec<u8>) => SV::Binary;
                null: visit_unit, visit_none
            }
            fn visit_u128<E: de::Error>(self, v: u128) -> Result<SV, E> {
                i64::try_from(v)
                    .map(SV::Int64)
                    .or_else(|_| u64::try_from(v).map(SV::UInt64))
                    .or_else(|_| i128::try_from(v).map(SV::Int128))
                    .map_err(|_| E::custom("u128 out of ScalarValue range"))
            }
            fn visit_some<D: serde::Deserializer<'de>>(self, d: D) -> Result<SV, D::Error> {
                d.deserialize_any(self)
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
                while let Some((k, v)) = map.next_entry::<String, SV>()? {
                    fields.push((k.into_boxed_str(), v));
                }
                Ok(SV::Struct(fields))
            }
        }
        deserializer.deserialize_any(ScalarVisitor)
    }
}
