//! Shared binary format codec scaffolding for CBOR and MessagePack (`#![forbid(unsafe_code)]`,
//! `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::{ByteWrite, CancelToken, Executor, IoError};
use crate::model::facts::TreeFacts;
use crate::model::format::FormatId;
use crate::model::write::{
    self as mw, WriteError, WriteOptions, collect_markup_element, find_first_elem,
    write_date32_bytes,
};
use crate::model::{Node, NodeKind as NK, TreeTape, ValidateSink, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;
#[cfg(feature = "__columnar")]
use crate::model::columnar::parse_num::{parse_f64_fast, parse_i64_fast};

macro_rules! impl_binary_error {
    ($err:ident, $name:literal, $oom_pat:pat) => {
        impl core::error::Error for $err {
            fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
                match self {
                    Self::Parse(e) => Some(e),
                    Self::Io(e) => Some(e),
                    _ => None,
                }
            }
        }
        impl From<$crate::model::ParseError> for $err {
            #[inline]
            fn from(e: $crate::model::ParseError) -> Self {
                Self::Parse(e)
            }
        }
        impl From<$crate::host::IoError> for $err {
            #[inline]
            fn from(e: $crate::host::IoError) -> Self {
                Self::Io(e)
            }
        }
        impl From<$err> for $crate::model::SourceError {
            fn from(err: $err) -> Self {
                let kind = match &err {
                    $err::Io(e) => $crate::model::SourceErrorKind::Io(*e),
                    $err::Cancelled => $crate::model::SourceErrorKind::Cancelled,
                    $oom_pat => $crate::model::SourceErrorKind::OutOfMemory,
                    _ => $crate::model::SourceErrorKind::Corrupt,
                };
                Self::new($name, kind, alloc::format!("{err}"))
            }
        }
    };
}
pub(crate) use impl_binary_error;

/// Converts `(epoch_secs, nanos)` into `(ticks: i64, unit_code: u32, tz_id: u16)` for `Timestamp64`.
#[inline]
pub(crate) fn epoch_to_timestamp64(sec: i128, nsec: u32) -> Option<(i64, u32, u16)> {
    let try_scale = |mul: i128, add: u32, u: u32| {
        i64::try_from(sec.checked_mul(mul)?.checked_add(i128::from(add))?)
            .ok()
            .map(|v| (v, u, 1))
    };
    try_scale(1_000_000_000, nsec, 3)
        .or_else(|| try_scale(1_000_000, nsec / 1_000, 2))
        .or_else(|| i64::try_from(sec).ok().map(|s| (s, 0, 1)))
}

macro_rules! define_binary_decode_drivers {
    ($opts:ty, $doc:ident, $err:ident, $single:literal, $seq:literal) => {
        #[doc = concat!("Validates a single ", $single, " document with default options.")]
        pub fn validate(src: &[u8]) -> Result<(), $err> {
            validate_with_options(src, <$opts>::default())
        }
        #[doc = concat!("Validates a single ", $single, " document with explicit options.")]
        pub fn validate_with_options(src: &[u8], opts: $opts) -> Result<(), $err> {
            need(!src.is_empty(), $err::Empty)?;
            let mut dec = Decoder::<ValidateSink, false>::make(src, opts, ValidateSink);
            let end = dec.decode_one(0, &mut Vec::with_capacity(16))?;
            need(end == src.len(), $err::TrailingBytes(end as u64))
        }
        #[doc = concat!("Validates a ", $seq, " with default options.")]
        pub fn validate_stream(src: &[u8]) -> Result<(), $err> {
            validate_stream_with_options(src, <$opts>::default())
        }
        #[doc = concat!("Validates a ", $seq, " with explicit options.")]
        pub fn validate_stream_with_options(src: &[u8], opts: $opts) -> Result<(), $err> {
            let mut dec = Decoder::<ValidateSink, false>::make(src, opts, ValidateSink);
            let (mut stack, mut pos) = (Vec::with_capacity(16), 0usize);
            while pos < src.len() {
                dec.reset_item();
                pos = dec.decode_one(pos, &mut stack)?;
            }
            Ok(())
        }
        #[doc = concat!("Parses a single ", $single, " document with default options.")]
        pub fn parse(src: &[u8]) -> Result<$doc<'_>, $err> {
            parse_with_options(src, <$opts>::default())
        }
        #[doc = concat!("Parses a single ", $single, " document with explicit options.")]
        pub fn parse_with_options(src: &[u8], opts: $opts) -> Result<$doc<'_>, $err> {
            need(!src.is_empty(), $err::Empty)?;
            let mut dec = Decoder::<TapeSink<'_>, true>::make(
                src,
                opts,
                TapeSink::with_capacity(src, src.len() >> 4),
            );
            let end = dec
                .decode_one(0, &mut Vec::with_capacity(16))
                .map_err(|e| dec.map_err(e))?;
            need(end == src.len(), $err::TrailingBytes(end as u64))?;
            let tape = dec.sink.finish(end as u64)?;
            dec.facts.finalize();
            Ok($doc {
                tape,
                facts: dec.facts,
            })
        }
        #[doc = concat!("Parses a ", $seq, " with default options.")]
        pub fn parse_stream(src: &[u8]) -> Result<Vec<$doc<'_>>, $err> {
            parse_stream_with_options(src, <$opts>::default())
        }
        #[doc = concat!("Parses a ", $seq, " with explicit options.")]
        pub fn parse_stream_with_options(src: &[u8], opts: $opts) -> Result<Vec<$doc<'_>>, $err> {
            let (mut docs, mut total) = (Vec::new(), 0usize);
            parse_stream_each_with_options(src, opts, |tape, facts| {
                let (tape, facts) = (
                    tape.clone(),
                    facts.map_or_else(TreeFacts::new, Clone::clone),
                );
                let bytes = core::mem::size_of::<$doc<'_>>()
                    .saturating_add(tape.nodes().len().saturating_mul(16) + tape.arena().len())
                    .saturating_add(facts.entries().len().saturating_mul(16) + facts.arena().len());
                total = total.saturating_add(bytes);
                need(total <= opts.max_bytes, $err::LimitExceeded(0))?;
                docs.try_reserve(1).map_err(|_| $err::LimitExceeded(0))?;
                docs.push($doc { tape, facts });
                Ok::<(), $err>(())
            })?;
            Ok(docs)
        }
        #[doc = concat!("Streams a ", $seq, " record-by-record into a reused tape buffer.")]
        pub fn parse_stream_each<'src, E: From<$err>>(
            src: &'src [u8],
            on_doc: impl FnMut(&TreeTape<'src>, Option<&TreeFacts>) -> Result<(), E>,
        ) -> Result<(), E> {
            parse_stream_each_with_options(src, <$opts>::default(), on_doc)
        }
        #[doc = concat!("Streams a ", $seq, " record-by-record with explicit options.")]
        pub fn parse_stream_each_with_options<'src, E: From<$err>>(
            src: &'src [u8],
            opts: $opts,
            mut on_doc: impl FnMut(&TreeTape<'src>, Option<&TreeFacts>) -> Result<(), E>,
        ) -> Result<(), E> {
            let mut dec = Decoder::<TapeSink<'_>, true>::make(
                src,
                opts,
                TapeSink::with_capacity(src, (src.len() >> 4).min(256)),
            );
            let (mut stack, mut pos) = (Vec::with_capacity(16), 0usize);
            while pos < src.len() {
                dec.sink.reset();
                if !dec.facts.is_empty() {
                    dec.facts = TreeFacts::new();
                }
                dec.reset_item();
                let next = dec
                    .decode_one(pos, &mut stack)
                    .map_err(|e| dec.map_err(e))?;
                let tape = dec.sink.finish_in_place(next as u64).map_err($err::from)?;
                let facts = (!dec.facts.is_empty()).then(|| {
                    dec.facts.finalize();
                    &dec.facts
                });
                on_doc(tape, facts)?;
                pos = next;
            }
            Ok(())
        }
        pub(super) fn decode_stream_to_sink<S: DemandSink>(
            src: &[u8],
            opts: $opts,
            sink: S,
            mut on_doc: impl FnMut(&mut S, usize) -> Result<(), $err>,
        ) -> Result<S, $err> {
            let mut dec = Decoder::<S, false>::make(src, opts, sink);
            let (mut stack, mut pos) = (Vec::with_capacity(16), 0usize);
            while pos < src.len() {
                dec.reset_item();
                pos = dec.decode_one(pos, &mut stack)?;
                on_doc(&mut dec.sink, pos)?;
            }
            Ok(dec.sink)
        }
    };
}
pub(crate) use define_binary_decode_drivers;

pub(crate) fn binary_to_ndjson_stream<'a, O: Copy, E: From<IoError>>(
    src: &'a [u8],
    opts: O,
    out: &mut dyn ByteWrite,
    decode: impl FnOnce(
        &'a [u8],
        O,
        mw::JsonEncodeSink<'a>,
        &mut dyn FnMut(&mut mw::JsonEncodeSink<'a>, usize) -> Result<(), E>,
    ) -> Result<mw::JsonEncodeSink<'a>, E>,
) -> Result<u64, E> {
    let mut n = 0u64;
    let mut on_doc = |s: &mut mw::JsonEncodeSink<'a>, _: usize| -> Result<(), E> {
        s.out.push(b'\n');
        if s.out.len() >= mw::TRANSCODE_FLUSH {
            out.write_all(&s.out)?;
            n += s.out.len() as u64;
            s.out.clear();
        }
        Ok(())
    };
    let s = decode(src, opts, mw::JsonEncodeSink::new(src), &mut on_doc)?;
    if !s.out.is_empty() {
        out.write_all(&s.out)?;
        n += s.out.len() as u64;
    }
    Ok(n)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn binary_to_ndjson_parallel<O: Copy + Sync, E: From<IoError> + Send>(
    src: &[u8],
    fast_opts: O,
    cancelled: fn() -> E,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    out: &mut dyn ByteWrite,
    stream_fn: &(impl Fn(&[u8], &mut dyn ByteWrite) -> Result<u64, E> + Sync),
    scan_chunks: impl Fn(
        &[u8],
        O,
        ValidateSink,
        &mut dyn FnMut(&mut ValidateSink, usize) -> Result<(), E>,
    ) -> Result<ValidateSink, E>,
) -> Result<u64, E> {
    mw::transcode_to_ndjson_parallel(src, exec, cancel, out, cancelled, stream_fn, |s, tgt| {
        let (mut chunks, mut start) = (Vec::new(), 0usize);
        let mut on_doc = |_: &mut ValidateSink, pos: usize| -> Result<(), E> {
            if pos - start >= tgt {
                chunks.push((start, pos));
                start = pos;
            }
            Ok(())
        };
        scan_chunks(s, fast_opts, ValidateSink, &mut on_doc).ok()?;
        if !chunks.is_empty() && start < s.len() {
            chunks.push((start, s.len()));
        }
        Some(chunks)
    })
}

pub(crate) trait BinaryCodec {
    type WriteOpts: Copy + Default + Send;
    type Err;
    type FactCtx: Copy + Default;
    type MapEntry;
    type CurKey;

    const FORMAT: FormatId;
    const NULL_BYTE: u8;
    const FALSE_BYTE: u8;
    const SUPPORTS_BIGNUM: bool;

    fn cfg(opts: Self::WriteOpts) -> (usize, bool);
    fn from_wopts(opts: WriteOptions) -> Self::WriteOpts;
    fn err(depth_pos: Option<u64>) -> Self::Err;
    fn err_to_write(e: Self::Err) -> WriteError;

    fn write_i64(v: i64, out: &mut Vec<u8>);
    fn write_u64(v: u64, out: &mut Vec<u8>);
    fn write_i128(
        v: i128,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Result<(), Self::Err>;
    fn write_float(v: f64, opts: Self::WriteOpts, out: &mut Vec<u8>);
    fn write_str(s: &[u8], out: &mut Vec<u8>) -> Result<(), Self::Err>;
    fn write_bin(b: &[u8], out: &mut Vec<u8>) -> Result<(), Self::Err>;
    fn write_temporal_or_dec(
        p: u64,
        m: u32,
        k: NK,
        ctx: Self::FactCtx,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Result<(), Self::Err>;
    fn write_container_head(is_map: bool, n: usize, out: &mut Vec<u8>) -> Result<(), Self::Err>;
    fn patch_container(
        is_map: bool,
        count: usize,
        hp: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), Self::Err>;
    fn finish_map(
        entries: Vec<Self::MapEntry>,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
    ) -> Result<(), Self::Err>;

    fn sink_cur_key(sk: Option<bool>, raw: &[u8], sc: &[u8], enc: Vec<u8>) -> Self::CurKey;
    fn sink_entry(cur: Self::CurKey, val: Vec<u8>) -> Self::MapEntry;
    fn node_entry(
        tape: &TreeTape<'_>,
        key_idx: usize,
        kb: Vec<u8>,
        vb: Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Self::MapEntry;
    fn str_entry(key: &[u8], vb: Vec<u8>) -> Result<Self::MapEntry, Self::Err>;

    fn handle_facts(
        tape: &TreeTape<'_>,
        facts: &TreeFacts,
        idx: usize,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
    ) -> Result<Option<Self::FactCtx>, Self::Err>;
    fn write_number_with_ctx(
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        node: Node,
        ctx: Self::FactCtx,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Result<(), Self::Err> {
        let _ = (facts, ctx);
        write_num_raw_shared::<Self>(
            tape.raw_bytes(node).unwrap_or(b"0"),
            node.flags(),
            opts,
            out,
            sc,
        )
    }
    #[cfg(feature = "__columnar")]
    fn write_decimal128(
        value: i128,
        scale: i8,
        opts: Self::WriteOpts,
        out: &mut Vec<u8>,
        sc: &mut Vec<u8>,
    ) -> Result<(), Self::Err>;
}

#[inline(always)]
pub(crate) fn write_num_raw_shared<C: BinaryCodec + ?Sized>(
    raw: &[u8],
    fl: u16,
    opts: C::WriteOpts,
    out: &mut Vec<u8>,
    sc: &mut Vec<u8>,
) -> Result<(), C::Err> {
    #[cfg(feature = "__columnar")]
    if (fl & node_flags::INT_FAST) != 0
        && let Some(v) = parse_i64_fast(raw)
    {
        C::write_i64(v, out);
        return Ok(());
    } else if (fl & node_flags::HAS_FRAC_OR_EXP) != 0
        && let Some(v) = parse_f64_fast(raw)
    {
        C::write_float(v, opts, out);
        return Ok(());
    }
    let Ok(s) = core::str::from_utf8(raw) else {
        out.push(C::NULL_BYTE);
        return Ok(());
    };
    let i_ok = (fl & node_flags::HAS_FRAC_OR_EXP) == 0;
    if i_ok && let Ok(v) = s.parse::<i64>() {
        C::write_i64(v, out);
    } else if i_ok && let Ok(v) = s.parse::<u64>() {
        C::write_u64(v, out);
    } else if i_ok
        && C::SUPPORTS_BIGNUM
        && let Ok(v) = s.parse::<i128>()
    {
        C::write_i128(v, opts, out, sc)?;
    } else if let Ok(v) = s.parse::<f64>() {
        C::write_float(v, opts, out);
    } else {
        C::write_str(raw, out)?;
    }
    Ok(())
}

#[inline(always)]
pub(crate) fn write_typed_shared<C: BinaryCodec + ?Sized>(
    p: u64,
    m: u32,
    k: NK,
    ctx: C::FactCtx,
    opts: C::WriteOpts,
    out: &mut Vec<u8>,
    sc: &mut Vec<u8>,
) -> Result<(), C::Err> {
    match k {
        NK::Int => C::write_i64(p as i64, out),
        NK::Uint => C::write_u64(p, out),
        NK::Float => C::write_float(f64::from_bits(p), opts, out),
        NK::False | NK::True => out.push(C::FALSE_BYTE + u8::from(k == NK::True)),
        NK::Date32 => {
            sc.clear();
            write_date32_bytes(p as i32, sc);
            C::write_str(sc, out)?;
        }
        NK::Timestamp64 | NK::Decimal64 => C::write_temporal_or_dec(p, m, k, ctx, opts, out, sc)?,
        _ => out.push(C::NULL_BYTE),
    }
    Ok(())
}

pub(crate) fn encode_tree_node<C: BinaryCodec>(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
    opts: C::WriteOpts,
    depth: usize,
    out: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> Result<(), C::Err> {
    let (max_depth, sort) = C::cfg(opts);
    if depth > max_depth {
        return Err(C::err(Some(idx as u64)));
    }
    let Some(&node) = tape.nodes().get(idx) else {
        out.push(C::NULL_BYTE);
        return Ok(());
    };
    let ctx = match facts {
        Some(f) => match C::handle_facts(tape, f, idx, opts, out)? {
            Some(c) => c,
            None => return Ok(()),
        },
        None => C::FactCtx::default(),
    };
    let fl = node.flags();
    match node.kind() {
        Some(NK::String | NK::Text | NK::Attr) => {
            if (fl & node_flags::NEEDS_DECODE) != 0 {
                scratch.clear();
                let _ = tape.decode_string(node, scratch);
                C::write_str(scratch, out)?;
            } else {
                C::write_str(tape.raw_bytes(node).unwrap_or(&[]), out)?;
            }
        }
        Some(NK::Number) => C::write_number_with_ctx(tape, facts, node, ctx, opts, out, scratch)?,
        Some(NK::Object) => {
            let end = (idx + node.n() as usize).min(tape.nodes().len());
            let (mut cur, mut pairs, hp, mut enc) = (idx + 1, 0usize, out.len(), Vec::new());
            if !sort {
                out.push(0);
            }
            while cur < end {
                let vi = tape.next_sibling(cur);
                if vi >= end {
                    break;
                }
                if sort {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    encode_tree_node::<C>(tape, facts, cur, opts, depth + 1, &mut kb, scratch)?;
                    encode_tree_node::<C>(tape, facts, vi, opts, depth + 1, &mut vb, scratch)?;
                    enc.push(C::node_entry(tape, cur, kb, vb, scratch));
                } else {
                    encode_tree_node::<C>(tape, facts, cur, opts, depth + 1, out, scratch)?;
                    encode_tree_node::<C>(tape, facts, vi, opts, depth + 1, out, scratch)?;
                    pairs += 1;
                }
                cur = tape.next_sibling(vi);
            }
            if sort {
                C::finish_map(enc, opts, out)?;
            } else {
                C::patch_container(true, pairs, hp, out)?;
            }
        }
        Some(NK::Array) => {
            let end = (idx + node.n() as usize).min(tape.nodes().len());
            let n = tape.container_len(idx as u32).unwrap_or(0) as usize;
            C::write_container_head(false, n, out)?;
            let mut cur = idx + 1;
            while cur < end {
                encode_tree_node::<C>(tape, facts, cur, opts, depth + 1, out, scratch)?;
                cur = tape.next_sibling(cur);
            }
        }
        Some(NK::Bytes) => C::write_bin(tape.raw_bytes(node).unwrap_or(&[]), out)?,
        Some(NK::Document) => match find_first_elem(tape, idx) {
            Some(el) => encode_tree_node::<C>(tape, facts, el, opts, depth, out, scratch)?,
            None => out.push(C::NULL_BYTE),
        },
        Some(NK::Element) => {
            let (attrs, children, text, _) = collect_markup_element(tape, idx, true, None, scratch);
            if attrs.is_empty() && children.is_empty() {
                C::write_str(&text, out)?;
            } else {
                let mut pairs = Vec::with_capacity(attrs.len() + 1 + children.len());
                for (k, v) in attrs {
                    let mut vb = Vec::with_capacity(v.len() + 5);
                    C::write_str(v, &mut vb)?;
                    pairs.push(C::str_entry(k.as_bytes(), vb)?);
                }
                if !text.is_empty() {
                    let mut vb = Vec::with_capacity(text.len() + 5);
                    C::write_str(&text, &mut vb)?;
                    pairs.push(C::str_entry(b"#text", vb)?);
                }
                for (tag, list) in children {
                    let mut vb = Vec::new();
                    if list.len() != 1 {
                        C::write_container_head(false, list.len(), &mut vb)?;
                    }
                    for el in list {
                        encode_tree_node::<C>(tape, facts, el, opts, depth + 1, &mut vb, scratch)?;
                    }
                    pairs.push(C::str_entry(tag, vb)?);
                }
                C::finish_map(pairs, opts, out)?;
            }
        }
        Some(k) => write_typed_shared::<C>(node.lo(), node.n(), k, ctx, opts, out, scratch)?,
        None => out.push(C::NULL_BYTE),
    }
    Ok(())
}

#[cfg(feature = "__columnar")]
pub(crate) fn encode_scalar<C: BinaryCodec>(
    val: &ScalarValue,
    opts: C::WriteOpts,
    depth: usize,
    out: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> Result<(), C::Err> {
    let (max_depth, sort) = C::cfg(opts);
    if depth > max_depth {
        return Err(C::err(Some(0)));
    }
    let dctx = C::FactCtx::default();
    match val {
        ScalarValue::Null | ScalarValue::Absent => out.push(C::NULL_BYTE),
        ScalarValue::Bool(b) => out.push(C::FALSE_BYTE + u8::from(*b)),
        ScalarValue::Int32(v) => C::write_i64(i64::from(*v), out),
        ScalarValue::Int64(v) => C::write_i64(*v, out),
        ScalarValue::UInt64(v) => C::write_u64(*v, out),
        ScalarValue::Int128(v) => C::write_i128(*v, opts, out, scratch)?,
        ScalarValue::Decimal128 { value, scale, .. } => {
            C::write_decimal128(*value, *scale, opts, out, scratch)?;
        }
        ScalarValue::Date32(d) => {
            write_typed_shared::<C>(*d as u64, 0, NK::Date32, dctx, opts, out, scratch)?;
        }
        ScalarValue::Timestamp64 { ticks, unit, .. } => {
            write_typed_shared::<C>(
                *ticks as u64,
                (*unit as u32) << 16,
                NK::Timestamp64,
                dctx,
                opts,
                out,
                scratch,
            )?;
        }
        ScalarValue::Float64(v) => C::write_float(*v, opts, out),
        ScalarValue::Utf8(s) => C::write_str(s.as_bytes(), out)?,
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => C::write_bin(b, out)?,
        ScalarValue::List(xs) => {
            C::write_container_head(false, xs.len(), out)?;
            for x in xs {
                encode_scalar::<C>(x, opts, depth + 1, out, scratch)?;
            }
        }
        ScalarValue::Struct(fs) => {
            if sort {
                let mut enc = Vec::with_capacity(fs.len());
                for (k, v) in fs {
                    let mut vb = Vec::new();
                    encode_scalar::<C>(v, opts, depth + 1, &mut vb, scratch)?;
                    enc.push(C::str_entry(k.as_bytes(), vb)?);
                }
                C::finish_map(enc, opts, out)?;
            } else {
                C::write_container_head(true, fs.len(), out)?;
                for (k, v) in fs {
                    C::write_str(k.as_bytes(), out)?;
                    encode_scalar::<C>(v, opts, depth + 1, out, scratch)?;
                }
            }
        }
    }
    Ok(())
}

macro_rules! define_binary_encode_sink {
    ($name:ident, $codec:ty, $opts:ty, $err:ty, $label:literal) => {
        enum EncodeFrame {
            Seq(bool, usize, usize),
            Sorted(
                alloc::vec::Vec<u8>,
                alloc::vec::Vec<<$codec as $crate::model::binary_codec::BinaryCodec>::MapEntry>,
                Option<<$codec as $crate::model::binary_codec::BinaryCodec>::CurKey>,
            ),
        }
        #[doc = concat!("Zero-`TreeTape` [`crate::model::DemandSink`] streaming any parser directly into ", $label, " bytes.")]
        pub struct $name<'src> {
            src: &'src [u8],
            opts: $opts,
            out: alloc::vec::Vec<u8>,
            sc: alloc::vec::Vec<u8>,
            stack: alloc::vec::Vec<EncodeFrame>,
            err: Option<$err>,
        }
        impl<'src> $name<'src> {
            /// Creates a new streaming encoder borrowing `src`.
            #[must_use]
            pub fn new(src: &'src [u8], opts: $opts) -> Self {
                Self {
                    src,
                    opts,
                    out: alloc::vec::Vec::with_capacity(src.len().min($crate::model::write::TRANSCODE_FLUSH)),
                    sc: alloc::vec::Vec::new(),
                    stack: alloc::vec::Vec::with_capacity(16),
                    err: None,
                }
            }
            /// Resets parser state for the next document while retaining already-encoded output bytes.
            pub fn reset_for_next(&mut self, src: &'src [u8]) {
                (self.src, self.err) = (src, None);
                self.stack.clear();
            }
            /// Consumes the sink and returns the encoded bytes.
            pub fn finish(self) -> Result<alloc::vec::Vec<u8>, $err> {
                self.err.map_or(Ok(self.out), Err)
            }
            #[inline(always)]
            fn bump(&mut self, sk: Option<bool>, raw: &[u8]) {
                use $crate::model::binary_codec::BinaryCodec as BC;
                match self.stack.last_mut() {
                    Some(EncodeFrame::Seq(_, _, n)) => *n += 1,
                    Some(EncodeFrame::Sorted(_, es, cur)) => {
                        let b = core::mem::take(&mut self.out);
                        match cur.take() {
                            Some(k) => es.push(<$codec as BC>::sink_entry(k, b)),
                            None => *cur = Some(<$codec as BC>::sink_cur_key(sk, raw, &self.sc, b)),
                        }
                    }
                    None => {}
                }
            }
        }
        impl $crate::model::DemandSink for $name<'_> {
            const CAN_SKIP: bool = false;
            type Regs = ();
            fn init_regs(&mut self) {}
            fn finish_regs(&mut self, _: ()) {}
            #[inline(always)]
            fn on_scalar(&mut self, _: (), o: u64, n: u32, k: $crate::model::NodeKind, r: $crate::model::NodeRole, f: u16) -> ((), $crate::model::SinkAction) {
                self.on_scalar_bytes((), &self.src[o as usize..o as usize + n as usize], k, r, f)
            }
            #[inline(always)]
            fn on_scalar_bytes(&mut self, _: (), b: &[u8], k: $crate::model::NodeKind, _: $crate::model::NodeRole, fl: u16) -> ((), $crate::model::SinkAction) {
                use $crate::model::binary_codec::{BinaryCodec as BC, write_num_raw_shared};
                use $crate::model::{NodeKind as NK, SinkAction as SA, node_flags, unescape_json_string};
                let (mut sk, mut res) = (None, Ok(()));
                match k {
                    NK::String | NK::Text | NK::Attr if (fl & node_flags::NEEDS_DECODE) != 0 => {
                        sk = Some(true);
                        res = unescape_json_string(b, &mut self.sc)
                            .map_err(|_| <$codec as BC>::err(None))
                            .and_then(|()| <$codec as BC>::write_str(&self.sc, &mut self.out));
                    }
                    NK::String | NK::Text | NK::Attr => {
                        sk = Some(false);
                        res = <$codec as BC>::write_str(b, &mut self.out);
                    }
                    NK::Number => res = write_num_raw_shared::<$codec>(b, fl, self.opts, &mut self.out, &mut self.sc),
                    NK::False | NK::True => self.out.push(<$codec as BC>::FALSE_BYTE + u8::from(k == NK::True)),
                    NK::Bytes => res = <$codec as BC>::write_bin(b, &mut self.out),
                    _ => self.out.push(<$codec as BC>::NULL_BYTE),
                }
                if let Err(e) = res { self.err = Some(e); return ((), SA::Abort); }
                self.bump(sk, b);
                ((), SA::Continue)
            }
            #[inline(always)]
            fn on_typed_scalar(&mut self, _: (), lo: u64, m: u32, k: $crate::model::NodeKind, _: $crate::model::NodeRole, _: u16) -> ((), $crate::model::SinkAction) {
                use $crate::model::binary_codec::write_typed_shared;
                use $crate::model::SinkAction as SA;
                if let Err(e) = write_typed_shared::<$codec>(lo, m, k, Default::default(), self.opts, &mut self.out, &mut self.sc) {
                    self.err = Some(e);
                    return ((), SA::Abort);
                }
                self.bump(None, &[]);
                ((), SA::Continue)
            }
            fn on_open(&mut self, _: (), lo: u64, k: $crate::model::NodeKind, _: $crate::model::NodeRole) -> ((), $crate::model::SinkAction) {
                use $crate::model::binary_codec::BinaryCodec as BC;
                use $crate::model::{NodeKind as NK, SinkAction as SA};
                let (max_depth, sort) = <$codec as BC>::cfg(self.opts);
                if self.stack.len() >= max_depth { self.err = Some(<$codec as BC>::err(Some(lo))); return ((), SA::Abort); }
                let m = k == NK::Object;
                if m && sort {
                    let saved = core::mem::take(&mut self.out);
                    self.stack.push(EncodeFrame::Sorted(saved, alloc::vec::Vec::new(), None));
                } else {
                    self.stack.push(EncodeFrame::Seq(m, self.out.len(), 0));
                    self.out.push(0);
                }
                ((), SA::Continue)
            }
            fn on_close(&mut self, _: (), _: u64, _: $crate::model::NodeKind) -> ((), $crate::model::SinkAction) {
                use $crate::model::binary_codec::BinaryCodec as BC;
                use $crate::model::SinkAction as SA;
                let res = match self.stack.pop() {
                    Some(EncodeFrame::Seq(m, hp, c)) => <$codec as BC>::patch_container(m, c >> usize::from(m), hp, &mut self.out),
                    Some(EncodeFrame::Sorted(saved, es, _)) => { self.out = saved; <$codec as BC>::finish_map(es, self.opts, &mut self.out) }
                    None => Ok(()),
                };
                if let Err(e) = res { self.err = Some(e); return ((), SA::Abort); }
                self.bump(None, &[]);
                ((), SA::Continue)
            }
        }
    };
}
pub(crate) use define_binary_encode_sink;

macro_rules! define_binary_writer {
    ($name:ident, $codec:ty, $opts:ty, $err:ty, $label:literal) => {
        #[doc = concat!("Streaming ", $label, " [`FormatWriter`] emitting directly to [`ByteWrite`].")]
        #[derive(Debug, Clone)]
        pub struct $name {
            opts: $opts,
            buf: Vec<u8>,
            scratch: Vec<u8>,
            bytes_written: u64,
        }
        impl $name {
            /// Creates a new streaming writer with explicit options.
            #[must_use]
            pub fn new(opts: $opts) -> Self {
                Self {
                    opts,
                    buf: Vec::with_capacity(4096),
                    scratch: Vec::new(),
                    bytes_written: 0,
                }
            }
            /// Creates a streaming writer from generic [`WriteOptions`].
            pub fn from_write_options(opts: WriteOptions) -> Result<Self, WriteError> {
                Ok(Self::new(<$codec as BinaryCodec>::from_wopts(opts)))
            }
            fn flush(
                &mut self,
                out: &mut dyn ByteWrite,
                dropped: $crate::model::facts::FactMask,
            ) -> Result<WriteReport, WriteError> {
                out.write_all(&self.buf)?;
                let bytes_written = self.buf.len() as u64;
                self.bytes_written += bytes_written;
                Ok(WriteReport {
                    bytes_written,
                    dropped_facts: dropped,
                })
            }
        }
        /// Serializes `tape` (and optional `facts`) with explicit options.
        pub fn to_bytes_with_options(
            tape: &TreeTape<'_>,
            facts: Option<&TreeFacts>,
            opts: $opts,
        ) -> Result<Vec<u8>, $err> {
            let (mut out, mut sc) = (Vec::new(), Vec::new());
            $crate::model::binary_codec::encode_tree_node::<$codec>(
                tape,
                facts.filter(|f| !f.is_empty()),
                0,
                opts,
                0,
                &mut out,
                &mut sc,
            )?;
            Ok(out)
        }
        impl FormatWriter for $name {
            #[inline]
            fn format(&self) -> FormatId {
                <$codec as BinaryCodec>::FORMAT
            }
            fn write_tree(
                &mut self,
                tape: &TreeTape<'_>,
                facts: Option<&TreeFacts>,
                out: &mut dyn ByteWrite,
            ) -> Result<WriteReport, WriteError> {
                let facts = facts.filter(|f| !f.is_empty());
                let dropped = $crate::model::write::present_facts_fast(tape, facts)
                    - <$codec as BinaryCodec>::FORMAT.caps().native_facts;
                self.buf.clear();
                $crate::model::binary_codec::encode_tree_node::<$codec>(
                    tape,
                    facts,
                    0,
                    self.opts,
                    0,
                    &mut self.buf,
                    &mut self.scratch,
                )
                .map_err(<$codec as BinaryCodec>::err_to_write)?;
                self.flush(out, dropped)
            }
            #[cfg(feature = "__columnar")]
            fn write_scalar(
                &mut self,
                val: &$crate::model::columnar::ScalarValue,
                out: &mut dyn ByteWrite,
            ) -> Result<WriteReport, WriteError> {
                self.buf.clear();
                $crate::model::binary_codec::encode_scalar::<$codec>(
                    val,
                    self.opts,
                    0,
                    &mut self.buf,
                    &mut self.scratch,
                )
                .map_err(<$codec as BinaryCodec>::err_to_write)?;
                self.flush(out, $crate::model::facts::FactMask::NONE)
            }
            fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
                out.flush()?;
                Ok(WriteReport {
                    bytes_written: self.bytes_written,
                    dropped_facts: $crate::model::facts::FactMask::NONE,
                })
            }
        }
    };
}
pub(crate) use define_binary_writer;
