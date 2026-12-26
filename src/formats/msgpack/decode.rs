//! Iterative MessagePack validator and `TreeTape` + `TreeFacts` decoder.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::kern::utf8::validate_utf8;
use crate::model::facts::{FactKind, FactSpan, TreeFacts};
use crate::model::{
    DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, TreeTape, ValidateSink, node_flags,
};

use super::{
    MsgPackDocument, MsgPackError, MsgPackOptions, decode_timestamp, timestamp_to_node_parts,
};

#[inline]
fn need(ok: bool, e: MsgPackError) -> Result<(), MsgPackError> {
    if ok { Ok(()) } else { Err(e) }
}

/// Validates a single MessagePack document with default [`MsgPackOptions`] without allocating a
/// tape or facts side-table.
pub fn validate(src: &[u8]) -> Result<(), MsgPackError> {
    validate_with_options(src, MsgPackOptions::default())
}

/// Validates a single MessagePack document with explicit [`MsgPackOptions`] without allocating a
/// tape or facts side-table.
pub fn validate_with_options(src: &[u8], opts: MsgPackOptions) -> Result<(), MsgPackError> {
    need(!src.is_empty(), MsgPackError::Empty)?;
    let (mut dec, mut stack) = (
        Decoder::<ValidateSink, false>::with_sink(src, opts, ValidateSink),
        Vec::with_capacity(16),
    );
    let end = dec.decode_one(0, &mut stack)?;
    need(end == src.len(), MsgPackError::TrailingBytes(end as u64))?;
    Ok(())
}

/// Validates a concatenated MessagePack multi-document stream with default [`MsgPackOptions`]
/// without allocating a tape or facts side-table.
pub fn validate_stream(src: &[u8]) -> Result<(), MsgPackError> {
    validate_stream_with_options(src, MsgPackOptions::default())
}

/// Validates a concatenated MessagePack multi-document stream with explicit [`MsgPackOptions`]
/// without allocating a tape or facts side-table.
pub fn validate_stream_with_options(src: &[u8], opts: MsgPackOptions) -> Result<(), MsgPackError> {
    let mut dec = Decoder::<ValidateSink, false>::with_sink(src, opts, ValidateSink);
    let (mut stack, mut pos) = (Vec::with_capacity(16), 0usize);
    while pos < src.len() {
        dec.node_count = 0;
        dec.regs = dec.sink.init_regs();
        pos = dec.decode_one(pos, &mut stack)?;
    }
    Ok(())
}

/// Parses a single MessagePack document into a [`MsgPackDocument`] with default options.
pub fn parse(src: &[u8]) -> Result<MsgPackDocument<'_>, MsgPackError> {
    parse_with_options(src, MsgPackOptions::default())
}

/// Parses a single MessagePack document into a [`MsgPackDocument`] with explicit options.
pub fn parse_with_options(
    src: &[u8],
    opts: MsgPackOptions,
) -> Result<MsgPackDocument<'_>, MsgPackError> {
    need(!src.is_empty(), MsgPackError::Empty)?;
    let (mut dec, mut stack) = (
        Decoder::new(src, opts, src.len() >> 4),
        Vec::with_capacity(16),
    );
    let end = dec.decode_one(0, &mut stack).map_err(|e| dec.map_err(e))?;
    need(end == src.len(), MsgPackError::TrailingBytes(end as u64))?;
    let tape = dec.sink.finish(end as u64)?;
    dec.facts.finalize();
    Ok(MsgPackDocument {
        tape,
        facts: dec.facts,
    })
}

/// Parses a concatenated MessagePack multi-document stream with default options.
pub fn parse_stream(src: &[u8]) -> Result<Vec<MsgPackDocument<'_>>, MsgPackError> {
    parse_stream_with_options(src, MsgPackOptions::default())
}

/// Parses a concatenated MessagePack multi-document stream with explicit options.
pub fn parse_stream_with_options(
    src: &[u8],
    opts: MsgPackOptions,
) -> Result<Vec<MsgPackDocument<'_>>, MsgPackError> {
    let (mut docs, mut total) = (Vec::new(), 0usize);
    parse_stream_each_with_options(src, opts, |tape, facts| {
        let tape = tape.clone();
        let facts = facts.map_or_else(TreeFacts::new, Clone::clone);
        let bytes = core::mem::size_of::<MsgPackDocument<'_>>()
            .saturating_add(tape.nodes().len().saturating_mul(16) + tape.arena().len())
            .saturating_add(facts.entries().len().saturating_mul(16) + facts.arena().len());
        total = total.saturating_add(bytes);
        need(total <= opts.max_bytes, MsgPackError::LimitExceeded(0))?;
        docs.try_reserve(1)
            .map_err(|_| MsgPackError::LimitExceeded(0))?;
        docs.push(MsgPackDocument { tape, facts });
        Ok::<(), MsgPackError>(())
    })?;
    Ok(docs)
}

/// Streams a MessagePack sequence record-by-record into a reused tape buffer, invoking `on_doc`
/// with each decoded `(&TreeTape, Option<&TreeFacts>)` without retaining documents.
pub fn parse_stream_each<'src, E: From<MsgPackError>>(
    src: &'src [u8],
    on_doc: impl FnMut(&TreeTape<'src>, Option<&TreeFacts>) -> Result<(), E>,
) -> Result<(), E> {
    parse_stream_each_with_options(src, MsgPackOptions::default(), on_doc)
}

/// Streams a MessagePack sequence record-by-record with explicit [`MsgPackOptions`].
pub fn parse_stream_each_with_options<'src, E: From<MsgPackError>>(
    src: &'src [u8],
    opts: MsgPackOptions,
    mut on_doc: impl FnMut(&TreeTape<'src>, Option<&TreeFacts>) -> Result<(), E>,
) -> Result<(), E> {
    let mut dec = Decoder::new(src, opts, (src.len() >> 4).min(256));
    let (mut stack, mut pos) = (Vec::with_capacity(16), 0usize);
    while pos < src.len() {
        dec.sink.reset();
        dec.regs = dec.sink.init_regs();
        if !dec.facts.is_empty() {
            dec.facts = TreeFacts::new();
        }
        dec.node_count = 0;
        let next = dec
            .decode_one(pos, &mut stack)
            .map_err(|e| dec.map_err(e))?;
        let tape = dec
            .sink
            .finish_in_place(next as u64)
            .map_err(MsgPackError::from)?;
        let facts = (!dec.facts.is_empty()).then(|| {
            dec.facts.finalize();
            &dec.facts
        });
        on_doc(tape, facts)?;
        pos = next;
    }
    Ok(())
}

#[inline(always)]
fn take_bytes(src: &[u8], pos: usize, n: usize) -> Result<&[u8], MsgPackError> {
    let end = pos
        .checked_add(n)
        .ok_or(MsgPackError::LimitExceeded(pos as u64))?;
    src.get(pos..end)
        .ok_or(MsgPackError::UnexpectedEof(pos as u64))
}

#[inline(always)]
pub(super) fn read_be(src: &[u8], pos: usize, n: usize) -> Result<u64, MsgPackError> {
    let s = take_bytes(src, pos, n)?;
    Ok(match n {
        1 => u64::from(s[0]),
        2 => u64::from(u16::from_be_bytes([s[0], s[1]])),
        4 => u64::from(u32::from_be_bytes([s[0], s[1], s[2], s[3]])),
        _ => u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
    })
}

pub(super) fn decode_stream_to_sink<S: DemandSink>(
    src: &[u8],
    opts: MsgPackOptions,
    sink: S,
    mut on_doc: impl FnMut(&mut S, usize) -> Result<(), MsgPackError>,
) -> Result<S, MsgPackError> {
    let mut dec = Decoder::<S, false>::with_sink(src, opts, sink);
    let (mut stack, mut pos) = (Vec::with_capacity(16), 0usize);
    while pos < src.len() {
        dec.regs = dec.sink.init_regs();
        pos = dec.decode_one(pos, &mut stack)?;
        on_doc(&mut dec.sink, pos)?;
    }
    Ok(dec.sink)
}

#[derive(Clone, Copy)]
struct Frame(bool, u64, bool); // (is_map, rem, key)

struct Decoder<'src, S: DemandSink = TapeSink<'src>, const TRACK_FACTS: bool = true> {
    src: &'src [u8],
    opts: MsgPackOptions,
    sink: S,
    regs: S::Regs,
    facts: TreeFacts,
    node_count: u32,
}

impl<'src> Decoder<'src, TapeSink<'src>, true> {
    fn new(src: &'src [u8], opts: MsgPackOptions, cap: usize) -> Self {
        Self::with_sink(src, opts, TapeSink::with_capacity(src, cap))
    }
    fn map_err(&self, e: MsgPackError) -> MsgPackError {
        if let MsgPackError::LimitExceeded(pos) = e
            && let Some(k) = self.sink.failure_kind()
        {
            return MsgPackError::Parse(crate::model::ParseError::new(pos as usize, k));
        }
        e
    }
}

impl<'src, S: DemandSink, const TRACK_FACTS: bool> Decoder<'src, S, TRACK_FACTS> {
    fn with_sink(src: &'src [u8], opts: MsgPackOptions, mut sink: S) -> Self {
        let regs = sink.init_regs();
        Self {
            src,
            opts,
            sink,
            regs,
            facts: TreeFacts::new(),
            node_count: 0,
        }
    }

    #[inline(always)]
    fn step(
        &mut self,
        (regs, act): (S::Regs, SinkAction),
        pos: usize,
        inc: bool,
    ) -> Result<(), MsgPackError> {
        self.regs = regs;
        need(
            act == SinkAction::Continue,
            MsgPackError::LimitExceeded(pos as u64),
        )?;
        self.node_count += u32::from(inc);
        Ok(())
    }

    #[inline(always)]
    fn emit_typed(
        &mut self,
        lo: u64,
        meta: u32,
        k: NodeKind,
        r: NodeRole,
        pos: usize,
    ) -> Result<(), MsgPackError> {
        let s = self.sink.on_typed_scalar(self.regs, lo, meta, k, r, 0);
        self.step(s, pos, true)
    }

    fn decode_one(
        &mut self,
        start_pos: usize,
        stack: &mut Vec<Frame>,
    ) -> Result<usize, MsgPackError> {
        stack.clear();
        let (mut pos, mut root_done) = (start_pos, false);
        loop {
            while let Some(&top) = stack.last()
                && top.1 == 0
            {
                stack.pop();
                let k = [NodeKind::Array, NodeKind::Object][usize::from(top.0)];
                let r = self.sink.on_close(self.regs, pos as u64, k);
                self.step(r, pos, false)?;
            }
            if stack.is_empty() && root_done {
                self.sink.finish_regs(self.regs);
                return Ok(pos);
            }
            let &b = self
                .src
                .get(pos)
                .ok_or(MsgPackError::UnexpectedEof(pos as u64))?;
            let item_start = pos;
            let role = match stack.last_mut() {
                None => {
                    root_done = true;
                    NodeRole::Value
                }
                Some(f) => {
                    f.1 -= 1;
                    let r = [NodeRole::Value, NodeRole::Key][usize::from(f.0 && f.2)];
                    f.2 ^= f.0;
                    r
                }
            };
            match b {
                0x00..=0x7F | 0xE0..=0xFF => {
                    pos += 1;
                    self.emit_typed(
                        i64::from(b as i8) as u64,
                        0,
                        NodeKind::Int,
                        role,
                        item_start,
                    )?;
                }
                0x80..=0x9F | 0xDC..=0xDF => {
                    need(
                        stack.len() < self.opts.max_depth,
                        MsgPackError::DepthExceeded(pos as u64),
                    )?;
                    let is_map = matches!(b, 0x80..=0x8F | 0xDE | 0xDF);
                    let (count, hlen) = match b {
                        0x80..=0x9F => (u64::from(b & 0x0F), 1usize),
                        0xDC | 0xDE => (read_be(self.src, pos + 1, 2)?, 3),
                        _ => (read_be(self.src, pos + 1, 4)?, 5),
                    };
                    pos += hlen;
                    let n = if is_map {
                        count
                            .checked_mul(2)
                            .ok_or(MsgPackError::LimitExceeded(item_start as u64))?
                    } else {
                        count
                    };
                    need(
                        n <= (self.src.len() - pos) as u64,
                        MsgPackError::UnexpectedEof(item_start as u64),
                    )?;
                    let k = [NodeKind::Array, NodeKind::Object][usize::from(is_map)];
                    let _ = role;
                    let r = self
                        .sink
                        .on_open(self.regs, item_start as u64, k, NodeRole::Value);
                    self.step(r, item_start, true)?;
                    stack.push(Frame(is_map, n, true));
                }
                0xA0..=0xBF | 0xD9..=0xDB | 0xC4..=0xC6 => {
                    let is_str = !matches!(b, 0xC4..=0xC6);
                    let (len, hlen) = match b {
                        0xA0..=0xBF => (usize::from(b & 0x1F), 1usize),
                        0xD9 | 0xC4 => (read_be(self.src, pos + 1, 1)? as usize, 2),
                        0xDA | 0xC5 => (read_be(self.src, pos + 1, 2)? as usize, 3),
                        _ => (read_be(self.src, pos + 1, 4)? as usize, 5),
                    };
                    need(
                        len <= self.opts.max_bytes,
                        MsgPackError::LimitExceeded(item_start as u64),
                    )?;
                    let start = pos + hlen;
                    let bytes = take_bytes(self.src, start, len)?;
                    let (k, fl) = if is_str {
                        let ascii = bytes.is_ascii();
                        need(
                            ascii || !self.opts.strict_utf8 || validate_utf8(bytes),
                            MsgPackError::InvalidUtf8(start as u64),
                        )?;
                        (
                            NodeKind::String,
                            if ascii { node_flags::PURE_ASCII } else { 0 },
                        )
                    } else {
                        (NodeKind::Bytes, 0)
                    };
                    pos = start + len;
                    let r = self
                        .sink
                        .on_scalar(self.regs, start as u64, len as u32, k, role, fl);
                    self.step(r, item_start, true)?;
                }
                0xC0 | 0xC2 | 0xC3 => {
                    pos += 1;
                    let k = [
                        NodeKind::Null,
                        NodeKind::Null,
                        NodeKind::False,
                        NodeKind::True,
                    ][(b - 0xC0) as usize];
                    self.emit_typed(0, 0, k, role, item_start)?;
                }
                0xC1 => return Err(MsgPackError::ReservedByte(pos as u64)),
                0xC7..=0xC9 | 0xD4..=0xD8 => {
                    let (len, ty_off) = match b {
                        0xC7 => (read_be(self.src, pos + 1, 1)? as usize, pos + 2),
                        0xC8 => (read_be(self.src, pos + 1, 2)? as usize, pos + 3),
                        0xC9 => (read_be(self.src, pos + 1, 4)? as usize, pos + 5),
                        _ => (1usize << (b - 0xD4), pos + 1),
                    };
                    need(
                        len <= self.opts.max_bytes,
                        MsgPackError::LimitExceeded(item_start as u64),
                    )?;
                    let ext_type = take_bytes(self.src, ty_off, 1)?[0] as i8;
                    let ds = ty_off + 1;
                    let payload = take_bytes(self.src, ds, len)?;
                    pos = ds + len;
                    if TRACK_FACTS {
                        let sp = FactSpan::source(ds as u64, len as u32);
                        self.facts
                            .push(self.node_count, FactKind::MsgPackExt { ext_type, data: sp });
                    }
                    if ext_type == -1 && self.opts.validate_timestamps {
                        let (sec, nsec) = decode_timestamp(payload)
                            .map_err(|_| MsgPackError::InvalidTimestamp(item_start as u64))?;
                        let (t, u, tz) = timestamp_to_node_parts(sec, nsec);
                        let meta = u32::from(tz) | (u << 16);
                        self.emit_typed(t as u64, meta, NodeKind::Timestamp64, role, item_start)?;
                    } else {
                        let (lo, len) = (ds as u64, len as u32);
                        let r = self
                            .sink
                            .on_scalar(self.regs, lo, len, NodeKind::Bytes, role, 0);
                        self.step(r, item_start, true)?;
                    }
                }
                0xCA | 0xCB => {
                    let nb = 4 << usize::from(b == 0xCB);
                    let raw = read_be(self.src, pos + 1, nb)?;
                    let bits = if b == 0xCA {
                        f64::from(f32::from_bits(raw as u32)).to_bits()
                    } else {
                        raw
                    };
                    pos += 1 + nb;
                    self.emit_typed(bits, 0, NodeKind::Float, role, item_start)?;
                }
                0xCC..=0xD3 => {
                    let nb = 1usize << ((b - 0xCC) & 3);
                    let raw = read_be(self.src, pos + 1, nb)?;
                    pos += 1 + nb;
                    let (v, k) = if b <= 0xCF {
                        (
                            raw,
                            [NodeKind::Uint, NodeKind::Int][usize::from(raw <= i64::MAX as u64)],
                        )
                    } else {
                        let s = match nb {
                            1 => i64::from(raw as i8),
                            2 => i64::from(raw as i16),
                            4 => i64::from(raw as i32),
                            _ => raw as i64,
                        };
                        (s as u64, NodeKind::Int)
                    };
                    self.emit_typed(v, 0, k, role, item_start)?;
                }
            }
        }
    }
}
