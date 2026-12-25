//! Iterative MessagePack validator and `TreeTape` + `TreeFacts` decoder.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::kern::utf8::validate_utf8;
use crate::model::facts::{FactKind, FactSpan, TreeFacts};
use crate::model::{DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, node_flags};

use super::{
    MsgPackDocument, MsgPackError, MsgPackOptions, decode_timestamp, timestamp_to_node_parts,
};

#[inline]
fn need(ok: bool, e: MsgPackError) -> Result<(), MsgPackError> {
    if ok { Ok(()) } else { Err(e) }
}

/// Validates a single MessagePack document with default [`MsgPackOptions`].
pub fn validate(src: &[u8]) -> Result<(), MsgPackError> {
    parse_with_options(src, MsgPackOptions::default()).map(|_| ())
}

/// Validates a single MessagePack document with explicit [`MsgPackOptions`].
pub fn validate_with_options(src: &[u8], opts: MsgPackOptions) -> Result<(), MsgPackError> {
    parse_with_options(src, opts).map(|_| ())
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
    let mut dec = Decoder::new(src, opts);
    let end = dec.decode_one(0)?;
    need(end == src.len(), MsgPackError::TrailingBytes(end as u64))?;
    dec.finish(end as u64)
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
    let (mut docs, mut pos) = (Vec::new(), 0usize);
    while pos < src.len() {
        let mut dec = Decoder::new(src, opts);
        let next = dec.decode_one(pos)?;
        docs.push(dec.finish(next as u64)?);
        pos = next;
    }
    Ok(docs)
}

#[inline]
fn take_bytes(src: &[u8], pos: usize, n: usize) -> Result<&[u8], MsgPackError> {
    let end = pos
        .checked_add(n)
        .ok_or(MsgPackError::LimitExceeded(pos as u64))?;
    src.get(pos..end)
        .ok_or(MsgPackError::UnexpectedEof(pos as u64))
}

#[inline]
fn read_be(src: &[u8], pos: usize, n: usize) -> Result<u64, MsgPackError> {
    Ok(take_bytes(src, pos, n)?
        .iter()
        .fold(0u64, |a, &b| (a << 8) | u64::from(b)))
}

#[derive(Clone, Copy)]
struct Frame {
    is_map: bool,
    rem: u64,
    key: bool,
}

struct Decoder<'src> {
    src: &'src [u8],
    opts: MsgPackOptions,
    sink: TapeSink<'src>,
    regs: <TapeSink<'src> as DemandSink>::Regs,
    facts: TreeFacts,
    node_count: u32,
}

impl<'src> Decoder<'src> {
    fn new(src: &'src [u8], opts: MsgPackOptions) -> Self {
        let mut sink = TapeSink::new(src);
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

    fn finish(mut self, end: u64) -> Result<MsgPackDocument<'src>, MsgPackError> {
        let tape = self.sink.finish(end)?;
        self.facts.finalize();
        Ok(MsgPackDocument {
            tape,
            facts: self.facts,
        })
    }

    fn step(
        &mut self,
        res: (<TapeSink<'src> as DemandSink>::Regs, SinkAction),
        pos: usize,
        inc: bool,
    ) -> Result<(), MsgPackError> {
        self.regs = res.0;
        if res.1 != SinkAction::Continue {
            return Err(self
                .sink
                .failure_kind()
                .map_or(MsgPackError::LimitExceeded(pos as u64), |k| {
                    MsgPackError::Parse(crate::model::ParseError::new(pos, k))
                }));
        }
        self.node_count += u32::from(inc);
        Ok(())
    }

    fn emit_typed(
        &mut self,
        lo: u64,
        meta: u32,
        k: NodeKind,
        role: NodeRole,
        pos: usize,
    ) -> Result<(), MsgPackError> {
        let r = self.sink.on_typed_scalar(self.regs, lo, meta, k, role, 0);
        self.step(r, pos, true)
    }

    fn emit_slice(
        &mut self,
        start: usize,
        len: usize,
        k: NodeKind,
        role: NodeRole,
        fl: u16,
        pos: usize,
    ) -> Result<(), MsgPackError> {
        let r = self
            .sink
            .on_scalar(self.regs, start as u64, len as u32, k, role, fl);
        self.step(r, pos, true)
    }

    fn decode_one(&mut self, start_pos: usize) -> Result<usize, MsgPackError> {
        let (mut stack, mut pos, mut root_done) =
            (Vec::<Frame>::with_capacity(16), start_pos, false);
        loop {
            while let Some(&top) = stack.last()
                && top.rem == 0
            {
                stack.pop();
                let k = if top.is_map {
                    NodeKind::Object
                } else {
                    NodeKind::Array
                };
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
                    f.rem -= 1;
                    let r = if f.is_map && f.key {
                        NodeRole::Key
                    } else {
                        NodeRole::Value
                    };
                    f.key ^= f.is_map;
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
                    let k = if is_map {
                        NodeKind::Object
                    } else {
                        NodeKind::Array
                    };
                    let r = self
                        .sink
                        .on_open(self.regs, item_start as u64, k, NodeRole::Value);
                    self.step(r, item_start, true)?;
                    stack.push(Frame {
                        is_map,
                        rem: n,
                        key: true,
                    });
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
                    need(
                        !is_str || !self.opts.strict_utf8 || validate_utf8(bytes),
                        MsgPackError::InvalidUtf8(start as u64),
                    )?;
                    let (k, fl) = if is_str {
                        (
                            NodeKind::String,
                            if bytes.is_ascii() {
                                node_flags::PURE_ASCII
                            } else {
                                0
                            },
                        )
                    } else {
                        (NodeKind::Bytes, 0)
                    };
                    pos = start + len;
                    self.emit_slice(start, len, k, role, fl, item_start)?;
                }
                0xC0 | 0xC2 | 0xC3 => {
                    pos += 1;
                    let k = match b {
                        0xC0 => NodeKind::Null,
                        0xC2 => NodeKind::False,
                        _ => NodeKind::True,
                    };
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
                    let sp = FactSpan::source(ds as u64, len as u32);
                    self.facts
                        .push(self.node_count, FactKind::MsgPackExt { ext_type, data: sp });
                    if ext_type == -1 && self.opts.validate_timestamps {
                        let (sec, nsec) = decode_timestamp(payload)
                            .map_err(|_| MsgPackError::InvalidTimestamp(item_start as u64))?;
                        let (ticks, unit, tz) = timestamp_to_node_parts(sec, nsec);
                        self.emit_typed(
                            ticks as u64,
                            u32::from(tz) | (unit << 16),
                            NodeKind::Timestamp64,
                            role,
                            item_start,
                        )?;
                    } else {
                        self.emit_slice(ds, len, NodeKind::Bytes, role, 0, item_start)?;
                    }
                }
                0xCA | 0xCB => {
                    let (nb, bits) = if b == 0xCA {
                        (
                            4,
                            f64::from(f32::from_bits(read_be(self.src, pos + 1, 4)? as u32))
                                .to_bits(),
                        )
                    } else {
                        (8, read_be(self.src, pos + 1, 8)?)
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
                            if raw <= i64::MAX as u64 {
                                NodeKind::Int
                            } else {
                                NodeKind::Uint
                            },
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
