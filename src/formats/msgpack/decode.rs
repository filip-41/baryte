//! Iterative MessagePack validator and `TreeTape` + `TreeFacts` decoder.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::kern::utf8::validate_utf8;
use crate::model::facts::{FactKind, FactSpan, TreeFacts};
use crate::model::{DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, node_flags};

use super::{
    MsgPackDocument, MsgPackError, MsgPackOptions, decode_timestamp, timestamp_to_node_parts,
};

/// Validates a single MessagePack document with default [`MsgPackOptions`].
pub fn validate(src: &[u8]) -> Result<(), MsgPackError> {
    validate_with_options(src, MsgPackOptions::default())
}

/// Validates a single MessagePack document with explicit [`MsgPackOptions`].
pub fn validate_with_options(src: &[u8], opts: MsgPackOptions) -> Result<(), MsgPackError> {
    let _ = parse_with_options(src, opts)?;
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
    if src.is_empty() {
        return Err(MsgPackError::Empty);
    }
    let mut dec = Decoder::new(src, opts);
    let end = dec.decode_one(0)?;
    if end != src.len() {
        return Err(MsgPackError::TrailingBytes(end as u64));
    }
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
    let mut docs = Vec::new();
    let mut pos = 0usize;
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
fn read_u16_be(src: &[u8], pos: usize) -> Result<u16, MsgPackError> {
    let b = take_bytes(src, pos, 2)?;
    Ok(u16::from_be_bytes([b[0], b[1]]))
}

#[inline]
fn read_u32_be(src: &[u8], pos: usize) -> Result<u32, MsgPackError> {
    let b = take_bytes(src, pos, 4)?;
    Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn read_u64_be(src: &[u8], pos: usize) -> Result<u64, MsgPackError> {
    let b = take_bytes(src, pos, 8)?;
    Ok(u64::from_be_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

#[derive(Clone, Copy)]
enum Frame {
    Array {
        remaining: u64,
    },
    Map {
        remaining_slots: u64,
        expect_key: bool,
    },
}

struct Decoder<'src> {
    src: &'src [u8],
    opts: MsgPackOptions,
    sink: TapeSink<'src>,
    facts: TreeFacts,
    node_count: u32,
}

impl<'src> Decoder<'src> {
    fn new(src: &'src [u8], opts: MsgPackOptions) -> Self {
        Self {
            src,
            opts,
            sink: TapeSink::new(src),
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

    fn sink_err(&self, pos: usize) -> MsgPackError {
        if let Some(kind) = self.sink.failure_kind() {
            MsgPackError::Parse(crate::model::ParseError::new(pos, kind))
        } else {
            MsgPackError::LimitExceeded(pos as u64)
        }
    }

    fn decode_one(&mut self, start_pos: usize) -> Result<usize, MsgPackError> {
        let mut regs = self.sink.init_regs();
        let mut stack: Vec<Frame> = Vec::with_capacity(16);
        let mut pos = start_pos;
        let mut root_done = false;

        loop {
            while let Some(&top) = stack.last() {
                match top {
                    Frame::Array { remaining: 0 } => {
                        stack.pop();
                        let (r, act) = self.sink.on_close(regs, pos as u64, NodeKind::Array);
                        regs = r;
                        if act != SinkAction::Continue {
                            return Err(self.sink_err(pos));
                        }
                    }
                    Frame::Map {
                        remaining_slots: 0, ..
                    } => {
                        stack.pop();
                        let (r, act) = self.sink.on_close(regs, pos as u64, NodeKind::Object);
                        regs = r;
                        if act != SinkAction::Continue {
                            return Err(self.sink_err(pos));
                        }
                    }
                    _ => break,
                }
            }
            if stack.is_empty() && root_done {
                self.sink.finish_regs(regs);
                return Ok(pos);
            }

            let Some(&b) = self.src.get(pos) else {
                return Err(MsgPackError::UnexpectedEof(pos as u64));
            };
            let item_start = pos;

            let role = match stack.last_mut() {
                None => {
                    root_done = true;
                    NodeRole::Value
                }
                Some(Frame::Array { remaining }) => {
                    *remaining -= 1;
                    NodeRole::Value
                }
                Some(Frame::Map {
                    remaining_slots,
                    expect_key,
                }) => {
                    *remaining_slots -= 1;
                    let r = if *expect_key {
                        NodeRole::Key
                    } else {
                        NodeRole::Value
                    };
                    *expect_key = !*expect_key;
                    r
                }
            };

            let node_idx = self.node_count;

            match b {
                // pos fixint (0x00..=0x7F) & neg fixint (0xE0..=0xFF)
                0x00..=0x7F | 0xE0..=0xFF => {
                    let val = i64::from(b as i8);
                    pos += 1;
                    let (r, act) =
                        self.sink
                            .on_typed_scalar(regs, val as u64, 0, NodeKind::Int, role, 0);
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
                // fixmap (0x80..=0x8F) | map16 (0xDE) | map32 (0xDF)
                0x80..=0x8F | 0xDE | 0xDF => {
                    if stack.len() >= self.opts.max_depth {
                        return Err(MsgPackError::DepthExceeded(pos as u64));
                    }
                    let (pairs, hlen) = match b {
                        0x80..=0x8F => (u64::from(b & 0x0F), 1usize),
                        0xDE => (u64::from(read_u16_be(self.src, pos + 1)?), 3),
                        _ => (u64::from(read_u32_be(self.src, pos + 1)?), 5),
                    };
                    pos += hlen;
                    let slots = pairs
                        .checked_mul(2)
                        .ok_or(MsgPackError::LimitExceeded(item_start as u64))?;
                    let rem = (self.src.len() - pos) as u64;
                    if slots > rem {
                        return Err(MsgPackError::UnexpectedEof(item_start as u64));
                    }
                    let (r, act) = self.sink.on_open(
                        regs,
                        item_start as u64,
                        NodeKind::Object,
                        NodeRole::Value,
                    );
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                    stack.push(Frame::Map {
                        remaining_slots: slots,
                        expect_key: true,
                    });
                }
                // fixarray (0x90..=0x9F) | array16 (0xDC) | array32 (0xDD)
                0x90..=0x9F | 0xDC | 0xDD => {
                    if stack.len() >= self.opts.max_depth {
                        return Err(MsgPackError::DepthExceeded(pos as u64));
                    }
                    let (len, hlen) = match b {
                        0x90..=0x9F => (u64::from(b & 0x0F), 1usize),
                        0xDC => (u64::from(read_u16_be(self.src, pos + 1)?), 3),
                        _ => (u64::from(read_u32_be(self.src, pos + 1)?), 5),
                    };
                    pos += hlen;
                    let rem = (self.src.len() - pos) as u64;
                    if len > rem {
                        return Err(MsgPackError::UnexpectedEof(item_start as u64));
                    }
                    let (r, act) = self.sink.on_open(
                        regs,
                        item_start as u64,
                        NodeKind::Array,
                        NodeRole::Value,
                    );
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                    stack.push(Frame::Array { remaining: len });
                }
                // fixstr (0xA0..=0xBF) | str8 (0xD9) | str16 (0xDA) | str32 (0xDB)
                0xA0..=0xBF | 0xD9..=0xDB => {
                    let (len, hlen) = match b {
                        0xA0..=0xBF => (usize::from(b & 0x1F), 1usize),
                        0xD9 => (usize::from(take_bytes(self.src, pos + 1, 1)?[0]), 2),
                        0xDA => (usize::from(read_u16_be(self.src, pos + 1)?), 3),
                        _ => (read_u32_be(self.src, pos + 1)? as usize, 5),
                    };
                    if len > self.opts.max_bytes {
                        return Err(MsgPackError::LimitExceeded(item_start as u64));
                    }
                    let start = pos + hlen;
                    let bytes = take_bytes(self.src, start, len)?;
                    if self.opts.strict_utf8 && !validate_utf8(bytes) {
                        return Err(MsgPackError::InvalidUtf8(start as u64));
                    }
                    let flags = if bytes.is_ascii() {
                        node_flags::PURE_ASCII
                    } else {
                        0
                    };
                    pos = start + len;
                    let (r, act) = self.sink.on_scalar(
                        regs,
                        start as u64,
                        len as u32,
                        NodeKind::String,
                        role,
                        flags,
                    );
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
                // nil / false / true
                0xC0 | 0xC2 | 0xC3 => {
                    let kind = match b {
                        0xC0 => NodeKind::Null,
                        0xC2 => NodeKind::False,
                        _ => NodeKind::True,
                    };
                    pos += 1;
                    let (r, act) = self.sink.on_typed_scalar(regs, 0, 0, kind, role, 0);
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
                // permanently reserved unused byte
                0xC1 => return Err(MsgPackError::ReservedByte(pos as u64)),
                // bin8 / bin16 / bin32
                0xC4..=0xC6 => {
                    let (len, hlen) = match b {
                        0xC4 => (usize::from(take_bytes(self.src, pos + 1, 1)?[0]), 2usize),
                        0xC5 => (usize::from(read_u16_be(self.src, pos + 1)?), 3),
                        _ => (read_u32_be(self.src, pos + 1)? as usize, 5),
                    };
                    if len > self.opts.max_bytes {
                        return Err(MsgPackError::LimitExceeded(item_start as u64));
                    }
                    let start = pos + hlen;
                    let _ = take_bytes(self.src, start, len)?;
                    pos = start + len;
                    let (r, act) = self.sink.on_scalar(
                        regs,
                        start as u64,
                        len as u32,
                        NodeKind::Bytes,
                        role,
                        0,
                    );
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
                // ext8 / ext16 / ext32 / fixext1..16
                0xC7..=0xC9 | 0xD4..=0xD8 => {
                    let (len, ty_off) = match b {
                        0xC7 => (usize::from(take_bytes(self.src, pos + 1, 1)?[0]), pos + 2),
                        0xC8 => (usize::from(read_u16_be(self.src, pos + 1)?), pos + 3),
                        0xC9 => (read_u32_be(self.src, pos + 1)? as usize, pos + 5),
                        0xD4 => (1usize, pos + 1),
                        0xD5 => (2usize, pos + 1),
                        0xD6 => (4usize, pos + 1),
                        0xD7 => (8usize, pos + 1),
                        _ => (16usize, pos + 1),
                    };
                    if len > self.opts.max_bytes {
                        return Err(MsgPackError::LimitExceeded(item_start as u64));
                    }
                    let ext_type = take_bytes(self.src, ty_off, 1)?[0] as i8;
                    let data_start = ty_off + 1;
                    let payload = take_bytes(self.src, data_start, len)?;
                    pos = data_start + len;
                    let span = FactSpan::source(data_start as u64, len as u32);
                    self.facts.push(
                        node_idx,
                        FactKind::MsgPackExt {
                            ext_type,
                            data: span,
                        },
                    );

                    if ext_type == -1 && self.opts.validate_timestamps {
                        let (sec, nsec) = decode_timestamp(payload)
                            .map_err(|_| MsgPackError::InvalidTimestamp(item_start as u64))?;
                        let (ticks, unit, tz_id) = timestamp_to_node_parts(sec, nsec);
                        let meta = u32::from(tz_id) | (unit << 16);
                        let (r, act) = self.sink.on_typed_scalar(
                            regs,
                            ticks as u64,
                            meta,
                            NodeKind::Timestamp64,
                            role,
                            0,
                        );
                        regs = r;
                        if act != SinkAction::Continue {
                            return Err(self.sink_err(item_start));
                        }
                    } else {
                        let (r, act) = self.sink.on_scalar(
                            regs,
                            data_start as u64,
                            len as u32,
                            NodeKind::Bytes,
                            role,
                            0,
                        );
                        regs = r;
                        if act != SinkAction::Continue {
                            return Err(self.sink_err(item_start));
                        }
                    }
                    self.node_count += 1;
                }
                // float32 / float64
                0xCA | 0xCB => {
                    let bits = if b == 0xCA {
                        let f = f32::from_bits(read_u32_be(self.src, pos + 1)?);
                        pos += 5;
                        f64::from(f).to_bits()
                    } else {
                        let d = read_u64_be(self.src, pos + 1)?;
                        pos += 9;
                        d
                    };
                    let (r, act) =
                        self.sink
                            .on_typed_scalar(regs, bits, 0, NodeKind::Float, role, 0);
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
                // uint8 / uint16 / uint32 / uint64
                0xCC..=0xCF => {
                    let (v, hlen) = match b {
                        0xCC => (u64::from(take_bytes(self.src, pos + 1, 1)?[0]), 2usize),
                        0xCD => (u64::from(read_u16_be(self.src, pos + 1)?), 3),
                        0xCE => (u64::from(read_u32_be(self.src, pos + 1)?), 5),
                        _ => (read_u64_be(self.src, pos + 1)?, 9),
                    };
                    pos += hlen;
                    let kind = if v <= i64::MAX as u64 {
                        NodeKind::Int
                    } else {
                        NodeKind::Uint
                    };
                    let (r, act) = self.sink.on_typed_scalar(regs, v, 0, kind, role, 0);
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
                // int8 / int16 / int32 / int64
                0xD0..=0xD3 => {
                    let (v, hlen) = match b {
                        0xD0 => (
                            i64::from(take_bytes(self.src, pos + 1, 1)?[0] as i8),
                            2usize,
                        ),
                        0xD1 => (i64::from(read_u16_be(self.src, pos + 1)? as i16), 3),
                        0xD2 => (i64::from(read_u32_be(self.src, pos + 1)? as i32), 5),
                        _ => (read_u64_be(self.src, pos + 1)? as i64, 9),
                    };
                    pos += hlen;
                    let (r, act) =
                        self.sink
                            .on_typed_scalar(regs, v as u64, 0, NodeKind::Int, role, 0);
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
            }
        }
    }
}
