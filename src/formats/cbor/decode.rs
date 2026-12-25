//! Iterative RFC 8949 CBOR validator and `TreeTape` + `TreeFacts` decoder.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::kern::utf8::validate_utf8;
use crate::model::facts::{FactKind, FactSpan, TreeFacts};
use crate::model::{DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, node_flags};

use super::{
    CborDocument, CborError, CborOptions, epoch_to_timestamp64, f16_to_f64_bits,
    format_be_bignum_decimal, parse_rfc3339_timestamp64, strip_leading_zeros,
};

const MAX_TAG_EMBED_DEPTH: u8 = 16;

/// Validates a single RFC 8949 CBOR document with default [`CborOptions`].
pub fn validate(src: &[u8]) -> Result<(), CborError> {
    validate_with_options(src, CborOptions::default())
}

/// Validates a single RFC 8949 CBOR document with explicit [`CborOptions`].
pub fn validate_with_options(src: &[u8], opts: CborOptions) -> Result<(), CborError> {
    let _ = parse_with_options(src, opts)?;
    Ok(())
}

/// Parses a single RFC 8949 CBOR document into a [`CborDocument`] with default [`CborOptions`].
pub fn parse(src: &[u8]) -> Result<CborDocument<'_>, CborError> {
    parse_with_options(src, CborOptions::default())
}

/// Parses a single RFC 8949 CBOR document into a [`CborDocument`] with explicit [`CborOptions`].
pub fn parse_with_options(src: &[u8], opts: CborOptions) -> Result<CborDocument<'_>, CborError> {
    if src.is_empty() {
        return Err(CborError::Empty);
    }
    let mut dec = Decoder::new(src, opts);
    let end = dec.decode_one(0)?;
    if end != src.len() {
        return Err(CborError::TrailingBytes(end as u64));
    }
    dec.finish(end as u64)
}

/// Parses an RFC 8742 CBOR sequence (zero or more concatenated CBOR items) with default options.
pub fn parse_stream(src: &[u8]) -> Result<Vec<CborDocument<'_>>, CborError> {
    parse_stream_with_options(src, CborOptions::default())
}

/// Parses an RFC 8742 CBOR sequence (zero or more concatenated CBOR items) with explicit options.
pub fn parse_stream_with_options(
    src: &[u8],
    opts: CborOptions,
) -> Result<Vec<CborDocument<'_>>, CborError> {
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
fn read_head(src: &[u8], pos: usize) -> Result<(u8, u8, u64, usize), CborError> {
    let Some(&ib) = src.get(pos) else {
        return Err(CborError::UnexpectedEof(pos as u64));
    };
    let mt = ib >> 5;
    let ai = ib & 0x1F;
    let (arg, len) = match ai {
        0..=23 => (u64::from(ai), 1usize),
        24 => {
            let b = *src
                .get(pos + 1)
                .ok_or(CborError::UnexpectedEof(pos as u64))?;
            (u64::from(b), 2)
        }
        25 => {
            let s = src
                .get(pos + 1..pos + 3)
                .ok_or(CborError::UnexpectedEof(pos as u64))?;
            (u64::from(u16::from_be_bytes([s[0], s[1]])), 3)
        }
        26 => {
            let s = src
                .get(pos + 1..pos + 5)
                .ok_or(CborError::UnexpectedEof(pos as u64))?;
            (u64::from(u32::from_be_bytes([s[0], s[1], s[2], s[3]])), 5)
        }
        27 => {
            let s = src
                .get(pos + 1..pos + 9)
                .ok_or(CborError::UnexpectedEof(pos as u64))?;
            (
                u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
                9,
            )
        }
        31 => (0, 1),
        _ => return Err(CborError::InvalidHeader(pos as u64)),
    };
    Ok((mt, ai, arg, len))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameKind {
    DefArray {
        remaining: u64,
    },
    IndefArray,
    DefMap {
        remaining_slots: u64,
        expect_key: bool,
    },
    IndefMap {
        expect_key: bool,
    },
}

struct Decoder<'src> {
    src: &'src [u8],
    opts: CborOptions,
    sink: TapeSink<'src>,
    facts: TreeFacts,
    node_count: u32,
    allocated_bytes: usize,
    embed_depth: u8,
    scratch: Vec<u8>,
}

impl<'src> Decoder<'src> {
    fn new(src: &'src [u8], opts: CborOptions) -> Self {
        Self::with_embed_depth(src, opts, 0)
    }

    fn with_embed_depth(src: &'src [u8], opts: CborOptions, embed_depth: u8) -> Self {
        Self {
            src,
            opts,
            sink: TapeSink::new(src),
            facts: TreeFacts::new(),
            node_count: 0,
            allocated_bytes: 0,
            embed_depth,
            scratch: Vec::new(),
        }
    }

    fn finish(mut self, end: u64) -> Result<CborDocument<'src>, CborError> {
        let tape = self.sink.finish(end)?;
        self.facts.finalize();
        Ok(CborDocument {
            tape,
            facts: self.facts,
        })
    }

    #[inline]
    fn charge_bytes(&mut self, n: usize, pos: usize) -> Result<(), CborError> {
        let next = self
            .allocated_bytes
            .checked_add(n)
            .ok_or(CborError::LimitExceeded(pos as u64))?;
        if next > self.opts.max_bytes {
            return Err(CborError::LimitExceeded(pos as u64));
        }
        self.allocated_bytes = next;
        Ok(())
    }

    fn sink_err(&self, pos: usize) -> CborError {
        if let Some(kind) = self.sink.failure_kind() {
            CborError::Parse(crate::model::ParseError::new(pos, kind))
        } else {
            CborError::LimitExceeded(pos as u64)
        }
    }

    fn emit_tags(&mut self, node_idx: u32, tags: &[u64]) {
        for &t in tags {
            self.facts.push(node_idx, FactKind::CborTag(t));
        }
    }

    /// Reads either a definite-length or indefinite-length byte/text string (`mt` is 2 or 3).
    /// Returns `(end_pos, Option<(src_start, len)>)`; when `None`, concatenated bytes are in `self.scratch`.
    fn read_string_item(
        &mut self,
        pos: usize,
        mt: u8,
        ai: u8,
        arg: u64,
        hlen: usize,
    ) -> Result<(usize, Option<(usize, usize)>), CborError> {
        if ai != 31 {
            let rem = self.src.len().saturating_sub(pos + hlen);
            let len = usize::try_from(arg).map_err(|_| CborError::LimitExceeded(pos as u64))?;
            if len > rem {
                return Err(CborError::UnexpectedEof(pos as u64));
            }
            if len > self.opts.max_bytes {
                return Err(CborError::LimitExceeded(pos as u64));
            }
            let start = pos + hlen;
            let end = start + len;
            if mt == 3 && self.opts.strict_utf8 && !validate_utf8(&self.src[start..end]) {
                return Err(CborError::InvalidUtf8(start as u64));
            }
            return Ok((end, Some((start, len))));
        }
        self.scratch.clear();
        let mut cur = pos + 1;
        let mut empty_run = 0usize;
        loop {
            let Some(&b) = self.src.get(cur) else {
                return Err(CborError::UnexpectedEof(cur as u64));
            };
            if b == 0xFF {
                return Ok((cur + 1, None));
            }
            let (cmt, cai, carg, chlen) = read_head(self.src, cur)?;
            if cmt != mt || cai == 31 {
                return Err(CborError::InvalidIndefiniteChunk(cur as u64));
            }
            let rem = self.src.len().saturating_sub(cur + chlen);
            let clen = usize::try_from(carg).map_err(|_| CborError::LimitExceeded(cur as u64))?;
            if clen > rem {
                return Err(CborError::UnexpectedEof(cur as u64));
            }
            if clen == 0 {
                empty_run += 1;
                if empty_run > self.opts.max_empty_chunks {
                    return Err(CborError::ExcessiveEmptyChunks(cur as u64));
                }
            } else {
                empty_run = 0;
                self.charge_bytes(clen, cur)?;
                let cslice = &self.src[cur + chlen..cur + chlen + clen];
                if mt == 3 && self.opts.strict_utf8 && !validate_utf8(cslice) {
                    return Err(CborError::InvalidUtf8((cur + chlen) as u64));
                }
                self.scratch
                    .try_reserve(clen)
                    .map_err(|_| CborError::LimitExceeded(cur as u64))?;
                self.scratch.extend_from_slice(cslice);
            }
            cur += chlen + clen;
        }
    }

    fn decode_one(&mut self, start_pos: usize) -> Result<usize, CborError> {
        let mut regs = self.sink.init_regs();
        let mut stack: Vec<FrameKind> = Vec::with_capacity(16);
        let mut pending_tags: Vec<u64> = Vec::with_capacity(4);
        let mut pos = start_pos;
        let mut root_done = false;

        loop {
            // Close any completed definite containers first.
            while let Some(&top) = stack.last() {
                match top {
                    FrameKind::DefArray { remaining: 0 } => {
                        stack.pop();
                        let (r, act) = self.sink.on_close(regs, pos as u64, NodeKind::Array);
                        regs = r;
                        if act != SinkAction::Continue {
                            return Err(self.sink_err(pos));
                        }
                    }
                    FrameKind::DefMap {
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

            // Check for `0xFF` break closing an indefinite array or indefinite map (only in key phase).
            let Some(&lead) = self.src.get(pos) else {
                return Err(CborError::UnexpectedEof(pos as u64));
            };
            if lead == 0xFF {
                if !pending_tags.is_empty() {
                    return Err(CborError::UnexpectedBreak(pos as u64));
                }
                match stack.last() {
                    Some(FrameKind::IndefArray) => {
                        stack.pop();
                        pos += 1;
                        let (r, act) = self.sink.on_close(regs, pos as u64, NodeKind::Array);
                        regs = r;
                        if act != SinkAction::Continue {
                            return Err(self.sink_err(pos));
                        }
                        continue;
                    }
                    Some(FrameKind::IndefMap { expect_key: true }) => {
                        stack.pop();
                        pos += 1;
                        let (r, act) = self.sink.on_close(regs, pos as u64, NodeKind::Object);
                        regs = r;
                        if act != SinkAction::Continue {
                            return Err(self.sink_err(pos));
                        }
                        continue;
                    }
                    _ => return Err(CborError::UnexpectedBreak(pos as u64)),
                }
            }

            // Collect any Major Type 6 tag chain wrapping the next item.
            pending_tags.clear();
            let item_start = pos;
            loop {
                let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
                if mt != 6 {
                    break;
                }
                if ai == 31 {
                    return Err(CborError::InvalidHeader(pos as u64));
                }
                if pending_tags.len() >= self.opts.max_tag_chain {
                    return Err(CborError::TagChainExceeded(pos as u64));
                }
                pending_tags.push(arg);
                pos += hlen;
                if pos >= self.src.len() {
                    return Err(CborError::UnexpectedEof(pos as u64));
                }
            }

            // Determine role in enclosing container and advance its remaining counter.
            let role = match stack.last_mut() {
                None => {
                    root_done = true;
                    NodeRole::Value
                }
                Some(FrameKind::DefArray { remaining }) => {
                    *remaining -= 1;
                    NodeRole::Value
                }
                Some(FrameKind::IndefArray) => NodeRole::Value,
                Some(FrameKind::DefMap {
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
                Some(FrameKind::IndefMap { expect_key }) => {
                    let r = if *expect_key {
                        NodeRole::Key
                    } else {
                        NodeRole::Value
                    };
                    *expect_key = !*expect_key;
                    r
                }
            };

            // Innermost tag semantic handling (Tags 0, 1, 2, 3, 4, 24).
            let inner_tag = pending_tags.last().copied();
            if self.opts.validate_tags
                && let Some(tag) = inner_tag
            {
                match tag {
                    0 => {
                        let (next, r) = self.decode_tag0(pos, role, &pending_tags, regs)?;
                        regs = r;
                        pos = next;
                        pending_tags.clear();
                        continue;
                    }
                    1 => {
                        let (next, r) = self.decode_tag1(pos, role, &pending_tags, regs)?;
                        regs = r;
                        pos = next;
                        pending_tags.clear();
                        continue;
                    }
                    2 | 3 => {
                        let (next, r) =
                            self.decode_tag_bignum(pos, tag == 3, role, &pending_tags, regs)?;
                        regs = r;
                        pos = next;
                        pending_tags.clear();
                        continue;
                    }
                    4 => {
                        let (next, r) = self.decode_tag4(pos, role, &pending_tags, regs)?;
                        regs = r;
                        pos = next;
                        pending_tags.clear();
                        continue;
                    }
                    24 => {
                        let (next, r) =
                            self.decode_tag24(pos, role, &pending_tags, stack.len(), regs)?;
                        regs = r;
                        pos = next;
                        pending_tags.clear();
                        continue;
                    }
                    _ => {}
                }
            }

            let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
            let node_idx = self.node_count;

            match mt {
                0 => {
                    if ai == 31 {
                        return Err(CborError::InvalidHeader(pos as u64));
                    }
                    pos += hlen;
                    let kind = if arg <= i64::MAX as u64 {
                        NodeKind::Int
                    } else {
                        NodeKind::Uint
                    };
                    self.emit_tags(node_idx, &pending_tags);
                    let (r, act) = self.sink.on_typed_scalar(regs, arg, 0, kind, role, 0);
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
                1 => {
                    if ai == 31 {
                        return Err(CborError::InvalidHeader(pos as u64));
                    }
                    pos += hlen;
                    self.emit_tags(node_idx, &pending_tags);
                    if arg <= i64::MAX as u64 {
                        let val = (-1i64).wrapping_sub(arg as i64);
                        let (r, act) =
                            self.sink
                                .on_typed_scalar(regs, val as u64, 0, NodeKind::Int, role, 0);
                        regs = r;
                        if act != SinkAction::Continue {
                            return Err(self.sink_err(item_start));
                        }
                    } else {
                        // `-1 - arg` is below `i64::MIN` (`-18446744073709551616..=-9223372036854775809`).
                        let be = arg.to_be_bytes();
                        let stripped = strip_leading_zeros(&be);
                        if let Some(span) = self.facts.push_arena(stripped) {
                            self.facts.push(node_idx, FactKind::RawBigInt(span));
                        }
                        self.scratch.clear();
                        format_be_bignum_decimal(&be, true, &mut self.scratch);
                        let (r, act) = self.sink.on_scalar_bytes(
                            regs,
                            &self.scratch,
                            NodeKind::Number,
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
                2 | 3 => {
                    let (end, src_span) = self.read_string_item(pos, mt, ai, arg, hlen)?;
                    pos = end;
                    let kind = if mt == 2 {
                        NodeKind::Bytes
                    } else {
                        NodeKind::String
                    };
                    self.emit_tags(node_idx, &pending_tags);
                    let (r, act) = if let Some((s_off, s_len)) = src_span {
                        let flags = if mt == 3 && self.src[s_off..s_off + s_len].is_ascii() {
                            node_flags::PURE_ASCII
                        } else {
                            0
                        };
                        self.sink
                            .on_scalar(regs, s_off as u64, s_len as u32, kind, role, flags)
                    } else {
                        let flags = if mt == 3 && self.scratch.is_ascii() {
                            node_flags::PURE_ASCII
                        } else {
                            0
                        };
                        self.sink
                            .on_scalar_bytes(regs, &self.scratch, kind, role, flags)
                    };
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
                4 => {
                    if stack.len() >= self.opts.max_depth {
                        return Err(CborError::DepthExceeded(pos as u64));
                    }
                    let frame = if ai == 31 {
                        pos += 1;
                        FrameKind::IndefArray
                    } else {
                        let rem = (self.src.len() - (pos + hlen)) as u64;
                        if arg > rem {
                            return Err(CborError::UnexpectedEof(pos as u64));
                        }
                        pos += hlen;
                        FrameKind::DefArray { remaining: arg }
                    };
                    self.emit_tags(node_idx, &pending_tags);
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
                    stack.push(frame);
                }
                5 => {
                    if stack.len() >= self.opts.max_depth {
                        return Err(CborError::DepthExceeded(pos as u64));
                    }
                    let frame = if ai == 31 {
                        pos += 1;
                        FrameKind::IndefMap { expect_key: true }
                    } else {
                        let rem = (self.src.len() - (pos + hlen)) as u64;
                        let slots = arg
                            .checked_mul(2)
                            .ok_or(CborError::LimitExceeded(pos as u64))?;
                        if slots > rem {
                            return Err(CborError::UnexpectedEof(pos as u64));
                        }
                        pos += hlen;
                        FrameKind::DefMap {
                            remaining_slots: slots,
                            expect_key: true,
                        }
                    };
                    self.emit_tags(node_idx, &pending_tags);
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
                    stack.push(frame);
                }
                7 => {
                    let (kind, payload) = match ai {
                        20 => (NodeKind::False, 0u64),
                        21 => (NodeKind::True, 0u64),
                        22 | 23 => (NodeKind::Null, 0u64),
                        0..=19 => (NodeKind::Null, 0u64),
                        24 => {
                            if arg < 32 {
                                return Err(CborError::InvalidHeader(pos as u64));
                            }
                            (NodeKind::Null, 0u64)
                        }
                        25 => (NodeKind::Float, f16_to_f64_bits(arg as u16)),
                        26 => {
                            let f = f32::from_bits(arg as u32);
                            (NodeKind::Float, f64::from(f).to_bits())
                        }
                        27 => (NodeKind::Float, arg),
                        _ => return Err(CborError::InvalidHeader(pos as u64)),
                    };
                    pos += hlen;
                    self.emit_tags(node_idx, &pending_tags);
                    let (r, act) = self.sink.on_typed_scalar(regs, payload, 0, kind, role, 0);
                    regs = r;
                    if act != SinkAction::Continue {
                        return Err(self.sink_err(item_start));
                    }
                    self.node_count += 1;
                }
                _ => return Err(CborError::InvalidHeader(pos as u64)),
            }
            pending_tags.clear();
        }
    }

    fn decode_tag0(
        &mut self,
        pos: usize,
        role: NodeRole,
        tags: &[u64],
        regs: <TapeSink<'src> as DemandSink>::Regs,
    ) -> Result<(usize, <TapeSink<'src> as DemandSink>::Regs), CborError> {
        let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
        if mt != 3 {
            return Err(CborError::InvalidTagContent(
                pos as u64,
                "tag 0 requires UTF-8 text string",
            ));
        }
        let (end, src_span) = self.read_string_item(pos, mt, ai, arg, hlen)?;
        let bytes = match src_span {
            Some((s, l)) => &self.src[s..s + l],
            None => &self.scratch,
        };
        let (ticks, unit, tz_id) = parse_rfc3339_timestamp64(bytes).ok_or(
            CborError::InvalidTagContent(pos as u64, "invalid RFC 3339 date-time"),
        )?;
        let node_idx = self.node_count;
        self.emit_tags(node_idx, tags);
        let meta = u32::from(tz_id) | (unit << 16);
        let (r, act) =
            self.sink
                .on_typed_scalar(regs, ticks as u64, meta, NodeKind::Timestamp64, role, 0);
        if act != SinkAction::Continue {
            return Err(self.sink_err(pos));
        }
        self.node_count += 1;
        Ok((end, r))
    }

    fn decode_tag1(
        &mut self,
        pos: usize,
        role: NodeRole,
        tags: &[u64],
        regs: <TapeSink<'src> as DemandSink>::Regs,
    ) -> Result<(usize, <TapeSink<'src> as DemandSink>::Regs), CborError> {
        let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
        let (sec, nsec): (i128, u32) = match (mt, ai) {
            (0, 0..=27) => (i128::from(arg), 0),
            (1, 0..=27) => (-1i128 - i128::from(arg), 0),
            (7, 25..=27) => {
                let f = match ai {
                    25 => f64::from_bits(f16_to_f64_bits(arg as u16)),
                    26 => f64::from(f32::from_bits(arg as u32)),
                    _ => f64::from_bits(arg),
                };
                if !f.is_finite() || !(-9.22e18..=9.22e18).contains(&f) {
                    return Err(CborError::InvalidTagContent(
                        pos as u64,
                        "tag 1 rejects NaN/Infinity/out-of-range float",
                    ));
                }
                // Decompose floor seconds + non-negative subsecond nanoseconds without `std`.
                let mut whole = f as i128;
                let mut frac = f - (whole as f64);
                if frac < 0.0 {
                    whole -= 1;
                    frac += 1.0;
                }
                let mut ns = ((frac * 1_000_000_000.0) + 0.5) as i64;
                if ns >= 1_000_000_000 {
                    whole += 1;
                    ns -= 1_000_000_000;
                } else if ns < 0 {
                    ns = 0;
                }
                (whole, ns as u32)
            }
            _ => {
                return Err(CborError::InvalidTagContent(
                    pos as u64,
                    "tag 1 requires integer or finite float",
                ));
            }
        };
        let (ticks, unit, tz_id) = epoch_to_timestamp64(sec, nsec).ok_or(
            CborError::InvalidTagContent(pos as u64, "tag 1 epoch overflow"),
        )?;
        let node_idx = self.node_count;
        self.emit_tags(node_idx, tags);
        let meta = u32::from(tz_id) | (unit << 16);
        let (r, act) =
            self.sink
                .on_typed_scalar(regs, ticks as u64, meta, NodeKind::Timestamp64, role, 0);
        if act != SinkAction::Continue {
            return Err(self.sink_err(pos));
        }
        self.node_count += 1;
        Ok((pos + hlen, r))
    }

    fn decode_tag_bignum(
        &mut self,
        pos: usize,
        neg: bool,
        role: NodeRole,
        tags: &[u64],
        regs: <TapeSink<'src> as DemandSink>::Regs,
    ) -> Result<(usize, <TapeSink<'src> as DemandSink>::Regs), CborError> {
        let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
        if mt != 2 {
            return Err(CborError::InvalidTagContent(
                pos as u64,
                "tag 2/3 requires byte string",
            ));
        }
        let (end, src_span) = self.read_string_item(pos, mt, ai, arg, hlen)?;
        let node_idx = self.node_count;
        self.emit_tags(node_idx, tags);

        let mut dec_buf = Vec::new();
        let fact_span = match src_span {
            Some((s, l)) => {
                let raw = &self.src[s..s + l];
                let stripped = strip_leading_zeros(raw);
                if stripped.len() > 4096 {
                    return Err(CborError::LimitExceeded(pos as u64));
                }
                let lead_zeros = raw.len() - stripped.len();
                format_be_bignum_decimal(stripped, neg, &mut dec_buf);
                FactSpan::source((s + lead_zeros) as u64, stripped.len() as u32)
            }
            None => {
                let stripped = strip_leading_zeros(&self.scratch);
                if stripped.len() > 4096 {
                    return Err(CborError::LimitExceeded(pos as u64));
                }
                format_be_bignum_decimal(stripped, neg, &mut dec_buf);
                self.facts
                    .push_arena(stripped)
                    .ok_or(CborError::LimitExceeded(pos as u64))?
            }
        };
        self.facts.push(node_idx, FactKind::RawBigInt(fact_span));
        let (r, act) = self
            .sink
            .on_scalar_bytes(regs, &dec_buf, NodeKind::Number, role, 0);
        if act != SinkAction::Continue {
            return Err(self.sink_err(pos));
        }
        self.node_count += 1;
        Ok((end, r))
    }

    fn decode_tag4(
        &mut self,
        pos: usize,
        role: NodeRole,
        tags: &[u64],
        regs: <TapeSink<'src> as DemandSink>::Regs,
    ) -> Result<(usize, <TapeSink<'src> as DemandSink>::Regs), CborError> {
        let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
        if mt != 4 || (ai != 31 && arg != 2) {
            return Err(CborError::InvalidTagContent(
                pos as u64,
                "tag 4 requires 2-element array [exponent, mantissa]",
            ));
        }
        let indef = ai == 31;
        let mut cur = pos + hlen;

        // Element 0: exponent must be Major Type 0 or 1 (RFC 8949 §3.4.4).
        let (emt, eai, earg, ehlen) = read_head(self.src, cur)?;
        if emt > 1 || eai == 31 {
            return Err(CborError::InvalidTagContent(
                cur as u64,
                "tag 4 exponent must be integer",
            ));
        }
        let exp_i128 = if emt == 0 {
            i128::from(earg)
        } else {
            -1i128 - i128::from(earg)
        };
        cur += ehlen;

        // Element 1: mantissa must be Major Type 0, 1, or Tag 2/3 bignum.
        let (mmt, mai, marg, mhlen) = read_head(self.src, cur)?;
        let (mant_i64, mant_dec): (Option<i64>, Vec<u8>) = match mmt {
            0 if mai != 31 => {
                cur += mhlen;
                let mut s = Vec::new();
                crate::model::write::write_u64_bytes(marg, &mut s);
                (i64::try_from(marg).ok(), s)
            }
            1 if mai != 31 => {
                cur += mhlen;
                if marg <= i64::MAX as u64 {
                    let v = (-1i64).wrapping_sub(marg as i64);
                    let mut s = Vec::new();
                    crate::model::write::write_i64_bytes(v, &mut s);
                    (Some(v), s)
                } else {
                    let mut s = Vec::new();
                    format_be_bignum_decimal(&marg.to_be_bytes(), true, &mut s);
                    (None, s)
                }
            }
            6 if mai != 31 && (marg == 2 || marg == 3) => {
                let neg = marg == 3;
                cur += mhlen;
                let (bmt, bai, barg, bhlen) = read_head(self.src, cur)?;
                if bmt != 2 {
                    return Err(CborError::InvalidTagContent(
                        cur as u64,
                        "tag 4 bignum mantissa requires byte string",
                    ));
                }
                let (bend, bspan) = self.read_string_item(cur, bmt, bai, barg, bhlen)?;
                cur = bend;
                let mag = match bspan {
                    Some((s, l)) => strip_leading_zeros(&self.src[s..s + l]),
                    None => strip_leading_zeros(&self.scratch),
                };
                if mag.len() > 4096 {
                    return Err(CborError::LimitExceeded(cur as u64));
                }
                let mut s = Vec::new();
                format_be_bignum_decimal(mag, neg, &mut s);
                let fits = core::str::from_utf8(&s)
                    .ok()
                    .and_then(|t| t.parse::<i64>().ok());
                (fits, s)
            }
            _ => {
                return Err(CborError::InvalidTagContent(
                    cur as u64,
                    "tag 4 mantissa must be integer or bignum",
                ));
            }
        };
        if indef {
            if self.src.get(cur) != Some(&0xFF) {
                return Err(CborError::InvalidTagContent(
                    cur as u64,
                    "tag 4 indefinite array must have exactly 2 items",
                ));
            }
            cur += 1;
        }
        let raw_span = FactSpan::source(pos as u64, (cur - pos) as u32);
        let node_idx = self.node_count;
        self.emit_tags(node_idx, tags);
        self.facts.push(node_idx, FactKind::RawDecimal(raw_span));

        let scale_i8: Option<i8> = (-exp_i128).try_into().ok();
        let (r, act) = if let (Some(m), Some(scale)) = (mant_i64, scale_i8) {
            let meta = 18u32 | (u32::from(scale as u8) << 8);
            self.sink
                .on_typed_scalar(regs, m as u64, meta, NodeKind::Decimal64, role, 0)
        } else {
            // Emit exact decimal scientific text in tape arena (`<mant>e<exp>`).
            let mut text = mant_dec;
            if exp_i128 != 0 {
                text.push(b'e');
                crate::model::write::write_i128_bytes(exp_i128, &mut text);
            }
            self.sink.on_scalar_bytes(
                regs,
                &text,
                NodeKind::Number,
                role,
                node_flags::HAS_FRAC_OR_EXP,
            )
        };
        if act != SinkAction::Continue {
            return Err(self.sink_err(pos));
        }
        self.node_count += 1;
        Ok((cur, r))
    }

    fn decode_tag24(
        &mut self,
        pos: usize,
        role: NodeRole,
        tags: &[u64],
        cur_depth: usize,
        regs: <TapeSink<'src> as DemandSink>::Regs,
    ) -> Result<(usize, <TapeSink<'src> as DemandSink>::Regs), CborError> {
        let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
        if mt != 2 {
            return Err(CborError::InvalidTagContent(
                pos as u64,
                "tag 24 requires byte string",
            ));
        }
        let (end, src_span) = self.read_string_item(pos, mt, ai, arg, hlen)?;
        if self.embed_depth >= MAX_TAG_EMBED_DEPTH || self.opts.max_depth <= cur_depth + 1 {
            return Err(CborError::DepthExceeded(pos as u64));
        }
        // Validate embedded CBOR payload is a single well-formed CBOR item.
        let mut sub_opts = self.opts;
        sub_opts.max_depth = self.opts.max_depth - (cur_depth + 1);
        let sub_slice = match src_span {
            Some((s, l)) => &self.src[s..s + l],
            None => &self.scratch,
        };
        if sub_slice.is_empty() {
            return Err(CborError::InvalidTagContent(
                pos as u64,
                "invalid embedded CBOR",
            ));
        }
        let mut sub_dec = Decoder::with_embed_depth(sub_slice, sub_opts, self.embed_depth + 1);
        let sub_end = sub_dec
            .decode_one(0)
            .map_err(|_| CborError::InvalidTagContent(pos as u64, "invalid embedded CBOR"))?;
        if sub_end != sub_slice.len() {
            return Err(CborError::InvalidTagContent(
                pos as u64,
                "invalid embedded CBOR",
            ));
        }
        let node_idx = self.node_count;
        self.emit_tags(node_idx, tags);
        let (r, act) = match src_span {
            Some((s, l)) => self
                .sink
                .on_scalar(regs, s as u64, l as u32, NodeKind::Bytes, role, 0),
            None => self
                .sink
                .on_scalar_bytes(regs, &self.scratch, NodeKind::Bytes, role, 0),
        };
        if act != SinkAction::Continue {
            return Err(self.sink_err(pos));
        }
        self.node_count += 1;
        Ok((end, r))
    }
}
