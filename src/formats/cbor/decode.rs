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

#[inline]
fn need(ok: bool, e: CborError) -> Result<(), CborError> {
    if ok { Ok(()) } else { Err(e) }
}
#[inline]
fn bad_tag(pos: usize, m: &'static str) -> CborError {
    CborError::InvalidTagContent(pos as u64, m)
}

/// Validates a single RFC 8949 CBOR document with default [`CborOptions`].
pub fn validate(src: &[u8]) -> Result<(), CborError> {
    parse_with_options(src, CborOptions::default()).map(|_| ())
}

/// Validates a single RFC 8949 CBOR document with explicit [`CborOptions`].
pub fn validate_with_options(src: &[u8], opts: CborOptions) -> Result<(), CborError> {
    parse_with_options(src, opts).map(|_| ())
}

/// Parses a single RFC 8949 CBOR document into a [`CborDocument`] with default [`CborOptions`].
pub fn parse(src: &[u8]) -> Result<CborDocument<'_>, CborError> {
    parse_with_options(src, CborOptions::default())
}

/// Parses a single RFC 8949 CBOR document into a [`CborDocument`] with explicit [`CborOptions`].
pub fn parse_with_options(src: &[u8], opts: CborOptions) -> Result<CborDocument<'_>, CborError> {
    need(!src.is_empty(), CborError::Empty)?;
    let mut dec = Decoder::new(src, opts, 0);
    let end = dec.decode_one(0)?;
    need(end == src.len(), CborError::TrailingBytes(end as u64))?;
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
    let (mut docs, mut pos) = (Vec::new(), 0usize);
    while pos < src.len() {
        let mut dec = Decoder::new(src, opts, 0);
        let next = dec.decode_one(pos)?;
        docs.push(dec.finish(next as u64)?);
        pos = next;
    }
    Ok(docs)
}

#[inline]
pub(crate) fn read_head(src: &[u8], pos: usize) -> Result<(u8, u8, u64, usize), CborError> {
    let &ib = src.get(pos).ok_or(CborError::UnexpectedEof(pos as u64))?;
    let (mt, ai) = (ib >> 5, ib & 0x1F);
    let (arg, len) = match ai {
        0..=23 => (u64::from(ai), 1),
        24..=27 => {
            let nb = 1usize << (ai - 24);
            let s = src
                .get(pos + 1..pos + 1 + nb)
                .ok_or(CborError::UnexpectedEof(pos as u64))?;
            (s.iter().fold(0u64, |a, &b| (a << 8) | u64::from(b)), 1 + nb)
        }
        31 => (0, 1),
        _ => return Err(CborError::InvalidHeader(pos as u64)),
    };
    Ok((mt, ai, arg, len))
}

#[derive(Clone, Copy)]
struct Frame {
    is_map: bool,
    rem: Option<u64>,
    key: bool,
}

struct Decoder<'src> {
    src: &'src [u8],
    opts: CborOptions,
    sink: TapeSink<'src>,
    regs: <TapeSink<'src> as DemandSink>::Regs,
    facts: TreeFacts,
    tags: Vec<u64>,
    node_count: u32,
    allocated_bytes: usize,
    embed_depth: u8,
    scratch: Vec<u8>,
}

impl<'src> Decoder<'src> {
    fn new(src: &'src [u8], opts: CborOptions, embed_depth: u8) -> Self {
        let mut sink = TapeSink::new(src);
        let regs = sink.init_regs();
        Self {
            src,
            opts,
            sink,
            regs,
            facts: TreeFacts::new(),
            tags: Vec::with_capacity(4),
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

    fn step(
        &mut self,
        res: (<TapeSink<'src> as DemandSink>::Regs, SinkAction),
        pos: usize,
        inc: bool,
    ) -> Result<(), CborError> {
        self.regs = res.0;
        if res.1 != SinkAction::Continue {
            return Err(self
                .sink
                .failure_kind()
                .map_or(CborError::LimitExceeded(pos as u64), |k| {
                    CborError::Parse(crate::model::ParseError::new(pos, k))
                }));
        }
        if inc {
            for &t in &self.tags {
                self.facts.push(self.node_count, FactKind::CborTag(t));
            }
            self.node_count += 1;
        }
        Ok(())
    }

    fn emit_typed(
        &mut self,
        lo: u64,
        meta: u32,
        kind: NodeKind,
        role: NodeRole,
        pos: usize,
    ) -> Result<(), CborError> {
        let r = self
            .sink
            .on_typed_scalar(self.regs, lo, meta, kind, role, 0);
        self.step(r, pos, true)
    }

    fn emit_span(
        &mut self,
        sp: Option<(usize, usize)>,
        kind: NodeKind,
        role: NodeRole,
        ascii: bool,
        pos: usize,
    ) -> Result<(), CborError> {
        let r = match sp {
            Some((o, l)) => {
                let f = if ascii && self.src[o..o + l].is_ascii() {
                    node_flags::PURE_ASCII
                } else {
                    0
                };
                self.sink
                    .on_scalar(self.regs, o as u64, l as u32, kind, role, f)
            }
            None => {
                let f = if ascii && self.scratch.is_ascii() {
                    node_flags::PURE_ASCII
                } else {
                    0
                };
                self.sink
                    .on_scalar_bytes(self.regs, &self.scratch, kind, role, f)
            }
        };
        self.step(r, pos, true)
    }

    fn close(&mut self, is_map: bool, pos: usize) -> Result<(), CborError> {
        let k = if is_map {
            NodeKind::Object
        } else {
            NodeKind::Array
        };
        let r = self.sink.on_close(self.regs, pos as u64, k);
        self.step(r, pos, false)
    }

    fn read_str(
        &mut self,
        pos: usize,
        mt: u8,
        ai: u8,
        arg: u64,
        hlen: usize,
    ) -> Result<(usize, Option<(usize, usize)>), CborError> {
        let mut cur = pos + usize::from(ai == 31);
        let mut empty_run = 0usize;
        if ai == 31 {
            self.scratch.clear();
        }
        loop {
            if ai == 31
                && *self
                    .src
                    .get(cur)
                    .ok_or(CborError::UnexpectedEof(cur as u64))?
                    == 0xFF
            {
                return Ok((cur + 1, None));
            }
            let (cmt, cai, carg, chlen) = if ai == 31 {
                read_head(self.src, cur)?
            } else {
                (mt, ai, arg, hlen)
            };
            need(
                cmt == mt && cai != 31,
                CborError::InvalidIndefiniteChunk(cur as u64),
            )?;
            let clen = usize::try_from(carg).map_err(|_| CborError::LimitExceeded(cur as u64))?;
            let cs = cur + chlen;
            need(
                clen <= self.src.len() - cs,
                CborError::UnexpectedEof(cur as u64),
            )?;
            let sl = &self.src[cs..cs + clen];
            need(
                mt != 3 || !self.opts.strict_utf8 || validate_utf8(sl),
                CborError::InvalidUtf8(cs as u64),
            )?;
            if ai != 31 {
                need(
                    clen <= self.opts.max_bytes,
                    CborError::LimitExceeded(cur as u64),
                )?;
                return Ok((cs + clen, Some((cs, clen))));
            }
            if clen == 0 {
                empty_run += 1;
                need(
                    empty_run <= self.opts.max_empty_chunks,
                    CborError::ExcessiveEmptyChunks(cur as u64),
                )?;
            } else {
                empty_run = 0;
                self.allocated_bytes = self
                    .allocated_bytes
                    .checked_add(clen)
                    .filter(|&n| n <= self.opts.max_bytes)
                    .ok_or(CborError::LimitExceeded(cur as u64))?;
                self.scratch
                    .try_reserve(clen)
                    .map_err(|_| CborError::LimitExceeded(cur as u64))?;
                self.scratch.extend_from_slice(sl);
            }
            cur = cs + clen;
        }
    }

    fn decode_one(&mut self, start_pos: usize) -> Result<usize, CborError> {
        let (mut stack, mut pos, mut root_done) =
            (Vec::<Frame>::with_capacity(16), start_pos, false);
        loop {
            while let Some(&top) = stack.last()
                && top.rem == Some(0)
            {
                stack.pop();
                self.close(top.is_map, pos)?;
            }
            if stack.is_empty() && root_done {
                self.sink.finish_regs(self.regs);
                return Ok(pos);
            }
            let &lead = self
                .src
                .get(pos)
                .ok_or(CborError::UnexpectedEof(pos as u64))?;
            if lead == 0xFF {
                let top = stack
                    .last()
                    .filter(|f| f.rem.is_none() && (!f.is_map || f.key))
                    .copied()
                    .ok_or(CborError::UnexpectedBreak(pos as u64))?;
                stack.pop();
                pos += 1;
                self.close(top.is_map, pos)?;
                continue;
            }
            self.tags.clear();
            let item_start = pos;
            loop {
                let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
                if mt != 6 {
                    break;
                }
                need(ai != 31, CborError::InvalidHeader(pos as u64))?;
                need(
                    self.tags.len() < self.opts.max_tag_chain,
                    CborError::TagChainExceeded(pos as u64),
                )?;
                self.tags.push(arg);
                pos += hlen;
                need(pos < self.src.len(), CborError::UnexpectedEof(pos as u64))?;
            }
            if self.opts.validate_tags && self.tags.len() > 1 {
                let nested = self.tags[..self.tags.len() - 1]
                    .iter()
                    .any(|t| matches!(t, 0 | 1 | 2 | 3 | 4 | 24));
                need(!nested, bad_tag(item_start, "semantic tag cannot wrap tag"))?;
            }
            let role = match stack.last_mut() {
                None => {
                    root_done = true;
                    NodeRole::Value
                }
                Some(f) => {
                    if let Some(r) = &mut f.rem {
                        *r -= 1;
                    }
                    let r = if f.is_map && f.key {
                        NodeRole::Key
                    } else {
                        NodeRole::Value
                    };
                    f.key ^= f.is_map;
                    r
                }
            };
            if self.opts.validate_tags
                && let Some(tag) = self.tags.last().copied()
                && matches!(tag, 0 | 1 | 2 | 3 | 4 | 24)
            {
                pos = match tag {
                    0 => {
                        let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
                        need(mt == 3, bad_tag(pos, "tag 0 requires text"))?;
                        let (end, sp) = self.read_str(pos, mt, ai, arg, hlen)?;
                        let b = sp.map_or(self.scratch.as_slice(), |(s, l)| &self.src[s..s + l]);
                        let (t, u, tz) =
                            parse_rfc3339_timestamp64(b).ok_or(bad_tag(pos, "RFC 3339"))?;
                        self.emit_typed(
                            t as u64,
                            u32::from(tz) | (u << 16),
                            NodeKind::Timestamp64,
                            role,
                            pos,
                        )?;
                        end
                    }
                    1 => self.decode_tag1(pos, role)?,
                    2 | 3 => self.decode_tag_bignum(pos, tag == 3, role)?,
                    4 => self.decode_tag4(pos, role)?,
                    _ => self.decode_tag24(pos, role, stack.len())?,
                };
                continue;
            }
            let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
            match mt {
                0 if ai != 31 => {
                    pos += hlen;
                    let k = if arg <= i64::MAX as u64 {
                        NodeKind::Int
                    } else {
                        NodeKind::Uint
                    };
                    self.emit_typed(arg, 0, k, role, item_start)?;
                }
                1 if ai != 31 => {
                    pos += hlen;
                    if arg <= i64::MAX as u64 {
                        self.emit_typed(
                            (-1i64).wrapping_sub(arg as i64) as u64,
                            0,
                            NodeKind::Int,
                            role,
                            item_start,
                        )?;
                    } else {
                        let be = arg.to_be_bytes();
                        if let Some(sp) = self.facts.push_arena(strip_leading_zeros(&be)) {
                            self.facts.push(self.node_count, FactKind::RawBigInt(sp));
                        }
                        self.scratch.clear();
                        format_be_bignum_decimal(&be, true, &mut self.scratch);
                        self.emit_span(None, NodeKind::Number, role, false, item_start)?;
                    }
                }
                2 | 3 => {
                    let (end, sp) = self.read_str(pos, mt, ai, arg, hlen)?;
                    pos = end;
                    let k = if mt == 2 {
                        NodeKind::Bytes
                    } else {
                        NodeKind::String
                    };
                    self.emit_span(sp, k, role, mt == 3, item_start)?;
                }
                4 | 5 => {
                    need(
                        stack.len() < self.opts.max_depth,
                        CborError::DepthExceeded(pos as u64),
                    )?;
                    let is_map = mt == 5;
                    let rem = if ai == 31 {
                        pos += 1;
                        None
                    } else {
                        let n = if is_map {
                            arg.checked_mul(2)
                                .ok_or(CborError::LimitExceeded(pos as u64))?
                        } else {
                            arg
                        };
                        need(
                            n <= (self.src.len() - (pos + hlen)) as u64,
                            CborError::UnexpectedEof(pos as u64),
                        )?;
                        pos += hlen;
                        Some(n)
                    };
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
                        rem,
                        key: true,
                    });
                }
                7 => {
                    let (kind, payload) = match ai {
                        20 => (NodeKind::False, 0),
                        21 => (NodeKind::True, 0),
                        0..=19 | 22 | 23 => (NodeKind::Null, 0),
                        24 if arg >= 32 => (NodeKind::Null, 0),
                        25 => (NodeKind::Float, f16_to_f64_bits(arg as u16)),
                        26 => (
                            NodeKind::Float,
                            f64::from(f32::from_bits(arg as u32)).to_bits(),
                        ),
                        27 => (NodeKind::Float, arg),
                        _ => return Err(CborError::InvalidHeader(pos as u64)),
                    };
                    pos += hlen;
                    self.emit_typed(payload, 0, kind, role, item_start)?;
                }
                _ => return Err(CborError::InvalidHeader(pos as u64)),
            }
        }
    }

    fn decode_tag1(&mut self, pos: usize, role: NodeRole) -> Result<usize, CborError> {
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
                need(
                    f.is_finite() && (-9.22e18..=9.22e18).contains(&f),
                    bad_tag(pos, "tag 1 float"),
                )?;
                let (mut w, mut fr) = (f as i128, f - (f as i128) as f64);
                if fr < 0.0 {
                    w -= 1;
                    fr += 1.0;
                }
                let mut ns = ((fr * 1_000_000_000.0) + 0.5) as i64;
                if ns >= 1_000_000_000 {
                    w += 1;
                    ns -= 1_000_000_000;
                }
                (w, ns.max(0) as u32)
            }
            _ => return Err(bad_tag(pos, "tag 1 requires number")),
        };
        let (t, u, tz) = epoch_to_timestamp64(sec, nsec).ok_or(bad_tag(pos, "tag 1 overflow"))?;
        self.emit_typed(
            t as u64,
            u32::from(tz) | (u << 16),
            NodeKind::Timestamp64,
            role,
            pos,
        )?;
        Ok(pos + hlen)
    }

    fn decode_tag_bignum(
        &mut self,
        pos: usize,
        neg: bool,
        role: NodeRole,
    ) -> Result<usize, CborError> {
        let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
        need(mt == 2, bad_tag(pos, "tag 2/3 requires bytes"))?;
        let (end, sp) = self.read_str(pos, mt, ai, arg, hlen)?;
        let raw = sp.map_or(self.scratch.as_slice(), |(s, l)| &self.src[s..s + l]);
        let stripped = strip_leading_zeros(raw);
        need(stripped.len() <= 4096, CborError::LimitExceeded(pos as u64))?;
        let mut dec = Vec::new();
        format_be_bignum_decimal(stripped, neg, &mut dec);
        let fsp = match sp {
            Some((s, _)) => FactSpan::source(
                (s + raw.len() - stripped.len()) as u64,
                stripped.len() as u32,
            ),
            None => self
                .facts
                .push_arena(stripped)
                .ok_or(CborError::LimitExceeded(pos as u64))?,
        };
        self.facts.push(self.node_count, FactKind::RawBigInt(fsp));
        let r = self
            .sink
            .on_scalar_bytes(self.regs, &dec, NodeKind::Number, role, 0);
        self.step(r, pos, true)?;
        Ok(end)
    }

    fn decode_tag4(&mut self, pos: usize, role: NodeRole) -> Result<usize, CborError> {
        let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
        need(
            mt == 4 && (ai == 31 || arg == 2),
            bad_tag(pos, "tag 4 requires 2-array"),
        )?;
        let (indef, mut cur) = (ai == 31, pos + hlen);
        let (emt, eai, earg, ehlen) = read_head(self.src, cur)?;
        need(emt <= 1 && eai != 31, bad_tag(cur, "tag 4 exp"))?;
        let exp = if emt == 0 {
            i128::from(earg)
        } else {
            -1i128 - i128::from(earg)
        };
        cur += ehlen;
        let (mmt, mai, marg, mhlen) = read_head(self.src, cur)?;
        let mut dec = Vec::new();
        let mant: Option<i64> = match mmt {
            0 if mai != 31 => {
                cur += mhlen;
                crate::model::write::write_u64_bytes(marg, &mut dec);
                i64::try_from(marg).ok()
            }
            1 if mai != 31 => {
                cur += mhlen;
                if marg <= i64::MAX as u64 {
                    let v = (-1i64).wrapping_sub(marg as i64);
                    crate::model::write::write_i64_bytes(v, &mut dec);
                    Some(v)
                } else {
                    format_be_bignum_decimal(&marg.to_be_bytes(), true, &mut dec);
                    None
                }
            }
            6 if mai != 31 && (marg == 2 || marg == 3) => {
                cur += mhlen;
                let (bmt, bai, barg, bhlen) = read_head(self.src, cur)?;
                need(bmt == 2, bad_tag(cur, "tag 4 bignum"))?;
                let (bend, bsp) = self.read_str(cur, bmt, bai, barg, bhlen)?;
                cur = bend;
                let mag = strip_leading_zeros(
                    bsp.map_or(self.scratch.as_slice(), |(s, l)| &self.src[s..s + l]),
                );
                need(mag.len() <= 4096, CborError::LimitExceeded(cur as u64))?;
                format_be_bignum_decimal(mag, marg == 3, &mut dec);
                core::str::from_utf8(&dec)
                    .ok()
                    .and_then(|t| t.parse::<i64>().ok())
            }
            _ => return Err(bad_tag(cur, "tag 4 mantissa")),
        };
        if indef {
            need(
                self.src.get(cur) == Some(&0xFF),
                bad_tag(cur, "tag 4 indef"),
            )?;
            cur += 1;
        }
        self.facts.push(
            self.node_count,
            FactKind::RawDecimal(FactSpan::source(pos as u64, (cur - pos) as u32)),
        );
        if let (Some(m), Ok(sc)) = (mant, i8::try_from(-exp)) {
            self.emit_typed(
                m as u64,
                18u32 | (u32::from(sc as u8) << 8),
                NodeKind::Decimal64,
                role,
                pos,
            )?;
        } else {
            if exp != 0 {
                dec.push(b'e');
                crate::model::write::write_i128_bytes(exp, &mut dec);
            }
            let r = self.sink.on_scalar_bytes(
                self.regs,
                &dec,
                NodeKind::Number,
                role,
                node_flags::HAS_FRAC_OR_EXP,
            );
            self.step(r, pos, true)?;
        }
        Ok(cur)
    }

    fn decode_tag24(
        &mut self,
        pos: usize,
        role: NodeRole,
        cur_depth: usize,
    ) -> Result<usize, CborError> {
        let (mt, ai, arg, hlen) = read_head(self.src, pos)?;
        need(mt == 2, bad_tag(pos, "tag 24 requires bytes"))?;
        let (end, sp) = self.read_str(pos, mt, ai, arg, hlen)?;
        let ok_dep = self.embed_depth < MAX_TAG_EMBED_DEPTH && self.opts.max_depth > cur_depth + 1;
        need(ok_dep, CborError::DepthExceeded(pos as u64))?;
        let sub = sp.map_or(self.scratch.as_slice(), |(s, l)| &self.src[s..s + l]);
        need(!sub.is_empty(), bad_tag(pos, "invalid embedded CBOR"))?;
        let sub_opts = CborOptions {
            max_depth: self.opts.max_depth - (cur_depth + 1),
            ..self.opts
        };
        let sub_end = Decoder::new(sub, sub_opts, self.embed_depth + 1)
            .decode_one(0)
            .map_err(|e| {
                let keep = matches!(
                    e,
                    CborError::DepthExceeded(_)
                        | CborError::LimitExceeded(_)
                        | CborError::TagChainExceeded(_)
                        | CborError::ExcessiveEmptyChunks(_)
                );
                if keep {
                    e
                } else {
                    bad_tag(pos, "invalid embedded CBOR")
                }
            })?;
        need(sub_end == sub.len(), bad_tag(pos, "invalid embedded CBOR"))?;
        self.emit_span(sp, NodeKind::Bytes, role, false, pos)?;
        Ok(end)
    }
}
