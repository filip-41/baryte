//! Zero-`TreeTape` MessagePack [`DemandSink`] encoder and direct MsgPack -> NDJSON transcoders.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::host::{ByteWrite, CancelToken, Executor, SyncLock};
use crate::model::write as mw;
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction as SA, node_flags, unescape_json_string,
};

use super::decode::decode_stream_to_sink;
use super::write::{
    MapEntry, MsgPackWriteOptions, SortKey, finish_map, patch_len, write_bin, write_num_raw,
    write_str, write_typed,
};
use super::{MsgPackError, MsgPackOptions};

const FLUSH: usize = 64 * 1024;

enum Frame {
    Seq(bool, usize, usize),
    Sorted(Vec<u8>, Vec<MapEntry>, Option<(SortKey, Vec<u8>)>),
}

/// Zero-`TreeTape` [`DemandSink`] streaming any parser directly into MessagePack bytes.
pub struct MsgPackEncodeSink<'src> {
    src: &'src [u8],
    opts: MsgPackWriteOptions,
    out: Vec<u8>,
    sc: Vec<u8>,
    stack: Vec<Frame>,
    err: Option<MsgPackError>,
}

impl<'src> MsgPackEncodeSink<'src> {
    /// Creates a new [`MsgPackEncodeSink`] borrowing `src`.
    #[must_use]
    pub fn new(src: &'src [u8], opts: MsgPackWriteOptions) -> Self {
        Self {
            src,
            opts,
            out: Vec::with_capacity(src.len().min(FLUSH)),
            sc: Vec::new(),
            stack: Vec::with_capacity(16),
            err: None,
        }
    }
    /// Resets parser state for the next document while retaining already-encoded output bytes.
    pub fn reset_for_next(&mut self, src: &'src [u8]) {
        (self.src, self.err) = (src, None);
        self.stack.clear();
    }
    /// Consumes the sink and returns the encoded MessagePack bytes.
    pub fn finish(self) -> Result<Vec<u8>, MsgPackError> {
        self.err.map_or(Ok(self.out), Err)
    }

    fn bump(&mut self, sk: Option<bool>, raw: &[u8]) {
        match self.stack.last_mut() {
            Some(Frame::Seq(_, _, n)) => *n += 1,
            Some(Frame::Sorted(_, es, cur)) => {
                let b = core::mem::take(&mut self.out);
                if let Some((k, kb)) = cur.take() {
                    es.push((k, kb, b));
                } else {
                    let k = sk.map_or_else(
                        || (true, b.clone()),
                        |u| (false, if u { self.sc.clone() } else { raw.to_vec() }),
                    );
                    *cur = Some((k, b));
                }
            }
            None => {}
        }
    }
}

impl DemandSink for MsgPackEncodeSink<'_> {
    const CAN_SKIP: bool = false;
    type Regs = ();
    fn init_regs(&mut self) {}
    fn finish_regs(&mut self, _: ()) {}
    #[inline(always)]
    fn on_scalar(&mut self, _: (), o: u64, n: u32, k: NK, r: NR, f: u16) -> ((), SA) {
        let s = &self.src[o as usize..o as usize + n as usize];
        self.on_scalar_bytes((), s, k, r, f)
    }
    #[inline(always)]
    fn on_scalar_bytes(&mut self, _: (), b: &[u8], k: NK, _: NR, fl: u16) -> ((), SA) {
        let (mut sk, mut res) = (None, Ok(()));
        match k {
            NK::String | NK::Text | NK::Attr if (fl & node_flags::NEEDS_DECODE) != 0 => {
                sk = Some(true);
                res = unescape_json_string(b, &mut self.sc)
                    .map_err(|_| MsgPackError::InvalidUtf8(0))
                    .and_then(|()| write_str(&self.sc, &mut self.out));
            }
            NK::String | NK::Text | NK::Attr => {
                sk = Some(false);
                res = write_str(b, &mut self.out);
            }
            NK::Number => res = write_num_raw(b, fl, self.opts.compact_floats, &mut self.out),
            NK::False | NK::True => self.out.push(0xC2 + u8::from(k == NK::True)),
            NK::Bytes => res = write_bin(b, &mut self.out),
            _ => self.out.push(0xC0),
        }
        if let Err(e) = res {
            self.err = Some(e);
            return ((), SA::Abort);
        }
        self.bump(sk, b);
        ((), SA::Continue)
    }
    #[inline(always)]
    fn on_typed_scalar(&mut self, _: (), lo: u64, m: u32, k: NK, _: NR, _: u16) -> ((), SA) {
        let cf = self.opts.compact_floats;
        if let Err(e) = write_typed(lo, m, k, cf, &mut self.out, &mut self.sc) {
            self.err = Some(e);
            return ((), SA::Abort);
        }
        self.bump(None, &[]);
        ((), SA::Continue)
    }
    fn on_open(&mut self, _: (), lo: u64, k: NK, _: NR) -> ((), SA) {
        if self.stack.len() >= self.opts.max_depth {
            self.err = Some(MsgPackError::DepthExceeded(lo));
            return ((), SA::Abort);
        }
        let m = k == NK::Object;
        if m && self.opts.sort_keys {
            let saved = core::mem::take(&mut self.out);
            self.stack.push(Frame::Sorted(saved, Vec::new(), None));
        } else {
            self.stack.push(Frame::Seq(m, self.out.len(), 0));
            self.out.push(0);
        }
        ((), SA::Continue)
    }
    fn on_close(&mut self, _: (), _: u64, _: NK) -> ((), SA) {
        let res = match self.stack.pop() {
            Some(Frame::Seq(m, hp, c)) => patch_len(m, c >> usize::from(m), hp, &mut self.out),
            Some(Frame::Sorted(saved, es, _)) => {
                self.out = saved;
                finish_map(es, true, &mut self.out)
            }
            None => Ok(()),
        };
        if let Err(e) = res {
            self.err = Some(e);
            return ((), SA::Abort);
        }
        self.bump(None, &[]);
        ((), SA::Continue)
    }
}

struct JsonSink<'src> {
    src: &'src [u8],
    out: Vec<u8>,
    stack: Vec<u8>,
    skip_key: usize,
}

impl JsonSink<'_> {
    #[inline(always)]
    fn before(&mut self) -> Option<bool> {
        if self.skip_key > 0 {
            return None;
        }
        let Some(t) = self.stack.last_mut() else {
            return Some(false);
        };
        let k = (*t & 3) == 3;
        if (*t & 1) == 0 || k {
            if (*t & 4) != 0 {
                self.out.push(b',');
            }
            *t = (*t | 4) & !2;
        } else {
            self.out.push(b':');
            *t |= 2;
        }
        Some(k)
    }
}

impl DemandSink for JsonSink<'_> {
    const CAN_SKIP: bool = false;
    type Regs = ();
    fn init_regs(&mut self) {}
    fn finish_regs(&mut self, _: ()) {}
    fn on_scalar(&mut self, _: (), o: u64, n: u32, k: NK, r: NR, f: u16) -> ((), SA) {
        let s = &self.src[o as usize..o as usize + n as usize];
        self.on_scalar_bytes((), s, k, r, f)
    }
    fn on_scalar_bytes(&mut self, _: (), b: &[u8], k: NK, _: NR, _: u16) -> ((), SA) {
        let Some(is_k) = self.before() else {
            return ((), SA::Continue);
        };
        match k {
            NK::String => mw::write_json_escaped_str(b, false, &mut self.out),
            NK::Bytes => {
                let mut b64 = String::new();
                mw::encode_base64_std(b, &mut b64);
                mw::write_json_escaped_str(b64.as_bytes(), false, &mut self.out);
            }
            _ => self
                .out
                .extend_from_slice(if is_k { b"\"null\"" } else { b"null" }),
        }
        ((), SA::Continue)
    }
    fn on_typed_scalar(&mut self, _: (), lo: u64, m: u32, k: NK, _: NR, _: u16) -> ((), SA) {
        let Some(is_k) = self.before() else {
            return ((), SA::Continue);
        };
        let (o, q) = (&mut self.out, is_k || k == NK::Timestamp64);
        if q {
            o.push(b'"');
        }
        match k {
            NK::Int => mw::write_i64_bytes(lo as i64, o),
            NK::Uint => mw::write_u64_bytes(lo, o),
            NK::Float => match f64::from_bits(lo) {
                f if is_k && f.is_nan() => o.extend_from_slice(b"NaN"),
                f if is_k && f.is_infinite() => {
                    o.extend_from_slice(if f < 0.0 { b"-Infinity" } else { b"Infinity" });
                }
                f => mw::write_f64_json_bytes(f, o),
            },
            NK::False => o.extend_from_slice(b"false"),
            NK::True => o.extend_from_slice(b"true"),
            NK::Timestamp64 => {
                mw::write_timestamp64_raw_bytes(lo as i64, ((m >> 16) & 3) as u8, m as u16, o)
            }
            _ => o.extend_from_slice(b"null"),
        }
        if q {
            o.push(b'"');
        }
        ((), SA::Continue)
    }
    fn on_open(&mut self, _: (), _: u64, k: NK, _: NR) -> ((), SA) {
        match self.before() {
            None => self.skip_key += 1,
            Some(true) => {
                self.out.extend_from_slice(b"\"\"");
                self.skip_key = 1;
            }
            Some(false) => {
                let m = k == NK::Object;
                self.out.push(if m { b'{' } else { b'[' });
                self.stack.push(u8::from(m) * 3);
            }
        }
        ((), SA::Continue)
    }
    fn on_close(&mut self, _: (), _: u64, _: NK) -> ((), SA) {
        if self.skip_key > 0 {
            self.skip_key -= 1;
        } else if let Some(f) = self.stack.pop() {
            self.out.push(if (f & 1) != 0 { b'}' } else { b']' });
        }
        ((), SA::Continue)
    }
}

/// Directly transcodes a MessagePack stream into compact NDJSON without a `TreeTape`.
pub fn msgpack_to_ndjson_stream(
    src: &[u8],
    opts: MsgPackOptions,
    out: &mut dyn ByteWrite,
) -> Result<u64, MsgPackError> {
    let mut n = 0u64;
    let init = JsonSink {
        src,
        out: Vec::with_capacity(FLUSH.min(src.len().saturating_mul(2).max(1024))),
        stack: Vec::with_capacity(16),
        skip_key: 0,
    };
    let s = decode_stream_to_sink(src, opts, init, |s, _| {
        s.out.push(b'\n');
        if s.out.len() >= FLUSH {
            out.write_all(&s.out)?;
            n += s.out.len() as u64;
            s.out.clear();
        }
        Ok(())
    })?;
    if !s.out.is_empty() {
        out.write_all(&s.out)?;
        n += s.out.len() as u64;
    }
    Ok(n)
}

/// Parallel zero-`TreeTape` MessagePack stream -> compact NDJSON transcoder via [`Executor`].
pub fn msgpack_to_ndjson_parallel(
    src: &[u8],
    opts: MsgPackOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    out: &mut dyn ByteWrite,
) -> Result<u64, MsgPackError> {
    if cancel.is_cancelled() {
        return Err(MsgPackError::Cancelled);
    }
    let w = exec.parallelism();
    if w <= 1 || src.len() < FLUSH {
        return msgpack_to_ndjson_stream(src, opts, out);
    }
    let tgt = (src.len() / (w * 2)).clamp(32 * 1024, 512 * 1024);
    let fast = MsgPackOptions {
        strict_utf8: false,
        validate_timestamps: false,
        ..opts
    };
    let (mut chunks, mut start) = (Vec::new(), 0usize);
    if decode_stream_to_sink(src, fast, crate::model::ValidateSink, |_, pos| {
        if pos - start >= tgt {
            chunks.push((start, pos));
            start = pos;
        }
        Ok(())
    })
    .is_err()
        || chunks.is_empty()
    {
        return msgpack_to_ndjson_stream(src, opts, out);
    }
    if start < src.len() {
        chunks.push((start, src.len()));
    }
    let mut written = 0u64;
    for wave in chunks.chunks(w) {
        let slots: Vec<_> = wave.iter().map(|_| SyncLock::new(None)).collect();
        exec.run_parallel(wave.len(), &|tid, _| {
            if !cancel.is_cancelled() {
                let (s, e) = wave[tid];
                let mut buf = Vec::with_capacity(e - s + ((e - s) >> 2));
                let res = msgpack_to_ndjson_stream(&src[s..e], opts, &mut buf).map(|_| buf);
                slots[tid].with(|slot| *slot = Some(res));
            }
        });
        for slot in slots {
            let buf = slot.into_inner().unwrap_or(Err(MsgPackError::Cancelled))?;
            out.write_all(&buf)?;
            written += buf.len() as u64;
        }
    }
    Ok(written)
}
