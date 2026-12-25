//! Zero-`TreeTape` CBOR [`DemandSink`] encoder and direct CBOR -> NDJSON transcoders.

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
    CborWriteOptions, finish_map, patch_head, write_bytes, write_num_raw, write_typed,
};
use super::{CborError, CborOptions};

const FLUSH: usize = 64 * 1024;

enum Frame {
    Seq(bool, usize, u64),
    Sorted(Vec<u8>, Vec<(Vec<u8>, Vec<u8>)>, Option<Vec<u8>>),
}

/// Zero-`TreeTape` [`DemandSink`] streaming any parser directly into RFC 8949 CBOR bytes.
pub struct CborEncodeSink<'src> {
    src: &'src [u8],
    opts: CborWriteOptions,
    out: Vec<u8>,
    sc: Vec<u8>,
    stack: Vec<Frame>,
    err: Option<CborError>,
}

impl<'src> CborEncodeSink<'src> {
    /// Creates a new [`CborEncodeSink`] borrowing `src`.
    #[must_use]
    pub fn new(src: &'src [u8], opts: CborWriteOptions) -> Self {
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
    /// Consumes the sink and returns the encoded CBOR bytes.
    pub fn finish(self) -> Result<Vec<u8>, CborError> {
        self.err.map_or(Ok(self.out), Err)
    }

    fn bump(&mut self) {
        match self.stack.last_mut() {
            Some(Frame::Seq(_, _, n)) => *n += 1,
            Some(Frame::Sorted(_, es, cur)) => {
                let b = core::mem::take(&mut self.out);
                match cur.take() {
                    Some(kb) => es.push((kb, b)),
                    None => *cur = Some(b),
                }
            }
            None => {}
        }
    }
}

impl DemandSink for CborEncodeSink<'_> {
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
        match k {
            NK::String | NK::Text | NK::Attr if (fl & node_flags::NEEDS_DECODE) != 0 => {
                if unescape_json_string(b, &mut self.sc).is_err() {
                    self.err = Some(CborError::InvalidUtf8(0));
                    return ((), SA::Abort);
                }
                write_bytes(3, &self.sc, &mut self.out);
            }
            NK::String | NK::Text | NK::Attr => write_bytes(3, b, &mut self.out),
            NK::Number => write_num_raw(b, fl, self.opts.deterministic, &mut self.out),
            NK::False | NK::True => self.out.push(0xF4 + u8::from(k == NK::True)),
            NK::Bytes => write_bytes(2, b, &mut self.out),
            _ => self.out.push(0xF6),
        }
        self.bump();
        ((), SA::Continue)
    }
    #[inline(always)]
    fn on_typed_scalar(&mut self, _: (), lo: u64, m: u32, k: NK, _: NR, _: u16) -> ((), SA) {
        let det = self.opts.deterministic;
        write_typed(lo, m, k, det, &mut self.out, &mut self.sc);
        self.bump();
        ((), SA::Continue)
    }
    fn on_open(&mut self, _: (), lo: u64, k: NK, _: NR) -> ((), SA) {
        if self.stack.len() >= self.opts.max_depth {
            self.err = Some(CborError::DepthExceeded(lo));
            return ((), SA::Abort);
        }
        let m = k == NK::Object;
        if m && self.opts.deterministic {
            let saved = core::mem::take(&mut self.out);
            self.stack.push(Frame::Sorted(saved, Vec::new(), None));
        } else {
            self.stack.push(Frame::Seq(m, self.out.len(), 0));
            self.out.push(0);
        }
        ((), SA::Continue)
    }
    fn on_close(&mut self, _: (), _: u64, _: NK) -> ((), SA) {
        match self.stack.pop() {
            Some(Frame::Seq(m, hp, c)) => {
                patch_head(4 + u8::from(m), c >> u8::from(m), hp, &mut self.out)
            }
            Some(Frame::Sorted(saved, es, _)) => {
                self.out = saved;
                if let Err(e) = finish_map(es, self.opts, &mut self.out) {
                    self.err = Some(e);
                    return ((), SA::Abort);
                }
            }
            None => {}
        }
        self.bump();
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
            _ => {
                let s = if k == NK::Number { b } else { b"null" };
                if is_k {
                    self.out.push(b'"');
                }
                self.out.extend_from_slice(s);
                if is_k {
                    self.out.push(b'"');
                }
            }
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
            NK::Decimal64 => mw::write_decimal128_bytes(i128::from(lo as i64), (m >> 8) as i8, o),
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

/// Directly transcodes an RFC 8742 CBOR sequence into compact NDJSON without a `TreeTape`.
pub fn cbor_to_ndjson_stream(
    src: &[u8],
    opts: CborOptions,
    out: &mut dyn ByteWrite,
) -> Result<u64, CborError> {
    let (mut n, cap) = (0u64, FLUSH.min(src.len().saturating_mul(2).max(1024)));
    let init = JsonSink {
        src,
        out: Vec::with_capacity(cap),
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

/// Parallel zero-`TreeTape` CBOR sequence -> compact NDJSON transcoder via [`Executor`].
pub fn cbor_to_ndjson_parallel(
    src: &[u8],
    opts: CborOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    out: &mut dyn ByteWrite,
) -> Result<u64, CborError> {
    if cancel.is_cancelled() {
        return Err(CborError::Cancelled);
    }
    let w = exec.parallelism();
    if w <= 1 || src.len() < FLUSH {
        return cbor_to_ndjson_stream(src, opts, out);
    }
    let tgt = (src.len() / (w * 2)).clamp(32 * 1024, 512 * 1024);
    let fast = CborOptions {
        strict_utf8: false,
        validate_tags: false,
        ..opts
    };
    let (mut chunks, mut start) = (Vec::new(), 0usize);
    let ok = decode_stream_to_sink(src, fast, crate::model::ValidateSink, |_, pos| {
        if pos - start >= tgt {
            chunks.push((start, pos));
            start = pos;
        }
        Ok(())
    })
    .is_ok();
    if !ok || chunks.is_empty() {
        return cbor_to_ndjson_stream(src, opts, out);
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
                let res = cbor_to_ndjson_stream(&src[s..e], opts, &mut buf).map(|_| buf);
                slots[tid].with(|slot| *slot = Some(res));
            }
        });
        for slot in slots {
            let buf = slot.into_inner().unwrap_or(Err(CborError::Cancelled))?;
            out.write_all(&buf)?;
            written += buf.len() as u64;
        }
    }
    Ok(written)
}
