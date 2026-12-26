//! Zero-`TreeTape` MessagePack [`DemandSink`] encoder and direct MsgPack -> NDJSON transcoders.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::{ByteWrite, CancelToken, Executor};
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

const FLUSH: usize = mw::TRANSCODE_FLUSH;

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

/// Directly transcodes a MessagePack stream into compact NDJSON without a `TreeTape`.
pub fn msgpack_to_ndjson_stream(
    src: &[u8],
    opts: MsgPackOptions,
    out: &mut dyn ByteWrite,
) -> Result<u64, MsgPackError> {
    let mut n = 0u64;
    let s = decode_stream_to_sink(src, opts, mw::JsonEncodeSink::new(src), |s, _| {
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
    mw::transcode_to_ndjson_parallel(
        src,
        exec,
        cancel,
        out,
        || MsgPackError::Cancelled,
        &|s, w| msgpack_to_ndjson_stream(s, opts, w),
        |s, tgt| {
            let fast = MsgPackOptions {
                strict_utf8: false,
                validate_timestamps: false,
                ..opts
            };
            let (mut chunks, mut start) = (Vec::new(), 0usize);
            decode_stream_to_sink(s, fast, crate::model::ValidateSink, |_, pos| {
                if pos - start >= tgt {
                    chunks.push((start, pos));
                    start = pos;
                }
                Ok(())
            })
            .ok()?;
            if !chunks.is_empty() && start < s.len() {
                chunks.push((start, s.len()));
            }
            Some(chunks)
        },
    )
}
