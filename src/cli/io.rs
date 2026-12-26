//! CLI host I/O helpers: `LazyExecutor`, `FileReadAt` vs `PeekByteRead`, transparent
//! decompression/transcoding, format sniffing, `FsModuleLoader`, atomic `--in-place` writer,
//! and Unix `SIGPIPE` clean termination.

use std::env;
use std::fmt::Display;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Cursor, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use stury::formats::detect::{
    CompressionKind, DEFAULT_PEEK_BYTES, PeekReader, TextEncoding as DetectEncoding,
    sniff_bytes_with_eof,
};
use stury::host::{
    ByteRead, Executor, FileReadAt, InlineExecutor, IoError, ReadAt, ReadAtByteRead, StdRead,
    ThreadPoolExecutor,
};
use stury::io::compress::DEFAULT_MAX_DECOMPRESSED_BYTES;
use stury::io::stream::{TextEncoding as StreamEncoding, TranscodingReader};
use stury::lang::jq::ModuleLoader;
use stury::model::format::FormatId;

use super::diag::CliError as E;
use super::render::is_binary_output_format;

/// Inputs smaller than 256 KiB run inline with zero thread-pool spinup.
pub(crate) const INLINE_THRESHOLD_BYTES: u64 = 256 * 1024;

fn io_use(ctx: &str, e: impl Display) -> E {
    E::usage(format!("stury: {ctx}: {e}"))
}

fn map_stream_err(ctx: &str, e: IoError) -> E {
    match e {
        IoError::OutOfMemory => E::runtime(format!("stury: {ctx}: input exceeds memory limit")),
        IoError::Corrupt | IoError::UnexpectedEof => {
            E::runtime(format!("stury: {ctx}: corrupt compressed or encoded input"))
        }
        other => io_use(ctx, other),
    }
}

fn map_tx_enc(enc: DetectEncoding) -> Option<StreamEncoding> {
    match enc {
        DetectEncoding::Utf16Le => Some(StreamEncoding::Utf16Le),
        DetectEncoding::Utf16Be => Some(StreamEncoding::Utf16Be),
        DetectEncoding::Utf32Le => Some(StreamEncoding::Utf32Le),
        DetectEncoding::Utf32Be => Some(StreamEncoding::Utf32Be),
        _ => None,
    }
}

struct ByteReadToStd<R>(R);
impl<R: ByteRead> Read for ByteReadToStd<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf).map_err(|e| {
            let k = match e {
                IoError::OutOfMemory => io::ErrorKind::OutOfMemory,
                IoError::Corrupt => io::ErrorKind::InvalidData,
                IoError::UnexpectedEof => io::ErrorKind::UnexpectedEof,
                IoError::BrokenPipe => io::ErrorKind::BrokenPipe,
                _ => io::ErrorKind::Other,
            };
            io::Error::new(k, e.to_string())
        })
    }
}

struct LimitedRead<R> {
    inner: R,
    total: usize,
    max: usize,
}
impl<R: Read> Read for LimitedRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.total = self.total.saturating_add(n);
        if self.total > self.max {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, "memory limit"));
        }
        Ok(n)
    }
}

#[cfg(all(feature = "io-gzip", not(target_family = "wasm")))]
struct GzipReader<R> {
    inner: R,
    inf: zlib_rs::Inflate,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    eof: bool,
    done: bool,
}
#[cfg(all(feature = "io-gzip", not(target_family = "wasm")))]
impl<R: Read> Read for GzipReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() || self.done {
            return Ok(0);
        }
        loop {
            if self.pos == self.len && !self.eof {
                match self.inner.read(&mut self.buf) {
                    Ok(0) => self.eof = true,
                    Ok(n) => (self.pos, self.len) = (0, n),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            }
            let (bi, bo) = (self.inf.total_in() as usize, self.inf.total_out() as usize);
            let st = self
                .inf
                .decompress(
                    &self.buf[self.pos..self.len],
                    out,
                    zlib_rs::InflateFlush::NoFlush,
                )
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "corrupt gzip"))?;
            let (cons, prod) = (
                self.inf.total_in() as usize - bi,
                self.inf.total_out() as usize - bo,
            );
            self.pos += cons;
            if st == zlib_rs::Status::StreamEnd {
                if self.pos == self.len && !self.eof {
                    match self.inner.read(&mut self.buf) {
                        Ok(0) => self.eof = true,
                        Ok(n) => (self.pos, self.len) = (0, n),
                        Err(e) => return Err(e),
                    }
                }
                if self.pos < self.len {
                    self.inf = zlib_rs::Inflate::new(true, 16 + 15);
                } else {
                    self.done = true;
                }
            }
            if prod > 0 || self.done {
                return Ok(prod);
            }
            if cons == 0 && (self.eof || st == zlib_rs::Status::BufError) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated gzip"));
            }
        }
    }
}

#[cfg(all(
    feature = "io-zstd",
    not(all(feature = "io-zstd-c", not(target_family = "wasm")))
))]
struct RuzstdAdapter<R>(R);
#[cfg(all(
    feature = "io-zstd",
    not(all(feature = "io-zstd-c", not(target_family = "wasm")))
))]
impl<R: Read> ruzstd::io::Read for RuzstdAdapter<R> {
    fn read(&mut self, b: &mut [u8]) -> Result<usize, ruzstd::io::Error> {
        self.0
            .read(b)
            .map_err(|_| ruzstd::io::Error::from(ruzstd::io::ErrorKind::Other))
    }
}
#[cfg(all(
    feature = "io-zstd",
    not(all(feature = "io-zstd-c", not(target_family = "wasm")))
))]
impl<R: Read> Read
    for RuzstdAdapter<
        ruzstd::decoding::StreamingDecoder<RuzstdAdapter<R>, ruzstd::decoding::FrameDecoder>,
    >
{
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        use ruzstd::io::Read as _;
        self.0
            .read(out)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "corrupt zstd"))
    }
}

fn read_lz4_frames(r: &mut dyn Read, max: usize) -> io::Result<Vec<u8>> {
    let bad = |m| io::Error::new(io::ErrorKind::InvalidData, m);
    let oom = || io::Error::new(io::ErrorKind::OutOfMemory, "lz4 memory limit");
    let rd = |r: &mut dyn Read, dst: &mut [u8], eof_ok: bool| -> io::Result<bool> {
        let mut n = 0;
        while n < dst.len() {
            match r.read(&mut dst[n..]) {
                Ok(0) if n == 0 && eof_ok => return Ok(false),
                Ok(0) => return Err(bad("truncated lz4")),
                Ok(k) => n += k,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(true)
    };
    let (mut out, mut comp) = (Vec::new(), Vec::new());
    let mut m = [0u8; 4];
    while rd(r, &mut m, true)? {
        let magic = u32::from_le_bytes(m);
        if (magic & 0xFFFF_FFF0) == 0x184D_2A50 {
            rd(r, &mut m, false)?;
            io::copy(
                &mut r.take(u64::from(u32::from_le_bytes(m))),
                &mut io::sink(),
            )?;
            continue;
        }
        if magic != 0x184D_2204 {
            return Err(bad("invalid lz4 magic"));
        }
        let mut h = [0u8; 2];
        rd(r, &mut h, false)?;
        let (flg, bd) = (h[0], h[1]);
        if (flg >> 6) != 1 || (flg & 0x02) != 0 || (bd & 0x8F) != 0 {
            return Err(bad("invalid lz4 header"));
        }
        let bmax = match (bd >> 4) & 7 {
            4 => 64 << 10,
            5 => 256 << 10,
            6 => 1 << 20,
            7 => 4 << 20,
            _ => return Err(bad("lz4 bmax")),
        };
        let skip = usize::from((flg & 0x08) != 0) * 8 + usize::from((flg & 0x01) != 0) * 4 + 1;
        let mut tail = [0u8; 13];
        rd(r, &mut tail[..skip], false)?;
        let frame_start = out.len();
        loop {
            rd(r, &mut m, false)?;
            let raw = u32::from_le_bytes(m);
            if raw == 0 {
                if (flg & 0x04) != 0 {
                    rd(r, &mut m, false)?;
                }
                break;
            }
            let len = (raw & 0x7FFF_FFFF) as usize;
            if len > bmax {
                return Err(bad("lz4 block too large"));
            }
            comp.resize(len, 0);
            rd(r, &mut comp, false)?;
            if (flg & 0x10) != 0 {
                rd(r, &mut m, false)?;
            }
            if (raw & 0x8000_0000) != 0 {
                if out.len().saturating_add(len) > max {
                    return Err(oom());
                }
                out.extend_from_slice(&comp);
                continue;
            }
            let (blk_start, mut p) = (out.len(), 0usize);
            let hist_lo = if (flg & 0x20) != 0 {
                blk_start
            } else {
                frame_start
            };
            while p < comp.len() {
                let tok = comp[p];
                p += 1;
                let mut lit = (tok >> 4) as usize;
                if lit == 15 {
                    loop {
                        let &x = comp.get(p).ok_or_else(|| bad("lz4 len"))?;
                        p += 1;
                        lit = lit.saturating_add(x as usize);
                        if x != 255 {
                            break;
                        }
                    }
                }
                if p.checked_add(lit).is_none_or(|e| e > comp.len()) {
                    return Err(bad("lz4 lit"));
                }
                if out.len().saturating_add(lit) > max {
                    return Err(oom());
                }
                out.extend_from_slice(&comp[p..p + lit]);
                p += lit;
                if p == comp.len() {
                    break;
                }
                let ob = comp.get(p..p + 2).ok_or_else(|| bad("lz4 off"))?;
                p += 2;
                let off = u16::from_le_bytes([ob[0], ob[1]]) as usize;
                if off == 0 || off > out.len() - hist_lo {
                    return Err(bad("lz4 off"));
                }
                let mut ml = ((tok & 0x0F) as usize) + 4;
                if (tok & 0x0F) == 15 {
                    loop {
                        let &x = comp.get(p).ok_or_else(|| bad("lz4 mlen"))?;
                        p += 1;
                        ml = ml.saturating_add(x as usize);
                        if x != 255 {
                            break;
                        }
                    }
                }
                if out.len().saturating_add(ml) > max {
                    return Err(oom());
                }
                for _ in 0..ml {
                    let b = out[out.len() - off];
                    out.push(b);
                }
            }
        }
    }
    Ok(out)
}

fn probe_head(
    mut inner: Box<dyn Read + Send>,
) -> io::Result<(Vec<u8>, bool, Box<dyn Read + Send>)> {
    let (mut head, mut tmp, mut eof) = (Vec::new(), [0u8; 256], false);
    loop {
        match inner.read(&mut tmp) {
            Ok(0) => {
                eof = true;
                break;
            }
            Ok(n) => {
                head.extend_from_slice(&tmp[..n]);
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    while !eof
        && head.len() < 16
        && (matches!(
            head.first(),
            Some(0x1F | 0x28 | 0x04 | 0x02 | 0xFF | 0xFE | 0x00)
        ) || (head.len() >= 2 && (head[0] == 0 || head[1] == 0)))
    {
        match inner.read(&mut tmp[..(16 - head.len()).min(256)]) {
            Ok(0) => eof = true,
            Ok(n) => head.extend_from_slice(&tmp[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok((head, eof, inner))
}

fn wrap_stream_pipeline(
    inner: Box<dyn Read + Send>,
    name: &str,
    path: Option<&str>,
    explicit_fmt: Option<FormatId>,
    max_memory: Option<usize>,
    transcode_text: bool,
) -> Result<PeekByteRead, E> {
    let max = max_memory.unwrap_or(DEFAULT_MAX_DECOMPRESSED_BYTES);
    let (mut head, mut eof, mut rest) =
        probe_head(inner).map_err(|e| map_stream_err(name, IoError::from(e)))?;
    let mut sniffed = sniff_bytes_with_eof(&head, eof);
    let mut cur: Box<dyn Read + Send> = Box::new(Cursor::new(head.clone()).chain(rest));
    if matches!(
        sniffed.compression,
        CompressionKind::Gzip | CompressionKind::Zstd | CompressionKind::Lz4
    ) {
        let decomp: Box<dyn Read + Send> = match sniffed.compression {
            #[cfg(all(feature = "io-gzip", not(target_family = "wasm")))]
            CompressionKind::Gzip => Box::new(LimitedRead {
                inner: GzipReader {
                    inner: cur,
                    inf: zlib_rs::Inflate::new(true, 16 + 15),
                    buf: vec![0u8; 16 * 1024],
                    pos: 0,
                    len: 0,
                    eof: false,
                    done: false,
                },
                total: 0,
                max,
            }),
            #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm")))]
            CompressionKind::Zstd => {
                let mut dec =
                    zstd::stream::read::Decoder::new(cur).map_err(|e| E::rt_at(name, e))?;
                dec.window_log_max(25).map_err(|e| E::rt_at(name, e))?;
                Box::new(LimitedRead {
                    inner: dec,
                    total: 0,
                    max,
                })
            }
            #[cfg(all(
                feature = "io-zstd",
                not(all(feature = "io-zstd-c", not(target_family = "wasm")))
            ))]
            CompressionKind::Zstd => Box::new(LimitedRead {
                inner: RuzstdAdapter(
                    ruzstd::decoding::StreamingDecoder::new(RuzstdAdapter(cur))
                        .map_err(|_| E::rt_at(name, "corrupt zstd"))?,
                ),
                total: 0,
                max,
            }),
            CompressionKind::Lz4 => {
                let decoded = read_lz4_frames(&mut *cur, max)
                    .map_err(|e| map_stream_err(name, IoError::from(e)))?;
                Box::new(Cursor::new(decoded))
            }
            c => {
                return Err(E::runtime(format!(
                    "stury: {name}: compression {c:?} not supported"
                )));
            }
        };
        (head, eof, rest) =
            probe_head(decomp).map_err(|e| map_stream_err(name, IoError::from(e)))?;
        sniffed = sniff_bytes_with_eof(&head, eof);
        cur = Box::new(Cursor::new(head).chain(rest));
    }
    let bin_hint = explicit_fmt
        .or_else(|| detect_format_from_path(path))
        .is_some_and(is_binary_output_format);
    let final_r: Box<dyn Read + Send> = if transcode_text
        && !bin_hint
        && let Some(enc) = map_tx_enc(sniffed.encoding)
    {
        Box::new(ByteReadToStd(TranscodingReader::new(
            PeekByteRead::new(cur),
            enc,
        )))
    } else {
        cur
    };
    Ok(PeekByteRead(PeekReader::new(final_r)))
}

pub(crate) struct LazyExecutor {
    max_threads: usize,
    pool: OnceLock<ThreadPoolExecutor>,
}

impl LazyExecutor {
    pub(crate) fn new(threads: Option<usize>) -> Self {
        let max_threads = threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(usize::from)
                    .unwrap_or(1)
            })
            .max(1);
        Self {
            max_threads,
            pool: OnceLock::new(),
        }
    }
    pub(crate) fn select(&self, input_bytes: Option<u64>) -> &dyn Executor {
        if self.max_threads <= 1 || input_bytes.is_some_and(|n| n < INLINE_THRESHOLD_BYTES) {
            &InlineExecutor
        } else {
            self
        }
    }
}

impl Executor for LazyExecutor {
    fn parallelism(&self) -> usize {
        self.max_threads
    }
    fn run_parallel(&self, workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
        if workers <= 1 || self.max_threads <= 1 {
            task(0, 1);
        } else {
            let pool = self
                .pool
                .get_or_init(|| ThreadPoolExecutor::new(self.max_threads));
            pool.run_parallel(workers, task);
        }
    }
}

/// Non-draining [`ByteRead`] backed by [`PeekReader`] so stdin/FIFO sniffing replays exact bytes.
pub(crate) struct PeekByteRead(PeekReader<Box<dyn Read + Send>>);

impl PeekByteRead {
    pub(crate) fn new<R: Read + Send + 'static>(inner: R) -> Self {
        Self(PeekReader::new(Box::new(inner)))
    }
    pub(crate) fn sniff_format(&mut self) -> FormatId {
        self.0
            .sniff()
            .ok()
            .and_then(|r| r.format)
            .unwrap_or(FormatId::Json)
    }
}

impl ByteRead for PeekByteRead {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
        self.0.read(buf).map_err(IoError::from)
    }
}

pub(crate) enum InputSource {
    Random {
        reader: Arc<dyn ReadAt>,
        name: String,
        len: u64,
    },
    Stream {
        reader: PeekByteRead,
        name: String,
    },
}

impl InputSource {
    pub(crate) fn name(&self) -> &str {
        match self {
            Self::Random { name, .. } | Self::Stream { name, .. } => name,
        }
    }
    pub(crate) fn byte_len(&self) -> Option<u64> {
        match self {
            Self::Random { len, .. } => Some(*len),
            Self::Stream { .. } => None,
        }
    }
    pub(crate) fn detect_format(
        &mut self,
        explicit: Option<FormatId>,
        path: Option<&str>,
    ) -> FormatId {
        if let Some(f) = explicit.or_else(|| detect_format_from_path(path)) {
            return f;
        }
        match self {
            Self::Random { reader, len, .. } => {
                if let Some(s) = reader.as_slice() {
                    let n = s.len().min(DEFAULT_PEEK_BYTES);
                    return sniff_bytes_with_eof(&s[..n], (n as u64) >= *len)
                        .format
                        .unwrap_or(FormatId::Json);
                }
                let head = peek_read_at(reader.as_ref(), DEFAULT_PEEK_BYTES).unwrap_or_default();
                sniff_bytes_with_eof(&head, (head.len() as u64) >= *len)
                    .format
                    .unwrap_or(FormatId::Json)
            }
            Self::Stream { reader, .. } => reader.sniff_format(),
        }
    }
    pub(crate) fn read_all_bounded(self, max_memory: Option<usize>) -> Result<Vec<u8>, E> {
        let cap = max_memory.unwrap_or(usize::MAX);
        match self {
            Self::Random { reader, len, name } => {
                let n = usize::try_from(len)
                    .map_err(|_| E::rt_at(&name, "file exceeds addressable memory"))?;
                if n > cap {
                    return Err(E::runtime(format!(
                        "stury: {name}: input size ({n} bytes) exceeds --max-memory ({cap})"
                    )));
                }
                let mut buf = vec![0u8; n];
                if n > 0 {
                    reader
                        .read_exact_at(0, &mut buf)
                        .map_err(|e| io_use(&name, e))?;
                }
                Ok(buf)
            }
            Self::Stream { mut reader, name } => read_stream_bounded(&mut reader, &name, cap),
        }
    }
}

pub(crate) fn read_stream_bounded(
    r: &mut dyn ByteRead,
    name: &str,
    max_mem: usize,
) -> Result<Vec<u8>, E> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = r.read(&mut chunk).map_err(|e| map_stream_err(name, e))?;
        if n == 0 {
            return Ok(out);
        }
        if out.len().saturating_add(n) > max_mem {
            return Err(E::runtime(format!(
                "stury: {name}: input exceeds --max-memory ({max_mem} bytes)"
            )));
        }
        out.extend_from_slice(&chunk[..n]);
    }
}

pub(crate) fn open_input_bounded(
    path: Option<&str>,
    max_memory: Option<usize>,
    explicit_fmt: Option<FormatId>,
) -> Result<InputSource, E> {
    open_input_with_opts(path, max_memory, explicit_fmt, true)
}

pub(crate) fn open_input_raw(
    path: Option<&str>,
    max_memory: Option<usize>,
    explicit_fmt: Option<FormatId>,
) -> Result<InputSource, E> {
    open_input_with_opts(path, max_memory, explicit_fmt, false)
}

fn open_input_with_opts(
    path: Option<&str>,
    max_memory: Option<usize>,
    explicit_fmt: Option<FormatId>,
    transcode_text: bool,
) -> Result<InputSource, E> {
    let (std_r, name, p_opt): (Box<dyn Read + Send>, String, Option<&str>) =
        match path.filter(|&p| p != "-") {
            None => (Box::new(io::stdin()), "<stdin>".into(), None),
            Some(p) => {
                let file = File::open(p).map_err(|e| io_use(p, e))?;
                let meta = file.metadata().map_err(|e| io_use(p, e))?;
                if meta.is_file() {
                    let len = meta.len();
                    let ra: Arc<dyn ReadAt> =
                        Arc::new(FileReadAt::from_file(file).map_err(|e| io_use(p, e))?);
                    let mut hb = [0u8; 256];
                    let head = if let Some(s) = ra.as_slice() {
                        &s[..s.len().min(256)]
                    } else {
                        let n = (len as usize).min(256);
                        if n > 0 {
                            ra.read_exact_at(0, &mut hb[..n])
                                .map_err(|e| io_use(p, e))?;
                        }
                        &hb[..n]
                    };
                    let sn = sniff_bytes_with_eof(head, (head.len() as u64) >= len);
                    let bin = explicit_fmt
                        .or_else(|| detect_format_from_path(Some(p)))
                        .is_some_and(is_binary_output_format);
                    let comp = matches!(
                        sn.compression,
                        CompressionKind::Gzip | CompressionKind::Zstd | CompressionKind::Lz4
                    );
                    let needs_tx = transcode_text && !bin && map_tx_enc(sn.encoding).is_some();
                    if !comp && !needs_tx {
                        return Ok(InputSource::Random {
                            reader: ra,
                            name: p.into(),
                            len,
                        });
                    }
                    (
                        Box::new(ByteReadToStd(ReadAtByteRead::new(ra))),
                        p.into(),
                        Some(p),
                    )
                } else {
                    (Box::new(file), p.into(), Some(p))
                }
            }
        };
    let reader = wrap_stream_pipeline(
        std_r,
        &name,
        p_opt,
        explicit_fmt,
        max_memory,
        transcode_text,
    )?;
    Ok(InputSource::Stream { reader, name })
}

pub(crate) fn detect_format_from_path(path: Option<&str>) -> Option<FormatId> {
    let s = path.filter(|&p| p != "-")?;
    let raw = s.rsplit(['/', '\\']).next().unwrap_or(s);
    let fname = match raw.rsplit_once('.') {
        Some((stem, ext))
            if !stem.is_empty()
                && matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "gz" | "gzip" | "zst" | "zstd" | "lz4"
                ) =>
        {
            stem
        }
        _ => raw,
    };
    if fname == ".env" || fname.starts_with(".env.") {
        return Some(FormatId::Dotenv);
    }
    let (stem, ext) = fname.rsplit_once('.')?;
    if stem.is_empty() {
        return None;
    }
    match ext.to_ascii_lowercase().as_str() {
        "ndjson" | "jsonl" => Some(FormatId::Ndjson),
        "json" => Some(FormatId::Json),
        "csv" => Some(FormatId::Csv),
        "parquet" | "pq" => Some(FormatId::Parquet),
        "sty" | "styf" => Some(FormatId::Sty),
        _ => FormatId::from_extension(ext),
    }
}

pub(crate) fn peek_read_at(reader: &dyn ReadAt, max_bytes: usize) -> Result<Vec<u8>, IoError> {
    let n = reader.len().min(max_bytes as u64) as usize;
    let mut buf = vec![0u8; n];
    if n > 0 {
        reader.read_exact_at(0, &mut buf)?;
    }
    Ok(buf)
}

pub(crate) fn read_text_file(path: &str, max_memory: Option<usize>) -> Result<String, E> {
    let cap = max_memory.unwrap_or(usize::MAX);
    let bytes = if path == "-" {
        read_stream_bounded(&mut StdRead::new(io::stdin()), "<stdin>", cap)?
    } else {
        let f = File::open(path).map_err(|e| io_use(path, e))?;
        if let Ok(m) = f.metadata()
            && m.is_file()
            && !usize::try_from(m.len()).is_ok_and(|n| n <= cap)
        {
            return Err(E::runtime(format!(
                "stury: {path}: exceeds --max-memory ({cap} bytes)"
            )));
        }
        read_stream_bounded(&mut StdRead::new(f), path, cap)?
    };
    String::from_utf8(bytes).map_err(|_| io_use(path, "file is not valid UTF-8"))
}

fn strip_win_verbatim(s: String) -> String {
    if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        rest.to_owned()
    } else {
        s
    }
}

pub(crate) fn resolve_library_paths(raw_paths: &[String]) -> Vec<String> {
    let origin = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    raw_paths
        .iter()
        .map(|raw| {
            let exp = match (&origin, raw.strip_prefix("$ORIGIN")) {
                (Some(orig), Some(rest)) => {
                    let tail = rest.trim_start_matches(['/', '\\']);
                    let p = if tail.is_empty() {
                        orig.clone()
                    } else {
                        orig.join(tail)
                    };
                    p.to_string_lossy().into_owned()
                }
                _ => raw.clone(),
            };
            fs::canonicalize(&exp)
                .map(|p| strip_win_verbatim(p.to_string_lossy().into_owned()))
                .unwrap_or(exp)
        })
        .collect()
}

pub(crate) struct FsModuleLoader;
impl ModuleLoader for FsModuleLoader {
    fn load(&self, path: &str) -> Option<String> {
        fs::read_to_string(path).ok()
    }
}

pub(crate) fn write_in_place_atomic(path: &str, bytes: &[u8]) -> Result<(), E> {
    if path == "-" {
        return Err(E::usage(
            "stury: --in-place cannot be used with stdin ('-')",
        ));
    }
    let target = Path::new(path);
    let meta = fs::symlink_metadata(target).map_err(|e| io_use(path, e))?;
    if meta.file_type().is_symlink() {
        return Err(E::runtime(format!(
            "stury: --in-place refuses to overwrite symlink '{path}'"
        )));
    }
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let fname = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("stury");
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let mut tmp = None;
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!(".{fname}.stury.tmp.{pid}.{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(f) => {
                tmp = Some((cand, f));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(E::rt_at(path, e)),
        }
    }
    let Some((tp, mut tf)) = tmp else {
        return Err(E::rt_at(path, "failed to allocate temp file"));
    };
    let res = (|| -> io::Result<()> {
        tf.write_all(bytes)?;
        tf.flush()?;
        let _ = fs::set_permissions(&tp, meta.permissions());
        drop(tf);
        fs::rename(&tp, target)
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tp);
        return Err(E::rt_at(path, e));
    }
    Ok(())
}

#[cfg(unix)]
#[allow(unsafe_code)]
pub(crate) fn raise_sigpipe_and_exit() -> ! {
    const SIGPIPE: i32 = 13;
    type SigHandler = Option<unsafe extern "C" fn(i32)>;
    unsafe extern "C" {
        fn signal(sig: i32, handler: SigHandler) -> SigHandler;
        fn raise(sig: i32) -> i32;
    }
    // SAFETY: POSIX async-signal-safe libc calls linked into every Rust std Unix binary;
    // `None` has the C ABI representation of `SIG_DFL` (null function pointer).
    unsafe {
        signal(SIGPIPE, None);
        raise(SIGPIPE);
    }
    std::process::exit(141);
}

#[cfg(not(unix))]
pub(crate) fn raise_sigpipe_and_exit() -> ! {
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_win_verbatim_and_compression_suffix() {
        assert_eq!(
            strip_win_verbatim(r"\\?\C:\Users\dev\mods".into()),
            r"C:\Users\dev\mods"
        );
        assert_eq!(
            strip_win_verbatim(r"\\?\UNC\srv\share\mods".into()),
            r"\\srv\share\mods"
        );
        assert_eq!(strip_win_verbatim("/tmp/mods".into()), "/tmp/mods");
        assert_eq!(
            detect_format_from_path(Some("a.json.gz")),
            Some(FormatId::Json)
        );
        assert_eq!(
            detect_format_from_path(Some("a.ndjson.zst")),
            Some(FormatId::Ndjson)
        );
        assert_eq!(
            detect_format_from_path(Some("a.csv.lz4")),
            Some(FormatId::Csv)
        );
        assert_eq!(detect_format_from_path(Some("archive.gz")), None);
    }
}
