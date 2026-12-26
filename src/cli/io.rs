//! CLI host I/O helpers: `LazyExecutor`, `FileReadAt` vs `PeekByteRead`, streaming
//! decompression/transcoding (`gzip`, `zstd`, `lz4`), format sniffing, `FsModuleLoader`,
//! `AtomicFileWriter` (for `--in-place` and lazy `-o`), and Unix `SIGPIPE` clean termination.

use std::env;
use std::fmt::Display;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use stury::formats::detect::{
    CompressionKind, DEFAULT_PEEK_BYTES, PeekReader, SniffResult, TextEncoding as DetectEncoding,
    sniff_bytes_with_eof,
};
use stury::host::{
    ByteRead, Executor, FileReadAt, InlineExecutor, IoError, ReadAt, ReadAtByteRead, StdRead,
    ThreadPoolExecutor,
};
use stury::io::compress::{DEFAULT_MAX_DECOMPRESSED_BYTES, Lz4FrameReader};
use stury::io::stream::{TextEncoding as StreamEncoding, TranscodingReader};
use stury::lang::jq::ModuleLoader;
use stury::model::format::FormatId;

use super::args::CliOptions;
use super::diag::CliError as E;

/// Inputs smaller than 256 KiB run inline with zero thread-pool spinup.
pub(crate) const INLINE_THRESHOLD_BYTES: u64 = 256 * 1024;

const OLE2_MAGIC: &[u8; 8] = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1";

pub(crate) fn is_binary_format(fmt: FormatId) -> bool {
    matches!(
        fmt,
        FormatId::Cbor
            | FormatId::MsgPack
            | FormatId::Parquet
            | FormatId::ArrowIpc
            | FormatId::Sty
            | FormatId::Xlsx
            | FormatId::Ods
    )
}

pub(crate) fn compression_name(c: CompressionKind) -> &'static str {
    match c {
        CompressionKind::None => "none",
        CompressionKind::Gzip => "gzip",
        CompressionKind::Zstd => "zstd",
        CompressionKind::Lz4 => "lz4",
        CompressionKind::Bzip2 => "bzip2",
        CompressionKind::Xz => "xz",
        CompressionKind::Brotli => "brotli",
    }
}

fn io_use(ctx: &str, e: impl Display) -> E {
    E::usage(format!("stury: {ctx}: {e}"))
}

pub(crate) fn map_stream_err(ctx: &str, e: IoError) -> E {
    if super::cancel::is_cancelled() {
        return super::cancel::cancelled_error();
    }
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

pub(crate) struct ByteReadToStd<R>(pub(crate) R);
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
    remaining: u64,
}
impl<R: Read> Read for LimitedRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let cap = usize::try_from(self.remaining)
            .unwrap_or(usize::MAX)
            .saturating_add(1)
            .min(buf.len());
        let n = self.inner.read(&mut buf[..cap])?;
        if n as u64 > self.remaining {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "decompressed input exceeds --max-memory limit",
            ));
        }
        self.remaining -= n as u64;
        Ok(n)
    }
}

#[cfg(all(feature = "io-zstd-c", not(target_family = "wasm")))]
struct ZstdErrMap<R>(R);
#[cfg(all(feature = "io-zstd-c", not(target_family = "wasm")))]
impl<R: Read> Read for ZstdErrMap<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf).map_err(|e| match e.kind() {
            io::ErrorKind::Other => io::Error::new(io::ErrorKind::InvalidData, e),
            _ => e,
        })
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
                    Err(e)
                        if e.kind() == io::ErrorKind::Interrupted
                            && !super::cancel::is_cancelled() =>
                    {
                        continue;
                    }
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
                    loop {
                        match self.inner.read(&mut self.buf) {
                            Ok(0) => {
                                self.eof = true;
                                break;
                            }
                            Ok(n) => {
                                (self.pos, self.len) = (0, n);
                                break;
                            }
                            Err(e)
                                if e.kind() == io::ErrorKind::Interrupted
                                    && !super::cancel::is_cancelled() =>
                            {
                                continue;
                            }
                            Err(e) => return Err(e),
                        }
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

fn check_unsupported_container(
    head: &[u8],
    sn: &SniffResult,
    name: &str,
    path: Option<&str>,
    explicit_fmt: Option<FormatId>,
    full_peek: bool,
) -> Result<(), E> {
    let path_fmt = explicit_fmt.or_else(|| detect_format_from_path(path));
    match sn.compression {
        CompressionKind::Bzip2 => {
            return Err(E::runtime(format!(
                "stury: {name}: bzip2 compression is not supported (decompress first, e.g. 'bzcat {name} | stury ...')"
            )));
        }
        CompressionKind::Xz => {
            return Err(E::runtime(format!(
                "stury: {name}: xz compression is not supported (decompress first, e.g. 'xzcat {name} | stury ...')"
            )));
        }
        CompressionKind::Brotli
            if path_fmt.is_none()
                && (path.is_some_and(|p| {
                    let l = p.to_ascii_lowercase();
                    l.ends_with(".br") || l.ends_with(".brotli")
                }) || head.len() >= 16) =>
        {
            return Err(E::runtime(format!(
                "stury: {name}: brotli compression is not supported (decompress first, e.g. 'brotli -dc {name} | stury ...')"
            )));
        }
        _ => {}
    }
    if full_peek
        && sn.is_zip
        && sn.format.is_none()
        && !matches!(path_fmt, Some(FormatId::Xlsx | FormatId::Ods))
    {
        return Err(E::runtime(format!(
            "stury: {name}: generic ZIP archive is not a supported document format (extract an entry or pass an .xlsx/.ods spreadsheet)"
        )));
    }
    if head.starts_with(OLE2_MAGIC) && path_fmt.is_none() {
        return Err(E::runtime(format!(
            "stury: {name}: legacy binary .xls (OLE2) format is not supported (convert to .xlsx or .csv first)"
        )));
    }
    Ok(())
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
            Err(e) if e.kind() == io::ErrorKind::Interrupted && !super::cancel::is_cancelled() => {}
            Err(e) => return Err(e),
        }
    }
    while !eof
        && head.len() < 16
        && (matches!(
            head.first(),
            Some(0x1F | 0x28 | 0x04 | 0x02 | 0x42 | 0xFD | 0x50 | 0xD0 | 0xFF | 0xFE | 0x00)
        ) || (head.len() >= 2 && (head[0] == 0 || head[1] == 0)))
    {
        match inner.read(&mut tmp[..(16 - head.len()).min(256)]) {
            Ok(0) => eof = true,
            Ok(n) => head.extend_from_slice(&tmp[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted && !super::cancel::is_cancelled() => {}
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
) -> Result<(PeekByteRead, CompressionKind, SniffResult), E> {
    let (mut head, mut eof, mut rest) =
        probe_head(inner).map_err(|e| map_stream_err(name, IoError::from(e)))?;
    let mut sniffed = sniff_bytes_with_eof(&head, eof);
    check_unsupported_container(&head, &sniffed, name, path, explicit_fmt, eof)?;
    let outer_comp = sniffed.compression;
    let mut cur: Box<dyn Read + Send> = Box::new(Cursor::new(head.clone()).chain(rest));
    if matches!(
        outer_comp,
        CompressionKind::Gzip | CompressionKind::Zstd | CompressionKind::Lz4
    ) {
        let mut decomp: Box<dyn Read + Send> = match outer_comp {
            #[cfg(all(feature = "io-gzip", not(target_family = "wasm")))]
            CompressionKind::Gzip => Box::new(GzipReader {
                inner: cur,
                inf: zlib_rs::Inflate::new(true, 16 + 15),
                buf: vec![0u8; 16 * 1024],
                pos: 0,
                len: 0,
                eof: false,
                done: false,
            }),
            #[cfg(all(feature = "io-zstd-c", not(target_family = "wasm")))]
            CompressionKind::Zstd => {
                let mut dec =
                    zstd::stream::read::Decoder::new(cur).map_err(|e| E::rt_at(name, e))?;
                dec.window_log_max(25).map_err(|e| E::rt_at(name, e))?;
                Box::new(ZstdErrMap(dec))
            }
            #[cfg(all(
                feature = "io-zstd",
                not(all(feature = "io-zstd-c", not(target_family = "wasm")))
            ))]
            CompressionKind::Zstd => Box::new(RuzstdAdapter(
                ruzstd::decoding::StreamingDecoder::new(RuzstdAdapter(cur))
                    .map_err(|_| E::rt_at(name, "corrupt zstd"))?,
            )),
            CompressionKind::Lz4 => {
                let r = Lz4FrameReader::new(StdRead::new(cur));
                let r = match max_memory {
                    Some(lim) => r.with_max_output_bytes(lim as u64),
                    None => r,
                };
                Box::new(ByteReadToStd(r))
            }
            c => {
                return Err(E::runtime(format!(
                    "stury: {name}: compression '{}' is not supported in this build",
                    compression_name(c)
                )));
            }
        };
        if let Some(lim) = max_memory {
            decomp = Box::new(LimitedRead {
                inner: decomp,
                remaining: lim as u64,
            });
        }
        (head, eof, rest) =
            probe_head(decomp).map_err(|e| map_stream_err(name, IoError::from(e)))?;
        sniffed = sniff_bytes_with_eof(&head, eof);
        check_unsupported_container(&head, &sniffed, name, path, explicit_fmt, eof)?;
        cur = Box::new(Cursor::new(head).chain(rest));
    }
    let bin_hint = explicit_fmt
        .or_else(|| detect_format_from_path(path))
        .is_some_and(is_binary_format);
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
    Ok((PeekByteRead(PeekReader::new(final_r)), outer_comp, sniffed))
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
    pub(crate) fn sniff_result(&mut self) -> Option<SniffResult> {
        self.0.sniff().ok()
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
        compression: CompressionKind,
        sniff: Option<SniffResult>,
    },
    Stream {
        reader: PeekByteRead,
        name: String,
        compression: CompressionKind,
        sniff: Option<SniffResult>,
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
    pub(crate) fn compression(&self) -> CompressionKind {
        match self {
            Self::Random { compression, .. } | Self::Stream { compression, .. } => *compression,
        }
    }
    pub(crate) fn sniff_info(&self) -> Option<&SniffResult> {
        match self {
            Self::Random { sniff, .. } | Self::Stream { sniff, .. } => sniff.as_ref(),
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
            Self::Random {
                reader, len, sniff, ..
            } => {
                let sn = if let Some(s) = reader.as_slice() {
                    let n = s.len().min(DEFAULT_PEEK_BYTES);
                    sniff_bytes_with_eof(&s[..n], (n as u64) >= *len)
                } else {
                    let head =
                        peek_read_at(reader.as_ref(), DEFAULT_PEEK_BYTES).unwrap_or_default();
                    sniff_bytes_with_eof(&head, (head.len() as u64) >= *len)
                };
                let f = sn.format.unwrap_or(FormatId::Json);
                *sniff = Some(sn);
                f
            }
            Self::Stream { reader, sniff, .. } => {
                if let Some(sn) = reader.sniff_result() {
                    let f = sn.format.unwrap_or(FormatId::Json);
                    *sniff = Some(sn);
                    f
                } else {
                    sniff
                        .as_ref()
                        .and_then(|s| s.format)
                        .unwrap_or(FormatId::Json)
                }
            }
        }
    }
    pub(crate) fn read_all_bounded(self, max_memory: Option<usize>) -> Result<Vec<u8>, E> {
        let cap = match (max_memory, self.compression()) {
            (Some(m), _) => m,
            (None, CompressionKind::None) => usize::MAX,
            (None, _) => DEFAULT_MAX_DECOMPRESSED_BYTES,
        };
        match self {
            Self::Random {
                reader, len, name, ..
            } => {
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
            Self::Stream {
                mut reader, name, ..
            } => read_stream_bounded(&mut reader, &name, cap),
        }
    }
}

pub(crate) fn refuse_compressed_in_place(src: &InputSource, o: &CliOptions) -> Result<(), E> {
    if o.in_place && src.compression() != CompressionKind::None {
        return Err(E::usage(format!(
            "stury: {}: --in-place is not supported on compressed files (use -o FILE)",
            src.name()
        )));
    }
    Ok(())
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
                    let full_sn = if sn.is_zip && (head.len() as u64) < len {
                        let big = peek_read_at(ra.as_ref(), DEFAULT_PEEK_BYTES).unwrap_or_default();
                        sniff_bytes_with_eof(&big, (big.len() as u64) >= len)
                    } else {
                        sn
                    };
                    check_unsupported_container(head, &full_sn, p, Some(p), explicit_fmt, true)?;
                    let bin = explicit_fmt
                        .or_else(|| detect_format_from_path(Some(p)))
                        .is_some_and(is_binary_format);
                    let comp = matches!(
                        full_sn.compression,
                        CompressionKind::Gzip | CompressionKind::Zstd | CompressionKind::Lz4
                    );
                    let needs_tx = transcode_text && !bin && map_tx_enc(full_sn.encoding).is_some();
                    if !comp && !needs_tx {
                        return Ok(InputSource::Random {
                            reader: ra,
                            name: p.into(),
                            len,
                            compression: CompressionKind::None,
                            sniff: Some(full_sn),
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
    let (reader, compression, sniff) = wrap_stream_pipeline(
        std_r,
        &name,
        p_opt,
        explicit_fmt,
        max_memory,
        transcode_text,
    )?;
    Ok(InputSource::Stream {
        reader,
        name,
        compression,
        sniff: Some(sniff),
    })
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

pub(crate) fn strip_win_verbatim(s: String) -> String {
    if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        rest.to_owned()
    } else {
        s
    }
}

pub(crate) fn strip_win_verbatim_path(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if s.starts_with(r"\\?\") {
        PathBuf::from(strip_win_verbatim(s.into_owned()))
    } else {
        p.to_path_buf()
    }
}

/// Normalizes `.` and `..` lexically without touching the filesystem.
pub(crate) fn lexical_clean(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut stack: Vec<Component<'_>> = Vec::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => match stack.last() {
                Some(Component::Normal(_)) => {
                    stack.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => stack.push(c),
            },
            other => stack.push(other),
        }
    }
    stack.iter().collect()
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

#[cfg(target_family = "wasm")]
#[inline]
const fn current_pid() -> u32 {
    0
}

#[cfg(not(target_family = "wasm"))]
#[inline]
fn current_pid() -> u32 {
    std::process::id()
}

/// Reusable atomic temp-file + rename writer shared by `--in-place` and lazy `-o/--output`.
/// Automatically deletes its temp file on drop if [`Self::commit`] was not called.
pub(crate) struct AtomicFileWriter {
    target: PathBuf,
    tmp_path: PathBuf,
    file: Option<File>,
    perms: Option<fs::Permissions>,
    committed: bool,
}

impl AtomicFileWriter {
    pub(crate) fn create(path: &str, refuse_symlink: bool) -> Result<Self, E> {
        let orig_target = PathBuf::from(path);
        let (target, perms) = match fs::symlink_metadata(&orig_target) {
            Ok(meta) if meta.file_type().is_symlink() => {
                if refuse_symlink {
                    return Err(E::runtime(format!(
                        "stury: --in-place refuses to overwrite symlink '{path}'"
                    )));
                }
                let resolved = fs::canonicalize(&orig_target).unwrap_or(orig_target);
                let target_perms = fs::metadata(&resolved).ok().map(|m| m.permissions());
                (resolved, target_perms)
            }
            Ok(meta) => (orig_target, Some(meta.permissions())),
            Err(e) if !refuse_symlink && e.kind() == io::ErrorKind::NotFound => (orig_target, None),
            Err(e) => return Err(io_use(path, e)),
        };
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let fname = target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("stury");
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let pid = current_pid();
        for _ in 0..64 {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let cand = parent.join(format!(".{fname}.stury.tmp.{pid}.{seq}"));
            match OpenOptions::new().write(true).create_new(true).open(&cand) {
                Ok(f) => {
                    return Ok(Self {
                        target,
                        tmp_path: cand,
                        file: Some(f),
                        perms,
                        committed: false,
                    });
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(E::rt_at(path, e)),
            }
        }
        Err(E::rt_at(path, "failed to allocate temp file"))
    }

    pub(crate) fn commit(&mut self) -> io::Result<()> {
        if self.committed {
            return Ok(());
        }
        if let Some(mut f) = self.file.take() {
            f.flush()?;
            drop(f);
        }
        if let Some(ref p) = self.perms {
            let _ = fs::set_permissions(&self.tmp_path, p.clone());
        }
        fs::rename(&self.tmp_path, &self.target)?;
        self.committed = true;
        Ok(())
    }
}

impl Write for AtomicFileWriter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self.file.as_mut() {
            Some(f) => f.write(buf),
            None => Err(io::Error::other("atomic writer already committed")),
        }
    }
    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        match self.file.as_mut() {
            Some(f) => f.flush(),
            None => Ok(()),
        }
    }
}

impl Drop for AtomicFileWriter {
    fn drop(&mut self) {
        if !self.committed {
            drop(self.file.take());
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

pub(crate) fn write_in_place_atomic(path: &str, bytes: &[u8]) -> Result<(), E> {
    if path == "-" {
        return Err(E::usage(
            "stury: --in-place cannot be used with stdin ('-')",
        ));
    }
    let mut w = AtomicFileWriter::create(path, true)?;
    w.write_all(bytes).map_err(|e| E::rt_at(path, e))?;
    w.commit().map_err(|e| E::rt_at(path, e))
}

/// Returns `true` when `out_path` refers to an existing regular file (following symlinks).
/// Non-regular targets (`/dev/null`, FIFOs, sockets) and non-existent paths write directly.
pub(crate) fn output_needs_atomic(out_path: &str) -> bool {
    fs::metadata(Path::new(out_path)).is_ok_and(|m| m.is_file())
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
