//! CLI host I/O helpers: `LazyExecutor`, `FileReadAt` vs `PeekByteRead`, format sniffing,
//! `FsModuleLoader`, atomic `--in-place` writer, and Unix `SIGPIPE` clean termination.

use std::env;
use std::fmt::Display;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use stury::formats::detect::{DEFAULT_PEEK_BYTES, PeekReader, sniff_bytes_with_eof};
use stury::host::{
    ByteRead, Executor, FileReadAt, InlineExecutor, IoError, ReadAt, StdRead, ThreadPoolExecutor,
};
use stury::lang::jq::ModuleLoader;
use stury::model::format::FormatId;

use super::diag::CliError as E;

/// Inputs smaller than 256 KiB run inline with zero thread-pool spinup.
pub(crate) const INLINE_THRESHOLD_BYTES: u64 = 256 * 1024;

fn io_use(ctx: &str, e: impl Display) -> E {
    E::usage(format!("stury: {ctx}: {e}"))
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
        let n = r.read(&mut chunk).map_err(|e| io_use(name, e))?;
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

pub(crate) fn open_input(path: Option<&str>) -> Result<InputSource, E> {
    let Some(p) = path.filter(|&p| p != "-") else {
        return Ok(InputSource::Stream {
            reader: PeekByteRead::new(io::stdin()),
            name: "<stdin>".into(),
        });
    };
    let file = File::open(p).map_err(|e| io_use(p, e))?;
    let meta = file.metadata().map_err(|e| io_use(p, e))?;
    if meta.is_file() {
        let reader = FileReadAt::from_file(file).map_err(|e| io_use(p, e))?;
        Ok(InputSource::Random {
            reader: Arc::new(reader),
            name: p.into(),
            len: meta.len(),
        })
    } else {
        Ok(InputSource::Stream {
            reader: PeekByteRead::new(file),
            name: p.into(),
        })
    }
}

pub(crate) fn detect_format_from_path(path: Option<&str>) -> Option<FormatId> {
    let s = path.filter(|&p| p != "-")?;
    let fname = s.rsplit(['/', '\\']).next().unwrap_or(s);
    if fname == ".env" || fname.starts_with(".env.") {
        return Some(FormatId::Dotenv);
    }
    let (stem, ext) = fname.rsplit_once('.')?;
    if stem.is_empty() {
        return None;
    }
    match ext {
        "ndjson" | "jsonl" => Some(FormatId::Ndjson),
        "json" => Some(FormatId::Json),
        "csv" => Some(FormatId::Csv),
        "parquet" | "pq" => Some(FormatId::Parquet),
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
                .map(|p| p.to_string_lossy().into_owned())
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
