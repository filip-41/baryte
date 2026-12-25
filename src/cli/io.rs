//! CLI host I/O helpers: `LazyExecutor` (`< 256 KiB` inline fast path), `FileReadAt::open` vs
//! streaming `StdRead` pipe abstraction, format magic detection, `FsModuleLoader` (`-L`),
//! atomic same-dir `--in-place` writer, and Unix `SIGPIPE` clean termination.

#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
use std::env;
#[cfg(any(feature = "cst", feature = "lang-jq", feature = "lang-sq"))]
use std::fs;
use std::fs::File;
#[cfg(feature = "cst")]
use std::fs::OpenOptions;
use std::io;
#[cfg(feature = "cst")]
use std::io::Write;
use std::path::Path;
#[cfg(feature = "cst")]
use std::path::PathBuf;
#[cfg(feature = "cst")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use stury::host::{
    ByteRead, Executor, FileReadAt, InlineExecutor, IoError, ReadAt, StdRead, ThreadPoolExecutor,
};
#[cfg(feature = "lang-jq")]
use stury::lang::jq::ModuleLoader;
use stury::model::format::FormatId;

use super::diag::CliError;

/// Inputs smaller than 256 KiB run inline with zero thread-pool spinup.
pub(crate) const INLINE_THRESHOLD_BYTES: u64 = 256 * 1024;

/// Lazily initialized worker-pool [`Executor`] avoiding thread creation on tiny/serial runs.
pub(crate) struct LazyExecutor {
    max_threads: usize,
    pool: OnceLock<ThreadPoolExecutor>,
}

impl LazyExecutor {
    pub(crate) fn new(threads: Option<usize>) -> Self {
        let max_threads = threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
        });
        Self {
            max_threads: max_threads.max(1),
            pool: OnceLock::new(),
        }
    }

    /// Selects `&InlineExecutor` for `--threads 1` or inputs `< 256 KiB`, else `self`.
    pub(crate) fn select(&self, input_bytes: Option<u64>) -> &dyn Executor {
        if self.max_threads <= 1 || input_bytes.is_some_and(|len| len < INLINE_THRESHOLD_BYTES) {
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

/// Unified input source keeping random-access files (`ReadAt`) distinct from sequential pipes
/// (`ByteRead`) so Parquet/CSV/NDJSON files NEVER load eagerly into RAM.
pub(crate) enum InputSource {
    Random {
        reader: Arc<dyn ReadAt>,
        name: String,
        len: u64,
    },
    Stream {
        reader: Box<dyn ByteRead>,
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

    /// Reads the full source into a bounded buffer (used only for single-document formats such as
    /// JSON/JSONC/JSON5/YAML/XML or raw-slurp mode).
    pub(crate) fn read_all_bounded(self, max_memory: Option<usize>) -> Result<Vec<u8>, CliError> {
        let cap = max_memory.unwrap_or(usize::MAX);
        match self {
            Self::Random { reader, len, name } => {
                let len_usize = usize::try_from(len).map_err(|_| {
                    CliError::runtime(format!("stury: {name}: file exceeds addressable memory"))
                })?;
                if len_usize > cap {
                    return Err(CliError::runtime(format!(
                        "stury: {name}: input size ({len_usize} bytes) exceeds --max-memory ({cap})"
                    )));
                }
                let mut buf = vec![0u8; len_usize];
                if len_usize > 0 {
                    reader.read_exact_at(0, &mut buf).map_err(|e| {
                        CliError::usage(format!("stury: cannot read '{name}': {e}"))
                    })?;
                }
                Ok(buf)
            }
            Self::Stream {
                mut reader, name, ..
            } => read_stream_bounded(&mut *reader, &name, cap),
        }
    }
}

pub(crate) fn read_stream_bounded(
    reader: &mut dyn ByteRead,
    name: &str,
    max_memory: usize,
) -> Result<Vec<u8>, CliError> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = reader
            .read(&mut chunk)
            .map_err(|e| CliError::usage(format!("stury: cannot read '{name}': {e}")))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_memory {
            return Err(CliError::runtime(format!(
                "stury: {name}: input exceeds --max-memory ({max_memory} bytes)"
            )));
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

/// Opens a file path (`None` or `"-"` -> stdin pipe; regular file -> `FileReadAt`; FIFO/device ->
/// `StdRead` stream).
pub(crate) fn open_input(path: Option<&str>) -> Result<InputSource, CliError> {
    let Some(p) = path.filter(|&p| p != "-") else {
        return Ok(InputSource::Stream {
            reader: Box::new(StdRead::new(io::stdin())),
            name: String::from("<stdin>"),
        });
    };
    let file = File::open(p).map_err(|e| CliError::usage(format!("stury: {p}: {e}")))?;
    let meta = file
        .metadata()
        .map_err(|e| CliError::usage(format!("stury: {p}: {e}")))?;
    if meta.is_file() {
        let len = meta.len();
        let reader =
            FileReadAt::from_file(file).map_err(|e| CliError::usage(format!("stury: {p}: {e}")))?;
        Ok(InputSource::Random {
            reader: Arc::new(reader),
            name: String::from(p),
            len,
        })
    } else {
        Ok(InputSource::Stream {
            reader: Box::new(StdRead::new(file)),
            name: String::from(p),
        })
    }
}

/// Probes leading bytes (up to 8 KiB) to infer format when neither `--from` nor extension specifies one.
pub(crate) fn detect_format(
    explicit: Option<FormatId>,
    path: Option<&str>,
    head: &[u8],
) -> FormatId {
    if let Some(f) = explicit {
        return f;
    }
    if let Some(p) = path.filter(|&p| p != "-")
        && let Some(ext) = Path::new(p).extension().and_then(|e| e.to_str())
        && let Some(fmt) = FormatId::from_extension(ext)
    {
        return fmt;
    }
    sniff_magic(head)
}

pub(crate) fn sniff_magic(head: &[u8]) -> FormatId {
    if head.starts_with(b"PAR1") {
        return FormatId::Parquet;
    }
    if head.starts_with(&[0x1E]) {
        return FormatId::Rfc7464;
    }
    let body = head.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(head);
    let trimmed = body
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&[][..], |i| &body[i..]);
    if trimmed.starts_with(b"<") {
        return FormatId::Xml;
    }
    FormatId::Json
}

/// Reads up to `max_bytes` from a `ReadAt` for magic sniffing without loading the file.
pub(crate) fn peek_read_at(reader: &dyn ReadAt, max_bytes: usize) -> Result<Vec<u8>, IoError> {
    let n = (reader.len().min(max_bytes as u64)) as usize;
    let mut buf = vec![0u8; n];
    if n > 0 {
        reader.read_exact_at(0, &mut buf)?;
    }
    Ok(buf)
}

/// Reads a UTF-8 file (or stdin when `path == "-"`) for `-f` or `--rawfile`, strictly bounded
/// by `max_memory` before buffering unbounded input.
pub(crate) fn read_text_file(path: &str, max_memory: Option<usize>) -> Result<String, CliError> {
    let cap = max_memory.unwrap_or(usize::MAX);
    let bytes = if path == "-" {
        let mut r = StdRead::new(io::stdin());
        read_stream_bounded(&mut r, "<stdin>", cap)?
    } else {
        let f = File::open(path).map_err(|e| CliError::usage(format!("stury: {path}: {e}")))?;
        if let Ok(meta) = f.metadata()
            && meta.is_file()
            && !usize::try_from(meta.len()).is_ok_and(|len| len <= cap)
        {
            return Err(CliError::runtime(format!(
                "stury: {path}: exceeds --max-memory ({cap} bytes)"
            )));
        }
        let mut r = StdRead::new(f);
        read_stream_bounded(&mut r, path, cap)?
    };
    String::from_utf8(bytes)
        .map_err(|_| CliError::usage(format!("stury: {path}: file is not valid UTF-8")))
}

/// Resolves `-L` search paths, expanding `$ORIGIN` to the executable directory.
#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
pub(crate) fn resolve_library_paths(raw_paths: &[String]) -> Vec<String> {
    let origin = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let mut out = Vec::with_capacity(raw_paths.len());
    for raw in raw_paths {
        let expanded = if let Some(ref orig) = origin
            && let Some(rest) = raw.strip_prefix("$ORIGIN")
        {
            let tail = rest.trim_start_matches(['/', '\\']);
            if tail.is_empty() {
                orig.to_string_lossy().into_owned()
            } else {
                orig.join(tail).to_string_lossy().into_owned()
            }
        } else {
            raw.clone()
        };
        let canon = fs::canonicalize(&expanded)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or(expanded);
        out.push(canon);
    }
    out
}

/// Filesystem-backed [`ModuleLoader`] wired to `-L` search directories.
#[cfg(feature = "lang-jq")]
pub(crate) struct FsModuleLoader;

#[cfg(feature = "lang-jq")]
impl ModuleLoader for FsModuleLoader {
    fn load(&self, path: &str) -> Option<String> {
        fs::read_to_string(path).ok()
    }
}

/// Atomically rewrites `path` via a same-directory temporary file + rename.
/// Refuses stdin (`"-"`) and symbolic links.
#[cfg(feature = "cst")]
pub(crate) fn write_in_place_atomic(path: &str, bytes: &[u8]) -> Result<(), CliError> {
    if path == "-" {
        return Err(CliError::usage(
            "stury: --in-place cannot be used with stdin ('-')",
        ));
    }
    let target = Path::new(path);
    let meta =
        fs::symlink_metadata(target).map_err(|e| CliError::usage(format!("stury: {path}: {e}")))?;
    if meta.file_type().is_symlink() {
        return Err(CliError::runtime(format!(
            "stury: --in-place refuses to overwrite symlink '{path}'"
        )));
    }
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("stury");
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let mut tmp_path: Option<PathBuf> = None;
    let mut tmp_file: Option<File> = None;
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = parent.join(format!(".{fname}.stury.tmp.{pid}.{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(f) => {
                tmp_path = Some(cand);
                tmp_file = Some(f);
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(CliError::runtime(format!(
                    "stury: cannot create temp file for '{path}': {e}"
                )));
            }
        }
    }
    let (tmp_path, mut tmp_file) = match (tmp_path, tmp_file) {
        (Some(p), Some(f)) => (p, f),
        _ => {
            return Err(CliError::runtime(format!(
                "stury: failed to allocate unique temporary file for '{path}'"
            )));
        }
    };

    let write_res = (|| -> io::Result<()> {
        tmp_file.write_all(bytes)?;
        tmp_file.flush()?;
        let _ = fs::set_permissions(&tmp_path, meta.permissions());
        drop(tmp_file);
        fs::rename(&tmp_path, target)?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(CliError::runtime(format!(
            "stury: failed to write '{path}': {e}"
        )));
    }
    Ok(())
}

/// Terminates the process cleanly with `SIGPIPE` on Unix (producing shell exit status `141` and
/// `ExitStatusExt::signal() == Some(13)` with zero stderr spam).
#[cfg(unix)]
pub(crate) fn raise_sigpipe_and_exit() -> ! {
    const SIGPIPE: i32 = 13;
    const SIG_DFL: usize = 0;
    unsafe extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn raise(sig: i32) -> i32;
    }
    // SAFETY: `signal(SIGPIPE, SIG_DFL)` and `raise(SIGPIPE)` are POSIX async-signal-safe libc
    // functions already linked into every Rust `std` Unix binary.
    unsafe {
        signal(SIGPIPE, SIG_DFL);
        raise(SIGPIPE);
    }
    std::process::exit(141);
}

#[cfg(not(unix))]
pub(crate) fn raise_sigpipe_and_exit() -> ! {
    std::process::exit(0);
}
