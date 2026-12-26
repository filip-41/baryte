//! Buffered stdout/file writer with lazy atomic `-o`, unified color policy,
//! `WriteOptions` construction, and compact scalar JSON formatting.

#![forbid(unsafe_code)]

use std::env;
use std::fs::File;
use std::io::{self, BufWriter, IsTerminal, Stdout, Write};
use std::path::Path;

use stury::formats::make_tree_writer;
use stury::host::{ByteWrite, IoError, StdWrite};
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags, FormatId, RecordFraming};
use stury::model::write::{FactsPolicy, WriteOptions};

use super::args::{CliFactsPolicy, CliOptions, ColorMode, OutputFormat};
use super::diag::{CliError, should_color_stdout};
use super::io::{AtomicFileWriter, is_binary_format, output_needs_atomic};

pub(crate) fn check_binary_stdout_tty(o: &CliOptions, out_f: FormatId) -> Result<(), CliError> {
    if is_binary_format(out_f)
        && o.output_file.is_none()
        && !o.in_place
        && !o.check
        && !o.diff_preview
        && !o.force
        && io::stdout().is_terminal()
    {
        return Err(CliError::usage(format!(
            "stury: refusing to write binary format '{}' directly to a terminal (use -o/--output FILE, pipe/redirect stdout, or pass --force)",
            out_f.name()
        )));
    }
    Ok(())
}

/// Resolves whether stdout document output should emit ANSI colors.
/// Always `false` for `--in-place`, `--check`, `--diff`, or `-o/--output FILE` (prevents TTY ANSI
/// corruption in rewritten files, false dirty status on `fmt --check`, and ANSI-corrupted diffs).
pub(crate) fn resolve_stdout_color(o: &CliOptions, raw: bool) -> bool {
    if o.in_place || o.check || o.diff_preview || o.output_file.is_some() {
        return false;
    }
    if raw && o.color == ColorMode::Auto {
        return false;
    }
    should_color_stdout(o.color)
}

/// Resolves whether unified diff preview lines (`+`/`-`/`@@`) on stdout should emit ANSI colors.
pub(crate) fn resolve_diff_color(o: &CliOptions) -> bool {
    o.output_file.is_none() && should_color_stdout(o.color)
}

enum ActiveFile {
    Direct(BufWriter<File>),
    Atomic(BufWriter<AtomicFileWriter>),
}

impl ActiveFile {
    fn write_bytes(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Direct(w) => w.write(buf),
            Self::Atomic(w) => w.write(buf),
        }
    }
    fn flush_inner(&mut self) -> io::Result<()> {
        match self {
            Self::Direct(w) => w.flush(),
            Self::Atomic(w) => w.flush(),
        }
    }
    fn finish(self) -> io::Result<()> {
        match self {
            Self::Direct(mut w) => w.flush(),
            Self::Atomic(mut w) => {
                w.flush()?;
                let mut inner = w
                    .into_inner()
                    .map_err(|e| io::Error::other(e.to_string()))?;
                inner.commit()
            }
        }
    }
}

struct LazyFile {
    path: String,
    atomic: bool,
    active: Option<ActiveFile>,
}

impl LazyFile {
    fn ensure_open(&mut self) -> io::Result<&mut ActiveFile> {
        if self.active.is_none() {
            let af = if self.atomic {
                let aw = AtomicFileWriter::create(&self.path, false)
                    .map_err(|e| io::Error::other(e.message))?;
                ActiveFile::Atomic(BufWriter::with_capacity(256 * 1024, aw))
            } else {
                let f = File::create(&self.path)?;
                ActiveFile::Direct(BufWriter::with_capacity(256 * 1024, f))
            };
            self.active = Some(af);
        }
        Ok(self.active.as_mut().unwrap())
    }
    fn commit(&mut self) -> io::Result<()> {
        if self.active.is_none() {
            let _ = self.ensure_open()?;
        }
        if let Some(af) = self.active.take() {
            af.finish()?;
        }
        Ok(())
    }
}

impl Write for LazyFile {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.ensure_open()?.write_bytes(buf)
    }
    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        match self.active.as_mut() {
            Some(af) => af.flush_inner(),
            None => Ok(()),
        }
    }
}

enum OutSink {
    Stdout(BufWriter<Stdout>),
    File(LazyFile),
}

impl Write for OutSink {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Stdout(w) => w.write(buf),
            Self::File(w) => w.write(buf),
        }
    }
    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Stdout(w) => w.flush(),
            Self::File(w) => w.flush(),
        }
    }
}

pub(crate) struct OutWriter {
    inner: StdWrite<OutSink>,
    flush_each: bool,
}

impl OutWriter {
    pub(crate) fn new(unbuffered: bool) -> Self {
        let tty = io::stdout().is_terminal();
        let inner = StdWrite::new(OutSink::Stdout(BufWriter::with_capacity(
            256 * 1024,
            io::stdout(),
        )));
        Self {
            inner,
            flush_each: unbuffered || tty,
        }
    }
    pub(crate) fn for_options(o: &CliOptions) -> Result<Self, CliError> {
        if let Some(ref path) = o.output_file {
            if path == "-" {
                return Ok(Self::new(o.unbuffered));
            }
            if let Some(parent) = Path::new(path)
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                && !parent.exists()
            {
                return Err(CliError::usage(format!(
                    "stury: {path}: parent directory does not exist"
                )));
            }
            let atomic = output_needs_atomic(path);
            return Ok(Self {
                inner: StdWrite::new(OutSink::File(LazyFile {
                    path: path.clone(),
                    atomic,
                    active: None,
                })),
                flush_each: o.unbuffered,
            });
        }
        Ok(Self::new(o.unbuffered))
    }
    #[inline]
    pub(crate) fn maybe_flush(&mut self) -> Result<(), IoError> {
        if self.flush_each {
            self.inner.flush()
        } else {
            Ok(())
        }
    }
    #[inline]
    pub(crate) fn flush_final(&mut self) -> Result<(), IoError> {
        match self.inner.get_mut() {
            OutSink::Stdout(w) => w.flush().map_err(IoError::from),
            OutSink::File(lf) => lf.commit().map_err(IoError::from),
        }
    }
}

impl ByteWrite for OutWriter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
        self.inner.write(buf)
    }
    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> Result<(), IoError> {
        self.inner.write_all(buf)
    }
    #[inline]
    fn flush(&mut self) -> Result<(), IoError> {
        self.inner.flush()
    }
}

pub(crate) fn build_write_options_for(o: &CliOptions, fmt: FormatId) -> WriteOptions {
    let raw = o.raw_output || matches!(o.to, Some(OutputFormat::Raw));
    let want_color = resolve_stdout_color(o, raw);
    // Keep `opts.color = false` for JSONC/JSON5 so `try_format_json_cst` stays active on TTY;
    // the CLI highlights those formats post-write via `highlight::maybe_highlight_output`.
    let color = want_color && !matches!(fmt, FormatId::Jsonc | FormatId::Json5);
    let framing = if o.arrow_stream && fmt == FormatId::ArrowIpc {
        Some(RecordFraming::Newline)
    } else {
        fmt.caps().default_framing
    };
    WriteOptions {
        indent: o.explicit_indent.filter(|&n| n >= 0).map_or(2, |n| n as u8),
        tab: o.tab,
        compact: o.compact || matches!(fmt, FormatId::Ndjson | FormatId::Rfc7464),
        sort_keys: o.sort_keys,
        ascii: o.ascii_output,
        raw_output: raw,
        join_output: o.join_output,
        nul_terminated: o.raw_output0,
        color,
        jq_colors: color.then(|| env::var("JQ_COLORS").ok()).flatten(),
        framing,
        delimiter: o.delimiter,
        write_header: !o.no_header,
        facts_policy: match o.facts_policy {
            CliFactsPolicy::Strict => FactsPolicy::Refuse,
            CliFactsPolicy::Preserve | CliFactsPolicy::Drop | CliFactsPolicy::Warn => {
                FactsPolicy::Drop
            }
        },
        binary_format: o.binary_format,
        show_tags: o.show_tags,
        ..Default::default()
    }
}

pub(crate) fn build_write_options(o: &CliOptions) -> (FormatId, WriteOptions) {
    let fmt = match o.to {
        Some(OutputFormat::Format(f)) => f,
        _ => FormatId::Json,
    };
    (fmt, build_write_options_for(o, fmt))
}

#[inline]
pub(crate) fn is_table_output(o: &CliOptions) -> bool {
    matches!(o.to, Some(OutputFormat::Table))
}

#[inline]
pub(crate) fn is_batch_only(f: FormatId) -> bool {
    let fl = f.caps().flags;
    fl.contains(CapFlags::WRITE_BATCH) && !fl.contains(CapFlags::WRITE_TREE)
}

/// Serializes any [`ScalarValue`] as compact single-line JSON (without trailing newline).
pub(crate) fn compact_json_scalar(v: &ScalarValue) -> String {
    let mut buf = Vec::new();
    let wo = WriteOptions {
        compact: true,
        ..Default::default()
    };
    if let Ok(mut w) = make_tree_writer(FormatId::Json, wo) {
        let _ = w.write_scalar(v, &mut buf);
    }
    String::from_utf8(buf)
        .unwrap_or_default()
        .trim_end_matches('\n')
        .to_owned()
}

/// Serializes any [`ScalarValue`] as pretty 2-space indented JSON ending with `\n`.
pub(crate) fn pretty_json_scalar(v: &ScalarValue) -> String {
    let mut buf = Vec::new();
    let wo = WriteOptions {
        indent: 2,
        compact: false,
        ..Default::default()
    };
    if let Ok(mut w) = make_tree_writer(FormatId::Json, wo) {
        let _ = w.write_scalar(v, &mut buf);
    }
    let mut s = String::from_utf8(buf).unwrap_or_default();
    if !s.ends_with('\n') {
        s.push('\n');
    }
    s
}
