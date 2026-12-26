//! Buffered stdout/file writer with lazy atomic `-o`, unified color policy, lightweight CLI
//! syntax highlighting, aligned `--table` sinks, and `DisplaySuffix::Table` support.

#![forbid(unsafe_code)]

use std::env;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, BufWriter, IsTerminal, Stdout, Write};
use std::path::Path;

use stury::engine::nav::{NavResult, NavValue, extract_display_node};
use stury::engine::vm::{
    ValueHandle, ValueTag, VmStore, handle_to_scalar, write_handle_json_checked,
};
use stury::engine::{BatchSink, EngineError, WriterBatchSink};
use stury::formats::{make_batch_writer, make_tree_writer};
use stury::host::{ByteWrite, InlineExecutor, IoError, NeverCancel, StdWrite};
use stury::ir::nav::DisplaySuffix;
use stury::lang::sql::TableSchema;
use stury::model::columnar::{LogicalType, OwnedBatch, ScalarValue};
use stury::model::format::{CapFlags, FormatId, RecordFraming};
use stury::model::write::{FactsPolicy, FormatBatchWriter, FormatWriter, WriteError, WriteOptions};
use stury::model::{NodeKind, NodeRole, TreeTape, node_flags};
use stury::ops::query::{BatchTableSource, TableSource};

use super::args::{CliFactsPolicy, CliOptions, ColorMode, OutputFormat};
use super::diag::{CliError, should_color_stdout};
use super::io::{AtomicFileWriter, is_binary_format, output_needs_atomic};
use super::table::{TableRenderer, write_scalars_as_display_table};

pub(crate) fn is_binary_output_format(fmt: FormatId) -> bool {
    is_binary_format(fmt)
}

pub(crate) fn check_binary_stdout_tty(o: &CliOptions, out_f: FormatId) -> Result<(), CliError> {
    if is_binary_output_format(out_f)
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

/// Resolves whether stdout should emit ANSI colors.
/// Always `false` for `--in-place`, `--check`, or `-o/--output FILE` (prevents TTY ANSI
/// corruption in rewritten files and false dirty status on `fmt --check`).
pub(crate) fn resolve_stdout_color(o: &CliOptions, raw: bool) -> bool {
    if o.in_place || o.check || o.output_file.is_some() {
        return false;
    }
    if raw && o.color == ColorMode::Auto {
        return false;
    }
    should_color_stdout(o.color)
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
            let atomic = output_needs_atomic(path, &o.files);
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
    // the CLI highlights those formats post-write via `highlight_cli_output`.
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

#[inline]
fn is_truthy(v: &ScalarValue) -> bool {
    !matches!(v, ScalarValue::Null | ScalarValue::Bool(false))
}

// ============================================================================
// Lightweight CLI Syntax Highlighter (TTY / -C only, post-writer/CST)
// ============================================================================

/// Highlights structured text formats (`YAML`, `TOML`, `XML`, `HTML`, `HCL`, `INI`, `Dotenv`,
/// `Properties`, `JSONC`, `JSON5`) on TTY/`-C` stdout without touching format writers.
pub(crate) fn maybe_highlight_output(
    o: &CliOptions,
    fmt: FormatId,
    bytes: &[u8],
) -> Option<Vec<u8>> {
    if !resolve_stdout_color(o, false) {
        return None;
    }
    if !matches!(
        fmt,
        FormatId::Yaml
            | FormatId::Toml
            | FormatId::Xml
            | FormatId::Html
            | FormatId::Hcl
            | FormatId::Ini
            | FormatId::Dotenv
            | FormatId::Properties
            | FormatId::Jsonc
            | FormatId::Json5
    ) {
        return None;
    }
    let text = core::str::from_utf8(bytes).ok()?;
    let mut out = String::with_capacity(text.len() + text.len() / 4);
    match fmt {
        FormatId::Xml | FormatId::Html => highlight_markup(text, &mut out),
        FormatId::Jsonc | FormatId::Json5 => highlight_json_like(text, &mut out),
        FormatId::Yaml => highlight_kv_lines(text, b':', b'#', false, &mut out),
        FormatId::Toml
        | FormatId::Hcl
        | FormatId::Ini
        | FormatId::Dotenv
        | FormatId::Properties => {
            highlight_kv_lines(text, b'=', b'#', true, &mut out);
        }
        _ => return None,
    }
    Some(out.into_bytes())
}

fn highlight_scalar_val(v: &str, out: &mut String) {
    let t = v.trim();
    if t.is_empty() {
        out.push_str(v);
        return;
    }
    let lead_len = v.len() - v.trim_start().len();
    out.push_str(&v[..lead_len]);
    let rest = &v[lead_len..];
    let code = if rest.starts_with('"') || rest.starts_with('\'') {
        "\x1b[32m"
    } else if matches!(rest, "true" | "false" | "True" | "False") {
        "\x1b[35m"
    } else if matches!(rest, "null" | "~" | "Null" | "NULL") {
        "\x1b[2m"
    } else if rest
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_digit() || b == b'-')
        && rest
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'_'))
    {
        "\x1b[33m"
    } else {
        ""
    };
    if code.is_empty() {
        out.push_str(rest);
    } else {
        let _ = write!(out, "{code}{rest}\x1b[0m");
    }
}

fn find_unquoted_comment(line: &str, comment_b: u8) -> Option<usize> {
    let (mut q, mut esc) = (0u8, false);
    for (i, &b) in line.as_bytes().iter().enumerate() {
        if q != 0 {
            if esc {
                esc = false;
            } else if b == b'\\' && q == b'"' {
                esc = true;
            } else if b == q {
                q = 0;
            }
        } else if b == b'"' || b == b'\'' {
            q = b;
        } else if b == comment_b && (i == 0 || line.as_bytes()[i - 1].is_ascii_whitespace()) {
            return Some(i);
        }
    }
    None
}

fn highlight_kv_lines(text: &str, sep: u8, comment_b: u8, section_headers: bool, out: &mut String) {
    for seg in text.split_inclusive('\n') {
        let (line, nl) = match seg.strip_suffix('\n') {
            Some(l) => (l, "\n"),
            None => (seg, ""),
        };
        let trimmed = line.trim_start();
        if trimmed.starts_with(comment_b as char)
            || (section_headers && trimmed.starts_with(';'))
            || trimmed.starts_with("//")
        {
            let _ = write!(out, "\x1b[2m{line}\x1b[0m{nl}");
            continue;
        }
        if section_headers && trimmed.starts_with('[') && trimmed.ends_with(']') {
            let _ = write!(out, "\x1b[1;34m{line}\x1b[0m{nl}");
            continue;
        }
        let (code, comment) = match find_unquoted_comment(line, comment_b) {
            Some(ci) => (&line[..ci], Some(&line[ci..])),
            None => (line, None),
        };
        if let Some(pos) = code.find(sep as char) {
            let (lhs, rhs) = (&code[..pos], &code[pos + 1..]);
            let lead = lhs.len() - lhs.trim_start().len();
            out.push_str(&lhs[..lead]);
            let _ = write!(out, "\x1b[36m{}\x1b[0m{}", &lhs[lead..], sep as char);
            highlight_scalar_val(rhs, out);
        } else {
            out.push_str(code);
        }
        if let Some(c) = comment {
            let _ = write!(out, "\x1b[2m{c}\x1b[0m");
        }
        out.push_str(nl);
    }
}

fn highlight_markup(text: &str, out: &mut String) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"<!--") {
            let end = text[i + 4..]
                .find("-->")
                .map_or(bytes.len(), |r| i + 4 + r + 3);
            let _ = write!(out, "\x1b[2m{}\x1b[0m", &text[i..end]);
            i = end;
        } else if bytes[i] == b'<' {
            let end = text[i..].find('>').map_or(bytes.len(), |r| i + r + 1);
            let tag = &text[i..end];
            if let Some(sp) = tag.find(|c: char| c.is_ascii_whitespace()) {
                let _ = write!(out, "\x1b[34m{}\x1b[0m", &tag[..sp]);
                let mut rest = &tag[sp..];
                while let Some(eq) = rest.find('=') {
                    let _ = write!(out, "\x1b[36m{}\x1b[0m=", &rest[..eq]);
                    rest = &rest[eq + 1..];
                    if let Some(q @ ('"' | '\'')) = rest.chars().next()
                        && let Some(qe) = rest[1..].find(q)
                    {
                        let _ = write!(out, "\x1b[32m{}\x1b[0m", &rest[..qe + 2]);
                        rest = &rest[qe + 2..];
                    }
                }
                let _ = write!(out, "\x1b[34m{rest}\x1b[0m");
            } else {
                let _ = write!(out, "\x1b[34m{tag}\x1b[0m");
            }
            i = end;
        } else {
            let next = text[i..].find('<').map_or(bytes.len(), |r| i + r);
            out.push_str(&text[i..next]);
            i = next;
        }
    }
}

fn highlight_json_like(text: &str, out: &mut String) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"//") {
            let end = memchr::memchr(b'\n', &bytes[i..]).map_or(bytes.len(), |r| i + r);
            let _ = write!(out, "\x1b[2m{}\x1b[0m", &text[i..end]);
            i = end;
        } else if bytes[i..].starts_with(b"/*") {
            let end = text[i + 2..]
                .find("*/")
                .map_or(bytes.len(), |r| i + 2 + r + 2);
            let _ = write!(out, "\x1b[2m{}\x1b[0m", &text[i..end]);
            i = end;
        } else if bytes[i] == b'"' || bytes[i] == b'\'' {
            let q = bytes[i];
            let mut j = i + 1;
            while j < bytes.len() {
                if bytes[j] == b'\\' {
                    j = (j + 2).min(bytes.len());
                } else if bytes[j] == q {
                    j += 1;
                    break;
                } else {
                    j += 1;
                }
            }
            let after = bytes[j..]
                .iter()
                .position(|b| !b.is_ascii_whitespace())
                .and_then(|p| bytes.get(j + p).copied());
            let code = if after == Some(b':') {
                "\x1b[1;34m"
            } else {
                "\x1b[32m"
            };
            let _ = write!(out, "{code}{}\x1b[0m", &text[i..j]);
            i = j;
        } else if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' || bytes[i] == b'$' {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'$')
            {
                j += 1;
            }
            let word = &text[i..j];
            let after = bytes[j..]
                .iter()
                .position(|b| !b.is_ascii_whitespace())
                .and_then(|p| bytes.get(j + p).copied());
            if after == Some(b':') {
                let _ = write!(out, "\x1b[1;34m{word}\x1b[0m");
            } else if matches!(word, "true" | "false") {
                let _ = write!(out, "\x1b[35m{word}\x1b[0m");
            } else if word == "null" {
                let _ = write!(out, "\x1b[2m{word}\x1b[0m");
            } else {
                out.push_str(word);
            }
            i = j;
        } else if bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_hexdigit()
                    || matches!(bytes[j], b'.' | b'+' | b'-' | b'e' | b'E' | b'x' | b'X'))
            {
                j += 1;
            }
            let _ = write!(out, "\x1b[33m{}\x1b[0m", &text[i..j]);
            i = j;
        } else {
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
}

// ============================================================================
// Unified HandleFormatter, Nav Rendering, SqValueSink, and CliBatchSink
// ============================================================================

pub(crate) struct HandleFormatter {
    format: FormatId,
    opts: WriteOptions,
    writer: Option<Box<dyn FormatWriter>>,
    tabular: Option<Vec<ScalarValue>>,
    display_table: bool,
    table_color: bool,
    fast: bool,
    scratch: String,
    tmp: Vec<u8>,
}

impl HandleFormatter {
    pub(crate) fn new(
        format: FormatId,
        opts: WriteOptions,
        display_table: bool,
        table_color: bool,
    ) -> Result<Self, WriteError> {
        if display_table {
            return Ok(Self {
                format,
                opts,
                writer: None,
                tabular: Some(Vec::new()),
                display_table: true,
                table_color,
                fast: false,
                scratch: String::new(),
                tmp: Vec::new(),
            });
        }
        let is_j = matches!(
            format,
            FormatId::Json | FormatId::Ndjson | FormatId::Rfc7464
        );
        let fast = is_j && opts.compact && !opts.sort_keys && !opts.ascii && !opts.color;
        let (writer, tabular) = if is_batch_only(format) {
            let _ = make_batch_writer(format, opts.clone())?;
            (None, Some(Vec::new()))
        } else {
            (Some(make_tree_writer(format, opts.clone())?), None)
        };
        Ok(Self {
            format,
            opts,
            writer,
            tabular,
            display_table: false,
            table_color,
            fast,
            scratch: String::new(),
            tmp: Vec::new(),
        })
    }

    pub(crate) fn emit(
        &mut self,
        h: ValueHandle,
        st: &VmStore<'_>,
        out: &mut OutWriter,
    ) -> Result<(), WriteError> {
        if let Some(ref mut rows) = self.tabular {
            rows.push(handle_to_scalar(h, st));
            return Ok(());
        }
        if self.fast {
            if self.format == FormatId::Rfc7464 {
                out.write_all(&[0x1E])?;
            }
            if !self.try_raw(h, st, out)? {
                self.scratch.clear();
                write_handle_json_checked(h, st, &mut self.scratch, usize::MAX, usize::MAX, None)
                    .map_err(|_| WriteError::UnsupportedValue("JSON serialization failed"))?;
                out.write_all(self.scratch.as_bytes())?;
            }
            if self.opts.nul_terminated {
                out.write_all(&[0])?;
            } else if !self.opts.join_output {
                out.write_all(b"\n")?;
            }
            return out.maybe_flush().map_err(WriteError::Io);
        }
        let w = self.writer.as_mut().unwrap();
        let is_j = matches!(
            self.format,
            FormatId::Json | FormatId::Ndjson | FormatId::Rfc7464
        );
        if let Some((tid, nidx)) = h.as_tree_node()
            && let Some(tape) = st.tape(tid)
        {
            if nidx == 0 {
                w.write_tree(tape, None, out)?;
            } else if is_j {
                stury::model::write::write_tape_json_at(tape, nidx as usize, &self.opts, out)?;
            } else {
                w.write_scalar(&tape.to_scalar(nidx as usize), out)?;
            }
        } else {
            w.write_scalar(&handle_to_scalar(h, st), out)?;
        }
        out.maybe_flush().map_err(WriteError::Io)
    }

    pub(crate) fn finish(&mut self, out: &mut OutWriter) -> Result<(), WriteError> {
        if let Some(rows) = self.tabular.take() {
            if self.display_table {
                return write_scalars_as_display_table(
                    &rows,
                    self.opts.sort_keys,
                    self.table_color,
                    out,
                )
                .map_err(WriteError::Io);
            }
            return write_scalars_as_table(self.format, self.opts.clone(), rows, out);
        }
        if let Some(ref mut w) = self.writer {
            let _ = w.finish(out)?;
        }
        Ok(())
    }

    fn try_raw(
        &mut self,
        h: ValueHandle,
        st: &VmStore<'_>,
        out: &mut OutWriter,
    ) -> Result<bool, WriteError> {
        if !self.opts.raw_output {
            return Ok(false);
        }
        let raw = if matches!(h.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
            st.str_bytes(&h)
        } else if let Some((tid, idx)) = h.as_tree_node() {
            if let Some(tape) = st.tape(tid) {
                let Some(&n) = tape.nodes().get(idx as usize) else {
                    return Ok(false);
                };
                if n.kind() != Some(stury::model::NodeKind::String) {
                    return Ok(false);
                }
                if (n.flags() & stury::model::node_flags::NEEDS_DECODE) == 0 {
                    tape.raw_bytes(n).unwrap_or(&[])
                } else {
                    self.tmp.clear();
                    let _ = tape.decode_string(n, &mut self.tmp);
                    &self.tmp
                }
            } else if let ScalarValue::Utf8(s) = handle_to_scalar(h, st) {
                self.tmp.clear();
                self.tmp.extend_from_slice(s.as_bytes());
                &self.tmp
            } else {
                return Ok(false);
            }
        } else {
            return Ok(false);
        };
        if self.opts.nul_terminated && raw.contains(&0) {
            return Err(WriteError::UnsupportedValue(
                "string contains NUL under --raw-output0",
            ));
        }
        out.write_all(raw)?;
        Ok(true)
    }
}

pub(crate) fn write_nav_result_to_sink(
    res: &NavResult,
    tape: &TreeTape<'_>,
    fmt: FormatId,
    opts: &WriteOptions,
    sink: &mut SqValueSink,
    out: &mut OutWriter,
) -> Result<(u64, Option<bool>), WriteError> {
    if matches!(sink, SqValueSink::Tree(_)) {
        return write_nav_result(res, tape, fmt, opts, out);
    }
    let handles = match &res.value {
        NavValue::NodeSet(h) => h,
        scalar => {
            let (sc, b) = match scalar {
                NavValue::Boolean(b) => (ScalarValue::Bool(*b), *b),
                NavValue::Number(n) => (ScalarValue::Float64(*n), true),
                NavValue::String(s) => (ScalarValue::Utf8(s.clone()), true),
                NavValue::NodeSet(_) => unreachable!(),
            };
            let (mut em, mut tr) = (0u64, None);
            sink.emit_values(&[sc], out, &mut em, &mut tr)?;
            return Ok((em, Some(b)));
        }
    };
    let (mut em, mut tr, mut sc) = (0u64, None, Vec::new());
    for &h in handles {
        let idx = h as usize;
        if idx >= tape.nodes().len() {
            continue;
        }
        if res.display_suffix == DisplaySuffix::Table {
            if let Some(ScalarValue::List(rows)) =
                extract_display_node(tape, idx, &DisplaySuffix::Table)
            {
                sink.emit_values(&rows, out, &mut em, &mut tr)?;
            }
            continue;
        }
        let val = match &res.display_suffix {
            DisplaySuffix::Text => ScalarValue::Utf8(elem_text(tape, idx)),
            DisplaySuffix::Attr(name) => {
                let Some(v) = elem_attrs(tape, idx, &mut sc)
                    .and_then(|e| e.1.into_iter().find(|(k, _)| k == name).map(|(_, v)| v))
                else {
                    continue;
                };
                ScalarValue::Utf8(v)
            }
            DisplaySuffix::Html => ScalarValue::Utf8(elem_xml(tape, idx, &mut sc)),
            DisplaySuffix::Json => elem_pup(tape, idx, &mut sc),
            DisplaySuffix::Table => unreachable!(),
            DisplaySuffix::Default => {
                let n = tape.nodes()[idx];
                if opts.raw_output && n.kind() == Some(NodeKind::Element) {
                    ScalarValue::Utf8(elem_text(tape, idx))
                } else {
                    match n.kind() {
                        Some(NodeKind::Element) => elem_pup(tape, idx, &mut sc),
                        Some(NodeKind::Attr) => ScalarValue::Utf8(nlossy(tape, n)),
                        _ => tape.to_scalar(idx),
                    }
                }
            }
        };
        sink.emit_values(&[val], out, &mut em, &mut tr)?;
    }
    Ok((em, tr))
}

pub(crate) fn write_nav_result(
    res: &NavResult,
    tape: &TreeTape<'_>,
    fmt: FormatId,
    opts: &WriteOptions,
    out: &mut OutWriter,
) -> Result<(u64, Option<bool>), WriteError> {
    let mut w = make_tree_writer(fmt, opts.clone())?;
    let handles = match &res.value {
        NavValue::NodeSet(h) => h,
        scalar => {
            let (sc, b) = match scalar {
                NavValue::Boolean(b) => (ScalarValue::Bool(*b), *b),
                NavValue::Number(n) => (ScalarValue::Float64(*n), true),
                NavValue::String(s) => (ScalarValue::Utf8(s.clone()), true),
                NavValue::NodeSet(_) => unreachable!(),
            };
            w.write_scalar(&sc, out)?;
            let _ = w.finish(out)?;
            out.maybe_flush()?;
            return Ok((1, Some(b)));
        }
    };
    let (mut em, mut tr, mut sc) = (0u64, None, Vec::new());
    for &h in handles {
        let idx = h as usize;
        if idx >= tape.nodes().len() {
            continue;
        }
        match &res.display_suffix {
            DisplaySuffix::Text => {
                write_elem_text(tape, idx, out)?;
                out.write_all(b"\n")?;
                tr = Some(true);
            }
            DisplaySuffix::Attr(_) | DisplaySuffix::Html => {
                let text = match &res.display_suffix {
                    DisplaySuffix::Attr(name) => {
                        let attr = elem_attrs(tape, idx, &mut sc)
                            .and_then(|e| e.1.into_iter().find(|(k, _)| k == name).map(|(_, v)| v));
                        let Some(v) = attr else {
                            continue;
                        };
                        v
                    }
                    DisplaySuffix::Html => elem_xml(tape, idx, &mut sc),
                    _ => unreachable!(),
                };
                out.write_all(text.as_bytes())?;
                out.write_all(b"\n")?;
                tr = Some(true);
            }
            DisplaySuffix::Json => {
                w.write_scalar(&elem_pup(tape, idx, &mut sc), out)?;
                tr = Some(true);
            }
            DisplaySuffix::Table => {
                if let Some(ScalarValue::List(rows)) =
                    extract_display_node(tape, idx, &DisplaySuffix::Table)
                {
                    for row in rows {
                        tr = Some(is_truthy(&row));
                        w.write_scalar(&row, out)?;
                        out.maybe_flush()?;
                        em += 1;
                    }
                }
                continue;
            }
            DisplaySuffix::Default => {
                let n = tape.nodes()[idx];
                if opts.raw_output && n.kind() == Some(NodeKind::Element) {
                    if !opts.nul_terminated
                        && !opts.join_output
                        && matches!(fmt, FormatId::Json | FormatId::Ndjson)
                    {
                        write_elem_text(tape, idx, out)?;
                        out.write_all(b"\n")?;
                        tr = Some(true);
                    } else {
                        let v = ScalarValue::Utf8(elem_text(tape, idx));
                        tr = Some(is_truthy(&v));
                        w.write_scalar(&v, out)?;
                    }
                } else {
                    let v = match n.kind() {
                        Some(NodeKind::Element) => elem_pup(tape, idx, &mut sc),
                        Some(NodeKind::Attr) => ScalarValue::Utf8(nlossy(tape, n)),
                        _ => tape.to_scalar(idx),
                    };
                    tr = Some(is_truthy(&v));
                    w.write_scalar(&v, out)?;
                }
            }
        }
        out.maybe_flush()?;
        em += 1;
    }
    let _ = w.finish(out)?;
    Ok((em, tr))
}

fn nlossy(t: &TreeTape<'_>, n: stury::model::Node) -> String {
    t.raw_bytes(n)
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default()
}
type ElemAttrs = (String, Vec<(String, String)>, usize, usize);
fn elem_attrs(t: &TreeTape<'_>, idx: usize, sc: &mut Vec<u8>) -> Option<ElemAttrs> {
    let ns = t.nodes();
    let n = *ns.get(idx)?;
    if n.kind() != Some(NodeKind::Element) {
        return None;
    }
    let end = idx.saturating_add(n.n() as usize).min(ns.len());
    let tag = ns
        .get(idx + 1)
        .map_or_else(String::new, |&tn| nlossy(t, tn));
    let (mut attrs, mut c) = (Vec::new(), idx + 2);
    while c + 1 < end
        && ns[c].role() == Some(NodeRole::Key)
        && ns[c + 1].kind() == Some(NodeKind::Attr)
    {
        attrs.push((t.decode_string_lossy(ns[c], sc), nlossy(t, ns[c + 1])));
        c += 2;
    }
    Some((tag, attrs, c, end))
}
fn write_elem_text(
    t: &TreeTape<'_>,
    idx: usize,
    out: &mut dyn ByteWrite,
) -> Result<(), WriteError> {
    let ns = t.nodes();
    let Some(&n) = ns.get(idx) else {
        return Ok(());
    };
    match n.kind() {
        Some(NodeKind::Text | NodeKind::Attr) => {
            if let Some(b) = t.raw_bytes(n) {
                out.write_all(b)?;
            }
        }
        Some(NodeKind::String) => {
            let s = t.decode_string_lossy(n, &mut Vec::new());
            out.write_all(s.as_bytes())?;
        }
        _ if n.is_container() => {
            let end = idx.saturating_add(n.n() as usize).min(ns.len());
            for &c in &ns[idx + 1..end] {
                if c.kind() == Some(NodeKind::Text)
                    && let Some(b) = t.raw_bytes(c)
                {
                    out.write_all(b)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn elem_text(t: &TreeTape<'_>, idx: usize) -> String {
    let ns = t.nodes();
    let Some(&n) = ns.get(idx) else {
        return String::new();
    };
    match n.kind() {
        Some(NodeKind::Text | NodeKind::Attr) => nlossy(t, n),
        Some(NodeKind::String) => t.decode_string_lossy(n, &mut Vec::new()),
        _ if n.is_container() => {
            let end = idx.saturating_add(n.n() as usize).min(ns.len());
            ns[idx + 1..end]
                .iter()
                .filter(|c| c.kind() == Some(NodeKind::Text))
                .map(|&c| nlossy(t, c))
                .collect()
        }
        _ => String::new(),
    }
}
fn elem_pup(t: &TreeTape<'_>, idx: usize, sc: &mut Vec<u8>) -> ScalarValue {
    let Some((tag, attrs, mut c, end)) = elem_attrs(t, idx, sc) else {
        return if idx < t.nodes().len() {
            t.to_scalar(idx)
        } else {
            ScalarValue::Null
        };
    };
    let mut fs = Vec::with_capacity(attrs.len() + 3);
    fs.push((Box::from("tag"), ScalarValue::Utf8(tag)));
    fs.extend(
        attrs
            .into_iter()
            .map(|(k, v)| (k.into_boxed_str(), ScalarValue::Utf8(v))),
    );
    let (ns, mut txt, mut kids) = (t.nodes(), String::new(), Vec::new());
    while c < end {
        let cn = ns[c];
        if cn.kind() == Some(NodeKind::Element) {
            kids.push(elem_pup(t, c, sc));
            c = t.next_sibling(c);
        } else if cn.kind() == Some(NodeKind::Text) && (cn.flags() & node_flags::IS_WS_ONLY) == 0 {
            txt.push_str(&nlossy(t, cn));
            c += 1;
        } else {
            c = t.next_sibling(c);
        }
    }
    if !txt.is_empty() {
        fs.push((Box::from("text"), ScalarValue::Utf8(txt)));
    }
    if !kids.is_empty() {
        fs.push((Box::from("children"), ScalarValue::List(kids)));
    }
    ScalarValue::Struct(fs)
}
fn elem_xml(t: &TreeTape<'_>, idx: usize, sc: &mut Vec<u8>) -> String {
    let Some((tag, attrs, mut c, end)) = elem_attrs(t, idx, sc) else {
        return elem_text(t, idx);
    };
    let mut out = format!("<{tag}");
    for (k, v) in attrs {
        let _ = write!(out, " {k}=\"{v}\"");
    }
    out.push('>');
    let ns = t.nodes();
    while c < end {
        let cn = ns[c];
        if cn.kind() == Some(NodeKind::Element) {
            out.push_str(&elem_xml(t, c, sc));
            c = t.next_sibling(c);
        } else if cn.kind() == Some(NodeKind::Text) {
            out.push_str(&nlossy(t, cn));
            c += 1;
        } else {
            c = t.next_sibling(c);
        }
    }
    let _ = write!(out, "</{tag}>");
    out
}

pub(crate) enum SqValueSink {
    Tree(Box<dyn FormatWriter>),
    Tabular(FormatId, WriteOptions, Vec<ScalarValue>),
    DisplayTable {
        rows: Vec<ScalarValue>,
        sort_keys: bool,
        color: bool,
    },
}

impl SqValueSink {
    pub(crate) fn for_cli(o: &CliOptions) -> Result<Self, WriteError> {
        let (fmt, wo) = build_write_options(o);
        if is_table_output(o) {
            return Ok(Self::DisplayTable {
                rows: Vec::new(),
                sort_keys: o.sort_keys,
                color: resolve_stdout_color(o, false),
            });
        }
        Self::new(fmt, wo)
    }

    pub(crate) fn new(fmt: FormatId, wo: WriteOptions) -> Result<Self, WriteError> {
        if is_batch_only(fmt) {
            let _ = make_batch_writer(fmt, wo.clone())?;
            return Ok(Self::Tabular(fmt, wo, Vec::new()));
        }
        Ok(Self::Tree(make_tree_writer(fmt, wo)?))
    }

    pub(crate) fn emit_values(
        &mut self,
        vs: &[ScalarValue],
        out: &mut OutWriter,
        em: &mut u64,
        tr: &mut Option<bool>,
    ) -> Result<(), WriteError> {
        for v in vs {
            if matches!(v, ScalarValue::Absent) {
                continue;
            }
            match self {
                Self::Tree(w) => {
                    w.write_scalar(v, out)?;
                    out.maybe_flush()?;
                }
                Self::Tabular(_, _, rows) | Self::DisplayTable { rows, .. } => rows.push(v.clone()),
            }
            *em += 1;
            *tr = Some(is_truthy(v));
        }
        Ok(())
    }

    pub(crate) fn finish(self, out: &mut OutWriter) -> Result<(), WriteError> {
        match self {
            Self::Tree(mut w) => w.finish(out).map(|_| ()),
            Self::Tabular(f, wo, rows) => write_scalars_as_table(f, wo, rows, out),
            Self::DisplayTable {
                rows,
                sort_keys,
                color,
            } => {
                write_scalars_as_display_table(&rows, sort_keys, color, out).map_err(WriteError::Io)
            }
        }
    }
}

pub(crate) fn write_scalars_as_table(
    fmt: FormatId,
    wo: WriteOptions,
    rows: Vec<ScalarValue>,
    out: &mut dyn ByteWrite,
) -> Result<(), WriteError> {
    if rows.is_empty() {
        if fmt == FormatId::Parquet {
            return Err(WriteError::UnsupportedValue(
                "cannot write Parquet output with 0 columns (empty result)",
            ));
        }
        let mut w = make_batch_writer(fmt, wo)?;
        w.begin(&[], &[], out)?;
        let _ = w.finish(out)?;
        return Ok(());
    }
    let items: Vec<ScalarValue> = match rows.as_slice() {
        [ScalarValue::List(es)]
            if !es.is_empty() && es.iter().all(|v| matches!(v, ScalarValue::Struct(_))) =>
        {
            es.clone()
        }
        _ => rows,
    };
    let has_s = items.iter().any(|v| matches!(v, ScalarValue::Struct(_)));
    let mut names: Vec<String> = Vec::new();
    let mut add = |k: &str| {
        if !names.iter().any(|n| n == k) {
            names.push(k.into());
        }
    };
    if has_s {
        for it in &items {
            match it {
                ScalarValue::Struct(fs) => fs.iter().for_each(|(k, _)| add(k)),
                _ => add("value"),
            }
        }
        if wo.sort_keys {
            names.sort();
        }
    }
    if names.is_empty() {
        names.push("value".into());
    }
    let mut trows: Vec<Vec<ScalarValue>> = items
        .into_iter()
        .map(|it| {
            if !has_s {
                return vec![it];
            }
            match it {
                ScalarValue::Struct(fs) => names
                    .iter()
                    .map(|c| {
                        fs.iter()
                            .find(|(k, _)| k.as_ref() == c)
                            .map_or(ScalarValue::Null, |(_, v)| v.clone())
                    })
                    .collect(),
                x => names
                    .iter()
                    .map(|c| {
                        if c == "value" {
                            x.clone()
                        } else {
                            ScalarValue::Null
                        }
                    })
                    .collect(),
            }
        })
        .collect();
    let tys = infer_scalar_column_types(&mut trows, names.len());
    let sh = TableSchema::from_pairs(names.iter().cloned().zip(tys.iter().cloned()));
    let tbl = BatchTableSource::from_rows(sh, &trows)
        .map_err(|_| WriteError::UnsupportedValue("materialize rows failed"))?;
    let bs = tbl
        .scan(None, &[], &InlineExecutor, &NeverCancel)
        .map_err(|_| WriteError::UnsupportedValue("scan rows failed"))?;
    let mut w = make_batch_writer(fmt, wo)?;
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    w.begin(&refs, &tys, out)?;
    for b in &bs {
        w.write_batch(b, out)?;
    }
    let _ = w.finish(out)?;
    Ok(())
}

fn infer_scalar_column_types(trows: &mut [Vec<ScalarValue>], ncols: usize) -> Vec<LogicalType> {
    let mut tys = vec![LogicalType::Null; ncols];
    for row in trows.iter() {
        for (ci, val) in row.iter().enumerate() {
            let vty = match val.logical_type() {
                LogicalType::List(_) | LogicalType::Struct(_) => LogicalType::Variant,
                other => other,
            };
            tys[ci] = match (&tys[ci], &vty) {
                (LogicalType::Null, t) | (t, LogicalType::Null) => t.clone(),
                (a, b) if a == b => a.clone(),
                (LogicalType::Int32, LogicalType::Int64)
                | (LogicalType::Int64, LogicalType::Int32) => LogicalType::Int64,
                (LogicalType::Int32 | LogicalType::Int64, LogicalType::UInt64)
                | (LogicalType::UInt64, LogicalType::Int32 | LogicalType::Int64) => {
                    LogicalType::Decimal {
                        precision: 20,
                        scale: 0,
                    }
                }
                (
                    LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::UInt64
                    | LogicalType::Decimal { .. },
                    LogicalType::Float64,
                )
                | (
                    LogicalType::Float64,
                    LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::UInt64
                    | LogicalType::Decimal { .. },
                ) => LogicalType::Float64,
                (
                    LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::UInt64
                    | LogicalType::Decimal { .. },
                    LogicalType::Decimal { .. },
                )
                | (
                    LogicalType::Decimal { .. },
                    LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64,
                ) => LogicalType::Decimal {
                    precision: 38,
                    scale: 0,
                },
                _ => LogicalType::Variant,
            };
        }
    }
    for ty in &mut tys {
        if *ty == LogicalType::Null {
            *ty = LogicalType::Utf8;
        }
    }
    for row in trows.iter_mut() {
        for (ci, val) in row.iter_mut().enumerate() {
            match (&tys[ci], &*val) {
                (LogicalType::Int64, ScalarValue::Int32(n)) => {
                    *val = ScalarValue::Int64(i64::from(*n));
                }
                (LogicalType::Float64, ScalarValue::Int32(n)) => {
                    *val = ScalarValue::Float64(f64::from(*n));
                }
                (LogicalType::Float64, ScalarValue::Int64(n)) => {
                    *val = ScalarValue::Float64(*n as f64);
                }
                (LogicalType::Float64, ScalarValue::UInt64(n)) => {
                    *val = ScalarValue::Float64(*n as f64);
                }
                (
                    LogicalType::Decimal {
                        precision,
                        scale: 0,
                    },
                    ScalarValue::Int32(n),
                ) => {
                    *val = ScalarValue::Decimal128 {
                        value: i128::from(*n),
                        precision: *precision,
                        scale: 0,
                    };
                }
                (
                    LogicalType::Decimal {
                        precision,
                        scale: 0,
                    },
                    ScalarValue::Int64(n),
                ) => {
                    *val = ScalarValue::Decimal128 {
                        value: i128::from(*n),
                        precision: *precision,
                        scale: 0,
                    };
                }
                (
                    LogicalType::Decimal {
                        precision,
                        scale: 0,
                    },
                    ScalarValue::UInt64(n),
                ) => {
                    *val = ScalarValue::Decimal128 {
                        value: i128::from(*n),
                        precision: *precision,
                        scale: 0,
                    };
                }
                _ => {}
            }
        }
    }
    tys
}

fn format_raw_tsv_cell(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Null | ScalarValue::Absent => String::new(),
        ScalarValue::Bool(b) => if *b { "true" } else { "false" }.into(),
        ScalarValue::Int32(n) => n.to_string(),
        ScalarValue::Int64(n) => n.to_string(),
        ScalarValue::UInt64(n) => n.to_string(),
        ScalarValue::Float64(f) => format!("{f}"),
        ScalarValue::Utf8(s) => s.clone(),
        other => {
            let mut b = Vec::new();
            let wo = WriteOptions {
                compact: true,
                ..Default::default()
            };
            if let Ok(mut w) = make_tree_writer(FormatId::Json, wo) {
                let _ = w.write_scalar(other, &mut b);
            }
            String::from_utf8(b)
                .unwrap_or_default()
                .trim_end_matches('\n')
                .to_owned()
        }
    }
}

pub(crate) enum CliBatchSink {
    Tree {
        writer: Box<dyn FormatWriter>,
        out: OutWriter,
        names: Vec<String>,
        scalar: bool,
        emitted: u64,
        truthy: Option<bool>,
    },
    Table {
        inner: WriterBatchSink<Box<dyn FormatBatchWriter>, OutWriter>,
        scalar: bool,
        truthy: Option<bool>,
    },
    DisplayTable {
        renderer: Option<TableRenderer>,
        out: OutWriter,
        emitted: u64,
        truthy: Option<bool>,
    },
    RawTsv {
        out: OutWriter,
        nul_term: bool,
        join: bool,
        emitted: u64,
        truthy: Option<bool>,
    },
}

impl CliBatchSink {
    pub(crate) fn new(
        o: &CliOptions,
        out: OutWriter,
        names: Vec<String>,
        schema: Vec<LogicalType>,
        scalar: bool,
    ) -> Result<Self, WriteError> {
        if is_table_output(o) {
            let color = resolve_stdout_color(o, false);
            return Ok(Self::DisplayTable {
                renderer: Some(TableRenderer::new(names, color)),
                out,
                emitted: 0,
                truthy: None,
            });
        }
        let raw_mode = o.raw_output || matches!(o.to, Some(OutputFormat::Raw));
        if raw_mode && !scalar && names.len() > 1 && matches!(o.to, None | Some(OutputFormat::Raw))
        {
            return Ok(Self::RawTsv {
                out,
                nul_term: o.raw_output0,
                join: o.join_output,
                emitted: 0,
                truthy: None,
            });
        }
        let eff_scalar = scalar || (raw_mode && names.len() == 1);
        let (fmt, wo) = build_write_options(o);
        let b_ok = fmt.caps().flags.contains(CapFlags::WRITE_BATCH);
        if (eff_scalar && !is_batch_only(fmt)) || !b_ok {
            let writer = make_tree_writer(fmt, wo)?;
            return Ok(Self::Tree {
                writer,
                out,
                names,
                scalar: eff_scalar,
                emitted: 0,
                truthy: None,
            });
        }
        let inner = WriterBatchSink::new(make_batch_writer(fmt, wo)?, out, names, schema);
        Ok(Self::Table {
            inner,
            scalar: eff_scalar,
            truthy: None,
        })
    }
    pub(crate) const fn emitted(&self) -> u64 {
        match self {
            Self::Tree { emitted, .. }
            | Self::DisplayTable { emitted, .. }
            | Self::RawTsv { emitted, .. } => *emitted,
            Self::Table { inner, .. } => inner.rows_written(),
        }
    }
    pub(crate) const fn last_truthy(&self) -> Option<bool> {
        match self {
            Self::Tree { truthy, .. }
            | Self::Table { truthy, .. }
            | Self::DisplayTable { truthy, .. }
            | Self::RawTsv { truthy, .. } => *truthy,
        }
    }
}

impl BatchSink for CliBatchSink {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        match self {
            Self::Tree {
                writer,
                out,
                names,
                scalar,
                emitted,
                truthy,
            } => {
                for r in 0..batch.len() {
                    let p = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                    let sv = if *scalar {
                        let Some(c) = batch.columns.first() else {
                            continue;
                        };
                        c.slice_row_typed_scalar(p)
                    } else {
                        let fs = batch.columns.iter().enumerate().map(|(ci, c)| {
                            let n = names
                                .get(ci)
                                .cloned()
                                .unwrap_or_else(|| format!("col_{ci}"));
                            (n.into_boxed_str(), c.slice_row_typed_scalar(p))
                        });
                        ScalarValue::Struct(fs.collect())
                    };
                    if matches!(sv, ScalarValue::Absent) {
                        continue;
                    }
                    writer.write_scalar(&sv, out)?;
                    out.maybe_flush().map_err(WriteError::Io)?;
                    *emitted += 1;
                    *truthy = Some(is_truthy(&sv));
                }
                Ok(())
            }
            Self::Table {
                inner,
                scalar,
                truthy,
            } => {
                if !batch.is_empty() {
                    if *scalar && let Some(c) = batch.columns.first() {
                        for r in (0..batch.len()).rev() {
                            let p = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                            let sv = c.slice_row_typed_scalar(p);
                            if !matches!(sv, ScalarValue::Absent) {
                                *truthy = Some(is_truthy(&sv));
                                break;
                            }
                        }
                    } else {
                        *truthy = Some(true);
                    }
                }
                inner.push_batch(batch)
            }
            Self::DisplayTable {
                renderer,
                out,
                emitted,
                truthy,
            } => {
                if !batch.is_empty() {
                    if let Some(ren) = renderer.as_mut() {
                        ren.push_batch(&batch, out).map_err(WriteError::Io)?;
                    }
                    *emitted += batch.len() as u64;
                    *truthy = Some(true);
                }
                Ok(())
            }
            Self::RawTsv {
                out,
                nul_term,
                join,
                emitted,
                truthy,
            } => {
                for r in 0..batch.len() {
                    let p = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                    for (ci, c) in batch.columns.iter().enumerate() {
                        if ci > 0 {
                            out.write_all(b"\t").map_err(WriteError::Io)?;
                        }
                        let cell = format_raw_tsv_cell(&c.slice_row_typed_scalar(p));
                        if *nul_term && cell.as_bytes().contains(&0) {
                            return Err(WriteError::UnsupportedValue(
                                "value contains NUL under --raw-output0",
                            )
                            .into());
                        }
                        out.write_all(cell.as_bytes()).map_err(WriteError::Io)?;
                    }
                    if *nul_term {
                        out.write_all(&[0]).map_err(WriteError::Io)?;
                    } else if !*join {
                        out.write_all(b"\n").map_err(WriteError::Io)?;
                    }
                    out.maybe_flush().map_err(WriteError::Io)?;
                    *emitted += 1;
                    *truthy = Some(true);
                }
                Ok(())
            }
        }
    }
    fn finish(&mut self) -> Result<(), EngineError> {
        match self {
            Self::Tree { writer, out, .. } => {
                let _ = writer.finish(out)?;
                Ok(out.flush_final().map_err(WriteError::Io)?)
            }
            Self::Table { inner, .. } => inner.finish(),
            Self::DisplayTable { renderer, out, .. } => {
                if let Some(ren) = renderer.take() {
                    ren.finish(out).map_err(WriteError::Io)?;
                }
                Ok(out.flush_final().map_err(WriteError::Io)?)
            }
            Self::RawTsv { out, .. } => Ok(out.flush_final().map_err(WriteError::Io)?),
        }
    }
}
