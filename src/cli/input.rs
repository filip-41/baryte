//! Shared CLI input streaming, table/engine probing, RFC 7464 streaming, bindings,
//! and multi-file `validate` implementation (acyclic base shared by all language runners).

#![forbid(unsafe_code)]

use std::fmt::Display;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use stury::engine::{EngineConfig, EngineError};
use stury::formats::dispatch::{ReadOptions, for_each_doc_tape, validate_bytes, with_doc_tape};
use stury::formats::json as fjson;
use stury::formats::sheet::{SheetReadOptions, SheetReader, SheetSelector};
use stury::host::{ByteRead, ByteWrite, Executor, IoError, OwnedReadAt, ReadAt, ReadAtByteRead};
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags as C, FormatId as F};
use stury::model::write::WriteError;
use stury::model::{SourceError, TreeTape};
use stury::ops::query::{
    BatchTableSource, CsvTableSource, NdjsonTableSource, QueryEngine, QueryOptions, TableSource,
    UnionTableSource,
};

use super::RunExit;
use super::args::{ArgBinding, CliOptions};
use super::baseline::CiSession;
use super::cancel;
use super::config::{ProjectConfig, resolve_opt_for_file};
use super::diag::{
    CliError as E, EXIT_FALSE_OR_DIRTY, EXIT_NO_OUTPUT, EXIT_OK, EXIT_RUNTIME, EXIT_USAGE,
    auto_detect_hint, format_parse_error, line_col, print_error,
};
use super::io::{
    ByteReadToStd, InputSource, LazyExecutor, map_stream_err, open_input_bounded, peek_read_at,
    read_text_file, write_in_place_atomic,
};
use super::out::OutWriter;
use super::quarantine::{
    DsvScreenOpts, QuarantineGuard, is_circuit_breaker_error, screen_dsv_bytes,
    screen_ndjson_bytes, screen_ndjson_line,
};
use super::report_ci::CiFinding;
use super::xinclude::maybe_expand_xinclude;

pub(crate) type Res = Result<RunExit, E>;
pub(crate) type OptExit = Result<Option<RunExit>, E>;

pub(crate) fn map_write_err(err: WriteError) -> Res {
    if matches!(err, WriteError::Io(IoError::BrokenPipe)) {
        return Ok(RunExit::BrokenPipe);
    }
    Err(E::rt(err))
}

pub(crate) fn source_err_to_cli(f: &str, e: SourceError) -> E {
    E::rt_at(f, e)
}

pub(crate) fn source_err_with_snippet(
    f: &str,
    raw: &[u8],
    e: SourceError,
    hint: Option<String>,
) -> E {
    if let Some(off) = e.offset {
        let off_u = usize::try_from(off).unwrap_or(raw.len());
        return format_parse_error(f, raw, off_u, &e.message, hint);
    }
    let err = E::rt_at(f, e);
    match hint {
        Some(h) => err.with_hint(h),
        None => err,
    }
}

pub(crate) fn input_files(o: &CliOptions) -> Vec<Option<&str>> {
    if o.files.is_empty() {
        if o.walked { Vec::new() } else { vec![None] }
    } else {
        o.files.iter().map(|s| Some(s.as_str())).collect()
    }
}

pub(crate) fn emit_bytes(
    o: &CliOptions,
    p: Option<&str>,
    b: &[u8],
    out: &mut OutWriter,
) -> OptExit {
    if o.in_place {
        let path = p.ok_or_else(|| E::usage("stury: --in-place requires a file path"))?;
        write_in_place_atomic(path, b)?;
        return Ok(None);
    }
    match out.write_all(b).and_then(|()| out.maybe_flush()) {
        Ok(()) => Ok(None),
        Err(e) => map_write_err(WriteError::Io(e)).map(Some),
    }
}

pub(crate) fn exit_status(es: bool, em: u64, tr: Option<bool>) -> u8 {
    if !es {
        return EXIT_OK;
    }
    match tr {
        None if em == 0 => EXIT_NO_OUTPUT,
        Some(false) => EXIT_FALSE_OR_DIRTY,
        _ => EXIT_OK,
    }
}

pub(crate) fn finish_out(out: &mut OutWriter, es: bool, em: u64, tr: Option<bool>) -> Res {
    if let Err(e) = out.flush_final() {
        return map_write_err(WriteError::Io(e));
    }
    Ok(RunExit::Code(exit_status(es, em, tr)))
}

#[inline]
pub(crate) fn sf(k: &str, v: ScalarValue) -> (Box<str>, ScalarValue) {
    (Box::from(k), v)
}
#[inline]
pub(crate) fn ss(k: &str, v: impl Into<String>) -> (Box<str>, ScalarValue) {
    sf(k, ScalarValue::Utf8(v.into()))
}
#[inline]
pub(crate) fn su(k: &str, v: u64) -> (Box<str>, ScalarValue) {
    sf(k, ScalarValue::UInt64(v))
}
#[inline]
pub(crate) fn sb(k: &str, v: bool) -> (Box<str>, ScalarValue) {
    sf(k, ScalarValue::Bool(v))
}
#[inline]
pub(crate) fn s_obj(fields: Vec<(Box<str>, ScalarValue)>) -> ScalarValue {
    ScalarValue::Struct(fields)
}

pub(crate) struct StrErr(pub(crate) String);
impl From<SourceError> for StrErr {
    fn from(e: SourceError) -> Self {
        Self(e.to_string())
    }
}

pub(crate) enum ReadLineOutcome {
    Eof,
    Line(Vec<u8>),
    TooLarge,
}

/// Reads one `\n`-terminated line (stripping optional trailing `\r`), enforcing `max_bytes`
/// BEFORE buffering and returning `io::ErrorKind::Interrupted` immediately when
/// `cancel::is_cancelled()` is set (unlike `BufRead::read_line`, which swallows `EINTR`).
pub(crate) fn read_bounded_line<R: BufRead>(
    r: &mut R,
    max_bytes: usize,
    drain_on_overflow: bool,
) -> io::Result<ReadLineOutcome> {
    let mut out = Vec::new();
    let mut too_large = false;
    loop {
        let avail = match r.fill_buf() {
            Ok([]) => {
                return Ok(if out.is_empty() && !too_large {
                    ReadLineOutcome::Eof
                } else if too_large {
                    ReadLineOutcome::TooLarge
                } else {
                    ReadLineOutcome::Line(out)
                });
            }
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::Interrupted && !cancel::is_cancelled() => continue,
            Err(e) => return Err(e),
        };
        let nl = memchr::memchr(b'\n', avail);
        let take = nl.map_or(avail.len(), |i| i + 1);
        if !too_large {
            let payload_len = nl.unwrap_or(avail.len());
            if out.len().saturating_add(payload_len) > max_bytes {
                if !drain_on_overflow {
                    return Ok(ReadLineOutcome::TooLarge);
                }
                too_large = true;
                out.clear();
            } else {
                out.extend_from_slice(&avail[..payload_len]);
            }
        }
        r.consume(take);
        if nl.is_some() {
            if !too_large && out.last() == Some(&b'\r') {
                out.pop();
            }
            return Ok(if too_large {
                ReadLineOutcome::TooLarge
            } else {
                ReadLineOutcome::Line(out)
            });
        }
    }
}

pub(crate) fn emit_scalar_report(o: &CliOptions, vals: &[ScalarValue]) -> Res {
    if let Some(super::args::OutputFormat::Format(out_f)) = o.to {
        super::out::check_binary_stdout_tty(o, out_f)?;
    }
    let mut out = OutWriter::for_options(o)?;
    let mut sink = super::render::SqValueSink::for_cli(o).map_err(E::use_err)?;
    let (mut em, mut tr) = (0u64, None);
    if let Err(e) = sink.emit_values(vals, &mut out, &mut em, &mut tr) {
        return map_write_err(e);
    }
    if let Err(e) = sink.finish(&mut out) {
        return map_write_err(e);
    }
    finish_out(&mut out, o.exit_status, em, tr)
}

pub(crate) fn into_ra(src: InputSource, mem: Option<usize>) -> Result<Arc<dyn ReadAt>, E> {
    match src {
        InputSource::Random { reader, .. } => Ok(reader),
        InputSource::Stream { .. } => {
            Ok(Arc::new(OwnedReadAt::from_vec(src.read_all_bounded(mem)?)))
        }
    }
}

pub(crate) fn into_br(src: InputSource) -> Box<dyn ByteRead> {
    match src {
        InputSource::Random { reader, .. } => Box::new(ReadAtByteRead::new(reader)),
        InputSource::Stream { reader, .. } => Box::new(reader),
    }
}

pub(crate) fn for_each_line(
    r: &mut dyn ByteRead,
    nm: &str,
    blanks: bool,
    mem: Option<usize>,
    mut f: impl FnMut(i64, &[u8]) -> OptExit,
) -> OptExit {
    for_each_line_dyn(r, nm, blanks, mem, &mut f)
}

#[inline(never)]
fn for_each_line_dyn(
    r: &mut dyn ByteRead,
    nm: &str,
    blanks: bool,
    mem: Option<usize>,
    f: &mut dyn FnMut(i64, &[u8]) -> OptExit,
) -> OptExit {
    let cap = mem.unwrap_or(usize::MAX);
    let mut br = BufReader::new(ByteReadToStd(r));
    let mut ln = 0i64;
    loop {
        let buf = match read_bounded_line(&mut br, cap, false)
            .map_err(|e| map_stream_err(nm, IoError::from(e)))?
        {
            ReadLineOutcome::Eof => return Ok(None),
            ReadLineOutcome::TooLarge => {
                return Err(E::rt_at(
                    nm,
                    format!("line exceeds --max-memory ({cap} bytes)"),
                ));
            }
            ReadLineOutcome::Line(b) => b,
        };
        ln += 1;
        let b = if blanks {
            let s = if ln == 1 {
                buf.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&buf)
            } else {
                &buf
            };
            if s.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            s
        } else {
            &buf
        };
        if let Some(ex) = f(ln, b)? {
            return Ok(Some(ex));
        }
    }
}

pub(crate) fn jerr(f: &str, buf: &[u8], off: usize, k: impl Display, u: bool) -> E {
    let (l, c) = line_col(buf, off);
    let m = format!("stury: {f}:{l}:{c}: parse error: {k}");
    if u {
        E::usage(m)
    } else {
        E::parse_with_snippet(m, buf, off)
    }
}

pub(crate) fn jline_err(f: &str, ln: i64, b: &[u8], off: u64, k: impl Display) -> E {
    let (_, col) = line_col(b, off as usize);
    let m = format!("stury: {f}:{ln}:{col}: parse error: {k}");
    E::parse_with_snippet(m, b, off as usize)
}

pub(crate) fn jopts(md: Option<usize>, tr: bool) -> fjson::ParseOptions {
    fjson::ParseOptions {
        max_depth: md.unwrap_or(10_000),
        allow_bom: false,
        allow_trailing: tr,
    }
}

pub(crate) fn check_tape_node_cap(
    nm: &str,
    max_nodes: Option<usize>,
    tape: &TreeTape<'_>,
) -> Result<(), E> {
    if let Some(cap) = max_nodes
        && tape.nodes().len() > cap
    {
        return Err(E::rt_at(
            nm,
            format!(
                "node count ({}) exceeds --max-nodes ({cap})",
                tape.nodes().len()
            ),
        ));
    }
    Ok(())
}

pub(crate) fn for_each_json(
    raw: &[u8],
    f: &str,
    md: Option<usize>,
    mn: Option<usize>,
    u: bool,
    mut cb: impl FnMut(&[u8], &TreeTape<'_>, i64) -> OptExit,
) -> OptExit {
    for_each_json_dyn(raw, f, md, mn, u, &mut cb)
}

#[inline(never)]
fn for_each_json_dyn(
    raw: &[u8],
    f: &str,
    md: Option<usize>,
    mn: Option<usize>,
    u: bool,
    cb: &mut dyn FnMut(&[u8], &TreeTape<'_>, i64) -> OptExit,
) -> OptExit {
    let body = raw.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(raw);
    let po = jopts(md, true);
    let (mut pos, mut sc, mut ln) = (0usize, 0usize, 1i64);
    while pos < body.len() {
        while pos < body.len() && body[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= body.len() {
            break;
        }
        let sl = &body[pos..];
        let t = fjson::build_with_options(sl, po)
            .map_err(|e| jerr(f, body, pos + e.offset as usize, e.kind, u))?;
        check_tape_node_cap(f, mn, &t)?;
        ln += memchr::memchr_iter(b'\n', &body[sc..pos]).count() as i64;
        sc = pos;
        if let Some(ex) = cb(sl, &t, ln)? {
            return Ok(Some(ex));
        }
        pos = pos.saturating_add((t.root_close() as usize).max(1));
    }
    Ok(None)
}

/// Streaming RFC 7464 (`0x1E` record-separator) reader operating in O(record) memory.
///
/// Callback receives `(record_idx_1based, start_line_1based, record_bytes)`.
/// When `skip_corrupt` is `true`, truncated top-level number records (RFC 7464 §2.3) are warned
/// and skipped rather than aborting the stream.
pub(crate) fn for_each_rs_stream(
    r: &mut dyn ByteRead,
    nm: &str,
    mem: Option<usize>,
    skip_corrupt: bool,
    mut cb: impl FnMut(usize, usize, &[u8]) -> OptExit,
) -> OptExit {
    for_each_rs_stream_dyn(r, nm, mem, skip_corrupt, &mut cb)
}

#[inline(never)]
fn for_each_rs_stream_dyn(
    r: &mut dyn ByteRead,
    nm: &str,
    mem: Option<usize>,
    skip_corrupt: bool,
    cb: &mut dyn FnMut(usize, usize, &[u8]) -> OptExit,
) -> OptExit {
    let cap = mem.unwrap_or(usize::MAX);
    let mut std_r = ByteReadToStd(r);
    let (mut bom_buf, mut bom_len) = ([0u8; 3], 0usize);
    while bom_len < 3 {
        match std_r.read(&mut bom_buf[bom_len..]) {
            Ok(0) => break,
            Ok(n) => bom_len += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted && !cancel::is_cancelled() => continue,
            Err(e) => return Err(map_stream_err(nm, IoError::from(e))),
        }
    }
    let bom_skip = if bom_len == 3 && &bom_buf == b"\xEF\xBB\xBF" {
        3
    } else {
        0
    };
    let mut br = BufReader::new(io::Cursor::new(bom_buf[bom_skip..bom_len].to_vec()).chain(std_r));
    let (mut rec, mut started, mut rec_idx, mut cur_line, mut rec_start_line) =
        (Vec::new(), false, 0usize, 1usize, 1usize);

    let mut flush_rec = |rec: &mut Vec<u8>, start_line: usize| -> OptExit {
        if let Some(fi) = stury::formats::dispatch::is_truncated_rs_number(rec) {
            if skip_corrupt {
                let _ = writeln!(
                    io::stderr().lock(),
                    "stury: {nm}: skipping corrupt RFC 7464 record: truncated number without trailing whitespace"
                );
                rec.clear();
                return Ok(None);
            }
            let (dl, c) = line_col(rec, fi);
            return Err(E::parse_with_snippet(
                format!(
                    "stury: {nm}:{}:{c}: parse error: RFC 7464 truncated number without trailing whitespace",
                    start_line + dl - 1
                ),
                rec,
                fi,
            ));
        }
        let res = if !rec.iter().all(u8::is_ascii_whitespace) {
            rec_idx += 1;
            cb(rec_idx, start_line, rec)?
        } else {
            None
        };
        rec.clear();
        Ok(res)
    };

    loop {
        let slice = br
            .fill_buf()
            .map_err(|e| map_stream_err(nm, IoError::from(e)))?;
        if slice.is_empty() {
            break;
        }
        let rs_pos = memchr::memchr(0x1E, slice);
        let chunk = rs_pos.map_or(slice, |p| &slice[..p]);
        let consume = rs_pos.map_or(slice.len(), |p| p + 1);
        if !started {
            if let Some(bad) = chunk
                .iter()
                .position(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            {
                let (l, c) = line_col(chunk, bad);
                return Err(E::parse_with_snippet(
                    format!(
                        "stury: {nm}:{}:{c}: parse error: RFC 7464 must start with 0x1E",
                        cur_line + l - 1
                    ),
                    chunk,
                    bad,
                ));
            }
            cur_line += memchr::memchr_iter(b'\n', chunk).count();
            if rs_pos.is_some() {
                (started, rec_start_line) = (true, cur_line);
            }
            br.consume(consume);
            continue;
        }
        if rec.len().saturating_add(chunk.len()) > cap {
            return Err(E::rt_at(
                nm,
                format!("RFC 7464 record exceeds --max-memory ({cap} bytes)"),
            ));
        }
        rec.extend_from_slice(chunk);
        cur_line += memchr::memchr_iter(b'\n', chunk).count();
        br.consume(consume);
        if rs_pos.is_some() {
            if let Some(ex) = flush_rec(&mut rec, rec_start_line)? {
                return Ok(Some(ex));
            }
            rec_start_line = cur_line;
        }
    }
    if started && !rec.is_empty() {
        return flush_rec(&mut rec, rec_start_line);
    }
    Ok(None)
}

pub(crate) fn is_table(f: F) -> bool {
    f.caps().flags.contains(C::READ_TABLE) && f != F::Ndjson
}

enum DocW {
    Src(SourceError),
    Cli(E),
    Stop(RunExit),
}
impl From<SourceError> for DocW {
    fn from(e: SourceError) -> Self {
        Self::Src(e)
    }
}

pub(crate) fn read_opts_from_cli(o: &CliOptions) -> ReadOptions {
    ReadOptions {
        preserve_facts: false,
        delimiter: o.delimiter,
        max_depth: o.max_depth,
        max_nodes: o.max_nodes,
        sheet: o.sheet.clone(),
        eval_formulas: o.eval_formulas,
        dotenv_expand: o.expand_env,
        csv_header: o.header.or(o.no_header.then_some(false)),
        csv_quote: o.quote,
        csv_all_strings: o.all_strings,
        csv_comment: o.comment,
        toml_spec: o.toml_spec,
    }
}

pub(crate) fn with_tape<R>(
    raw: &[u8],
    fmt: F,
    nm: &str,
    ctx: Option<&str>,
    ro: &ReadOptions,
    f: impl FnOnce(&TreeTape<'_>) -> Result<R, E>,
) -> Result<R, E> {
    if !fmt.caps().flags.contains(C::READ_TREE) {
        let m = match ctx {
            Some(l) => format!(
                "stury: --{l} does not support input format '{}'",
                fmt.name()
            ),
            None => format!("stury: unsupported input format '{}'", fmt.name()),
        };
        return Err(E::usage(m));
    }
    with_doc_tape::<R, DocW>(raw, fmt, ro, |t, _| f(t).map_err(DocW::Cli)).map_err(|e| match e {
        DocW::Src(s) => source_err_with_snippet(nm, raw, s, None),
        DocW::Cli(c) => c,
        DocW::Stop(_) => unreachable!(),
    })
}

pub(crate) fn for_each_doc(
    raw: &[u8],
    fmt: F,
    nm: &str,
    ro: &ReadOptions,
    mut f: impl FnMut(&TreeTape<'_>) -> OptExit,
) -> OptExit {
    for_each_doc_dyn(raw, fmt, nm, ro, &mut f)
}

#[inline(never)]
fn for_each_doc_dyn(
    raw: &[u8],
    fmt: F,
    nm: &str,
    ro: &ReadOptions,
    f: &mut dyn FnMut(&TreeTape<'_>) -> OptExit,
) -> OptExit {
    match for_each_doc_tape::<DocW>(raw, fmt, ro, |t, _| {
        f(t).map_err(DocW::Cli)?
            .map_or(Ok(()), |ex| Err(DocW::Stop(ex)))
    }) {
        Ok(()) => Ok(None),
        Err(DocW::Stop(e)) => Ok(Some(e)),
        Err(DocW::Src(s)) => Err(source_err_with_snippet(nm, raw, s, None)),
        Err(DocW::Cli(c)) => Err(c),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DocCtx<'a>(pub(crate) &'a str, pub(crate) i64, pub(crate) i64);

pub(crate) enum Item<'a> {
    Raw(&'a str),
    Json(&'a [u8], &'a TreeTape<'a>),
    Scalar(ScalarValue),
    Table(Arc<dyn TableSource>),
    Doc(&'a [u8], F),
}

pub(crate) fn collect_inputs(
    o: &CliOptions,
    ex: &LazyExecutor,
    pt: Option<&PrimaryTable>,
    cfg: Option<&ProjectConfig>,
) -> Result<Vec<ScalarValue>, E> {
    let mut out = Vec::new();
    let mut u = o.clone();
    u.slurp = false;
    let _ = drive_inputs(&u, ex, pt, false, cfg, |it, ctx| {
        match it {
            Item::Raw(s) => out.push(ScalarValue::Utf8(s.to_owned())),
            Item::Json(_, t) => out.push(t.to_scalar(0)),
            Item::Scalar(s) => out.push(s),
            Item::Table(t) => {
                scan_table_to_scalar_rows(t.as_ref(), ex.select(None), ctx.0, &mut out)?
            }
            Item::Doc(raw, f) => {
                let eff = resolve_opt_for_file(o, cfg, (ctx.0 != "<stdin>").then_some(ctx.0));
                let ro = read_opts_from_cli(&eff);
                for_each_doc(raw, f, ctx.0, &ro, |t| {
                    out.push(t.to_scalar(0));
                    Ok(None)
                })?;
            }
        }
        Ok(None)
    })?;
    Ok(out)
}

pub(crate) fn drive_inputs(
    o: &CliOptions,
    ex: &LazyExecutor,
    pt: Option<&PrimaryTable>,
    ndjson_tbl: bool,
    cfg: Option<&ProjectConfig>,
    mut visit: impl FnMut(Item<'_>, DocCtx<'_>) -> OptExit,
) -> OptExit {
    drive_inputs_dyn(o, ex, pt, ndjson_tbl, cfg, &mut visit)
}

#[inline(never)]
fn drive_inputs_dyn(
    o: &CliOptions,
    ex: &LazyExecutor,
    pt: Option<&PrimaryTable>,
    ndjson_tbl: bool,
    cfg: Option<&ProjectConfig>,
    visit: &mut dyn FnMut(Item<'_>, DocCtx<'_>) -> OptExit,
) -> OptExit {
    let files = input_files(o);
    let first = files.first().copied().flatten().unwrap_or("<stdin>");
    if o.raw_input && o.slurp {
        let mut all = String::new();
        for f in &files {
            all.push_str(&String::from_utf8_lossy(
                &open_input_bounded(*f, o.max_memory, o.from)?.read_all_bounded(o.max_memory)?,
            ));
        }
        return visit(Item::Raw(&all), DocCtx(first, 0, 1));
    }
    if o.raw_input {
        for (fi, f) in files.iter().enumerate() {
            let src = open_input_bounded(*f, o.max_memory, o.from)?;
            let nm = src.name().to_owned();
            let mut r = into_br(src);
            if let Some(e) = for_each_line(&mut *r, &nm, false, o.max_memory, |ln, b| {
                visit(
                    Item::Raw(&String::from_utf8_lossy(b)),
                    DocCtx(&nm, fi as i64, ln),
                )
            })? {
                return Ok(Some(e));
            }
        }
        return Ok(None);
    }
    if o.slurp {
        let all = ScalarValue::List(collect_inputs(o, ex, pt, cfg)?);
        return visit(Item::Scalar(all), DocCtx(first, 0, 1));
    }
    if let Some(p) = pt
        && p.from_stdin
        && is_table(p.fmt)
    {
        return visit(Item::Table(Arc::clone(&p.table)), DocCtx("<stdin>", 0, 1));
    }
    // Open ONE shared QuarantineGuard across all files so multi-file runs append and enforce
    // --max-bad-rows / --max-bad-ratio cumulatively.
    let mut qg = QuarantineGuard::open_if_enabled(o)?;
    for (fi, fp) in files.iter().enumerate() {
        let fidx = fi as i64;
        if fi == 0
            && let Some(p) = pt
            && !p.from_stdin
            && (is_table(p.fmt) || (ndjson_tbl && p.fmt == F::Ndjson))
        {
            if let Some(e) = visit(
                Item::Table(Arc::clone(&p.table)),
                DocCtx(fp.unwrap_or("<stdin>"), 0, 1),
            )? {
                return Ok(Some(e));
            }
            continue;
        }
        let eff = resolve_opt_for_file(o, cfg, *fp);
        let mut src = open_input_bounded(*fp, eff.max_memory, eff.from)?;
        let nm = src.name().to_owned();
        let fmt = src.detect_format(eff.from, *fp);
        let sniff = src.sniff_info().cloned();
        let exit = match fmt {
            F::Ndjson => {
                let po = jopts(eff.max_depth, false);
                let (mut r, mut rows, mut dec) =
                    (into_br(src), None::<Vec<ScalarValue>>, !ndjson_tbl);
                let res = for_each_line(&mut *r, &nm, true, eff.max_memory, |ln, b| {
                    cancel::check_cancelled()?;
                    if let Some(ref mut g) = qg {
                        let out = screen_ndjson_line(
                            b,
                            ln,
                            &nm,
                            po,
                            eff.max_nodes,
                            true,
                            g,
                            |ok_b, tape| {
                                let t = tape.expect("build_tape=true");
                                if !dec {
                                    dec = true;
                                    if ok_b.iter().find(|c| !c.is_ascii_whitespace()) == Some(&b'{')
                                    {
                                        rows = Some(Vec::new());
                                    }
                                }
                                if let Some(ref mut a) = rows {
                                    a.push(t.to_scalar(0));
                                    Ok(None)
                                } else {
                                    visit(Item::Json(ok_b, t), DocCtx(&nm, fidx, ln))
                                }
                            },
                        )?;
                        return Ok(out.flatten());
                    }
                    let t = match fjson::build_with_options(b, po) {
                        Ok(t) => t,
                        Err(_) if cancel::is_cancelled() => return Err(cancel::cancelled_error()),
                        Err(e) => return Err(jline_err(&nm, ln, b, e.offset, e.kind)),
                    };
                    check_tape_node_cap(&nm, eff.max_nodes, &t)?;
                    if !dec {
                        dec = true;
                        if b.iter().find(|c| !c.is_ascii_whitespace()) == Some(&b'{') {
                            rows = Some(Vec::new());
                        }
                    }
                    if let Some(ref mut a) = rows {
                        a.push(t.to_scalar(0));
                        Ok(None)
                    } else {
                        visit(Item::Json(b, &t), DocCtx(&nm, fidx, ln))
                    }
                })?;
                match (res, rows) {
                    (Some(e), _) => Some(e),
                    (None, Some(a)) => {
                        visit(Item::Scalar(ScalarValue::List(a)), DocCtx(&nm, fidx, 1))?
                    }
                    (None, None) => None,
                }
            }
            F::Rfc7464 => {
                let po = jopts(eff.max_depth, false);
                let mut r = into_br(src);
                for_each_rs_stream(&mut *r, &nm, eff.max_memory, true, |ri, _, seg| {
                    match fjson::build_with_options(seg, po) {
                        Ok(t) => {
                            check_tape_node_cap(&nm, eff.max_nodes, &t)?;
                            visit(Item::Json(seg, &t), DocCtx(&nm, fidx, ri as i64))
                        }
                        Err(e) => {
                            let _ = writeln!(
                                io::stderr().lock(),
                                "stury: {nm}: skipping corrupt RFC 7464 record: {}",
                                e.kind
                            );
                            Ok(None)
                        }
                    }
                })?
            }
            f if is_table(f) => visit(
                Item::Table(table_source_from_input(src, f, &eff, qg.as_mut())?),
                DocCtx(&nm, fidx, 1),
            )?,
            F::Json => {
                let raw = src.read_all_bounded(eff.max_memory)?;
                for_each_json(
                    &raw,
                    &nm,
                    eff.max_depth,
                    eff.max_nodes,
                    false,
                    |s, t, ln| visit(Item::Json(s, t), DocCtx(&nm, fidx, ln)),
                )
                .map_err(|mut err| {
                    if let Some(h) = auto_detect_hint(sniff.as_ref(), eff.from, &raw, fmt) {
                        err = err.with_hint(h);
                    }
                    err
                })?
            }
            f => {
                let raw =
                    maybe_expand_xinclude(src.read_all_bounded(eff.max_memory)?, *fp, f, &eff)?;
                visit(Item::Doc(&raw, f), DocCtx(&nm, fidx, 1))?
            }
        };
        if exit.is_some() {
            if let Some(ref mut g) = qg {
                g.finish()?;
            }
            return Ok(exit);
        }
    }
    if let Some(ref mut g) = qg {
        g.finish()?;
    }
    Ok(None)
}

pub(crate) fn scan_table_to_scalar_rows(
    tbl: &dyn TableSource,
    ex: &dyn Executor,
    lbl: &str,
    out: &mut Vec<ScalarValue>,
) -> Result<(), E> {
    let bs = tbl.scan(None, &[], ex, cancel::token()).map_err(|e| {
        if cancel::is_engine_cancelled(&e) {
            cancel::cancelled_error()
        } else {
            E::rt_at(lbl, e)
        }
    })?;
    let sh = tbl.table_schema();
    for b in &bs {
        for r in 0..b.len() {
            let p = b.sel.as_ref().map_or(r, |s| s[r] as usize);
            let fs = b.columns.iter().enumerate().map(|(ci, c)| {
                let n = sh
                    .columns
                    .get(ci)
                    .map_or_else(|| format!("col_{ci}"), |cd| cd.name.clone());
                (n.into_boxed_str(), c.slice_row_typed_scalar(p))
            });
            out.push(ScalarValue::Struct(fs.collect()));
        }
    }
    Ok(())
}

pub(crate) fn emit_analyze(o: &CliOptions, lbl: &str, d: &str, t0: Instant) {
    if o.explain_analyze {
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = writeln!(
            io::stderr().lock(),
            "== {lbl} Analyze ==\n{d} wall_ms={ms:.3}"
        );
    }
}

pub(crate) fn existing_file_filter_hint(o: &CliOptions, flt: &str) -> Option<String> {
    if o.filter_file.is_none() && o.files.is_empty() && Path::new(flt).is_file() {
        return Some(format!(
            "'{flt}' is an existing file; pass a filter before the file (e.g. stury '.' {flt}) or use -f {flt} for a script file"
        ));
    }
    None
}

pub(crate) fn resolve_filter(o: &CliOptions) -> Result<(String, String), E> {
    if let Some(ref fp) = o.filter_file {
        return Ok((read_text_file(fp, o.max_memory)?, fp.clone()));
    }
    if let Some(ref flt) = o.filter {
        return Ok((flt.clone(), "<top-level>".into()));
    }
    if o.files.is_empty()
        && !o.null_input
        && io::stdin().is_terminal()
        && io::stdout().is_terminal()
    {
        return Err(E::usage(
            "stury: no filter or input provided (run 'stury --help' for usage)",
        ));
    }
    let id = o.lang.default_identity().ok_or_else(|| {
        E::usage(format!(
            "stury: --{} requires a filter/grammar argument",
            o.lang.name()
        ))
    })?;
    Ok((id.into(), "<default>".into()))
}

pub(crate) fn make_engine(o: &CliOptions) -> QueryEngine {
    let mut qo = QueryOptions::default();
    qo.sql.null_missing_columns = o.null_missing_columns;
    qo.xpath_ns = o.xpath_ns.clone();
    if let Some(d) = o.max_depth {
        qo.sql.max_depth = d.min(stury::lang::sql::MAX_SQL_DEPTH);
    }
    if let Some(m) = o.max_memory {
        qo.engine = EngineConfig {
            memory_limit: m,
            ..qo.engine
        };
    }
    QueryEngine::new().with_options(qo)
}

pub(crate) fn parse_jscalars(b: &[u8], n: &str, u: bool) -> Result<Vec<ScalarValue>, E> {
    let mut out = Vec::new();
    for_each_json(b, n, None, None, u, |_, t, _| {
        out.push(t.to_scalar(0));
        Ok(None)
    })?;
    Ok(out)
}

pub(crate) type ResolvedBindings = (Vec<(String, ScalarValue)>, Vec<ScalarValue>);

pub(crate) fn resolve_bindings(o: &CliOptions) -> Result<ResolvedBindings, E> {
    let mut named: Vec<(String, ScalarValue)> = Vec::new();
    let one = |raw: &str, ctx: &str, err: String| -> Result<ScalarValue, E> {
        let mut vs = parse_jscalars(raw.as_bytes(), ctx, true)?;
        if vs.len() != 1 {
            return Err(E::usage(err));
        }
        Ok(vs.remove(0))
    };
    for b in &o.bindings {
        let (k, v) = match b {
            ArgBinding::Str(k, v) => (k.clone(), ScalarValue::Utf8(v.clone())),
            ArgBinding::Json(k, raw) => (
                k.clone(),
                one(
                    raw,
                    &format!("--argjson {k}"),
                    format!("stury: --argjson {k}: expected a single JSON value"),
                )?,
            ),
            ArgBinding::RawFile(k, p) => (
                k.clone(),
                ScalarValue::Utf8(read_text_file(p, o.max_memory)?),
            ),
            ArgBinding::SlurpFile(k, p) => (
                k.clone(),
                ScalarValue::List(parse_jscalars(
                    read_text_file(p, o.max_memory)?.as_bytes(),
                    p,
                    true,
                )?),
            ),
        };
        if let Some(s) = named.iter_mut().find(|(n, _)| n == &k) {
            s.1 = v;
        } else {
            named.push((k, v));
        }
    }
    let mut pos: Vec<ScalarValue> = o
        .positional_args
        .iter()
        .cloned()
        .map(ScalarValue::Utf8)
        .collect();
    for raw in &o.positional_jsonargs {
        pos.push(one(
            raw,
            "--jsonargs",
            format!("stury: --jsonargs: invalid JSON value '{raw}'"),
        )?);
    }
    Ok((named, pos))
}

pub(crate) fn load_table(p: &str, f: Option<F>, o: &CliOptions) -> Result<Arc<dyn TableSource>, E> {
    if super::db::is_dbsty_dir(p) {
        return super::db::load_dbsty_table(p, None);
    }
    let path_opt = (p != "-").then_some(p);
    let mut src = open_input_bounded(path_opt, o.max_memory, f)?;
    let fmt = src.detect_format(f, path_opt);
    table_source_from_input(src, fmt, o, None)
}

pub(crate) fn table_source_from_input(
    src: InputSource,
    fmt: F,
    o: &CliOptions,
    qg: Option<&mut QuarantineGuard>,
) -> Result<Arc<dyn TableSource>, E> {
    table_source_from_input_ex(src, fmt, o, qg, true)
}

pub(crate) fn table_source_from_input_ex(
    src: InputSource,
    fmt: F,
    o: &CliOptions,
    qg: Option<&mut QuarantineGuard>,
    dsv_count_good: bool,
) -> Result<Arc<dyn TableSource>, E> {
    let nm = src.name().to_owned();
    let rt = |e: EngineError| E::rt_at(&nm, e);
    let co = stury::formats::csv::CsvOptions {
        delimiter: o.delimiter.or((fmt == F::Tsv).then_some(b'\t')),
        quote: o.quote.unwrap_or(b'"'),
        has_header: o.header.or(o.no_header.then_some(false)),
        reject_errors: !o.ragged,
        all_strings: o.all_strings,
        comment: o.comment,
        ..Default::default()
    };
    let ra = |s| into_ra(s, o.max_memory);
    match fmt {
        F::Parquet => Ok(Arc::new(
            stury::ops::query::ParquetTableSource::from_read_at(ra(src)?).map_err(rt)?,
        )),
        F::ArrowIpc => Ok(Arc::new(
            stury::ops::query::ArrowTableSource::from_read_at(ra(src)?).map_err(rt)?,
        )),
        F::Sty => Ok(Arc::new(
            stury::ops::query::StyTableSource::from_read_at(ra(src)?).map_err(rt)?,
        )),
        F::Xlsx | F::Ods => {
            let bytes = src.read_all_bounded(o.max_memory)?;
            let sheet = SheetReader::open(&bytes).map_or_else(
                |_| {
                    o.sheet.as_deref().map_or(SheetSelector::First, |s| {
                        s.parse::<usize>().map_or_else(
                            |_| SheetSelector::Name(s.to_owned()),
                            SheetSelector::Index,
                        )
                    })
                },
                |r| r.select_sheet(o.sheet.as_deref()),
            );
            let sopts = SheetReadOptions {
                sheet,
                has_header: !o.no_header,
                evaluate_formulas: o.eval_formulas,
                ..Default::default()
            };
            Ok(Arc::new(
                stury::ops::query::SheetTableSource::from_bytes_with_options(&bytes, sopts)
                    .map_err(rt)?,
            ))
        }
        F::Csv | F::Tsv => {
            let mut owned_qg = if qg.is_none() {
                QuarantineGuard::open_if_enabled(o)?
            } else {
                None
            };
            let is_local = owned_qg.is_some();
            if let Some(guard) = qg.or(owned_qg.as_mut()) {
                let raw = src.read_all_bounded(o.max_memory)?;
                let delim = co
                    .delimiter
                    .unwrap_or(if fmt == F::Tsv { b'\t' } else { b',' });
                let clean = screen_dsv_bytes(
                    &raw,
                    &nm,
                    DsvScreenOpts {
                        delim,
                        quote: co.quote,
                        comment: co.comment,
                        has_header: co.has_header.unwrap_or(true),
                        ragged: o.ragged,
                        count_good: dsv_count_good,
                    },
                    guard,
                )?;
                if is_local {
                    guard.finish()?;
                }
                let owned: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(clean));
                Ok(Arc::new(
                    CsvTableSource::from_read_at_with_options(owned, co).map_err(rt)?,
                ))
            } else {
                Ok(Arc::new(
                    CsvTableSource::from_read_at_with_options(ra(src)?, co).map_err(rt)?,
                ))
            }
        }
        F::Ndjson => {
            let mut owned_qg = if qg.is_none() {
                QuarantineGuard::open_if_enabled(o)?
            } else {
                None
            };
            let is_local = owned_qg.is_some();
            if let Some(guard) = qg.or(owned_qg.as_mut()) {
                let raw = src.read_all_bounded(o.max_memory)?;
                let clean =
                    screen_ndjson_bytes(&raw, &nm, jopts(o.max_depth, false), o.max_nodes, guard)?;
                if is_local {
                    guard.finish()?;
                }
                let owned: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(clean));
                Ok(Arc::new(
                    NdjsonTableSource::from_read_at(owned).map_err(rt)?,
                ))
            } else {
                Ok(Arc::new(
                    NdjsonTableSource::from_read_at(ra(src)?).map_err(rt)?,
                ))
            }
        }
        other => {
            let raw = maybe_expand_xinclude(
                src.read_all_bounded(o.max_memory)?,
                (nm != "<stdin>").then_some(nm.as_str()),
                other,
                o,
            )?;
            with_tape(&raw, other, &nm, None, &read_opts_from_cli(o), |t| {
                Ok(Arc::new(BatchTableSource::from_tree_tape(t).map_err(rt)?)
                    as Arc<dyn TableSource>)
            })
        }
    }
}

pub(crate) fn prepare_engine(o: &CliOptions) -> Result<QueryEngine, E> {
    let (mut eng, (named, pos)) = (make_engine(o), resolve_bindings(o)?);
    for (k, v) in named {
        eng = eng.with_param(&k, v);
    }
    if o.args_mode_used || !pos.is_empty() {
        eng = eng.with_param("positional", ScalarValue::List(pos));
    }
    for w in &o.with_tables {
        let tbl = if super::db::is_dbsty_dir(&w.path) {
            super::db::load_dbsty_table(&w.path, Some(&w.name))?
        } else {
            load_table(&w.path, w.format, o)?
        };
        eng = eng.with_table(&w.name, tbl);
    }
    Ok(eng)
}

pub(crate) struct PrimaryTable {
    pub(crate) table: Arc<dyn TableSource>,
    pub(crate) len: Option<u64>,
    pub(crate) fmt: F,
    pub(crate) from_stdin: bool,
}

pub(crate) struct DbAttachResult {
    pub(crate) eng: QueryEngine,
    pub(crate) remaining_files: Vec<String>,
    pub(crate) single_primary: Option<Arc<dyn TableSource>>,
    pub(crate) attached_any: bool,
}

/// Detects any `.dbsty/` directory inputs in `o.files`, opens each read-only, attaches every
/// catalog table by name to `eng` under a single pinned snapshot per DB, and returns remaining
/// non-`.dbsty/` files. Sets `single_primary` when exactly one catalog table was attached and no
/// non-`.dbsty/` files remain.
pub(crate) fn attach_dbsty_files(
    o: &CliOptions,
    mut eng: QueryEngine,
) -> Result<DbAttachResult, E> {
    let mut db_dirs = Vec::new();
    let mut remaining_files = Vec::with_capacity(o.files.len());
    for fp in &o.files {
        if super::db::is_dbsty_dir(fp) {
            db_dirs.push(fp.as_str());
        } else {
            remaining_files.push(fp.clone());
        }
    }
    if db_dirs.is_empty() {
        return Ok(DbAttachResult {
            eng,
            remaining_files,
            single_primary: None,
            attached_any: false,
        });
    }
    let mut seen_tables: std::collections::BTreeMap<String, &str> = o
        .with_tables
        .iter()
        .map(|w| (w.name.to_ascii_lowercase(), "--with"))
        .collect();
    let mut total_tables = 0usize;
    let mut last_src: Option<Arc<dyn TableSource>> = None;
    for dir in db_dirs {
        let db = super::db::open_db(dir, false, false)?;
        let tx = Arc::new(db.begin_read().map_err(|e| E::rt_at(dir, e))?);
        for def in tx.tables() {
            let key = def.name.to_ascii_lowercase();
            if let Some(prev) = seen_tables.insert(key, dir) {
                return Err(E::usage(format!(
                    "stury: duplicate table '{}' attached from '{dir}' (already registered by '{prev}')",
                    def.name
                )));
            }
            let src: Arc<dyn TableSource> = Arc::new(
                stury::ops::store::DbTableSource::from_read_tx(Arc::clone(&tx), &def.name)
                    .map_err(|e| E::rt_at(dir, e))?,
            );
            eng = eng.with_table(&def.name, Arc::clone(&src));
            total_tables += 1;
            last_src = Some(src);
        }
    }
    let single_primary = if remaining_files.is_empty() && total_tables == 1 {
        last_src
    } else {
        None
    };
    Ok(DbAttachResult {
        eng,
        remaining_files,
        single_primary,
        attached_any: true,
    })
}

pub(crate) fn probe_primary(
    o: &CliOptions,
    tab_only: bool,
    cfg: Option<&ProjectConfig>,
) -> Result<Option<PrimaryTable>, E> {
    if o.null_input || (tab_only && (o.raw_input || o.slurp)) {
        return Ok(None);
    }
    if !o.files.is_empty() {
        let mut qg = QuarantineGuard::open_if_enabled(o)?;
        let mut sources: Vec<(String, Arc<dyn TableSource>)> = Vec::with_capacity(o.files.len());
        let (mut total_len, mut first_len, mut first_fmt) = (0u64, None, F::Json);
        for (i, fp) in o.files.iter().enumerate() {
            let eff = resolve_opt_for_file(o, cfg, Some(fp));
            let mut src = open_input_bounded(Some(fp), eff.max_memory, eff.from)?;
            let (len, fmt) = (src.byte_len(), src.detect_format(eff.from, Some(fp)));
            if i == 0 {
                (first_len, first_fmt) = (len, fmt);
            }
            if tab_only {
                let ok_nd = fmt == F::Ndjson
                    && len.is_some_and(|l| eff.max_memory.is_none_or(|c| l < (c as u64) / 2))
                    && matches!(&src, InputSource::Random { reader, .. } if peek_read_at(reader.as_ref(), 4096).ok()
                        .and_then(|h| h.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&h).iter().find(|c| !c.is_ascii_whitespace()).copied()) == Some(b'{'));
                if !is_table(fmt) && !ok_nd {
                    return Ok(None);
                }
            }
            total_len = total_len.saturating_add(len.unwrap_or(0));
            let tbl = match table_source_from_input(src, fmt, &eff, qg.as_mut()) {
                Ok(t) => t,
                Err(_) if tab_only && fmt == F::Ndjson => return Ok(None),
                Err(e) => return Err(e),
            };
            sources.push((fp.clone(), tbl));
        }
        if let Some(ref mut g) = qg {
            g.finish()?;
        }
        let (table, len) = if sources.len() == 1 && !o.with_filename {
            (sources.pop().unwrap().1, first_len)
        } else {
            let union = UnionTableSource::new(sources, o.with_filename, o.null_missing_columns)
                .map_err(E::rt)?;
            (Arc::new(union) as Arc<dyn TableSource>, Some(total_len))
        };
        return Ok(Some(PrimaryTable {
            table,
            len,
            fmt: first_fmt,
            from_stdin: false,
        }));
    }
    if !io::stdin().is_terminal() && (!tab_only || o.from.is_some_and(is_table)) {
        let mut src = open_input_bounded(None, o.max_memory, o.from)?;
        let fmt = src.detect_format(o.from, None);
        if tab_only && !is_table(fmt) {
            return Ok(None);
        }
        let b = src.read_all_bounded(o.max_memory)?;
        if !b.is_empty() {
            let n = b.len() as u64;
            let owned = InputSource::Random {
                len: n,
                reader: Arc::new(OwnedReadAt::from_vec(b)),
                name: "<stdin>".into(),
                compression: stury::formats::detect::CompressionKind::None,
                sniff: None,
            };
            let table = table_source_from_input(owned, fmt, o, None)?;
            let table: Arc<dyn TableSource> = if o.with_filename {
                Arc::new(
                    UnionTableSource::new(
                        vec![("<stdin>".into(), table)],
                        true,
                        o.null_missing_columns,
                    )
                    .map_err(E::rt)?,
                )
            } else {
                table
            };
            return Ok(Some(PrimaryTable {
                table,
                len: Some(n),
                fmt,
                from_stdin: true,
            }));
        }
    }
    Ok(None)
}

// ============================================================================
// `validate` / `check` Subcommand (batch continuation + caret snippets)
// ============================================================================

pub(crate) fn validate_one_file(
    o: &CliOptions,
    fp: Option<&str>,
    pool: &LazyExecutor,
    ro: &ReadOptions,
    qg: Option<&mut QuarantineGuard>,
) -> Result<(), E> {
    cancel::check_cancelled()?;
    let mut src = open_input_bounded(fp, o.max_memory, o.from)?;
    let (nm, ex, fmt) = (
        src.name().to_owned(),
        pool.select(src.byte_len()),
        src.detect_format(o.from, fp),
    );
    let sniff = src.sniff_info().cloned();
    if let Some(guard) = qg {
        if fmt == F::Ndjson {
            let po = jopts(o.max_depth, false);
            for_each_line(&mut *into_br(src), &nm, true, o.max_memory, |ln, b| {
                let _ =
                    screen_ndjson_line(b, ln, &nm, po, o.max_nodes, false, guard, |_, _| Ok(()))?;
                Ok(None)
            })?;
            return Ok(());
        }
        if matches!(fmt, F::Csv | F::Tsv) {
            let raw = src.read_all_bounded(o.max_memory)?;
            let delim = o
                .delimiter
                .unwrap_or(if fmt == F::Tsv { b'\t' } else { b',' });
            let quote = o.quote.unwrap_or(b'"');
            let has_header = o.header.unwrap_or(!o.no_header);
            let _ = screen_dsv_bytes(
                &raw,
                &nm,
                DsvScreenOpts {
                    delim,
                    quote,
                    comment: o.comment,
                    has_header,
                    ragged: o.ragged,
                    count_good: true,
                },
                guard,
            )?;
            return Ok(());
        }
    }
    if fmt == F::Ndjson && matches!(src, InputSource::Stream { .. }) {
        let po = jopts(o.max_depth, false);
        for_each_line(&mut *into_br(src), &nm, true, o.max_memory, |ln, b| {
            cancel::check_cancelled()?;
            if o.max_nodes.is_some() {
                let t = fjson::build_with_options(b, po)
                    .map_err(|e| jline_err(&nm, ln, b, e.offset, e.kind))?;
                check_tape_node_cap(&nm, o.max_nodes, &t)?;
            } else {
                fjson::validate_with_options(b, po)
                    .map_err(|e| jline_err(&nm, ln, b, e.offset, e.kind))?;
            }
            Ok(None)
        })?;
        return Ok(());
    }
    if matches!(fmt, F::Csv | F::Tsv) && o.ragged {
        table_source_from_input(src, fmt, o, None)?
            .scan(None, &[], ex, cancel::token())
            .map_err(|e| {
                if cancel::is_engine_cancelled(&e) {
                    cancel::cancelled_error()
                } else {
                    E::rt_at(&nm, e)
                }
            })?;
        return Ok(());
    }
    let raw = maybe_expand_xinclude(src.read_all_bounded(o.max_memory)?, fp, fmt, o)?;
    let hint = auto_detect_hint(sniff.as_ref(), o.from, &raw, fmt);
    if o.max_nodes.is_none() && matches!(fmt, F::Json | F::Ndjson | F::Rfc7464) {
        let po = fjson::ParseOptions {
            max_depth: o.max_depth.unwrap_or(10_000),
            ..Default::default()
        };
        let r = if fmt == F::Json {
            fjson::validate_parallel(&raw, po, ex, cancel::token())
        } else {
            let fr = if fmt == F::Ndjson {
                fjson::Framing::Ndjson
            } else {
                fjson::Framing::Rfc7464
            };
            fjson::validate_stream(
                &raw,
                fr,
                fjson::StreamOptions {
                    parse: po,
                    ..Default::default()
                },
                ex,
                cancel::token(),
            )
            .map(|_| ())
        };
        r.map_err(|e| {
            if cancel::is_cancelled() {
                return cancel::cancelled_error();
            }
            let mut err = jerr(&nm, &raw, e.offset as usize, e.kind, false);
            if let Some(h) = hint {
                err = err.with_hint(h);
            }
            err
        })?;
        return Ok(());
    }
    validate_bytes(&raw, fmt, ro, ex, cancel::token()).map_err(|e| {
        if cancel::is_source_cancelled(&e) {
            cancel::cancelled_error()
        } else {
            source_err_with_snippet(&nm, &raw, e, hint)
        }
    })
}

pub(crate) fn run_validate(o: &CliOptions, cfg: Option<&ProjectConfig>) -> Res {
    if o.walked && o.files.is_empty() {
        if let Some(ci) = CiSession::start_if(CiSession::is_requested(o), o, cfg)? {
            return ci.finish(o);
        }
        return Ok(RunExit::Code(EXIT_OK));
    }
    if !o.null_input && o.files.is_empty() && io::stdin().is_terminal() {
        return Err(E::usage(
            "stury: validate/check requires input file(s) or piped stdin",
        ));
    }
    if o.explicit_lang {
        return Err(E::usage(format!(
            "stury: check does not support --{} (use --sq for declarative checks)",
            o.lang.name()
        )));
    }
    let pool = LazyExecutor::new(o.threads);
    let files = input_files(o);
    let mut qg = QuarantineGuard::open_if_enabled(o)?;

    if let Some(mut ci) = CiSession::start_if(CiSession::is_requested(o), o, cfg)? {
        for fp in files {
            cancel::check_cancelled()?;
            let eff = resolve_opt_for_file(o, cfg, fp);
            let target = fp.unwrap_or("<stdin>");
            ci.report.add_target(target);
            let ro = read_opts_from_cli(&eff);
            if let Err(e) = validate_one_file(&eff, fp, &pool, &ro, qg.as_mut()) {
                if e.exit_code == super::diag::EXIT_SIGINT || is_circuit_breaker_error(&e) {
                    return Err(e);
                }
                ci.report
                    .push(CiFinding::syntax_error(target, &e.message, e.exit_code));
            }
        }
        if let Some(ref mut g) = qg {
            g.finish()?;
        }
        return ci.finish(o);
    }

    if files.len() <= 1 {
        let fp = files[0];
        let eff = resolve_opt_for_file(o, cfg, fp);
        let ro = read_opts_from_cli(&eff);
        validate_one_file(&eff, fp, &pool, &ro, qg.as_mut())?;
        if let Some(ref mut g) = qg {
            g.finish()?;
        }
        return Ok(RunExit::Code(EXIT_OK));
    }
    let (mut had_runtime, mut had_usage) = (false, false);
    for fp in files {
        cancel::check_cancelled()?;
        let eff = resolve_opt_for_file(o, cfg, fp);
        let ro = read_opts_from_cli(&eff);
        if let Err(e) = validate_one_file(&eff, fp, &pool, &ro, qg.as_mut()) {
            if e.exit_code == super::diag::EXIT_SIGINT || is_circuit_breaker_error(&e) {
                return Err(e);
            }
            print_error(&e, o.color);
            if e.exit_code == EXIT_USAGE {
                had_usage = true;
            } else {
                had_runtime = true;
            }
        }
    }
    if let Some(ref mut g) = qg {
        g.finish()?;
    }
    if had_runtime {
        Ok(RunExit::Code(EXIT_RUNTIME))
    } else if had_usage {
        Ok(RunExit::Code(EXIT_USAGE))
    } else {
        Ok(RunExit::Code(EXIT_OK))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OneByteRead<'a>(&'a [u8]);
    impl ByteRead for OneByteRead<'_> {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
            if self.0.is_empty() || buf.is_empty() {
                return Ok(0);
            }
            buf[0] = self.0[0];
            self.0 = &self.0[1..];
            Ok(1)
        }
    }

    #[test]
    fn rfc7464_split_utf8_bom_and_truncated_number_recovery() {
        let data = b"\xEF\xBB\xBF\x1E123\x1E{\"ok\":1}\n";
        let mut r = OneByteRead(data);
        let mut seen = Vec::new();
        for_each_rs_stream(&mut r, "<test>", None, true, |idx, ln, rec| {
            seen.push((idx, ln, rec.to_vec()));
            Ok(None)
        })
        .unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].2, b"{\"ok\":1}\n");

        let mut r_strict = OneByteRead(data);
        assert!(
            for_each_rs_stream(&mut r_strict, "<test>", None, false, |_, _, _| Ok(None)).is_err()
        );
    }
}
