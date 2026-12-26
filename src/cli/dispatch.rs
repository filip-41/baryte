//! Thin CLI execution glue routing `query`, `validate`/`check`, and `edit` into `stury`
//! via `formats::dispatch` without duplicating format switches or engine logic.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use stury::engine::{EngineConfig, EngineError};
use stury::formats::dispatch::{ReadOptions, for_each_doc_tape, validate_bytes, with_doc_tape};
use stury::formats::{json as fjson, make_tree_writer};
use stury::host::{
    ByteRead, ByteWrite, Executor, InlineExecutor, IoError, MonotonicClock, NeverCancel,
    OwnedReadAt, ReadAt, ReadAtByteRead,
};
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags as C, FormatId as F};
use stury::model::write::WriteError;
use stury::model::{SourceError, TreeTape};
use stury::ops::query::{
    BatchTableSource, CsvTableSource, NdjsonTableSource, QueryEngine, QueryError, QueryOptions,
    QueryPlan, TableSource,
};

use super::RunExit;
use super::args::{ArgBinding, CliFactsPolicy, CliOptions, OutputFormat, QueryLang};
use super::diag::{
    CliError as E, EXIT_FALSE_OR_DIRTY, EXIT_NO_OUTPUT, EXIT_OK, EXIT_RUNTIME, line_col,
};
use super::io::{
    InputSource, LazyExecutor, open_input_bounded, open_input_raw, peek_read_at, read_text_file,
    resolve_library_paths, write_in_place_atomic,
};
use super::render::{
    CliBatchSink, OutWriter, SqValueSink, build_write_options, check_binary_stdout_tty,
    is_batch_only, write_nav_result_to_sink,
};

type Res = Result<RunExit, E>;
type OptExit = Result<Option<RunExit>, E>;

struct ByteReadStd<'a>(&'a mut dyn ByteRead);
impl Read for ByteReadStd<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0
            .read(buf)
            .map_err(|e| io::Error::other(e.to_string()))
    }
}

pub(crate) fn map_write_err(err: WriteError) -> Res {
    if matches!(err, WriteError::Io(IoError::BrokenPipe)) {
        return Ok(RunExit::BrokenPipe);
    }
    Err(E::rt(err))
}
pub(crate) fn source_err_to_cli(f: &str, e: SourceError) -> E {
    E::rt_at(f, e)
}
pub(crate) fn input_files(o: &CliOptions) -> Vec<Option<&str>> {
    if o.files.is_empty() {
        vec![None]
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
    match out.write_all(b).and_then(|()| out.flush_final()) {
        Ok(()) => Ok(None),
        Err(e) => map_write_err(WriteError::Io(e)).map(Some),
    }
}
fn exit_status(es: bool, em: u64, tr: Option<bool>) -> u8 {
    if !es {
        return EXIT_OK;
    }
    match tr {
        None if em == 0 => EXIT_NO_OUTPUT,
        Some(false) => EXIT_FALSE_OR_DIRTY,
        _ => EXIT_OK,
    }
}
fn finish_out(out: &mut OutWriter, es: bool, em: u64, tr: Option<bool>) -> Res {
    if let Err(e) = out.flush_final() {
        return map_write_err(WriteError::Io(e));
    }
    Ok(RunExit::Code(exit_status(es, em, tr)))
}
fn into_ra(src: InputSource, mem: Option<usize>) -> Result<Arc<dyn ReadAt>, E> {
    match src {
        InputSource::Random { reader, .. } => Ok(reader),
        InputSource::Stream { .. } => {
            Ok(Arc::new(OwnedReadAt::from_vec(src.read_all_bounded(mem)?)))
        }
    }
}
fn into_br(src: InputSource) -> Box<dyn ByteRead> {
    match src {
        InputSource::Random { reader, .. } => Box::new(ReadAtByteRead::new(reader)),
        InputSource::Stream { reader, .. } => Box::new(reader),
    }
}

fn for_each_line(
    r: &mut dyn ByteRead,
    nm: &str,
    blanks: bool,
    mem: Option<usize>,
    mut f: impl FnMut(i64, &[u8]) -> OptExit,
) -> OptExit {
    let cap = mem.unwrap_or(usize::MAX);
    let mut br = BufReader::new(ByteReadStd(r));
    let (mut buf, mut ln) = (Vec::new(), 0i64);
    loop {
        buf.clear();
        loop {
            let av = br
                .fill_buf()
                .map_err(|e| E::usage(format!("stury: {nm}: {e}")))?;
            if av.is_empty() {
                break;
            }
            let pos = memchr::memchr(b'\n', av);
            let n = pos.map_or(av.len(), |p| p + 1);
            if buf.len().saturating_add(n) > cap {
                return Err(E::rt_at(
                    nm,
                    format!("line exceeds --max-memory ({cap} bytes)"),
                ));
            }
            buf.extend_from_slice(&av[..n]);
            br.consume(n);
            if pos.is_some() {
                break;
            }
        }
        if buf.is_empty() {
            return Ok(None);
        }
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
            let s = buf.strip_suffix(b"\n").unwrap_or(&buf);
            s.strip_suffix(b"\r").unwrap_or(s)
        };
        if let Some(ex) = f(ln, b)? {
            return Ok(Some(ex));
        }
    }
}

fn jerr(f: &str, buf: &[u8], off: usize, k: impl std::fmt::Debug, u: bool) -> E {
    let (l, c) = line_col(buf, off);
    let m = format!("stury: {f}:{l}:{c}: parse error: {k:?}");
    if u {
        E::usage(m)
    } else {
        E::parse_with_snippet(m, buf, off)
    }
}
fn jline_err(f: &str, ln: i64, b: &[u8], off: u64, k: impl std::fmt::Debug) -> E {
    let m = format!("stury: {f}:{ln}:{}: parse error: {k:?}", off + 1);
    E::parse_with_snippet(m, b, off as usize)
}
fn jopts(md: Option<usize>, tr: bool) -> fjson::ParseOptions {
    fjson::ParseOptions {
        max_depth: md.unwrap_or(10_000),
        allow_bom: false,
        allow_trailing: tr,
    }
}

fn check_tape_node_cap(nm: &str, max_nodes: Option<usize>, tape: &TreeTape<'_>) -> Result<(), E> {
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

fn for_each_json(
    raw: &[u8],
    f: &str,
    md: Option<usize>,
    mn: Option<usize>,
    u: bool,
    mut cb: impl FnMut(&[u8], &TreeTape<'_>, i64) -> OptExit,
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

fn for_each_rs(
    bytes: &[u8],
    nm: &str,
    mut cb: impl FnMut(usize, usize, &[u8]) -> OptExit,
) -> OptExit {
    let (bom_len, body) = match bytes.strip_prefix(b"\xEF\xBB\xBF") {
        Some(rest) => (3usize, rest),
        None => (0usize, bytes),
    };
    let lead_ws = body
        .iter()
        .position(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        .unwrap_or(body.len());
    if lead_ws == body.len() {
        return Ok(None);
    }
    if body[lead_ws] != 0x1E {
        let abs = bom_len + lead_ws;
        let (l, c) = line_col(bytes, abs);
        return Err(E::parse_with_snippet(
            format!("stury: {nm}:{l}:{c}: parse error: RFC 7464 must start with 0x1E"),
            bytes,
            abs,
        ));
    }
    let (mut pos, mut idx) = (lead_ws, 0usize);
    while pos < body.len() {
        let s = pos + 1;
        let e = memchr::memchr(0x1E, &body[s..]).map_or(body.len(), |r| s + r);
        let seg = &body[s..e];
        if seg
            .last()
            .is_some_and(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            && let Some(fi) = seg
                .iter()
                .position(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            && (seg[fi] == b'-' || seg[fi].is_ascii_digit())
            && seg[fi..]
                .iter()
                .all(|&b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E'))
        {
            let abs = bom_len + s + fi;
            let (l, c) = line_col(bytes, abs);
            return Err(E::parse_with_snippet(
                format!(
                    "stury: {nm}:{l}:{c}: parse error: RFC 7464 truncated number without trailing whitespace"
                ),
                bytes,
                abs,
            ));
        }
        if !seg.iter().all(u8::is_ascii_whitespace) {
            idx += 1;
            if let Some(ex) = cb(idx, bom_len + s, seg)? {
                return Ok(Some(ex));
            }
        }
        pos = e;
    }
    Ok(None)
}

fn is_table(f: F) -> bool {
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

fn read_opts_from_cli(o: &CliOptions) -> ReadOptions {
    ReadOptions {
        delimiter: o.delimiter,
        max_depth: o.max_depth,
        max_nodes: o.max_nodes,
        ..Default::default()
    }
}

fn with_tape<R>(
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
        DocW::Src(s) => E::rt_at(nm, s),
        DocW::Cli(c) => c,
        DocW::Stop(_) => unreachable!(),
    })
}

fn for_each_doc(
    raw: &[u8],
    fmt: F,
    nm: &str,
    ro: &ReadOptions,
    mut f: impl FnMut(&TreeTape<'_>) -> OptExit,
) -> OptExit {
    match for_each_doc_tape::<DocW>(raw, fmt, ro, |t, _| {
        f(t).map_err(DocW::Cli)?
            .map_or(Ok(()), |ex| Err(DocW::Stop(ex)))
    }) {
        Ok(()) => Ok(None),
        Err(DocW::Stop(e)) => Ok(Some(e)),
        Err(DocW::Src(s)) => Err(E::rt_at(nm, s)),
        Err(DocW::Cli(c)) => Err(c),
    }
}

#[derive(Clone, Copy)]
struct DocCtx<'a>(&'a str, i64, i64);

enum Item<'a> {
    Raw(&'a str),
    Json(&'a [u8], &'a TreeTape<'a>),
    Scalar(ScalarValue),
    Table(Arc<dyn TableSource>),
    Doc(&'a [u8], F),
}

fn collect_inputs(
    o: &CliOptions,
    ex: &LazyExecutor,
    pt: Option<&PrimaryTable>,
) -> Result<Vec<ScalarValue>, E> {
    let mut out = Vec::new();
    let mut u = o.clone();
    u.slurp = false;
    let _ = drive_inputs(&u, ex, pt, false, |it, ctx| {
        match it {
            Item::Raw(s) => out.push(ScalarValue::Utf8(s.to_owned())),
            Item::Json(_, t) => out.push(t.to_scalar(0)),
            Item::Scalar(s) => out.push(s),
            Item::Table(t) => {
                scan_table_to_scalar_rows(t.as_ref(), ex.select(None), ctx.0, &mut out)?
            }
            Item::Doc(raw, f) => {
                let ro = read_opts_from_cli(o);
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

fn drive_inputs(
    o: &CliOptions,
    ex: &LazyExecutor,
    pt: Option<&PrimaryTable>,
    ndjson_tbl: bool,
    mut visit: impl FnMut(Item<'_>, DocCtx<'_>) -> OptExit,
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
        let all = ScalarValue::List(collect_inputs(o, ex, pt)?);
        return visit(Item::Scalar(all), DocCtx(first, 0, 1));
    }
    if let Some(p) = pt
        && p.from_stdin
        && is_table(p.fmt)
    {
        return visit(Item::Table(Arc::clone(&p.table)), DocCtx("<stdin>", 0, 1));
    }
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
        let mut src = open_input_bounded(*fp, o.max_memory, o.from)?;
        let nm = src.name().to_owned();
        let fmt = src.detect_format(o.from, *fp);
        let exit = match fmt {
            F::Ndjson => {
                let po = jopts(o.max_depth, false);
                let (mut r, mut rows, mut dec) =
                    (into_br(src), None::<Vec<ScalarValue>>, !ndjson_tbl);
                let res = for_each_line(&mut *r, &nm, true, o.max_memory, |ln, b| {
                    let t = fjson::build_with_options(b, po)
                        .map_err(|e| jline_err(&nm, ln, b, e.offset, e.kind))?;
                    check_tape_node_cap(&nm, o.max_nodes, &t)?;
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
                let (b, po) = (
                    src.read_all_bounded(o.max_memory)?,
                    jopts(o.max_depth, false),
                );
                for_each_rs(&b, &nm, |ri, _, seg| {
                    match fjson::build_with_options(seg, po) {
                        Ok(t) => {
                            check_tape_node_cap(&nm, o.max_nodes, &t)?;
                            visit(Item::Json(seg, &t), DocCtx(&nm, fidx, ri as i64))
                        }
                        Err(e) => {
                            let _ = writeln!(
                                io::stderr().lock(),
                                "stury: {nm}: skipping corrupt RFC 7464 record: {:?}",
                                e.kind
                            );
                            Ok(None)
                        }
                    }
                })?
            }
            f if is_table(f) => visit(
                Item::Table(table_source_from_input(src, f, o)?),
                DocCtx(&nm, fidx, 1),
            )?,
            F::Json => {
                let raw = src.read_all_bounded(o.max_memory)?;
                for_each_json(&raw, &nm, o.max_depth, o.max_nodes, false, |s, t, ln| {
                    visit(Item::Json(s, t), DocCtx(&nm, fidx, ln))
                })?
            }
            f => {
                let raw = src.read_all_bounded(o.max_memory)?;
                visit(Item::Doc(&raw, f), DocCtx(&nm, fidx, 1))?
            }
        };
        if exit.is_some() {
            return Ok(exit);
        }
    }
    Ok(None)
}

pub(crate) fn scan_table_to_scalar_rows(
    tbl: &dyn TableSource,
    ex: &dyn Executor,
    lbl: &str,
    out: &mut Vec<ScalarValue>,
) -> Result<(), E> {
    let bs = tbl
        .scan(None, &[], ex, &NeverCancel)
        .map_err(|e| E::rt_at(lbl, e))?;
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

fn emit_analyze(o: &CliOptions, lbl: &str, d: &str, t0: Instant) {
    if o.explain_analyze {
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = writeln!(
            io::stderr().lock(),
            "== {lbl} Analyze ==\n{d} wall_ms={ms:.3}"
        );
    }
}

fn resolve_filter(o: &CliOptions) -> Result<(String, String), E> {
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

fn make_engine(o: &CliOptions) -> QueryEngine {
    let mut qo = QueryOptions::default();
    qo.sql.null_missing_columns = o.null_missing_columns;
    if let Some(d) = o.max_depth {
        qo.sql.max_depth = d;
    }
    if let Some(m) = o.max_memory {
        qo.engine = EngineConfig {
            memory_limit: m,
            ..qo.engine
        };
    }
    QueryEngine::new().with_options(qo)
}

pub(crate) fn run_query(o: &CliOptions) -> Res {
    if o.in_place || o.check {
        return run_edit(o);
    }
    if let Some(OutputFormat::Format(out_f)) = o.to {
        check_binary_stdout_tty(o, out_f)?;
    }
    if o.stream {
        if o.lang != QueryLang::Jq {
            return Err(E::usage(format!(
                "stury: --stream requires --jq (cannot be used with --{})",
                o.lang.name()
            )));
        }
        return run_json_stream(o);
    }
    match o.lang {
        QueryLang::Sq => run_sq(o),
        QueryLang::Jq => run_jq(o),
        QueryLang::Sql => run_sql(o),
        QueryLang::JsonPath | QueryLang::XPath | QueryLang::Css => run_nav(o),
        QueryLang::Peg => run_peg(o),
    }
}

// ============================================================================
// Zero-DOM JSON `--stream` / `--stream-errors`
// ============================================================================

fn fused_fromstream_depth(flt: &str) -> Option<usize> {
    let inn = flt
        .trim()
        .strip_prefix("fromstream")?
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?
        .trim();
    if inn == "inputs" {
        return Some(0);
    }
    let (l, r) = inn.split_once('|')?;
    let d = l.trim().parse::<usize>().ok().filter(|&d| d > 0)?;
    let arg = r
        .trim()
        .strip_prefix("truncate_stream")?
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?
        .trim();
    (arg == "inputs").then_some(d)
}

enum StreamSink {
    Raw(
        Box<dyn stury::model::write::FormatWriter>,
        u64,
        Option<bool>,
    ),
    Jq(Box<JqRunner>),
}
impl StreamSink {
    fn emit(&mut self, sc: &ScalarValue, out: &mut OutWriter) -> OptExit {
        match self {
            Self::Raw(w, em, tr) => match w.write_scalar(sc, out) {
                Ok(_) => {
                    let _ = out.maybe_flush();
                    *em += 1;
                    *tr = Some(!matches!(sc, ScalarValue::Null | ScalarValue::Bool(false)));
                    Ok(None)
                }
                Err(e) => map_write_err(e).map(Some),
            },
            Self::Jq(r) => {
                let mut st = VmStore::new(b"");
                let h = st.from_scalar(sc);
                r.run_one(h, &mut st, None, Vec::new(), out).map(|(e, _)| e)
            }
        }
    }
    fn emit_cb(&mut self, sc: &ScalarValue, out: &mut OutWriter, stop: &mut Option<Res>) -> bool {
        match self.emit(sc, out) {
            Ok(None) => true,
            Ok(Some(e)) => {
                *stop = Some(Ok(e));
                false
            }
            Err(e) => {
                *stop = Some(Err(e));
                false
            }
        }
    }
    fn finish(self, out: &mut OutWriter) -> Result<(u64, Option<bool>), WriteError> {
        match self {
            Self::Raw(mut w, em, tr) => w.finish(out).map(|_| (em, tr)),
            Self::Jq(mut r) => r.fmt.finish(out).map(|()| (r.emitted, r.last_truthy)),
        }
    }
}

fn run_json_stream(o: &CliOptions) -> Res {
    use stury::ops::query::{JsonStreamConfig, StreamEvent, stream_json_zero_dom};
    let (out_f, wopts) = build_write_options(o);
    let mut out = OutWriter::for_options(o)?;
    let cfg = JsonStreamConfig {
        stream_errors: o.stream_errors,
        max_depth: o.max_depth.unwrap_or(512),
        max_nodes: o.max_nodes.unwrap_or(0),
    };
    let (flt, lbl) = if o.filter.is_some() || o.filter_file.is_some() {
        resolve_filter(o)?
    } else {
        (".".into(), "<default>".into())
    };
    let mut stop: Option<Res> = None;
    if o.null_input
        && !o.slurp
        && !o.stream_errors
        && let Some(d) = fused_fromstream_depth(&flt)
    {
        let mut raw = StreamSink::Raw(make_tree_writer(out_f, wopts).map_err(E::use_err)?, 0, None);
        for fp in input_files(o) {
            let b = open_input_bounded(fp, o.max_memory, o.from)?.read_all_bounded(o.max_memory)?;
            let r = fjson::stream::stream_json_fused_truncated(&b, d, cfg, |v| {
                raw.emit_cb(&v, &mut out, &mut stop)
            });
            if let Some(s) = stop {
                return s;
            }
            r.map_err(|m| E::runtime(format!("stury: parse error: {m}")))?;
        }
        let (em, tr) = match raw.finish(&mut out) {
            Ok(x) => x,
            Err(e) => return map_write_err(e),
        };
        return finish_out(&mut out, o.exit_status, em, tr);
    }
    let mut sink = if flt != "." {
        let (vars, names) = build_jq_bindings(o)?;
        let sp = resolve_library_paths(&o.lib_paths);
        let c = compile_jq_cli(o, &flt, &lbl, &names, &sp, o.explain || o.explain_analyze)?;
        if explain_jq(o, &c, jq_hybrid_eligibility(o, &c, &vars, out_f, &wopts)) {
            return Ok(RunExit::Code(EXIT_OK));
        }
        StreamSink::Jq(Box::new(JqRunner::new(
            o,
            make_engine(o),
            c,
            vars,
            sp,
            out_f,
            wopts,
        )?))
    } else {
        if o.explain && !o.explain_analyze {
            let _ = writeln!(
                io::stderr().lock(),
                "== jq Route ==\nmode=jq-vm hybrid_skipped=stream instructions=0 globals=0"
            );
            return Ok(RunExit::Code(EXIT_OK));
        }
        StreamSink::Raw(make_tree_writer(out_f, wopts).map_err(E::use_err)?, 0, None)
    };
    let uses_in = matches!(&sink, StreamSink::Jq(r) if jq_uses_inputs(&r.c.program));
    let (mut ok_ev, mut err_ev) = (0u64, 0u64);
    if o.null_input && !uses_in {
        if let Some(ex) = sink.emit(&ScalarValue::Null, &mut out)? {
            return Ok(ex);
        }
    } else {
        let (collect, mut acc) = (uses_in || o.slurp, Vec::new());
        for fp in input_files(o) {
            let b = open_input_bounded(fp, o.max_memory, o.from)?.read_all_bounded(o.max_memory)?;
            let r = stream_json_zero_dom(&b, cfg, |ev| {
                let p = match &ev {
                    StreamEvent::Leaf { path, .. }
                    | StreamEvent::Close { path }
                    | StreamEvent::Error { path, .. } => {
                        ScalarValue::List(path.iter().map(|s| s.to_scalar()).collect())
                    }
                };
                let sc = ScalarValue::List(match ev {
                    StreamEvent::Leaf { value, .. } => {
                        ok_ev += 1;
                        vec![p, value]
                    }
                    StreamEvent::Close { .. } => {
                        ok_ev += 1;
                        vec![p]
                    }
                    StreamEvent::Error { message, .. } => {
                        err_ev += 1;
                        vec![ScalarValue::Utf8(message), p]
                    }
                });
                if collect {
                    acc.push(sc);
                    true
                } else {
                    sink.emit_cb(&sc, &mut out, &mut stop)
                }
            });
            if let Some(s) = stop {
                return s;
            }
            r.map_err(|m| E::runtime(format!("stury: parse error: {m}")))?;
        }
        if uses_in {
            if let StreamSink::Jq(ref mut r) = sink {
                let ins = if o.slurp {
                    vec![ScalarValue::List(acc)]
                } else {
                    acc
                };
                if let Some(ex) = r.run_with_inputs(o, &ins, &mut out)? {
                    return Ok(ex);
                }
            }
        } else if o.slurp
            && let Some(ex) = sink.emit(&ScalarValue::List(acc), &mut out)?
        {
            return Ok(ex);
        }
    }
    let (em, tr) = match sink.finish(&mut out) {
        Ok(x) => x,
        Err(e) => return map_write_err(e),
    };
    if o.stream_errors && err_ev > 0 && ok_ev == 0 {
        return out
            .flush_final()
            .map(|()| RunExit::Code(EXIT_RUNTIME))
            .or_else(|e| map_write_err(WriteError::Io(e)));
    }
    finish_out(&mut out, o.exit_status, em, tr)
}

// ============================================================================
// jq 1.8.2 Execution
// ============================================================================

use stury::engine::vm::{JqRunConfig, JqRuntimeHooks, JqSession, ValueHandle, VmStore};
use stury::lang::jq::{CompiledJq, DEFAULT_MAX_JQ_DEPTH, JqCompileOptions};

fn jq_uses_inputs(p: &stury::ir::JqProgram) -> bool {
    p.code
        .iter()
        .any(|i| i.reg_a == 0 && matches!(p.builtin_name(*i), Some("input" | "inputs")))
}
fn jq_uses_hooks(p: &stury::ir::JqProgram, vars: &BTreeMap<String, ScalarValue>) -> bool {
    p.code.iter().any(|i| match i.op {
        stury::ir::Op::LoadGlobal => p.globals.get(i.imm32 as usize).is_some_and(|g| {
            matches!(
                g.as_str(),
                "ENV" | "DOCINDEX" | "FILEINDEX" | "FILENAME" | "ARGS"
            ) || vars.contains_key(g)
        }),
        stury::ir::Op::CallBuiltin => matches!(
            p.builtin_name(*i),
            Some(
                "input_filename" | "input_line_number" | "debug" | "stderr" | "modulemeta" | "env"
            )
        ),
        _ => false,
    })
}
fn jq_cfg(o: &CliOptions) -> JqRunConfig {
    let mut c = JqRunConfig {
        exit_status: o.exit_status,
        ..Default::default()
    };
    if let Some(s) = o.max_steps {
        c.max_steps = s;
    }
    if let Some(m) = o.max_memory {
        c.max_mem_bytes = m;
    }
    c
}
fn compile_jq_cli(
    o: &CliOptions,
    flt: &str,
    lbl: &str,
    vars: &[String],
    paths: &[String],
    hybrid: bool,
) -> Result<CompiledJq, E> {
    let sr: Vec<&str> = paths.iter().map(String::as_str).collect();
    let vr: Vec<&str> = vars.iter().map(String::as_str).collect();
    let loader = super::io::FsModuleLoader;
    let copts = JqCompileOptions {
        file_name: lbl,
        max_depth: o.max_depth.unwrap_or(DEFAULT_MAX_JQ_DEPTH),
        variables: &vr,
        search_paths: &sr,
        loader: (!(sr.is_empty() && o.filter_file.is_none())).then_some(&loader),
        enable_hybrid_split: hybrid,
    };
    stury::lang::jq::compile_jq_with_options(flt, &copts)
        .map_err(|e| E::compile(format!("{e}"), Some(flt), Some(e.offset)))
}
fn map_jq_out(o: &stury::ops::query::JqStreamOutcome, out: &mut OutWriter) -> OptExit {
    if o.broken_pipe {
        return Ok(Some(RunExit::BrokenPipe));
    }
    if o.halted {
        if let Some(ref e) = o.error
            && !e.message.is_empty()
        {
            let _ = writeln!(io::stderr().lock(), "{e}");
        }
        let _ = out.flush_final();
        return Ok(Some(RunExit::Code(o.exit_code as u8)));
    }
    if let Some(ref e) = o.error {
        let _ = out.flush_final();
        return Err(E::with_code(e.exit_code as u8, format!("{e}")));
    }
    Ok(None)
}

struct JqRunner {
    eng: QueryEngine,
    c: CompiledJq,
    vars: BTreeMap<String, ScalarValue>,
    paths: Vec<String>,
    env_map: BTreeMap<String, String>,
    cfg: JqRunConfig,
    clock: MonotonicClock,
    fmt: super::render::HandleFormatter,
    chunk: usize,
    emitted: u64,
    last_truthy: Option<bool>,
    doc_idx: i64,
}
impl JqRunner {
    fn new(
        o: &CliOptions,
        eng: QueryEngine,
        c: CompiledJq,
        vars: BTreeMap<String, ScalarValue>,
        paths: Vec<String>,
        out_f: F,
        wopts: stury::model::write::WriteOptions,
    ) -> Result<Self, E> {
        let env_map = if c.program.globals.iter().any(|g| g == "ENV") {
            env::vars().collect()
        } else {
            BTreeMap::new()
        };
        let fmt = super::render::HandleFormatter::new(out_f, wopts).map_err(E::use_err)?;
        let chunk = if o.unbuffered { 1 } else { 64 };
        Ok(Self {
            eng,
            c,
            vars,
            paths,
            env_map,
            cfg: jq_cfg(o),
            clock: MonotonicClock::new(),
            fmt,
            chunk,
            emitted: 0,
            last_truthy: None,
            doc_idx: 0,
        })
    }
    fn run_one(
        &mut self,
        h: ValueHandle,
        st: &mut VmStore<'_>,
        ctx: Option<DocCtx<'_>>,
        extra: Vec<ValueHandle>,
        out: &mut OutWriter,
    ) -> Result<(Option<RunExit>, usize), E> {
        let loader = super::io::FsModuleLoader;
        let meta = |n: &str| {
            let r: Vec<&str> = self.paths.iter().map(String::as_str).collect();
            let opts = JqCompileOptions {
                search_paths: &r,
                loader: Some(&loader),
                ..Default::default()
            };
            stury::lang::jq::inspect_module_meta(n, &opts).map_err(|e| format!("{e}"))
        };
        let mut sess = JqSession::new(&self.c.program);
        let vars = self
            .vars
            .iter()
            .map(|(k, v)| (k.clone(), st.from_scalar(v)))
            .collect();
        let (fname, fidx, ln) = ctx.map_or((None, 0, 1), |c| (Some(c.0.into()), c.1, c.2));
        let mut hooks = JqRuntimeHooks {
            clock: Some(&self.clock),
            cancel: Some(&NeverCancel),
            env: self.env_map.clone(),
            vars,
            extra_inputs: extra,
            input_filename: fname,
            input_line_number: ln,
            doc_index: self.doc_idx,
            file_index: fidx,
            modulemeta_hook: Some(&meta),
            ..Default::default()
        };
        let o = self.eng.eval_jq_stream(
            &mut sess,
            h,
            st,
            self.cfg,
            &mut hooks,
            self.chunk,
            |vh, s| self.fmt.emit(vh, s, out),
        );
        self.doc_idx += 1;
        if !hooks.debug_out.is_empty() {
            let mut se = io::stderr().lock();
            for l in &hooks.debug_out {
                let _ = writeln!(se, "{l}");
            }
        }
        self.emitted += o.emitted;
        if o.last_truthy.is_some() {
            self.last_truthy = o.last_truthy;
        }
        Ok((map_jq_out(&o, out)?, sess.inputs_consumed()))
    }
    fn run_with_inputs(
        &mut self,
        o: &CliOptions,
        vals: &[ScalarValue],
        out: &mut OutWriter,
    ) -> OptExit {
        let first = o.files.first().map_or("<stdin>", String::as_str);
        let mut cur = 0usize;
        loop {
            let mut st = VmStore::new(b"");
            let (fh, rest, ln) = if o.null_input {
                (ValueHandle::NULL, vals, 1i64)
            } else if cur < vals.len() {
                (
                    st.from_scalar(&vals[cur]),
                    &vals[cur + 1..],
                    (cur + 1) as i64,
                )
            } else {
                return Ok(None);
            };
            let extra = rest.iter().map(|v| st.from_scalar(v)).collect();
            let (ex, used) = self.run_one(fh, &mut st, Some(DocCtx(first, 0, ln)), extra, out)?;
            if ex.is_some() || o.null_input {
                return Ok(ex);
            }
            cur = cur.saturating_add(1 + used);
        }
    }
}

fn parse_jscalars(b: &[u8], n: &str, u: bool) -> Result<Vec<ScalarValue>, E> {
    let mut out = Vec::new();
    for_each_json(b, n, None, None, u, |_, t, _| {
        out.push(t.to_scalar(0));
        Ok(None)
    })?;
    Ok(out)
}

type ResolvedBindings = (Vec<(String, ScalarValue)>, Vec<ScalarValue>);

fn resolve_bindings(o: &CliOptions) -> Result<ResolvedBindings, E> {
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

fn build_jq_bindings(o: &CliOptions) -> Result<(BTreeMap<String, ScalarValue>, Vec<String>), E> {
    let (named, pos) = resolve_bindings(o)?;
    let (mut vars, mut nf) = (BTreeMap::new(), Vec::with_capacity(named.len()));
    for (n, v) in named {
        nf.push((n.clone().into_boxed_str(), v.clone()));
        vars.insert(n, v);
    }
    vars.insert(
        "ARGS".into(),
        ScalarValue::Struct(vec![
            ("positional".into(), ScalarValue::List(pos)),
            ("named".into(), ScalarValue::Struct(nf)),
        ]),
    );
    let names = vars.keys().cloned().collect();
    Ok((vars, names))
}

fn fast_json_skip_reason(
    f: F,
    w: &stury::model::write::WriteOptions,
    o: &CliOptions,
) -> Option<&'static str> {
    let fr = matches!(
        w.framing,
        None | Some(stury::model::format::RecordFraming::Newline)
    );
    match () {
        _ if !matches!(f, F::Json | F::Ndjson) => Some("output-format"),
        _ if !w.compact => Some("pretty-output"),
        _ if w.color => Some("color-output"),
        _ if w.raw_output || w.join_output || w.nul_terminated => Some("raw-output"),
        _ if w.sort_keys || w.ascii || o.unbuffered || !fr => Some("output-options"),
        _ => None,
    }
}

/// Returns `Ok(true)` for tabular hybrid, `Ok(false)` for single-file NDJSON hybrid, or `Err(why)`.
fn jq_hybrid_eligibility(
    o: &CliOptions,
    c: &CompiledJq,
    vars: &BTreeMap<String, ScalarValue>,
    out_f: F,
    wopts: &stury::model::write::WriteOptions,
) -> Result<bool, &'static str> {
    let Some(ref h) = c.hybrid else {
        return Err(c.hybrid_decline_reason.unwrap_or("non-columnar-op"));
    };
    let fp = o.files.first().map(String::as_str);
    let fmt = o.from.or_else(|| super::io::detect_format_from_path(fp));
    let out_skip = fast_json_skip_reason(out_f, wopts, o);
    match () {
        _ if o.stream => Err("stream"),
        _ if o.null_input => Err("null-input"),
        _ if o.raw_input => Err("raw-input"),
        _ if o.slurp => Err("slurp"),
        _ if !o.with_tables.is_empty() => Err("with-tables"),
        _ if jq_uses_hooks(&c.program, vars) => Err("runtime-hooks"),
        _ if jq_uses_inputs(&c.program) => Err("uses-inputs"),
        _ if h.prefix.iterates_root => Err("iterates-root"),
        _ if o.files.len() > 1 => Err("multi-file"),
        _ if out_skip.is_some() => Err(out_skip.unwrap()),
        _ if fmt.is_some_and(is_table) => Ok(true),
        _ if o.files.is_empty() => Err("stdin-input"),
        _ if fmt.is_some_and(|f| f != F::Ndjson) => Err("non-tabular-format"),
        _ if o.max_depth.is_some() || o.max_nodes.is_some() => Err("parse-limits"),
        _ if h.residual_tail.is_some() => Err("residual-tail"),
        _ if !h.prefix.has_project() => Err("no-projection"),
        _ => Ok(false),
    }
}

fn explain_jq(o: &CliOptions, c: &CompiledJq, hybrid_elig: Result<bool, &'static str>) -> bool {
    if !(o.explain || o.explain_analyze) {
        return false;
    }
    let mut se = io::stderr().lock();
    let (m, k, w) = match (c.hybrid.is_some(), hybrid_elig) {
        (true, Ok(_)) => ("hybrid-columnar-prefix", "", ""),
        (true, Err(w)) => ("jq-vm", " hybrid_skipped=", w),
        (false, Err(w)) => ("jq-vm", " reason=", w),
        _ => unreachable!(),
    };
    let _ = writeln!(
        se,
        "== jq Route ==\nmode={m}{k}{w} instructions={} globals={}",
        c.program.code.len(),
        c.program.globals.len()
    );
    if hybrid_elig.is_ok()
        && let Some(ref h) = c.hybrid
    {
        let cols: Option<Vec<_>> = (o.files.len() == 1)
            .then(|| load_table(&o.files[0], o.from, o).ok())
            .flatten()
            .map(|t| {
                t.table_schema()
                    .columns
                    .into_iter()
                    .map(|c| (c.name, c.logical_type))
                    .collect()
            });
        let prev: Vec<_> = h
            .prefix
            .referenced_cols
            .iter()
            .map(|n| (n.clone(), stury::model::columnar::LogicalType::Int64))
            .collect();
        if let Some((p, _, _, _)) = cols
            .as_deref()
            .and_then(|cs| h.prefix.build_plan_arena(cs))
            .or_else(|| h.prefix.build_plan_arena(&prev))
        {
            let _ = writeln!(
                se,
                "== jq Columnar Prefix ==\n{}",
                stury::engine::opt::format_plan_tree(&p)
            );
        }
        if let Some(t) = &h.residual_tail {
            let (i, g) = (t.code.len(), t.globals.len());
            let _ = writeln!(se, "residual_tail=jq-vm instructions={i} globals={g}");
        } else {
            let _ = writeln!(se, "residual_tail=none");
        }
    }
    o.explain && !o.explain_analyze
}

fn run_jq(o: &CliOptions) -> Res {
    let (flt, lbl) = resolve_filter(o)?;
    let (mut vars, mut names) = build_jq_bindings(o)?;
    let (mut eng, ex) = (make_engine(o), LazyExecutor::new(o.threads));
    for w in &o.with_tables {
        let tbl = load_table(&w.path, w.format, o)?;
        eng = eng.with_table(&w.name, Arc::clone(&tbl));
        let mut rows = Vec::new();
        scan_table_to_scalar_rows(
            tbl.as_ref(),
            &InlineExecutor,
            &format!("--with {}", w.name),
            &mut rows,
        )?;
        vars.insert(w.name.clone(), ScalarValue::List(rows));
        if !names.iter().any(|n| n == &w.name) {
            names.push(w.name.clone());
        }
    }
    let sp = resolve_library_paths(&o.lib_paths);
    let c = compile_jq_cli(o, &flt, &lbl, &names, &sp, true)?;
    let (out_f, wopts) = build_write_options(o);
    let hybrid_elig = jq_hybrid_eligibility(o, &c, &vars, out_f, &wopts);
    if explain_jq(o, &c, hybrid_elig) {
        return Ok(RunExit::Code(EXIT_OK));
    }

    let (mut out, cfg, clock, t0) = (
        OutWriter::for_options(o)?,
        jq_cfg(o),
        MonotonicClock::new(),
        Instant::now(),
    );
    let mut route = "jq-vm";
    let fast_json = fast_json_skip_reason(out_f, &wopts, o).is_none();
    if hybrid_elig == Ok(false) {
        let fp = Some(o.files[0].as_str());
        if o.from
            .or_else(|| super::io::detect_format_from_path(fp))
            .is_none_or(|f| f == F::Ndjson)
            && let Ok(mut src) = open_input_bounded(fp, o.max_memory, o.from)
            && let InputSource::Random {
                ref reader,
                ref name,
                len,
            } = src
            && o.max_memory.is_none_or(|m| len < (m as u64) / 2)
        {
            let (reader, name) = (Arc::clone(reader), name.clone());
            if src.detect_format(o.from, fp) == F::Ndjson
                && let Ok(tbl) = NdjsonTableSource::from_read_at(reader)
            {
                let est = tbl.row_count_hint().unwrap_or(0) as u64;
                let he = make_engine(o).with_primary(Arc::new(tbl));
                match he.try_query_jq_table_hybrid_into_json(
                    &c,
                    cfg,
                    ex.select(Some(len)),
                    &NeverCancel,
                    &clock,
                    &mut out,
                ) {
                    Ok(Some(oc)) => {
                        if !oc.broken_pipe {
                            let d = format!(
                                "route=hybrid-columnar-prefix inputs={} outputs={}",
                                est.max(oc.emitted),
                                oc.emitted
                            );
                            emit_analyze(o, "jq", &d, t0);
                        }
                        if let Some(ex) = map_jq_out(&oc, &mut out)? {
                            return Ok(ex);
                        }
                        return out
                            .flush_final()
                            .map(|()| RunExit::Code(oc.exit_code as u8))
                            .or_else(|e| map_write_err(WriteError::Io(e)));
                    }
                    Ok(None)
                    | Err(QueryError::Engine(EngineError::Source(_) | EngineError::OutOfMemory)) => {
                        route = "jq-vm-fallback"
                    }
                    Err(e) => {
                        let _ = out.flush_final();
                        return Err(E::rt_at(&name, e));
                    }
                }
            }
        }
    }

    let uses_in = jq_uses_inputs(&c.program);
    let mut r = JqRunner::new(o, eng, c, vars, sp, out_f, wopts)?;
    if o.null_input && !uses_in {
        let mut st = VmStore::new(b"");
        if let (Some(ex), _) = r.run_one(ValueHandle::NULL, &mut st, None, Vec::new(), &mut out)? {
            return Ok(ex);
        }
    } else if uses_in {
        let vals = collect_inputs(o, &ex, None)?;
        if let Some(ex) = r.run_with_inputs(o, &vals, &mut out)? {
            return Ok(ex);
        }
    } else if let Some(ex) = drive_inputs(o, &ex, None, false, |it, ctx| match it {
        Item::Json(s, t) => {
            let mut st = VmStore::new(s);
            let h = ValueHandle::from_tree_node(st.attach_tape(t), 0);
            r.run_one(h, &mut st, Some(ctx), Vec::new(), &mut out)
                .map(|(e, _)| e)
        }
        Item::Table(tbl) => {
            if hybrid_elig == Ok(true)
                || (r.c.hybrid.is_none()
                    && fast_json
                    && o.with_tables.is_empty()
                    && !jq_uses_hooks(&r.c.program, &r.vars))
            {
                let est = tbl.row_count_hint().unwrap_or(0) as u64;
                let te = make_engine(o).with_primary(Arc::clone(&tbl));
                let oc = te
                    .query_jq_table_into_json(
                        &r.c,
                        r.cfg,
                        ex.select(None),
                        &NeverCancel,
                        &r.clock,
                        &mut out,
                    )
                    .map_err(|e| E::rt_at(ctx.0, e))?;
                if oc.used_hybrid_prefix {
                    route = "hybrid-columnar-prefix";
                }
                r.doc_idx += est.max(oc.emitted) as i64;
                r.emitted += oc.emitted;
                if oc.last_truthy.is_some() {
                    r.last_truthy = oc.last_truthy;
                }
                return map_jq_out(&oc, &mut out);
            }
            let mut rows = Vec::new();
            scan_table_to_scalar_rows(tbl.as_ref(), ex.select(None), ctx.0, &mut rows)?;
            for (ri, row) in rows.iter().enumerate() {
                let mut st = VmStore::new(b"");
                let h = st.from_scalar(row);
                if let (Some(ex), _) = r.run_one(
                    h,
                    &mut st,
                    Some(DocCtx(ctx.0, ctx.1, ri as i64 + 1)),
                    Vec::new(),
                    &mut out,
                )? {
                    return Ok(Some(ex));
                }
            }
            Ok(None)
        }
        Item::Doc(raw, f) => {
            let mut idx = 0i64;
            let ro = read_opts_from_cli(o);
            for_each_doc(raw, f, ctx.0, &ro, |t| {
                idx += 1;
                if matches!(
                    t.nodes().first().and_then(|n| n.kind()),
                    Some(stury::model::NodeKind::Document | stury::model::NodeKind::Element)
                ) {
                    let mut st = VmStore::new(b"");
                    let h = st.from_scalar(&t.to_scalar(0));
                    return r
                        .run_one(
                            h,
                            &mut st,
                            Some(DocCtx(ctx.0, ctx.1, idx)),
                            Vec::new(),
                            &mut out,
                        )
                        .map(|(e, _)| e);
                }
                let mut st = VmStore::new(t.src());
                let h = ValueHandle::from_tree_node(st.attach_tape(t), 0);
                r.run_one(
                    h,
                    &mut st,
                    Some(DocCtx(ctx.0, ctx.1, idx)),
                    Vec::new(),
                    &mut out,
                )
                .map(|(e, _)| e)
            })
        }
        other => {
            let mut st = VmStore::new(b"");
            let h = match other {
                Item::Raw(s) => st.alloc_owned_str(s.as_bytes()),
                Item::Scalar(sc) => st.from_scalar(&sc),
                _ => unreachable!(),
            };
            r.run_one(h, &mut st, Some(ctx), Vec::new(), &mut out)
                .map(|(e, _)| e)
        }
    })? {
        return Ok(ex);
    }
    if let Err(e) = r.fmt.finish(&mut out) {
        return map_write_err(e);
    }
    emit_analyze(
        o,
        "jq",
        &format!("route={route} inputs={} outputs={}", r.doc_idx, r.emitted),
        t0,
    );
    finish_out(&mut out, o.exit_status, r.emitted, r.last_truthy)
}

// ============================================================================
// SQL Execution (`execute_into_sink` + `WriterBatchSink`)
// ============================================================================

fn load_table(p: &str, f: Option<F>, o: &CliOptions) -> Result<Arc<dyn TableSource>, E> {
    let mut src = open_input_bounded(Some(p), o.max_memory, f)?;
    let fmt = src.detect_format(f, Some(p));
    table_source_from_input(src, fmt, o)
}

pub(crate) fn table_source_from_input(
    src: InputSource,
    fmt: F,
    o: &CliOptions,
) -> Result<Arc<dyn TableSource>, E> {
    let nm = src.name().to_owned();
    let rt = |e: EngineError| E::rt_at(&nm, e);
    let co = stury::formats::csv::CsvOptions {
        delimiter: o.delimiter.or((fmt == F::Tsv).then_some(b'\t')),
        has_header: o.no_header.then_some(false),
        reject_errors: !o.ragged,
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
        F::Xlsx | F::Ods => Ok(Arc::new(
            stury::ops::query::SheetTableSource::from_bytes(
                &src.read_all_bounded(o.max_memory)?,
                Some(fmt),
                !o.no_header,
            )
            .map_err(rt)?,
        )),
        F::Csv | F::Tsv => Ok(Arc::new(
            CsvTableSource::from_read_at_with_options(ra(src)?, co).map_err(rt)?,
        )),
        F::Ndjson => Ok(Arc::new(
            NdjsonTableSource::from_read_at(ra(src)?).map_err(rt)?,
        )),
        other => with_tape(
            &src.read_all_bounded(o.max_memory)?,
            other,
            &nm,
            None,
            &read_opts_from_cli(o),
            |t| {
                Ok(Arc::new(BatchTableSource::from_tree_tape(t).map_err(rt)?)
                    as Arc<dyn TableSource>)
            },
        ),
    }
}

fn prepare_engine(o: &CliOptions) -> Result<QueryEngine, E> {
    let (mut eng, (named, pos)) = (make_engine(o), resolve_bindings(o)?);
    for (k, v) in named {
        eng = eng.with_param(&k, v);
    }
    if o.args_mode_used || !pos.is_empty() {
        eng = eng.with_param("positional", ScalarValue::List(pos));
    }
    for w in &o.with_tables {
        eng = eng.with_table(&w.name, load_table(&w.path, w.format, o)?);
    }
    Ok(eng)
}

struct PrimaryTable {
    table: Arc<dyn TableSource>,
    len: Option<u64>,
    fmt: F,
    from_stdin: bool,
}

fn probe_primary(o: &CliOptions, tab_only: bool) -> Result<Option<PrimaryTable>, E> {
    if o.null_input || (tab_only && (o.raw_input || o.slurp || o.files.len() > 1)) {
        return Ok(None);
    }
    if let Some(first) = o.files.first() {
        let mut src = open_input_bounded(Some(first), o.max_memory, o.from)?;
        let (len, fmt) = (src.byte_len(), src.detect_format(o.from, Some(first)));
        if tab_only {
            let ok_nd = fmt == F::Ndjson
                && len.is_some_and(|l| o.max_memory.is_none_or(|c| l < (c as u64) / 2))
                && matches!(&src, InputSource::Random { reader, .. } if peek_read_at(reader.as_ref(), 4096).ok()
                    .and_then(|h| h.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&h).iter().find(|c| !c.is_ascii_whitespace()).copied()) == Some(b'{'));
            if !is_table(fmt) && !ok_nd {
                return Ok(None);
            }
        }
        return match table_source_from_input(src, fmt, o) {
            Ok(table) => Ok(Some(PrimaryTable {
                table,
                len,
                fmt,
                from_stdin: false,
            })),
            Err(_) if tab_only && fmt == F::Ndjson => Ok(None),
            Err(e) => Err(e),
        };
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
            };
            return Ok(Some(PrimaryTable {
                table: table_source_from_input(owned, fmt, o)?,
                len: Some(n),
                fmt,
                from_stdin: true,
            }));
        }
    }
    Ok(None)
}

fn exec_plan(
    o: &CliOptions,
    eng: &QueryEngine,
    plan: &QueryPlan,
    ex: &dyn Executor,
    clock: &MonotonicClock,
    scalar: bool,
    sq_t0: Option<Instant>,
) -> Res {
    let (out_f, wopts) = build_write_options(o);
    let mut sink = CliBatchSink::new(
        out_f,
        wopts,
        OutWriter::for_options(o)?,
        plan.output_names.clone(),
        plan.output_schema.clone(),
        scalar,
    )
    .map_err(E::use_err)?;
    let res = match eng.execute_into_sink(plan, ex, &NeverCancel, clock, &mut sink) {
        Ok(r) => r,
        Err(QueryError::Engine(EngineError::Io(IoError::BrokenPipe))) => {
            return Ok(RunExit::BrokenPipe);
        }
        Err(e) => return Err(E::rt(e)),
    };
    let (em, tr) = (sink.emitted(), sink.last_truthy());
    if o.explain_analyze {
        let mut se = io::stderr().lock();
        let _ = writeln!(se, "{}", res.format_explain_analyze(plan));
        if let Some(t0) = sq_t0 {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let _ = writeln!(
                se,
                "== sq Analyze ==\nroute=relational-plan outputs={em} wall_ms={ms:.3}"
            );
        }
    }
    Ok(RunExit::Code(exit_status(o.exit_status, em, tr)))
}

fn run_sql(o: &CliOptions) -> Res {
    let (sql, _) = resolve_filter(o)?;
    let (ex, mut eng, pt) = (
        LazyExecutor::new(o.threads),
        prepare_engine(o)?,
        probe_primary(o, false)?,
    );
    let plen = pt.as_ref().and_then(|p| p.len);
    if let Some(p) = pt {
        eng = eng.with_primary(p.table);
    }
    let plan = eng.compile_sql(&sql).map_err(|e| match e {
        QueryError::Sql(se) => {
            let off = se.offset;
            E::compile(format!("stury: sql error: {se}"), Some(&sql), Some(off))
        }
        other => E::compile(format!("stury: {other}"), Some(&sql), None),
    })?;
    if o.explain && !o.explain_analyze {
        let _ = writeln!(io::stderr().lock(), "{}", plan.format_explain());
        return Ok(RunExit::Code(EXIT_OK));
    }
    exec_plan(
        o,
        &eng,
        &plan,
        ex.select(plen),
        &MonotonicClock::new(),
        false,
        None,
    )
}

// ============================================================================
// Stury Query (`sq`), Declarative `check`, and Lossless CST `edit`
// ============================================================================

use super::io::FsModuleLoader as SqLoader;
use stury::lang::sq::{CompiledSq, SqProgramMode, SqWrapMode};
use stury::ops::query::SqRunOptions;

fn map_sq_err(err: QueryError, src: &str) -> Res {
    match err {
        QueryError::Sq(se) => {
            let off = se.offset;
            Err(E::compile(
                format!("stury: sq error: {se}"),
                Some(src),
                Some(off),
            ))
        }
        QueryError::Engine(EngineError::Io(IoError::BrokenPipe)) => Ok(RunExit::BrokenPipe),
        other => Err(E::rt(other)),
    }
}
struct SqPrep {
    exec: LazyExecutor,
    eng: QueryEngine,
    pt: Option<PrimaryTable>,
    paths: Vec<String>,
    clock: MonotonicClock,
    c: CompiledSq,
}
fn sq_ro<'a>(
    o: &CliOptions,
    file: &'a str,
    refs: &'a [&'a str],
    ld: &'a SqLoader,
    ck: &'a MonotonicClock,
) -> SqRunOptions<'a> {
    let mut ro = SqRunOptions::default();
    ro.compile.file_name = file;
    ro.compile.search_paths = refs;
    ro.compile.loader = Some(ld);
    ro.compile.shadowing_policy = o.sq_shadowing;
    if let Some(d) = o.max_depth {
        ro.compile.max_depth = d;
    }
    if let Some(s) = o.max_steps {
        ro.max_steps = s;
    }
    if let Some(m) = o.max_memory {
        ro.max_mem_bytes = m;
    }
    ro.clock = Some(ck);
    ro.cancel = Some(&NeverCancel);
    ro
}
impl SqPrep {
    fn compile(
        o: &CliOptions,
        src: &str,
        lbl: &str,
        wrap: SqWrapMode,
        probe: bool,
    ) -> Result<Result<Self, RunExit>, E> {
        let (exec, mut eng) = (LazyExecutor::new(o.threads), prepare_engine(o)?);
        let pt = if probe { probe_primary(o, true)? } else { None };
        if let Some(ref p) = pt {
            eng = eng.with_primary(Arc::clone(&p.table));
        }
        let mut paths: Vec<String> = o
            .filter_file
            .as_deref()
            .filter(|&f| f != "-")
            .and_then(|f| Path::new(f).parent())
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_string_lossy().into_owned())
            .into_iter()
            .collect();
        paths.extend(resolve_library_paths(&o.lib_paths));
        let (clock, ld) = (MonotonicClock::new(), SqLoader);
        let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
        let mut ro = sq_ro(o, lbl, &refs, &ld, &clock);
        ro.compile.wrap_mode = wrap;
        let c = match eng.compile_sq_with_options(src, &ro.compile) {
            Ok(c) => c,
            Err(e) => return map_sq_err(e, src).map(Err),
        };
        if !c.warnings.is_empty() {
            let mut se = io::stderr().lock();
            for w in &c.warnings {
                let _ = writeln!(
                    se,
                    "stury: warning: {lbl}:{}:{}: {}",
                    w.line, w.col, w.message
                );
            }
        }
        Ok(Ok(Self {
            exec,
            eng,
            pt,
            paths,
            clock,
            c,
        }))
    }
}
fn explain_sq(o: &CliOptions, lbl: &str, c: &CompiledSq, plan: Option<&QueryPlan>) -> bool {
    if !(o.explain || o.explain_analyze) {
        return false;
    }
    let mut se = io::stderr().lock();
    let (m, ex) = if plan.is_some() {
        ("relational-plan", String::new())
    } else {
        let (i, g) = c
            .bytecode
            .as_ref()
            .map_or((0, 0), |b| (b.code.len(), b.globals.len()));
        let why = c.plan.as_ref().map_or(
            c.plan_decline_reason.unwrap_or("non-columnar-op"),
            |_| "no-primary-table",
        );
        (
            "jq-vm",
            format!(" reason={why} instructions={i} globals={g}"),
        )
    };
    let _ = writeln!(
        se,
        "== sq Route ==\nmode={m}{ex} program_mode={lbl} uses_facts={} warnings={}",
        c.uses_facts,
        c.warnings.len()
    );
    if let Some(qp) = plan {
        if o.explain && !o.explain_analyze {
            let _ = writeln!(se, "{}", qp.format_explain());
            return true;
        }
        return false;
    }
    if !c.imports.is_empty() {
        let _ = writeln!(se, "imports=[{}]", c.imports.join(", "));
    }
    o.explain && !o.explain_analyze
}

fn run_sq(o: &CliOptions) -> Res {
    let (flt, lbl) = resolve_filter(o)?;
    let prep = match SqPrep::compile(o, &flt, &lbl, SqWrapMode::Query, true)? {
        Ok(p) => p,
        Err(ex) => return Ok(ex),
    };
    match prep.c.mode {
        SqProgramMode::Check => return run_sq_check_body(o, &flt, &prep),
        SqProgramMode::Update => return run_sq_edit_body(o, &flt, &prep),
        SqProgramMode::Query => {}
    }
    let t0 = Instant::now();
    if let Some(plan) = prep.c.plan.clone()
        && let Some(ref pt) = prep.pt
    {
        let (ns, sh) = plan
            .root()
            .and_then(|r| plan.node(r))
            .map_or_else(Default::default, |n| {
                (n.output_names.clone(), n.output_schema.clone())
            });
        let opt =
            stury::engine::opt::optimize_plan(plan.clone(), &Default::default()).map_err(E::rt)?;
        let qp = QueryPlan {
            logical_plan: plan,
            optimized: opt,
            output_names: ns,
            output_schema: sh,
            param_names: Vec::new(),
        };
        if explain_sq(o, "Query", &prep.c, Some(&qp)) {
            return Ok(RunExit::Code(EXIT_OK));
        }
        return exec_plan(
            o,
            &prep.eng,
            &qp,
            prep.exec.select(pt.len),
            &prep.clock,
            prep.c.is_scalar_yield(),
            Some(t0),
        );
    }
    if explain_sq(o, "Query", &prep.c, None) {
        return Ok(RunExit::Code(EXIT_OK));
    }

    let (out_f, wopts) = build_write_options(o);
    let mut out = OutWriter::for_options(o)?;
    let mut sink = SqValueSink::new(out_f, wopts).map_err(E::use_err)?;
    let (mut docs, mut em, mut tr) = (0u64, 0u64, None);
    let sr: Vec<&str> = prep.paths.iter().map(String::as_str).collect();
    let (ld, ro) = (SqLoader, sq_ro(o, &lbl, &sr, &SqLoader, &prep.clock));
    let _ = &ld;
    let mut emit_v = |res: Result<Vec<ScalarValue>, QueryError>| -> OptExit {
        let vs = match res {
            Ok(v) => v,
            Err(e) => return map_sq_err(e, &flt).map(Some),
        };
        sink.emit_values(&vs, &mut out, &mut em, &mut tr)
            .map(|()| None)
            .or_else(|e| map_write_err(e).map(Some))
    };
    let eval_sc = |v: ScalarValue, extra: &[ScalarValue], r: &SqRunOptions<'_>| {
        let mut r2 = r.clone();
        if !extra.is_empty() {
            r2.extra_inputs = extra.to_vec();
        }
        prep.eng
            .eval_compiled_sq_value(&prep.c, v, &r2)
            .map(|x| x.values)
    };
    let bc = prep.c.bytecode.as_ref();
    let uses_in = bc.is_some_and(|p| {
        p.code
            .iter()
            .any(|i| p.builtin_name(*i) == Some("__sq_inputs"))
    });
    let iters = bc.is_some_and(|p| {
        p.code.windows(2).any(|w| {
            w[0].op == stury::ir::Op::LoadInput && p.builtin_name(w[1]) == Some("__sq_iter_arr")
        })
    });
    if o.null_input && !uses_in {
        docs = 1;
        if let Some(ex) = emit_v(eval_sc(ScalarValue::Null, &[], &ro))? {
            return Ok(ex);
        }
    } else if uses_in && !(o.raw_input && o.slurp) {
        let all = collect_inputs(o, &prep.exec, prep.pt.as_ref())?;
        docs = all.len() as u64;
        if let Some(ex) = emit_v(eval_sc(ScalarValue::List(all.clone()), &all, &ro))? {
            return Ok(ex);
        }
    } else if let Some(ex) = drive_inputs(o, &prep.exec, prep.pt.as_ref(), iters, |it, ctx| {
        let mut dr = ro.clone();
        dr.compile.file_name = ctx.0;
        docs += 1;
        let res = match it {
            Item::Raw(s) => eval_sc(ScalarValue::Utf8(s.into()), &[], &dr),
            Item::Json(s, t) => prep
                .eng
                .eval_compiled_sq_tape(
                    &prep.c,
                    &s[..(t.root_close() as usize).max(1).min(s.len())],
                    t,
                    F::Json,
                    &dr,
                )
                .map(|x| x.values),
            Item::Scalar(sc) => {
                let ex = match &sc {
                    ScalarValue::List(v) if o.slurp => v.as_slice(),
                    _ => &[],
                };
                eval_sc(sc.clone(), ex, &dr)
            }
            Item::Table(t) => {
                let mut rows = Vec::new();
                scan_table_to_scalar_rows(t.as_ref(), prep.exec.select(None), ctx.0, &mut rows)?;
                eval_sc(ScalarValue::List(rows), &[], &dr)
            }
            Item::Doc(raw, f) => {
                let ro = read_opts_from_cli(o);
                if f.caps().flags.contains(C::HAS_CST) {
                    if o.max_depth.is_some() || o.max_nodes.is_some() {
                        for_each_doc(raw, f, ctx.0, &ro, |_| Ok(None))?;
                    }
                    return emit_v(
                        prep.eng
                            .eval_compiled_sq_doc(&prep.c, raw, f, &dr)
                            .map(|x| x.values),
                    );
                }
                return for_each_doc(raw, f, ctx.0, &ro, |t| {
                    emit_v(eval_sc(t.to_scalar(0), &[], &dr))
                });
            }
        };
        emit_v(res)
    })? {
        return Ok(ex);
    }
    if let Err(e) = sink.finish(&mut out) {
        return map_write_err(e);
    }
    emit_analyze(
        o,
        "sq",
        &format!("route=jq-vm inputs={docs} outputs={em}"),
        t0,
    );
    finish_out(&mut out, o.exit_status, em, tr)
}

fn run_sq_check_body(o: &CliOptions, script: &str, prep: &SqPrep) -> Res {
    if explain_sq(o, "Check", &prep.c, None) {
        return Ok(RunExit::Code(EXIT_OK));
    }
    let (t0, ld, refs) = (
        Instant::now(),
        SqLoader,
        prep.paths.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    let (mut errs, mut warns, mut docs) = (0usize, 0usize, 0u64);
    let mut se = io::BufWriter::with_capacity(64 * 1024, io::stderr());
    let mut chk = |b: &[u8],
                   f: F,
                   nm: &str,
                   loff: usize,
                   retry: bool|
     -> Result<Result<Option<RunExit>, ()>, E> {
        let c = match prep.eng.check_compiled_sq_doc(
            &prep.c,
            b,
            f,
            &sq_ro(o, nm, &refs, &ld, &prep.clock),
        ) {
            Ok(c) => c,
            Err(QueryError::SqRuntime(ref m))
                if retry && m.starts_with("document parse error:") =>
            {
                return Ok(Err(()));
            }
            Err(e) => return map_sq_err(e, script).map(|x| Ok(Some(x))),
        };
        docs += 1;
        for fnd in &c.findings {
            let sv = if fnd.severity == stury::ops::query::SqSeverity::Error {
                "error"
            } else {
                "warning"
            };
            let _ = match &fnd.loc {
                Some(loc) => {
                    let fl = loc.file.as_deref().unwrap_or(nm);
                    match (loc.line, loc.column) {
                        (Some(l), Some(c)) => writeln!(
                            se,
                            "{fl}:{}:{c}: {sv}: {}",
                            l.saturating_add(loff),
                            fnd.message
                        ),
                        _ => writeln!(se, "{fl}:offset {}: {sv}: {}", loc.offset, fnd.message),
                    }
                }
                None => writeln!(se, "{nm}: {sv}: {}", fnd.message),
            };
        }
        errs += c.error_count;
        warns += c.warning_count;
        Ok(Ok(None))
    };
    for fp in input_files(o) {
        let mut src = open_input_bounded(fp, o.max_memory, o.from)?;
        let (nm, fmt) = (src.name().to_owned(), src.detect_format(o.from, fp));
        let ex = match fmt {
            F::Ndjson => for_each_line(&mut *into_br(src), &nm, true, o.max_memory, |ln, b| {
                chk(b, F::Json, &nm, (ln as usize).saturating_sub(1), false)
                    .map(|r| r.unwrap_or(None))
            })?,
            F::Rfc7464 => {
                let b = src.read_all_bounded(o.max_memory)?;
                for_each_rs(&b, &nm, |_, off, seg| {
                    chk(
                        seg,
                        F::Json,
                        &nm,
                        line_col(&b, off).0.saturating_sub(1),
                        false,
                    )
                    .map(|r| r.unwrap_or(None))
                })?
            }
            f if f == F::Json || f.caps().flags.contains(C::HAS_CST) => {
                let raw = src.read_all_bounded(o.max_memory)?;
                if raw.iter().all(u8::is_ascii_whitespace) {
                    let _ = se.flush();
                    return Err(E::rt_at(&nm, "empty input"));
                }
                if f == F::Json
                    && o.max_depth.is_none()
                    && o.max_nodes.is_none()
                    && let Ok(ex) = chk(&raw, F::Json, &nm, 0, true)?
                {
                    ex
                } else if f == F::Json {
                    for_each_json(&raw, &nm, o.max_depth, o.max_nodes, false, |s, t, ln| {
                        let n = (t.root_close() as usize).max(1).min(s.len());
                        chk(
                            &s[..n],
                            F::Json,
                            &nm,
                            (ln as usize).saturating_sub(1),
                            false,
                        )
                        .map(|r| r.unwrap_or(None))
                    })?
                } else {
                    if o.max_depth.is_some() || o.max_nodes.is_some() {
                        let ro = read_opts_from_cli(o);
                        for_each_doc(&raw, f, &nm, &ro, |_| Ok(None))?;
                    }
                    chk(&raw, f, &nm, 0, false)?.unwrap_or(None)
                }
            }
            f => {
                let _ = se.flush();
                return Err(E::usage(format!(
                    "stury: check --sq does not support format '{}'",
                    f.name()
                )));
            }
        };
        if let Some(ex) = ex {
            let _ = se.flush();
            return Ok(ex);
        }
    }
    let _ = se.flush();
    drop(se);
    emit_analyze(
        o,
        "sq",
        &format!("route=jq-vm program_mode=Check inputs={docs} errors={errs} warnings={warns}"),
        t0,
    );
    Ok(RunExit::Code(if errs > 0 {
        EXIT_FALSE_OR_DIRTY
    } else {
        EXIT_OK
    }))
}

fn run_sq_edit_body(o: &CliOptions, script: &str, prep: &SqPrep) -> Res {
    if explain_sq(o, "Update", &prep.c, None) {
        return Ok(RunExit::Code(EXIT_OK));
    }
    let (t0, ld, refs) = (
        Instant::now(),
        SqLoader,
        prep.paths.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    let (ex, docs, dirty) = run_cst_edit_loop(o, |nm, raw, fmt, eo| {
        match prep.eng.update_compiled_doc_sq(
            &prep.c,
            raw,
            fmt,
            eo,
            &sq_ro(o, nm, &refs, &ld, &prep.clock),
        ) {
            Ok(c) => Ok(Ok(c)),
            Err(e) => map_sq_err(e, script).map(Err),
        }
    })?;
    emit_analyze(
        o,
        "sq",
        &format!("route=jq-vm program_mode=Update inputs={docs} dirty={dirty}"),
        t0,
    );
    Ok(ex)
}

// ============================================================================
// Navigation (`--jsonpath`, `--xpath`, `--css`) & PEG (`--peg`)
// ============================================================================

fn run_nav(o: &CliOptions) -> Res {
    use stury::engine::nav::{DEFAULT_MAX_NAV_STEPS, NavOptions, eval_plan};
    let (q, _) = resolve_filter(o)?;
    let md = o.max_depth.unwrap_or(stury::lang::DEFAULT_MAX_QUERY_DEPTH);
    let plan = match o.lang {
        QueryLang::JsonPath => stury::lang::jsonpath::compile(&q),
        QueryLang::XPath => stury::lang::xpath::compile_with_options(
            &q,
            &stury::lang::xpath::XPathOptions {
                namespaces: o.xpath_ns.clone(),
                max_depth: md,
            },
        ),
        QueryLang::Css => stury::lang::css::compile_with_options(
            &q,
            &stury::lang::css::CssOptions {
                namespaces: o.xpath_ns.clone(),
                max_depth: md,
                ..Default::default()
            },
        ),
        _ => unreachable!(),
    }
    .map_err(|e| {
        E::compile(
            format!("stury: {} error: {e}", o.lang.name()),
            Some(&q),
            Some(e.offset),
        )
    })?;
    if o.explain || o.explain_analyze {
        let _ = write!(
            io::stderr().lock(),
            "== {} NavPlan ==\n{}",
            o.lang.name(),
            stury::engine::nav::format_nav_plan(&plan)
        );
        if o.explain && !o.explain_analyze {
            return Ok(RunExit::Code(EXIT_OK));
        }
    }
    let ((out_f, wopts), mut out, t0) = (
        build_write_options(o),
        OutWriter::for_options(o)?,
        Instant::now(),
    );
    let mut nav_sink = SqValueSink::new(out_f, wopts.clone()).map_err(E::use_err)?;
    let nopts = NavOptions {
        max_steps: o
            .max_steps
            .and_then(|s| usize::try_from(s).ok())
            .unwrap_or(DEFAULT_MAX_NAV_STEPS),
        ..Default::default()
    };
    let ro = read_opts_from_cli(o);
    let (mut docs, mut total, mut tr) = (0u64, 0u64, None);
    for fp in input_files(o) {
        let mut src = open_input_bounded(fp, o.max_memory, o.from)?;
        let (nm, fmt) = (src.name().to_owned(), src.detect_format(o.from, fp));
        let raw = src.read_all_bounded(o.max_memory)?;
        let res = with_tape(&raw, fmt, &nm, Some(o.lang.name()), &ro, |t| {
            docs += 1;
            let nr = eval_plan(t, &plan, &nopts).map_err(E::rt)?;
            Ok(write_nav_result_to_sink(
                &nr,
                t,
                out_f,
                &wopts,
                &mut nav_sink,
                &mut out,
            ))
        })?;
        match res {
            Ok((em, lt)) => {
                total += em;
                if lt.is_some() {
                    tr = lt;
                }
            }
            Err(e) => return map_write_err(e),
        }
    }
    if is_batch_only(out_f)
        && let Err(e) = nav_sink.finish(&mut out)
    {
        return map_write_err(e);
    }
    emit_analyze(
        o,
        o.lang.name(),
        &format!("docs={docs} matched={total}"),
        t0,
    );
    finish_out(&mut out, o.exit_status, total, tr)
}

fn run_peg(o: &CliOptions) -> Res {
    use stury::engine::auto::{PegEngine, PegError, PegLimits, PegScratch};
    let (g, _) = resolve_filter(o)?;
    let prog = stury::lang::peg::compile(&g).map_err(|e| {
        E::compile(
            format!("stury: peg compile error: {e}"),
            Some(&g),
            Some(e.offset),
        )
    })?;
    if o.explain || o.explain_analyze {
        let en = prog
            .rules
            .get(prog.entry_rule as usize)
            .map_or("<none>", |r| r.name.as_str());
        let rs: Vec<&str> = prog.rules.iter().map(|r| r.name.as_str()).collect();
        let cs: Vec<String> = prog
            .fields
            .iter()
            .map(|f| format!("{}:{:?}", f.name, f.ty))
            .collect();
        let _ = writeln!(
            io::stderr().lock(),
            "== peg Program ==\nentry={en} rules={} insts={} auto_cuts={} memo_slots={}\nrule_list=[{}]\ncaptures=[{}]",
            prog.rules.len(),
            prog.insts.len(),
            prog.auto_cuts,
            prog.memo_count,
            rs.join(", "),
            cs.join(", ")
        );
        if o.explain && !o.explain_analyze {
            return Ok(RunExit::Code(EXIT_OK));
        }
    }
    let peg = PegEngine::new(prog)
        .map_err(|e| E::compile(format!("stury: peg error: {e}"), Some(&g), None))?;
    let mut lim = PegLimits::default();
    if let Some(s) = o.max_steps {
        lim.max_steps = s;
    }
    if let Some(d) = o.max_depth {
        lim.max_depth = d;
    }
    let ((out_f, wopts), mut out, mut sc, t0) = (
        build_write_options(o),
        OutWriter::for_options(o)?,
        PegScratch::new(),
        Instant::now(),
    );
    let mut peg_sink = SqValueSink::new(out_f, wopts).map_err(E::use_err)?;
    let (mut lines, mut em, mut tr) = (0u64, 0u64, None);
    for fp in input_files(o) {
        let raw = open_input_bounded(fp, o.max_memory, o.from)?.read_all_bounded(o.max_memory)?;
        lines += raw.iter().filter(|&&b| b == b'\n').count() as u64
            + u64::from(!raw.is_empty() && !raw.ends_with(b"\n"));
        match peg.parse_to_tape(&raw, true, &lim, &mut sc) {
            Ok(tr_out) if !tr_out.tape.nodes().is_empty() => {
                check_tape_node_cap(fp.unwrap_or("<stdin>"), o.max_nodes, &tr_out.tape)?;
                match &mut peg_sink {
                    SqValueSink::Tree(w) => {
                        if let Err(e) = w.write_tree(&tr_out.tape, None, &mut out) {
                            return map_write_err(e);
                        }
                        let _ = out.maybe_flush();
                        em += 1;
                        tr = Some(true);
                    }
                    SqValueSink::Tabular(..) => {
                        let val = tr_out.tape.to_scalar(0);
                        if let Err(e) = peg_sink.emit_values(&[val], &mut out, &mut em, &mut tr) {
                            return map_write_err(e);
                        }
                    }
                }
            }
            Ok(_) => {
                if let Ok(m) = peg.parse(&raw, true, &lim, &mut sc) {
                    let s =
                        ScalarValue::Utf8(String::from_utf8_lossy(&raw[..m.end_pos]).into_owned());
                    if let Err(e) = peg_sink.emit_values(&[s], &mut out, &mut em, &mut tr) {
                        return map_write_err(e);
                    }
                }
            }
            Err(PegError::NoMatch(d)) => {
                return Err(E::parse_with_snippet(
                    format!("stury: peg parse error: {d}"),
                    &raw,
                    d.offset,
                ));
            }
            Err(e) => return Err(E::runtime(format!("stury: peg error: {e}"))),
        }
    }
    if let Err(e) = peg_sink.finish(&mut out) {
        return map_write_err(e);
    }
    emit_analyze(o, "peg", &format!("lines={lines} matches={em}"), t0);
    finish_out(&mut out, o.exit_status, em, (em > 0).then_some(true))
}

// ============================================================================
// `validate` / `check` Subcommand (`formats::dispatch::validate_bytes`)
// ============================================================================

pub(crate) fn run_validate(o: &CliOptions) -> Res {
    if !o.null_input && o.files.is_empty() && io::stdin().is_terminal() {
        return Err(E::usage(
            "stury: validate/check requires input file(s) or piped stdin",
        ));
    }
    if (o.filter_file.is_some() || o.explicit_lang) && o.lang == QueryLang::Sq {
        let (s, lbl) = if let Some(ref fp) = o.filter_file {
            (read_text_file(fp, o.max_memory)?, fp.clone())
        } else if let Some(ref f) = o.filter {
            (f.clone(), "<check>".into())
        } else {
            return Err(E::usage(
                "stury: check --sq requires a check expression or -f FILE",
            ));
        };
        return match SqPrep::compile(o, &s, &lbl, SqWrapMode::Check, false)? {
            Ok(p) => run_sq_check_body(o, &s, &p),
            Err(e) => Ok(e),
        };
    }
    if o.explicit_lang {
        return Err(E::usage(format!(
            "stury: check does not support --{} (use --sq for declarative checks)",
            o.lang.name()
        )));
    }
    let (pool, ro) = (LazyExecutor::new(o.threads), read_opts_from_cli(o));
    for fp in input_files(o) {
        let mut src = open_input_bounded(fp, o.max_memory, o.from)?;
        let (nm, ex, fmt) = (
            src.name().to_owned(),
            pool.select(src.byte_len()),
            src.detect_format(o.from, fp),
        );
        if fmt == F::Ndjson && matches!(src, InputSource::Stream { .. }) {
            let po = jopts(o.max_depth, false);
            for_each_line(&mut *into_br(src), &nm, true, o.max_memory, |ln, b| {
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
            continue;
        }
        if matches!(fmt, F::Csv | F::Tsv) && (o.no_header || o.ragged) {
            table_source_from_input(src, fmt, o)?
                .scan(None, &[], ex, &NeverCancel)
                .map_err(|e| E::rt_at(&nm, e))?;
            continue;
        }
        let raw = src.read_all_bounded(o.max_memory)?;
        if let Some(md) = o.max_depth
            && o.max_nodes.is_none()
            && matches!(fmt, F::Json | F::Ndjson | F::Rfc7464)
        {
            let po = fjson::ParseOptions {
                max_depth: md,
                ..Default::default()
            };
            let r = if fmt == F::Json {
                fjson::validate_parallel(&raw, po, ex, &NeverCancel)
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
                    &NeverCancel,
                )
                .map(|_| ())
            };
            r.map_err(|e| jerr(&nm, &raw, e.offset as usize, e.kind, false))?;
        } else {
            validate_bytes(&raw, fmt, &ro, ex, &NeverCancel).map_err(|e| E::rt_at(&nm, e))?;
        }
    }
    Ok(RunExit::Code(EXIT_OK))
}

// ============================================================================
// Lossless CST `edit` Subcommand
// ============================================================================

use stury::ops::edit::{
    BatchEditOp, CommitResult, EditError, EditOptions, EditSession, EditStep, EditTarget, ValueSpec,
};
enum EditOp {
    Set(Vec<Step>, ValueSpec),
    Add(Vec<Step>, ValueSpec),
    Del(Vec<Step>),
    Rename(Vec<Step>, String),
}
enum Step {
    Key(String),
    Idx(usize),
    Any(String, usize),
}

fn resolve_steps<'a>(s: &mut EditSession, path: &'a [Step]) -> Vec<EditStep<'a>> {
    use stury::model::cst::SyntaxKind as SK;
    let mut out = Vec::with_capacity(path.len());
    for st in path {
        out.push(match st {
            Step::Key(k) => EditStep::Key(k),
            Step::Idx(i) => EditStep::Index(*i),
            Step::Any(k, i) => {
                let seq = s
                    .resolve(EditTarget::Path(&out))
                    .ok()
                    .and_then(|c| c.as_node())
                    .and_then(|n| s.tree().node(n))
                    .is_some_and(|n| matches!(SK(n.kind), SK::ARRAY | SK::SEQUENCE));
                if seq {
                    EditStep::Index(*i)
                } else {
                    EditStep::Key(k)
                }
            }
        });
    }
    out
}

fn find_delims(s: &str, delim: u8, once: bool) -> Vec<usize> {
    let (mut out, mut ins, mut esc, mut d) = (Vec::new(), false, false, 0usize);
    for (i, &b) in s.as_bytes().iter().enumerate() {
        if ins {
            esc = !esc && b == b'\\';
            ins = esc || b != b'"';
        } else if b == delim && d == 0 {
            out.push(i);
            if once {
                break;
            }
        } else if b == b'"' {
            ins = true;
        } else if matches!(b, b'[' | b'(' | b'{') {
            d += 1;
        } else if matches!(b, b']' | b')' | b'}') {
            d = d.saturating_sub(1);
        }
    }
    out
}

fn dec_jstr(raw: &str, ctx: &str, src: &str, off: usize) -> Result<String, E> {
    match fjson::build(raw.as_bytes()).map(|t| t.to_scalar(0)) {
        Ok(ScalarValue::Utf8(k)) => Ok(k),
        _ => Err(E::compile(
            format!("stury: invalid string key {raw} in {ctx}"),
            Some(src),
            Some(off),
        )),
    }
}

fn parse_edit_path(raw: &str) -> Result<Vec<Step>, E> {
    let s = raw.trim();
    if s == "." {
        return Ok(Vec::new());
    }
    let rest = s.strip_prefix('.').ok_or_else(|| {
        E::compile(
            format!("stury: edit path must start with '.', got '{s}'"),
            Some(raw),
            Some(0),
        )
    })?;
    let (bs, mut out, mut i) = (rest.as_bytes(), Vec::new(), 0usize);
    while i < bs.len() {
        if bs[i] == b'.' {
            i += 1;
            continue;
        }
        if bs[i] == b'[' {
            let st = i + 1;
            let rel = find_delims(&rest[st..], b']', true)
                .first()
                .copied()
                .ok_or_else(|| {
                    E::compile("stury: unterminated '[' in edit path", Some(raw), Some(st))
                })?;
            let inn = rest[st..st + rel].trim();
            i = st + rel + 1;
            out.push(
                if inn.starts_with('"') && inn.ends_with('"') && inn.len() >= 2 {
                    Step::Key(dec_jstr(inn, "edit path", raw, st)?)
                } else {
                    Step::Idx(inn.parse().map_err(|_| {
                        E::compile(
                            format!("stury: invalid index '{inn}' in edit path"),
                            Some(raw),
                            Some(st),
                        )
                    })?)
                },
            );
        } else {
            let st = i;
            while i < bs.len() && bs[i] != b'.' && bs[i] != b'[' {
                i += 1;
            }
            let k = rest[st..i].trim();
            if k.is_empty() {
                return Err(E::compile(
                    "stury: empty key segment in edit path",
                    Some(raw),
                    Some(st),
                ));
            }
            out.push(Step::Key(k.into()));
        }
    }
    Ok(out)
}

fn parse_edit_script(script: &str) -> Result<Vec<EditOp>, E> {
    let tr = script.trim();
    if tr.is_empty() || tr == "." {
        return Ok(Vec::new());
    }
    let ce = |m: String| E::compile(m, Some(script), Some(0));
    if tr.starts_with('[')
        && let Ok(t) = fjson::build(tr.as_bytes())
        && let ScalarValue::List(items) = t.to_scalar(0)
    {
        return items
            .into_iter()
            .map(|it| {
                let ScalarValue::Struct(fs) = it else {
                    return Err(ce("stury: JSON patch entry must be an object".into()));
                };
                let get = |k: &str| fs.iter().find(|(n, _)| n.as_ref() == k).map(|(_, v)| v);
                let gs = |k: &str| match get(k) {
                    Some(ScalarValue::Utf8(s)) => Ok(s.as_str()),
                    _ => Err(ce(format!("stury: JSON patch entry missing '{k}'"))),
                };
                let (op, ptr) = (gs("op")?, gs("path")?);
                let path = ptr
                    .strip_prefix('/')
                    .unwrap_or(ptr)
                    .split('/')
                    .filter(|s| !s.is_empty())
                    .map(|seg| {
                        let u = seg.replace("~1", "/").replace("~0", "~");
                        let num = u == "0"
                            || (!u.starts_with('0') && u.bytes().all(|b| b.is_ascii_digit()));
                        if num && let Ok(i) = u.parse::<usize>() {
                            Step::Any(u, i)
                        } else {
                            Step::Key(u)
                        }
                    })
                    .collect();
                match op {
                    "replace" => Ok(EditOp::Set(
                        path,
                        ValueSpec::from_scalar(
                            get("value")
                                .ok_or_else(|| ce("stury: JSON patch missing 'value'".into()))?,
                        ),
                    )),
                    "add" => Ok(EditOp::Add(
                        path,
                        ValueSpec::from_scalar(
                            get("value")
                                .ok_or_else(|| ce("stury: JSON patch missing 'value'".into()))?,
                        ),
                    )),
                    "remove" => Ok(EditOp::Del(path)),
                    x => Err(ce(format!("stury: unsupported JSON patch op '{x}'"))),
                }
            })
            .collect();
    }
    let mut start = 0;
    let mut parts: Vec<&str> = find_delims(tr, b'|', false)
        .into_iter()
        .map(|i| {
            let p = &tr[start..i];
            start = i + 1;
            p
        })
        .collect();
    parts.push(&tr[start..]);
    let mut ops = Vec::new();
    for st in parts
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != ".")
    {
        if let Some(inn) = st.strip_prefix("del(").and_then(|s| s.strip_suffix(')')) {
            ops.push(EditOp::Del(parse_edit_path(inn)?));
        } else if let Some(inn) = st.strip_prefix("rename(").and_then(|s| s.strip_suffix(')'))
            && let Some(&semi) = find_delims(inn, b';', true).first()
        {
            let r = inn[semi + 1..].trim();
            let nk = if r.starts_with('"') {
                dec_jstr(r, "rename()", script, 0)?
            } else {
                r.into()
            };
            ops.push(EditOp::Rename(parse_edit_path(&inn[..semi])?, nk));
        } else if let Some(&eq) = find_delims(st, b'=', true).first() {
            let p = parse_edit_path(st[..eq].trim().trim_end_matches('|').trim())?;
            let t = fjson::build(st[eq + 1..].trim().as_bytes()).map_err(|e| {
                E::compile(
                    format!("stury: edit value is not valid JSON: {e}"),
                    Some(script),
                    None,
                )
            })?;
            ops.push(EditOp::Set(p, ValueSpec::from_scalar(&t.to_scalar(0))));
        } else {
            return Err(ce(format!("stury: unsupported edit expression '{st}'")));
        }
    }
    Ok(ops)
}

fn run_cst_edit_loop(
    o: &CliOptions,
    mut edit_one: impl FnMut(&str, &[u8], F, EditOptions) -> Result<Result<CommitResult, RunExit>, E>,
) -> Result<(RunExit, u64, bool), E> {
    if o.in_place && (o.files.is_empty() || o.files.iter().any(|f| f == "-")) {
        return Err(E::usage(
            "stury: --in-place requires regular file path(s) and cannot be used with stdin ('-')",
        ));
    }
    let tf = match o.to {
        Some(OutputFormat::Format(f)) => Some(f),
        Some(OutputFormat::Raw) => return Err(E::usage("stury: edit does not support '--to raw'")),
        None => None,
    };
    let (eo, mut dirty_any, mut docs, mut out) = (
        EditOptions {
            target_format: tf,
            verify: false,
            ..Default::default()
        },
        false,
        0u64,
        OutWriter::for_options(o)?,
    );
    for fp in input_files(o) {
        let mut src = open_input_raw(fp, o.max_memory, o.from)?;
        let (nm, fmt) = (src.name().to_owned(), src.detect_format(o.from, fp));
        let raw = src.read_all_bounded(o.max_memory)?;
        if !fmt.caps().flags.contains(C::HAS_CST) {
            return Err(E::rt_at(
                &nm,
                format!("lossless edit is not supported for format '{}'", fmt.name()),
            ));
        }
        docs += 1;
        let commit = match edit_one(&nm, &raw, fmt, eo)? {
            Ok(c) => c,
            Err(ex) => return Ok((ex, docs, dirty_any)),
        };
        if o.facts_policy == CliFactsPolicy::Strict && !commit.dropped.is_empty() {
            return Err(E::rt_at(
                &nm,
                format!("--facts-policy strict dropped {:?}", commit.dropped),
            ));
        }
        let bytes = commit.render_original_encoding();
        let dirty = bytes != raw;
        if o.check {
            dirty_any |= dirty;
        } else if (!o.in_place || dirty)
            && let Some(ex) = emit_bytes(o, fp, &bytes, &mut out)?
        {
            return Ok((ex, docs, dirty_any));
        }
    }
    Ok((
        RunExit::Code(if o.check && dirty_any {
            EXIT_FALSE_OR_DIRTY
        } else {
            EXIT_OK
        }),
        docs,
        dirty_any,
    ))
}

fn try_fast_edit(
    fmt: F,
    raw: &[u8],
    ops: &[EditOp],
    eo: EditOptions,
) -> Result<Option<CommitResult>, EditError> {
    let svs: Option<Vec<Vec<EditStep<'_>>>> = ops
        .iter()
        .map(|op| match op {
            EditOp::Set(p, _) | EditOp::Rename(p, _) => p
                .iter()
                .map(|s| match s {
                    Step::Key(k) => Some(EditStep::Key(k)),
                    Step::Idx(i) => Some(EditStep::Index(*i)),
                    Step::Any(..) => None,
                })
                .collect(),
            EditOp::Add(..) | EditOp::Del(_) => None,
        })
        .collect();
    let Some(svs) = svs else {
        return Ok(None);
    };
    let bops: Vec<_> = ops
        .iter()
        .zip(&svs)
        .map(|(op, path)| match op {
            EditOp::Set(_, v) => BatchEditOp::Set {
                path,
                value: v.clone(),
            },
            EditOp::Rename(_, k) => BatchEditOp::Rename { path, new_key: k },
            EditOp::Add(..) | EditOp::Del(_) => unreachable!(),
        })
        .collect();
    match fmt {
        F::Json => EditSession::try_fast_json_commit(raw, &bops, eo),
        F::Hcl => EditSession::try_fast_hcl_commit(raw, &bops, eo),
        _ => Ok(None),
    }
}

pub(crate) fn run_edit(o: &CliOptions) -> Res {
    if o.explicit_lang && !matches!(o.lang, QueryLang::Sq | QueryLang::Jq) {
        return Err(E::usage(format!(
            "stury: edit does not support --{} (use --sq or --jq)",
            o.lang.name()
        )));
    }
    if o.explicit_lang && o.lang == QueryLang::Sq && o.filter.is_none() && o.filter_file.is_none() {
        return Err(E::usage(
            "stury: edit --sq requires an update expression or -f FILE",
        ));
    }
    let (script, lbl) = resolve_filter(o)?;
    let is_sq = if o.explicit_lang {
        o.lang == QueryLang::Sq
    } else if o.filter_file.as_deref().is_some_and(|p| {
        Path::new(p)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("sq"))
    }) {
        true
    } else {
        let t = script.trim_start();
        !(t.is_empty()
            || t.starts_with('.')
            || t.starts_with('[')
            || t.starts_with("del(")
            || t.starts_with("rename("))
    };
    if is_sq {
        let eff = script
            .trim_start()
            .strip_prefix("input")
            .filter(|a| a.starts_with(char::is_whitespace))
            .map(str::trim_start)
            .filter(|r| {
                r.strip_prefix("update")
                    .is_some_and(|u| u.trim_start().starts_with('{'))
            })
            .unwrap_or(&script);
        return match SqPrep::compile(o, eff, &lbl, SqWrapMode::Edit, false)? {
            Ok(p) => run_sq_edit_body(o, eff, &p),
            Err(e) => Ok(e),
        };
    }
    let ops = parse_edit_script(&script)?;
    let (ex, _, _) = run_cst_edit_loop(o, |nm, raw, fmt, eo| {
        let ee = |e: EditError| E::rt_at(nm, e);
        if matches!(fmt, F::Json | F::Hcl)
            && let Some(c) = try_fast_edit(fmt, raw, &ops, eo).map_err(ee)?
        {
            return Ok(Ok(c));
        }
        let mut s = EditSession::parse_encoded(raw, None, fmt).map_err(ee)?;
        for op in &ops {
            match op {
                EditOp::Set(p, v) => {
                    let st = resolve_steps(&mut s, p);
                    s.set(EditTarget::Path(&st), v.clone())
                }
                EditOp::Add(p, v) => {
                    let st = resolve_steps(&mut s, p);
                    s.set_path(&st, v.clone(), false)
                }
                EditOp::Del(p) => {
                    let st = resolve_steps(&mut s, p);
                    s.delete(EditTarget::Path(&st))
                }
                EditOp::Rename(p, k) => {
                    let st = resolve_steps(&mut s, p);
                    s.rename(EditTarget::Path(&st), k)
                }
            }
            .map_err(ee)?;
        }
        s.commit(eo).map(Ok).map_err(ee)
    })?;
    Ok(ex)
}
