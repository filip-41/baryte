//! Thin CLI execution glue routing `query`, `validate`/`check`, and `edit` directly into
//! `stury` library engines without embedding engine, optimizer, or parser logic.

#[cfg(feature = "lang-jq")]
use std::collections::BTreeMap;
#[cfg(feature = "lang-jq")]
use std::env;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
#[cfg(any(feature = "lang-sq", feature = "cst"))]
use std::path::Path;
use std::sync::Arc;

use stury::engine::{EngineConfig, EngineError};
#[cfg(feature = "cst")]
use stury::host::ByteWrite;
#[cfg(feature = "lang-jq")]
use stury::host::InlineExecutor;
use stury::host::{ByteRead, Executor, IoError, MonotonicClock, NeverCancel, ReadAt};
use stury::model::TreeTape;
use stury::model::columnar::ScalarValue;
#[cfg(feature = "cst")]
use stury::model::format::CapFlags;
use stury::model::format::FormatId;
use stury::model::write::{FormatWriter, WriteError};
use stury::ops::query::{
    BatchTableSource, QueryEngine, QueryError, QueryOptions, QueryPlan, TableSource,
};

use super::RunExit;
#[cfg(feature = "cst")]
use super::args::OutputFormat;
use super::args::{ArgBinding, CliOptions, QueryLang};
use super::diag::{CliError, EXIT_FALSE_OR_DIRTY, EXIT_NO_OUTPUT, EXIT_OK, EXIT_RUNTIME, line_col};
#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
use super::io::resolve_library_paths;
#[cfg(feature = "cst")]
use super::io::write_in_place_atomic;
use super::io::{
    InputSource, LazyExecutor, detect_format, open_input, peek_read_at, read_text_file,
};
use super::render::{CliBatchSink, OutWriter, build_write_options};

struct ByteReadStd<'a>(&'a mut dyn ByteRead);

impl Read for ByteReadStd<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0
            .read(buf)
            .map_err(|e| io::Error::other(e.to_string()))
    }
}

fn map_write_err(err: WriteError) -> Result<RunExit, CliError> {
    if matches!(err, WriteError::Io(IoError::BrokenPipe)) {
        return Ok(RunExit::BrokenPipe);
    }
    Err(CliError::runtime(format!("stury: {err}")))
}

fn input_files(opts: &CliOptions) -> Vec<Option<&str>> {
    if opts.files.is_empty() {
        vec![None]
    } else {
        opts.files.iter().map(|s| Some(s.as_str())).collect()
    }
}

fn exit_code_for_status(exit_status: bool, emitted: u64, last_truthy: Option<bool>) -> u8 {
    if !exit_status {
        EXIT_OK
    } else {
        match last_truthy {
            None if emitted == 0 => EXIT_NO_OUTPUT,
            Some(false) => EXIT_FALSE_OR_DIRTY,
            _ => EXIT_OK,
        }
    }
}

fn finish_output(
    out: &mut OutWriter,
    exit_status: bool,
    emitted: u64,
    last_truthy: Option<bool>,
) -> Result<RunExit, CliError> {
    if let Err(e) = out.flush_final() {
        return map_write_err(WriteError::Io(e));
    }
    Ok(RunExit::Code(exit_code_for_status(
        exit_status,
        emitted,
        last_truthy,
    )))
}

fn detect_source_format(
    src: &InputSource,
    explicit: Option<FormatId>,
    fpath: Option<&str>,
) -> FormatId {
    match src {
        InputSource::Random { reader, .. } => {
            let head = peek_read_at(reader.as_ref(), 8192).unwrap_or_default();
            detect_format(explicit, fpath, &head)
        }
        InputSource::Stream { .. } => explicit.unwrap_or_else(|| detect_format(None, fpath, &[])),
    }
}

fn into_read_at(src: InputSource, max_memory: Option<usize>) -> Result<Arc<dyn ReadAt>, CliError> {
    match src {
        InputSource::Random { reader, .. } => Ok(reader),
        InputSource::Stream { .. } => {
            let bytes = src.read_all_bounded(max_memory)?;
            Ok(Arc::new(stury::host::OwnedReadAt::from_vec(bytes)))
        }
    }
}

#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
fn into_byte_read(src: InputSource) -> Box<dyn ByteRead> {
    match src {
        InputSource::Random { reader, .. } => Box::new(stury::host::ReadAtByteRead::new(reader)),
        InputSource::Stream { reader, .. } => reader,
    }
}

fn read_line_bytes_bounded(
    br: &mut impl BufRead,
    buf: &mut Vec<u8>,
    fname: &str,
    max_memory: usize,
) -> Result<usize, CliError> {
    buf.clear();
    loop {
        let avail = br
            .fill_buf()
            .map_err(|e| CliError::usage(format!("stury: {fname}: {e}")))?;
        if avail.is_empty() {
            return Ok(buf.len());
        }
        let (take, done) = match avail.iter().position(|&b| b == b'\n') {
            Some(pos) => (pos + 1, true),
            None => (avail.len(), false),
        };
        if buf.len().saturating_add(take) > max_memory {
            return Err(CliError::runtime(format!(
                "stury: {fname}: line exceeds --max-memory ({max_memory} bytes)"
            )));
        }
        buf.extend_from_slice(&avail[..take]);
        br.consume(take);
        if done {
            return Ok(buf.len());
        }
    }
}

fn for_each_input_line(
    reader: &mut dyn ByteRead,
    fname: &str,
    strip_bom_and_blanks: bool,
    max_memory: Option<usize>,
    mut f: impl FnMut(i64, &[u8]) -> Result<Option<RunExit>, CliError>,
) -> Result<Option<RunExit>, CliError> {
    let cap = max_memory.unwrap_or(usize::MAX);
    let mut br = BufReader::new(ByteReadStd(reader));
    let (mut buf, mut line_no) = (Vec::new(), 0i64);
    loop {
        if read_line_bytes_bounded(&mut br, &mut buf, fname, cap)? == 0 {
            return Ok(None);
        }
        line_no += 1;
        let bytes = if strip_bom_and_blanks {
            let b = if line_no == 1 {
                buf.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&buf)
            } else {
                buf.as_slice()
            };
            if b.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            b
        } else {
            buf.strip_suffix(b"\n").unwrap_or(&buf)
        };
        if let Some(exit) = f(line_no, bytes)? {
            return Ok(Some(exit));
        }
    }
}

#[cfg(feature = "fmt-json")]
fn json_parse_err(
    fname: &str,
    buf: &[u8],
    off: usize,
    kind: impl std::fmt::Debug,
    usage_err: bool,
) -> CliError {
    let (l, c) = line_col(buf, off);
    let msg = format!("stury: {fname}:{l}:{c}: parse error: {kind:?}");
    if usage_err {
        CliError::usage(msg)
    } else {
        CliError::parse_with_snippet(msg, buf, off)
    }
}

#[cfg(feature = "fmt-json")]
fn json_line_parse_err(
    fname: &str,
    line_no: i64,
    bytes: &[u8],
    off: u64,
    kind: impl std::fmt::Debug,
) -> CliError {
    CliError::parse_with_snippet(
        format!(
            "stury: {fname}:{line_no}:{}: parse error: {kind:?}",
            off + 1
        ),
        bytes,
        off as usize,
    )
}

#[cfg(feature = "fmt-json")]
fn json_parse_opts(
    max_depth: Option<usize>,
    allow_trailing: bool,
) -> stury::formats::json::ParseOptions {
    stury::formats::json::ParseOptions {
        max_depth: max_depth.unwrap_or(10_000),
        allow_bom: false,
        allow_trailing,
    }
}

#[cfg(feature = "fmt-json")]
fn for_each_json_doc(
    raw: &[u8],
    fname: &str,
    max_depth: Option<usize>,
    usage_err: bool,
    mut f: impl FnMut(&[u8], &TreeTape<'_>, i64) -> Result<Option<RunExit>, CliError>,
) -> Result<Option<RunExit>, CliError> {
    let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(raw);
    let popts = json_parse_opts(max_depth, true);
    let (mut pos, mut scanned, mut line_no) = (0usize, 0usize, 1i64);
    while pos < body.len() {
        while pos < body.len() && body[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= body.len() {
            break;
        }
        let slice = &body[pos..];
        let tape = stury::formats::json::build_with_options(slice, popts)
            .map_err(|e| json_parse_err(fname, body, pos + e.offset as usize, e.kind, usage_err))?;
        let adv = (tape.root_close() as usize).max(1);
        line_no += memchr::memchr_iter(b'\n', &body[scanned..pos]).count() as i64;
        scanned = pos;
        if let Some(exit) = f(slice, &tape, line_no)? {
            return Ok(Some(exit));
        }
        pos = pos.saturating_add(adv);
    }
    Ok(None)
}

#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
fn for_each_rfc7464_segment(
    bytes: &[u8],
    mut f: impl FnMut(usize, usize, &[u8]) -> Result<Option<RunExit>, CliError>,
) -> Result<Option<RunExit>, CliError> {
    let (mut pos, mut idx) = (0usize, 0usize);
    while let Some(rel) = memchr::memchr(0x1E, &bytes[pos..]) {
        let start = pos + rel + 1;
        let end = memchr::memchr(0x1E, &bytes[start..]).map_or(bytes.len(), |r| start + r);
        let seg = &bytes[start..end];
        if !seg.iter().all(u8::is_ascii_whitespace) {
            idx += 1;
            if let Some(exit) = f(idx, start, seg)? {
                return Ok(Some(exit));
            }
        }
        pos = end;
    }
    Ok(None)
}

#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
#[derive(Clone, Copy)]
struct DocCtx<'a>(
    &'a str,
    #[cfg_attr(not(feature = "lang-jq"), allow(dead_code))] i64,
    #[cfg_attr(not(feature = "lang-jq"), allow(dead_code))] i64,
);

#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
enum QueryInputItem<'a> {
    RawStr(&'a str),
    JsonTape(&'a [u8], &'a TreeTape<'a>),
    Scalar(ScalarValue),
    Table(Arc<dyn TableSource>),
    OtherDoc(&'a [u8], FormatId),
}

#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
fn collect_all_inputs(
    opts: &CliOptions,
    lazy_exec: &LazyExecutor,
    primary: Option<&PrimaryTable>,
) -> Result<Vec<ScalarValue>, CliError> {
    let mut out = Vec::new();
    if let Some(pt) = primary
        && (pt.from_stdin || matches!(pt.fmt, FormatId::Csv | FormatId::Tsv | FormatId::Parquet))
    {
        scan_table_to_scalar_rows(
            pt.table.as_ref(),
            lazy_exec.select(None),
            "<input>",
            &mut out,
        )?;
        return Ok(out);
    }
    for fpath in input_files(opts) {
        let src = open_input(fpath)?;
        let fname = src.name().to_owned();
        if opts.raw_input {
            let mut r = into_byte_read(src);
            for_each_input_line(&mut *r, &fname, false, opts.max_memory, |_, b| {
                out.push(ScalarValue::Utf8(String::from_utf8_lossy(b).into_owned()));
                Ok(None)
            })?;
            continue;
        }
        let fmt = detect_source_format(&src, opts.from, fpath);
        match fmt {
            FormatId::Json | FormatId::Ndjson => {
                let bytes = src.read_all_bounded(opts.max_memory)?;
                out.extend(parse_json_values_to_scalars(&bytes, &fname, false)?);
            }
            FormatId::Rfc7464 => {
                let bytes = src.read_all_bounded(opts.max_memory)?;
                let _ = for_each_rfc7464_segment(&bytes, |_, _, seg| {
                    if let Ok(v) = parse_json_values_to_scalars(seg, &fname, false) {
                        out.extend(v);
                    }
                    Ok(None)
                })?;
            }
            FormatId::Csv | FormatId::Tsv | FormatId::Parquet => {
                let tbl = table_source_from_input(src, fmt, opts)?;
                scan_table_to_scalar_rows(tbl.as_ref(), lazy_exec.select(None), &fname, &mut out)?;
            }
            other => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                out.push(with_parsed_doc_tape(&raw, other, &fname, None, |t| {
                    Ok(t.to_scalar(0))
                })?);
            }
        }
    }
    Ok(out)
}

#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
fn drive_query_inputs(
    opts: &CliOptions,
    lazy_exec: &LazyExecutor,
    primary: Option<&PrimaryTable>,
    ndjson_as_table: bool,
    mut visit: impl FnMut(QueryInputItem<'_>, DocCtx<'_>) -> Result<Option<RunExit>, CliError>,
) -> Result<Option<RunExit>, CliError> {
    let files = input_files(opts);
    let first = files.first().copied().flatten().unwrap_or("<stdin>");
    if opts.raw_input && opts.slurp {
        let mut all = String::new();
        for f in &files {
            all.push_str(&String::from_utf8_lossy(
                &open_input(*f)?.read_all_bounded(opts.max_memory)?,
            ));
        }
        return visit(QueryInputItem::RawStr(&all), DocCtx(first, 0, 1));
    }
    if opts.raw_input {
        for (fi, f) in files.iter().enumerate() {
            let src = open_input(*f)?;
            let fname = src.name().to_owned();
            let mut r = into_byte_read(src);
            if let Some(e) =
                for_each_input_line(&mut *r, &fname, false, opts.max_memory, |ln, b| {
                    visit(
                        QueryInputItem::RawStr(&String::from_utf8_lossy(b)),
                        DocCtx(&fname, fi as i64, ln),
                    )
                })?
            {
                return Ok(Some(e));
            }
        }
        return Ok(None);
    }
    if opts.slurp {
        let vals = collect_all_inputs(opts, lazy_exec, primary)?;
        return visit(
            QueryInputItem::Scalar(ScalarValue::List(vals)),
            DocCtx(first, 0, 1),
        );
    }
    if let Some(pt) = primary
        && pt.from_stdin
        && matches!(pt.fmt, FormatId::Csv | FormatId::Tsv | FormatId::Parquet)
    {
        return visit(
            QueryInputItem::Table(Arc::clone(&pt.table)),
            DocCtx("<stdin>", 0, 1),
        );
    }
    for (fi, fpath) in files.iter().enumerate() {
        let fidx = fi as i64;
        if fi == 0
            && let Some(pt) = primary
            && !pt.from_stdin
            && (matches!(pt.fmt, FormatId::Csv | FormatId::Tsv | FormatId::Parquet)
                || (ndjson_as_table && pt.fmt == FormatId::Ndjson))
        {
            let ctx = DocCtx(fpath.unwrap_or("<stdin>"), 0, 1);
            if let Some(e) = visit(QueryInputItem::Table(Arc::clone(&pt.table)), ctx)? {
                return Ok(Some(e));
            }
            continue;
        }
        let src = open_input(*fpath)?;
        let fname = src.name().to_owned();
        let fmt = detect_source_format(&src, opts.from, *fpath);
        let exit = match fmt {
            FormatId::Ndjson => {
                let popts = json_parse_opts(opts.max_depth, false);
                let mut r = into_byte_read(src);
                let (mut rows, mut decided) = (None::<Vec<ScalarValue>>, !ndjson_as_table);
                let res = for_each_input_line(&mut *r, &fname, true, opts.max_memory, |ln, b| {
                    let tape = stury::formats::json::build_with_options(b, popts)
                        .map_err(|e| json_line_parse_err(&fname, ln, b, e.offset, e.kind))?;
                    if !decided {
                        decided = true;
                        if b.iter().find(|c| !c.is_ascii_whitespace()) == Some(&b'{') {
                            rows = Some(Vec::new());
                        }
                    }
                    if let Some(ref mut acc) = rows {
                        acc.push(tape.to_scalar(0));
                        Ok(None)
                    } else {
                        visit(QueryInputItem::JsonTape(b, &tape), DocCtx(&fname, fidx, ln))
                    }
                })?;
                match (res, rows) {
                    (Some(e), _) => Some(e),
                    (None, Some(acc)) => visit(
                        QueryInputItem::Scalar(ScalarValue::List(acc)),
                        DocCtx(&fname, fidx, 1),
                    )?,
                    (None, None) => None,
                }
            }
            FormatId::Rfc7464 => {
                let bytes = src.read_all_bounded(opts.max_memory)?;
                let popts = json_parse_opts(opts.max_depth, false);
                for_each_rfc7464_segment(&bytes, |ri, _, seg| {
                    match stury::formats::json::build_with_options(seg, popts) {
                        Ok(t) => visit(
                            QueryInputItem::JsonTape(seg, &t),
                            DocCtx(&fname, fidx, ri as i64),
                        ),
                        Err(e) => {
                            let _ = writeln!(
                                io::stderr().lock(),
                                "stury: {fname}: skipping corrupt RFC 7464 record: {:?}",
                                e.kind
                            );
                            Ok(None)
                        }
                    }
                })?
            }
            FormatId::Csv | FormatId::Tsv | FormatId::Parquet => visit(
                QueryInputItem::Table(table_source_from_input(src, fmt, opts)?),
                DocCtx(&fname, fidx, 1),
            )?,
            FormatId::Json => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                for_each_json_doc(&raw, &fname, opts.max_depth, false, |s, t, ln| {
                    visit(QueryInputItem::JsonTape(s, t), DocCtx(&fname, fidx, ln))
                })?
            }
            other => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                visit(
                    QueryInputItem::OtherDoc(&raw, other),
                    DocCtx(&fname, fidx, 1),
                )?
            }
        };
        if exit.is_some() {
            return Ok(exit);
        }
    }
    Ok(None)
}

#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
fn scan_table_to_scalar_rows(
    tbl: &dyn TableSource,
    exec: &dyn Executor,
    label: &str,
    out: &mut Vec<ScalarValue>,
) -> Result<(), CliError> {
    let batches = tbl
        .scan(None, &[], exec, &NeverCancel)
        .map_err(|e| CliError::runtime(format!("stury: {label}: {e}")))?;
    let schema = tbl.table_schema();
    for b in &batches {
        for r in 0..b.len() {
            let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
            let fields = b
                .columns
                .iter()
                .enumerate()
                .map(|(ci, c)| {
                    let name = schema
                        .columns
                        .get(ci)
                        .map_or_else(|| format!("col_{ci}"), |cd| cd.name.clone());
                    (name.into_boxed_str(), c.slice_row_typed_scalar(phys))
                })
                .collect();
            out.push(ScalarValue::Struct(fields));
        }
    }
    Ok(())
}

#[cfg(any(
    feature = "lang-jq",
    feature = "lang-sq",
    all(feature = "engine-nav", feature = "lang-nav"),
    all(feature = "engine-peg", feature = "lang-peg")
))]
fn emit_analyze(opts: &CliOptions, label: &str, details: &str, t0: std::time::Instant) {
    if opts.explain_analyze {
        let _ = writeln!(
            io::stderr().lock(),
            "== {label} Analyze ==\n{details} wall_ms={:.3}",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
}

fn with_parsed_doc_tape<R>(
    raw: &[u8],
    fmt: FormatId,
    fname: &str,
    err_ctx: Option<&str>,
    f: impl FnOnce(&TreeTape<'_>) -> Result<R, CliError>,
) -> Result<R, CliError> {
    #[cfg(any(feature = "cst", feature = "fmt-yaml", feature = "fmt-xml"))]
    let rt = |e: String| CliError::runtime(format!("stury: {fname}: {e}"));
    match fmt {
        FormatId::Json if err_ctx.is_some() => {
            let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(raw);
            let tape = stury::formats::json::build(body)
                .map_err(|e| json_parse_err(fname, body, e.offset as usize, e.kind, false))?;
            f(&tape)
        }
        #[cfg(feature = "cst")]
        FormatId::Jsonc | FormatId::Json5 => {
            let sb = stury::model::cst::SourceBuf::from_utf8(raw.to_vec())
                .map_err(|e| rt(format!("{e}")))?;
            let d = stury::formats::json::cst::JsonDialect::from_format_id(fmt)
                .ok_or_else(|| rt("unsupported json dialect".into()))?;
            let tree = stury::formats::json::cst::parse_json_cst(sb, d)
                .map_err(|e| rt(format!("{e:?}")))?;
            let (tape, _, _) = stury::formats::json::cst::project_json_tape(&tree)
                .map_err(|e| rt(format!("{e:?}")))?;
            f(&tape)
        }
        #[cfg(feature = "fmt-yaml")]
        FormatId::Yaml => {
            let sb = stury::model::cst::SourceBuf::from_utf8(raw.to_vec())
                .map_err(|e| rt(format!("{e}")))?;
            let tree =
                stury::formats::yaml::cst::parse_yaml_cst(sb).map_err(|e| rt(format!("{e:?}")))?;
            let (tape, _, _) = stury::formats::yaml::cst::project_yaml_tape(&tree)
                .map_err(|e| rt(format!("{e:?}")))?;
            f(&tape)
        }
        #[cfg(feature = "fmt-xml")]
        FormatId::Xml | FormatId::Html => {
            let (tape, _) = stury::formats::xml::parse_xml_to_tape(raw)
                .map_err(|e| rt(format!("XML parse error: {e:?}")))?;
            f(&tape)
        }
        _ => Err(CliError::usage(match err_ctx {
            Some(lang) => format!(
                "stury: --{lang} does not support input format '{}'",
                fmt.name()
            ),
            None => format!("stury: unsupported input format '{}'", fmt.name()),
        })),
    }
}

#[cfg(feature = "fmt-csv")]
fn make_csv_opts(opts: &CliOptions, fmt: FormatId) -> stury::formats::csv::CsvOptions {
    stury::formats::csv::CsvOptions {
        delimiter: opts.delimiter.or((fmt == FormatId::Tsv).then_some(b'\t')),
        has_header: opts.no_header.then_some(false),
        reject_errors: !opts.ragged,
        ..Default::default()
    }
}

fn resolve_filter(opts: &CliOptions) -> Result<(String, String), CliError> {
    if let Some(ref fpath) = opts.filter_file {
        return Ok((read_text_file(fpath, opts.max_memory)?, fpath.clone()));
    }
    if let Some(ref flt) = opts.filter {
        return Ok((flt.clone(), String::from("<top-level>")));
    }
    if opts.files.is_empty()
        && !opts.null_input
        && io::stdin().is_terminal()
        && io::stdout().is_terminal()
    {
        return Err(CliError::usage(
            "stury: no filter or input provided (run 'stury --help' for usage)",
        ));
    }
    let id = opts.lang.default_identity().ok_or_else(|| {
        CliError::usage(format!(
            "stury: --{} requires a filter/grammar argument",
            opts.lang.name()
        ))
    })?;
    Ok((String::from(id), String::from("<default>")))
}

fn make_query_engine(opts: &CliOptions) -> QueryEngine {
    let mut qopts = QueryOptions::default();
    qopts.sql.null_missing_columns = opts.null_missing_columns;
    if let Some(md) = opts.max_depth {
        qopts.sql.max_depth = md;
    }
    if let Some(mm) = opts.max_memory {
        qopts.engine = EngineConfig {
            memory_limit: mm,
            ..qopts.engine
        };
    }
    QueryEngine::new().with_options(qopts)
}

/// Top-level `query` subcommand dispatcher.
pub(crate) fn run_query(opts: &CliOptions) -> Result<RunExit, CliError> {
    if opts.in_place || opts.check {
        return run_edit(opts);
    }
    if opts.stream {
        if opts.lang != QueryLang::Jq {
            return Err(CliError::usage(format!(
                "stury: --stream requires --jq (cannot be used with --{})",
                opts.lang.name()
            )));
        }
        return run_json_stream(opts);
    }
    match opts.lang {
        QueryLang::Sq => run_sq(opts),
        QueryLang::Jq => run_jq(opts),
        QueryLang::Sql => run_sql(opts),
        QueryLang::JsonPath | QueryLang::XPath | QueryLang::Css => run_nav(opts),
        QueryLang::Peg => run_peg(opts),
    }
}

// ============================================================================
// Zero-DOM JSON `--stream` / `--stream-errors`
// ============================================================================

#[cfg(feature = "fmt-json")]
fn stream_event_to_scalar(ev: &stury::ops::query::StreamEvent) -> ScalarValue {
    use stury::ops::query::StreamEvent;
    let p = match ev {
        StreamEvent::Leaf { path, .. }
        | StreamEvent::Close { path }
        | StreamEvent::Error { path, .. } => {
            ScalarValue::List(path.iter().map(|s| s.to_scalar()).collect())
        }
    };
    ScalarValue::List(match ev {
        StreamEvent::Leaf { value, .. } => vec![p, value.clone()],
        StreamEvent::Close { .. } => vec![p],
        StreamEvent::Error { message, .. } => vec![ScalarValue::Utf8(message.clone()), p],
    })
}

#[cfg(feature = "fmt-json")]
fn parse_fused_fromstream_depth(filter: &str) -> Option<usize> {
    let inner = filter
        .trim()
        .strip_prefix("fromstream")?
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?
        .trim();
    if inner == "inputs" {
        return Some(0);
    }
    let (lhs, rhs) = inner.split_once('|')?;
    let depth = lhs.trim().parse::<usize>().ok()?;
    if depth == 0 {
        return None;
    }
    let arg = rhs
        .trim()
        .strip_prefix("truncate_stream")?
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?
        .trim();
    (arg == "inputs").then_some(depth)
}

#[cfg(feature = "lang-jq")]
fn jq_uses_inputs(prog: &stury::ir::JqProgram) -> bool {
    prog.code
        .iter()
        .any(|ins| ins.reg_a == 0 && matches!(prog.builtin_name(*ins), Some("input" | "inputs")))
}

#[cfg(feature = "lang-jq")]
fn jq_uses_cli_hooks(
    prog: &stury::ir::JqProgram,
    bound_vars: &BTreeMap<String, ScalarValue>,
) -> bool {
    prog.code.iter().any(|ins| match ins.op {
        stury::ir::Op::LoadGlobal => prog.globals.get(ins.imm32 as usize).is_some_and(|g| {
            matches!(
                g.as_str(),
                "ENV" | "DOCINDEX" | "FILEINDEX" | "FILENAME" | "ARGS"
            ) || bound_vars.contains_key(g)
        }),
        stury::ir::Op::CallBuiltin => matches!(
            prog.builtin_name(*ins),
            Some(
                "input_filename" | "input_line_number" | "debug" | "stderr" | "modulemeta" | "env"
            )
        ),
        _ => false,
    })
}

fn run_json_stream(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::formats::json::write::JsonWriter;
    use stury::ops::query::{JsonStreamConfig, StreamEvent, stream_json_zero_dom};

    let (out_fmt, wopts) = build_write_options(opts);
    let mut out = OutWriter::new(opts.unbuffered);
    let mut writer = JsonWriter::new(out_fmt, wopts.clone())
        .map_err(|e| CliError::usage(format!("stury: {e}")))?;
    let cfg = JsonStreamConfig {
        stream_errors: opts.stream_errors,
        max_depth: opts.max_depth.unwrap_or(512),
        max_nodes: opts.max_nodes.unwrap_or(0),
    };
    let (filter, file_label) = if opts.filter.is_some() || opts.filter_file.is_some() {
        resolve_filter(opts)?
    } else {
        (String::from("."), String::from("<default>"))
    };

    let (mut valid_events, mut error_events, mut emitted) = (0u64, 0u64, 0u64);
    let (mut last_truthy, mut stop) = (None, None::<Result<RunExit, CliError>>);
    let mut write_sc = |sc: &ScalarValue,
                        out: &mut OutWriter,
                        stop: &mut Option<Result<RunExit, CliError>>|
     -> bool {
        match writer.write_scalar(sc, out) {
            Ok(_) => {
                let _ = out.maybe_flush();
                emitted += 1;
                last_truthy = Some(!matches!(sc, ScalarValue::Null | ScalarValue::Bool(false)));
                true
            }
            Err(e) => {
                *stop = Some(map_write_err(e));
                false
            }
        }
    };

    if opts.null_input
        && !opts.slurp
        && !opts.stream_errors
        && let Some(trunc_depth) = parse_fused_fromstream_depth(&filter)
    {
        for fpath in input_files(opts) {
            let bytes = open_input(fpath)?.read_all_bounded(opts.max_memory)?;
            let res = stury::formats::json::stream::stream_json_fused_truncated(
                &bytes,
                trunc_depth,
                cfg,
                |v| write_sc(&v, &mut out, &mut stop),
            );
            if let Some(r) = stop {
                return r;
            }
            res.map_err(|msg| CliError::runtime(format!("stury: parse error: {msg}")))?;
        }
        return finish_output(&mut out, opts.exit_status, emitted, last_truthy);
    }

    #[cfg(feature = "lang-jq")]
    let mut jq_runner = if filter != "." {
        let (vars, var_names) = build_jq_bindings(opts)?;
        let search_paths = resolve_library_paths(&opts.lib_paths);
        let compiled =
            compile_jq_cli(opts, &filter, &file_label, &var_names, &search_paths, false)?;
        Some(JqStreamRunner::new(
            opts,
            make_query_engine(opts),
            compiled,
            vars,
            search_paths,
            out_fmt,
            wopts,
        )?)
    } else {
        None
    };
    #[cfg(not(feature = "lang-jq"))]
    let _ = (&filter, &file_label);

    #[cfg(feature = "lang-jq")]
    let uses_inputs = jq_runner
        .as_ref()
        .is_some_and(|r| jq_uses_inputs(&r.compiled.program));
    #[cfg(not(feature = "lang-jq"))]
    let uses_inputs = false;

    let mut emit_sc = |sc: &ScalarValue,
                       out: &mut OutWriter,
                       stop: &mut Option<Result<RunExit, CliError>>|
     -> bool {
        #[cfg(feature = "lang-jq")]
        if let Some(ref mut runner) = jq_runner {
            let mut store = stury::engine::vm::VmStore::new(b"");
            let h = store.from_scalar(sc);
            return match runner.run_one(h, &mut store, None, Vec::new(), out) {
                Ok((None, _)) => true,
                Ok((Some(exit), _)) => {
                    *stop = Some(Ok(exit));
                    false
                }
                Err(e) => {
                    *stop = Some(Err(e));
                    false
                }
            };
        }
        write_sc(sc, out, stop)
    };

    if opts.null_input && !uses_inputs {
        emit_sc(&ScalarValue::Null, &mut out, &mut stop);
        if let Some(r) = stop {
            return r;
        }
    } else {
        let collect = uses_inputs || opts.slurp;
        let mut acc = Vec::new();
        for fpath in input_files(opts) {
            let bytes = open_input(fpath)?.read_all_bounded(opts.max_memory)?;
            let res = stream_json_zero_dom(&bytes, cfg, |ev| {
                if matches!(ev, StreamEvent::Error { .. }) {
                    error_events += 1;
                } else {
                    valid_events += 1;
                }
                let sc = stream_event_to_scalar(&ev);
                if collect {
                    acc.push(sc);
                    true
                } else {
                    emit_sc(&sc, &mut out, &mut stop)
                }
            });
            if let Some(r) = stop {
                return r;
            }
            res.map_err(|msg| CliError::runtime(format!("stury: parse error: {msg}")))?;
        }
        if uses_inputs {
            #[cfg(feature = "lang-jq")]
            if let Some(ref mut runner) = jq_runner {
                let inputs = if opts.slurp {
                    vec![ScalarValue::List(acc)]
                } else {
                    acc
                };
                if let Some(exit) = runner.run_with_inputs(opts, &inputs, &mut out)? {
                    return Ok(exit);
                }
            }
        } else if opts.slurp {
            emit_sc(&ScalarValue::List(acc), &mut out, &mut stop);
            if let Some(r) = stop {
                return r;
            }
        }
    }
    #[cfg(feature = "lang-jq")]
    if let Some(ref runner) = jq_runner {
        (emitted, last_truthy) = (runner.emitted, runner.last_truthy);
    }
    if opts.stream_errors && error_events > 0 && valid_events == 0 {
        return out
            .flush_final()
            .map(|()| RunExit::Code(EXIT_RUNTIME))
            .or_else(|e| map_write_err(WriteError::Io(e)));
    }
    finish_output(&mut out, opts.exit_status, emitted, last_truthy)
}

// ============================================================================
// jq 1.8.2 Execution
// ============================================================================

#[cfg(feature = "lang-jq")]
fn make_jq_run_config(opts: &CliOptions) -> stury::engine::vm::JqRunConfig {
    let mut cfg = stury::engine::vm::JqRunConfig {
        exit_status: opts.exit_status,
        ..stury::engine::vm::JqRunConfig::default()
    };
    if let Some(steps) = opts.max_steps {
        cfg.max_steps = steps;
    }
    if let Some(mem) = opts.max_memory {
        cfg.max_mem_bytes = mem;
    }
    cfg
}

#[cfg(feature = "lang-jq")]
fn compile_jq_cli(
    opts: &CliOptions,
    filter: &str,
    file_label: &str,
    var_names: &[String],
    search_paths: &[String],
    enable_hybrid_split: bool,
) -> Result<stury::lang::jq::CompiledJq, CliError> {
    let search_refs: Vec<&str> = search_paths.iter().map(String::as_str).collect();
    let var_refs: Vec<&str> = var_names.iter().map(String::as_str).collect();
    let loader = super::io::FsModuleLoader;
    let copts = stury::lang::jq::JqCompileOptions {
        file_name: file_label,
        max_depth: opts
            .max_depth
            .unwrap_or(stury::lang::jq::DEFAULT_MAX_JQ_DEPTH),
        variables: &var_refs,
        search_paths: &search_refs,
        loader: if search_refs.is_empty() && opts.filter_file.is_none() {
            None
        } else {
            Some(&loader)
        },
        enable_hybrid_split,
    };
    stury::lang::jq::compile_jq_with_options(filter, &copts)
        .map_err(|e| CliError::compile(format!("{e}"), Some(filter), Some(e.offset)))
}

#[cfg(feature = "lang-jq")]
struct JqStreamRunner {
    engine: QueryEngine,
    compiled: stury::lang::jq::CompiledJq,
    bound_vars: BTreeMap<String, ScalarValue>,
    search_paths: Vec<String>,
    env_map: BTreeMap<String, String>,
    run_cfg: stury::engine::vm::JqRunConfig,
    clock: MonotonicClock,
    formatter: super::render::HandleFormatter,
    chunk_yield: usize,
    emitted: u64,
    last_truthy: Option<bool>,
    doc_idx: i64,
}

#[cfg(feature = "lang-jq")]
fn map_jq_stream_outcome(
    outcome: &stury::ops::query::JqStreamOutcome,
    out: &mut OutWriter,
) -> Result<Option<RunExit>, CliError> {
    if outcome.broken_pipe {
        return Ok(Some(RunExit::BrokenPipe));
    }
    if outcome.halted {
        if let Some(ref err) = outcome.error
            && !err.message.is_empty()
        {
            let _ = writeln!(io::stderr().lock(), "{err}");
        }
        let _ = out.flush_final();
        return Ok(Some(RunExit::Code(outcome.exit_code as u8)));
    }
    if let Some(ref err) = outcome.error {
        let _ = out.flush_final();
        return Err(CliError::with_code(err.exit_code as u8, format!("{err}")));
    }
    Ok(None)
}

#[cfg(feature = "lang-jq")]
impl JqStreamRunner {
    fn new(
        opts: &CliOptions,
        engine: QueryEngine,
        compiled: stury::lang::jq::CompiledJq,
        bound_vars: BTreeMap<String, ScalarValue>,
        search_paths: Vec<String>,
        out_fmt: FormatId,
        wopts: stury::model::write::WriteOptions,
    ) -> Result<Self, CliError> {
        let env_map = if compiled.program.globals.iter().any(|g| g == "ENV") {
            env::vars().collect()
        } else {
            BTreeMap::new()
        };
        let formatter = super::render::HandleFormatter::new(out_fmt, wopts)
            .map_err(|e| CliError::usage(format!("stury: {e}")))?;
        Ok(Self {
            engine,
            compiled,
            bound_vars,
            search_paths,
            env_map,
            run_cfg: make_jq_run_config(opts),
            clock: MonotonicClock::new(),
            formatter,
            chunk_yield: if opts.unbuffered { 1 } else { 64 },
            emitted: 0,
            last_truthy: None,
            doc_idx: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_one(
        &mut self,
        h: stury::engine::vm::ValueHandle,
        store: &mut stury::engine::vm::VmStore<'_>,
        ctx: Option<DocCtx<'_>>,
        extra_inputs: Vec<stury::engine::vm::ValueHandle>,
        out: &mut OutWriter,
    ) -> Result<(Option<RunExit>, usize), CliError> {
        let meta_loader = super::io::FsModuleLoader;
        let meta_hook_fn = |name: &str| -> Result<String, String> {
            let refs: Vec<&str> = self.search_paths.iter().map(String::as_str).collect();
            let mo = stury::lang::jq::JqCompileOptions {
                search_paths: &refs,
                loader: Some(&meta_loader),
                ..Default::default()
            };
            stury::lang::jq::inspect_module_meta(name, &mo).map_err(|e| format!("{e}"))
        };
        let mut session = stury::engine::vm::JqSession::new(&self.compiled.program);
        let vars = self
            .bound_vars
            .iter()
            .map(|(k, v)| (k.clone(), store.from_scalar(v)))
            .collect();
        let (fname, fidx, line_no) = ctx.map_or((None, 0, 1), |c| (Some(c.0.into()), c.1, c.2));
        let mut hooks = stury::engine::vm::JqRuntimeHooks {
            clock: Some(&self.clock),
            cancel: Some(&NeverCancel),
            env: self.env_map.clone(),
            vars,
            extra_inputs,
            input_filename: fname,
            input_line_number: line_no,
            doc_index: self.doc_idx,
            file_index: fidx,
            modulemeta_hook: Some(&meta_hook_fn),
            ..Default::default()
        };
        let outcome = self.engine.eval_jq_stream(
            &mut session,
            h,
            store,
            self.run_cfg,
            &mut hooks,
            self.chunk_yield,
            |vh, st| self.formatter.emit(vh, st, out),
        );
        let consumed = session.inputs_consumed();
        self.doc_idx += 1;
        if !hooks.debug_out.is_empty() {
            let mut stderr = io::stderr().lock();
            for line in &hooks.debug_out {
                let _ = writeln!(stderr, "{line}");
            }
        }
        self.emitted += outcome.emitted;
        if outcome.last_truthy.is_some() {
            self.last_truthy = outcome.last_truthy;
        }
        Ok((map_jq_stream_outcome(&outcome, out)?, consumed))
    }

    fn run_with_inputs(
        &mut self,
        opts: &CliOptions,
        vals: &[ScalarValue],
        out: &mut OutWriter,
    ) -> Result<Option<RunExit>, CliError> {
        let first = opts.files.first().map_or("<stdin>", String::as_str);
        let mut cursor = 0usize;
        loop {
            let mut store = stury::engine::vm::VmStore::new(b"");
            let (first_h, extra_slice, ln) = if opts.null_input {
                (stury::engine::vm::ValueHandle::NULL, vals, 1i64)
            } else if cursor < vals.len() {
                (
                    store.from_scalar(&vals[cursor]),
                    &vals[cursor + 1..],
                    (cursor + 1) as i64,
                )
            } else {
                return Ok(None);
            };
            let extra = extra_slice.iter().map(|v| store.from_scalar(v)).collect();
            let (exit, consumed) =
                self.run_one(first_h, &mut store, Some(DocCtx(first, 0, ln)), extra, out)?;
            if exit.is_some() {
                return Ok(exit);
            }
            if opts.null_input {
                return Ok(None);
            }
            cursor = cursor.saturating_add(1 + consumed);
        }
    }
}

#[cfg(feature = "fmt-json")]
fn parse_json_values_to_scalars(
    bytes: &[u8],
    src_name: &str,
    usage_err: bool,
) -> Result<Vec<ScalarValue>, CliError> {
    let mut out = Vec::new();
    for_each_json_doc(bytes, src_name, None, usage_err, |_, tape, _| {
        out.push(tape.to_scalar(0));
        Ok(None)
    })?;
    Ok(out)
}

struct ResolvedBindings {
    named: Vec<(String, ScalarValue)>,
    positional: Vec<ScalarValue>,
}

fn resolve_cli_bindings(opts: &CliOptions) -> Result<ResolvedBindings, CliError> {
    let mut named: Vec<(String, ScalarValue)> = Vec::new();
    for b in &opts.bindings {
        let (name, val) = match b {
            ArgBinding::Str(k, v) => (k.clone(), ScalarValue::Utf8(v.clone())),
            ArgBinding::Json(k, raw) => {
                let mut vals =
                    parse_json_values_to_scalars(raw.as_bytes(), &format!("--argjson {k}"), true)?;
                if vals.len() != 1 {
                    return Err(CliError::usage(format!(
                        "stury: --argjson {k}: expected a single JSON value"
                    )));
                }
                (k.clone(), vals.remove(0))
            }
            ArgBinding::RawFile(k, path) => (
                k.clone(),
                ScalarValue::Utf8(read_text_file(path, opts.max_memory)?),
            ),
            ArgBinding::SlurpFile(k, path) => {
                let text = read_text_file(path, opts.max_memory)?;
                (
                    k.clone(),
                    ScalarValue::List(parse_json_values_to_scalars(text.as_bytes(), path, true)?),
                )
            }
        };
        if let Some(slot) = named.iter_mut().find(|(n, _)| n == &name) {
            slot.1 = val;
        } else {
            named.push((name, val));
        }
    }
    let mut positional: Vec<ScalarValue> = opts
        .positional_args
        .iter()
        .cloned()
        .map(ScalarValue::Utf8)
        .collect();
    for raw in &opts.positional_jsonargs {
        let mut vals = parse_json_values_to_scalars(raw.as_bytes(), "--jsonargs", true)?;
        if vals.len() != 1 {
            return Err(CliError::usage(format!(
                "stury: --jsonargs: invalid JSON value '{raw}'"
            )));
        }
        positional.push(vals.remove(0));
    }
    Ok(ResolvedBindings { named, positional })
}

#[cfg(feature = "lang-jq")]
fn build_jq_bindings(
    opts: &CliOptions,
) -> Result<(BTreeMap<String, ScalarValue>, Vec<String>), CliError> {
    let resolved = resolve_cli_bindings(opts)?;
    let (mut vars, mut named_fields) = (BTreeMap::new(), Vec::with_capacity(resolved.named.len()));
    for (name, val) in resolved.named {
        named_fields.push((name.clone().into_boxed_str(), val.clone()));
        vars.insert(name, val);
    }
    vars.insert(
        String::from("ARGS"),
        ScalarValue::Struct(vec![
            (
                Box::from("positional"),
                ScalarValue::List(resolved.positional),
            ),
            (Box::from("named"), ScalarValue::Struct(named_fields)),
        ]),
    );
    let names = vars.keys().cloned().collect();
    Ok((vars, names))
}

#[cfg(feature = "lang-jq")]
fn run_jq(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::engine::vm::{ValueHandle, VmStore};

    let (filter, file_label) = resolve_filter(opts)?;
    let (mut bound_vars, mut var_names) = build_jq_bindings(opts)?;
    let mut engine = make_query_engine(opts);
    let lazy_exec = LazyExecutor::new(opts.threads);
    for w in &opts.with_tables {
        let tbl = load_table_source(&w.path, w.format, opts, &lazy_exec)?;
        engine = engine.with_table(&w.name, Arc::clone(&tbl));
        let mut rows = Vec::new();
        scan_table_to_scalar_rows(
            tbl.as_ref(),
            &InlineExecutor,
            &format!("--with {}", w.name),
            &mut rows,
        )?;
        bound_vars.insert(w.name.clone(), ScalarValue::List(rows));
        if !var_names.iter().any(|n| n == &w.name) {
            var_names.push(w.name.clone());
        }
    }

    let search_paths_owned = resolve_library_paths(&opts.lib_paths);
    let compiled = compile_jq_cli(
        opts,
        &filter,
        &file_label,
        &var_names,
        &search_paths_owned,
        true,
    )?;

    if opts.explain || opts.explain_analyze {
        let mut stderr = io::stderr().lock();
        let mode = if compiled.hybrid.is_some() {
            "hybrid-columnar-prefix"
        } else {
            "jq-vm"
        };
        let _ = writeln!(
            stderr,
            "== jq Route ==\nmode={mode} instructions={} globals={}",
            compiled.program.code.len(),
            compiled.program.globals.len()
        );
        if let Some(ref hybrid) = compiled.hybrid {
            let cols = (opts.files.len() == 1)
                .then(|| load_table_source(&opts.files[0], opts.from, opts, &lazy_exec).ok())
                .flatten()
                .map(|tbl| {
                    tbl.table_schema()
                        .columns
                        .iter()
                        .map(|c| (c.name.clone(), c.logical_type.clone()))
                        .collect::<Vec<_>>()
                });
            let preview = || {
                hybrid
                    .prefix
                    .referenced_cols
                    .iter()
                    .map(|c| (c.clone(), stury::model::columnar::LogicalType::Int64))
                    .collect::<Vec<_>>()
            };
            if let Some((plan, _, _, _)) = cols
                .as_deref()
                .and_then(|c| hybrid.prefix.build_plan_arena(c))
                .or_else(|| hybrid.prefix.build_plan_arena(&preview()))
            {
                let _ = writeln!(
                    stderr,
                    "== jq Columnar Prefix ==\n{}",
                    stury::engine::opt::format_plan_tree(&plan)
                );
            }
            match &hybrid.residual_tail {
                Some(t) => {
                    let _ = writeln!(
                        stderr,
                        "residual_tail=jq-vm instructions={} globals={}",
                        t.code.len(),
                        t.globals.len()
                    );
                }
                None => {
                    let _ = writeln!(stderr, "residual_tail=none");
                }
            }
        }
        if opts.explain && !opts.explain_analyze {
            return Ok(RunExit::Code(EXIT_OK));
        }
    }

    let (out_fmt, wopts) = build_write_options(opts);
    let mut out = OutWriter::new(opts.unbuffered);
    let run_cfg = make_jq_run_config(opts);
    let clock = MonotonicClock::new();
    let t0 = std::time::Instant::now();
    let mut actual_route = "jq-vm";

    let table_json_fast_eligible = matches!(out_fmt, FormatId::Json | FormatId::Ndjson)
        && wopts.compact
        && !wopts.color
        && !wopts.sort_keys
        && !wopts.ascii
        && !wopts.raw_output
        && !wopts.join_output
        && !wopts.nul_terminated
        && matches!(
            wopts.framing,
            None | Some(stury::model::format::RecordFraming::Newline)
        )
        && !opts.unbuffered;
    let hybrid_eligible = !opts.null_input
        && !opts.raw_input
        && !opts.slurp
        && opts.files.len() == 1
        && compiled.hybrid.as_ref().is_some_and(|h| {
            !h.prefix.iterates_root && h.residual_tail.is_none() && h.prefix.has_project()
        })
        && opts.with_tables.is_empty()
        && !jq_uses_cli_hooks(&compiled.program, &bound_vars)
        && table_json_fast_eligible
        && opts.max_depth.is_none();
    if hybrid_eligible {
        let fpath = Some(opts.files[0].as_str());
        if let Ok(InputSource::Random { reader, name, len }) = open_input(fpath)
            && opts.max_memory.is_none_or(|cap| len < (cap as u64) / 2)
            && detect_format(
                opts.from,
                fpath,
                &peek_read_at(reader.as_ref(), 8192).unwrap_or_default(),
            ) == FormatId::Ndjson
            && let Ok(tbl) = stury::ops::query::NdjsonTableSource::from_read_at(Arc::clone(&reader))
        {
            let est_rows = tbl.row_count_hint().unwrap_or(0) as u64;
            let hybrid_eng = make_query_engine(opts).with_primary(Arc::new(tbl));
            match hybrid_eng.try_query_jq_table_hybrid_into_json(
                &compiled,
                run_cfg,
                lazy_exec.select(Some(len)),
                &NeverCancel,
                &clock,
                &mut out,
            ) {
                Ok(Some(outcome)) => {
                    if !outcome.broken_pipe {
                        emit_analyze(
                            opts,
                            "jq",
                            &format!(
                                "route=hybrid-columnar-prefix inputs={} outputs={}",
                                est_rows.max(outcome.emitted),
                                outcome.emitted
                            ),
                            t0,
                        );
                    }
                    if let Some(exit) = map_jq_stream_outcome(&outcome, &mut out)? {
                        return Ok(exit);
                    }
                    return out
                        .flush_final()
                        .map(|()| RunExit::Code(outcome.exit_code as u8))
                        .or_else(|e| map_write_err(WriteError::Io(e)));
                }
                Ok(None)
                | Err(QueryError::Engine(EngineError::Source(_) | EngineError::OutOfMemory)) => {
                    actual_route = "jq-vm-fallback";
                }
                Err(e) => {
                    let _ = out.flush_final();
                    return Err(CliError::runtime(format!("stury: {name}: {e}")));
                }
            }
        }
    }

    let uses_inputs = jq_uses_inputs(&compiled.program);
    let mut runner = JqStreamRunner::new(
        opts,
        engine,
        compiled,
        bound_vars,
        search_paths_owned,
        out_fmt,
        wopts,
    )?;

    if opts.null_input && !uses_inputs {
        let mut store = VmStore::new(b"");
        if let (Some(exit), _) =
            runner.run_one(ValueHandle::NULL, &mut store, None, Vec::new(), &mut out)?
        {
            return Ok(exit);
        }
    } else if uses_inputs {
        let all_vals = collect_all_inputs(opts, &lazy_exec, None)?;
        if let Some(exit) = runner.run_with_inputs(opts, &all_vals, &mut out)? {
            return Ok(exit);
        }
    } else if let Some(exit) =
        drive_query_inputs(opts, &lazy_exec, None, false, |item, ctx| match item {
            QueryInputItem::JsonTape(slice, tape) => {
                let mut store = VmStore::new(slice);
                let tid = store.attach_tape(tape);
                runner
                    .run_one(
                        ValueHandle::from_tree_node(tid, 0),
                        &mut store,
                        Some(ctx),
                        Vec::new(),
                        &mut out,
                    )
                    .map(|(e, _)| e)
            }
            QueryInputItem::Table(tbl) => {
                if table_json_fast_eligible
                    && opts.with_tables.is_empty()
                    && !runner
                        .compiled
                        .hybrid
                        .as_ref()
                        .is_some_and(|h| h.prefix.iterates_root)
                    && !jq_uses_cli_hooks(&runner.compiled.program, &runner.bound_vars)
                {
                    let est_rows = tbl.row_count_hint().unwrap_or(0) as u64;
                    let table_eng = make_query_engine(opts).with_primary(Arc::clone(&tbl));
                    let outcome = table_eng
                        .query_jq_table_into_json(
                            &runner.compiled,
                            runner.run_cfg,
                            lazy_exec.select(None),
                            &NeverCancel,
                            &runner.clock,
                            &mut out,
                        )
                        .map_err(|e| CliError::runtime(format!("stury: {}: {e}", ctx.0)))?;
                    if outcome.used_hybrid_prefix {
                        actual_route = "hybrid-columnar-prefix";
                    }
                    runner.doc_idx += est_rows.max(outcome.emitted) as i64;
                    runner.emitted += outcome.emitted;
                    if outcome.last_truthy.is_some() {
                        runner.last_truthy = outcome.last_truthy;
                    }
                    return map_jq_stream_outcome(&outcome, &mut out);
                }
                let mut rows = Vec::new();
                scan_table_to_scalar_rows(tbl.as_ref(), lazy_exec.select(None), ctx.0, &mut rows)?;
                for (ri, row) in rows.iter().enumerate() {
                    let mut store = VmStore::new(b"");
                    let h = store.from_scalar(row);
                    let c = DocCtx(ctx.0, ctx.1, ri as i64 + 1);
                    if let (Some(exit), _) =
                        runner.run_one(h, &mut store, Some(c), Vec::new(), &mut out)?
                    {
                        return Ok(Some(exit));
                    }
                }
                Ok(None)
            }
            other => {
                let mut store = VmStore::new(b"");
                let h = match other {
                    QueryInputItem::RawStr(s) => store.alloc_owned_str(s.as_bytes()),
                    QueryInputItem::Scalar(sc) => store.from_scalar(&sc),
                    QueryInputItem::OtherDoc(raw, fmt) => {
                        let sc =
                            with_parsed_doc_tape(raw, fmt, ctx.0, None, |t| Ok(t.to_scalar(0)))?;
                        store.from_scalar(&sc)
                    }
                    _ => unreachable!(),
                };
                runner
                    .run_one(h, &mut store, Some(ctx), Vec::new(), &mut out)
                    .map(|(e, _)| e)
            }
        })?
    {
        return Ok(exit);
    }

    emit_analyze(
        opts,
        "jq",
        &format!(
            "route={actual_route} inputs={} outputs={}",
            runner.doc_idx, runner.emitted
        ),
        t0,
    );
    finish_output(
        &mut out,
        opts.exit_status,
        runner.emitted,
        runner.last_truthy,
    )
}

#[cfg(not(feature = "lang-jq"))]
fn run_jq(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: --jq requires the 'lang-jq' feature",
    ))
}

// ============================================================================
// SQL Execution (strictly streaming via `execute_into_sink` + `WriterBatchSink`)
// ============================================================================

fn load_table_source(
    path: &str,
    explicit_fmt: Option<FormatId>,
    opts: &CliOptions,
    _lazy_exec: &LazyExecutor,
) -> Result<Arc<dyn TableSource>, CliError> {
    let src = open_input(Some(path))?;
    let fmt = detect_source_format(&src, explicit_fmt, Some(path));
    table_source_from_input(src, fmt, opts)
}

fn table_source_from_input(
    src: InputSource,
    fmt: FormatId,
    opts: &CliOptions,
) -> Result<Arc<dyn TableSource>, CliError> {
    let fname = src.name().to_owned();
    let rt = |e: String| CliError::runtime(format!("stury: {fname}: {e}"));
    match fmt {
        #[cfg(feature = "fmt-parquet")]
        FormatId::Parquet => Ok(Arc::new(
            stury::ops::query::ParquetTableSource::from_read_at(into_read_at(
                src,
                opts.max_memory,
            )?)
            .map_err(|e| rt(e.to_string()))?,
        )),
        FormatId::Csv | FormatId::Tsv => Ok(Arc::new(
            stury::ops::query::CsvTableSource::from_read_at_with_options(
                into_read_at(src, opts.max_memory)?,
                make_csv_opts(opts, fmt),
            )
            .map_err(|e| rt(e.to_string()))?,
        )),
        FormatId::Ndjson => Ok(Arc::new(
            stury::ops::query::NdjsonTableSource::from_read_at(into_read_at(src, opts.max_memory)?)
                .map_err(|e| rt(e.to_string()))?,
        )),
        FormatId::Json => {
            let raw = src.read_all_bounded(opts.max_memory)?;
            let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
            let tape = stury::formats::json::build(body)
                .map_err(|e| json_parse_err(&fname, body, e.offset as usize, e.kind, false))?;
            Ok(Arc::new(
                BatchTableSource::from_tree_tape(&tape).map_err(|e| rt(e.to_string()))?,
            ))
        }
        other => {
            let raw = src.read_all_bounded(opts.max_memory)?;
            let first = with_parsed_doc_tape(&raw, other, &fname, None, |t| Ok(t.to_scalar(0)))?;
            let b = match first {
                ScalarValue::Struct(fields) if !fields.is_empty() => {
                    let (cols, vals): (Vec<_>, Vec<_>) = fields
                        .into_iter()
                        .map(|(k, v)| ((String::from(k.as_ref()), v.logical_type()), v))
                        .unzip();
                    BatchTableSource::from_rows(
                        stury::lang::sql::TableSchema::from_pairs(cols),
                        &[vals],
                    )
                }
                val => BatchTableSource::from_rows(
                    stury::lang::sql::TableSchema::from_pairs([("value", val.logical_type())]),
                    &[vec![val]],
                ),
            }
            .map_err(|e| rt(e.to_string()))?;
            Ok(Arc::new(b))
        }
    }
}

fn apply_engine_params(
    mut engine: QueryEngine,
    opts: &CliOptions,
) -> Result<(QueryEngine, ResolvedBindings), CliError> {
    let resolved = resolve_cli_bindings(opts)?;
    for (k, v) in &resolved.named {
        engine = engine.with_param(k, v.clone());
    }
    if opts.args_mode_used || !resolved.positional.is_empty() {
        engine = engine.with_param("positional", ScalarValue::List(resolved.positional.clone()));
    }
    Ok((engine, resolved))
}

fn attach_with_tables(
    mut engine: QueryEngine,
    opts: &CliOptions,
    lazy_exec: &LazyExecutor,
) -> Result<QueryEngine, CliError> {
    for w in &opts.with_tables {
        let tbl = load_table_source(&w.path, w.format, opts, lazy_exec)?;
        engine = engine.with_table(&w.name, tbl);
    }
    Ok(engine)
}

struct PrimaryTable {
    table: Arc<dyn TableSource>,
    len: Option<u64>,
    #[cfg_attr(not(any(feature = "lang-jq", feature = "lang-sq")), allow(dead_code))]
    fmt: FormatId,
    #[cfg_attr(not(any(feature = "lang-jq", feature = "lang-sq")), allow(dead_code))]
    from_stdin: bool,
}

fn probe_primary_table(
    opts: &CliOptions,
    tabular_only: bool,
) -> Result<Option<PrimaryTable>, CliError> {
    if opts.null_input || (tabular_only && (opts.raw_input || opts.slurp || opts.files.len() > 1)) {
        return Ok(None);
    }
    if let Some(first) = opts.files.first() {
        let src = open_input(Some(first))?;
        let len = src.byte_len();
        let fmt = detect_source_format(&src, opts.from, Some(first));
        if tabular_only {
            let ok_ndjson = fmt == FormatId::Ndjson
                && len.is_some_and(|l| opts.max_memory.is_none_or(|cap| l < (cap as u64) / 2))
                && match &src {
                    InputSource::Random { reader, .. } => {
                        peek_read_at(reader.as_ref(), 4096).ok().and_then(|h| {
                            let b = h.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&h);
                            b.iter().find(|c| !c.is_ascii_whitespace()).copied()
                        }) == Some(b'{')
                    }
                    InputSource::Stream { .. } => false,
                };
            if !matches!(fmt, FormatId::Csv | FormatId::Tsv | FormatId::Parquet) && !ok_ndjson {
                return Ok(None);
            }
        }
        return match table_source_from_input(src, fmt, opts) {
            Ok(table) => Ok(Some(PrimaryTable {
                table,
                len,
                fmt,
                from_stdin: false,
            })),
            Err(_) if tabular_only && fmt == FormatId::Ndjson => Ok(None),
            Err(e) => Err(e),
        };
    }
    if !io::stdin().is_terminal()
        && (!tabular_only
            || matches!(
                opts.from,
                Some(FormatId::Csv | FormatId::Tsv | FormatId::Parquet)
            ))
    {
        let bytes = open_input(None)?.read_all_bounded(opts.max_memory)?;
        if !bytes.is_empty() {
            let fmt = detect_format(opts.from, None, &bytes[..bytes.len().min(8192)]);
            let owned = InputSource::Random {
                len: bytes.len() as u64,
                reader: Arc::new(stury::host::OwnedReadAt::from_vec(bytes)),
                name: String::from("<stdin>"),
            };
            let len = owned.byte_len();
            let table = table_source_from_input(owned, fmt, opts)?;
            return Ok(Some(PrimaryTable {
                table,
                len,
                fmt,
                from_stdin: true,
            }));
        }
    }
    Ok(None)
}

fn execute_relational_plan(
    opts: &CliOptions,
    engine: &QueryEngine,
    plan: &QueryPlan,
    exec: &dyn Executor,
    clock: &MonotonicClock,
    is_scalar_yield: bool,
    sq_t0: Option<std::time::Instant>,
) -> Result<RunExit, CliError> {
    let (out_fmt, wopts) = build_write_options(opts);
    let mut sink = CliBatchSink::new(
        out_fmt,
        wopts,
        OutWriter::new(opts.unbuffered),
        plan.output_names.clone(),
        plan.output_schema.clone(),
        is_scalar_yield,
    )
    .map_err(|e| CliError::usage(format!("stury: {e}")))?;
    let res = match engine.execute_into_sink(plan, exec, &NeverCancel, clock, &mut sink) {
        Ok(r) => r,
        Err(QueryError::Engine(EngineError::Io(IoError::BrokenPipe))) => {
            return Ok(RunExit::BrokenPipe);
        }
        Err(e) => return Err(CliError::runtime(format!("stury: {e}"))),
    };
    let (emitted, last_truthy) = (sink.emitted(), sink.last_truthy());
    if opts.explain_analyze {
        let mut stderr = io::stderr().lock();
        let _ = writeln!(stderr, "{}", res.format_explain_analyze(plan));
        if let Some(t0) = sq_t0 {
            let _ = writeln!(
                stderr,
                "== sq Analyze ==\nroute=relational-plan outputs={emitted} wall_ms={:.3}",
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
    Ok(RunExit::Code(exit_code_for_status(
        opts.exit_status,
        emitted,
        last_truthy,
    )))
}

fn run_sql(opts: &CliOptions) -> Result<RunExit, CliError> {
    let (sql, _) = resolve_filter(opts)?;
    let lazy_exec = LazyExecutor::new(opts.threads);
    let (mut engine, _) = apply_engine_params(make_query_engine(opts), opts)?;
    let primary = probe_primary_table(opts, false)?;
    let primary_len = primary.as_ref().and_then(|pt| pt.len);
    if let Some(pt) = primary {
        engine = engine.with_primary(pt.table);
    }
    engine = attach_with_tables(engine, opts, &lazy_exec)?;

    let plan = engine.compile_sql(&sql).map_err(|e| match e {
        QueryError::Sql(se) => {
            let off = se.offset;
            CliError::compile(format!("stury: sql error: {se}"), Some(&sql), Some(off))
        }
        other => CliError::compile(format!("stury: {other}"), Some(&sql), None),
    })?;

    if opts.explain && !opts.explain_analyze {
        let _ = writeln!(io::stderr().lock(), "{}", plan.format_explain());
        return Ok(RunExit::Code(EXIT_OK));
    }

    let clock = MonotonicClock::new();
    execute_relational_plan(
        opts,
        &engine,
        &plan,
        lazy_exec.select(primary_len),
        &clock,
        false,
        None,
    )
}

// ============================================================================
// Stury Query (`sq`) Execution, Declarative `check`, and Lossless CST `edit`
// ============================================================================

#[cfg(all(feature = "lang-sq", feature = "lang-jq"))]
use super::io::FsModuleLoader as SqModuleLoader;

#[cfg(all(feature = "lang-sq", not(feature = "lang-jq")))]
struct SqModuleLoader;
#[cfg(all(feature = "lang-sq", not(feature = "lang-jq")))]
impl stury::lang::ModuleLoader for SqModuleLoader {
    fn load(&self, path: &str) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }
}

#[cfg(feature = "lang-sq")]
fn map_sq_err(err: QueryError, src: &str) -> Result<RunExit, CliError> {
    match err {
        QueryError::Sq(se) => {
            let off = se.offset;
            Err(CliError::compile(
                format!("stury: sq error: {se}"),
                Some(src),
                Some(off),
            ))
        }
        QueryError::Engine(EngineError::Io(IoError::BrokenPipe)) => Ok(RunExit::BrokenPipe),
        other => Err(CliError::runtime(format!("stury: {other}"))),
    }
}

#[cfg(feature = "lang-sq")]
struct SqPrepared {
    lazy_exec: LazyExecutor,
    engine: QueryEngine,
    primary: Option<PrimaryTable>,
    search_paths: Vec<String>,
    clock: MonotonicClock,
    compiled: stury::lang::sq::CompiledSq,
}

#[cfg(feature = "lang-sq")]
fn make_sq_run_opts<'a>(
    opts: &CliOptions,
    file_name: &'a str,
    refs: &'a [&'a str],
    loader: &'a SqModuleLoader,
    clock: &'a MonotonicClock,
) -> stury::ops::query::SqRunOptions<'a> {
    let mut ro = stury::ops::query::SqRunOptions::default();
    ro.compile.file_name = file_name;
    ro.compile.search_paths = refs;
    ro.compile.loader = Some(loader);
    ro.compile.shadowing_policy = opts.sq_shadowing;
    if let Some(d) = opts.max_depth {
        ro.compile.max_depth = d;
    }
    if let Some(s) = opts.max_steps {
        ro.max_steps = s;
    }
    if let Some(m) = opts.max_memory {
        ro.max_mem_bytes = m;
    }
    ro.clock = Some(clock);
    ro.cancel = Some(&NeverCancel);
    ro
}

#[cfg(feature = "lang-sq")]
impl SqPrepared {
    fn compile(
        opts: &CliOptions,
        src: &str,
        file_label: &str,
        wrap_mode: stury::lang::sq::SqWrapMode,
        probe_primary: bool,
    ) -> Result<Result<Self, RunExit>, CliError> {
        let lazy_exec = LazyExecutor::new(opts.threads);
        let (engine, _) = apply_engine_params(make_query_engine(opts), opts)?;
        let mut engine = attach_with_tables(engine, opts, &lazy_exec)?;
        let primary = if probe_primary {
            probe_primary_table(opts, true)?
        } else {
            None
        };
        if let Some(ref pt) = primary {
            engine = engine.with_primary(Arc::clone(&pt.table));
        }
        let mut search_paths: Vec<String> = opts
            .filter_file
            .as_deref()
            .filter(|&fp| fp != "-")
            .and_then(|fp| Path::new(fp).parent())
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_string_lossy().into_owned())
            .into_iter()
            .collect();
        search_paths.extend(resolve_library_paths(&opts.lib_paths));

        let clock = MonotonicClock::new();
        let refs: Vec<&str> = search_paths.iter().map(String::as_str).collect();
        let loader = SqModuleLoader;
        let mut ro = make_sq_run_opts(opts, file_label, &refs, &loader, &clock);
        ro.compile.wrap_mode = wrap_mode;
        let compiled = match engine.compile_sq_with_options(src, &ro.compile) {
            Ok(c) => c,
            Err(e) => return map_sq_err(e, src).map(Err),
        };
        if !compiled.warnings.is_empty() {
            let mut stderr = io::stderr().lock();
            for w in &compiled.warnings {
                let _ = writeln!(
                    stderr,
                    "stury: warning: {file_label}:{}:{}: {}",
                    w.line, w.col, w.message
                );
            }
        }
        Ok(Ok(Self {
            lazy_exec,
            engine,
            primary,
            search_paths,
            clock,
            compiled,
        }))
    }
}

#[cfg(feature = "lang-sq")]
fn explain_sq_route(
    opts: &CliOptions,
    mode_label: &str,
    compiled: &stury::lang::sq::CompiledSq,
    plan: Option<&QueryPlan>,
) -> bool {
    if !(opts.explain || opts.explain_analyze) {
        return false;
    }
    let mut stderr = io::stderr().lock();
    let (mode, extra) = if plan.is_some() {
        ("relational-plan", String::new())
    } else {
        let (i, g) = compiled
            .bytecode
            .as_ref()
            .map_or((0, 0), |b| (b.code.len(), b.globals.len()));
        ("jq-vm", format!(" instructions={i} globals={g}"))
    };
    let _ = writeln!(
        stderr,
        "== sq Route ==\nmode={mode} program_mode={mode_label}{extra} uses_facts={} warnings={}",
        compiled.uses_facts,
        compiled.warnings.len()
    );
    if let Some(qp) = plan {
        if opts.explain && !opts.explain_analyze {
            let _ = writeln!(stderr, "{}", qp.format_explain());
            return true;
        }
        return false;
    }
    if !compiled.imports.is_empty() {
        let _ = writeln!(stderr, "imports=[{}]", compiled.imports.join(", "));
    }
    opts.explain && !opts.explain_analyze
}

#[cfg(feature = "lang-sq")]
fn run_sq(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::lang::sq::{SqProgramMode, SqWrapMode};

    let (filter, file_label) = resolve_filter(opts)?;
    let prep = match SqPrepared::compile(opts, &filter, &file_label, SqWrapMode::Query, true)? {
        Ok(p) => p,
        Err(exit) => return Ok(exit),
    };
    match prep.compiled.mode {
        #[cfg(feature = "cst")]
        SqProgramMode::Check => return run_sq_check_body(opts, &filter, &prep),
        #[cfg(feature = "cst")]
        SqProgramMode::Update => return run_sq_edit_body(opts, &filter, &prep),
        #[cfg(not(feature = "cst"))]
        SqProgramMode::Check | SqProgramMode::Update => {
            return Err(CliError::usage(
                "stury: sq check/update requires the 'cst' feature",
            ));
        }
        SqProgramMode::Query => {}
    }

    let t0 = std::time::Instant::now();
    if let Some(plan) = prep.compiled.plan.clone()
        && let Some(ref pt) = prep.primary
    {
        let (output_names, output_schema) = plan
            .root()
            .and_then(|rid| plan.node(rid))
            .map_or_else(Default::default, |n| {
                (n.output_names.clone(), n.output_schema.clone())
            });
        let optimized = stury::engine::opt::optimize_plan(plan.clone(), &Default::default())
            .map_err(|e| CliError::runtime(format!("stury: {e}")))?;
        let qp = QueryPlan {
            logical_plan: plan,
            optimized,
            output_names,
            output_schema,
            param_names: Vec::new(),
        };
        if explain_sq_route(opts, "Query", &prep.compiled, Some(&qp)) {
            return Ok(RunExit::Code(EXIT_OK));
        }
        let is_scalar = prep.compiled.is_scalar_yield();
        return execute_relational_plan(
            opts,
            &prep.engine,
            &qp,
            prep.lazy_exec.select(pt.len),
            &prep.clock,
            is_scalar,
            Some(t0),
        );
    }

    if explain_sq_route(opts, "Query", &prep.compiled, None) {
        return Ok(RunExit::Code(EXIT_OK));
    }

    let (out_fmt, wopts) = build_write_options(opts);
    let mut sink = super::render::SqValueSink::new(out_fmt, wopts)
        .map_err(|e| CliError::usage(format!("stury: {e}")))?;
    let mut out = OutWriter::new(opts.unbuffered);
    let (mut docs_seen, mut total_emitted, mut last_truthy) = (0u64, 0u64, None);
    let search_refs: Vec<&str> = prep.search_paths.iter().map(String::as_str).collect();
    let loader = SqModuleLoader;
    let run_opts = make_sq_run_opts(opts, &file_label, &search_refs, &loader, &prep.clock);

    let mut emit_vals =
        |res: Result<Vec<ScalarValue>, QueryError>| -> Result<Option<RunExit>, CliError> {
            let vals = match res {
                Ok(v) => v,
                Err(e) => return map_sq_err(e, &filter).map(Some),
            };
            sink.emit_values(&vals, &mut out, &mut total_emitted, &mut last_truthy)
                .map(|()| None)
                .or_else(|e| map_write_err(e).map(Some))
        };
    let eval_scalar =
        |val: ScalarValue, extra: &[ScalarValue], ro: &stury::ops::query::SqRunOptions<'_>| {
            if extra.is_empty() {
                prep.engine
                    .eval_compiled_sq_value(&prep.compiled, val, ro)
                    .map(|r| r.values)
            } else {
                let mut ro2 = ro.clone();
                ro2.extra_inputs = extra.to_vec();
                prep.engine
                    .eval_compiled_sq_value(&prep.compiled, val, &ro2)
                    .map(|r| r.values)
            }
        };

    let bc = prep.compiled.bytecode.as_ref();
    let uses_inputs = bc.is_some_and(|p| {
        p.code
            .iter()
            .any(|ins| p.builtin_name(*ins) == Some("__sq_inputs"))
    });
    let iterates_input = bc.is_some_and(|p| {
        p.code.windows(2).any(|w| {
            w[0].op == stury::ir::Op::LoadInput && p.builtin_name(w[1]) == Some("__sq_iter_arr")
        })
    });

    if opts.null_input && !uses_inputs {
        docs_seen = 1;
        if let Some(exit) = emit_vals(eval_scalar(ScalarValue::Null, &[], &run_opts))? {
            return Ok(exit);
        }
    } else if uses_inputs && !(opts.raw_input && opts.slurp) {
        let all = collect_all_inputs(opts, &prep.lazy_exec, prep.primary.as_ref())?;
        docs_seen = all.len() as u64;
        if let Some(exit) = emit_vals(eval_scalar(ScalarValue::List(all.clone()), &all, &run_opts))?
        {
            return Ok(exit);
        }
    } else if let Some(exit) = drive_query_inputs(
        opts,
        &prep.lazy_exec,
        prep.primary.as_ref(),
        iterates_input,
        |item, ctx| {
            let mut doc_opts = run_opts.clone();
            doc_opts.compile.file_name = ctx.0;
            docs_seen += 1;
            let res = match item {
                QueryInputItem::RawStr(s) => {
                    eval_scalar(ScalarValue::Utf8(s.to_owned()), &[], &doc_opts)
                }
                QueryInputItem::JsonTape(slice, tape) => {
                    let adv = (tape.root_close() as usize).max(1).min(slice.len());
                    prep.engine
                        .eval_compiled_sq_tape(
                            &prep.compiled,
                            &slice[..adv],
                            tape,
                            FormatId::Json,
                            &doc_opts,
                        )
                        .map(|r| r.values)
                }
                QueryInputItem::Scalar(sc) => {
                    let extra = match &sc {
                        ScalarValue::List(v) if opts.slurp => v.as_slice(),
                        _ => &[],
                    };
                    eval_scalar(sc.clone(), extra, &doc_opts)
                }
                QueryInputItem::Table(tbl) => {
                    let mut rows = Vec::new();
                    scan_table_to_scalar_rows(
                        tbl.as_ref(),
                        prep.lazy_exec.select(None),
                        ctx.0,
                        &mut rows,
                    )?;
                    eval_scalar(ScalarValue::List(rows), &[], &doc_opts)
                }
                QueryInputItem::OtherDoc(raw, fmt) => {
                    #[cfg(feature = "cst")]
                    if fmt.caps().flags.contains(CapFlags::HAS_CST) {
                        return emit_vals(
                            prep.engine
                                .eval_compiled_sq_doc(&prep.compiled, raw, fmt, &doc_opts)
                                .map(|r| r.values),
                        );
                    }
                    eval_scalar(
                        with_parsed_doc_tape(raw, fmt, ctx.0, None, |t| Ok(t.to_scalar(0)))?,
                        &[],
                        &doc_opts,
                    )
                }
            };
            emit_vals(res)
        },
    )? {
        return Ok(exit);
    }

    if let Err(e) = sink.finish(&mut out) {
        return map_write_err(e);
    }
    emit_analyze(
        opts,
        "sq",
        &format!("route=jq-vm inputs={docs_seen} outputs={total_emitted}"),
        t0,
    );
    finish_output(&mut out, opts.exit_status, total_emitted, last_truthy)
}

#[cfg(not(feature = "lang-sq"))]
fn run_sq(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: default 'sq' language is not enabled in this build; pass --jq, --sql, --jsonpath, --xpath, --css, or --peg",
    ))
}

#[cfg(all(feature = "lang-sq", feature = "cst"))]
fn run_sq_check(opts: &CliOptions) -> Result<RunExit, CliError> {
    let (script, label) = if let Some(ref fp) = opts.filter_file {
        (read_text_file(fp, opts.max_memory)?, fp.clone())
    } else if let Some(ref flt) = opts.filter {
        (flt.clone(), String::from("<check>"))
    } else {
        return Err(CliError::usage(
            "stury: check --sq requires a check expression or -f FILE",
        ));
    };
    match SqPrepared::compile(
        opts,
        &script,
        &label,
        stury::lang::sq::SqWrapMode::Check,
        false,
    )? {
        Ok(prep) => run_sq_check_body(opts, &script, &prep),
        Err(exit) => Ok(exit),
    }
}

#[cfg(all(feature = "lang-sq", feature = "cst"))]
fn run_sq_check_body(
    opts: &CliOptions,
    script: &str,
    prep: &SqPrepared,
) -> Result<RunExit, CliError> {
    if explain_sq_route(opts, "Check", &prep.compiled, None) {
        return Ok(RunExit::Code(EXIT_OK));
    }
    let t0 = std::time::Instant::now();
    let refs: Vec<&str> = prep.search_paths.iter().map(String::as_str).collect();
    let loader = SqModuleLoader;
    let (mut total_errors, mut total_warnings, mut docs_seen) = (0usize, 0usize, 0u64);
    let mut stderr = io::BufWriter::with_capacity(64 * 1024, io::stderr());

    let mut check_one = |bytes: &[u8],
                         fmt: FormatId,
                         fname: &str,
                         line_off: usize,
                         retry_multi: bool|
     -> Result<Result<Option<RunExit>, ()>, CliError> {
        let doc_opts = make_sq_run_opts(opts, fname, &refs, &loader, &prep.clock);
        let chk = match prep
            .engine
            .check_compiled_sq_doc(&prep.compiled, bytes, fmt, &doc_opts)
        {
            Ok(c) => c,
            Err(QueryError::SqRuntime(ref m))
                if retry_multi && m.starts_with("document parse error:") =>
            {
                return Ok(Err(()));
            }
            Err(e) => return map_sq_err(e, script).map(|x| Ok(Some(x))),
        };
        docs_seen += 1;
        for f in &chk.findings {
            let sev = if f.severity == stury::ops::query::SqSeverity::Error {
                "error"
            } else {
                "warning"
            };
            let _ = match &f.loc {
                Some(loc) => {
                    let file = loc.file.as_deref().unwrap_or(fname);
                    match (loc.line, loc.column) {
                        (Some(l), Some(c)) => {
                            writeln!(
                                stderr,
                                "{file}:{}:{c}: {sev}: {}",
                                l.saturating_add(line_off),
                                f.message
                            )
                        }
                        _ => writeln!(stderr, "{file}:offset {}: {sev}: {}", loc.offset, f.message),
                    }
                }
                None => writeln!(stderr, "{fname}: {sev}: {}", f.message),
            };
        }
        total_errors += chk.error_count;
        total_warnings += chk.warning_count;
        Ok(Ok(None))
    };

    for fpath in input_files(opts) {
        let src = open_input(fpath)?;
        let fname = src.name().to_owned();
        let fmt = detect_source_format(&src, opts.from, fpath);
        let exit = match fmt {
            FormatId::Ndjson => {
                let mut r = into_byte_read(src);
                for_each_input_line(&mut *r, &fname, true, opts.max_memory, |ln, b| {
                    check_one(
                        b,
                        FormatId::Json,
                        &fname,
                        (ln as usize).saturating_sub(1),
                        false,
                    )
                    .map(|r| r.unwrap_or(None))
                })?
            }
            FormatId::Rfc7464 => {
                let bytes = src.read_all_bounded(opts.max_memory)?;
                for_each_rfc7464_segment(&bytes, |_, off, seg| {
                    check_one(
                        seg,
                        FormatId::Json,
                        &fname,
                        line_col(&bytes, off).0.saturating_sub(1),
                        false,
                    )
                    .map(|r| r.unwrap_or(None))
                })?
            }
            other if other == FormatId::Json || other.caps().flags.contains(CapFlags::HAS_CST) => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                if raw.iter().all(u8::is_ascii_whitespace) {
                    let _ = stderr.flush();
                    return Err(CliError::runtime(format!("stury: {fname}: empty input")));
                }
                if other == FormatId::Json {
                    match if opts.max_depth.is_none() {
                        check_one(&raw, FormatId::Json, &fname, 0, true)?
                    } else {
                        Err(())
                    } {
                        Ok(exit) => exit,
                        Err(()) => {
                            for_each_json_doc(&raw, &fname, opts.max_depth, false, |s, t, ln| {
                                let adv = (t.root_close() as usize).max(1).min(s.len());
                                check_one(
                                    &s[..adv],
                                    FormatId::Json,
                                    &fname,
                                    (ln as usize).saturating_sub(1),
                                    false,
                                )
                                .map(|r| r.unwrap_or(None))
                            })?
                        }
                    }
                } else {
                    check_one(&raw, other, &fname, 0, false)?.unwrap_or(None)
                }
            }
            other => {
                let _ = stderr.flush();
                return Err(CliError::usage(format!(
                    "stury: check --sq does not support format '{}' (supported: json, jsonc, json5, ndjson, json-seq, yaml, xml)",
                    other.name()
                )));
            }
        };
        if let Some(exit) = exit {
            let _ = stderr.flush();
            return Ok(exit);
        }
    }
    let _ = stderr.flush();
    drop(stderr);
    emit_analyze(
        opts,
        "sq",
        &format!(
            "route=jq-vm program_mode=Check inputs={docs_seen} errors={total_errors} warnings={total_warnings}"
        ),
        t0,
    );
    Ok(RunExit::Code(if total_errors > 0 {
        EXIT_FALSE_OR_DIRTY
    } else {
        EXIT_OK
    }))
}

#[cfg(not(all(feature = "lang-sq", feature = "cst")))]
fn run_sq_check(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: check --sq requires the 'lang-sq' and 'cst' features",
    ))
}

#[cfg(all(feature = "lang-sq", feature = "cst"))]
fn run_sq_edit(opts: &CliOptions, script: &str, file_label: &str) -> Result<RunExit, CliError> {
    let eff = script
        .trim_start()
        .strip_prefix("input")
        .filter(|a| a.starts_with(char::is_whitespace))
        .map(str::trim_start)
        .filter(|r| {
            r.strip_prefix("update")
                .is_some_and(|u| u.trim_start().starts_with('{'))
        })
        .unwrap_or(script);
    match SqPrepared::compile(
        opts,
        eff,
        file_label,
        stury::lang::sq::SqWrapMode::Edit,
        false,
    )? {
        Ok(prep) => run_sq_edit_body(opts, eff, &prep),
        Err(exit) => Ok(exit),
    }
}

#[cfg(all(feature = "lang-sq", feature = "cst"))]
fn run_sq_edit_body(
    opts: &CliOptions,
    script: &str,
    prep: &SqPrepared,
) -> Result<RunExit, CliError> {
    if explain_sq_route(opts, "Update", &prep.compiled, None) {
        return Ok(RunExit::Code(EXIT_OK));
    }
    let t0 = std::time::Instant::now();
    let refs: Vec<&str> = prep.search_paths.iter().map(String::as_str).collect();
    let loader = SqModuleLoader;
    let (exit, docs_seen, any_dirty) = run_cst_edit_loop(opts, |fname, raw, fmt, edit_opts| {
        let doc_opts = make_sq_run_opts(opts, fname, &refs, &loader, &prep.clock);
        match prep
            .engine
            .update_compiled_doc_sq(&prep.compiled, raw, fmt, edit_opts, &doc_opts)
        {
            Ok(c) => Ok(Ok(c)),
            Err(e) => map_sq_err(e, script).map(Err),
        }
    })?;
    emit_analyze(
        opts,
        "sq",
        &format!("route=jq-vm program_mode=Update inputs={docs_seen} dirty={any_dirty}"),
        t0,
    );
    Ok(exit)
}

#[cfg(all(feature = "cst", not(feature = "lang-sq")))]
fn run_sq_edit(_opts: &CliOptions, _script: &str, _file_label: &str) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: edit --sq requires the 'lang-sq' and 'cst' features",
    ))
}

#[cfg(all(feature = "cst", feature = "fmt-json"))]
fn is_sq_edit_script(opts: &CliOptions, script: &str) -> bool {
    if opts.explicit_lang {
        return opts.lang == QueryLang::Sq;
    }
    if opts.filter_file.as_deref().is_some_and(|p| {
        Path::new(p)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("sq"))
    }) {
        return true;
    }
    let t = script.trim_start();
    !(t.is_empty()
        || t.starts_with('.')
        || t.starts_with('[')
        || t.starts_with("del(")
        || t.starts_with("rename("))
}

// ============================================================================
// Navigation Languages (`--jsonpath`, `--xpath`, `--css`)
// ============================================================================

#[cfg(all(feature = "engine-nav", feature = "lang-nav"))]
fn run_nav(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::engine::nav::{NavOptions, eval_plan};

    let (query, _) = resolve_filter(opts)?;
    let max_depth = opts
        .max_depth
        .unwrap_or(stury::lang::DEFAULT_MAX_QUERY_DEPTH);
    let plan = match opts.lang {
        QueryLang::JsonPath => stury::lang::jsonpath::compile(&query),
        QueryLang::XPath => stury::lang::xpath::compile_with_options(
            &query,
            &stury::lang::xpath::XPathOptions {
                namespaces: opts.xpath_ns.clone(),
                max_depth,
            },
        ),
        QueryLang::Css => stury::lang::css::compile_with_options(
            &query,
            &stury::lang::css::CssOptions {
                namespaces: opts.xpath_ns.clone(),
                max_depth,
                ..stury::lang::css::CssOptions::default()
            },
        ),
        _ => unreachable!(),
    }
    .map_err(|e| {
        CliError::compile(
            format!("stury: {} error: {e}", opts.lang.name()),
            Some(&query),
            Some(e.offset),
        )
    })?;

    if opts.explain || opts.explain_analyze {
        let mut stderr = io::stderr().lock();
        let _ = writeln!(
            stderr,
            "== {} NavPlan ==\ndialect={:?} order={:?} ops={} suffix={:?}",
            opts.lang.name(),
            plan.dialect,
            plan.order,
            plan.ops.len(),
            plan.display_suffix
        );
        for (i, op) in plan.ops.iter().enumerate() {
            let _ = writeln!(stderr, "  [{i}] {op:?}");
        }
        if opts.explain && !opts.explain_analyze {
            return Ok(RunExit::Code(EXIT_OK));
        }
    }

    let (out_fmt, wopts) = build_write_options(opts);
    let mut out = OutWriter::new(opts.unbuffered);
    let nav_opts = NavOptions {
        max_steps: opts
            .max_steps
            .and_then(|s| usize::try_from(s).ok())
            .unwrap_or(stury::engine::nav::DEFAULT_MAX_NAV_STEPS),
        ..NavOptions::default()
    };

    let t0 = std::time::Instant::now();
    let (mut docs_parsed, mut total_emitted, mut last_truthy) = (0u64, 0u64, None);
    for fpath in input_files(opts) {
        let src = open_input(fpath)?;
        let fname = src.name().to_owned();
        let raw = src.read_all_bounded(opts.max_memory)?;
        let fmt = detect_format(opts.from, fpath, &raw[..raw.len().min(8192)]);

        let res = with_parsed_doc_tape(&raw, fmt, &fname, Some(opts.lang.name()), |tape| {
            docs_parsed += 1;
            let nav_res = eval_plan(tape, &plan, &nav_opts)
                .map_err(|e| CliError::runtime(format!("stury: {e}")))?;
            Ok(super::render::write_nav_result(
                &nav_res, tape, out_fmt, &wopts, &mut out,
            ))
        })?;
        match res {
            Ok((em, tr)) => {
                total_emitted += em;
                if tr.is_some() {
                    last_truthy = tr;
                }
            }
            Err(e) => return map_write_err(e),
        }
    }

    emit_analyze(
        opts,
        opts.lang.name(),
        &format!("docs={docs_parsed} matched={total_emitted}"),
        t0,
    );
    finish_output(&mut out, opts.exit_status, total_emitted, last_truthy)
}

#[cfg(not(all(feature = "engine-nav", feature = "lang-nav")))]
fn run_nav(opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(format!(
        "stury: --{} requires 'engine-nav' and 'lang-nav' features",
        opts.lang.name()
    )))
}

// ============================================================================
// PEG Grammar Execution (`--peg`)
// ============================================================================

#[cfg(all(feature = "engine-peg", feature = "lang-peg", feature = "fmt-json"))]
fn run_peg(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::engine::auto::{PegEngine, PegError, PegLimits, PegScratch};
    use stury::formats::json::write::JsonWriter;

    let (grammar, _) = resolve_filter(opts)?;
    let prog = stury::lang::peg::compile(&grammar).map_err(|e| {
        CliError::compile(
            format!("stury: peg compile error: {e}"),
            Some(&grammar),
            Some(e.offset),
        )
    })?;
    if opts.explain || opts.explain_analyze {
        let mut stderr = io::stderr().lock();
        let entry_name = prog
            .rules
            .get(prog.entry_rule as usize)
            .map_or("<none>", |r| r.name.as_str());
        let rule_names: Vec<&str> = prog.rules.iter().map(|r| r.name.as_str()).collect();
        let captures: Vec<String> = prog
            .fields
            .iter()
            .map(|f| format!("{}:{:?}", f.name, f.ty))
            .collect();
        let _ = writeln!(
            stderr,
            "== peg Program ==\nentry={entry_name} rules={} insts={} auto_cuts={} memo_slots={}\nrule_list=[{}]\ncaptures=[{}]",
            prog.rules.len(),
            prog.insts.len(),
            prog.auto_cuts,
            prog.memo_count,
            rule_names.join(", "),
            captures.join(", ")
        );
        if opts.explain && !opts.explain_analyze {
            return Ok(RunExit::Code(EXIT_OK));
        }
    }
    let peg = PegEngine::new(prog)
        .map_err(|e| CliError::compile(format!("stury: peg error: {e}"), Some(&grammar), None))?;
    let mut limits = PegLimits::default();
    if let Some(s) = opts.max_steps {
        limits.max_steps = s;
    }
    if let Some(d) = opts.max_depth {
        limits.max_depth = d;
    }

    let (out_fmt, wopts) = build_write_options(opts);
    let mut out = OutWriter::new(opts.unbuffered);
    let mut writer =
        JsonWriter::new(out_fmt, wopts).map_err(|e| CliError::usage(format!("stury: {e}")))?;
    let mut scratch = PegScratch::new();

    let t0 = std::time::Instant::now();
    let (mut lines_seen, mut emitted) = (0u64, 0u64);
    for fpath in input_files(opts) {
        let raw = open_input(fpath)?.read_all_bounded(opts.max_memory)?;
        lines_seen += raw.iter().filter(|&&b| b == b'\n').count() as u64
            + u64::from(!raw.is_empty() && !raw.ends_with(b"\n"));
        match peg.parse_to_tape(&raw, true, &limits, &mut scratch) {
            Ok(tr) if !tr.tape.nodes().is_empty() => {
                if let Err(e) = writer.write_tree(&tr.tape, None, &mut out) {
                    return map_write_err(e);
                }
                let _ = out.maybe_flush();
                emitted += 1;
            }
            Ok(_) => {
                if let Ok(m) = peg.parse(&raw, true, &limits, &mut scratch) {
                    let matched = String::from_utf8_lossy(&raw[..m.end_pos]).into_owned();
                    if let Err(e) = writer.write_scalar(&ScalarValue::Utf8(matched), &mut out) {
                        return map_write_err(e);
                    }
                    let _ = out.maybe_flush();
                    emitted += 1;
                }
            }
            Err(PegError::NoMatch(diag)) => {
                return Err(CliError::parse_with_snippet(
                    format!("stury: peg parse error: {diag}"),
                    &raw,
                    diag.offset,
                ));
            }
            Err(e) => return Err(CliError::runtime(format!("stury: peg error: {e}"))),
        }
    }

    emit_analyze(
        opts,
        "peg",
        &format!("lines={lines_seen} matches={emitted}"),
        t0,
    );
    finish_output(
        &mut out,
        opts.exit_status,
        emitted,
        (emitted > 0).then_some(true),
    )
}

#[cfg(not(all(feature = "engine-peg", feature = "lang-peg", feature = "fmt-json")))]
fn run_peg(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: --peg requires 'engine-peg', 'lang-peg', and 'fmt-json' features",
    ))
}

// ============================================================================
// `validate` / `check` Subcommand
// ============================================================================

#[cfg(feature = "fmt-json")]
fn validate_json_framed(
    raw: &[u8],
    fname: &str,
    framing: stury::formats::json::Framing,
    max_depth: Option<usize>,
    exec: &dyn Executor,
) -> Result<(), CliError> {
    let sopts = stury::formats::json::StreamOptions {
        parse: stury::formats::json::ParseOptions {
            max_depth: max_depth.unwrap_or(10_000),
            ..Default::default()
        },
        ..Default::default()
    };
    stury::formats::json::validate_stream(raw, framing, sopts, exec, &NeverCancel)
        .map(|_| ())
        .map_err(|e| json_parse_err(fname, raw, e.offset as usize, e.kind, false))
}

fn drain_validate_morsels<M, S, E>(
    schema: &[stury::model::columnar::LogicalType],
    num_morsels: usize,
    exec: &dyn Executor,
    fname: &str,
    make_state: impl Fn() -> S + Sync,
    claim: impl Fn() -> Option<M> + Sync,
    next: impl Fn(&mut M, &mut S, &mut stury::model::columnar::OwnedBatch) -> Result<bool, E> + Sync,
) -> Result<(), CliError>
where
    E: std::fmt::Display + Send,
{
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    if num_morsels == 0 {
        return Ok(());
    }
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    let workers = num_morsels.min(exec.parallelism().max(1));
    exec.run_parallel(workers, &|_, _| {
        let mut st = make_state();
        let mut batch = stury::model::columnar::OwnedBatch::new_with_schema(
            schema,
            stury::model::columnar::BATCH_SIZE,
        );
        while !failed.load(Ordering::Acquire) {
            let Some(mut m) = claim() else { break };
            loop {
                if failed.load(Ordering::Acquire) {
                    return;
                }
                match next(&mut m, &mut st, &mut batch) {
                    Ok(true) => batch.clear_for_reuse(),
                    Ok(false) => break,
                    Err(e) => {
                        failed.store(true, Ordering::Release);
                        let mut slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
                        if slot.is_none() {
                            *slot = Some(e);
                        }
                        return;
                    }
                }
            }
        }
    });
    if let Some(e) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(CliError::runtime(format!("stury: {fname}: {e}")));
    }
    Ok(())
}

pub(crate) fn run_validate(opts: &CliOptions) -> Result<RunExit, CliError> {
    if (opts.filter_file.is_some() || opts.explicit_lang) && opts.lang == QueryLang::Sq {
        return run_sq_check(opts);
    }
    if opts.explicit_lang {
        return Err(CliError::usage(format!(
            "stury: check does not support --{} (use --sq for declarative checks)",
            opts.lang.name()
        )));
    }
    let lazy_exec = LazyExecutor::new(opts.threads);

    for fpath in input_files(opts) {
        let src = open_input(fpath)?;
        let fname = src.name().to_owned();
        let len_hint = src.byte_len();
        let fmt = detect_source_format(&src, opts.from, fpath);
        let exec = lazy_exec.select(len_hint);

        match fmt {
            FormatId::Json => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                let popts = stury::formats::json::ParseOptions {
                    max_depth: opts.max_depth.unwrap_or(10_000),
                    ..Default::default()
                };
                stury::formats::json::validate_parallel(&raw, popts, exec, &NeverCancel)
                    .map_err(|e| json_parse_err(&fname, &raw, e.offset as usize, e.kind, false))?;
            }
            FormatId::Ndjson => match src {
                InputSource::Random { .. } => {
                    let raw = src.read_all_bounded(opts.max_memory)?;
                    validate_json_framed(
                        &raw,
                        &fname,
                        stury::formats::json::Framing::Ndjson,
                        opts.max_depth,
                        exec,
                    )?;
                }
                InputSource::Stream { mut reader, .. } => {
                    let popts = json_parse_opts(opts.max_depth, false);
                    for_each_input_line(&mut *reader, &fname, true, opts.max_memory, |ln, b| {
                        stury::formats::json::validate_with_options(b, popts)
                            .map_err(|e| json_line_parse_err(&fname, ln, b, e.offset, e.kind))?;
                        Ok(None)
                    })?;
                }
            },
            FormatId::Rfc7464 => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                validate_json_framed(
                    &raw,
                    &fname,
                    stury::formats::json::Framing::Rfc7464,
                    opts.max_depth,
                    exec,
                )?;
            }
            #[cfg(feature = "cst")]
            FormatId::Jsonc | FormatId::Json5 | FormatId::Yaml | FormatId::Xml | FormatId::Html => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                with_parsed_doc_tape(&raw, fmt, &fname, None, |_| Ok(()))?;
            }
            FormatId::Csv | FormatId::Tsv => {
                let reader = into_read_at(src, opts.max_memory)?;
                let csv_opts = make_csv_opts(opts, fmt);
                let rt = |e: stury::formats::csv::CsvError| {
                    CliError::runtime(format!("stury: {fname}: {e}"))
                };
                let schema = stury::formats::csv::sniff_csv_read_at(reader.as_ref(), &csv_opts)
                    .map_err(rt)?;
                let mut source = stury::formats::csv::CsvReadAtSource::new(
                    reader,
                    schema,
                    csv_opts,
                    None,
                    Vec::new(),
                    exec,
                    &NeverCancel,
                )
                .map_err(rt)?;
                if let Some(limit) = opts.max_memory {
                    source =
                        source.with_budget(Arc::new(stury::engine::BudgetPool::new(limit, None)));
                }
                drain_validate_morsels(
                    source.projected_types(),
                    source.num_morsels(),
                    exec,
                    &fname,
                    || source.new_worker_state(),
                    || source.claim_morsel(),
                    |m, st, b| source.next_batch(m, st, b, &NeverCancel),
                )?;
            }
            #[cfg(feature = "fmt-parquet")]
            FormatId::Parquet => {
                let reader = into_read_at(src, opts.max_memory)?;
                let budget = opts.max_memory.map(|limit| {
                    Arc::new(stury::engine::BudgetPool::new(limit, None))
                        as Arc<dyn stury::model::columnar::BudgetAccount>
                });
                let source = stury::formats::parquet::ParquetSource::with_options(
                    reader,
                    stury::formats::parquet::ParquetReadOptions {
                        budget,
                        target_parallelism: exec.parallelism(),
                        ..Default::default()
                    },
                )
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
                let schema = source.logical_schema();
                drain_validate_morsels(
                    &schema,
                    source.num_morsels(),
                    exec,
                    &fname,
                    || source.new_worker_state(),
                    || source.claim_morsel(),
                    |m, st, b| source.next_batch(m, st, b),
                )?;
            }
            other => {
                return Err(CliError::usage(format!(
                    "stury: validate does not support format '{}'",
                    other.name()
                )));
            }
        }
    }
    Ok(RunExit::Code(EXIT_OK))
}

// ============================================================================
// Lossless CST `edit` Subcommand
// ============================================================================

#[cfg(feature = "cst")]
enum ParsedEditOp {
    Set {
        path: Vec<OwnedStep>,
        value: stury::ops::edit::ValueSpec,
    },
    Delete {
        path: Vec<OwnedStep>,
    },
    Rename {
        path: Vec<OwnedStep>,
        new_key: String,
    },
}

#[cfg(feature = "cst")]
enum OwnedStep {
    Key(String),
    Index(usize),
    KeyOrIndex(String, usize),
}

#[cfg(feature = "cst")]
fn resolve_edit_steps<'a>(
    session: &mut stury::ops::edit::EditSession,
    path: &'a [OwnedStep],
) -> Vec<stury::ops::edit::EditStep<'a>> {
    use stury::model::cst::SyntaxKind;
    use stury::ops::edit::{EditStep, EditTarget};

    let mut resolved: Vec<EditStep<'a>> = Vec::with_capacity(path.len());
    for step in path {
        match step {
            OwnedStep::Key(k) => resolved.push(EditStep::Key(k.as_str())),
            OwnedStep::Index(i) => resolved.push(EditStep::Index(*i)),
            OwnedStep::KeyOrIndex(k, i) => {
                let is_seq = session
                    .resolve(EditTarget::Path(&resolved))
                    .ok()
                    .and_then(|cid| cid.as_node())
                    .and_then(|nid| session.tree().node(nid))
                    .is_some_and(|node| {
                        matches!(
                            SyntaxKind(node.kind),
                            SyntaxKind::ARRAY | SyntaxKind::SEQUENCE
                        )
                    });
                resolved.push(if is_seq {
                    EditStep::Index(*i)
                } else {
                    EditStep::Key(k.as_str())
                });
            }
        }
    }
    resolved
}

#[cfg(feature = "cst")]
fn find_delim_positions(s: &str, delim: u8, once: bool) -> Vec<usize> {
    let (mut out, mut in_str, mut esc, mut depth) = (Vec::new(), false, false, 0usize);
    for (i, &b) in s.as_bytes().iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                c if c == delim && depth == 0 => {
                    out.push(i);
                    if once {
                        break;
                    }
                }
                b'"' => in_str = true,
                b'[' | b'(' | b'{' => depth += 1,
                b']' | b')' | b'}' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    out
}

#[cfg(feature = "cst")]
fn split_outside_delims(s: &str, delim: u8) -> Vec<&str> {
    let mut start = 0;
    let mut parts: Vec<&str> = find_delim_positions(s, delim, false)
        .into_iter()
        .map(|i| {
            let p = &s[start..i];
            start = i + 1;
            p
        })
        .collect();
    parts.push(&s[start..]);
    parts
}

#[cfg(feature = "cst")]
fn split_once_outside_delims(s: &str, delim: u8) -> Option<(&str, &str)> {
    find_delim_positions(s, delim, true)
        .first()
        .map(|&i| (&s[..i], &s[i + 1..]))
}

#[cfg(feature = "cst")]
fn decode_json_str(raw: &str, ctx: &str, src: &str, off: usize) -> Result<String, CliError> {
    match stury::formats::json::build(raw.as_bytes()).map(|t| t.to_scalar(0)) {
        Ok(ScalarValue::Utf8(k)) => Ok(k),
        _ => Err(CliError::compile(
            format!("stury: invalid string key {raw} in {ctx}"),
            Some(src),
            Some(off),
        )),
    }
}

#[cfg(feature = "cst")]
fn parse_edit_path(raw: &str) -> Result<Vec<OwnedStep>, CliError> {
    let s = raw.trim();
    if s == "." {
        return Ok(Vec::new());
    }
    let rest = s.strip_prefix('.').ok_or_else(|| {
        CliError::compile(
            format!("stury: edit path must start with '.', got '{s}'"),
            Some(raw),
            Some(0),
        )
    })?;
    let (bytes, mut steps, mut i) = (rest.as_bytes(), Vec::new(), 0usize);
    while i < bytes.len() {
        if bytes[i] == b'.' {
            i += 1;
        } else if bytes[i] == b'[' {
            let start = i + 1;
            let rel = find_delim_positions(&rest[start..], b']', true)
                .first()
                .copied()
                .ok_or_else(|| {
                    CliError::compile(
                        "stury: unterminated '[' in edit path",
                        Some(raw),
                        Some(start),
                    )
                })?;
            let inner = rest[start..start + rel].trim();
            i = start + rel + 1;
            if inner.starts_with('"') && inner.ends_with('"') && inner.len() >= 2 {
                steps.push(OwnedStep::Key(decode_json_str(
                    inner,
                    "edit path",
                    raw,
                    start,
                )?));
            } else {
                let idx = inner.parse().map_err(|_| {
                    CliError::compile(
                        format!("stury: invalid index '{inner}' in edit path"),
                        Some(raw),
                        Some(start),
                    )
                })?;
                steps.push(OwnedStep::Index(idx));
            }
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b'.' && bytes[i] != b'[' {
                i += 1;
            }
            let key = rest[start..i].trim();
            if key.is_empty() {
                return Err(CliError::compile(
                    "stury: empty key segment in edit path",
                    Some(raw),
                    Some(start),
                ));
            }
            steps.push(OwnedStep::Key(String::from(key)));
        }
    }
    Ok(steps)
}

#[cfg(feature = "cst")]
fn scalar_to_value_spec(sc: &ScalarValue) -> stury::ops::edit::ValueSpec {
    use stury::ops::edit::ValueSpec;
    match sc {
        ScalarValue::Null | ScalarValue::Absent => ValueSpec::Null,
        ScalarValue::Bool(b) => ValueSpec::Bool(*b),
        ScalarValue::Int32(v) => ValueSpec::Int(i64::from(*v)),
        ScalarValue::Int64(v) => ValueSpec::Int(*v),
        ScalarValue::UInt64(v) => {
            i64::try_from(*v).map_or_else(|_| ValueSpec::Float(*v as f64), ValueSpec::Int)
        }
        ScalarValue::Float64(f) => ValueSpec::Float(*f),
        ScalarValue::Utf8(s) => ValueSpec::String(s.clone()),
        ScalarValue::List(v) => ValueSpec::Array(v.iter().map(scalar_to_value_spec).collect()),
        ScalarValue::Struct(fs) => ValueSpec::Object(
            fs.iter()
                .map(|(k, v)| (String::from(k.as_ref()), scalar_to_value_spec(v)))
                .collect(),
        ),
        other => ValueSpec::String(format!("{other:?}")),
    }
}

#[cfg(feature = "cst")]
fn parse_edit_script(script: &str) -> Result<Vec<ParsedEditOp>, CliError> {
    let trimmed = script.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(Vec::new());
    }
    let cerr = |msg: String| CliError::compile(msg, Some(script), Some(0));
    if trimmed.starts_with('[')
        && let Ok(tape) = stury::formats::json::build(trimmed.as_bytes())
        && let ScalarValue::List(items) = tape.to_scalar(0)
    {
        return items
            .into_iter()
            .map(|item| {
                let ScalarValue::Struct(fields) = item else {
                    return Err(cerr(String::from(
                        "stury: JSON patch entry must be an object",
                    )));
                };
                let get = |k: &str| fields.iter().find(|(n, _)| n.as_ref() == k).map(|(_, v)| v);
                let get_str = |k: &str| match get(k) {
                    Some(ScalarValue::Utf8(s)) => Ok(s.as_str()),
                    _ => Err(cerr(format!("stury: JSON patch entry missing '{k}'"))),
                };
                let (op_name, ptr) = (get_str("op")?, get_str("path")?);
                let path = ptr
                    .strip_prefix('/')
                    .unwrap_or(ptr)
                    .split('/')
                    .filter(|s| !s.is_empty())
                    .map(|seg| {
                        let u = seg.replace("~1", "/").replace("~0", "~");
                        let canon = u == "0"
                            || (!u.starts_with('0') && u.bytes().all(|b| b.is_ascii_digit()));
                        if canon && let Ok(idx) = u.parse::<usize>() {
                            OwnedStep::KeyOrIndex(u, idx)
                        } else {
                            OwnedStep::Key(u)
                        }
                    })
                    .collect();
                match op_name {
                    "replace" | "add" => {
                        let val = get("value").ok_or_else(|| {
                            cerr(String::from(
                                "stury: JSON patch 'replace'/'add' missing 'value'",
                            ))
                        })?;
                        Ok(ParsedEditOp::Set {
                            path,
                            value: scalar_to_value_spec(val),
                        })
                    }
                    "remove" => Ok(ParsedEditOp::Delete { path }),
                    other => Err(cerr(format!("stury: unsupported JSON patch op '{other}'"))),
                }
            })
            .collect();
    }
    let mut ops = Vec::new();
    for stmt in split_outside_delims(trimmed, b'|')
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != ".")
    {
        if let Some(inner) = stmt.strip_prefix("del(").and_then(|s| s.strip_suffix(')')) {
            ops.push(ParsedEditOp::Delete {
                path: parse_edit_path(inner)?,
            });
        } else if let Some(inner) = stmt
            .strip_prefix("rename(")
            .and_then(|s| s.strip_suffix(')'))
            && let Some((lhs, rhs)) = split_once_outside_delims(inner, b';')
        {
            let rhs = rhs.trim();
            let new_key = if rhs.starts_with('"') {
                decode_json_str(rhs, "rename()", script, 0)?
            } else {
                rhs.to_owned()
            };
            ops.push(ParsedEditOp::Rename {
                path: parse_edit_path(lhs)?,
                new_key,
            });
        } else if let Some((lhs, rhs)) = split_once_outside_delims(stmt, b'=') {
            let path = parse_edit_path(lhs.trim().trim_end_matches('|').trim())?;
            let tape = stury::formats::json::build(rhs.trim().as_bytes()).map_err(|e| {
                CliError::compile(
                    format!("stury: edit value is not valid JSON: {e}"),
                    Some(script),
                    None,
                )
            })?;
            ops.push(ParsedEditOp::Set {
                path,
                value: scalar_to_value_spec(&tape.to_scalar(0)),
            });
        } else {
            return Err(cerr(format!(
                "stury: unsupported edit expression '{stmt}' (expected '.path = value', 'del(.path)', or JSON Patch)"
            )));
        }
    }
    Ok(ops)
}

#[cfg(feature = "cst")]
fn run_cst_edit_loop(
    opts: &CliOptions,
    mut edit_one: impl FnMut(
        &str,
        &[u8],
        FormatId,
        stury::ops::edit::EditOptions,
    ) -> Result<Result<stury::ops::edit::CommitResult, RunExit>, CliError>,
) -> Result<(RunExit, u64, bool), CliError> {
    if opts.in_place && (opts.files.is_empty() || opts.files.iter().any(|f| f == "-")) {
        return Err(CliError::usage(
            "stury: --in-place requires regular file path(s) and cannot be used with stdin ('-')",
        ));
    }
    let target_format = match opts.to {
        Some(OutputFormat::Format(f)) => Some(f),
        Some(OutputFormat::Raw) => {
            return Err(CliError::usage("stury: edit does not support '--to raw'"));
        }
        None => None,
    };
    let edit_opts = stury::ops::edit::EditOptions {
        target_format,
        verify: true,
        ..stury::ops::edit::EditOptions::default()
    };
    let (mut any_dirty, mut docs_seen, mut out) = (false, 0u64, OutWriter::new(opts.unbuffered));
    for fpath in input_files(opts) {
        let src = open_input(fpath)?;
        let fname = src.name().to_owned();
        let raw = src.read_all_bounded(opts.max_memory)?;
        let fmt = detect_format(opts.from, fpath, &raw[..raw.len().min(8192)]);
        if !fmt.caps().flags.contains(CapFlags::HAS_CST) {
            return Err(CliError::runtime(format!(
                "stury: {fname}: lossless edit is not supported for format '{}' (supported: json, jsonc, json5, yaml, xml)",
                fmt.name()
            )));
        }
        docs_seen += 1;
        let commit = match edit_one(&fname, &raw, fmt, edit_opts)? {
            Ok(c) => c,
            Err(exit) => return Ok((exit, docs_seen, any_dirty)),
        };
        let final_bytes = commit.render_original_encoding();
        let dirty = final_bytes != raw;
        if opts.check {
            any_dirty |= dirty;
        } else if opts.in_place {
            if dirty {
                write_in_place_atomic(fpath.unwrap(), &final_bytes)?;
            }
        } else if let Err(e) = out.write_all(&final_bytes).and_then(|()| out.flush_final()) {
            return Ok((map_write_err(WriteError::Io(e))?, docs_seen, any_dirty));
        }
    }
    Ok((
        RunExit::Code(if opts.check && any_dirty {
            EXIT_FALSE_OR_DIRTY
        } else {
            EXIT_OK
        }),
        docs_seen,
        any_dirty,
    ))
}

#[cfg(all(feature = "cst", feature = "fmt-json"))]
pub(crate) fn run_edit(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::ops::edit::{EditSession, EditTarget};

    if opts.explicit_lang && !matches!(opts.lang, QueryLang::Sq | QueryLang::Jq) {
        return Err(CliError::usage(format!(
            "stury: edit does not support --{} (use --sq or --jq)",
            opts.lang.name()
        )));
    }
    if opts.explicit_lang
        && opts.lang == QueryLang::Sq
        && opts.filter.is_none()
        && opts.filter_file.is_none()
    {
        return Err(CliError::usage(
            "stury: edit --sq requires an update expression or -f FILE",
        ));
    }

    let (script, file_label) = resolve_filter(opts)?;
    if is_sq_edit_script(opts, &script) {
        return run_sq_edit(opts, &script, &file_label);
    }
    let ops = parse_edit_script(&script)?;

    let (exit, _, _) = run_cst_edit_loop(opts, |fname, raw, fmt, edit_opts| {
        let edit_err =
            |e: stury::ops::edit::EditError| CliError::runtime(format!("stury: {fname}: {e}"));
        if fmt == FormatId::Json {
            let step_vecs: Option<Vec<Vec<stury::ops::edit::EditStep<'_>>>> = ops
                .iter()
                .map(|op| match op {
                    ParsedEditOp::Set { path, .. } | ParsedEditOp::Rename { path, .. } => path
                        .iter()
                        .map(|s| match s {
                            OwnedStep::Key(k) => Some(stury::ops::edit::EditStep::Key(k)),
                            OwnedStep::Index(i) => Some(stury::ops::edit::EditStep::Index(*i)),
                            OwnedStep::KeyOrIndex(..) => None,
                        })
                        .collect(),
                    ParsedEditOp::Delete { .. } => None,
                })
                .collect();
            if let Some(svs) = step_vecs {
                let batch_ops: Vec<_> = ops
                    .iter()
                    .zip(&svs)
                    .map(|(op, path)| match op {
                        ParsedEditOp::Set { value, .. } => stury::ops::edit::BatchEditOp::Set {
                            path,
                            value: value.clone(),
                        },
                        ParsedEditOp::Rename { new_key, .. } => {
                            stury::ops::edit::BatchEditOp::Rename { path, new_key }
                        }
                        ParsedEditOp::Delete { .. } => unreachable!(),
                    })
                    .collect();
                if let Some(c) = EditSession::try_fast_json_commit(raw, &batch_ops, edit_opts)
                    .map_err(edit_err)?
                {
                    return Ok(Ok(c));
                }
            }
        }
        let mut session = EditSession::parse_encoded(raw, None, fmt).map_err(edit_err)?;
        for op in &ops {
            match op {
                ParsedEditOp::Set { path, value } => {
                    let steps = resolve_edit_steps(&mut session, path);
                    session.set(EditTarget::Path(&steps), value.clone())
                }
                ParsedEditOp::Delete { path } => {
                    let steps = resolve_edit_steps(&mut session, path);
                    session.delete(EditTarget::Path(&steps))
                }
                ParsedEditOp::Rename { path, new_key } => {
                    let steps = resolve_edit_steps(&mut session, path);
                    session.rename(EditTarget::Path(&steps), new_key)
                }
            }
            .map_err(edit_err)?;
        }
        session.commit(edit_opts).map(Ok).map_err(edit_err)
    })?;
    Ok(exit)
}

#[cfg(not(all(feature = "cst", feature = "fmt-json")))]
pub(crate) fn run_edit(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: edit requires the 'cst' and 'fmt-json' features",
    ))
}
