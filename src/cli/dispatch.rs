//! Thin CLI execution glue routing `query`, `validate`/`check`, and `edit` directly into
//! `stury` library engines without embedding engine, optimizer, or parser logic.

use std::collections::BTreeMap;
use std::env;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
#[cfg(any(feature = "lang-sq", all(feature = "cst", feature = "fmt-json")))]
use std::path::Path;
use std::sync::Arc;

use stury::engine::WriterBatchSink;
use stury::engine::{EngineConfig, EngineError};
use stury::formats::make_batch_writer;
use stury::host::{
    ByteRead, ByteWrite, Executor, InlineExecutor, IoError, MonotonicClock, NeverCancel, ReadAt,
};
use stury::model::TreeTape;
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags, FormatId};
use stury::model::write::{FormatWriter, WriteError};
#[cfg(feature = "lang-sq")]
use stury::ops::query::QueryPlan;
use stury::ops::query::{BatchTableSource, QueryEngine, QueryError, QueryOptions, TableSource};

use super::RunExit;
#[cfg(feature = "lang-sq")]
use super::args::SqShadowing;
use super::args::{ArgBinding, CliOptions, OutputFormat, QueryLang};
use super::diag::{CliError, EXIT_FALSE_OR_DIRTY, EXIT_NO_OUTPUT, EXIT_OK, EXIT_RUNTIME, line_col};
use super::io::{
    InputSource, LazyExecutor, detect_format, open_input, peek_read_at, read_text_file,
    resolve_library_paths, write_in_place_atomic,
};
use super::render::{OutWriter, build_write_options};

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

fn finish_output(
    out: &mut OutWriter,
    exit_status: bool,
    emitted: u64,
    last_truthy: Option<bool>,
) -> Result<RunExit, CliError> {
    if let Err(e) = out.flush_final() {
        return map_write_err(WriteError::Io(e));
    }
    Ok(RunExit::Code(if !exit_status {
        EXIT_OK
    } else {
        match last_truthy {
            None if emitted == 0 => EXIT_NO_OUTPUT,
            Some(false) => EXIT_FALSE_OR_DIRTY,
            _ => EXIT_OK,
        }
    }))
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
    let mut pos = 0usize;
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
        let line_no = line_col(body, pos).0 as i64;
        if let Some(exit) = f(slice, &tape, line_no)? {
            return Ok(Some(exit));
        }
        pos = pos.saturating_add(adv);
    }
    Ok(None)
}

#[inline]
fn col_name(schema: &stury::lang::sql::TableSchema, ci: usize) -> String {
    schema
        .columns
        .get(ci)
        .map_or_else(|| format!("col_{ci}"), |cd| cd.name.clone())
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
                    (
                        col_name(&schema, ci).into_boxed_str(),
                        c.slice_row_typed_scalar(phys),
                    )
                })
                .collect();
            out.push(ScalarValue::Struct(fields));
        }
    }
    Ok(())
}

fn with_parsed_doc_tape<R>(
    raw: &[u8],
    fmt: FormatId,
    fname: &str,
    err_ctx: Option<&str>,
    f: impl FnOnce(&TreeTape<'_>) -> Result<R, CliError>,
) -> Result<R, CliError> {
    match fmt {
        #[cfg(feature = "fmt-json")]
        FormatId::Json if err_ctx.is_some() => {
            let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(raw);
            let tape = stury::formats::json::build(body)
                .map_err(|e| json_parse_err(fname, body, e.offset as usize, e.kind, false))?;
            f(&tape)
        }
        #[cfg(all(feature = "cst", feature = "fmt-json"))]
        FormatId::Jsonc | FormatId::Json5 => {
            let sb = stury::model::cst::SourceBuf::from_utf8(raw.to_vec())
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            let dialect = stury::formats::json::cst::JsonDialect::from_format_id(fmt)
                .ok_or_else(|| CliError::runtime("unsupported json dialect"))?;
            let tree = stury::formats::json::cst::parse_json_cst(sb, dialect)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e:?}")))?;
            let (tape, _, _) = stury::formats::json::cst::project_json_tape(&tree)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e:?}")))?;
            f(&tape)
        }
        #[cfg(feature = "fmt-yaml")]
        FormatId::Yaml => {
            let sb = stury::model::cst::SourceBuf::from_utf8(raw.to_vec())
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            let tree = stury::formats::yaml::cst::parse_yaml_cst(sb)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e:?}")))?;
            let (tape, _, _) = stury::formats::yaml::cst::project_yaml_tape(&tree)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e:?}")))?;
            f(&tape)
        }
        #[cfg(feature = "fmt-xml")]
        FormatId::Xml | FormatId::Html => {
            let (tape, _) = stury::formats::xml::parse_xml_to_tape(raw).map_err(|e| {
                CliError::runtime(format!("stury: {fname}: XML parse error: {e:?}"))
            })?;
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

    #[cfg(feature = "lang-jq")]
    let (jq_prog, bound_vars, search_paths_owned, env_map) = {
        use stury::lang::jq::{JqCompileOptions, compile_jq_with_options};
        let (vars, var_names) = build_jq_bindings(opts)?;
        let search_paths = resolve_library_paths(&opts.lib_paths);
        let needs_vm = filter != ".";
        let prog =
            if needs_vm {
                let search_refs: Vec<&str> = search_paths.iter().map(String::as_str).collect();
                let var_refs: Vec<&str> = var_names.iter().map(String::as_str).collect();
                let loader = super::io::FsModuleLoader;
                let copts = JqCompileOptions {
                    file_name: &file_label,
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
                    enable_hybrid_split: false,
                };
                Some(compile_jq_with_options(&filter, &copts).map_err(|e| {
                    CliError::compile(format!("{e}"), Some(&filter), Some(e.offset))
                })?)
            } else {
                None
            };
        let env_map: BTreeMap<String, String> = if prog
            .as_ref()
            .is_some_and(|p| p.program.globals.iter().any(|g| g == "ENV"))
        {
            env::vars().collect()
        } else {
            BTreeMap::new()
        };
        (prog, vars, search_paths, env_map)
    };
    #[cfg(not(feature = "lang-jq"))]
    let _ = (&filter, &file_label);

    let (mut valid_events, mut error_events, mut emitted) = (0u64, 0u64, 0u64);
    let (mut last_truthy, mut broken_pipe, mut halted_code, mut write_err) =
        (None, false, None::<u8>, None::<CliError>);

    #[cfg(feature = "lang-jq")]
    let engine = make_query_engine(opts);
    #[cfg(feature = "lang-jq")]
    let clock = MonotonicClock::new();
    #[cfg(feature = "lang-jq")]
    let run_cfg = make_jq_run_config(opts);
    #[cfg(feature = "lang-jq")]
    let chunk_yield = if opts.unbuffered { 1 } else { 64 };
    #[cfg(feature = "lang-jq")]
    let mut handle_fmt = super::render::HandleFormatter::new(out_fmt, wopts.clone())
        .map_err(|e| CliError::usage(format!("stury: {e}")))?;
    #[cfg(feature = "lang-jq")]
    let meta_loader = super::io::FsModuleLoader;
    #[cfg(feature = "lang-jq")]
    let meta_hook_fn = |name: &str| -> Result<String, String> {
        let refs: Vec<&str> = search_paths_owned.iter().map(String::as_str).collect();
        let mo = stury::lang::jq::JqCompileOptions {
            search_paths: &refs,
            loader: Some(&meta_loader),
            ..stury::lang::jq::JqCompileOptions::default()
        };
        stury::lang::jq::inspect_module_meta(name, &mo).map_err(|e| format!("{e}"))
    };
    #[cfg(feature = "lang-jq")]
    let mut eval_stream_scalar = |sc: &ScalarValue,
                                  compiled: &stury::lang::jq::CompiledJq,
                                  out: &mut OutWriter,
                                  emitted: &mut u64,
                                  last_truthy: &mut Option<bool>,
                                  broken_pipe: &mut bool,
                                  halted_code: &mut Option<u8>,
                                  write_err: &mut Option<CliError>|
     -> bool {
        let mut store = stury::engine::vm::VmStore::new(b"");
        let h = store.from_scalar(sc);
        let vars_h = bound_vars
            .iter()
            .map(|(k, v)| (k.clone(), store.from_scalar(v)))
            .collect();
        let mut session = stury::engine::vm::JqSession::new(&compiled.program);
        let mut hooks = stury::engine::vm::JqRuntimeHooks {
            clock: Some(&clock),
            cancel: Some(&NeverCancel),
            env: env_map.clone(),
            vars: vars_h,
            modulemeta_hook: Some(&meta_hook_fn),
            ..stury::engine::vm::JqRuntimeHooks::default()
        };
        let outcome = engine.eval_jq_stream(
            &mut session,
            h,
            &mut store,
            run_cfg,
            &mut hooks,
            chunk_yield,
            |vh, st| handle_fmt.emit(vh, st, out),
        );
        if !hooks.debug_out.is_empty() {
            let mut stderr = io::stderr().lock();
            for line in &hooks.debug_out {
                let _ = writeln!(stderr, "{line}");
            }
        }
        *emitted += outcome.emitted;
        if outcome.last_truthy.is_some() {
            *last_truthy = outcome.last_truthy;
        }
        if outcome.broken_pipe {
            *broken_pipe = true;
            return false;
        }
        if outcome.halted {
            if let Some(err) = outcome.error
                && !err.message.is_empty()
            {
                let _ = writeln!(io::stderr().lock(), "{err}");
            }
            *halted_code = Some(outcome.exit_code as u8);
            return false;
        }
        if let Some(err) = outcome.error {
            *write_err = Some(CliError::with_code(err.exit_code as u8, format!("{err}")));
            return false;
        }
        true
    };

    let mut slurped_events: Vec<ScalarValue> = Vec::new();
    for fpath in input_files(opts) {
        let bytes = open_input(fpath)?.read_all_bounded(opts.max_memory)?;
        let res = stream_json_zero_dom(&bytes, cfg, |ev| {
            match &ev {
                StreamEvent::Error { .. } => error_events += 1,
                _ => valid_events += 1,
            }
            let sc = stream_event_to_scalar(&ev);
            if opts.slurp {
                slurped_events.push(sc);
                return true;
            }
            #[cfg(feature = "lang-jq")]
            if let Some(ref compiled) = jq_prog {
                return eval_stream_scalar(
                    &sc,
                    compiled,
                    &mut out,
                    &mut emitted,
                    &mut last_truthy,
                    &mut broken_pipe,
                    &mut halted_code,
                    &mut write_err,
                );
            }
            match writer.write_scalar(&sc, &mut out) {
                Ok(_) => {
                    let _ = out.maybe_flush();
                    emitted += 1;
                    last_truthy = Some(true);
                    true
                }
                Err(WriteError::Io(IoError::BrokenPipe)) => {
                    broken_pipe = true;
                    false
                }
                Err(e) => {
                    write_err = Some(CliError::runtime(format!("stury: {e}")));
                    false
                }
            }
        });
        if broken_pipe {
            return Ok(RunExit::BrokenPipe);
        }
        if let Some(code) = halted_code {
            let _ = out.flush_final();
            return Ok(RunExit::Code(code));
        }
        if let Some(err) = write_err {
            let _ = out.flush_final();
            return Err(err);
        }
        if let Err(msg) = res {
            return Err(CliError::runtime(format!("stury: parse error: {msg}")));
        }
    }

    if opts.slurp {
        let sc = ScalarValue::List(slurped_events);
        #[cfg(feature = "lang-jq")]
        if let Some(ref compiled) = jq_prog {
            eval_stream_scalar(
                &sc,
                compiled,
                &mut out,
                &mut emitted,
                &mut last_truthy,
                &mut broken_pipe,
                &mut halted_code,
                &mut write_err,
            );
            if broken_pipe {
                return Ok(RunExit::BrokenPipe);
            }
            if let Some(code) = halted_code {
                let _ = out.flush_final();
                return Ok(RunExit::Code(code));
            }
            if let Some(err) = write_err {
                let _ = out.flush_final();
                return Err(err);
            }
        } else {
            match writer.write_scalar(&sc, &mut out) {
                Ok(_) => {
                    let _ = out.maybe_flush();
                    emitted += 1;
                    last_truthy = Some(true);
                }
                Err(e) => return map_write_err(e),
            }
        }
        #[cfg(not(feature = "lang-jq"))]
        match writer.write_scalar(&sc, &mut out) {
            Ok(_) => {
                let _ = out.maybe_flush();
                emitted += 1;
                last_truthy = Some(true);
            }
            Err(e) => return map_write_err(e),
        }
    }

    if opts.stream_errors && error_events > 0 && valid_events == 0 {
        if let Err(e) = out.flush_final() {
            return map_write_err(WriteError::Io(e));
        }
        return Ok(RunExit::Code(EXIT_RUNTIME));
    }
    finish_output(&mut out, opts.exit_status, emitted, last_truthy)
}

#[cfg(not(feature = "fmt-json"))]
fn run_json_stream(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: --stream requires the 'fmt-json' feature",
    ))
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

#[cfg(feature = "lang-jq")]
fn build_jq_bindings(
    opts: &CliOptions,
) -> Result<(BTreeMap<String, ScalarValue>, Vec<String>), CliError> {
    let (mut vars, mut named_fields) = (BTreeMap::new(), Vec::<(Box<str>, ScalarValue)>::new());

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
        if let Some(slot) = named_fields.iter_mut().find(|(n, _)| n.as_ref() == name) {
            slot.1 = val.clone();
        } else {
            named_fields.push((name.clone().into_boxed_str(), val.clone()));
        }
        vars.insert(name, val);
    }

    let mut pos_vals: Vec<ScalarValue> = opts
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
        pos_vals.push(vals.remove(0));
    }

    vars.insert(
        String::from("ARGS"),
        ScalarValue::Struct(vec![
            (Box::from("positional"), ScalarValue::List(pos_vals)),
            (Box::from("named"), ScalarValue::Struct(named_fields)),
        ]),
    );
    let names = vars.keys().cloned().collect();
    Ok((vars, names))
}

#[cfg(feature = "lang-jq")]
fn run_jq(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::engine::vm::{JqRuntimeHooks, JqSession, ValueHandle, VmStore};
    use stury::lang::jq::{JqCompileOptions, compile_jq_with_options, inspect_module_meta};

    let (filter, file_label) = resolve_filter(opts)?;
    let (mut bound_vars, mut var_names) = build_jq_bindings(opts)?;

    // Register --with auxiliary tables on QueryEngine (for ~sql embeds) AND as jq variables.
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
    let search_refs: Vec<&str> = search_paths_owned.iter().map(String::as_str).collect();
    let var_refs: Vec<&str> = var_names.iter().map(String::as_str).collect();
    let loader = super::io::FsModuleLoader;

    let copts = JqCompileOptions {
        file_name: &file_label,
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
        enable_hybrid_split: true,
    };

    let compiled = compile_jq_with_options(&filter, &copts)
        .map_err(|e| CliError::compile(format!("{e}"), Some(&filter), Some(e.offset)))?;

    if opts.explain || opts.explain_analyze {
        let mut stderr = io::stderr().lock();
        let hybrid_note = if compiled.hybrid.is_some() {
            "hybrid-columnar-prefix"
        } else {
            "jq-vm"
        };
        let _ = writeln!(
            stderr,
            "== jq Route ==\nmode={hybrid_note} instructions={} globals={}",
            compiled.program.code.len(),
            compiled.program.globals.len()
        );
        if let Some(ref hybrid) = compiled.hybrid {
            let preview_cols: Vec<(String, stury::model::columnar::LogicalType)> = hybrid
                .prefix
                .referenced_cols
                .iter()
                .map(|c| (c.clone(), stury::model::columnar::LogicalType::Int64))
                .collect();
            let real_cols = if opts.files.len() == 1
                && let Ok(tbl) = load_table_source(&opts.files[0], opts.from, opts, &lazy_exec)
            {
                let cols: Vec<_> = tbl
                    .table_schema()
                    .columns
                    .iter()
                    .map(|c| (c.name.clone(), c.logical_type.clone()))
                    .collect();
                hybrid
                    .prefix
                    .build_plan_arena(&cols)
                    .map(|(plan, _, _, _)| plan)
            } else {
                None
            };
            if let Some(plan) = real_cols.or_else(|| {
                hybrid
                    .prefix
                    .build_plan_arena(&preview_cols)
                    .map(|(p, _, _, _)| p)
            }) {
                let _ = writeln!(
                    stderr,
                    "== jq Columnar Prefix ==\n{}",
                    stury::engine::opt::format_plan_tree(&plan)
                );
            }
            match &hybrid.residual_tail {
                Some(tail) => {
                    let _ = writeln!(
                        stderr,
                        "residual_tail=jq-vm instructions={} globals={}",
                        tail.code.len(),
                        tail.globals.len()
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

    #[cfg(feature = "fmt-json")]
    if !opts.null_input
        && !opts.raw_input
        && !opts.slurp
        && opts.files.len() == 1
        && compiled.hybrid.as_ref().is_some_and(|h| {
            !h.prefix.iterates_root && h.residual_tail.is_none() && h.prefix.has_project()
        })
        && matches!(out_fmt, FormatId::Json | FormatId::Ndjson)
        && wopts.compact
        && !wopts.color
        && !wopts.sort_keys
        && !wopts.ascii
        && !wopts.raw_output
        && !wopts.join_output
        && !wopts.nul_terminated
        && wopts.framing.is_none()
        && !opts.unbuffered
        && opts.max_depth.is_none()
    {
        let fpath = Some(opts.files[0].as_str());
        if let Ok(InputSource::Random { reader, name, len }) = open_input(fpath)
            && opts.max_memory.is_none_or(|cap| len < (cap as u64) / 2)
        {
            let head = peek_read_at(reader.as_ref(), 8192).unwrap_or_default();
            if detect_format(opts.from, fpath, &head) == FormatId::Ndjson
                && let Ok(tbl) =
                    stury::ops::query::NdjsonTableSource::from_read_at(Arc::clone(&reader))
            {
                let est_rows = tbl.row_count_hint().unwrap_or(0) as u64;
                let exec = lazy_exec.select(Some(len));
                let hybrid_eng = make_query_engine(opts).with_primary(Arc::new(tbl));
                match hybrid_eng.try_query_jq_table_hybrid_into_json(
                    &compiled,
                    run_cfg,
                    exec,
                    &NeverCancel,
                    &clock,
                    &mut out,
                ) {
                    Ok(Some(outcome)) => {
                        if outcome.broken_pipe {
                            return Ok(RunExit::BrokenPipe);
                        }
                        if opts.explain_analyze {
                            let _ = writeln!(
                                io::stderr().lock(),
                                "== jq Analyze ==\nroute=hybrid-columnar-prefix inputs={} outputs={} wall_ms={:.3}",
                                est_rows.max(outcome.emitted),
                                outcome.emitted,
                                t0.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                        if outcome.halted {
                            if let Some(err) = outcome.error
                                && !err.message.is_empty()
                            {
                                let _ = writeln!(io::stderr().lock(), "{err}");
                            }
                            let _ = out.flush_final();
                            return Ok(RunExit::Code(outcome.exit_code as u8));
                        }
                        if let Some(err) = outcome.error {
                            let _ = out.flush_final();
                            return Err(CliError::with_code(err.exit_code as u8, format!("{err}")));
                        }
                        if let Err(e) = out.flush_final() {
                            return map_write_err(WriteError::Io(e));
                        }
                        return Ok(RunExit::Code(outcome.exit_code as u8));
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
    }

    let mut formatter = super::render::HandleFormatter::new(out_fmt, wopts)
        .map_err(|e| CliError::usage(format!("stury: {e}")))?;
    let chunk_yield = if opts.unbuffered { 1 } else { 64 };
    let env_map: BTreeMap<String, String> = if compiled.program.globals.iter().any(|g| g == "ENV") {
        env::vars().collect()
    } else {
        BTreeMap::new()
    };

    let meta_loader = super::io::FsModuleLoader;
    let meta_paths = search_paths_owned.clone();
    let meta_hook_fn = |name: &str| -> Result<String, String> {
        let refs: Vec<&str> = meta_paths.iter().map(String::as_str).collect();
        let mo = JqCompileOptions {
            search_paths: &refs,
            loader: Some(&meta_loader),
            ..JqCompileOptions::default()
        };
        inspect_module_meta(name, &mo).map_err(|e| format!("{e}"))
    };

    let (mut total_emitted, mut last_truthy, mut doc_idx) = (0u64, None, 0i64);
    let mut run_one = |h: ValueHandle,
                       store: &mut VmStore<'_>,
                       filename: Option<&str>,
                       file_idx: i64,
                       line_no: i64,
                       extra_inputs: Vec<ValueHandle>|
     -> Result<(Option<RunExit>, usize), CliError> {
        let mut session = JqSession::new(&compiled.program);
        let vars_h = bound_vars
            .iter()
            .map(|(k, v)| (k.clone(), store.from_scalar(v)))
            .collect();
        let mut hooks = JqRuntimeHooks {
            clock: Some(&clock),
            cancel: Some(&NeverCancel),
            env: env_map.clone(),
            vars: vars_h,
            extra_inputs,
            input_filename: filename.map(String::from),
            input_line_number: line_no,
            doc_index: doc_idx,
            file_index: file_idx,
            embed_hook: None,
            modulemeta_hook: Some(&meta_hook_fn),
            sq_host: None,
            debug_out: Vec::new(),
        };
        let outcome = engine.eval_jq_stream(
            &mut session,
            h,
            store,
            run_cfg,
            &mut hooks,
            chunk_yield,
            |vh, st| formatter.emit(vh, st, &mut out),
        );
        let consumed = session.inputs_consumed();
        doc_idx += 1;
        if !hooks.debug_out.is_empty() {
            let mut stderr = io::stderr().lock();
            for line in &hooks.debug_out {
                let _ = writeln!(stderr, "{line}");
            }
        }
        total_emitted += outcome.emitted;
        if outcome.last_truthy.is_some() {
            last_truthy = outcome.last_truthy;
        }
        if outcome.broken_pipe {
            return Ok((Some(RunExit::BrokenPipe), consumed));
        }
        if outcome.halted {
            if let Some(err) = outcome.error
                && !err.message.is_empty()
            {
                let _ = writeln!(io::stderr().lock(), "{err}");
            }
            let _ = out.flush_final();
            return Ok((Some(RunExit::Code(outcome.exit_code as u8)), consumed));
        }
        if let Some(err) = outcome.error {
            let _ = out.flush_final();
            return Err(CliError::with_code(err.exit_code as u8, format!("{err}")));
        }
        Ok((None, consumed))
    };

    let uses_inputs = compiled.program.code.iter().any(|ins| {
        ins.op == stury::ir::Op::CallBuiltin
            && ins.reg_a == 0
            && compiled
                .program
                .key_consts
                .get(ins.imm32 as usize)
                .is_some_and(|s| s == "input" || s == "inputs")
    });

    if opts.null_input && !uses_inputs {
        let mut store = VmStore::new(b"");
        if let (Some(exit), _) = run_one(ValueHandle::NULL, &mut store, None, 0, 1, Vec::new())? {
            return Ok(exit);
        }
    } else {
        let file_list = input_files(opts);
        let first_name = file_list.first().copied().flatten().unwrap_or("<stdin>");
        if uses_inputs {
            let mut all_vals = Vec::new();
            for fpath in &file_list {
                if opts.raw_input {
                    let raw = open_input(*fpath)?.read_all_bounded(opts.max_memory)?;
                    let body = raw.strip_suffix(b"\n").unwrap_or(&raw);
                    if !raw.is_empty() {
                        for line in body.split(|&b| b == b'\n') {
                            all_vals.push(ScalarValue::Utf8(
                                String::from_utf8_lossy(line).into_owned(),
                            ));
                        }
                    }
                } else {
                    collect_input_as_scalars(*fpath, opts, &lazy_exec, &mut all_vals)?;
                }
            }
            if opts.null_input {
                let mut store = VmStore::new(b"");
                let extra = all_vals.iter().map(|v| store.from_scalar(v)).collect();
                if let (Some(exit), _) =
                    run_one(ValueHandle::NULL, &mut store, Some(first_name), 0, 1, extra)?
                {
                    return Ok(exit);
                }
            } else {
                let mut cursor = 0usize;
                while cursor < all_vals.len() {
                    let mut store = VmStore::new(b"");
                    let first_h = store.from_scalar(&all_vals[cursor]);
                    let extra = all_vals[cursor + 1..]
                        .iter()
                        .map(|v| store.from_scalar(v))
                        .collect();
                    let (exit, consumed) = run_one(
                        first_h,
                        &mut store,
                        Some(first_name),
                        0,
                        (cursor + 1) as i64,
                        extra,
                    )?;
                    if let Some(exit) = exit {
                        return Ok(exit);
                    }
                    cursor = cursor.saturating_add(1 + consumed);
                }
            }
        } else if opts.raw_input && opts.slurp {
            let mut all_text = String::new();
            for fpath in &file_list {
                let bytes = open_input(*fpath)?.read_all_bounded(opts.max_memory)?;
                all_text.push_str(&String::from_utf8_lossy(&bytes));
            }
            let mut store = VmStore::new(b"");
            let h = store.alloc_owned_str(all_text.as_bytes());
            if let (Some(exit), _) = run_one(h, &mut store, Some(first_name), 0, 1, Vec::new())? {
                return Ok(exit);
            }
        } else if opts.raw_input {
            for (fidx, fpath) in file_list.iter().enumerate() {
                let src = open_input(*fpath)?;
                let fname = src.name().to_owned();
                let mut reader = into_byte_read(src);
                if let Some(exit) = for_each_input_line(
                    &mut *reader,
                    &fname,
                    false,
                    opts.max_memory,
                    |line_no, bytes| {
                        let lossy = String::from_utf8_lossy(bytes);
                        let mut store = VmStore::new(b"");
                        let h = store.alloc_owned_str(lossy.as_bytes());
                        run_one(
                            h,
                            &mut store,
                            Some(&fname),
                            fidx as i64,
                            line_no,
                            Vec::new(),
                        )
                        .map(|(exit, _)| exit)
                    },
                )? {
                    return Ok(exit);
                }
            }
        } else if opts.slurp {
            let mut slurped = Vec::new();
            for fpath in &file_list {
                collect_input_as_scalars(*fpath, opts, &lazy_exec, &mut slurped)?;
            }
            let mut store = VmStore::new(b"");
            let h = store.from_scalar(&ScalarValue::List(slurped));
            if let (Some(exit), _) = run_one(h, &mut store, Some(first_name), 0, 1, Vec::new())? {
                return Ok(exit);
            }
        } else {
            for (fidx, fpath) in file_list.iter().enumerate() {
                let src = open_input(*fpath)?;
                let fname = src.name().to_owned();
                let fmt = detect_source_format(&src, opts.from, *fpath);
                let mut eval_tape = |slice: &[u8], tape: &TreeTape<'_>, line_no: i64| {
                    let mut store = VmStore::new(slice);
                    let tid = store.attach_tape(tape);
                    run_one(
                        ValueHandle::from_tree_node(tid, 0),
                        &mut store,
                        Some(&fname),
                        fidx as i64,
                        line_no,
                        Vec::new(),
                    )
                    .map(|(exit, _)| exit)
                };
                match fmt {
                    FormatId::Ndjson => {
                        let popts = json_parse_opts(opts.max_depth, false);
                        let mut reader = into_byte_read(src);
                        if let Some(exit) = for_each_input_line(
                            &mut *reader,
                            &fname,
                            true,
                            opts.max_memory,
                            |line_no, bytes| {
                                let tape = stury::formats::json::build_with_options(bytes, popts)
                                    .map_err(|e| {
                                    json_line_parse_err(&fname, line_no, bytes, e.offset, e.kind)
                                })?;
                                eval_tape(bytes, &tape, line_no)
                            },
                        )? {
                            return Ok(exit);
                        }
                    }
                    FormatId::Rfc7464 => {
                        let bytes = src.read_all_bounded(opts.max_memory)?;
                        let popts = json_parse_opts(opts.max_depth, false);
                        for (ri, seg) in bytes
                            .split(|&b| b == 0x1E)
                            .skip(1)
                            .filter(|s| !s.iter().all(u8::is_ascii_whitespace))
                            .enumerate()
                        {
                            match stury::formats::json::build_with_options(seg, popts) {
                                Ok(tape) => {
                                    if let Some(exit) = eval_tape(seg, &tape, ri as i64 + 1)? {
                                        return Ok(exit);
                                    }
                                }
                                Err(e) => {
                                    let _ = writeln!(
                                        io::stderr().lock(),
                                        "stury: {fname}: skipping corrupt RFC 7464 record: {:?}",
                                        e.kind
                                    );
                                }
                            }
                        }
                    }
                    FormatId::Csv | FormatId::Tsv | FormatId::Parquet => {
                        let tbl = table_source_from_input(src, fmt, opts)?;
                        let batches = tbl
                            .scan(None, &[], lazy_exec.select(None), &NeverCancel)
                            .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
                        let schema = tbl.table_schema();
                        let mut row_no = 0i64;
                        for b in &batches {
                            for r in 0..b.len() {
                                row_no += 1;
                                let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                                let mut store = VmStore::new(b"");
                                let entries = b
                                    .columns
                                    .iter()
                                    .enumerate()
                                    .map(|(ci, c)| {
                                        (
                                            store.alloc_owned_str(col_name(&schema, ci).as_bytes()),
                                            store.from_column_row(c, phys),
                                        )
                                    })
                                    .collect();
                                let row_h = store.alloc_object(entries);
                                if let (Some(exit), _) = run_one(
                                    row_h,
                                    &mut store,
                                    Some(&fname),
                                    fidx as i64,
                                    row_no,
                                    Vec::new(),
                                )? {
                                    return Ok(exit);
                                }
                            }
                        }
                    }
                    FormatId::Json => {
                        let raw = src.read_all_bounded(opts.max_memory)?;
                        if let Some(exit) =
                            for_each_json_doc(&raw, &fname, opts.max_depth, false, eval_tape)?
                        {
                            return Ok(exit);
                        }
                    }
                    other => {
                        let raw = src.read_all_bounded(opts.max_memory)?;
                        let sc =
                            with_parsed_doc_tape(
                                &raw,
                                other,
                                &fname,
                                None,
                                |t| Ok(t.to_scalar(0)),
                            )?;
                        let mut store = VmStore::new(b"");
                        let h = store.from_scalar(&sc);
                        if let (Some(exit), _) =
                            run_one(h, &mut store, Some(&fname), fidx as i64, 1, Vec::new())?
                        {
                            return Ok(exit);
                        }
                    }
                }
            }
        }
    }

    if opts.explain_analyze {
        let _ = writeln!(
            io::stderr().lock(),
            "== jq Analyze ==\nroute={actual_route} inputs={doc_idx} outputs={total_emitted} wall_ms={:.3}",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    finish_output(&mut out, opts.exit_status, total_emitted, last_truthy)
}

#[cfg(not(feature = "lang-jq"))]
fn run_jq(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: --jq requires the 'lang-jq' feature",
    ))
}

#[cfg(any(feature = "lang-jq", feature = "lang-sq"))]
fn collect_input_as_scalars(
    fpath: Option<&str>,
    opts: &CliOptions,
    lazy_exec: &LazyExecutor,
    out: &mut Vec<ScalarValue>,
) -> Result<(), CliError> {
    let src = open_input(fpath)?;
    let fname = src.name().to_owned();
    let fmt = detect_source_format(&src, opts.from, fpath);
    match fmt {
        FormatId::Json | FormatId::Ndjson => {
            let bytes = src.read_all_bounded(opts.max_memory)?;
            out.extend(parse_json_values_to_scalars(&bytes, &fname, false)?);
        }
        FormatId::Rfc7464 => {
            let bytes = src.read_all_bounded(opts.max_memory)?;
            for seg in bytes.split(|&b| b == 0x1E).skip(1) {
                if !seg.iter().all(u8::is_ascii_whitespace)
                    && let Ok(vals) = parse_json_values_to_scalars(seg, &fname, false)
                {
                    out.extend(vals);
                }
            }
        }
        FormatId::Csv | FormatId::Tsv | FormatId::Parquet => {
            let tbl = table_source_from_input(src, fmt, opts)?;
            scan_table_to_scalar_rows(tbl.as_ref(), lazy_exec.select(None), &fname, out)?;
        }
        other => {
            let raw = src.read_all_bounded(opts.max_memory)?;
            out.push(with_parsed_doc_tape(&raw, other, &fname, None, |t| {
                Ok(t.to_scalar(0))
            })?);
        }
    }
    Ok(())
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
    match fmt {
        #[cfg(feature = "fmt-parquet")]
        FormatId::Parquet => {
            let reader = into_read_at(src, opts.max_memory)?;
            let p = stury::ops::query::ParquetTableSource::from_read_at(reader)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(p))
        }
        #[cfg(feature = "fmt-csv")]
        FormatId::Csv | FormatId::Tsv => {
            let reader = into_read_at(src, opts.max_memory)?;
            let c = stury::ops::query::CsvTableSource::from_read_at_with_options(
                reader,
                make_csv_opts(opts, fmt),
            )
            .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(c))
        }
        #[cfg(feature = "fmt-json")]
        FormatId::Ndjson => {
            let reader = into_read_at(src, opts.max_memory)?;
            let n = stury::ops::query::NdjsonTableSource::from_read_at(reader)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(n))
        }
        #[cfg(feature = "fmt-json")]
        FormatId::Json => {
            let raw = src.read_all_bounded(opts.max_memory)?;
            let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
            let tape = stury::formats::json::build(body)
                .map_err(|e| json_parse_err(&fname, body, e.offset as usize, e.kind, false))?;
            let b = BatchTableSource::from_tree_tape(&tape)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(b))
        }
        other => {
            let raw = src.read_all_bounded(opts.max_memory)?;
            let first = with_parsed_doc_tape(&raw, other, &fname, None, |t| Ok(t.to_scalar(0)))?;
            let b = match first {
                ScalarValue::Struct(fields) if !fields.is_empty() => {
                    let (cols, vals): (Vec<_>, Vec<_>) = fields
                        .into_iter()
                        .map(|(k, v)| {
                            let ty = v.logical_type();
                            ((String::from(k.as_ref()), ty), v)
                        })
                        .unzip();
                    let schema = stury::lang::sql::TableSchema::from_pairs(cols);
                    BatchTableSource::from_rows(schema, &[vals])
                }
                val => {
                    let schema =
                        stury::lang::sql::TableSchema::from_pairs([("value", val.logical_type())]);
                    BatchTableSource::from_rows(schema, &[vec![val]])
                }
            }
            .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(b))
        }
    }
}

fn apply_engine_params(
    mut engine: QueryEngine,
    opts: &CliOptions,
) -> Result<QueryEngine, CliError> {
    for b in &opts.bindings {
        match b {
            ArgBinding::Str(k, v) => engine = engine.with_param(k, ScalarValue::Utf8(v.clone())),
            ArgBinding::Json(k, raw) => {
                #[cfg(feature = "fmt-json")]
                {
                    let tape = stury::formats::json::build(raw.as_bytes()).map_err(|e| {
                        CliError::usage(format!("stury: --argjson {k}: invalid JSON ({e})"))
                    })?;
                    engine = engine.with_param(k, tape.to_scalar(0));
                }
                #[cfg(not(feature = "fmt-json"))]
                {
                    let _ = raw;
                    return Err(CliError::usage(format!(
                        "stury: --argjson {k}: requires the 'fmt-json' feature"
                    )));
                }
            }
            ArgBinding::RawFile(k, path) => {
                engine =
                    engine.with_param(k, ScalarValue::Utf8(read_text_file(path, opts.max_memory)?));
            }
            ArgBinding::SlurpFile(k, path) => {
                #[cfg(feature = "fmt-json")]
                {
                    let text = read_text_file(path, opts.max_memory)?;
                    let vals = parse_json_values_to_scalars(text.as_bytes(), path, true)?;
                    engine = engine.with_param(k, ScalarValue::List(vals));
                }
                #[cfg(not(feature = "fmt-json"))]
                {
                    let _ = path;
                    return Err(CliError::usage(format!(
                        "stury: --slurpfile {k}: requires the 'fmt-json' feature"
                    )));
                }
            }
        }
    }
    Ok(engine)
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

fn run_sql(opts: &CliOptions) -> Result<RunExit, CliError> {
    let (sql, _) = resolve_filter(opts)?;
    let lazy_exec = LazyExecutor::new(opts.threads);
    let mut engine = apply_engine_params(make_query_engine(opts), opts)?;

    let mut primary_len: Option<u64> = None;
    if !opts.null_input {
        if let Some(first) = opts.files.first() {
            let src = open_input(Some(first))?;
            primary_len = src.byte_len();
            let fmt = detect_source_format(&src, opts.from, Some(first));
            engine = engine.with_primary(table_source_from_input(src, fmt, opts)?);
        } else if !io::stdin().is_terminal() {
            let bytes = open_input(None)?.read_all_bounded(opts.max_memory)?;
            if !bytes.is_empty() {
                let fmt = detect_format(opts.from, None, &bytes[..bytes.len().min(8192)]);
                let owned_src = InputSource::Random {
                    len: bytes.len() as u64,
                    reader: Arc::new(stury::host::OwnedReadAt::from_vec(bytes)),
                    name: String::from("<stdin>"),
                };
                primary_len = owned_src.byte_len();
                engine = engine.with_primary(table_source_from_input(owned_src, fmt, opts)?);
            }
        }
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

    let (out_fmt, wopts) = build_write_options(opts);
    let writer =
        make_batch_writer(out_fmt, wopts).map_err(|e| CliError::usage(format!("stury: {e}")))?;
    let mut sink = WriterBatchSink::new(
        writer,
        OutWriter::new(opts.unbuffered),
        plan.output_names.clone(),
        plan.output_schema.clone(),
    );

    let clock = MonotonicClock::new();
    let res = match engine.execute_into_sink(
        &plan,
        lazy_exec.select(primary_len),
        &NeverCancel,
        &clock,
        &mut sink,
    ) {
        Ok(r) => r,
        Err(QueryError::Engine(EngineError::Io(IoError::BrokenPipe))) => {
            return Ok(RunExit::BrokenPipe);
        }
        Err(e) => return Err(CliError::runtime(format!("stury: {e}"))),
    };

    if opts.explain_analyze {
        let _ = writeln!(io::stderr().lock(), "{}", res.format_explain_analyze(&plan));
    }
    Ok(RunExit::Code(
        if opts.exit_status && sink.rows_written() == 0 {
            EXIT_NO_OUTPUT
        } else {
            EXIT_OK
        },
    ))
}

// ============================================================================
// Stury Query (`sq`) Execution, Declarative `check`, and Lossless CST `edit`
// ============================================================================

#[cfg(feature = "lang-sq")]
struct SqFsLoader;

#[cfg(feature = "lang-sq")]
impl stury::lang::ModuleLoader for SqFsLoader {
    fn load(&self, path: &str) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }
}

#[cfg(feature = "lang-sq")]
fn sq_search_paths(opts: &CliOptions) -> Vec<String> {
    let mut paths = Vec::new();
    if let Some(ref fp) = opts.filter_file
        && fp != "-"
        && let Some(parent) = Path::new(fp).parent()
        && !parent.as_os_str().is_empty()
    {
        paths.push(parent.to_string_lossy().into_owned());
    }
    paths.extend(resolve_library_paths(&opts.lib_paths));
    paths
}

#[cfg(feature = "lang-sq")]
const fn sq_shadowing_policy(s: SqShadowing) -> stury::lang::sq::ShadowingPolicy {
    use stury::lang::sq::ShadowingPolicy;
    match s {
        SqShadowing::Warn => ShadowingPolicy::Warn,
        SqShadowing::Disabled => ShadowingPolicy::Disabled,
        SqShadowing::Enforce => ShadowingPolicy::Enforce,
        SqShadowing::StrictEnforce => ShadowingPolicy::StrictEnforce,
    }
}

#[cfg(feature = "lang-sq")]
fn make_sq_run_opts<'a>(
    opts: &CliOptions,
    file_name: &'a str,
    search_refs: &'a [&'a str],
    loader: &'a SqFsLoader,
    clock: &'a MonotonicClock,
) -> stury::ops::query::SqRunOptions<'a> {
    let mut ro = stury::ops::query::SqRunOptions::default();
    ro.compile.file_name = file_name;
    ro.compile.search_paths = search_refs;
    ro.compile.loader = Some(loader);
    ro.compile.shadowing_policy = sq_shadowing_policy(opts.sq_shadowing);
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
fn emit_sq_warnings(file_label: &str, warnings: &[stury::lang::sq::SqWarning]) {
    if warnings.is_empty() {
        return;
    }
    let mut stderr = io::stderr().lock();
    for w in warnings {
        let _ = writeln!(
            stderr,
            "stury: warning: {file_label}:{}:{}: {}",
            w.line, w.col, w.message
        );
    }
}

#[cfg(feature = "lang-sq")]
fn build_sq_engine(opts: &CliOptions, lazy_exec: &LazyExecutor) -> Result<QueryEngine, CliError> {
    let engine = apply_engine_params(make_query_engine(opts), opts)?;
    attach_with_tables(engine, opts, lazy_exec)
}

#[cfg(feature = "lang-sq")]
struct SqPrimaryTable {
    table: Arc<dyn TableSource>,
    len: Option<u64>,
    fmt: FormatId,
    from_stdin: bool,
}

#[cfg(feature = "lang-sq")]
fn probe_sq_primary_table(opts: &CliOptions) -> Result<Option<SqPrimaryTable>, CliError> {
    if opts.null_input || opts.raw_input || opts.slurp || opts.files.len() > 1 {
        return Ok(None);
    }
    if let Some(first) = opts.files.first() {
        let src = open_input(Some(first))?;
        let len = src.byte_len();
        let fmt = detect_source_format(&src, opts.from, Some(first));
        let ok_ndjson = fmt == FormatId::Ndjson
            && len.is_some_and(|l| opts.max_memory.is_none_or(|cap| l < (cap as u64) / 2));
        if matches!(fmt, FormatId::Csv | FormatId::Tsv | FormatId::Parquet) || ok_ndjson {
            match table_source_from_input(src, fmt, opts) {
                Ok(table) => {
                    return Ok(Some(SqPrimaryTable {
                        table,
                        len,
                        fmt,
                        from_stdin: false,
                    }));
                }
                Err(_) if fmt == FormatId::Ndjson => return Ok(None),
                Err(e) => return Err(e),
            }
        }
    } else if !io::stdin().is_terminal()
        && matches!(
            opts.from,
            Some(FormatId::Csv | FormatId::Tsv | FormatId::Parquet)
        )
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
            return Ok(Some(SqPrimaryTable {
                table,
                len,
                fmt,
                from_stdin: true,
            }));
        }
    }
    Ok(None)
}

#[cfg(feature = "lang-sq")]
fn explain_sq_vm_route(mode_label: &str, compiled: &stury::lang::sq::CompiledSq) {
    let (insts, globs) = compiled
        .bytecode
        .as_ref()
        .map_or((0, 0), |b| (b.code.len(), b.globals.len()));
    let mut stderr = io::stderr().lock();
    let _ = writeln!(
        stderr,
        "== sq Route ==\nmode=jq-vm program_mode={mode_label} instructions={insts} globals={globs} uses_facts={} warnings={}",
        compiled.uses_facts,
        compiled.warnings.len()
    );
    if !compiled.imports.is_empty() {
        let _ = writeln!(stderr, "imports=[{}]", compiled.imports.join(", "));
    }
}

#[cfg(feature = "lang-sq")]
fn run_sq(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::formats::json::write::JsonWriter;
    use stury::lang::sq::SqProgramMode;

    let (filter, file_label) = resolve_filter(opts)?;
    let lazy_exec = LazyExecutor::new(opts.threads);
    let mut engine = build_sq_engine(opts, &lazy_exec)?;
    let primary_info = probe_sq_primary_table(opts)?;
    if let Some(ref pt) = primary_info {
        engine = engine.with_primary(Arc::clone(&pt.table));
    }

    let search_paths = sq_search_paths(opts);
    let search_refs: Vec<&str> = search_paths.iter().map(String::as_str).collect();
    let loader = SqFsLoader;
    let clock = MonotonicClock::new();
    let run_opts = make_sq_run_opts(opts, &file_label, &search_refs, &loader, &clock);

    let compiled = match engine.compile_sq_with_options(&filter, &run_opts.compile) {
        Ok(c) => c,
        Err(e) => return map_sq_err(e, &filter),
    };
    emit_sq_warnings(&file_label, &compiled.warnings);

    match compiled.mode {
        #[cfg(feature = "cst")]
        SqProgramMode::Check => {
            return run_sq_check_body(opts, &filter, &engine, &run_opts, &compiled);
        }
        #[cfg(feature = "cst")]
        SqProgramMode::Update => {
            return run_sq_edit_body(opts, &filter, &engine, &run_opts, &compiled);
        }
        #[cfg(not(feature = "cst"))]
        SqProgramMode::Check | SqProgramMode::Update => {
            return Err(CliError::usage(
                "stury: sq check/update requires the 'cst' feature",
            ));
        }
        SqProgramMode::Query => {}
    }

    let t0 = std::time::Instant::now();

    // Fast path: vectorized relational `PlanArena` -> `optimize_plan` -> streaming sink.
    if let Some(plan) = compiled.plan.clone()
        && let Some(ref pt) = primary_info
    {
        let primary_len = pt.len;
        let root = plan.root().and_then(|rid| plan.node(rid));
        let output_names = root.map(|n| n.output_names.clone()).unwrap_or_default();
        let output_schema = root.map(|n| n.output_schema.clone()).unwrap_or_default();
        let optimized = stury::engine::opt::optimize_plan(
            plan.clone(),
            &stury::engine::opt::OptimizerConfig::default(),
        )
        .map_err(|e| CliError::runtime(format!("stury: {e}")))?;
        let qp = QueryPlan {
            logical_plan: plan,
            optimized,
            output_names: output_names.clone(),
            output_schema: output_schema.clone(),
            param_names: Vec::new(),
        };

        if opts.explain || opts.explain_analyze {
            let mut stderr = io::stderr().lock();
            let _ = writeln!(
                stderr,
                "== sq Route ==\nmode=relational-plan program_mode=Query uses_facts={} warnings={}",
                compiled.uses_facts,
                compiled.warnings.len()
            );
            if opts.explain && !opts.explain_analyze {
                let _ = writeln!(stderr, "{}", qp.format_explain());
                return Ok(RunExit::Code(EXIT_OK));
            }
        }

        let (out_fmt, wopts) = build_write_options(opts);
        let is_scalar = output_names.len() == 1
            && output_names[0] == "value"
            && !matches!(out_fmt, FormatId::Csv | FormatId::Tsv);
        let exec = lazy_exec.select(primary_len);

        let (stream_res, emitted, last_truthy) = if is_scalar {
            let jw = JsonWriter::new(out_fmt, wopts)
                .map_err(|e| CliError::usage(format!("stury: {e}")))?;
            let mut sink =
                super::render::SqScalarBatchSink::new(jw, OutWriter::new(opts.unbuffered));
            let res = match engine.execute_into_sink(&qp, exec, &NeverCancel, &clock, &mut sink) {
                Ok(r) => r,
                Err(e) => return map_sq_err(e, &filter),
            };
            (res, sink.emitted(), sink.last_truthy())
        } else {
            let writer = make_batch_writer(out_fmt, wopts)
                .map_err(|e| CliError::usage(format!("stury: {e}")))?;
            let mut sink = WriterBatchSink::new(
                writer,
                OutWriter::new(opts.unbuffered),
                output_names,
                output_schema,
            );
            let res = match engine.execute_into_sink(&qp, exec, &NeverCancel, &clock, &mut sink) {
                Ok(r) => r,
                Err(e) => return map_sq_err(e, &filter),
            };
            let rows = sink.rows_written();
            (res, rows, (rows > 0).then_some(true))
        };

        if opts.explain_analyze {
            let mut stderr = io::stderr().lock();
            let _ = writeln!(stderr, "{}", stream_res.format_explain_analyze(&qp));
            let _ = writeln!(
                stderr,
                "== sq Analyze ==\nroute=relational-plan outputs={emitted} wall_ms={:.3}",
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        return Ok(RunExit::Code(if !opts.exit_status {
            EXIT_OK
        } else {
            match last_truthy {
                None if emitted == 0 => EXIT_NO_OUTPUT,
                Some(false) => EXIT_FALSE_OR_DIRTY,
                _ => EXIT_OK,
            }
        }));
    }

    // Unified `JqSession` VM path (`EvalDialect::Sq`).
    if opts.explain || opts.explain_analyze {
        explain_sq_vm_route("Query", &compiled);
        if opts.explain && !opts.explain_analyze {
            return Ok(RunExit::Code(EXIT_OK));
        }
    }

    struct SqEmit<'a> {
        filter: &'a str,
        engine: &'a QueryEngine,
        lazy_exec: &'a LazyExecutor,
        writer: JsonWriter,
        out: OutWriter,
        docs_seen: u64,
        total_emitted: u64,
        last_truthy: Option<bool>,
    }

    impl SqEmit<'_> {
        fn emit_res(
            &mut self,
            res: Result<stury::ops::query::SqQueryResult, QueryError>,
        ) -> Result<Option<RunExit>, CliError> {
            let r = match res {
                Ok(r) => r,
                Err(e) => return map_sq_err(e, self.filter).map(Some),
            };
            match super::render::write_sq_values(
                &r.values,
                &mut self.writer,
                &mut self.out,
                &mut self.total_emitted,
                &mut self.last_truthy,
            ) {
                Ok(()) => Ok(None),
                Err(e) => map_write_err(e).map(Some),
            }
        }

        fn eval_value(
            &mut self,
            val: ScalarValue,
            ro: &stury::ops::query::SqRunOptions<'_>,
        ) -> Result<Option<RunExit>, CliError> {
            self.docs_seen += 1;
            let r = self.engine.query_sq_value(self.filter, val, ro);
            self.emit_res(r)
        }

        fn eval_table(
            &mut self,
            tbl: &dyn TableSource,
            label: &str,
            ro: &stury::ops::query::SqRunOptions<'_>,
        ) -> Result<Option<RunExit>, CliError> {
            let mut rows = Vec::new();
            scan_table_to_scalar_rows(tbl, self.lazy_exec.select(None), label, &mut rows)?;
            for row in rows {
                if let Some(exit) = self.eval_value(row, ro)? {
                    return Ok(Some(exit));
                }
            }
            Ok(None)
        }

        fn eval_doc(
            &mut self,
            bytes: &[u8],
            fmt: FormatId,
            ro: &stury::ops::query::SqRunOptions<'_>,
        ) -> Result<Option<RunExit>, CliError> {
            self.docs_seen += 1;
            #[cfg(feature = "cst")]
            let r = self.engine.query_sq_doc(self.filter, bytes, fmt, ro);
            #[cfg(not(feature = "cst"))]
            let r = {
                let _ = fmt;
                stury::formats::json::build(bytes)
                    .map_err(|e| QueryError::SqRuntime(format!("{e:?}")))
                    .and_then(|t| self.engine.query_sq_value(self.filter, t.to_scalar(0), ro))
            };
            self.emit_res(r)
        }
    }

    let (out_fmt, wopts) = build_write_options(opts);
    let writer =
        JsonWriter::new(out_fmt, wopts).map_err(|e| CliError::usage(format!("stury: {e}")))?;
    let mut state = SqEmit {
        filter: &filter,
        engine: &engine,
        lazy_exec: &lazy_exec,
        writer,
        out: OutWriter::new(opts.unbuffered),
        docs_seen: 0,
        total_emitted: 0,
        last_truthy: None,
    };

    let uses_inputs = compiled
        .bytecode
        .as_ref()
        .is_some_and(|b| b.key_consts.iter().any(|k| k == "__sq_inputs"));

    if opts.null_input && !uses_inputs {
        if let Some(exit) = state.eval_value(ScalarValue::Null, &run_opts)? {
            return Ok(exit);
        }
    } else if opts.raw_input && opts.slurp {
        let mut all_text = String::new();
        for fpath in input_files(opts) {
            let bytes = open_input(fpath)?.read_all_bounded(opts.max_memory)?;
            all_text.push_str(&String::from_utf8_lossy(&bytes));
        }
        if let Some(exit) = state.eval_value(ScalarValue::Utf8(all_text), &run_opts)? {
            return Ok(exit);
        }
    } else if opts.raw_input {
        let mut lines = Vec::new();
        for fpath in input_files(opts) {
            let src = open_input(fpath)?;
            let fname = src.name().to_owned();
            let mut reader = into_byte_read(src);
            if let Some(exit) =
                for_each_input_line(&mut *reader, &fname, false, opts.max_memory, |_, bytes| {
                    let s = ScalarValue::Utf8(String::from_utf8_lossy(bytes).into_owned());
                    if uses_inputs {
                        lines.push(s);
                        Ok(None)
                    } else {
                        state.eval_value(s, &run_opts)
                    }
                })?
            {
                return Ok(exit);
            }
        }
        if uses_inputs {
            state.docs_seen = lines.len() as u64;
            let mut ro = run_opts.clone();
            ro.extra_inputs = lines.clone();
            let r = engine.query_sq_value(&filter, ScalarValue::List(lines), &ro);
            if let Some(exit) = state.emit_res(r)? {
                return Ok(exit);
            }
        }
    } else if opts.slurp || uses_inputs {
        let mut all_vals = Vec::new();
        if let Some(ref pt) = primary_info
            && (pt.from_stdin
                || matches!(pt.fmt, FormatId::Csv | FormatId::Tsv | FormatId::Parquet))
        {
            scan_table_to_scalar_rows(
                pt.table.as_ref(),
                lazy_exec.select(None),
                "<input>",
                &mut all_vals,
            )?;
        } else {
            for fpath in input_files(opts) {
                collect_input_as_scalars(fpath, opts, &lazy_exec, &mut all_vals)?;
            }
        }
        state.docs_seen = all_vals.len() as u64;
        let mut ro = run_opts.clone();
        ro.extra_inputs = all_vals.clone();
        let r = engine.query_sq_value(&filter, ScalarValue::List(all_vals), &ro);
        if let Some(exit) = state.emit_res(r)? {
            return Ok(exit);
        }
    } else if let Some(ref pt) = primary_info
        && pt.from_stdin
        && matches!(pt.fmt, FormatId::Csv | FormatId::Tsv | FormatId::Parquet)
    {
        if let Some(exit) = state.eval_table(pt.table.as_ref(), "<stdin>", &run_opts)? {
            return Ok(exit);
        }
    } else {
        for (fi, fpath) in input_files(opts).into_iter().enumerate() {
            if fi == 0
                && let Some(ref pt) = primary_info
                && !pt.from_stdin
                && matches!(pt.fmt, FormatId::Csv | FormatId::Tsv | FormatId::Parquet)
            {
                if let Some(exit) =
                    state.eval_table(pt.table.as_ref(), fpath.unwrap_or("<stdin>"), &run_opts)?
                {
                    return Ok(exit);
                }
                continue;
            }

            let src = open_input(fpath)?;
            let fname = src.name().to_owned();
            let fmt = detect_source_format(&src, opts.from, fpath);
            let mut doc_opts = run_opts.clone();
            doc_opts.compile.file_name = &fname;

            match fmt {
                FormatId::Csv | FormatId::Tsv | FormatId::Parquet => {
                    let tbl = table_source_from_input(src, fmt, opts)?;
                    if let Some(exit) = state.eval_table(tbl.as_ref(), &fname, &doc_opts)? {
                        return Ok(exit);
                    }
                }
                FormatId::Ndjson => {
                    let mut reader = into_byte_read(src);
                    if let Some(exit) = for_each_input_line(
                        &mut *reader,
                        &fname,
                        true,
                        opts.max_memory,
                        |_, bytes| state.eval_doc(bytes, FormatId::Json, &doc_opts),
                    )? {
                        return Ok(exit);
                    }
                }
                FormatId::Rfc7464 => {
                    let bytes = src.read_all_bounded(opts.max_memory)?;
                    for seg in bytes
                        .split(|&b| b == 0x1E)
                        .skip(1)
                        .filter(|s| !s.iter().all(u8::is_ascii_whitespace))
                    {
                        state.docs_seen += 1;
                        #[cfg(feature = "cst")]
                        let r = engine.query_sq_doc(&filter, seg, FormatId::Json, &doc_opts);
                        #[cfg(not(feature = "cst"))]
                        let r = stury::formats::json::build(seg)
                            .map_err(|e| QueryError::SqRuntime(format!("{e:?}")))
                            .and_then(|t| {
                                engine.query_sq_value(&filter, t.to_scalar(0), &doc_opts)
                            });
                        match r {
                            Ok(_) => {
                                if let Some(exit) = state.emit_res(r)? {
                                    return Ok(exit);
                                }
                            }
                            Err(e) => {
                                let _ = writeln!(
                                    io::stderr().lock(),
                                    "stury: {fname}: skipping corrupt RFC 7464 record: {e}"
                                );
                            }
                        }
                    }
                }
                #[cfg(feature = "fmt-json")]
                FormatId::Json => {
                    let raw = src.read_all_bounded(opts.max_memory)?;
                    let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
                    if body.iter().all(u8::is_ascii_whitespace) {
                        continue;
                    }
                    let popts = json_parse_opts(opts.max_depth, true);
                    let first_start = body
                        .iter()
                        .position(|b| !b.is_ascii_whitespace())
                        .unwrap_or(0);
                    let first_tape =
                        stury::formats::json::build_with_options(&body[first_start..], popts)
                            .map_err(|e| {
                                json_parse_err(
                                    &fname,
                                    body,
                                    first_start + e.offset as usize,
                                    e.kind,
                                    false,
                                )
                            })?;
                    let first_end = first_start + (first_tape.root_close() as usize).max(1);
                    if body[first_end.min(body.len())..]
                        .iter()
                        .all(u8::is_ascii_whitespace)
                    {
                        if let Some(exit) = state.eval_doc(body, FormatId::Json, &doc_opts)? {
                            return Ok(exit);
                        }
                    } else if let Some(exit) =
                        for_each_json_doc(&raw, &fname, opts.max_depth, false, |slice, tape, _| {
                            let adv = (tape.root_close() as usize).max(1).min(slice.len());
                            state.eval_doc(&slice[..adv], FormatId::Json, &doc_opts)
                        })?
                    {
                        return Ok(exit);
                    }
                }
                #[cfg(feature = "cst")]
                other if other.caps().flags.contains(CapFlags::HAS_CST) => {
                    let raw = src.read_all_bounded(opts.max_memory)?;
                    if let Some(exit) = state.eval_doc(&raw, other, &doc_opts)? {
                        return Ok(exit);
                    }
                }
                other => {
                    let raw = src.read_all_bounded(opts.max_memory)?;
                    let sc =
                        with_parsed_doc_tape(&raw, other, &fname, None, |t| Ok(t.to_scalar(0)))?;
                    if let Some(exit) = state.eval_value(sc, &doc_opts)? {
                        return Ok(exit);
                    }
                }
            }
        }
    }

    if opts.explain_analyze {
        let _ = writeln!(
            io::stderr().lock(),
            "== sq Analyze ==\nroute=jq-vm inputs={} outputs={} wall_ms={:.3}",
            state.docs_seen,
            state.total_emitted,
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    finish_output(
        &mut state.out,
        opts.exit_status,
        state.total_emitted,
        state.last_truthy,
    )
}

#[cfg(not(feature = "lang-sq"))]
fn run_sq(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: default 'sq' language is not enabled in this build; pass --jq, --sql, --jsonpath, --xpath, --css, or --peg",
    ))
}

#[cfg(all(feature = "lang-sq", feature = "cst"))]
fn emit_sq_findings(
    findings: &[stury::ops::query::SqFinding],
    default_file: &str,
    line_offset: usize,
) {
    use stury::ops::query::SqSeverity;
    let mut stderr = io::stderr().lock();
    for f in findings {
        let sev = match f.severity {
            SqSeverity::Error => "error",
            SqSeverity::Warning => "warning",
        };
        if let Some(ref loc) = f.loc {
            let file = loc.file.as_deref().unwrap_or(default_file);
            if let (Some(line), Some(col)) = (loc.line, loc.column) {
                let _ = writeln!(
                    stderr,
                    "{file}:{}:{col}: {sev}: {}",
                    line.saturating_add(line_offset),
                    f.message
                );
            } else {
                let _ = writeln!(stderr, "{file}:offset {}: {sev}: {}", loc.offset, f.message);
            }
        } else {
            let _ = writeln!(stderr, "{default_file}: {sev}: {}", f.message);
        }
    }
}

#[cfg(all(feature = "lang-sq", feature = "cst"))]
fn run_sq_check(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::lang::sq::SqWrapMode;

    let (script, file_label) = if let Some(ref fp) = opts.filter_file {
        (read_text_file(fp, opts.max_memory)?, fp.clone())
    } else if let Some(ref flt) = opts.filter {
        (flt.clone(), String::from("<check>"))
    } else {
        return Err(CliError::usage(
            "stury: check --sq requires a check expression or -f FILE",
        ));
    };

    let lazy_exec = LazyExecutor::new(opts.threads);
    let engine = build_sq_engine(opts, &lazy_exec)?;
    let search_paths = sq_search_paths(opts);
    let search_refs: Vec<&str> = search_paths.iter().map(String::as_str).collect();
    let loader = SqFsLoader;
    let clock = MonotonicClock::new();
    let mut run_opts = make_sq_run_opts(opts, &file_label, &search_refs, &loader, &clock);
    run_opts.compile.wrap_mode = SqWrapMode::Check;

    let compiled = match engine.compile_sq_with_options(&script, &run_opts.compile) {
        Ok(c) => c,
        Err(e) => return map_sq_err(e, &script),
    };
    emit_sq_warnings(&file_label, &compiled.warnings);
    run_sq_check_body(opts, &script, &engine, &run_opts, &compiled)
}

#[cfg(all(feature = "lang-sq", feature = "cst"))]
fn run_sq_check_body(
    opts: &CliOptions,
    script: &str,
    engine: &QueryEngine,
    run_opts: &stury::ops::query::SqRunOptions<'_>,
    compiled: &stury::lang::sq::CompiledSq,
) -> Result<RunExit, CliError> {
    if opts.explain || opts.explain_analyze {
        explain_sq_vm_route("Check", compiled);
        if opts.explain && !opts.explain_analyze {
            return Ok(RunExit::Code(EXIT_OK));
        }
    }

    let t0 = std::time::Instant::now();
    let (mut total_errors, mut total_warnings, mut docs_seen) = (0usize, 0usize, 0u64);

    for fpath in input_files(opts) {
        let src = open_input(fpath)?;
        let fname = src.name().to_owned();
        let fmt = detect_source_format(&src, opts.from, fpath);
        let mut doc_opts = run_opts.clone();
        doc_opts.compile.file_name = &fname;

        match fmt {
            FormatId::Ndjson => {
                let mut reader = into_byte_read(src);
                for_each_input_line(
                    &mut *reader,
                    &fname,
                    true,
                    opts.max_memory,
                    |line_no, bytes| {
                        docs_seen += 1;
                        let chk =
                            match engine.check_sq_doc(script, bytes, FormatId::Json, &doc_opts) {
                                Ok(c) => c,
                                Err(e) => return map_sq_err(e, script).map(Some),
                            };
                        emit_sq_findings(
                            &chk.findings,
                            &fname,
                            (line_no as usize).saturating_sub(1),
                        );
                        total_errors += chk.error_count;
                        total_warnings += chk.warning_count;
                        Ok(None)
                    },
                )?;
            }
            FormatId::Rfc7464 => {
                let bytes = src.read_all_bounded(opts.max_memory)?;
                for seg in bytes
                    .split(|&b| b == 0x1E)
                    .skip(1)
                    .filter(|s| !s.iter().all(u8::is_ascii_whitespace))
                {
                    docs_seen += 1;
                    let chk = match engine.check_sq_doc(script, seg, FormatId::Json, &doc_opts) {
                        Ok(c) => c,
                        Err(e) => return map_sq_err(e, script),
                    };
                    emit_sq_findings(&chk.findings, &fname, 0);
                    total_errors += chk.error_count;
                    total_warnings += chk.warning_count;
                }
            }
            other if other.caps().flags.contains(CapFlags::HAS_CST) => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                if raw.iter().all(u8::is_ascii_whitespace) {
                    return Err(CliError::runtime(format!("stury: {fname}: empty input")));
                }
                docs_seen += 1;
                let chk = match engine.check_sq_doc(script, &raw, other, &doc_opts) {
                    Ok(c) => c,
                    Err(e) => return map_sq_err(e, script),
                };
                emit_sq_findings(&chk.findings, &fname, 0);
                total_errors += chk.error_count;
                total_warnings += chk.warning_count;
            }
            other => {
                return Err(CliError::usage(format!(
                    "stury: check --sq does not support format '{}' (supported: json, jsonc, json5, ndjson, json-seq, yaml, xml)",
                    other.name()
                )));
            }
        }
    }

    if opts.explain_analyze {
        let _ = writeln!(
            io::stderr().lock(),
            "== sq Analyze ==\nroute=jq-vm program_mode=Check inputs={docs_seen} errors={total_errors} warnings={total_warnings} wall_ms={:.3}",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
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
fn normalize_sq_edit_script(script: &str) -> &str {
    let trimmed = script.trim_start();
    if let Some(after) = trimmed.strip_prefix("input")
        && after.starts_with(char::is_whitespace)
    {
        let rest = after.trim_start();
        if let Some(after_upd) = rest.strip_prefix("update")
            && after_upd.trim_start().starts_with('{')
        {
            return rest;
        }
    }
    script
}

#[cfg(all(feature = "lang-sq", feature = "cst"))]
fn run_sq_edit(opts: &CliOptions, script: &str, file_label: &str) -> Result<RunExit, CliError> {
    use stury::lang::sq::SqWrapMode;

    let eff_script = normalize_sq_edit_script(script);
    let lazy_exec = LazyExecutor::new(opts.threads);
    let engine = build_sq_engine(opts, &lazy_exec)?;
    let search_paths = sq_search_paths(opts);
    let search_refs: Vec<&str> = search_paths.iter().map(String::as_str).collect();
    let loader = SqFsLoader;
    let clock = MonotonicClock::new();
    let mut run_opts = make_sq_run_opts(opts, file_label, &search_refs, &loader, &clock);
    run_opts.compile.wrap_mode = SqWrapMode::Edit;

    let compiled = match engine.compile_sq_with_options(eff_script, &run_opts.compile) {
        Ok(c) => c,
        Err(e) => return map_sq_err(e, eff_script),
    };
    emit_sq_warnings(file_label, &compiled.warnings);
    run_sq_edit_body(opts, eff_script, &engine, &run_opts, &compiled)
}

#[cfg(all(feature = "lang-sq", feature = "cst"))]
fn run_sq_edit_body(
    opts: &CliOptions,
    script: &str,
    engine: &QueryEngine,
    run_opts: &stury::ops::query::SqRunOptions<'_>,
    compiled: &stury::lang::sq::CompiledSq,
) -> Result<RunExit, CliError> {
    use stury::ops::edit::EditOptions;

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

    if opts.explain || opts.explain_analyze {
        explain_sq_vm_route("Update", compiled);
        if opts.explain && !opts.explain_analyze {
            return Ok(RunExit::Code(EXIT_OK));
        }
    }

    let t0 = std::time::Instant::now();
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

        let mut doc_opts = run_opts.clone();
        doc_opts.compile.file_name = &fname;
        docs_seen += 1;
        let commit = match engine.update_doc_sq(
            script,
            &raw,
            fmt,
            EditOptions {
                target_format,
                verify: true,
                ..EditOptions::default()
            },
            &doc_opts,
        ) {
            Ok(c) => c,
            Err(e) => return map_sq_err(e, script),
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
            return map_write_err(WriteError::Io(e));
        }
    }

    if opts.explain_analyze {
        let _ = writeln!(
            io::stderr().lock(),
            "== sq Analyze ==\nroute=jq-vm program_mode=Update inputs={docs_seen} dirty={any_dirty} wall_ms={:.3}",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(RunExit::Code(if opts.check && any_dirty {
        EXIT_FALSE_OR_DIRTY
    } else {
        EXIT_OK
    }))
}

#[cfg(not(all(feature = "lang-sq", feature = "cst")))]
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

    if opts.explain_analyze {
        let _ = writeln!(
            io::stderr().lock(),
            "== {} Analyze ==\ndocs={docs_parsed} matched={total_emitted} wall_ms={:.3}",
            opts.lang.name(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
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

    if opts.explain_analyze {
        let _ = writeln!(
            io::stderr().lock(),
            "== peg Analyze ==\nlines={lines_seen} matches={emitted} wall_ms={:.3}",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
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
            #[cfg(feature = "fmt-json")]
            FormatId::Json => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                let popts = stury::formats::json::ParseOptions {
                    max_depth: opts.max_depth.unwrap_or(10_000),
                    ..Default::default()
                };
                stury::formats::json::validate_parallel(&raw, popts, exec, &NeverCancel)
                    .map_err(|e| json_parse_err(&fname, &raw, e.offset as usize, e.kind, false))?;
            }
            #[cfg(feature = "fmt-json")]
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
                    for_each_input_line(
                        &mut *reader,
                        &fname,
                        true,
                        opts.max_memory,
                        |line_no, bytes| {
                            stury::formats::json::validate_with_options(bytes, popts).map_err(
                                |e| json_line_parse_err(&fname, line_no, bytes, e.offset, e.kind),
                            )?;
                            Ok(None)
                        },
                    )?;
                }
            },
            #[cfg(feature = "fmt-json")]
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
            #[cfg(all(feature = "cst", feature = "fmt-json"))]
            FormatId::Jsonc | FormatId::Json5 => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                with_parsed_doc_tape(&raw, fmt, &fname, None, |_| Ok(()))?;
            }
            #[cfg(feature = "fmt-yaml")]
            FormatId::Yaml => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                let sb = stury::model::cst::SourceBuf::from_utf8(raw)
                    .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
                stury::formats::yaml::cst::parse_yaml_cst(sb)
                    .map_err(|e| CliError::runtime(format!("stury: {fname}: YAML error: {e:?}")))?;
            }
            #[cfg(feature = "fmt-xml")]
            FormatId::Xml | FormatId::Html => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                with_parsed_doc_tape(&raw, fmt, &fname, None, |_| Ok(()))?;
            }
            #[cfg(feature = "fmt-csv")]
            FormatId::Csv | FormatId::Tsv => {
                let reader = into_read_at(src, opts.max_memory)?;
                stury::formats::csv::read_csv_read_at_batches(
                    reader,
                    make_csv_opts(opts, fmt),
                    None,
                    Vec::new(),
                    exec,
                    &NeverCancel,
                )
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            }
            #[cfg(feature = "fmt-parquet")]
            FormatId::Parquet => {
                let reader = into_read_at(src, opts.max_memory)?;
                stury::formats::parquet::read_parquet_batches(
                    reader,
                    None,
                    Vec::new(),
                    exec,
                    &NeverCancel,
                )
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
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
fn split_outside_delims(s: &str, delim: u8) -> Vec<&str> {
    let bytes = s.as_bytes();
    let (mut out, mut start, mut i) = (Vec::new(), 0usize, 0usize);
    let (mut in_str, mut esc, mut depth) = (false, false, 0usize);
    while i < bytes.len() {
        let b = bytes[i];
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
                b'"' => in_str = true,
                b'[' | b'(' | b'{' => depth += 1,
                b']' | b')' | b'}' => depth = depth.saturating_sub(1),
                c if c == delim && depth == 0 => {
                    out.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    out.push(&s[start..]);
    out
}

#[cfg(feature = "cst")]
fn split_once_outside_delims(s: &str, delim: u8) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let (mut in_str, mut esc, mut depth) = (false, false, 0usize);
    for (i, &b) in bytes.iter().enumerate() {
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
                b'"' => in_str = true,
                b'[' | b'(' | b'{' => depth += 1,
                b']' | b')' | b'}' => depth = depth.saturating_sub(1),
                c if c == delim && depth == 0 => return Some((&s[..i], &s[i + 1..])),
                _ => {}
            }
        }
    }
    None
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
            i += 1;
            let start = i;
            let (mut in_str, mut esc) = (false, false);
            while i < bytes.len() {
                let b = bytes[i];
                if in_str {
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else if b == b'"' {
                    in_str = true;
                } else if b == b']' {
                    break;
                }
                i += 1;
            }
            if i >= bytes.len() {
                return Err(CliError::compile(
                    "stury: unterminated '[' in edit path",
                    Some(raw),
                    Some(start),
                ));
            }
            let inner = rest[start..i].trim();
            i += 1;
            if inner.starts_with('"') && inner.ends_with('"') && inner.len() >= 2 {
                #[cfg(feature = "fmt-json")]
                let key =
                    match stury::formats::json::build(inner.as_bytes()).map(|t| t.to_scalar(0)) {
                        Ok(ScalarValue::Utf8(k)) => k,
                        _ => {
                            return Err(CliError::compile(
                                format!("stury: invalid string key {inner} in edit path"),
                                Some(raw),
                                Some(start),
                            ));
                        }
                    };
                #[cfg(not(feature = "fmt-json"))]
                let key = String::from(&inner[1..inner.len() - 1]);
                steps.push(OwnedStep::Key(key));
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

#[cfg(all(feature = "cst", feature = "fmt-json"))]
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
        ScalarValue::List(items) => {
            ValueSpec::Array(items.iter().map(scalar_to_value_spec).collect())
        }
        ScalarValue::Struct(fields) => ValueSpec::Object(
            fields
                .iter()
                .map(|(k, v)| (String::from(k.as_ref()), scalar_to_value_spec(v)))
                .collect(),
        ),
        other => ValueSpec::String(format!("{other:?}")),
    }
}

#[cfg(all(feature = "cst", feature = "fmt-json"))]
fn parse_edit_script(script: &str) -> Result<Vec<ParsedEditOp>, CliError> {
    let trimmed = script.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(Vec::new());
    }
    let cerr = |msg: String| CliError::compile(msg, Some(script), Some(0));
    // RFC 6902 JSON Patch array (`[{"op": "replace", "path": "/a", "value": 1}]`).
    if trimmed.starts_with('[')
        && let Ok(tape) = stury::formats::json::build(trimmed.as_bytes())
        && let ScalarValue::List(items) = tape.to_scalar(0)
    {
        let mut ops = Vec::with_capacity(items.len());
        for item in items {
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
                    let unesc = seg.replace("~1", "/").replace("~0", "~");
                    let canonical_idx = unesc == "0"
                        || (!unesc.starts_with('0') && unesc.bytes().all(|b| b.is_ascii_digit()));
                    if canonical_idx && let Ok(idx) = unesc.parse::<usize>() {
                        OwnedStep::KeyOrIndex(unesc, idx)
                    } else {
                        OwnedStep::Key(unesc)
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
                    ops.push(ParsedEditOp::Set {
                        path,
                        value: scalar_to_value_spec(val),
                    });
                }
                "remove" => ops.push(ParsedEditOp::Delete { path }),
                other => return Err(cerr(format!("stury: unsupported JSON patch op '{other}'"))),
            }
        }
        return Ok(ops);
    }

    // Simple pipe-separated jq-style mutation statements: `.a = 1 | del(.b) | rename(.c; "d")`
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
                match stury::formats::json::build(rhs.as_bytes()).map(|t| t.to_scalar(0)) {
                    Ok(ScalarValue::Utf8(k)) => k,
                    _ => {
                        return Err(cerr(format!("stury: invalid string key {rhs} in rename()")));
                    }
                }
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

#[cfg(all(feature = "cst", feature = "fmt-json"))]
pub(crate) fn run_edit(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::ops::edit::{EditOptions, EditSession, EditTarget};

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

    let (mut any_dirty, mut out) = (false, OutWriter::new(opts.unbuffered));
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

        let edit_err =
            |e: stury::ops::edit::EditError| CliError::runtime(format!("stury: {fname}: {e}"));
        let mut session = EditSession::parse_encoded(&raw, None, fmt).map_err(edit_err)?;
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

        let commit = session
            .commit(EditOptions {
                target_format,
                verify: true,
                ..EditOptions::default()
            })
            .map_err(edit_err)?;

        let final_bytes = commit.render_original_encoding();
        let dirty = final_bytes != raw;
        if opts.check {
            any_dirty |= dirty;
        } else if opts.in_place {
            if dirty {
                write_in_place_atomic(fpath.unwrap(), &final_bytes)?;
            }
        } else if let Err(e) = out.write_all(&final_bytes).and_then(|()| out.flush_final()) {
            return map_write_err(WriteError::Io(e));
        }
    }

    Ok(RunExit::Code(if opts.check && any_dirty {
        EXIT_FALSE_OR_DIRTY
    } else {
        EXIT_OK
    }))
}

#[cfg(not(all(feature = "cst", feature = "fmt-json")))]
pub(crate) fn run_edit(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: edit requires the 'cst' and 'fmt-json' features",
    ))
}
