//! Thin CLI execution glue routing `query`, `validate`/`check`, and `edit` directly into
//! `stury` library engines without embedding engine, optimizer, or parser logic.

use std::collections::BTreeMap;
use std::env;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::sync::Arc;

use stury::engine::WriterBatchSink;
use stury::engine::{EngineConfig, EngineError};
use stury::formats::make_batch_writer;
use stury::host::{
    ByteRead, ByteWrite, InlineExecutor, IoError, MonotonicClock, NeverCancel, ReadAt,
};
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags, FormatId};
use stury::model::write::{FormatWriter, WriteError};
use stury::ops::query::{BatchTableSource, QueryEngine, QueryError, QueryOptions, TableSource};

use super::RunExit;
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

fn check_broken_pipe(err: &WriteError) -> Option<RunExit> {
    matches!(err, WriteError::Io(IoError::BrokenPipe)).then_some(RunExit::BrokenPipe)
}

fn map_write_err(err: WriteError) -> Result<RunExit, CliError> {
    if let Some(bp) = check_broken_pipe(&err) {
        return Ok(bp);
    }
    Err(CliError::runtime(format!("stury: {err}")))
}

fn make_csv_opts(opts: &CliOptions, fmt: FormatId) -> stury::formats::csv::CsvOptions {
    let mut c = stury::formats::csv::CsvOptions::default();
    if let Some(d) = opts.delimiter {
        c.delimiter = Some(d);
    } else if fmt == FormatId::Tsv {
        c.delimiter = Some(b'\t');
    }
    if opts.no_header {
        c.has_header = Some(false);
    }
    if opts.ragged {
        c.reject_errors = false;
    }
    c
}

fn resolve_filter(opts: &CliOptions) -> Result<(String, String), CliError> {
    if let Some(ref fpath) = opts.filter_file {
        let src = read_text_file(fpath, opts.max_memory)?;
        return Ok((src, fpath.clone()));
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
    let Some(id) = opts.lang.default_identity() else {
        return Err(CliError::usage(format!(
            "stury: --{} requires a filter/grammar argument",
            opts.lang.name()
        )));
    };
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

fn run_sq(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: default 'sq' language is not enabled in this build; pass --jq, --sql, --jsonpath, --xpath, --css, or --peg",
    ))
}

// ============================================================================
// Zero-DOM JSON `--stream` / `--stream-errors`
// ============================================================================

#[cfg(feature = "fmt-json")]
fn stream_event_to_scalar(ev: &stury::ops::query::StreamEvent) -> ScalarValue {
    use stury::ops::query::StreamEvent;
    match ev {
        StreamEvent::Leaf { path, value } => {
            let p = ScalarValue::List(path.iter().map(|s| s.to_scalar()).collect());
            ScalarValue::List(vec![p, value.clone()])
        }
        StreamEvent::Close { path } => {
            let p = ScalarValue::List(path.iter().map(|s| s.to_scalar()).collect());
            ScalarValue::List(vec![p])
        }
        StreamEvent::Error { message, path } => {
            let p = ScalarValue::List(path.iter().map(|s| s.to_scalar()).collect());
            ScalarValue::List(vec![ScalarValue::Utf8(message.clone()), p])
        }
    }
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

    let files: Vec<Option<&str>> = if opts.files.is_empty() {
        vec![None]
    } else {
        opts.files.iter().map(|s| Some(s.as_str())).collect()
    };

    // Optional jq filter applied to stream events.
    #[cfg(feature = "lang-jq")]
    let jq_prog = if let Some(ref f) = opts.filter
        && f != "."
    {
        let compiled = stury::lang::jq::compile_jq(f)
            .map_err(|e| CliError::compile(format!("{e}"), Some(f), Some(e.offset)))?;
        Some(compiled)
    } else {
        None
    };

    let mut valid_events = 0u64;
    let mut error_events = 0u64;
    let mut emitted = 0u64;
    let mut last_truthy: Option<bool> = None;
    let mut broken_pipe = false;
    let mut write_err: Option<CliError> = None;

    for fpath in files {
        let src = open_input(fpath)?;
        let bytes = src.read_all_bounded(opts.max_memory)?;
        let res = stream_json_zero_dom(&bytes, cfg, |ev| {
            match &ev {
                StreamEvent::Error { .. } => error_events += 1,
                _ => valid_events += 1,
            }
            let sc = stream_event_to_scalar(&ev);
            #[cfg(feature = "lang-jq")]
            if let Some(ref compiled) = jq_prog {
                let engine = make_query_engine(opts);
                let mut store = stury::engine::vm::VmStore::new(b"");
                let h = store.from_scalar(&sc);
                let mut session = stury::engine::vm::JqSession::new(&compiled.program);
                let mut hooks = stury::engine::vm::JqRuntimeHooks::default();
                let mut fmt = super::render::HandleFormatter::new(out_fmt, wopts.clone())
                    .map_err(|e| CliError::usage(format!("stury: {e}")))
                    .ok();
                let Some(ref mut fmt) = fmt else {
                    return false;
                };
                let jcfg = make_jq_run_config(opts);
                let outcome = engine.eval_jq_stream(
                    &mut session,
                    h,
                    &mut store,
                    jcfg,
                    &mut hooks,
                    64,
                    |vh, st| fmt.emit(vh, st, &mut out),
                );
                emitted += outcome.emitted;
                if outcome.last_truthy.is_some() {
                    last_truthy = outcome.last_truthy;
                }
                if outcome.broken_pipe {
                    broken_pipe = true;
                    return false;
                }
                if let Some(err) = outcome.error {
                    write_err = Some(CliError::runtime(format!("{err}")));
                    return false;
                }
                return true;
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
        if let Some(err) = write_err {
            return Err(err);
        }
        if let Err(msg) = res {
            return Err(CliError::runtime(format!("stury: parse error: {msg}")));
        }
    }

    if let Err(e) = out.flush_final() {
        return map_write_err(WriteError::Io(e));
    }
    if opts.stream_errors && error_events > 0 && valid_events == 0 {
        return Ok(RunExit::Code(EXIT_RUNTIME));
    }
    if opts.exit_status {
        return Ok(RunExit::Code(match last_truthy {
            None if emitted == 0 => EXIT_NO_OUTPUT,
            Some(false) => EXIT_FALSE_OR_DIRTY,
            _ => EXIT_OK,
        }));
    }
    Ok(RunExit::Code(EXIT_OK))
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

#[cfg(feature = "lang-jq")]
fn parse_json_values_to_scalars(
    bytes: &[u8],
    src_name: &str,
    usage_err: bool,
) -> Result<Vec<ScalarValue>, CliError> {
    let body = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let mut pos = 0usize;
    let mut out = Vec::new();
    let popts = stury::formats::json::ParseOptions {
        max_depth: 10_000,
        allow_bom: false,
        allow_trailing: true,
    };
    while pos < body.len() {
        while pos < body.len() && body[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= body.len() {
            break;
        }
        let slice = &body[pos..];
        let tape = stury::formats::json::build_with_options(slice, popts).map_err(|e| {
            let abs = pos + e.offset as usize;
            let (l, c) = line_col(body, abs);
            let msg = format!("stury: {src_name}:{l}:{c}: parse error: {:?}", e.kind);
            if usage_err {
                CliError::usage(msg)
            } else {
                CliError::parse_with_snippet(msg, body, abs)
            }
        })?;
        out.push(tape.to_scalar(0));
        let adv = (tape.root_close() as usize).max(1);
        pos = pos.saturating_add(adv);
    }
    Ok(out)
}

#[cfg(feature = "lang-jq")]
fn build_jq_bindings(
    opts: &CliOptions,
) -> Result<(BTreeMap<String, ScalarValue>, Vec<String>), CliError> {
    let mut vars: BTreeMap<String, ScalarValue> = BTreeMap::new();
    let mut named_fields: Vec<(Box<str>, ScalarValue)> = Vec::new();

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
            ArgBinding::RawFile(k, path) => {
                let text = read_text_file(path, opts.max_memory)?;
                (k.clone(), ScalarValue::Utf8(text))
            }
            ArgBinding::SlurpFile(k, path) => {
                let text = read_text_file(path, opts.max_memory)?;
                let vals = parse_json_values_to_scalars(text.as_bytes(), path, true)?;
                (k.clone(), ScalarValue::List(vals))
            }
        };
        if let Some(slot) = named_fields.iter_mut().find(|(n, _)| n.as_ref() == name) {
            slot.1 = val.clone();
        } else {
            named_fields.push((name.clone().into_boxed_str(), val.clone()));
        }
        vars.insert(name, val);
    }

    let mut pos_vals: Vec<ScalarValue> = Vec::new();
    for s in &opts.positional_args {
        pos_vals.push(ScalarValue::Utf8(s.clone()));
    }
    for raw in &opts.positional_jsonargs {
        let mut vals = parse_json_values_to_scalars(raw.as_bytes(), "--jsonargs", true)?;
        if vals.len() != 1 {
            return Err(CliError::usage(format!(
                "stury: --jsonargs: invalid JSON value '{raw}'"
            )));
        }
        pos_vals.push(vals.remove(0));
    }

    let args_obj = ScalarValue::Struct(vec![
        (Box::from("positional"), ScalarValue::List(pos_vals)),
        (Box::from("named"), ScalarValue::Struct(named_fields)),
    ]);
    vars.insert(String::from("ARGS"), args_obj);

    let names: Vec<String> = vars.keys().cloned().collect();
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
        let batches = tbl
            .scan(None, &[], &InlineExecutor, &NeverCancel)
            .map_err(|e| CliError::runtime(format!("stury: --with {}: {e}", w.name)))?;
        let schema = tbl.table_schema();
        let mut rows = Vec::new();
        for b in &batches {
            for r in 0..b.len() {
                let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                let fields: Vec<(Box<str>, ScalarValue)> = b
                    .columns
                    .iter()
                    .enumerate()
                    .map(|(ci, c)| {
                        let k = schema
                            .columns
                            .get(ci)
                            .map_or_else(|| format!("col_{ci}"), |cd| cd.name.clone());
                        (k.into_boxed_str(), c.slice_row_typed_scalar(phys))
                    })
                    .collect();
                rows.push(ScalarValue::Struct(fields));
            }
        }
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
        if opts.explain && !opts.explain_analyze {
            return Ok(RunExit::Code(EXIT_OK));
        }
    }

    let (out_fmt, wopts) = build_write_options(opts);
    let mut out = OutWriter::new(opts.unbuffered);
    let run_cfg = make_jq_run_config(opts);
    let clock = MonotonicClock::new();

    #[cfg(feature = "fmt-json")]
    if !opts.null_input
        && !opts.raw_input
        && !opts.slurp
        && opts.files.len() == 1
        && compiled
            .hybrid
            .as_ref()
            .is_some_and(|h| !h.prefix.iterates_root && h.residual_tail.is_none())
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
        if let Ok(InputSource::Random { reader, name, len }) = open_input(fpath) {
            let head = peek_read_at(reader.as_ref(), 8192).unwrap_or_default();
            if detect_format(opts.from, fpath, &head) == FormatId::Ndjson
                && let Ok(tbl) =
                    stury::ops::query::NdjsonTableSource::from_read_at(Arc::clone(&reader))
            {
                let exec = lazy_exec.select(Some(len));
                let hybrid_eng = make_query_engine(opts).with_primary(Arc::new(tbl));
                match hybrid_eng.query_jq_table_into_json(
                    &compiled,
                    run_cfg,
                    exec,
                    &NeverCancel,
                    &clock,
                    &mut out,
                ) {
                    Ok(outcome) => {
                        if outcome.broken_pipe {
                            return Ok(RunExit::BrokenPipe);
                        }
                        if outcome.halted {
                            if let Some(err) = outcome.error
                                && !err.message.is_empty()
                            {
                                let mut stderr = io::stderr().lock();
                                let _ = writeln!(stderr, "{err}");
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
                    Err(QueryError::Engine(EngineError::Source(_))) => {}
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

    let needs_env = compiled.program.globals.iter().any(|g| g == "ENV");
    let env_map: BTreeMap<String, String> = if needs_env {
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

    let mut total_emitted = 0u64;
    let mut last_truthy: Option<bool> = None;

    let mut run_one_handle = |h: ValueHandle,
                              store: &mut VmStore<'_>,
                              filename: Option<&str>,
                              doc_idx: i64,
                              file_idx: i64,
                              line_no: i64,
                              extra_inputs: Vec<ValueHandle>|
     -> Result<Option<RunExit>, CliError> {
        let mut session = JqSession::new(&compiled.program);
        let mut vars_h = BTreeMap::new();
        for (k, v) in &bound_vars {
            vars_h.insert(k.clone(), store.from_scalar(v));
        }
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
            return Ok(Some(RunExit::BrokenPipe));
        }
        if outcome.halted {
            if let Some(err) = outcome.error
                && !err.message.is_empty()
            {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "{err}");
            }
            let _ = out.flush_final();
            return Ok(Some(RunExit::Code(outcome.exit_code as u8)));
        }
        if let Some(err) = outcome.error {
            let _ = out.flush_final();
            return Err(CliError::with_code(err.exit_code as u8, format!("{err}")));
        }
        Ok(None)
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
        if let Some(exit) =
            run_one_handle(ValueHandle::NULL, &mut store, None, 0, 0, 1, Vec::new())?
        {
            return Ok(exit);
        }
    } else if uses_inputs {
        let file_list: Vec<Option<&str>> = if opts.files.is_empty() {
            vec![None]
        } else {
            opts.files.iter().map(|s| Some(s.as_str())).collect()
        };
        let first_name = file_list.first().copied().flatten().unwrap_or("<stdin>");
        let mut all_vals: Vec<ScalarValue> = Vec::new();
        if opts.raw_input {
            for fpath in &file_list {
                let src = open_input(*fpath)?;
                let raw = src.read_all_bounded(opts.max_memory)?;
                let text = String::from_utf8_lossy(&raw);
                for line in text.lines() {
                    all_vals.push(ScalarValue::Utf8(String::from(line)));
                }
            }
        } else {
            for fpath in &file_list {
                collect_input_as_scalars(*fpath, opts, &lazy_exec, &mut all_vals)?;
            }
        }
        let mut store = VmStore::new(b"");
        let (first_h, extra): (ValueHandle, Vec<ValueHandle>) = if opts.null_input {
            let ex = all_vals.iter().map(|v| store.from_scalar(v)).collect();
            (ValueHandle::NULL, ex)
        } else if let Some((first, rest)) = all_vals.split_first() {
            let fh = store.from_scalar(first);
            let ex = rest.iter().map(|v| store.from_scalar(v)).collect();
            (fh, ex)
        } else {
            (ValueHandle::NULL, Vec::new())
        };
        if (opts.null_input || !all_vals.is_empty())
            && let Some(exit) =
                run_one_handle(first_h, &mut store, Some(first_name), 0, 0, 1, extra)?
        {
            return Ok(exit);
        }
    } else {
        let file_list: Vec<Option<&str>> = if opts.files.is_empty() {
            vec![None]
        } else {
            opts.files.iter().map(|s| Some(s.as_str())).collect()
        };

        if opts.raw_input && opts.slurp {
            let mut all_text = String::new();
            let first_name = file_list.first().copied().flatten().unwrap_or("<stdin>");
            for fpath in &file_list {
                let src = open_input(*fpath)?;
                let bytes = src.read_all_bounded(opts.max_memory)?;
                all_text.push_str(&String::from_utf8_lossy(&bytes));
            }
            let mut store = VmStore::new(b"");
            let h = store.alloc_owned_str(all_text.as_bytes());
            if let Some(exit) =
                run_one_handle(h, &mut store, Some(first_name), 0, 0, 1, Vec::new())?
            {
                return Ok(exit);
            }
        } else if opts.raw_input {
            let mut doc_idx = 0i64;
            for (fidx, fpath) in file_list.iter().enumerate() {
                let src = open_input(*fpath)?;
                let fname = src.name().to_owned();
                let mut reader: Box<dyn ByteRead> = match src {
                    InputSource::Random { reader, .. } => {
                        Box::new(stury::host::ReadAtByteRead::new(reader))
                    }
                    InputSource::Stream { reader, .. } => reader,
                };
                let mut br = BufReader::new(ByteReadStd(&mut *reader));
                let mut line = String::new();
                let mut line_no = 0i64;
                loop {
                    line.clear();
                    let n = br
                        .read_line(&mut line)
                        .map_err(|e| CliError::usage(format!("stury: {fname}: {e}")))?;
                    if n == 0 {
                        break;
                    }
                    line_no += 1;
                    if line.ends_with('\n') {
                        line.pop();
                        if line.ends_with('\r') {
                            line.pop();
                        }
                    }
                    let mut store = VmStore::new(b"");
                    let h = store.alloc_owned_str(line.as_bytes());
                    if let Some(exit) = run_one_handle(
                        h,
                        &mut store,
                        Some(&fname),
                        doc_idx,
                        fidx as i64,
                        line_no,
                        Vec::new(),
                    )? {
                        return Ok(exit);
                    }
                    doc_idx += 1;
                }
            }
        } else if opts.slurp {
            let mut slurped: Vec<ScalarValue> = Vec::new();
            let first_name = file_list.first().copied().flatten().unwrap_or("<stdin>");
            for fpath in &file_list {
                collect_input_as_scalars(*fpath, opts, &lazy_exec, &mut slurped)?;
            }
            let mut store = VmStore::new(b"");
            let h = store.from_scalar(&ScalarValue::List(slurped));
            if let Some(exit) =
                run_one_handle(h, &mut store, Some(first_name), 0, 0, 1, Vec::new())?
            {
                return Ok(exit);
            }
        } else {
            let mut doc_idx = 0i64;
            for (fidx, fpath) in file_list.iter().enumerate() {
                let src = open_input(*fpath)?;
                let fname = src.name().to_owned();
                let fmt = match &src {
                    InputSource::Random { reader, .. } => {
                        let head = peek_read_at(reader.as_ref(), 8192).unwrap_or_default();
                        detect_format(opts.from, *fpath, &head)
                    }
                    InputSource::Stream { .. } => opts
                        .from
                        .unwrap_or_else(|| detect_format(None, *fpath, &[])),
                };
                match fmt {
                    FormatId::Ndjson => {
                        let mut reader: Box<dyn ByteRead> = match src {
                            InputSource::Random { reader, .. } => {
                                Box::new(stury::host::ReadAtByteRead::new(reader))
                            }
                            InputSource::Stream { reader, .. } => reader,
                        };
                        let mut br = BufReader::new(ByteReadStd(&mut *reader));
                        let mut line = String::new();
                        let mut line_no = 0i64;
                        let popts = stury::formats::json::ParseOptions {
                            max_depth: opts.max_depth.unwrap_or(10_000),
                            allow_bom: false,
                            allow_trailing: false,
                        };
                        loop {
                            line.clear();
                            let n = br
                                .read_line(&mut line)
                                .map_err(|e| CliError::usage(format!("stury: {fname}: {e}")))?;
                            if n == 0 {
                                break;
                            }
                            line_no += 1;
                            let bytes = if line_no == 1 {
                                line.as_bytes()
                                    .strip_prefix(&[0xEF, 0xBB, 0xBF])
                                    .unwrap_or(line.as_bytes())
                            } else {
                                line.as_bytes()
                            };
                            if bytes.iter().all(u8::is_ascii_whitespace) {
                                continue;
                            }
                            let tape = stury::formats::json::build_with_options(bytes, popts)
                                .map_err(|e| {
                                    CliError::parse_with_snippet(
                                        format!(
                                            "stury: {fname}:{line_no}:{}: parse error: {:?}",
                                            e.offset + 1,
                                            e.kind
                                        ),
                                        bytes,
                                        e.offset as usize,
                                    )
                                })?;
                            let mut store = VmStore::new(bytes);
                            let tid = store.attach_tape(&tape);
                            if let Some(exit) = run_one_handle(
                                ValueHandle::from_tree_node(tid, 0),
                                &mut store,
                                Some(&fname),
                                doc_idx,
                                fidx as i64,
                                line_no,
                                Vec::new(),
                            )? {
                                return Ok(exit);
                            }
                            doc_idx += 1;
                        }
                    }
                    FormatId::Rfc7464 => {
                        let bytes = src.read_all_bounded(opts.max_memory)?;
                        let popts = stury::formats::json::ParseOptions {
                            max_depth: opts.max_depth.unwrap_or(10_000),
                            allow_bom: false,
                            allow_trailing: false,
                        };
                        for seg in bytes.split(|&b| b == 0x1E) {
                            if seg.iter().all(u8::is_ascii_whitespace) {
                                continue;
                            }
                            match stury::formats::json::build_with_options(seg, popts) {
                                Ok(tape) => {
                                    let mut store = VmStore::new(seg);
                                    let tid = store.attach_tape(&tape);
                                    if let Some(exit) = run_one_handle(
                                        ValueHandle::from_tree_node(tid, 0),
                                        &mut store,
                                        Some(&fname),
                                        doc_idx,
                                        fidx as i64,
                                        doc_idx + 1,
                                        Vec::new(),
                                    )? {
                                        return Ok(exit);
                                    }
                                    doc_idx += 1;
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
                        let tbl = table_source_from_input(src, fmt, opts, &lazy_exec)?;
                        let exec = lazy_exec.select(None);
                        let batches = tbl
                            .scan(None, &[], exec, &NeverCancel)
                            .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
                        let schema = tbl.table_schema();
                        for b in &batches {
                            for r in 0..b.len() {
                                let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                                let mut store = VmStore::new(b"");
                                let entries = b
                                    .columns
                                    .iter()
                                    .enumerate()
                                    .map(|(ci, c)| {
                                        let k = schema.columns.get(ci).map_or_else(
                                            || format!("col_{ci}"),
                                            |cd| cd.name.clone(),
                                        );
                                        (
                                            store.alloc_owned_str(k.as_bytes()),
                                            store.from_column_row(c, phys),
                                        )
                                    })
                                    .collect();
                                let row_h = store.alloc_object(entries);
                                if let Some(exit) = run_one_handle(
                                    row_h,
                                    &mut store,
                                    Some(&fname),
                                    doc_idx,
                                    fidx as i64,
                                    doc_idx + 1,
                                    Vec::new(),
                                )? {
                                    return Ok(exit);
                                }
                                doc_idx += 1;
                            }
                        }
                    }
                    FormatId::Json => {
                        let raw = src.read_all_bounded(opts.max_memory)?;
                        let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
                        let popts = stury::formats::json::ParseOptions {
                            max_depth: opts.max_depth.unwrap_or(10_000),
                            allow_bom: false,
                            allow_trailing: true,
                        };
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
                                .map_err(|e| {
                                    let abs = pos + e.offset as usize;
                                    let (l, c) = line_col(body, abs);
                                    CliError::parse_with_snippet(
                                        format!(
                                            "stury: {fname}:{l}:{c}: parse error: {:?}",
                                            e.kind
                                        ),
                                        body,
                                        abs,
                                    )
                                })?;
                            let adv = (tape.root_close() as usize).max(1);
                            let (l, _) = line_col(body, pos);
                            let mut store = VmStore::new(slice);
                            let tid = store.attach_tape(&tape);
                            if let Some(exit) = run_one_handle(
                                ValueHandle::from_tree_node(tid, 0),
                                &mut store,
                                Some(&fname),
                                doc_idx,
                                fidx as i64,
                                l as i64,
                                Vec::new(),
                            )? {
                                return Ok(exit);
                            }
                            doc_idx += 1;
                            pos = pos.saturating_add(adv);
                        }
                    }
                    other => {
                        let raw = src.read_all_bounded(opts.max_memory)?;
                        let scalars = parse_non_json_doc_scalars(&raw, other, &fname)?;
                        for sc in scalars {
                            let mut store = VmStore::new(b"");
                            let h = store.from_scalar(&sc);
                            if let Some(exit) = run_one_handle(
                                h,
                                &mut store,
                                Some(&fname),
                                doc_idx,
                                fidx as i64,
                                doc_idx + 1,
                                Vec::new(),
                            )? {
                                return Ok(exit);
                            }
                            doc_idx += 1;
                        }
                    }
                }
            }
        }
    }

    if let Err(e) = out.flush_final() {
        return map_write_err(WriteError::Io(e));
    }

    if opts.exit_status {
        return Ok(RunExit::Code(match last_truthy {
            None if total_emitted == 0 => EXIT_NO_OUTPUT,
            Some(false) => EXIT_FALSE_OR_DIRTY,
            _ => EXIT_OK,
        }));
    }
    Ok(RunExit::Code(EXIT_OK))
}

#[cfg(not(feature = "lang-jq"))]
fn run_jq(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: --jq requires the 'lang-jq' feature",
    ))
}

#[cfg(feature = "lang-jq")]
fn collect_input_as_scalars(
    fpath: Option<&str>,
    opts: &CliOptions,
    lazy_exec: &LazyExecutor,
    out: &mut Vec<ScalarValue>,
) -> Result<(), CliError> {
    let src = open_input(fpath)?;
    let fname = src.name().to_owned();
    let fmt = match &src {
        InputSource::Random { reader, .. } => {
            let head = peek_read_at(reader.as_ref(), 8192).unwrap_or_default();
            detect_format(opts.from, fpath, &head)
        }
        InputSource::Stream { .. } => opts.from.unwrap_or_else(|| detect_format(None, fpath, &[])),
    };
    match fmt {
        FormatId::Json | FormatId::Ndjson => {
            let bytes = src.read_all_bounded(opts.max_memory)?;
            let vals = parse_json_values_to_scalars(&bytes, &fname, false)?;
            out.extend(vals);
        }
        FormatId::Rfc7464 => {
            let bytes = src.read_all_bounded(opts.max_memory)?;
            for seg in bytes.split(|&b| b == 0x1E) {
                if seg.iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                if let Ok(vals) = parse_json_values_to_scalars(seg, &fname, false) {
                    out.extend(vals);
                }
            }
        }
        FormatId::Csv | FormatId::Tsv | FormatId::Parquet => {
            let tbl = table_source_from_input(src, fmt, opts, lazy_exec)?;
            let batches = tbl
                .scan(None, &[], lazy_exec.select(None), &NeverCancel)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            let schema = tbl.table_schema();
            for b in &batches {
                for r in 0..b.len() {
                    let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    let fields: Vec<(Box<str>, ScalarValue)> = b
                        .columns
                        .iter()
                        .enumerate()
                        .map(|(ci, c)| {
                            let k = schema
                                .columns
                                .get(ci)
                                .map_or_else(|| format!("col_{ci}"), |cd| cd.name.clone());
                            (k.into_boxed_str(), c.slice_row_typed_scalar(phys))
                        })
                        .collect();
                    out.push(ScalarValue::Struct(fields));
                }
            }
        }
        other => {
            let raw = src.read_all_bounded(opts.max_memory)?;
            out.extend(parse_non_json_doc_scalars(&raw, other, &fname)?);
        }
    }
    Ok(())
}

fn parse_non_json_doc_scalars(
    raw: &[u8],
    fmt: FormatId,
    fname: &str,
) -> Result<Vec<ScalarValue>, CliError> {
    match fmt {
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
            Ok(vec![tape.to_scalar(0)])
        }
        #[cfg(feature = "fmt-yaml")]
        FormatId::Yaml => {
            let sb = stury::model::cst::SourceBuf::from_utf8(raw.to_vec())
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            let tree = stury::formats::yaml::cst::parse_yaml_cst(sb)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e:?}")))?;
            let (tape, _, _) = stury::formats::yaml::cst::project_yaml_tape(&tree)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e:?}")))?;
            Ok(vec![tape.to_scalar(0)])
        }
        #[cfg(feature = "fmt-xml")]
        FormatId::Xml => {
            let (tape, _) = stury::formats::xml::parse_xml_to_tape(raw)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e:?}")))?;
            Ok(vec![tape.to_scalar(0)])
        }
        _ => Err(CliError::usage(format!(
            "stury: unsupported input format '{}'",
            fmt.name()
        ))),
    }
}

// ============================================================================
// SQL Execution (strictly streaming via `execute_into_sink` + `WriterBatchSink`)
// ============================================================================

fn load_table_source(
    path: &str,
    explicit_fmt: Option<FormatId>,
    opts: &CliOptions,
    lazy_exec: &LazyExecutor,
) -> Result<Arc<dyn TableSource>, CliError> {
    let src = open_input(Some(path))?;
    let fmt = match &src {
        InputSource::Random { reader, .. } => {
            let head = peek_read_at(reader.as_ref(), 8192).unwrap_or_default();
            detect_format(explicit_fmt, Some(path), &head)
        }
        InputSource::Stream { .. } => {
            explicit_fmt.unwrap_or_else(|| detect_format(None, Some(path), &[]))
        }
    };
    table_source_from_input(src, fmt, opts, lazy_exec)
}

fn table_source_from_input(
    src: InputSource,
    fmt: FormatId,
    opts: &CliOptions,
    _lazy_exec: &LazyExecutor,
) -> Result<Arc<dyn TableSource>, CliError> {
    let fname = src.name().to_owned();
    match fmt {
        #[cfg(feature = "fmt-parquet")]
        FormatId::Parquet => {
            let reader: Arc<dyn ReadAt> = match src {
                InputSource::Random { reader, .. } => reader,
                InputSource::Stream { .. } => {
                    let bytes = src.read_all_bounded(opts.max_memory)?;
                    Arc::new(stury::host::OwnedReadAt::from_vec(bytes))
                }
            };
            let p = stury::ops::query::ParquetTableSource::from_read_at(reader)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(p))
        }
        #[cfg(feature = "fmt-csv")]
        FormatId::Csv | FormatId::Tsv => {
            let copts = make_csv_opts(opts, fmt);
            let reader: Arc<dyn ReadAt> = match src {
                InputSource::Random { reader, .. } => reader,
                InputSource::Stream { .. } => {
                    let bytes = src.read_all_bounded(opts.max_memory)?;
                    Arc::new(stury::host::OwnedReadAt::from_vec(bytes))
                }
            };
            let c = stury::ops::query::CsvTableSource::from_read_at_with_options(reader, copts)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(c))
        }
        #[cfg(feature = "fmt-json")]
        FormatId::Ndjson => {
            let reader: Arc<dyn ReadAt> = match src {
                InputSource::Random { reader, .. } => reader,
                InputSource::Stream { .. } => {
                    let bytes = src.read_all_bounded(opts.max_memory)?;
                    Arc::new(stury::host::OwnedReadAt::from_vec(bytes))
                }
            };
            let n = stury::ops::query::NdjsonTableSource::from_read_at(reader)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(n))
        }
        #[cfg(feature = "fmt-json")]
        FormatId::Json => {
            let raw = src.read_all_bounded(opts.max_memory)?;
            let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
            let tape = stury::formats::json::build(body).map_err(|e| {
                let (l, c) = line_col(body, e.offset as usize);
                CliError::parse_with_snippet(
                    format!("stury: {fname}:{l}:{c}: parse error: {:?}", e.kind),
                    body,
                    e.offset as usize,
                )
            })?;
            let b = BatchTableSource::from_tree_tape(&tape)
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(b))
        }
        other => {
            let raw = src.read_all_bounded(opts.max_memory)?;
            let scalars = parse_non_json_doc_scalars(&raw, other, &fname)?;
            let first = scalars.into_iter().next().unwrap_or(ScalarValue::Null);
            let schema =
                stury::lang::sql::TableSchema::from_pairs([("value", first.logical_type())]);
            let b = BatchTableSource::from_rows(schema, &[vec![first]])
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            Ok(Arc::new(b))
        }
    }
}

fn run_sql(opts: &CliOptions) -> Result<RunExit, CliError> {
    let (sql, _) = resolve_filter(opts)?;
    let mut engine = make_query_engine(opts);
    let lazy_exec = LazyExecutor::new(opts.threads);

    // Bind --arg / --argjson as SQL $params.
    for b in &opts.bindings {
        match b {
            ArgBinding::Str(k, v) => engine = engine.with_param(k, ScalarValue::Utf8(v.clone())),
            ArgBinding::Json(k, raw) => {
                let tape = stury::formats::json::build(raw.as_bytes()).map_err(|e| {
                    CliError::usage(format!("stury: --argjson {k}: invalid JSON ({e})"))
                })?;
                engine = engine.with_param(k, tape.to_scalar(0));
            }
            ArgBinding::RawFile(k, path) => {
                let text = read_text_file(path, opts.max_memory)?;
                engine = engine.with_param(k, ScalarValue::Utf8(text));
            }
            ArgBinding::SlurpFile(k, path) => {
                let text = read_text_file(path, opts.max_memory)?;
                let tape = stury::formats::json::build(text.as_bytes()).map_err(|e| {
                    CliError::usage(format!("stury: --slurpfile {k}: invalid JSON ({e})"))
                })?;
                engine = engine.with_param(k, tape.to_scalar(0));
            }
        }
    }

    let mut primary_len: Option<u64> = None;
    if !opts.null_input {
        if let Some(first) = opts.files.first() {
            let src = open_input(Some(first))?;
            primary_len = src.byte_len();
            let fmt = match &src {
                InputSource::Random { reader, .. } => {
                    let head = peek_read_at(reader.as_ref(), 8192).unwrap_or_default();
                    detect_format(opts.from, Some(first), &head)
                }
                InputSource::Stream { .. } => opts
                    .from
                    .unwrap_or_else(|| detect_format(None, Some(first), &[])),
            };
            let tbl = table_source_from_input(src, fmt, opts, &lazy_exec)?;
            engine = engine.with_primary(tbl);
        } else if !io::stdin().is_terminal() {
            let src = open_input(None)?;
            let bytes = src.read_all_bounded(opts.max_memory)?;
            if !bytes.is_empty() {
                let fmt = detect_format(opts.from, None, &bytes[..bytes.len().min(8192)]);
                let owned_src = InputSource::Random {
                    len: bytes.len() as u64,
                    reader: Arc::new(stury::host::OwnedReadAt::from_vec(bytes)),
                    name: String::from("<stdin>"),
                };
                primary_len = owned_src.byte_len();
                let tbl = table_source_from_input(owned_src, fmt, opts, &lazy_exec)?;
                engine = engine.with_primary(tbl);
            }
        }
    }

    for w in &opts.with_tables {
        let tbl = load_table_source(&w.path, w.format, opts, &lazy_exec)?;
        engine = engine.with_table(&w.name, tbl);
    }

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
    let out = OutWriter::new(opts.unbuffered);
    let mut sink = WriterBatchSink::new(
        writer,
        out,
        plan.output_names.clone(),
        plan.output_schema.clone(),
    );

    let exec = lazy_exec.select(primary_len);
    let clock = MonotonicClock::new();
    let res = match engine.execute_into_sink(&plan, exec, &NeverCancel, &clock, &mut sink) {
        Ok(r) => r,
        Err(QueryError::Engine(EngineError::Io(IoError::BrokenPipe))) => {
            return Ok(RunExit::BrokenPipe);
        }
        Err(e) => return Err(CliError::runtime(format!("stury: {e}"))),
    };

    if opts.explain_analyze {
        let _ = writeln!(io::stderr().lock(), "{}", res.format_explain_analyze(&plan));
    }
    if opts.exit_status && sink.rows_written() == 0 {
        return Ok(RunExit::Code(EXIT_NO_OUTPUT));
    }
    Ok(RunExit::Code(EXIT_OK))
}

// ============================================================================
// Navigation Languages (`--jsonpath`, `--xpath`, `--css`)
// ============================================================================

#[cfg(all(feature = "engine-nav", feature = "lang-nav"))]
fn run_nav(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::engine::nav::{NavOptions, eval_plan};

    let (query, _) = resolve_filter(opts)?;
    let plan = match opts.lang {
        QueryLang::JsonPath => stury::lang::jsonpath::compile(&query),
        QueryLang::XPath => {
            let xopts = stury::lang::xpath::XPathOptions {
                namespaces: opts.xpath_ns.clone(),
                max_depth: opts
                    .max_depth
                    .unwrap_or(stury::lang::DEFAULT_MAX_QUERY_DEPTH),
            };
            stury::lang::xpath::compile_with_options(&query, &xopts)
        }
        QueryLang::Css => {
            let copts = stury::lang::css::CssOptions {
                namespaces: opts.xpath_ns.clone(),
                max_depth: opts
                    .max_depth
                    .unwrap_or(stury::lang::DEFAULT_MAX_QUERY_DEPTH),
                ..stury::lang::css::CssOptions::default()
            };
            stury::lang::css::compile_with_options(&query, &copts)
        }
        _ => unreachable!(),
    }
    .map_err(|e| {
        CliError::compile(
            format!("stury: {} error: {e}", opts.lang.name()),
            Some(&query),
            Some(e.offset),
        )
    })?;

    if opts.explain && !opts.explain_analyze {
        let _ = writeln!(
            io::stderr().lock(),
            "== {} NavPlan ==\nops={} suffix={:?}",
            opts.lang.name(),
            plan.ops.len(),
            plan.display_suffix
        );
        return Ok(RunExit::Code(EXIT_OK));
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

    let files: Vec<Option<&str>> = if opts.files.is_empty() {
        vec![None]
    } else {
        opts.files.iter().map(|s| Some(s.as_str())).collect()
    };

    let mut total_emitted = 0u64;
    let mut last_truthy = None;

    for fpath in files {
        let src = open_input(fpath)?;
        let fname = src.name().to_owned();
        let raw = src.read_all_bounded(opts.max_memory)?;
        let fmt = detect_format(opts.from, fpath, &raw[..raw.len().min(8192)]);

        let res = match fmt {
            #[cfg(feature = "fmt-xml")]
            FormatId::Xml | FormatId::Html => {
                let (tape, _) = stury::formats::xml::parse_xml_to_tape(&raw).map_err(|e| {
                    CliError::runtime(format!("stury: {fname}: XML parse error: {e:?}"))
                })?;
                let nav_res = eval_plan(&tape, &plan, &nav_opts)
                    .map_err(|e| CliError::runtime(format!("stury: {e}")))?;
                super::render::write_nav_result(&nav_res, &tape, out_fmt, &wopts, &mut out)
            }
            #[cfg(feature = "fmt-json")]
            FormatId::Json => {
                let body = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
                let tape = stury::formats::json::build(body).map_err(|e| {
                    let (l, c) = line_col(body, e.offset as usize);
                    CliError::parse_with_snippet(
                        format!("stury: {fname}:{l}:{c}: parse error: {:?}", e.kind),
                        body,
                        e.offset as usize,
                    )
                })?;
                let nav_res = eval_plan(&tape, &plan, &nav_opts)
                    .map_err(|e| CliError::runtime(format!("stury: {e}")))?;
                super::render::write_nav_result(&nav_res, &tape, out_fmt, &wopts, &mut out)
            }
            #[cfg(feature = "fmt-yaml")]
            FormatId::Yaml => {
                let sb = stury::model::cst::SourceBuf::from_utf8(raw)
                    .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
                let tree = stury::formats::yaml::cst::parse_yaml_cst(sb)
                    .map_err(|e| CliError::runtime(format!("stury: {fname}: {e:?}")))?;
                let (tape, _, _) = stury::formats::yaml::cst::project_yaml_tape(&tree)
                    .map_err(|e| CliError::runtime(format!("stury: {fname}: {e:?}")))?;
                let nav_res = eval_plan(&tape, &plan, &nav_opts)
                    .map_err(|e| CliError::runtime(format!("stury: {e}")))?;
                super::render::write_nav_result(&nav_res, &tape, out_fmt, &wopts, &mut out)
            }
            _ => {
                return Err(CliError::usage(format!(
                    "stury: --{} does not support input format '{}'",
                    opts.lang.name(),
                    fmt.name()
                )));
            }
        };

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

    if let Err(e) = out.flush_final() {
        return map_write_err(WriteError::Io(e));
    }
    if opts.exit_status {
        return Ok(RunExit::Code(match last_truthy {
            None if total_emitted == 0 => EXIT_NO_OUTPUT,
            Some(false) => EXIT_FALSE_OR_DIRTY,
            _ => EXIT_OK,
        }));
    }
    Ok(RunExit::Code(EXIT_OK))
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

    let files: Vec<Option<&str>> = if opts.files.is_empty() {
        vec![None]
    } else {
        opts.files.iter().map(|s| Some(s.as_str())).collect()
    };

    let mut emitted = 0u64;
    for fpath in files {
        let src = open_input(fpath)?;
        let raw = src.read_all_bounded(opts.max_memory)?;
        let res = peg.parse_to_tape(&raw, true, &limits, &mut scratch);
        match res {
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

    if let Err(e) = out.flush_final() {
        return map_write_err(WriteError::Io(e));
    }
    if opts.exit_status && emitted == 0 {
        return Ok(RunExit::Code(EXIT_NO_OUTPUT));
    }
    Ok(RunExit::Code(EXIT_OK))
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

pub(crate) fn run_validate(opts: &CliOptions) -> Result<RunExit, CliError> {
    let lazy_exec = LazyExecutor::new(opts.threads);
    let files: Vec<Option<&str>> = if opts.files.is_empty() {
        vec![None]
    } else {
        opts.files.iter().map(|s| Some(s.as_str())).collect()
    };

    for fpath in files {
        let src = open_input(fpath)?;
        let fname = src.name().to_owned();
        let len_hint = src.byte_len();
        let fmt = match &src {
            InputSource::Random { reader, .. } => {
                let head = peek_read_at(reader.as_ref(), 8192).unwrap_or_default();
                detect_format(opts.from, fpath, &head)
            }
            InputSource::Stream { .. } => {
                opts.from.unwrap_or_else(|| detect_format(None, fpath, &[]))
            }
        };
        let exec = lazy_exec.select(len_hint);

        match fmt {
            #[cfg(feature = "fmt-json")]
            FormatId::Json => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                let popts = stury::formats::json::ParseOptions {
                    max_depth: opts.max_depth.unwrap_or(10_000),
                    ..Default::default()
                };
                stury::formats::json::validate_parallel(&raw, popts, exec, &NeverCancel).map_err(
                    |e| {
                        let (l, c) = line_col(&raw, e.offset as usize);
                        CliError::parse_with_snippet(
                            format!("stury: {fname}:{l}:{c}: parse error: {:?}", e.kind),
                            &raw,
                            e.offset as usize,
                        )
                    },
                )?;
            }
            #[cfg(feature = "fmt-json")]
            FormatId::Ndjson => {
                match src {
                    InputSource::Random { .. } => {
                        let raw = src.read_all_bounded(opts.max_memory)?;
                        let sopts = stury::formats::json::StreamOptions {
                            parse: stury::formats::json::ParseOptions {
                                max_depth: opts.max_depth.unwrap_or(10_000),
                                ..Default::default()
                            },
                            ..Default::default()
                        };
                        stury::formats::json::validate_stream(
                            &raw,
                            stury::formats::json::Framing::Ndjson,
                            sopts,
                            exec,
                            &NeverCancel,
                        )
                        .map_err(|e| {
                            let (l, c) = line_col(&raw, e.offset as usize);
                            CliError::parse_with_snippet(
                                format!("stury: {fname}:{l}:{c}: parse error: {:?}", e.kind),
                                &raw,
                                e.offset as usize,
                            )
                        })?;
                    }
                    InputSource::Stream { mut reader, .. } => {
                        // Stream line-by-line on pipes without `read_to_end`.
                        let mut br = BufReader::new(ByteReadStd(&mut *reader));
                        let mut line = String::new();
                        let mut line_no = 0usize;
                        let popts = stury::formats::json::ParseOptions {
                            max_depth: opts.max_depth.unwrap_or(10_000),
                            allow_bom: false,
                            allow_trailing: false,
                        };
                        loop {
                            line.clear();
                            let n = br
                                .read_line(&mut line)
                                .map_err(|e| CliError::usage(format!("stury: {fname}: {e}")))?;
                            if n == 0 {
                                break;
                            }
                            line_no += 1;
                            let bytes = if line_no == 1 {
                                line.as_bytes()
                                    .strip_prefix(&[0xEF, 0xBB, 0xBF])
                                    .unwrap_or(line.as_bytes())
                            } else {
                                line.as_bytes()
                            };
                            if bytes.iter().all(u8::is_ascii_whitespace) {
                                continue;
                            }
                            stury::formats::json::validate_with_options(bytes, popts).map_err(
                                |e| {
                                    CliError::parse_with_snippet(
                                        format!(
                                            "stury: {fname}:{line_no}:{}: parse error: {:?}",
                                            e.offset + 1,
                                            e.kind
                                        ),
                                        bytes,
                                        e.offset as usize,
                                    )
                                },
                            )?;
                        }
                    }
                }
            }
            #[cfg(feature = "fmt-json")]
            FormatId::Rfc7464 => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                let sopts = stury::formats::json::StreamOptions {
                    parse: stury::formats::json::ParseOptions {
                        max_depth: opts.max_depth.unwrap_or(10_000),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                stury::formats::json::validate_stream(
                    &raw,
                    stury::formats::json::Framing::Rfc7464,
                    sopts,
                    exec,
                    &NeverCancel,
                )
                .map_err(|e| {
                    let (l, c) = line_col(&raw, e.offset as usize);
                    CliError::parse_with_snippet(
                        format!("stury: {fname}:{l}:{c}: parse error: {:?}", e.kind),
                        &raw,
                        e.offset as usize,
                    )
                })?;
            }
            #[cfg(all(feature = "cst", feature = "fmt-json"))]
            FormatId::Jsonc | FormatId::Json5 => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                let sb = stury::model::cst::SourceBuf::from_utf8(raw.clone())
                    .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
                let dialect = stury::formats::json::cst::JsonDialect::from_format_id(fmt)
                    .ok_or_else(|| CliError::runtime("unsupported json dialect"))?;
                stury::formats::json::cst::parse_json_cst(sb, dialect).map_err(|e| {
                    CliError::runtime(format!("stury: {fname}: parse error: {e:?}"))
                })?;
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
            FormatId::Xml => {
                let raw = src.read_all_bounded(opts.max_memory)?;
                stury::formats::xml::parse_xml_to_tape(&raw)
                    .map_err(|e| CliError::runtime(format!("stury: {fname}: XML error: {e:?}")))?;
            }
            #[cfg(feature = "fmt-csv")]
            FormatId::Csv | FormatId::Tsv => {
                let copts = make_csv_opts(opts, fmt);
                let reader: Arc<dyn ReadAt> = match src {
                    InputSource::Random { reader, .. } => reader,
                    InputSource::Stream { .. } => {
                        let bytes = src.read_all_bounded(opts.max_memory)?;
                        Arc::new(stury::host::OwnedReadAt::from_vec(bytes))
                    }
                };
                stury::formats::csv::read_csv_read_at_batches(
                    reader,
                    copts,
                    None,
                    Vec::new(),
                    exec,
                    &NeverCancel,
                )
                .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
            }
            #[cfg(feature = "fmt-parquet")]
            FormatId::Parquet => {
                let reader: Arc<dyn ReadAt> = match src {
                    InputSource::Random { reader, .. } => reader,
                    InputSource::Stream { .. } => {
                        let bytes = src.read_all_bounded(opts.max_memory)?;
                        Arc::new(stury::host::OwnedReadAt::from_vec(bytes))
                    }
                };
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
    let mut steps = Vec::new();
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'.' {
            i += 1;
            continue;
        }
        if bytes[i] == b'[' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b']' {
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
            if let Some(q) = inner.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
                steps.push(OwnedStep::Key(String::from(q)));
            } else {
                let idx: usize = inner.parse().map_err(|_| {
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
    // RFC 6902 JSON Patch array (`[{"op": "replace", "path": "/a", "value": 1}]`).
    if trimmed.starts_with('[')
        && let Ok(tape) = stury::formats::json::build(trimmed.as_bytes())
        && let ScalarValue::List(items) = tape.to_scalar(0)
    {
        let mut ops = Vec::with_capacity(items.len());
        for item in items {
            let ScalarValue::Struct(fields) = item else {
                return Err(CliError::compile(
                    "stury: JSON patch entry must be an object",
                    Some(script),
                    Some(0),
                ));
            };
            let get = |k: &str| fields.iter().find(|(n, _)| n.as_ref() == k).map(|(_, v)| v);
            let op_name = match get("op") {
                Some(ScalarValue::Utf8(s)) => s.as_str(),
                _ => {
                    return Err(CliError::compile(
                        "stury: JSON patch entry missing 'op'",
                        Some(script),
                        Some(0),
                    ));
                }
            };
            let ptr = match get("path") {
                Some(ScalarValue::Utf8(s)) => s.as_str(),
                _ => {
                    return Err(CliError::compile(
                        "stury: JSON patch entry missing 'path'",
                        Some(script),
                        Some(0),
                    ));
                }
            };
            let path: Vec<OwnedStep> = ptr
                .strip_prefix('/')
                .unwrap_or(ptr)
                .split('/')
                .filter(|s| !s.is_empty())
                .map(|seg| {
                    let unesc = seg.replace("~1", "/").replace("~0", "~");
                    if let Ok(idx) = unesc.parse::<usize>() {
                        OwnedStep::Index(idx)
                    } else {
                        OwnedStep::Key(unesc)
                    }
                })
                .collect();
            match op_name {
                "replace" | "add" => {
                    let val = get("value").ok_or_else(|| {
                        CliError::compile(
                            "stury: JSON patch 'replace'/'add' missing 'value'",
                            Some(script),
                            Some(0),
                        )
                    })?;
                    ops.push(ParsedEditOp::Set {
                        path,
                        value: scalar_to_value_spec(val),
                    });
                }
                "remove" => ops.push(ParsedEditOp::Delete { path }),
                other => {
                    return Err(CliError::compile(
                        format!("stury: unsupported JSON patch op '{other}'"),
                        Some(script),
                        Some(0),
                    ));
                }
            }
        }
        return Ok(ops);
    }

    // Simple pipe-separated jq-style mutation statements: `.a = 1 | del(.b) | rename(.c; "d")`
    let mut ops = Vec::new();
    for raw_stmt in trimmed.split('|') {
        let stmt = raw_stmt.trim();
        if stmt.is_empty() || stmt == "." {
            continue;
        }
        if let Some(inner) = stmt.strip_prefix("del(").and_then(|s| s.strip_suffix(')')) {
            ops.push(ParsedEditOp::Delete {
                path: parse_edit_path(inner)?,
            });
            continue;
        }
        if let Some(inner) = stmt
            .strip_prefix("rename(")
            .and_then(|s| s.strip_suffix(')'))
            && let Some((lhs, rhs)) = inner.split_once(';')
        {
            let new_key = rhs
                .trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(rhs.trim())
                .to_owned();
            ops.push(ParsedEditOp::Rename {
                path: parse_edit_path(lhs)?,
                new_key,
            });
            continue;
        }
        if let Some((lhs, rhs)) = stmt.split_once('=') {
            let lhs_clean = lhs.trim().trim_end_matches('|').trim();
            let path = parse_edit_path(lhs_clean)?;
            let val_str = rhs.trim();
            let tape = stury::formats::json::build(val_str.as_bytes()).map_err(|e| {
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
            continue;
        }
        return Err(CliError::compile(
            format!(
                "stury: unsupported edit expression '{stmt}' (expected '.path = value', 'del(.path)', or JSON Patch)"
            ),
            Some(script),
            Some(0),
        ));
    }
    Ok(ops)
}

#[cfg(all(feature = "cst", feature = "fmt-json"))]
pub(crate) fn run_edit(opts: &CliOptions) -> Result<RunExit, CliError> {
    use stury::ops::edit::{EditOptions, EditSession, EditStep, EditTarget};

    let (script, _) = resolve_filter(opts)?;
    let ops = parse_edit_script(&script)?;

    let files: Vec<Option<&str>> = if opts.files.is_empty() {
        vec![None]
    } else {
        opts.files.iter().map(|s| Some(s.as_str())).collect()
    };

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

    let mut any_dirty = false;
    let mut out = OutWriter::new(opts.unbuffered);

    for fpath in files {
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

        let mut session = EditSession::parse_encoded(&raw, None, fmt)
            .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;

        for op in &ops {
            match op {
                ParsedEditOp::Set { path, value } => {
                    let steps: Vec<EditStep<'_>> = path
                        .iter()
                        .map(|s| match s {
                            OwnedStep::Key(k) => EditStep::Key(k.as_str()),
                            OwnedStep::Index(i) => EditStep::Index(*i),
                        })
                        .collect();
                    session
                        .set(EditTarget::Path(&steps), value.clone())
                        .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
                }
                ParsedEditOp::Delete { path } => {
                    let steps: Vec<EditStep<'_>> = path
                        .iter()
                        .map(|s| match s {
                            OwnedStep::Key(k) => EditStep::Key(k.as_str()),
                            OwnedStep::Index(i) => EditStep::Index(*i),
                        })
                        .collect();
                    session
                        .delete(EditTarget::Path(&steps))
                        .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
                }
                ParsedEditOp::Rename { path, new_key } => {
                    let steps: Vec<EditStep<'_>> = path
                        .iter()
                        .map(|s| match s {
                            OwnedStep::Key(k) => EditStep::Key(k.as_str()),
                            OwnedStep::Index(i) => EditStep::Index(*i),
                        })
                        .collect();
                    session
                        .rename(EditTarget::Path(&steps), new_key)
                        .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;
                }
            }
        }

        let commit = session
            .commit(EditOptions {
                target_format,
                verify: true,
                ..EditOptions::default()
            })
            .map_err(|e| CliError::runtime(format!("stury: {fname}: {e}")))?;

        let final_bytes = commit.render_original_encoding();
        let dirty = final_bytes != raw;
        if opts.check {
            if dirty {
                any_dirty = true;
            }
        } else if opts.in_place {
            if dirty {
                write_in_place_atomic(fpath.unwrap(), &final_bytes)?;
            }
        } else {
            if let Err(e) = out.write_all(&final_bytes) {
                return map_write_err(WriteError::Io(e));
            }
            if let Err(e) = out.flush_final() {
                return map_write_err(WriteError::Io(e));
            }
        }
    }

    if opts.check {
        return Ok(RunExit::Code(if any_dirty {
            EXIT_FALSE_OR_DIRTY
        } else {
            EXIT_OK
        }));
    }
    Ok(RunExit::Code(EXIT_OK))
}

#[cfg(not(all(feature = "cst", feature = "fmt-json")))]
pub(crate) fn run_edit(_opts: &CliOptions) -> Result<RunExit, CliError> {
    Err(CliError::usage(
        "stury: edit requires the 'cst' and 'fmt-json' features",
    ))
}
