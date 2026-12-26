//! jq 1.8.2 execution, zero-DOM JSON `--stream` / `--stream-errors`, and hybrid columnar prefix routing.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;

use stury::engine::EngineError;
use stury::engine::vm::{JqRunConfig, JqRuntimeHooks, JqSession, ValueHandle, VmStore};
use stury::formats::{json as fjson, make_tree_writer};
use stury::host::{InlineExecutor, MonotonicClock, NeverCancel};
use stury::lang::jq::{CompiledJq, DEFAULT_MAX_JQ_DEPTH, JqCompileOptions};
use stury::model::columnar::ScalarValue;
use stury::model::format::FormatId as F;
use stury::model::write::WriteError;
use stury::ops::query::{NdjsonTableSource, QueryEngine, QueryError, TableSource};

use super::RunExit;
use super::args::CliOptions;
use super::diag::{CliError as E, EXIT_OK, EXIT_RUNTIME};
use super::input::{
    DocCtx, Item, OptExit, Res, collect_inputs, drive_inputs, emit_analyze,
    existing_file_filter_hint, finish_out, for_each_doc, input_files, is_table, load_table,
    make_engine, map_write_err, read_opts_from_cli, resolve_bindings, resolve_filter,
    scan_table_to_scalar_rows,
};
use super::io::{
    FsModuleLoader, InputSource, LazyExecutor, detect_format_from_path, open_input_bounded,
    resolve_library_paths,
};
use super::out::{OutWriter, build_write_options, is_table_output, resolve_stdout_color};
use super::render::HandleFormatter;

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

pub(crate) fn run_json_stream(o: &CliOptions) -> Res {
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
        && !is_table_output(o)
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
    let mut sink = if flt != "." || is_table_output(o) {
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
    let loader = FsModuleLoader;
    let copts = JqCompileOptions {
        file_name: lbl,
        max_depth: o.max_depth.unwrap_or(DEFAULT_MAX_JQ_DEPTH),
        variables: &vr,
        search_paths: &sr,
        loader: (!(sr.is_empty() && o.filter_file.is_none())).then_some(&loader),
        enable_hybrid_split: hybrid,
    };
    stury::lang::jq::compile_jq_with_options(flt, &copts).map_err(|e| {
        let mut err = E::compile(format!("{e}"), Some(flt), Some(e.offset));
        if let Some(h) = existing_file_filter_hint(o, flt) {
            err = err.with_hint(h);
        }
        err
    })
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
    fmt: HandleFormatter,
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
        let fmt = HandleFormatter::new(
            out_f,
            wopts,
            is_table_output(o),
            resolve_stdout_color(o, false),
        )
        .map_err(E::use_err)?;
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
        let loader = FsModuleLoader;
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
        _ if is_table_output(o) => Some("output-format"),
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
    let fmt = o.from.or_else(|| detect_format_from_path(fp));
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

pub(crate) fn run_jq(o: &CliOptions) -> Res {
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
            .or_else(|| detect_format_from_path(fp))
            .is_none_or(|f| f == F::Ndjson)
            && let Ok(mut src) = open_input_bounded(fp, o.max_memory, o.from)
            && let InputSource::Random {
                ref reader,
                ref name,
                len,
                ..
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
