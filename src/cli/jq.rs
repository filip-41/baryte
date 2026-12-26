//! jq 1.8.2 execution, zero-DOM JSON `--stream` / `--stream-errors`, and hybrid columnar prefix routing.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use stury::engine::EngineError;
use stury::engine::auto::{CompiledRegex, RegexOptions, RegexScratch};
use stury::engine::vm::{
    JqRunConfig, JqRuntimeHooks, JqSession, ValueHandle, VmConstWatermark, VmStore,
};
use stury::formats::{json as fjson, make_tree_writer};
use stury::host::{ByteRead, ByteWrite, InlineExecutor, IoError, MonotonicClock, NeverCancel};
use stury::ir::BinaryOp;
use stury::lang::jq::{CompiledJq, DEFAULT_MAX_JQ_DEPTH, JqCompileOptions};
use stury::model::TreeTape;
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
            Self::Jq(r) => r
                .run_one_owned(|st| (st.from_scalar(sc), Vec::new()), None, out)
                .map(|(e, _)| e),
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
    sess: JqSession<'static>,
    store: Option<VmStore<'static>>,
    wm: Option<VmConstWatermark>,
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
        let sess = JqSession::from_owned(Arc::new(c.program.clone()));
        Ok(Self {
            eng,
            c,
            sess,
            store: Some(VmStore::new(b"")),
            wm: None,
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

    fn prepare_store(&mut self) -> &mut VmStore<'static> {
        let st = self.store.as_mut().expect("JqRunner store missing");
        let wm = match self.wm {
            Some(wm) if st.reset_row_keeping_consts(wm) => wm,
            _ => self.sess.prepare(st),
        };
        self.wm = Some(wm);
        st
    }

    fn eval_in_store(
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
            &mut self.sess,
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
        Ok((map_jq_out(&o, out)?, self.sess.inputs_consumed()))
    }

    fn run_one_owned(
        &mut self,
        build: impl FnOnce(&mut VmStore<'static>) -> (ValueHandle, Vec<ValueHandle>),
        ctx: Option<DocCtx<'_>>,
        out: &mut OutWriter,
    ) -> Result<(Option<RunExit>, usize), E> {
        let _ = self.prepare_store();
        let mut st = self.store.take().expect("JqRunner store missing");
        let (h, extra) = build(&mut st);
        let res = self.eval_in_store(h, &mut st, ctx, extra, out);
        self.store = Some(st);
        res
    }

    fn run_one_tape(
        &mut self,
        src: &[u8],
        tape: &TreeTape<'_>,
        ctx: Option<DocCtx<'_>>,
        out: &mut OutWriter,
    ) -> OptExit {
        let _ = self.prepare_store();
        let st_owned = self.store.take().expect("JqRunner store missing");
        let mut st = st_owned.detach_and_rebind_with_visitor(src, |v| {
            self.sess.visit_cached_roots(v);
        });
        let h = ValueHandle::from_tree_node(st.attach_tape(tape), 0);
        let res = self.eval_in_store(h, &mut st, ctx, Vec::new(), out);
        let kept = self.wm.is_some_and(|wm| st.reset_row_keeping_consts(wm));
        if !kept {
            self.wm = None;
        }
        self.store = Some(st.detach_and_rebind_with_visitor(b"", |v| {
            self.sess.visit_cached_roots(v);
        }));
        res.map(|(e, _)| e)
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
            if !o.null_input && cur >= vals.len() {
                return Ok(None);
            }
            let ln = if o.null_input { 1i64 } else { (cur + 1) as i64 };
            let (ex, used) = self.run_one_owned(
                |st| {
                    if o.null_input {
                        let extra = vals.iter().map(|v| st.from_scalar(v)).collect();
                        (ValueHandle::NULL, extra)
                    } else {
                        let fh = st.from_scalar(&vals[cur]);
                        let extra = vals[cur + 1..].iter().map(|v| st.from_scalar(v)).collect();
                        (fh, extra)
                    }
                },
                Some(DocCtx(first, 0, ln)),
                out,
            )?;
            if ex.is_some() || o.null_input {
                return Ok(ex);
            }
            cur = cur.saturating_add(1 + used);
        }
    }
}

fn parse_raw_select_test(flt: &str) -> Option<(String, String)> {
    let mut s = flt.trim();
    if let Some(rest) = s.strip_prefix('.') {
        let rt = rest.trim_start();
        if let Some(after_pipe) = rt.strip_prefix('|') {
            s = after_pipe.trim_start();
        }
    }
    let sel_inner = s
        .strip_prefix("select")?
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?
        .trim();
    let args_str = sel_inner
        .strip_prefix("test")?
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?
        .trim();
    if args_str.is_empty() {
        return None;
    }
    let mut split_at = None;
    let (mut in_str, mut esc, mut depth) = (false, false, 0usize);
    for (i, &b) in args_str.as_bytes().iter().enumerate() {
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
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                b';' if depth == 0 => {
                    if split_at.is_some() {
                        return None;
                    }
                    split_at = Some(i);
                }
                _ => {}
            }
        }
    }
    if in_str || depth != 0 {
        return None;
    }
    let (pat_raw, flags_raw) = match split_at {
        Some(i) => (args_str[..i].trim(), Some(args_str[i + 1..].trim())),
        None => (args_str, None),
    };
    if !pat_raw.starts_with('"') || !pat_raw.ends_with('"') {
        return None;
    }
    let ScalarValue::Utf8(pat) = fjson::build(pat_raw.as_bytes()).ok()?.to_scalar(0) else {
        return None;
    };
    let flags = match flags_raw {
        None | Some("null") => String::new(),
        Some(fr) if fr.starts_with('"') && fr.ends_with('"') => {
            let ScalarValue::Utf8(f) = fjson::build(fr.as_bytes()).ok()?.to_scalar(0) else {
                return None;
            };
            f
        }
        Some(_) => return None,
    };
    Some((pat, flags))
}

fn try_compile_raw_select_test(flt: &str) -> Option<Arc<CompiledRegex>> {
    let (pat, flags) = parse_raw_select_test(flt)?;
    let (_, ignore_empty, ci, dot_all, extended) = BinaryOp::parse_jq_regex_flags(&flags)?;
    if ignore_empty {
        return None;
    }
    let translated = BinaryOp::translate_onig_pattern(&pat, extended);
    let opts = RegexOptions {
        unicode: true,
        case_insensitive: ci,
        multi_line: false,
        dot_matches_new_line: dot_all,
        ..RegexOptions::default()
    };
    CompiledRegex::compile(translated.as_ref(), &opts)
        .ok()
        .map(Arc::new)
}

fn scan_raw_chunk_lines<E2>(
    re: &CompiledRegex,
    slice: &[u8],
    sc: &mut RegexScratch,
    mut emit: impl FnMut(&[u8]) -> Result<(), E2>,
) -> Result<(), E2> {
    if memchr::memchr(b'\r', slice).is_none() && core::str::from_utf8(slice).is_ok() {
        return re.for_each_matching_line(slice, sc, emit);
    }
    let mut pos = 0usize;
    while pos < slice.len() {
        let nl = memchr::memchr(b'\n', &slice[pos..]).map_or(slice.len(), |r| pos + r);
        let raw_line = &slice[pos..nl];
        let trimmed = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        let line = String::from_utf8_lossy(trimmed);
        if re.is_match(line.as_bytes(), sc) {
            emit(line.as_bytes())?;
        }
        if nl == slice.len() {
            break;
        }
        pos = nl + 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn try_run_jq_raw_regex_fast(
    o: &CliOptions,
    flt: &str,
    out_f: F,
    wopts: &stury::model::write::WriteOptions,
    ex: &LazyExecutor,
    out: &mut OutWriter,
    t0: Instant,
) -> OptExit {
    if !o.raw_input
        || o.slurp
        || o.null_input
        || o.stream
        || o.stream_errors
        || !o.with_tables.is_empty()
        || o.max_steps.is_some()
        || o.max_memory.is_some()
        || is_table_output(o)
        || !matches!(out_f, F::Json | F::Ndjson)
        || !wopts.raw_output
        || wopts.color
        || wopts.ascii
    {
        return Ok(None);
    }
    let Some(re) = try_compile_raw_select_test(flt) else {
        return Ok(None);
    };
    let term: &[u8] = if wopts.nul_terminated {
        b"\0"
    } else if wopts.join_output {
        b""
    } else {
        b"\n"
    };
    let mut emitted = 0u64;
    let chunk_bytes = CompiledRegex::READ_AT_CHUNK_BYTES as u64;
    let max_keep_cap =
        (CompiledRegex::READ_AT_CHUNK_BYTES + CompiledRegex::READ_AT_OVERLAP_BYTES + 1) * 4;

    for fp in input_files(o) {
        let src = open_input_bounded(fp, o.max_memory, o.from)?;
        match src {
            InputSource::Random {
                reader, name, len, ..
            } => {
                if len == 0 {
                    continue;
                }
                let exec = ex.select(Some(len));
                if exec.parallelism() > 1 && len > chunk_bytes.saturating_mul(2) && !o.unbuffered {
                    let num_chunks =
                        usize::try_from(len.div_ceil(chunk_bytes)).unwrap_or(usize::MAX);
                    let workers = exec.parallelism().min(num_chunks.max(1));
                    let mut wave_slots: Vec<Mutex<(Vec<u8>, u64)>> =
                        (0..workers).map(|_| Mutex::new((Vec::new(), 0))).collect();
                    let read_bufs: Vec<Mutex<Vec<u8>>> =
                        (0..workers).map(|_| Mutex::new(Vec::new())).collect();
                    let mut wave_base = 0usize;
                    while wave_base < num_chunks {
                        let wave_len = (num_chunks - wave_base).min(workers);
                        let first_err: Mutex<Option<IoError>> = Mutex::new(None);
                        let stop = AtomicBool::new(false);
                        exec.run_parallel(wave_len, &|wid, active| {
                            let mut sc = re.new_scratch();
                            let mut read_buf = read_bufs[wid].lock().unwrap();
                            let mut k = wid;
                            while k < wave_len && !stop.load(Ordering::Relaxed) {
                                let idx = wave_base + k;
                                let start = (idx as u64).saturating_mul(chunk_bytes);
                                let end = start.saturating_add(chunk_bytes).min(len);
                                let mut slot = wave_slots[k].lock().unwrap();
                                slot.0.clear();
                                slot.1 = 0;
                                match CompiledRegex::read_at_line_chunk(
                                    reader.as_ref(),
                                    start,
                                    end,
                                    &mut read_buf,
                                ) {
                                    Ok(Some(slice)) => {
                                        let (ref mut obuf, ref mut cnt) = *slot;
                                        let _ = scan_raw_chunk_lines::<core::convert::Infallible>(
                                            &re,
                                            slice,
                                            &mut sc,
                                            |line| {
                                                obuf.extend_from_slice(line);
                                                obuf.extend_from_slice(term);
                                                *cnt += 1;
                                                Ok(())
                                            },
                                        );
                                    }
                                    Ok(None) => {}
                                    Err(e) => {
                                        let mut g = first_err.lock().unwrap();
                                        if g.is_none() {
                                            *g = Some(e);
                                        }
                                        stop.store(true, Ordering::Relaxed);
                                    }
                                }
                                drop(slot);
                                if read_buf.capacity() > max_keep_cap {
                                    *read_buf = Vec::new();
                                }
                                k += active;
                            }
                        });
                        if let Some(err) = first_err.into_inner().unwrap() {
                            return Err(E::rt_at(&name, err));
                        }
                        for slot in wave_slots.iter_mut().take(wave_len) {
                            let (buf, cnt) = slot.get_mut().unwrap();
                            if !buf.is_empty() {
                                if let Err(e) = out.write_all(buf) {
                                    return map_write_err(WriteError::Io(e)).map(Some);
                                }
                                emitted += *cnt;
                                if buf.capacity() > max_keep_cap {
                                    *buf = Vec::new();
                                } else {
                                    buf.clear();
                                }
                            }
                            *cnt = 0;
                        }
                        wave_base += wave_len;
                    }
                } else {
                    let mut sc = re.new_scratch();
                    let mut buf = Vec::new();
                    let mut start = 0u64;
                    while start < len {
                        let end = start.saturating_add(chunk_bytes).min(len);
                        match CompiledRegex::read_at_line_chunk(
                            reader.as_ref(),
                            start,
                            end,
                            &mut buf,
                        ) {
                            Ok(Some(slice)) => {
                                if let Err(e) = scan_raw_chunk_lines(&re, slice, &mut sc, |line| {
                                    out.write_all(line)?;
                                    out.write_all(term)?;
                                    out.maybe_flush()?;
                                    emitted += 1;
                                    Ok(())
                                }) {
                                    return map_write_err(WriteError::Io(e)).map(Some);
                                }
                            }
                            Ok(None) => {}
                            Err(e) => return Err(E::rt_at(&name, e)),
                        }
                        if buf.capacity() > max_keep_cap {
                            buf = Vec::new();
                        }
                        start = end;
                    }
                }
            }
            InputSource::Stream {
                mut reader, name, ..
            } => {
                let mut sc = re.new_scratch();
                let mut buf = vec![0u8; CompiledRegex::READ_AT_CHUNK_BYTES];
                let mut filled = 0usize;
                loop {
                    if filled == buf.len() {
                        let new_len = buf.len().saturating_mul(2);
                        buf.resize(new_len, 0);
                    }
                    let n = reader
                        .read(&mut buf[filled..])
                        .map_err(|e| E::rt_at(&name, e))?;
                    if n == 0 {
                        if filled > 0
                            && let Err(e) =
                                scan_raw_chunk_lines(&re, &buf[..filled], &mut sc, |line| {
                                    out.write_all(line)?;
                                    out.write_all(term)?;
                                    out.maybe_flush()?;
                                    emitted += 1;
                                    Ok(())
                                })
                        {
                            return map_write_err(WriteError::Io(e)).map(Some);
                        }
                        break;
                    }
                    filled += n;
                    if let Some(last_nl) = memchr::memrchr(b'\n', &buf[..filled]) {
                        let cut = last_nl + 1;
                        if let Err(e) = scan_raw_chunk_lines(&re, &buf[..cut], &mut sc, |line| {
                            out.write_all(line)?;
                            out.write_all(term)?;
                            out.maybe_flush()?;
                            emitted += 1;
                            Ok(())
                        }) {
                            return map_write_err(WriteError::Io(e)).map(Some);
                        }
                        buf.copy_within(cut..filled, 0);
                        filled -= cut;
                        if buf.len() > max_keep_cap && filled <= CompiledRegex::READ_AT_CHUNK_BYTES
                        {
                            buf.truncate(CompiledRegex::READ_AT_CHUNK_BYTES);
                            buf.shrink_to_fit();
                        }
                    }
                }
            }
        }
    }
    let last_truthy = (emitted > 0).then_some(true);
    emit_analyze(
        o,
        "jq",
        &format!("route=regex-raw-stream outputs={emitted}"),
        t0,
    );
    finish_out(out, o.exit_status, emitted, last_truthy).map(Some)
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
    let (out_f, wopts) = build_write_options(o);
    let ex = LazyExecutor::new(o.threads);
    if !o.explain
        && !o.explain_analyze
        && o.with_tables.is_empty()
        && o.bindings.is_empty()
        && o.positional_jsonargs.is_empty()
        && o.lib_paths.is_empty()
        && o.raw_input
        && !o.slurp
        && !o.null_input
        && !o.stream
        && !o.stream_errors
    {
        let t0 = Instant::now();
        let mut out = OutWriter::for_options(o)?;
        if let Some(ex_code) = try_run_jq_raw_regex_fast(o, &flt, out_f, &wopts, &ex, &mut out, t0)?
        {
            return Ok(ex_code);
        }
    }
    let (mut vars, mut names) = build_jq_bindings(o)?;
    let mut eng = make_engine(o);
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
    if let Some(ex) = try_run_jq_raw_regex_fast(o, &flt, out_f, &wopts, &ex, &mut out, t0)? {
        return Ok(ex);
    }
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
        if let (Some(ex), _) =
            r.run_one_owned(|_| (ValueHandle::NULL, Vec::new()), None, &mut out)?
        {
            return Ok(ex);
        }
    } else if uses_in {
        let vals = collect_inputs(o, &ex, None)?;
        if let Some(ex) = r.run_with_inputs(o, &vals, &mut out)? {
            return Ok(ex);
        }
    } else if let Some(ex) = drive_inputs(o, &ex, None, false, |it, ctx| match it {
        Item::Json(s, t) => r.run_one_tape(s, t, Some(ctx), &mut out),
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
                if let (Some(ex), _) = r.run_one_owned(
                    |st| (st.from_scalar(row), Vec::new()),
                    Some(DocCtx(ctx.0, ctx.1, ri as i64 + 1)),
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
                    let sc = t.to_scalar(0);
                    return r
                        .run_one_owned(
                            |st| (st.from_scalar(&sc), Vec::new()),
                            Some(DocCtx(ctx.0, ctx.1, idx)),
                            &mut out,
                        )
                        .map(|(e, _)| e);
                }
                r.run_one_tape(t.src(), t, Some(DocCtx(ctx.0, ctx.1, idx)), &mut out)
            })
        }
        other => r
            .run_one_owned(
                |st| {
                    let h = match other {
                        Item::Raw(s) => st.alloc_owned_str(s.as_bytes()),
                        Item::Scalar(sc) => st.from_scalar(&sc),
                        _ => unreachable!(),
                    };
                    (h, Vec::new())
                },
                Some(ctx),
                &mut out,
            )
            .map(|(e, _)| e),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_select_test_parser_and_flags() {
        assert_eq!(
            parse_raw_select_test(r#"select(test("foo"))"#),
            Some(("foo".into(), String::new()))
        );
        assert_eq!(
            parse_raw_select_test(r#". | select(test("foo"; "i"))"#),
            Some(("foo".into(), "i".into()))
        );
        assert_eq!(
            parse_raw_select_test(r#"select(test("a;b"; null))"#),
            Some(("a;b".into(), String::new()))
        );
        // Must decline unsupported flags, invalid regex, interpolation, and non-matching filters.
        assert!(try_compile_raw_select_test(r#"select(test("foo"; "n"))"#).is_none());
        assert!(try_compile_raw_select_test(r#"select(test("foo"; "z"))"#).is_none());
        assert!(try_compile_raw_select_test(r#"select(test("[unclosed"))"#).is_none());
        assert!(try_compile_raw_select_test(r#"select(test("\(.x)"))"#).is_none());
        assert!(try_compile_raw_select_test(r#"select(test("foo")) | length"#).is_none());
    }

    #[test]
    fn scan_raw_chunk_lines_crlf_empty_and_utf8_parity() {
        let re_end = try_compile_raw_select_test(r#"select(test("foo$"))"#).unwrap();
        let mut sc = re_end.new_scratch();
        let mut out = Vec::new();
        scan_raw_chunk_lines::<core::convert::Infallible>(
            &re_end,
            b"foo\r\nbar\r\nfoo\n",
            &mut sc,
            |l| {
                out.push(l.to_vec());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(out, vec![b"foo".to_vec(), b"foo".to_vec()]);

        let re_empty = try_compile_raw_select_test(r#"select(test("^$"))"#).unwrap();
        out.clear();
        scan_raw_chunk_lines::<core::convert::Infallible>(&re_empty, b"\n\r\na\n", &mut sc, |l| {
            out.push(l.to_vec());
            Ok(())
        })
        .unwrap();
        assert_eq!(out, vec![b"".to_vec(), b"".to_vec()]);

        let re_rep = try_compile_raw_select_test(r#"select(test("\uFFFD"))"#).unwrap();
        out.clear();
        scan_raw_chunk_lines::<core::convert::Infallible>(
            &re_rep,
            b"ok\nbad\xFFline\n",
            &mut sc,
            |l| {
                out.push(l.to_vec());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(out, vec!["bad\u{FFFD}line".as_bytes().to_vec()]);
    }
}
