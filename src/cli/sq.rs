//! Stury Query (`sq`) execution, declarative `check --sq`, and lossless CST `edit --sq`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use stury::engine::EngineError;
use stury::engine::auto::{PegEngine, PegLimits, PegScratch, RegexCache};
use stury::engine::vm::{
    JqRunConfig, JqRuntimeHooks, JqSession, SqHostHook, ValueHandle, ValueTag, VmConstWatermark,
    VmStore, handle_to_scalar,
};
use stury::host::{IoError, MonotonicClock, NeverCancel};
use stury::lang::sq::{CompiledSq, SqProgramMode, SqWrapMode};
use stury::model::TreeTape;
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags as C, FormatId as F};
use stury::model::write::WriteError;
use stury::ops::query::{QueryEngine, QueryError, QueryPlan, SqRunOptions, SqSeverity};

use super::RunExit;
use super::args::{CliOptions, OutputFormat};
use super::diag::{
    CliError as E, EXIT_FALSE_OR_DIRTY, EXIT_OK, format_snippet, should_color_stderr,
};
use super::edit::run_cst_edit_loop;
use super::input::{
    Item, OptExit, PrimaryTable, Res, attach_dbsty_files, collect_inputs, drive_inputs,
    emit_analyze, emit_scalar_report, existing_file_filter_hint, finish_out, for_each_doc,
    for_each_json, for_each_line, for_each_rs_stream, input_files, into_br, map_write_err,
    prepare_engine, probe_primary, read_opts_from_cli, resolve_filter, scan_table_to_scalar_rows,
    ss, su,
};
use super::io::{
    FsModuleLoader as SqLoader, LazyExecutor, open_input_bounded, read_text_file,
    resolve_library_paths,
};
use super::out::{OutWriter, compact_json_scalar};
use super::render::SqValueSink;
use super::sql::exec_plan;

fn cross_dialect_hint(o: &CliOptions, src: &str) -> Option<String> {
    if let Some(h) = existing_file_filter_hint(o, src) {
        return Some(h);
    }
    if o.explicit_lang {
        return None;
    }
    let t = src.trim_start();
    let up = t.to_ascii_uppercase();
    if up.starts_with("SELECT ") || up.starts_with("WITH ") {
        return Some("query looks like SQL; pass --sql".to_owned());
    }
    if t.starts_with("$.") || t.starts_with("$[") {
        return Some("query looks like JSONPath; pass --jsonpath".to_owned());
    }
    if t.starts_with("//")
        || (t.starts_with('/') && t.len() > 1 && t.as_bytes()[1].is_ascii_alphabetic())
    {
        return Some("query looks like XPath; pass --xpath".to_owned());
    }
    if t == "."
        || t.starts_with(".[]")
        || t.starts_with(".[")
        || (t.starts_with('.') && t.len() > 1 && t.as_bytes()[1].is_ascii_alphabetic())
        || t.contains("| select(")
        || t.starts_with("map(")
    {
        return Some("expression looks like jq; pass --jq".to_owned());
    }
    None
}

fn map_sq_err(o: &CliOptions, err: QueryError, src: &str) -> Res {
    match err {
        QueryError::Sq(se) => {
            let off = se.offset;
            let mut cli_err = E::compile(format!("stury: sq error: {se}"), Some(src), Some(off));
            if let Some(h) = cross_dialect_hint(o, src) {
                cli_err = cli_err.with_hint(h);
            }
            Err(cli_err)
        }
        QueryError::MissingParam(name) => Err(E::runtime(format!(
            "stury: missing query parameter binding: '${name}'"
        ))
        .with_hint(format!(
            "bind '${name}' with --arg {name} VALUE or --argjson {name} JSON"
        ))),
        QueryError::Engine(EngineError::Io(IoError::BrokenPipe)) => Ok(RunExit::BrokenPipe),
        other => Err(E::rt(other)),
    }
}

struct SqPrep {
    exec: LazyExecutor,
    eng: QueryEngine,
    pt: Option<PrimaryTable>,
    has_db_tables: bool,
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
        let exec = LazyExecutor::new(o.threads);
        let eng0 = prepare_engine(o)?;
        let db_att = if probe {
            attach_dbsty_files(o, eng0)?
        } else {
            super::input::DbAttachResult {
                eng: eng0,
                remaining_files: o.files.clone(),
                single_primary: None,
                attached_any: false,
            }
        };
        let mut eng = db_att.eng;
        let has_db_tables = db_att.attached_any;
        let pt = if !probe {
            None
        } else if db_att.attached_any && db_att.remaining_files.is_empty() {
            db_att.single_primary.map(|table| PrimaryTable {
                table,
                len: None,
                fmt: F::Sty,
                from_stdin: false,
            })
        } else if db_att.attached_any {
            let mut o_rem = o.clone();
            o_rem.files = db_att.remaining_files;
            probe_primary(&o_rem, true)?
        } else {
            probe_primary(o, true)?
        };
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
            Err(e) => return map_sq_err(o, e, src).map(Err),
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
            has_db_tables,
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

struct CliSqHost {
    max_steps: u64,
    regex_cache: RegexCache,
    peg_cache: BTreeMap<String, PegEngine>,
    peg_scratch: PegScratch,
}

impl SqHostHook for CliSqHost {
    fn max_steps(&self) -> u64 {
        self.max_steps
    }

    fn regex_cache(&mut self) -> Option<&mut RegexCache> {
        Some(&mut self.regex_cache)
    }

    fn eval_peg(
        &mut self,
        src: &str,
        input: &[u8],
        rule: Option<&str>,
        partial: bool,
        store: &mut VmStore<'_>,
    ) -> Result<Option<(ValueHandle, usize)>, String> {
        if !self.peg_cache.contains_key(src) {
            if self.peg_cache.len() >= 16 {
                self.peg_cache.clear();
            }
            let pprog =
                stury::lang::peg::compile(src).map_err(|e| format!("PEG compile error: {e}"))?;
            let eng = PegEngine::new(pprog).map_err(|e| format!("PEG engine error: {e}"))?;
            self.peg_cache.insert(String::from(src), eng);
        }
        let (eng, lim) = (&self.peg_cache[src], PegLimits::default());
        let tr = match rule {
            Some(r) => eng.parse_to_tape_with_rule(input, r, partial, &lim, &mut self.peg_scratch),
            None => eng.parse_to_tape(input, partial, &lim, &mut self.peg_scratch),
        };
        let Ok(tr) = tr else {
            return Ok(None);
        };
        let vh = if !tr.tape.nodes().is_empty() {
            store.from_scalar(&tr.tape.to_scalar(0))
        } else {
            store.alloc_owned_str(&input[..tr.end_pos])
        };
        Ok(Some((vh, tr.end_pos)))
    }
}

struct SqSessionRunner {
    sess: JqSession<'static>,
    store: Option<VmStore<'static>>,
    wm: Option<VmConstWatermark>,
    host: CliSqHost,
    cfg: JqRunConfig,
}

impl SqSessionRunner {
    fn try_new(c: &CompiledSq, ro: &SqRunOptions<'_>) -> Option<Self> {
        if c.uses_facts {
            return None;
        }
        let prog = c.bytecode.as_ref()?;
        if prog.globals.iter().any(|g| g == "sources" || g == "args") {
            return None;
        }
        if prog.code.iter().any(|ins| {
            ins.op == stury::ir::Op::Embed
                || matches!(
                    prog.builtin_name(*ins),
                    Some(
                        "__sq_eval_window"
                            | "__sq_emit_intent"
                            | "__sq_begin_doc_update"
                            | "__sq_finish_doc_update"
                            | "loc"
                            | "raw"
                            | "source_format"
                    )
                )
        }) {
            return None;
        }
        let cfg = JqRunConfig {
            max_steps: ro.max_steps.max(1),
            max_mem_bytes: ro.max_mem_bytes,
            max_call_depth: ro.max_call_depth.max(4),
            ..JqRunConfig::default()
        };
        Some(Self {
            sess: JqSession::from_owned(Arc::new(prog.clone())),
            store: Some(VmStore::new(b"")),
            wm: None,
            host: CliSqHost {
                max_steps: ro.max_steps.max(1),
                regex_cache: RegexCache::new(32),
                peg_cache: BTreeMap::new(),
                peg_scratch: PegScratch::new(),
            },
            cfg,
        })
    }

    fn prepare_store(&mut self) -> &mut VmStore<'static> {
        let st = self.store.as_mut().expect("SqSessionRunner store missing");
        let wm = match self.wm {
            Some(wm) if st.reset_row_keeping_consts(wm) => wm,
            _ => self.sess.prepare(st),
        };
        self.wm = Some(wm);
        st
    }

    fn eval_in_store(
        &mut self,
        eng: &QueryEngine,
        h: ValueHandle,
        extra: Vec<ValueHandle>,
        st: &mut VmStore<'_>,
        ro: &SqRunOptions<'_>,
    ) -> Result<Vec<ScalarValue>, QueryError> {
        let extra_inputs = if extra.is_empty() { vec![h] } else { extra };
        let mut hooks = JqRuntimeHooks {
            extra_inputs,
            clock: ro.clock,
            cancel: ro.cancel,
            json_parse: Some(QueryEngine::json_parse_hook()),
            sq_host: Some(&mut self.host),
            ..JqRuntimeHooks::default()
        };
        let mut vals = Vec::new();
        let oc = eng.eval_jq_stream(&mut self.sess, h, st, self.cfg, &mut hooks, 64, |vh, s| {
            if vh.tag() != ValueTag::Absent {
                vals.push(handle_to_scalar(vh, s));
            }
            Ok::<(), WriteError>(())
        });
        if let Some(err) = oc.error {
            return Err(QueryError::SqRuntime(err.message));
        }
        Ok(vals)
    }

    fn eval_owned(
        &mut self,
        eng: &QueryEngine,
        build: impl FnOnce(&mut VmStore<'static>) -> (ValueHandle, Vec<ValueHandle>),
        ro: &SqRunOptions<'_>,
    ) -> Result<Vec<ScalarValue>, QueryError> {
        let _ = self.prepare_store();
        let mut st = self.store.take().expect("SqSessionRunner store missing");
        let (h, extra) = build(&mut st);
        let res = self.eval_in_store(eng, h, extra, &mut st, ro);
        self.store = Some(st);
        res
    }

    fn eval_tape(
        &mut self,
        eng: &QueryEngine,
        src: &[u8],
        tape: &TreeTape<'_>,
        ro: &SqRunOptions<'_>,
    ) -> Result<Vec<ScalarValue>, QueryError> {
        let _ = self.prepare_store();
        let st_owned = self.store.take().expect("SqSessionRunner store missing");
        let mut st = st_owned.detach_and_rebind_with_visitor(src, |v| {
            self.sess.visit_cached_roots(v);
        });
        let h = ValueHandle::from_tree_node(st.attach_tape(tape), 0);
        let res = self.eval_in_store(eng, h, Vec::new(), &mut st, ro);
        let kept = self.wm.is_some_and(|wm| st.reset_row_keeping_consts(wm));
        if !kept {
            self.wm = None;
        }
        self.store = Some(st.detach_and_rebind_with_visitor(b"", |v| {
            self.sess.visit_cached_roots(v);
        }));
        res
    }
}

pub(crate) fn run_sq(o: &CliOptions) -> Res {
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
        && (prep.pt.is_some() || prep.has_db_tables)
    {
        let plen = prep.pt.as_ref().and_then(|pt| pt.len);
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
            prep.exec.select(plen),
            &prep.clock,
            prep.c.is_scalar_yield(),
            Some(t0),
        );
    }
    if explain_sq(o, "Query", &prep.c, None) {
        return Ok(RunExit::Code(EXIT_OK));
    }
    if prep.has_db_tables && (o.raw_input || prep.pt.is_none() || o.files.len() > 1) {
        let why = prep
            .c
            .plan_decline_reason
            .unwrap_or("query requires document VM execution");
        return Err(E::usage(format!(
            "stury: sq query against .dbsty/ database could not use relational planning ({why})"
        ))
        .with_hint(
            "use --sql 'SELECT ... FROM <table>' to query tables in a .dbsty/ directory, or 'stury db export <DB_DIR> <TABLE>' to export a table",
        ));
    }

    let mut out = OutWriter::for_options(o)?;
    let mut sink = SqValueSink::for_cli(o).map_err(E::use_err)?;
    let (mut docs, mut em, mut tr) = (0u64, 0u64, None);
    let sr: Vec<&str> = prep.paths.iter().map(String::as_str).collect();
    let ro = sq_ro(o, &lbl, &sr, &SqLoader, &prep.clock);
    let mut sq_runner = SqSessionRunner::try_new(&prep.c, &ro);
    let mut emit_v = |res: Result<Vec<ScalarValue>, QueryError>| -> OptExit {
        let vs = match res {
            Ok(v) => v,
            Err(e) => return map_sq_err(o, e, &flt).map(Some),
        };
        sink.emit_values(&vs, &mut out, &mut em, &mut tr)
            .map(|()| None)
            .or_else(|e| map_write_err(e).map(Some))
    };
    let eval_sc = |runner: &mut Option<SqSessionRunner>,
                   v: ScalarValue,
                   extra: &[ScalarValue],
                   r: &SqRunOptions<'_>| {
        if let Some(runner) = runner.as_mut() {
            return runner.eval_owned(
                &prep.eng,
                |st| {
                    let h = st.from_scalar(&v);
                    let ex = extra.iter().map(|sv| st.from_scalar(sv)).collect();
                    (h, ex)
                },
                r,
            );
        }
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
        if let Some(ex) = emit_v(eval_sc(&mut sq_runner, ScalarValue::Null, &[], &ro))? {
            return Ok(ex);
        }
    } else if uses_in && !(o.raw_input && o.slurp) {
        let all = collect_inputs(o, &prep.exec, prep.pt.as_ref())?;
        docs = all.len() as u64;
        if let Some(ex) = emit_v(eval_sc(
            &mut sq_runner,
            ScalarValue::List(all.clone()),
            &all,
            &ro,
        ))? {
            return Ok(ex);
        }
    } else if let Some(ex) = drive_inputs(o, &prep.exec, prep.pt.as_ref(), iters, |it, ctx| {
        let mut dr = ro.clone();
        dr.compile.file_name = ctx.0;
        docs += 1;
        let res = match it {
            Item::Raw(s) => {
                if let Some(ref mut runner) = sq_runner {
                    runner.eval_owned(
                        &prep.eng,
                        |st| (st.alloc_owned_str(s.as_bytes()), Vec::new()),
                        &dr,
                    )
                } else {
                    eval_sc(&mut sq_runner, ScalarValue::Utf8(s.into()), &[], &dr)
                }
            }
            Item::Json(s, t) => {
                let slice = &s[..(t.root_close() as usize).max(1).min(s.len())];
                if let Some(ref mut runner) = sq_runner {
                    runner.eval_tape(&prep.eng, slice, t, &dr)
                } else {
                    prep.eng
                        .eval_compiled_sq_tape(&prep.c, slice, t, F::Json, &dr)
                        .map(|x| x.values)
                }
            }
            Item::Scalar(sc) => {
                let ex = match &sc {
                    ScalarValue::List(v) if o.slurp => v.as_slice(),
                    _ => &[],
                };
                eval_sc(&mut sq_runner, sc.clone(), ex, &dr)
            }
            Item::Table(t) => {
                let mut rows = Vec::new();
                scan_table_to_scalar_rows(t.as_ref(), prep.exec.select(None), ctx.0, &mut rows)?;
                eval_sc(&mut sq_runner, ScalarValue::List(rows), &[], &dr)
            }
            Item::Doc(raw, f) => {
                let ro = read_opts_from_cli(o);
                let bypass_cst =
                    (f == F::Dotenv && o.expand_env) || (f == F::Toml && o.toml_spec == Some(0));
                if !bypass_cst && f.caps().flags.contains(C::HAS_CST) {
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
                    emit_v(eval_sc(&mut sq_runner, t.to_scalar(0), &[], &dr))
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

pub(crate) fn run_check_sq(o: &CliOptions) -> Res {
    let (s, lbl) = if let Some(ref fp) = o.filter_file {
        (read_text_file(fp, o.max_memory)?, fp.clone())
    } else if let Some(ref f) = o.filter {
        (f.clone(), "<check>".into())
    } else {
        return Err(E::usage(
            "stury: check --sq requires a check expression or -f FILE",
        ));
    };
    match SqPrep::compile(o, &s, &lbl, SqWrapMode::Check, false)? {
        Ok(p) => run_sq_check_body(o, &s, &p),
        Err(e) => Ok(e),
    }
}

pub(crate) fn run_edit_sq(o: &CliOptions, script: &str, lbl: &str) -> Res {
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
    match SqPrep::compile(o, eff, lbl, SqWrapMode::Edit, false)? {
        Ok(p) => run_sq_edit_body(o, eff, &p),
        Err(e) => Ok(e),
    }
}

fn run_sq_check_body(o: &CliOptions, script: &str, prep: &SqPrep) -> Res {
    if explain_sq(o, "Check", &prep.c, None) {
        return Ok(RunExit::Code(EXIT_OK));
    }
    if !o.null_input && o.files.is_empty() && io::stdin().is_terminal() {
        return Err(E::usage(
            "stury: check --sq requires input file(s) or piped stdin",
        ));
    }
    let (t0, ld, refs) = (
        Instant::now(),
        SqLoader,
        prep.paths.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    let json_out = matches!(
        o.to,
        Some(OutputFormat::Format(F::Json | F::Ndjson) | OutputFormat::Table)
    );
    let color_err = should_color_stderr(o.color);
    let (mut errs, mut warns, mut docs) = (0usize, 0usize, 0u64);
    let mut json_findings: Vec<ScalarValue> = Vec::new();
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
            Err(e) => return map_sq_err(o, e, script).map(|x| Ok(Some(x))),
        };
        docs += 1;
        for fnd in &c.findings {
            let is_err = fnd.severity == SqSeverity::Error;
            let sv = if is_err { "error" } else { "warning" };
            if json_out {
                let mut row = vec![
                    ss(
                        "file",
                        fnd.loc
                            .as_ref()
                            .and_then(|l| l.file.clone())
                            .unwrap_or_else(|| nm.to_owned()),
                    ),
                    ss("severity", sv),
                    ss("message", fnd.message.clone()),
                ];
                if let Some(ref loc) = fnd.loc {
                    if let Some(l) = loc.line {
                        row.push(su("line", l.saturating_add(loff) as u64));
                    }
                    if let Some(col) = loc.column {
                        row.push(su("column", col as u64));
                    }
                    row.push(su("offset", loc.offset as u64));
                }
                json_findings.push(ScalarValue::Struct(row));
                continue;
            }
            let sv_styled = if color_err {
                if is_err {
                    "\x1b[1;31merror\x1b[0m"
                } else {
                    "\x1b[1;33mwarning\x1b[0m"
                }
            } else {
                sv
            };
            let _ = match &fnd.loc {
                Some(loc) => {
                    let fl = loc.file.as_deref().unwrap_or(nm);
                    match (loc.line, loc.column) {
                        (Some(l), Some(col)) => writeln!(
                            se,
                            "{fl}:{}:{col}: {sv_styled}: {}",
                            l.saturating_add(loff),
                            fnd.message
                        ),
                        _ => writeln!(
                            se,
                            "{fl}:offset {}: {sv_styled}: {}",
                            loc.offset, fnd.message
                        ),
                    }
                }
                None => writeln!(se, "{nm}: {sv_styled}: {}", fnd.message),
            };
            if color_err
                && let Some(ref loc) = fnd.loc
                && let Some(snip) = format_snippet(b, loc.offset, 120)
            {
                if let Some((l1, l2)) = snip.split_once('\n') {
                    let _ = writeln!(se, "{l1}\n\x1b[1;31m{}\x1b[0m", l2.trim_end_matches('\n'));
                } else {
                    let _ = write!(se, "{snip}");
                }
            }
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
                let mut r = into_br(src);
                for_each_rs_stream(&mut *r, &nm, o.max_memory, false, |_, start_ln, seg| {
                    chk(seg, F::Json, &nm, start_ln.saturating_sub(1), false)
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
                } else if f == F::Dotenv && o.expand_env {
                    let ro = read_opts_from_cli(o);
                    for_each_doc(&raw, f, &nm, &ro, |t| {
                        let json = compact_json_scalar(&t.to_scalar(0));
                        chk(json.as_bytes(), F::Json, &nm, 0, false).map(|r| r.unwrap_or(None))
                    })?
                } else {
                    if o.max_depth.is_some()
                        || o.max_nodes.is_some()
                        || (f == F::Toml && o.toml_spec == Some(0))
                    {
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
    if json_out {
        let single;
        let vals = if matches!(o.to, Some(OutputFormat::Format(F::Json))) {
            single = [ScalarValue::List(json_findings)];
            &single[..]
        } else {
            &json_findings
        };
        if let RunExit::BrokenPipe = emit_scalar_report(o, vals)? {
            return Ok(RunExit::BrokenPipe);
        }
    }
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
            Err(e) => map_sq_err(o, e, script).map(Err),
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
