//! SQL execution (`execute_into_sink` + `CliBatchSink`) with multi-file `UnionTableSource`,
//! `-r`/`--to raw`/`--table` rendering, and missing-parameter hints.

#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::time::Instant;

use stury::engine::EngineError;
use stury::host::{Executor, IoError, MonotonicClock};
use stury::ops::query::{QueryEngine, QueryError, QueryPlan};

use super::RunExit;
use super::args::CliOptions;
use super::cancel;
use super::config::ProjectConfig;
use super::diag::{CliError as E, EXIT_OK, line_col};
use super::input::{
    Res, attach_dbsty_files, existing_file_filter_hint, exit_status, prepare_engine, probe_primary,
    resolve_filter,
};
use super::io::LazyExecutor;
use super::out::OutWriter;
use super::render::CliBatchSink;

pub(crate) fn exec_plan(
    o: &CliOptions,
    eng: &QueryEngine,
    plan: &QueryPlan,
    ex: &dyn Executor,
    clock: &MonotonicClock,
    scalar: bool,
    sq_t0: Option<Instant>,
) -> Res {
    let mut sink = CliBatchSink::new(
        o,
        OutWriter::for_options(o)?,
        plan.output_names.clone(),
        plan.output_schema.clone(),
        scalar,
    )
    .map_err(E::use_err)?;
    let res = match eng.execute_into_sink(plan, ex, cancel::token(), clock, &mut sink) {
        Ok(r) => r,
        Err(QueryError::Engine(EngineError::Io(IoError::BrokenPipe))) => {
            return Ok(RunExit::BrokenPipe);
        }
        Err(ref e) if cancel::is_query_cancelled(e) => return Err(cancel::cancelled_error()),
        Err(QueryError::MissingParam(name)) => {
            return Err(
                E::runtime(format!("stury: missing query parameter binding: '${name}'")).with_hint(
                    format!("bind '${name}' with --arg {name} VALUE or --argjson {name} JSON"),
                ),
            );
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

pub(crate) fn run_sql(o: &CliOptions, cfg: Option<&ProjectConfig>) -> Res {
    let (sql, _) = resolve_filter(o)?;
    let ex = LazyExecutor::new(o.threads);
    let eng0 = prepare_engine(o)?;
    let db_att = attach_dbsty_files(o, eng0)?;
    let mut eng = db_att.eng;
    let pt = if db_att.attached_any && db_att.remaining_files.is_empty() {
        None
    } else if db_att.attached_any {
        let mut o_rem = o.clone();
        o_rem.files = db_att.remaining_files;
        probe_primary(&o_rem, false, cfg)?
    } else {
        probe_primary(o, false, cfg)?
    };
    let plen = pt.as_ref().and_then(|p| p.len);
    if let Some(p) = pt {
        eng = eng.with_primary(p.table);
    } else if let Some(p) = db_att.single_primary {
        eng = eng.with_primary(p);
    }
    let plan = eng.compile_sql(&sql).map_err(|e| match e {
        QueryError::Sql(se) => {
            let off = se.offset;
            let (l, c) = line_col(sql.as_bytes(), off);
            let mut err = E::compile(
                format!("stury: sql error at {l}:{c}: {se}"),
                Some(&sql),
                Some(off),
            );
            if let Some(h) = existing_file_filter_hint(o, &sql) {
                err = err.with_hint(h);
            }
            err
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
