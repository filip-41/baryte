//! Navigation (`--jsonpath`, `--xpath`, `--css`) with multi-doc/NDJSON/RFC 7464 streaming &
//! XML default-namespace hints, plus PEG (`--peg`) with `-R` line-by-line streaming.

#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::time::Instant;

use stury::engine::auto::{PegEngine, PegError, PegLimits, PegScratch};
use stury::engine::nav::{DEFAULT_MAX_NAV_STEPS, NavOptions, eval_plan};
use stury::formats::json as fjson;
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags as C, FormatId as F};
use stury::model::{NodeKind, TreeTape};

use super::RunExit;
use super::args::{CliOptions, QueryLang};
use super::cancel;
use super::config::{ProjectConfig, resolve_opt_for_file};
use super::diag::{CliError as E, EXIT_OK};
use super::input::{
    Res, check_tape_node_cap, emit_analyze, existing_file_filter_hint, finish_out, for_each_doc,
    for_each_line, for_each_rs_stream, input_files, into_br, jline_err, jopts, map_write_err,
    read_opts_from_cli, resolve_filter, with_tape,
};
use super::inspect::logical_type_str;
use super::io::open_input_bounded;
use super::out::{OutWriter, build_write_options};
use super::render::{SqValueSink, write_nav_result};
use super::xinclude::maybe_expand_xinclude;

fn tape_default_xml_ns(tape: &TreeTape<'_>) -> Option<String> {
    let ns = tape.ns_scopes()?;
    if ns.is_empty() {
        return None;
    }
    for (idx, n) in tape.nodes().iter().enumerate() {
        if n.kind() == Some(NodeKind::Element)
            && let Some(ns_id) = ns.resolve_in_scope(idx as u32, b"")
            && let Some(uri) = ns.uri_bytes(ns_id)
            && !uri.is_empty()
        {
            return Some(String::from_utf8_lossy(uri).into_owned());
        }
    }
    None
}

pub(crate) fn run_nav(o: &CliOptions, cfg: Option<&ProjectConfig>) -> Res {
    let (q, _) = resolve_filter(o)?;
    let md = o.max_depth.unwrap_or(stury::lang::DEFAULT_MAX_QUERY_DEPTH);
    let plan = match o.lang {
        QueryLang::JsonPath => stury::lang::jsonpath::compile_with_depth(&q, md),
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
        let mut err = E::compile(
            format!("stury: {} error: {e}", o.lang.name()),
            Some(&q),
            Some(e.offset),
        );
        if let Some(h) = existing_file_filter_hint(o, &q) {
            err = err.with_hint(h);
        }
        err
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
    let mut nav_sink = SqValueSink::for_cli(o).map_err(E::use_err)?;
    let nopts = NavOptions {
        max_steps: o
            .max_steps
            .and_then(|s| usize::try_from(s).ok())
            .unwrap_or(DEFAULT_MAX_NAV_STEPS),
        ..Default::default()
    };
    let (mut docs, mut total, mut tr) = (0u64, 0u64, None);
    let mut seen_default_xmlns: Option<String> = None;

    let mut run_on_tape = |t: &TreeTape<'_>, fmt: F| -> Result<Option<RunExit>, E> {
        docs += 1;
        if o.lang == QueryLang::XPath
            && fmt == F::Xml
            && o.xpath_ns.is_empty()
            && seen_default_xmlns.is_none()
        {
            seen_default_xmlns = tape_default_xml_ns(t);
        }
        let nr = eval_plan(t, &plan, &nopts).map_err(E::rt)?;
        match write_nav_result(&nr, t, out_f, &wopts, &mut nav_sink, &mut out) {
            Ok((em, lt)) => {
                total += em;
                if lt.is_some() {
                    tr = lt;
                }
                Ok(None)
            }
            Err(e) => map_write_err(e).map(Some),
        }
    };

    for fp in input_files(o) {
        cancel::check_cancelled()?;
        let eff = resolve_opt_for_file(o, cfg, fp);
        let ro = read_opts_from_cli(&eff);
        let mut src = open_input_bounded(fp, eff.max_memory, eff.from)?;
        let (nm, fmt) = (src.name().to_owned(), src.detect_format(eff.from, fp));
        if !fmt.caps().flags.contains(C::READ_TREE) {
            return Err(E::usage(format!(
                "stury: --{} does not support input format '{}'",
                o.lang.name(),
                fmt.name()
            )));
        }
        let exit = match fmt {
            F::Ndjson => {
                let po = jopts(eff.max_depth, false);
                let mut r = into_br(src);
                for_each_line(&mut *r, &nm, true, eff.max_memory, |ln, b| {
                    let t = fjson::build_with_options(b, po)
                        .map_err(|e| jline_err(&nm, ln, b, e.offset, e.kind))?;
                    check_tape_node_cap(&nm, eff.max_nodes, &t)?;
                    run_on_tape(&t, fmt)
                })?
            }
            F::Rfc7464 => {
                let po = jopts(eff.max_depth, false);
                let mut r = into_br(src);
                for_each_rs_stream(&mut *r, &nm, eff.max_memory, true, |_, _, seg| {
                    match fjson::build_with_options(seg, po) {
                        Ok(t) => {
                            check_tape_node_cap(&nm, eff.max_nodes, &t)?;
                            run_on_tape(&t, fmt)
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
            f if f.caps().flags.contains(C::MULTI_DOC) => {
                let raw =
                    maybe_expand_xinclude(src.read_all_bounded(eff.max_memory)?, fp, fmt, &eff)?;
                for_each_doc(&raw, fmt, &nm, &ro, |t| run_on_tape(t, fmt))?
            }
            _ => {
                let raw =
                    maybe_expand_xinclude(src.read_all_bounded(eff.max_memory)?, fp, fmt, &eff)?;
                with_tape(&raw, fmt, &nm, Some(o.lang.name()), &ro, |t| {
                    run_on_tape(t, fmt)
                })?
            }
        };
        if let Some(ex) = exit {
            return Ok(ex);
        }
    }
    if let Err(e) = nav_sink.finish(&mut out) {
        return map_write_err(e);
    }
    if total == 0
        && let Some(uri) = seen_default_xmlns
    {
        let _ = writeln!(
            io::stderr().lock(),
            "hint: document declares a default XML namespace (xmlns=\"{uri}\"); unprefixed XPath names only match nodes in no namespace. Try --xpath-ns ns=\"{uri}\" and prefix elements with ns:"
        );
    }
    emit_analyze(
        o,
        o.lang.name(),
        &format!("docs={docs} matched={total}"),
        t0,
    );
    finish_out(&mut out, o.exit_status, total, tr)
}

pub(crate) fn run_peg(o: &CliOptions, cfg: Option<&ProjectConfig>) -> Res {
    let (g, _) = resolve_filter(o)?;
    let prog = stury::lang::peg::compile(&g).map_err(|e| {
        let mut err = E::compile(
            format!("stury: peg compile error: {e}"),
            Some(&g),
            Some(e.offset),
        );
        if let Some(h) = existing_file_filter_hint(o, &g) {
            err = err.with_hint(h);
        }
        err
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
            .map(|f| format!("{}:{}", f.name, logical_type_str(&f.ty)))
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
    let (mut out, mut sc, t0) = (
        OutWriter::for_options(o)?,
        PegScratch::new(),
        Instant::now(),
    );
    let mut peg_sink = SqValueSink::for_cli(o).map_err(E::use_err)?;
    let (mut lines, mut em, mut tr) = (0u64, 0u64, None);

    let mut parse_slice = |raw: &[u8],
                           nm: &str,
                           line_no: Option<i64>|
     -> Result<Option<RunExit>, E> {
        match peg.parse_to_tape(raw, true, &lim, &mut sc) {
            Ok(tr_out) if !tr_out.tape.nodes().is_empty() => {
                check_tape_node_cap(nm, o.max_nodes, &tr_out.tape)?;
                match &mut peg_sink {
                    SqValueSink::Tree(w) => {
                        if let Err(e) = w.write_tree(&tr_out.tape, None, &mut out) {
                            return map_write_err(e).map(Some);
                        }
                        let _ = out.maybe_flush();
                        em += 1;
                        tr = Some(true);
                    }
                    SqValueSink::Tabular(..) | SqValueSink::DisplayTable { .. } => {
                        let val = tr_out.tape.to_scalar(0);
                        if let Err(e) = peg_sink.emit_values(&[val], &mut out, &mut em, &mut tr) {
                            return map_write_err(e).map(Some);
                        }
                    }
                }
                Ok(None)
            }
            Ok(_) => {
                if let Ok(m) = peg.parse(raw, true, &lim, &mut sc) {
                    let s =
                        ScalarValue::Utf8(String::from_utf8_lossy(&raw[..m.end_pos]).into_owned());
                    if let Err(e) = peg_sink.emit_values(&[s], &mut out, &mut em, &mut tr) {
                        return map_write_err(e).map(Some);
                    }
                }
                Ok(None)
            }
            Err(PegError::NoMatch(d)) => {
                if let Some(ln) = line_no {
                    let base = usize::try_from(ln).unwrap_or(1).max(1);
                    Err(E::parse_with_snippet_at_line(
                        format!("stury: {nm}:{base}: peg parse error: {d}"),
                        raw,
                        d.offset,
                        base,
                    ))
                } else {
                    Err(E::parse_with_snippet(
                        format!("stury: {nm}: peg parse error: {d}"),
                        raw,
                        d.offset,
                    ))
                }
            }
            Err(e) => Err(E::runtime(format!("stury: {nm}: peg error: {e}"))),
        }
    };

    for fp in input_files(o) {
        let eff = resolve_opt_for_file(o, cfg, fp);
        let src = open_input_bounded(fp, eff.max_memory, eff.from)?;
        let nm = src.name().to_owned();
        if eff.raw_input {
            let mut r = into_br(src);
            if let Some(ex) = for_each_line(&mut *r, &nm, false, eff.max_memory, |ln, line| {
                lines += 1;
                parse_slice(line, &nm, Some(ln))
            })? {
                return Ok(ex);
            }
        } else {
            let raw = src.read_all_bounded(eff.max_memory)?;
            lines += raw.iter().filter(|&&b| b == b'\n').count() as u64
                + u64::from(!raw.is_empty() && !raw.ends_with(b"\n"));
            if let Some(ex) = parse_slice(&raw, &nm, None)? {
                return Ok(ex);
            }
        }
    }
    if let Err(e) = peg_sink.finish(&mut out) {
        return map_write_err(e);
    }
    emit_analyze(o, "peg", &format!("lines={lines} matches={em}"), t0);
    finish_out(&mut out, o.exit_status, em, tr)
}
