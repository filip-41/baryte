//! Shared multi-language compile/eval, document decoding, scalar rendering, and schema
//! inference helpers used across `repl`, `follow`, and `serve`/`mcp`.

#![forbid(unsafe_code)]

use std::sync::Arc;

use stury::engine::auto::{PegEngine, PegLimits, PegScratch};
use stury::engine::nav::{
    DEFAULT_MAX_NAV_STEPS, NavOptions, NavResult, NavValue, eval_plan, extract_display_node,
    extract_display_text, node_pup_json, node_text,
};
use stury::engine::vm::{
    JqEvalErrorKind, JqRunConfig, JqRuntimeHooks, VmStore, eval_jq_program, handle_to_scalar,
};
use stury::formats::dispatch::{for_each_doc_tape, with_doc_tape};
use stury::formats::{json as fjson, make_tree_writer};
use stury::host::{InlineExecutor, MonotonicClock};
use stury::ir::nav::{DisplaySuffix, NavPlan};
use stury::lang::jq::{CompiledJq, DEFAULT_MAX_JQ_DEPTH, JqCompileOptions};
use stury::lang::sq::CompiledSq;
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags as C, FormatId as F};
use stury::model::write::{WriteError, WriteOptions};
use stury::model::{NodeKind, TreeTape};
use stury::ops::query::{NdjsonTableSource, QueryEngine, QueryError, SqRunOptions, TableSource};
use stury::ops::schema::codegen::{self, CodegenOptions, CodegenTarget};
use stury::ops::schema::{InferOptions, SchemaInferrer};

use super::args::{CliOptions, QueryLang};
use super::cancel;
use super::input::{StrErr, jopts, make_engine, read_opts_from_cli};
use super::out::compact_json_scalar;

pub(crate) enum EvalError {
    Compile(String, Option<usize>),
    Runtime(String),
    Cancelled,
}

#[derive(Clone)]
pub(crate) enum CompiledQuery {
    Sq(Arc<CompiledSq>),
    Jq(Arc<CompiledJq>),
    Sql(String),
    Nav(Arc<NavPlan>),
    Peg(Arc<PegEngine>),
}

pub(crate) struct QueryInput<'a> {
    pub(crate) raw: &'a [u8],
    pub(crate) format: F,
    pub(crate) scalar: Option<&'a ScalarValue>,
    pub(crate) ndjson_rows: Option<&'a [u8]>,
    pub(crate) raw_line: bool,
}

impl<'a> QueryInput<'a> {
    pub(crate) const fn raw(raw: &'a [u8], format: F, raw_line: bool) -> Self {
        Self {
            raw,
            format,
            scalar: None,
            ndjson_rows: None,
            raw_line,
        }
    }
}

pub(crate) fn parse_query_lang(s: &str) -> Option<QueryLang> {
    match s.to_ascii_lowercase().as_str() {
        "sq" => Some(QueryLang::Sq),
        "jq" => Some(QueryLang::Jq),
        "sql" => Some(QueryLang::Sql),
        "jsonpath" | "jp" => Some(QueryLang::JsonPath),
        "xpath" | "xp" => Some(QueryLang::XPath),
        "css" => Some(QueryLang::Css),
        _ => None,
    }
}

/// Returns `(estimated_heap_bytes, node_count)` for budget enforcement.
pub(crate) fn scalar_stats(v: &ScalarValue) -> (usize, usize) {
    match v {
        ScalarValue::Utf8(s) => (24 + s.len(), 1),
        ScalarValue::Binary(b) => (24 + b.len(), 1),
        ScalarValue::List(xs) => xs.iter().fold((24, 1), |(b, n), x| {
            let (xb, xn) = scalar_stats(x);
            (b.saturating_add(xb), n.saturating_add(xn))
        }),
        ScalarValue::Struct(fs) => fs.iter().fold((24, 1), |(b, n), (k, v)| {
            let (vb, vn) = scalar_stats(v);
            (
                b.saturating_add(16 + k.len()).saturating_add(vb),
                n.saturating_add(1).saturating_add(vn),
            )
        }),
        _ => (16, 1),
    }
}

pub(crate) fn write_scalars_to_format(
    values: &[ScalarValue],
    fmt: F,
    wo: WriteOptions,
) -> Result<Vec<u8>, WriteError> {
    let mut w = make_tree_writer(fmt, wo)?;
    let mut buf = Vec::new();
    for v in values {
        w.write_scalar(v, &mut buf)?;
    }
    w.finish(&mut buf)?;
    Ok(buf)
}

fn check_cap(cur: usize, cap: Option<usize>, kind: &str) -> Result<(), String> {
    match cap {
        Some(c) if cur > c => Err(format!("{kind} ({cur}) exceeds limit ({c})")),
        _ => Ok(()),
    }
}

pub(crate) fn parse_json_tape<'a>(raw: &'a [u8], o: &CliOptions) -> Result<TreeTape<'a>, String> {
    let tape = fjson::build_with_options(raw, jopts(o.max_depth, false))
        .map_err(|e| format!("parse error: {e}"))?;
    check_cap(tape.nodes().len(), o.max_nodes, "node count (--max-nodes)")?;
    Ok(tape)
}

pub(crate) fn decode_doc_bytes(
    raw: &[u8],
    fmt: F,
    o: &CliOptions,
) -> Result<(ScalarValue, Option<Vec<u8>>), String> {
    if fmt == F::Ndjson || fmt == F::Rfc7464 {
        let delim = if fmt == F::Rfc7464 { 0x1E } else { b'\n' };
        let (mut rows, mut nd, mut nodes, mut bytes) = (
            Vec::new(),
            (fmt == F::Rfc7464).then(Vec::new),
            0usize,
            0usize,
        );
        for seg in raw.split(|&b| b == delim) {
            let t = if fmt == F::Rfc7464 {
                seg.trim_ascii()
            } else {
                seg.strip_suffix(b"\r").unwrap_or(seg)
            };
            if t.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let tape = parse_json_tape(t, o)?;
            nodes = nodes.saturating_add(tape.nodes().len());
            check_cap(nodes, o.max_nodes, "node count (--max-nodes)")?;
            let sc = tape.to_scalar(0);
            bytes = bytes.saturating_add(scalar_stats(&sc).0);
            check_cap(bytes, o.max_memory, "decoded bytes (--max-memory)")?;
            if let Some(ref mut buf) = nd {
                buf.extend_from_slice(compact_json_scalar(&sc).as_bytes());
                buf.push(b'\n');
            }
            rows.push(sc);
        }
        return Ok((
            ScalarValue::List(rows),
            if fmt == F::Ndjson {
                Some(raw.to_vec())
            } else {
                nd
            },
        ));
    }
    let (mut docs, mut bytes) = (Vec::new(), 0usize);
    for_each_doc_tape::<StrErr>(raw, fmt, &read_opts_from_cli(o), |tape, _| {
        let sc = tape.to_scalar(0);
        bytes = bytes.saturating_add(scalar_stats(&sc).0);
        check_cap(bytes, o.max_memory, "decoded bytes (--max-memory)").map_err(StrErr)?;
        docs.push(sc);
        Ok(())
    })
    .map_err(|e| format!("parse error: {}", e.0))?;
    Ok((
        match docs.len() {
            0 => ScalarValue::Null,
            1 => docs.pop().unwrap(),
            _ => ScalarValue::List(docs),
        },
        None,
    ))
}

pub(crate) fn infer_schema_str(
    raw: &[u8],
    fmt: F,
    target: CodegenTarget,
    o: &CliOptions,
) -> Result<String, String> {
    let mut inf = SchemaInferrer::new(InferOptions::default());
    let limited = o.max_depth.is_some() || o.max_nodes.is_some();
    if fmt == F::Json && !limited {
        inf.observe_json(raw).map_err(|e| e.to_string())?;
    } else if fmt == F::Ndjson && !limited {
        inf.observe_ndjson(raw).map_err(|e| e.to_string())?;
    } else if fmt == F::Ndjson {
        for line in raw.split(|&b| b == b'\n') {
            let t = line.strip_suffix(b"\r").unwrap_or(line);
            if !t.iter().all(u8::is_ascii_whitespace) {
                inf.observe_tape(&parse_json_tape(t, o)?)
                    .map_err(|e| e.to_string())?;
            }
        }
    } else {
        for_each_doc_tape::<StrErr>(raw, fmt, &read_opts_from_cli(o), |t, _| {
            inf.observe_tape(t).map_err(|e| StrErr(e.to_string()))
        })
        .map_err(|e| e.0)?;
    }
    let schema = inf.finish().map_err(|e| e.to_string())?;
    codegen::emit(&schema, target, &CodegenOptions::default()).map_err(|e| e.to_string())
}

pub(crate) fn compile_query(
    lang: QueryLang,
    expr: &str,
    o: &CliOptions,
) -> Result<CompiledQuery, EvalError> {
    let eng = make_engine(o);
    match lang {
        QueryLang::Sq => {
            let mut ro = SqRunOptions::default();
            ro.compile.shadowing_policy = o.sq_shadowing;
            ro.compile.max_depth = o.max_depth.unwrap_or(ro.compile.max_depth);
            eng.compile_sq_with_options(expr, &ro.compile)
                .map(|c| CompiledQuery::Sq(Arc::new(c)))
                .map_err(|e| EvalError::Compile(e.to_string(), None))
        }
        QueryLang::Jq => {
            let jo = JqCompileOptions {
                max_depth: o.max_depth.unwrap_or(DEFAULT_MAX_JQ_DEPTH),
                ..Default::default()
            };
            eng.compile_jq_with_options(expr, &jo)
                .map(|c| CompiledQuery::Jq(Arc::new(c)))
                .map_err(|e| EvalError::Compile(e.to_string(), None))
        }
        QueryLang::Sql => Ok(CompiledQuery::Sql(expr.to_owned())),
        QueryLang::JsonPath | QueryLang::XPath | QueryLang::Css => {
            let md = o.max_depth.unwrap_or(stury::lang::DEFAULT_MAX_QUERY_DEPTH);
            let plan = match lang {
                QueryLang::JsonPath => stury::lang::jsonpath::compile_with_depth(expr, md),
                QueryLang::XPath => stury::lang::xpath::compile_with_options(
                    expr,
                    &stury::lang::xpath::XPathOptions {
                        namespaces: o.xpath_ns.clone(),
                        max_depth: md,
                    },
                ),
                _ => stury::lang::css::compile_with_options(
                    expr,
                    &stury::lang::css::CssOptions {
                        namespaces: o.xpath_ns.clone(),
                        max_depth: md,
                        ..Default::default()
                    },
                ),
            }
            .map_err(|e| EvalError::Compile(e.to_string(), Some(e.offset)))?;
            Ok(CompiledQuery::Nav(Arc::new(plan)))
        }
        QueryLang::Peg => {
            let prog = stury::lang::peg::compile(expr)
                .map_err(|e| EvalError::Compile(e.to_string(), Some(e.offset)))?;
            PegEngine::new(prog)
                .map(|p| CompiledQuery::Peg(Arc::new(p)))
                .map_err(|e| EvalError::Compile(e.to_string(), None))
        }
    }
}

fn eval_nav_bytes(
    raw: &[u8],
    fmt: F,
    plan: &NavPlan,
    nopts: &NavOptions,
    o: &CliOptions,
) -> Result<Vec<ScalarValue>, EvalError> {
    let mut out = Vec::new();
    with_doc_tape::<(), StrErr>(raw, fmt, &read_opts_from_cli(o), |tape, _| {
        if cancel::is_cancelled() {
            return Err(StrErr("cancelled".into()));
        }
        let nr = eval_plan(tape, plan, nopts).map_err(|e| StrErr(e.to_string()))?;
        collect_nav_scalars(&nr, tape, &mut out);
        Ok(())
    })
    .map_err(|e| {
        if cancel::is_cancelled() {
            EvalError::Cancelled
        } else {
            EvalError::Runtime(e.0)
        }
    })?;
    if cancel::is_cancelled() {
        return Err(EvalError::Cancelled);
    }
    Ok(out)
}

pub(crate) fn eval_compiled(
    compiled: &CompiledQuery,
    inp: QueryInput<'_>,
    o: &CliOptions,
    eng: &QueryEngine,
    clock: &MonotonicClock,
) -> Result<Vec<ScalarValue>, EvalError> {
    if cancel::is_cancelled() {
        return Err(EvalError::Cancelled);
    }
    let to_scalar = |i: &QueryInput<'_>| -> Result<ScalarValue, EvalError> {
        if let Some(sc) = i.scalar {
            return Ok(sc.clone());
        }
        if i.raw_line {
            return Ok(ScalarValue::Utf8(
                String::from_utf8_lossy(i.raw).into_owned(),
            ));
        }
        decode_doc_bytes(i.raw, i.format, o)
            .map(|(s, _)| s)
            .map_err(EvalError::Runtime)
    };
    let map_qerr = |e: QueryError| {
        if cancel::is_query_cancelled(&e) || cancel::is_cancelled() {
            EvalError::Cancelled
        } else {
            EvalError::Runtime(e.to_string())
        }
    };

    match compiled {
        CompiledQuery::Sq(c) => {
            let mut ro = SqRunOptions {
                clock: Some(clock),
                cancel: Some(cancel::token()),
                ..Default::default()
            };
            ro.max_steps = o.max_steps.unwrap_or(ro.max_steps);
            ro.max_mem_bytes = o.max_memory.unwrap_or(ro.max_mem_bytes);
            eng.eval_compiled_sq_value(c, to_scalar(&inp)?, &ro)
                .map(|r| r.values)
                .map_err(map_qerr)
        }
        CompiledQuery::Jq(c) => {
            let mut cfg = JqRunConfig::default();
            cfg.max_steps = o.max_steps.unwrap_or(cfg.max_steps);
            cfg.max_mem_bytes = o.max_memory.unwrap_or(cfg.max_mem_bytes);
            let mut store = VmStore::new(b"");
            let in_h = store.from_scalar(&to_scalar(&inp)?);
            let mut hooks = JqRuntimeHooks {
                clock: Some(clock),
                cancel: Some(cancel::token()),
                ..Default::default()
            };
            let out = eval_jq_program(&c.program, in_h, &mut store, cfg, &mut hooks);
            if let Some(err) = out.error {
                return Err(
                    if err.kind == JqEvalErrorKind::Cancelled || cancel::is_cancelled() {
                        EvalError::Cancelled
                    } else {
                        EvalError::Runtime(err.to_string())
                    },
                );
            }
            Ok(out
                .outputs
                .into_iter()
                .map(|h| handle_to_scalar(h, &store))
                .collect())
        }
        CompiledQuery::Sql(sql) => {
            let nd = if let Some(rows) = inp.ndjson_rows {
                rows.to_vec()
            } else {
                let mut buf = Vec::new();
                let mut push = |v: &ScalarValue| {
                    buf.extend_from_slice(compact_json_scalar(v).as_bytes());
                    buf.push(b'\n');
                };
                match to_scalar(&inp)? {
                    ScalarValue::List(xs) => xs.iter().for_each(push),
                    other => push(&other),
                }
                buf
            };
            let tbl: Arc<dyn TableSource> = Arc::new(
                NdjsonTableSource::from_bytes(nd).map_err(|e| EvalError::Runtime(e.to_string()))?,
            );
            let se = make_engine(o).with_primary(tbl);
            let plan = se
                .compile_sql(sql)
                .map_err(|e| EvalError::Compile(e.to_string(), None))?;
            let res = se
                .execute(&plan, &InlineExecutor, cancel::token(), clock)
                .map_err(map_qerr)?;
            Ok(res
                .rows()
                .into_iter()
                .map(|row| {
                    ScalarValue::Struct(
                        plan.output_names
                            .iter()
                            .enumerate()
                            .map(|(i, n)| {
                                let k = if n.is_empty() {
                                    format!("col_{i}")
                                } else {
                                    n.clone()
                                };
                                (k.into(), row.get(i).cloned().unwrap_or(ScalarValue::Null))
                            })
                            .collect(),
                    )
                })
                .collect())
        }
        CompiledQuery::Nav(plan) => {
            let nopts = NavOptions {
                max_steps: o
                    .max_steps
                    .and_then(|s| usize::try_from(s).ok())
                    .unwrap_or(DEFAULT_MAX_NAV_STEPS),
                ..Default::default()
            };
            if inp.raw_line {
                let j = compact_json_scalar(&ScalarValue::Utf8(
                    String::from_utf8_lossy(inp.raw).into_owned(),
                ));
                return eval_nav_bytes(j.as_bytes(), F::Json, plan, &nopts, o);
            }
            if let Some(sc) = inp.scalar
                && (!inp.format.caps().flags.contains(C::READ_TREE)
                    || matches!(inp.format, F::Ndjson | F::Rfc7464))
            {
                return eval_nav_bytes(
                    compact_json_scalar(sc).as_bytes(),
                    F::Json,
                    plan,
                    &nopts,
                    o,
                );
            }
            eval_nav_bytes(inp.raw, inp.format, plan, &nopts, o)
        }
        CompiledQuery::Peg(peg) => {
            let mut scratch = PegScratch::new();
            let mut limits = PegLimits::default();
            limits.max_steps = o.max_steps.unwrap_or(limits.max_steps);
            limits.max_depth = o.max_depth.unwrap_or(limits.max_depth);
            match peg.parse_to_tape(inp.raw, true, &limits, &mut scratch) {
                Ok(tr) if !tr.tape.nodes().is_empty() => Ok(vec![tr.tape.to_scalar(0)]),
                Ok(_) => Ok(peg.parse(inp.raw, true, &limits, &mut scratch).map_or_else(
                    |_| Vec::new(),
                    |m| {
                        vec![ScalarValue::Utf8(
                            String::from_utf8_lossy(&inp.raw[..m.end_pos]).into_owned(),
                        )]
                    },
                )),
                Err(e) => Err(if cancel::is_cancelled() {
                    EvalError::Cancelled
                } else {
                    EvalError::Runtime(e.to_string())
                }),
            }
        }
    }
}

pub(crate) fn collect_nav_scalars(nr: &NavResult, tape: &TreeTape<'_>, out: &mut Vec<ScalarValue>) {
    let handles = match &nr.value {
        NavValue::NodeSet(h) => h,
        NavValue::Boolean(b) => return out.push(ScalarValue::Bool(*b)),
        NavValue::Number(n) => return out.push(ScalarValue::Float64(*n)),
        NavValue::String(s) => return out.push(ScalarValue::Utf8(s.clone())),
    };
    for &h in handles {
        if cancel::is_cancelled() {
            return;
        }
        let idx = h as usize;
        if idx >= tape.nodes().len() {
            continue;
        }
        match &nr.display_suffix {
            DisplaySuffix::Table => {
                if let Some(ScalarValue::List(r)) =
                    extract_display_node(tape, idx, &DisplaySuffix::Table)
                {
                    out.extend(r);
                }
            }
            DisplaySuffix::Text | DisplaySuffix::Attr(_) | DisplaySuffix::Html => {
                if let Some(txt) = extract_display_text(tape, idx, &nr.display_suffix) {
                    out.push(ScalarValue::Utf8(txt));
                }
            }
            DisplaySuffix::Json => out.push(node_pup_json(tape, idx)),
            DisplaySuffix::Default => out.push(match tape.nodes()[idx].kind() {
                Some(NodeKind::Element) => node_pup_json(tape, idx),
                Some(NodeKind::Attr) => ScalarValue::Utf8(node_text(tape, idx)),
                _ => tape.to_scalar(idx),
            }),
        }
    }
}
