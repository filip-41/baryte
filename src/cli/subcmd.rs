//! `fmt`, `diff`, and `merge` CLI subcommands wired onto `formats::dispatch`, `stury::convert`,
//! and `ops::diff`.

#![forbid(unsafe_code)]

use std::fmt::Display;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use stury::engine::{EngineError, PipelineGraph, Sink, WriterBatchSink};
use stury::formats::dispatch::{ReadOptions, for_each_doc_tape, with_doc_tape};
use stury::formats::{make_batch_writer, make_tree_writer};
use stury::host::{ByteWrite, IoError, NeverCancel, NoopClock, OwnedReadAt};
use stury::model::columnar::ScalarValue;
use stury::model::format::{CapFlags as C, FormatId as F};

use super::RunExit;
use super::args::{CliFactsPolicy as FP, CliOptions, MergeStrategyArg as MS, OutputFormat};
use super::diag::{CliError as E, EXIT_FALSE_OR_DIRTY, EXIT_OK};
use super::dispatch::{
    emit_bytes, input_files, map_write_err, scan_table_to_scalar_rows, source_err_to_cli,
    table_source_from_input,
};
use super::io::{InputSource, LazyExecutor, open_input};
use super::render::{OutWriter, build_write_options_for};

type Res = Result<RunExit, E>;

enum FE {
    Src(stury::model::SourceError),
    Cli(E),
}
impl From<stury::model::SourceError> for FE {
    fn from(e: stury::model::SourceError) -> Self {
        Self::Src(e)
    }
}

struct SharedWrite<W>(Arc<Mutex<W>>);

impl<W> Clone for SharedWrite<W> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<W: ByteWrite + Send> ByteWrite for SharedWrite<W> {
    fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).write(buf)
    }
    fn write_all(&mut self, buf: &[u8]) -> Result<(), IoError> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_all(buf)
    }
    fn flush(&mut self) -> Result<(), IoError> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).flush()
    }
}

fn stream_table_to_batch<W: ByteWrite + Send + 'static>(
    src: InputSource,
    in_f: F,
    out_f: F,
    o: &CliOptions,
    wo: stury::model::write::WriteOptions,
    ex: &LazyExecutor,
    dst: SharedWrite<W>,
) -> Result<Option<RunExit>, E> {
    let (nm, len) = (src.name().to_owned(), src.byte_len());
    let tbl = table_source_from_input(src, in_f, o)?;
    let exec = ex.select(len);
    let ms = tbl
        .open_source(None, &[], None, None, exec, &NeverCancel)
        .map_err(|e| E::rt_at(&nm, e))?;
    let cols = tbl.table_schema().columns;
    let names: Vec<String> = cols.iter().map(|c| c.name.clone()).collect();
    let schema = cols.into_iter().map(|c| c.logical_type).collect();
    let writer = make_batch_writer(out_f, wo).map_err(|e| E::rt_at(&nm, e))?;
    let sink = WriterBatchSink::new(writer, dst, names, schema).into_parallel_sink();
    match PipelineGraph::new()
        .with_sink(Sink::Custom(sink))
        .execute_dag(&[ms.as_ref()], exec, &NeverCancel, &NoopClock)
    {
        Ok(_) => Ok(None),
        Err(EngineError::Io(IoError::BrokenPipe)) => Ok(Some(RunExit::BrokenPipe)),
        Err(e) => Err(E::rt_at(&nm, e)),
    }
}

fn format_one(
    mut src: InputSource,
    in_f: F,
    out_f: F,
    o: &CliOptions,
    ex: &LazyExecutor,
) -> Result<(Vec<u8>, Option<Vec<u8>>), E> {
    let (nm, len) = (src.name().to_owned(), src.byte_len());
    let (ff, tf) = (in_f.caps().flags, out_f.caps().flags);
    let wo = build_write_options_for(o, out_f);
    let at = |e: &dyn Display| E::rt_at(&nm, e);
    let custom_tbl = (matches!(in_f, F::Csv | F::Tsv)
        && (o.no_header || o.ragged || o.delimiter.is_some()))
        || (matches!(in_f, F::Xlsx | F::Ods) && o.no_header);
    let table_to_batch = ff.contains(C::READ_TABLE)
        && tf.contains(C::WRITE_BATCH)
        && out_f != F::Json
        && !(ff.contains(C::READ_TREE) && tf.contains(C::WRITE_TREE))
        && in_f != F::Ndjson;

    if table_to_batch {
        let orig = if o.check || o.in_place {
            let b = src.read_all_bounded(o.max_memory)?;
            let reader = Arc::new(OwnedReadAt::from_vec(b.clone()));
            src = InputSource::Random {
                len: b.len() as u64,
                reader,
                name: nm.clone(),
            };
            Some(b)
        } else {
            None
        };
        let buf = SharedWrite(Arc::new(Mutex::new(Vec::new())));
        let _ = stream_table_to_batch(src, in_f, out_f, o, wo, ex, buf.clone())?;
        let out = Arc::try_unwrap(buf.0)
            .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()))
            .unwrap_or_else(|a| a.lock().unwrap_or_else(|e| e.into_inner()).clone());
        return Ok((out, orig));
    }

    if o.facts_policy == FP::Drop
        && ff.contains(C::READ_TREE)
        && tf.contains(C::WRITE_TREE)
        && !in_f.caps().native_facts.is_empty()
        && !out_f.caps().native_facts.is_empty()
    {
        let raw = src.read_all_bounded(o.max_memory)?;
        let ro = ReadOptions {
            preserve_facts: false,
            delimiter: o.delimiter,
        };
        let mut tw = make_tree_writer(out_f, wo).map_err(|e| at(&e))?;
        let (mut out, mut docs) = (Vec::new(), 0usize);
        for_each_doc_tape::<FE>(&raw, in_f, &ro, |t, _| {
            docs += 1;
            if docs > 1 && !tf.contains(C::MULTI_DOC) {
                return Err(FE::Cli(E::rt_at(
                    &nm,
                    "target format does not support multiple documents",
                )));
            }
            tw.write_tree(t, None, &mut out)
                .map_err(|e| FE::Cli(at(&e)))?;
            Ok(())
        })
        .map_err(|e| match e {
            FE::Src(s) => source_err_to_cli(&nm, s),
            FE::Cli(c) => c,
        })?;
        tw.finish(&mut out).map_err(|e| at(&e))?;
        return Ok((out, Some(raw)));
    }

    if !custom_tbl {
        let raw = src.read_all_bounded(o.max_memory)?;
        let out = stury::convert(&raw, in_f, out_f, &wo).map_err(|e| {
            if o.facts_policy == FP::Strict && e.message().contains("semantic facts") {
                E::rt_at(&nm, format!("--facts-policy strict: {e}"))
            } else {
                at(&e)
            }
        })?;
        return Ok((out, Some(raw)));
    }

    let orig = if o.check || o.in_place {
        let b = src.read_all_bounded(o.max_memory)?;
        let reader = Arc::new(OwnedReadAt::from_vec(b.clone()));
        src = InputSource::Random {
            len: b.len() as u64,
            reader,
            name: nm.clone(),
        };
        Some(b)
    } else {
        None
    };
    let tbl = table_source_from_input(src, in_f, o)?;
    let mut rows = Vec::new();
    scan_table_to_scalar_rows(tbl.as_ref(), ex.select(len), &nm, &mut rows)?;
    let mut out = Vec::new();
    let mut w = make_tree_writer(out_f, wo).map_err(|e| at(&e))?;
    if tf.contains(C::MULTI_DOC) {
        for r in &rows {
            w.write_scalar(r, &mut out).map_err(|e| at(&e))?;
        }
    } else {
        w.write_scalar(&ScalarValue::List(rows), &mut out)
            .map_err(|e| at(&e))?;
    }
    w.finish(&mut out).map_err(|e| at(&e))?;
    Ok((out, orig))
}

pub(crate) fn run_fmt(o: &CliOptions) -> Res {
    if o.in_place && (o.files.is_empty() || o.files.iter().any(|f| f == "-")) {
        return Err(E::usage("stury: --in-place requires regular file path(s)"));
    }
    let (ex, mut out, mut dirty_any) = (
        LazyExecutor::new(o.threads),
        OutWriter::new(o.unbuffered),
        false,
    );
    for fp in input_files(o) {
        let mut src = open_input(fp)?;
        let in_f = src.detect_format(o.from, fp);
        let out_f = match o.to {
            Some(OutputFormat::Format(f)) => f,
            Some(OutputFormat::Raw) => {
                return Err(E::usage("stury: fmt does not support '--to raw'"));
            }
            None if in_f.caps().flags.intersects(C::WRITE_TREE | C::WRITE_BATCH) => in_f,
            None => F::Json,
        };
        let (ff, tf) = (in_f.caps().flags, out_f.caps().flags);
        let stream_direct = !o.check
            && !o.in_place
            && ff.contains(C::READ_TABLE)
            && tf.contains(C::WRITE_BATCH)
            && out_f != F::Json
            && !(ff.contains(C::READ_TREE) && tf.contains(C::WRITE_TREE))
            && in_f != F::Ndjson;
        if stream_direct {
            let wo = build_write_options_for(o, out_f);
            let shared = SharedWrite(Arc::new(Mutex::new(OutWriter::new(o.unbuffered))));
            if let Some(ex) = stream_table_to_batch(src, in_f, out_f, o, wo, &ex, shared.clone())? {
                return Ok(ex);
            }
            if let Err(e) = shared
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .flush_final()
            {
                return map_write_err(stury::model::write::WriteError::Io(e));
            }
            continue;
        }
        let (fmt_b, orig) = format_one(src, in_f, out_f, o, &ex)?;
        let dirty = orig.as_deref() != Some(fmt_b.as_slice());
        if o.check {
            dirty_any |= dirty;
        } else if (!o.in_place || dirty)
            && let Some(e) = emit_bytes(o, fp, &fmt_b, &mut out)?
        {
            return Ok(e);
        }
    }
    Ok(RunExit::Code(if o.check && dirty_any {
        EXIT_FALSE_OR_DIRTY
    } else {
        EXIT_OK
    }))
}

fn jcompact(sc: &ScalarValue) -> String {
    let mut b = Vec::new();
    let wo = stury::model::write::WriteOptions {
        compact: true,
        ..Default::default()
    };
    if let Ok(mut w) = make_tree_writer(F::Json, wo) {
        let _ = w.write_scalar(sc, &mut b);
    }
    String::from_utf8(b)
        .unwrap_or_default()
        .trim_end_matches('\n')
        .to_owned()
}

fn parse_dv(b: &[u8], fmt: F, nm: &str) -> Result<stury::ops::diff::DiffValue, E> {
    with_doc_tape::<_, stury::model::SourceError>(b, fmt, &ReadOptions::default(), |t, _| {
        Ok(stury::ops::diff::DiffValue::from_tape(t, 0))
    })
    .map_err(|e| source_err_to_cli(nm, e))
}

fn parse_multi_dv(b: &[u8], fmt: F, nm: &str) -> Result<Vec<stury::ops::diff::DiffValue>, E> {
    let mut docs = Vec::new();
    for_each_doc_tape::<stury::model::SourceError>(b, fmt, &ReadOptions::default(), |t, _| {
        docs.push(stury::ops::diff::DiffValue::from_tape(t, 0));
        Ok(())
    })
    .map_err(|e| source_err_to_cli(nm, e))?;
    Ok(docs)
}

pub(crate) fn run_diff(o: &CliOptions) -> Res {
    use stury::ops::diff::{
        DEFAULT_MAX_DEPTH, DiffOp as DO, DiffOptions, DiffValue as DV, diff_batches, diff_tapes,
        diff_to_json_patch, diff_values,
    };
    if o.files.len() != 2 {
        return Err(E::usage(
            "stury: diff expects two inputs: stury diff [OPTIONS] OLD NEW",
        ));
    }
    let (po, pn) = (o.files[0].as_str(), o.files[1].as_str());
    let (mut so, mut sn) = (open_input(Some(po))?, open_input(Some(pn))?);
    let (fo, fn_) = (
        so.detect_format(o.from, Some(po)),
        sn.detect_format(o.from, Some(pn)),
    );
    let (pool, mut out) = (LazyExecutor::new(o.threads), OutWriter::new(o.unbuffered));

    if !o.keys.is_empty()
        && !o.emit_patch
        && fo.caps().flags.contains(C::READ_TABLE)
        && fn_.caps().flags.contains(C::READ_TABLE)
    {
        let (lt, rt) = (
            table_source_from_input(so, fo, o)?,
            table_source_from_input(sn, fn_, o)?,
        );
        let cols = lt.table_schema().columns;
        let keys: Vec<usize> = o
            .keys
            .iter()
            .map(|k| {
                cols.iter()
                    .position(|c| c.name == *k)
                    .or_else(|| k.parse::<usize>().ok().filter(|&i| i < cols.len()))
                    .ok_or_else(|| E::usage(format!("stury: diff --key '{k}' not found in '{po}'")))
            })
            .collect::<Result<_, _>>()?;
        let ex = pool.select(None);
        let lbs = lt
            .scan(None, &[], ex, &NeverCancel)
            .map_err(|e| E::rt_at(po, e))?;
        let rbs = rt
            .scan(None, &[], ex, &NeverCancel)
            .map_err(|e| E::rt_at(pn, e))?;
        let r = diff_batches(&lbs, &rbs, &keys).map_err(E::rt)?;
        let eq = r.added.is_empty() && r.removed.is_empty() && r.modified.is_empty();
        let mods: Vec<String> = r
            .modified
            .iter()
            .map(|m| {
                let cs: Vec<String> = m
                    .changed_columns
                    .iter()
                    .map(|&ci| {
                        jcompact(&ScalarValue::Utf8(
                            cols.get(ci)
                                .map_or_else(|| format!("col_{ci}"), |c| c.name.clone()),
                        ))
                    })
                    .collect();
                format!(
                    "{{\"left_row\":{},\"right_row\":{},\"changed_columns\":[{}]}}",
                    m.left_row,
                    m.right_row,
                    cs.join(",")
                )
            })
            .collect();
        let s = format!(
            "{{\"added\":{:?},\"removed\":{:?},\"modified\":[{}],\"unchanged\":{}}}\n",
            r.added,
            r.removed,
            mods.join(","),
            r.unchanged
        );
        if let Some(ex) = emit_bytes(o, None, s.as_bytes(), &mut out)? {
            return Ok(ex);
        }
        return Ok(RunExit::Code(if eq {
            EXIT_OK
        } else {
            EXIT_FALSE_OR_DIRTY
        }));
    }

    let dopts = DiffOptions {
        array_key: o.keys.first().map(String::as_str),
        max_depth: o.max_depth.unwrap_or(DEFAULT_MAX_DEPTH),
        include_old_values: !o.emit_patch,
        ..Default::default()
    };
    let (fo_fl, fn_fl) = (fo.caps().flags, fn_.caps().flags);
    let ops = if fo_fl.contains(C::READ_TREE) && fn_fl.contains(C::READ_TREE) {
        let (bo, bn) = (
            so.read_all_bounded(o.max_memory)?,
            sn.read_all_bounded(o.max_memory)?,
        );
        if !fo_fl.contains(C::MULTI_DOC) && !fn_fl.contains(C::MULTI_DOC) {
            let ro = ReadOptions::default();
            with_doc_tape::<Vec<DO>, FE>(&bo, fo, &ro, |to, _| {
                with_doc_tape::<Vec<DO>, FE>(&bn, fn_, &ro, |tn, _| {
                    diff_tapes(to, tn, &dopts).map_err(|e| FE::Cli(E::rt(e)))
                })
                .map_err(|e| match e {
                    FE::Src(s) => FE::Cli(source_err_to_cli(pn, s)),
                    FE::Cli(c) => FE::Cli(c),
                })
            })
            .map_err(|e| match e {
                FE::Src(s) => source_err_to_cli(po, s),
                FE::Cli(c) => c,
            })?
        } else {
            let (mut do_, mut dn) = (parse_multi_dv(&bo, fo, po)?, parse_multi_dv(&bn, fn_, pn)?);
            if do_.len() == 1 && dn.len() == 1 {
                diff_values(&do_.pop().unwrap(), &dn.pop().unwrap(), &dopts).map_err(E::rt)?
            } else {
                diff_values(&DV::Array(do_), &DV::Array(dn), &dopts).map_err(E::rt)?
            }
        }
    } else {
        let load = |src: InputSource, fmt: F, p: &str| -> Result<DV, E> {
            if fmt.caps().flags.contains(C::READ_TREE) {
                let mut docs = parse_multi_dv(&src.read_all_bounded(o.max_memory)?, fmt, p)?;
                return Ok(if docs.len() == 1 {
                    docs.pop().unwrap()
                } else {
                    DV::Array(docs)
                });
            }
            let mut rows = Vec::new();
            let tbl = table_source_from_input(src, fmt, o)?;
            scan_table_to_scalar_rows(tbl.as_ref(), pool.select(None), p, &mut rows)?;
            Ok(DV::from_scalar(&ScalarValue::List(rows)))
        };
        diff_values(&load(so, fo, po)?, &load(sn, fn_, pn)?, &dopts).map_err(E::rt)?
    };
    let text = if o.emit_patch {
        format!("{}\n", diff_to_json_patch(&ops).map_err(E::rt)?)
    } else {
        let sc = |v: &DV| jcompact(&v.to_scalar());
        ops.iter()
            .map(|op| match op {
                DO::Add { path, value } => format!("+ {path}: {}\n", sc(value)),
                DO::Remove { path } => format!("- {path}\n"),
                DO::Replace {
                    path,
                    old_value: Some(old),
                    value,
                } => format!("~ {path}: {} -> {}\n", sc(old), sc(value)),
                DO::Replace { path, value, .. } => format!("~ {path}: {}\n", sc(value)),
                DO::Move { from, path } => format!("> {from} -> {path}\n"),
                DO::Copy { from, path } => format!("= {from} -> {path}\n"),
                DO::Test { path, value } => format!("? {path}: {}\n", sc(value)),
            })
            .collect()
    };
    if !text.is_empty()
        && let Some(ex) = emit_bytes(o, None, text.as_bytes(), &mut out)?
    {
        return Ok(ex);
    }
    Ok(RunExit::Code(if ops.is_empty() {
        EXIT_OK
    } else {
        EXIT_FALSE_OR_DIRTY
    }))
}

pub(crate) fn run_merge(o: &CliOptions) -> Res {
    use stury::ops::diff::{
        ConflictStrategy as CS, DEFAULT_MAX_DEPTH, MergeOptions, MergeResult, merge_cst,
        merge_values,
    };
    if o.files.len() != 3 {
        return Err(E::usage(
            "stury: merge expects three inputs: stury merge [OPTIONS] BASE OURS THEIRS",
        ));
    }
    let (pb, po, pt) = (
        o.files[0].as_str(),
        o.files[1].as_str(),
        o.files[2].as_str(),
    );
    let (sb, mut so, st) = (
        open_input(Some(pb))?,
        open_input(Some(po))?,
        open_input(Some(pt))?,
    );
    let fmt = so.detect_format(o.from, Some(po));
    let (base, ours, theirs) = (
        sb.read_all_bounded(o.max_memory)?,
        so.read_all_bounded(o.max_memory)?,
        st.read_all_bounded(o.max_memory)?,
    );
    let strategy = match o.merge_strategy {
        MS::Strict => CS::Fail,
        MS::Ours => CS::Ours,
        MS::Theirs => CS::Theirs,
        MS::ConflictMarkers => CS::Markers,
    };
    let mopts = MergeOptions {
        strategy,
        array_key: o.keys.first().map(String::as_str),
        max_depth: o.max_depth.unwrap_or(DEFAULT_MAX_DEPTH),
        ..Default::default()
    };
    let mut out = OutWriter::new(o.unbuffered);
    let log_cs = |cs: &[stury::ops::diff::MergeConflict]| {
        let mut se = io::stderr().lock();
        for c in cs {
            let _ = writeln!(
                se,
                "stury: conflict at {} ({:?}): {}",
                c.path, c.kind, c.message
            );
        }
    };
    if fmt.caps().flags.contains(C::HAS_CST) {
        return match merge_cst(&base, &ours, &theirs, fmt, &mopts).map_err(E::rt)? {
            MergeResult::Clean(b) => {
                Ok(emit_bytes(o, Some(po), &b, &mut out)?.unwrap_or(RunExit::Code(EXIT_OK)))
            }
            MergeResult::Conflicts { output, conflicts } => {
                log_cs(&conflicts);
                if strategy == CS::Markers
                    && let Some(ex) = emit_bytes(o, Some(po), &output, &mut out)?
                {
                    return Ok(ex);
                }
                Ok(RunExit::Code(EXIT_FALSE_OR_DIRTY))
            }
        };
    }
    if fmt.caps().flags.contains(C::READ_TREE | C::WRITE_TREE) {
        let (vb, vo, vt) = (
            parse_dv(&base, fmt, pb)?,
            parse_dv(&ours, fmt, po)?,
            parse_dv(&theirs, fmt, pt)?,
        );
        let (m, cs) = merge_values(&vb, &vo, &vt, &mopts).map_err(E::rt)?;
        if !cs.is_empty() {
            log_cs(&cs);
            return Ok(RunExit::Code(EXIT_FALSE_OR_DIRTY));
        }
        let mut buf = Vec::new();
        let mut w = make_tree_writer(fmt, build_write_options_for(o, fmt)).map_err(E::use_err)?;
        w.write_scalar(&m.to_scalar(), &mut buf)
            .and_then(|_| w.finish(&mut buf))
            .map_err(E::rt)?;
        return Ok(emit_bytes(o, Some(po), &buf, &mut out)?.unwrap_or(RunExit::Code(EXIT_OK)));
    }
    Err(E::usage(format!(
        "stury: merge does not support format '{}'",
        fmt.name()
    )))
}
