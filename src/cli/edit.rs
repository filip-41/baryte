//! Lossless CST `edit` and `patch` subcommands (`EditSession`, `ops::diff::apply_patch_to_session`),
//! supporting `."quoted"`, negative array indices, `add()`, `--create`/`--upsert`, `--diff`,
//! `--verify`, `--edit-anchors`, and path-aware `did_you_mean` diagnostics.

#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::path::Path;

use stury::formats::json as fjson;
use stury::lang::did_you_mean;
use stury::model::columnar::ScalarValue;
use stury::model::cst::{SourceEncoding, SyntaxKind as SK};
use stury::model::format::{CapFlags as C, FormatId as F};
use stury::ops::diff::{DiffOp, apply_patch_to_session, parse_json_patch};
use stury::ops::edit::{
    BatchEditOp, CommitResult, EditError, EditOptions, EditSession, EditStep, EditTarget,
    InsertSpec, Position, ValueSpec,
};

use super::RunExit;
use super::args::{CliFactsPolicy, CliOptions, OutputFormat, QueryLang};
use super::cancel;
use super::config::{ProjectConfig, resolve_opt_for_file};
use super::diag::{CliError as E, EXIT_FALSE_OR_DIRTY, EXIT_OK, format_unified_diff};
use super::input::{Res, emit_bytes, input_files, map_write_err, resolve_filter};
use super::io::{open_input_raw, read_text_file, refuse_compressed_in_place};
use super::out::{OutWriter, resolve_diff_color};

enum EditOp {
    Set(Vec<Step>, ValueSpec),
    Add(Vec<Step>, ValueSpec),
    Del(Vec<Step>),
    Rename(Vec<Step>, String),
    JsonPatch(Vec<DiffOp>),
}

enum Step {
    Key(String),
    Idx(isize),
}

impl Step {
    fn display_seg(&self) -> String {
        match self {
            Self::Key(k) => k.clone(),
            Self::Idx(i) => format!("[{i}]"),
        }
    }
}

fn format_step_path(steps: &[Step]) -> String {
    let mut out = String::from(".");
    for (i, s) in steps.iter().enumerate() {
        match s {
            Step::Key(k) => {
                if i > 0 {
                    out.push('.');
                }
                if k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') && !k.is_empty() {
                    out.push_str(k);
                } else {
                    out.push('"');
                    out.push_str(k);
                    out.push('"');
                }
            }
            Step::Idx(idx) => {
                out.push_str(&format!("[{idx}]"));
            }
        }
    }
    out
}

fn seq_len_at(s: &mut EditSession, prefix: &[EditStep<'_>]) -> Option<usize> {
    let cid = s.resolve(EditTarget::Path(prefix)).ok()?;
    let nid = cid.as_node()?;
    let node = s.tree().node(nid)?;
    if !matches!(SK(node.kind), SK::ARRAY | SK::SEQUENCE) {
        return None;
    }
    // Count semantic child items via projected tape at this container.
    if let Ok((tape, _, _)) = s.project_tape() {
        let sc = tape.to_scalar(0);
        let mut cur = &sc;
        for st in prefix {
            cur = match (cur, st) {
                (ScalarValue::Struct(fs), EditStep::Key(k)) => {
                    &fs.iter().find(|(fk, _)| fk.as_ref() == *k)?.1
                }
                (ScalarValue::List(xs), EditStep::Index(i)) => xs.get(*i)?,
                _ => return None,
            };
        }
        if let ScalarValue::List(xs) = cur {
            return Some(xs.len());
        }
    }
    None
}

fn resolve_steps<'a>(s: &mut EditSession, path: &'a [Step]) -> Result<Vec<EditStep<'a>>, E> {
    let mut out = Vec::with_capacity(path.len());
    for st in path {
        out.push(match st {
            Step::Key(k) => EditStep::Key(k),
            Step::Idx(i) if *i >= 0 => EditStep::Index(*i as usize),
            Step::Idx(neg) => {
                let Some(len) = seq_len_at(s, &out) else {
                    return Err(E::runtime(format!(
                        "stury: cannot resolve negative index [{neg}] on non-array target"
                    )));
                };
                let abs = (-*neg) as usize;
                if abs > len {
                    return Err(E::runtime(format!(
                        "stury: index [{neg}] out of bounds for array of length {len}"
                    )));
                }
                EditStep::Index(len - abs)
            }
        });
    }
    Ok(out)
}

fn diagnose_edit_error(nm: &str, s: &EditSession, path: &[Step], err: EditError) -> E {
    if !matches!(err, EditError::NotFound | EditError::InvalidTarget) || path.is_empty() {
        return E::rt_at(nm, err);
    }
    let full = format_step_path(path);
    let Ok((tape, _, _)) = s.project_tape() else {
        return E::rt_at(nm, format!("{err} at path '{full}'"));
    };
    let root = tape.to_scalar(0);
    let mut cur = &root;
    for (idx, st) in path.iter().enumerate() {
        match (cur, st) {
            (ScalarValue::Struct(fs), Step::Key(k)) => {
                if let Some((_, next)) = fs.iter().find(|(fk, _)| fk.as_ref() == k.as_str()) {
                    cur = next;
                } else {
                    let keys: Vec<&str> = fs.iter().map(|(fk, _)| fk.as_ref()).collect();
                    let parent = if idx == 0 {
                        ".".to_owned()
                    } else {
                        format_step_path(&path[..idx])
                    };
                    let mut cli_err = E::rt_at(
                        nm,
                        format!("key '{k}' not found at '{parent}' (path '{full}')"),
                    );
                    if let Some(sug) = did_you_mean(k, keys.iter().copied()) {
                        cli_err = cli_err.with_hint(format!(
                            "did you mean '{sug}'? (or pass --create to insert missing keys)"
                        ));
                    } else if !keys.is_empty() {
                        let shown: Vec<&str> = keys.iter().take(8).copied().collect();
                        cli_err = cli_err.with_hint(format!(
                            "available keys: {} (or pass --create to insert missing keys)",
                            shown.join(", ")
                        ));
                    }
                    return cli_err;
                }
            }
            (ScalarValue::List(xs), Step::Idx(raw_i)) => {
                let resolved = if *raw_i >= 0 {
                    Some(*raw_i as usize)
                } else {
                    xs.len().checked_sub((-*raw_i) as usize)
                };
                if let Some(next) = resolved.and_then(|i| xs.get(i)) {
                    cur = next;
                } else {
                    return E::rt_at(
                        nm,
                        format!(
                            "index [{raw_i}] out of bounds for array of length {} (path '{full}')",
                            xs.len()
                        ),
                    );
                }
            }
            (_, st) => {
                let parent = if idx == 0 {
                    ".".to_owned()
                } else {
                    format_step_path(&path[..idx])
                };
                return E::rt_at(
                    nm,
                    format!(
                        "{err}: cannot traverse '{}' inside non-container at '{parent}' (path '{full}')",
                        st.display_seg()
                    ),
                );
            }
        }
    }
    E::rt_at(nm, format!("{err} at path '{full}'"))
}

fn find_delims(s: &str, delim: u8, once: bool) -> Vec<usize> {
    let (mut out, mut ins, mut esc, mut d) = (Vec::new(), false, false, 0usize);
    for (i, &b) in s.as_bytes().iter().enumerate() {
        if ins {
            esc = !esc && b == b'\\';
            ins = esc || b != b'"';
        } else if b == delim && d == 0 {
            out.push(i);
            if once {
                break;
            }
        } else if b == b'"' {
            ins = true;
        } else if matches!(b, b'[' | b'(' | b'{') {
            d += 1;
        } else if matches!(b, b']' | b')' | b'}') {
            d = d.saturating_sub(1);
        }
    }
    out
}

fn dec_jstr(raw: &str, ctx: &str, src: &str, off: usize) -> Result<String, E> {
    match fjson::build(raw.as_bytes()).map(|t| t.to_scalar(0)) {
        Ok(ScalarValue::Utf8(k)) => Ok(k),
        _ => Err(E::compile(
            format!("stury: invalid string key {raw} in {ctx}"),
            Some(src),
            Some(off),
        )),
    }
}

fn parse_edit_path(raw: &str) -> Result<Vec<Step>, E> {
    let s = raw.trim();
    if s == "." {
        return Ok(Vec::new());
    }
    let rest = s.strip_prefix('.').ok_or_else(|| {
        E::compile(
            format!("stury: edit path must start with '.', got '{s}'"),
            Some(raw),
            Some(0),
        )
    })?;
    let (bs, mut out, mut i) = (rest.as_bytes(), Vec::new(), 0usize);
    while i < bs.len() {
        if bs[i] == b'.' {
            i += 1;
            continue;
        }
        if bs[i] == b'"' {
            let st = i;
            i += 1;
            let mut esc = false;
            while i < bs.len() {
                if esc {
                    esc = false;
                } else if bs[i] == b'\\' {
                    esc = true;
                } else if bs[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            if i <= st + 1 || bs[i - 1] != b'"' {
                return Err(E::compile(
                    "stury: unterminated '\"' in edit path",
                    Some(raw),
                    Some(st),
                ));
            }
            out.push(Step::Key(dec_jstr(&rest[st..i], "edit path", raw, st)?));
        } else if bs[i] == b'[' {
            let st = i + 1;
            let rel = find_delims(&rest[st..], b']', true)
                .first()
                .copied()
                .ok_or_else(|| {
                    E::compile("stury: unterminated '[' in edit path", Some(raw), Some(st))
                })?;
            let inn = rest[st..st + rel].trim();
            i = st + rel + 1;
            out.push(
                if inn.starts_with('"') && inn.ends_with('"') && inn.len() >= 2 {
                    Step::Key(dec_jstr(inn, "edit path", raw, st)?)
                } else {
                    Step::Idx(inn.parse::<isize>().map_err(|_| {
                        E::compile(
                            format!("stury: invalid index '{inn}' in edit path"),
                            Some(raw),
                            Some(st),
                        )
                    })?)
                },
            );
        } else {
            let st = i;
            while i < bs.len() && bs[i] != b'.' && bs[i] != b'[' {
                i += 1;
            }
            let k = rest[st..i].trim();
            if k.is_empty() {
                return Err(E::compile(
                    "stury: empty key segment in edit path",
                    Some(raw),
                    Some(st),
                ));
            }
            out.push(Step::Key(k.into()));
        }
    }
    Ok(out)
}

fn parse_edit_script(script: &str) -> Result<Vec<EditOp>, E> {
    let tr = script.trim();
    if tr.is_empty() || tr == "." {
        return Ok(Vec::new());
    }
    let ce = |m: String| E::compile(m, Some(script), Some(0));
    if tr.starts_with('[') {
        let patch_ops = parse_json_patch(tr.as_bytes()).map_err(|e| {
            E::compile(
                format!("stury: invalid JSON patch: {e}"),
                Some(script),
                Some(0),
            )
        })?;
        return Ok(vec![EditOp::JsonPatch(patch_ops)]);
    }
    let mut start = 0;
    let mut parts: Vec<&str> = find_delims(tr, b'|', false)
        .into_iter()
        .map(|i| {
            let p = &tr[start..i];
            start = i + 1;
            p
        })
        .collect();
    parts.push(&tr[start..]);
    let mut ops = Vec::new();
    for st in parts
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != ".")
    {
        if let Some(inn) = st.strip_prefix("del(").and_then(|s| s.strip_suffix(')')) {
            ops.push(EditOp::Del(parse_edit_path(inn)?));
        } else if let Some(inn) = st.strip_prefix("add(").and_then(|s| s.strip_suffix(')'))
            && let Some(&semi) = find_delims(inn, b';', true).first()
        {
            let p = parse_edit_path(&inn[..semi])?;
            let t = fjson::build(inn[semi + 1..].trim().as_bytes()).map_err(|e| {
                E::compile(
                    format!("stury: add() value is not valid JSON: {e}"),
                    Some(script),
                    None,
                )
            })?;
            ops.push(EditOp::Add(p, ValueSpec::from_scalar(&t.to_scalar(0))));
        } else if let Some(inn) = st.strip_prefix("rename(").and_then(|s| s.strip_suffix(')'))
            && let Some(&semi) = find_delims(inn, b';', true).first()
        {
            let r = inn[semi + 1..].trim();
            let nk = if r.starts_with('"') {
                dec_jstr(r, "rename()", script, 0)?
            } else {
                r.into()
            };
            ops.push(EditOp::Rename(parse_edit_path(&inn[..semi])?, nk));
        } else if let Some(&eq) = find_delims(st, b'=', true).first() {
            let p = parse_edit_path(st[..eq].trim().trim_end_matches('|').trim())?;
            let t = fjson::build(st[eq + 1..].trim().as_bytes()).map_err(|e| {
                E::compile(
                    format!("stury: edit value is not valid JSON: {e}"),
                    Some(script),
                    None,
                )
            })?;
            ops.push(EditOp::Set(p, ValueSpec::from_scalar(&t.to_scalar(0))));
        } else {
            return Err(ce(format!("stury: unsupported edit expression '{st}'")));
        }
    }
    Ok(ops)
}

pub(crate) fn run_cst_edit_loop(
    o: &CliOptions,
    cfg: Option<&ProjectConfig>,
    mut edit_one: impl FnMut(&str, &[u8], F, EditOptions) -> Result<Result<CommitResult, RunExit>, E>,
) -> Result<(RunExit, u64, bool), E> {
    if o.in_place && (o.files.is_empty() || o.files.iter().any(|f| f == "-")) {
        return Err(E::usage(
            "stury: --in-place requires regular file path(s) and cannot be used with stdin ('-')",
        ));
    }
    let tf = match o.to {
        Some(OutputFormat::Format(f)) => Some(f),
        Some(OutputFormat::Raw | OutputFormat::Table) => {
            return Err(E::usage(
                "stury: edit/patch does not support '--to raw' or '--to table'",
            ));
        }
        None => None,
    };
    let (mut dirty_any, mut docs, mut out) = (false, 0u64, OutWriter::for_options(o)?);
    let diff_color = resolve_diff_color(o);
    for fp in input_files(o) {
        cancel::check_cancelled()?;
        let eff = resolve_opt_for_file(o, cfg, fp);
        let eo = EditOptions {
            target_format: tf,
            verify: eff.verify,
            edit_anchors: eff.edit_anchors,
            ..Default::default()
        };
        let mut src = open_input_raw(fp, eff.max_memory, eff.from)?;
        refuse_compressed_in_place(&src, &eff)?;
        let (nm, fmt) = (src.name().to_owned(), src.detect_format(eff.from, fp));
        let raw = src.read_all_bounded(eff.max_memory)?;
        if !fmt.caps().flags.contains(C::HAS_CST) {
            return Err(E::rt_at(
                &nm,
                format!("lossless edit is not supported for format '{}'", fmt.name()),
            ));
        }
        docs += 1;
        let commit = match edit_one(&nm, &raw, fmt, eo)? {
            Ok(c) => c,
            Err(ex) => return Ok((ex, docs, dirty_any)),
        };
        if !commit.dropped.is_empty() {
            match eff.facts_policy {
                CliFactsPolicy::Strict => {
                    return Err(E::rt_at(
                        &nm,
                        format!(
                            "--facts-policy strict: conversion would drop semantic facts: {}",
                            commit.dropped
                        ),
                    )
                    .with_hint("pass --facts-policy drop to allow dropping unsupported facts"));
                }
                CliFactsPolicy::Warn => {
                    let _ = writeln!(
                        io::stderr().lock(),
                        "stury: warning: {nm}: edit dropped semantic facts: {}",
                        commit.dropped
                    );
                }
                CliFactsPolicy::Preserve | CliFactsPolicy::Drop => {}
            }
        }
        let utf8_no_bom = matches!(commit.encoding, SourceEncoding::Utf8 { has_bom: false });
        let encoded;
        let bytes: &[u8] = if utf8_no_bom {
            &commit.bytes
        } else {
            encoded = commit.render_original_encoding();
            &encoded
        };
        if !o.check && !o.diff_preview && !o.in_place {
            if let Some(ex) = emit_bytes(o, fp, bytes, &mut out)? {
                return Ok((ex, docs, dirty_any));
            }
            continue;
        }
        let dirty = bytes != raw.as_slice();
        if o.check {
            if dirty {
                let _ = writeln!(io::stderr().lock(), "would modify: {nm}");
            }
            dirty_any |= dirty;
        } else if o.diff_preview {
            dirty_any |= dirty;
            if dirty {
                let udiff = format_unified_diff(&nm, &raw, bytes, diff_color);
                if let Some(ex) = emit_bytes(o, fp, udiff.as_bytes(), &mut out)? {
                    return Ok((ex, docs, dirty_any));
                }
            }
        } else if dirty && let Some(ex) = emit_bytes(o, fp, bytes, &mut out)? {
            return Ok((ex, docs, dirty_any));
        }
    }
    if !o.in_place
        && !o.check
        && (!o.diff_preview || dirty_any || o.output_file.is_some())
        && let Err(e) = out.flush_final()
    {
        return match map_write_err(stury::model::write::WriteError::Io(e)) {
            Ok(ex) => Ok((ex, docs, dirty_any)),
            Err(err) => Err(err),
        };
    }
    Ok((
        RunExit::Code(if (o.check || o.diff_preview) && dirty_any {
            EXIT_FALSE_OR_DIRTY
        } else {
            EXIT_OK
        }),
        docs,
        dirty_any,
    ))
}

fn try_fast_edit(
    fmt: F,
    raw: &[u8],
    ops: &[EditOp],
    eo: EditOptions,
) -> Result<Option<CommitResult>, EditError> {
    if eo.verify || eo.edit_anchors {
        return Ok(None);
    }
    let svs: Option<Vec<Vec<EditStep<'_>>>> = ops
        .iter()
        .map(|op| match op {
            EditOp::Set(p, _) | EditOp::Rename(p, _) => p
                .iter()
                .map(|s| match s {
                    Step::Key(k) => Some(EditStep::Key(k)),
                    Step::Idx(i) if *i >= 0 => Some(EditStep::Index(*i as usize)),
                    Step::Idx(_) => None,
                })
                .collect(),
            EditOp::Add(..) | EditOp::Del(_) | EditOp::JsonPatch(_) => None,
        })
        .collect();
    let Some(svs) = svs else {
        return Ok(None);
    };
    let bops: Vec<_> = ops
        .iter()
        .zip(&svs)
        .map(|(op, path)| match op {
            EditOp::Set(_, v) => BatchEditOp::Set {
                path,
                value: v.clone(),
            },
            EditOp::Rename(_, k) => BatchEditOp::Rename { path, new_key: k },
            EditOp::Add(..) | EditOp::Del(_) | EditOp::JsonPatch(_) => unreachable!(),
        })
        .collect();
    match fmt {
        F::Json => EditSession::try_fast_json_commit(raw, &bops, eo),
        F::Hcl => EditSession::try_fast_hcl_commit(raw, &bops, eo),
        _ => Ok(None),
    }
}

pub(crate) fn is_sq_edit_script(o: &CliOptions, script: &str) -> bool {
    if o.explicit_lang {
        return o.lang == QueryLang::Sq;
    }
    if o.filter_file.as_deref().is_some_and(|p| {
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
        || t.starts_with("add(")
        || t.starts_with("rename("))
}

pub(crate) fn run_edit_cst_ops(o: &CliOptions, script: &str, cfg: Option<&ProjectConfig>) -> Res {
    let ops = parse_edit_script(script)?;
    let (ex, _, _) = run_cst_edit_loop(o, cfg, |nm, raw, fmt, eo| {
        let ee = |e: EditError| E::rt_at(nm, e);
        if !o.create
            && matches!(fmt, F::Json | F::Hcl)
            && let Some(c) = try_fast_edit(fmt, raw, &ops, eo).map_err(ee)?
        {
            return Ok(Ok(c));
        }
        let mut s = EditSession::parse_encoded(raw, None, fmt).map_err(ee)?;
        s.set_edit_anchors(eo.edit_anchors);
        for op in &ops {
            match op {
                EditOp::JsonPatch(patch_ops) => {
                    apply_patch_to_session(&mut s, patch_ops).map_err(|e| E::rt_at(nm, e))?;
                }
                EditOp::Set(p, v) => {
                    let st = resolve_steps(&mut s, p)?;
                    let res = if o.create {
                        s.set_path(&st, v.clone(), true)
                    } else {
                        s.set(EditTarget::Path(&st), v.clone())
                    };
                    res.map_err(|e| diagnose_edit_error(nm, &s, p, e))?;
                }
                EditOp::Add(p, v) => {
                    let Some((leaf, parent)) = p.split_last() else {
                        return Err(E::rt_at(nm, EditError::InvalidTarget));
                    };
                    if let Step::Idx(raw_i) = leaf {
                        let parent_st = resolve_steps(&mut s, parent)?;
                        let Some(len) = seq_len_at(&mut s, &parent_st) else {
                            return Err(diagnose_edit_error(nm, &s, p, EditError::InvalidTarget));
                        };
                        let idx = if *raw_i >= 0 {
                            let i = *raw_i as usize;
                            if i > len {
                                return Err(diagnose_edit_error(nm, &s, p, EditError::NotFound));
                            }
                            i
                        } else {
                            let abs = (-*raw_i) as usize;
                            if abs > len {
                                return Err(diagnose_edit_error(nm, &s, p, EditError::NotFound));
                            }
                            len - abs
                        };
                        let _ = s
                            .insert(
                                EditTarget::Path(&parent_st),
                                Position::At(idx),
                                InsertSpec::Item(v.clone()),
                            )
                            .map_err(|e| diagnose_edit_error(nm, &s, p, e))?;
                    } else {
                        let st = resolve_steps(&mut s, p)?;
                        s.set_path(&st, v.clone(), o.create)
                            .map_err(|e| diagnose_edit_error(nm, &s, p, e))?;
                    }
                }
                EditOp::Del(p) => {
                    let st = resolve_steps(&mut s, p)?;
                    s.delete(EditTarget::Path(&st))
                        .map_err(|e| diagnose_edit_error(nm, &s, p, e))?;
                }
                EditOp::Rename(p, k) => {
                    let st = resolve_steps(&mut s, p)?;
                    s.rename(EditTarget::Path(&st), k)
                        .map_err(|e| diagnose_edit_error(nm, &s, p, e))?;
                }
            }
        }
        s.commit(eo).map(Ok).map_err(ee)
    })?;
    Ok(ex)
}

pub(crate) fn run_patch(o: &CliOptions, cfg: Option<&ProjectConfig>) -> Res {
    let raw_patch = if let Some(ref fp) = o.filter_file {
        read_text_file(fp, o.max_memory)?
    } else if let Some(ref arg) = o.filter {
        let tr = arg.trim_start();
        if tr.starts_with('[') {
            arg.clone()
        } else {
            read_text_file(arg, o.max_memory)?
        }
    } else {
        return Err(E::usage(
            "stury: patch requires a JSON Patch argument or -f PATCH_FILE (stury patch PATCH [FILE...])",
        ));
    };
    let patch_ops = parse_json_patch(raw_patch.as_bytes()).map_err(|e| {
        E::compile(
            format!("stury: invalid JSON patch: {e}"),
            Some(&raw_patch),
            Some(0),
        )
    })?;
    let (ex, _, _) = run_cst_edit_loop(o, cfg, |nm, raw, fmt, eo| {
        let mut s = EditSession::parse_encoded(raw, None, fmt).map_err(|e| E::rt_at(nm, e))?;
        s.set_edit_anchors(eo.edit_anchors);
        apply_patch_to_session(&mut s, &patch_ops).map_err(|e| E::rt_at(nm, e))?;
        s.commit(eo).map(Ok).map_err(|e| E::rt_at(nm, e))
    })?;
    Ok(ex)
}

pub(crate) fn validate_edit_lang(o: &CliOptions) -> Result<(String, String), E> {
    if o.explicit_lang && !matches!(o.lang, QueryLang::Sq | QueryLang::Jq) {
        return Err(E::usage(format!(
            "stury: edit does not support --{} (use --sq or --jq)",
            o.lang.name()
        )));
    }
    if o.explicit_lang && o.lang == QueryLang::Sq && o.filter.is_none() && o.filter_file.is_none() {
        return Err(E::usage(
            "stury: edit --sq requires an update expression or -f FILE",
        ));
    }
    resolve_filter(o)
}
