//! Regex, glob, structural pattern, PEG, and recursive tree search builtins for `EvalDialect::Sq`.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};

use crate::engine::auto::{CompiledRegex, RegexOptions, RegexScratch};
use crate::ir::Op;
use crate::ir::{JqProgram, SqPatternKind, SqPatternSpec, SqSpecs, SqStructPat};
use crate::model::NodeKind as NK;
use crate::model::facts::FactKind;

use super::super::jq::{EvalLimits, eval_fact_step, write_handle_json_with_work};
use super::super::jq_exec::JqRuntimeHooks;
use super::super::store::{MAX_JSON_DEPTH, VmStore};
use super::super::value::{ValueHandle as VH, ValueTag as VT};
use super::dispatch::host_mut;
use super::{Cx, SqBuiltinOut, SqHostHook};
use super::{
    as_i64, check_sq_mem, make_obj, next_char_pos, obj, unwrap_val, vh_str, vh_to_arr, vh_to_obj,
};

pub(super) fn eval_regex_builtin(
    id: u16,
    c: &mut Cx<'_, '_>,
    prog: &JqProgram,
    hooks: &mut JqRuntimeHooks<'_>,
    limits: EvalLimits<'_>,
) -> Result<SqBuiltinOut, String> {
    let s = c.s(0)?;
    let (flags_arg, is_match) = match id {
        Op::SQ_BI_REGEX_MATCH | Op::SQ_BI_REGEX_CAPTURE => (c.args.get(2).copied(), true),
        _ => (c.args.get(3).copied(), false),
    };
    let (re, typed) = compile_regex_arg(c.a(1), flags_arg, prog, c.st, hooks)?;
    let mut sc = re.new_scratch();
    let mut work = 0usize;
    if !is_match {
        let repl = c.s(2)?;
        let out = regex_replace_typed(
            &re,
            &mut sc,
            &s,
            &repl,
            id == Op::SQ_BI_REGEX_REPLACE_ALL,
            &typed,
            &mut work,
            limits,
        )?;
        return c.so(out.as_bytes());
    }
    let Some((ms, me, caps)) =
        regex_find_typed(&re, &mut sc, &s, 0, &typed, c.st, &mut work, limits)?
    else {
        return Ok(SqBuiltinOut::One(VH::ABSENT));
    };
    let caps_obj = make_obj(caps, c.st);
    if id == Op::SQ_BI_REGEX_CAPTURE {
        return Ok(SqBuiltinOut::One(caps_obj));
    }
    let matched = c.st.alloc_owned_str(&s.as_bytes()[ms..me]);
    Ok(SqBuiltinOut::One(obj!(c.st;
        "string" => matched,
        "offset" => VH::from_i64(s[..ms].chars().count() as i64),
        "length" => VH::from_i64(s[ms..me].chars().count() as i64),
        "captures" => caps_obj,
    )))
}

pub(super) fn eval_parse_builtin(
    fallible: bool,
    args: &[VH],
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<VH, String> {
    let Some(text) = vh_str(args[0], st) else {
        return if fallible {
            Ok(VH::ABSENT)
        } else {
            Err(String::from("parse() expects string input"))
        };
    };
    let Some(spec) = args[1]
        .as_pattern()
        .and_then(|(_, s)| prog.patterns.get(s as usize))
        .filter(|s| s.kind == SqPatternKind::Peg)
    else {
        return Err(String::from("parse() expects a ~peg{...} grammar"));
    };
    let (mut rule_opt, mut partial) = (None, false);
    if let Some(&opt_h) = args.get(2) {
        for (k, v) in
            vh_to_obj(opt_h, st).map_err(|_| String::from("parse options must be an object"))?
        {
            match k.as_str() {
                "rule" => {
                    rule_opt = Some(
                        vh_str(v, st)
                            .ok_or_else(|| String::from("option 'rule' must be a string"))?,
                    )
                }
                "partial" => {
                    partial = unwrap_val(v, st)
                        .as_bool()
                        .ok_or_else(|| String::from("option 'partial' must be a boolean"))?
                }
                other => {
                    let name = if fallible { "try_parse" } else { "parse" };
                    return Err(alloc::format!("unknown {name} option '{other}'"));
                }
            }
        }
    }
    let res = host_mut(hooks, "PEG parsing requires host bridge")?.eval_peg(
        &spec.source,
        text.as_bytes(),
        rule_opt.as_deref(),
        partial,
        st,
    );
    match res {
        Ok(Some((vh, _))) => Ok(vh),
        Ok(None) | Err(_) if fallible => Ok(VH::ABSENT),
        Ok(None) => Err(String::from("PEG parse failed")),
        Err(e) => Err(e),
    }
}

fn compile_sq_regex(
    source: &str,
    flags: &str,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<Arc<CompiledRegex>, String> {
    let mut pat = String::new();
    if !flags.is_empty() {
        pat.push_str("(?");
        pat.extend(flags.chars().filter(|c| matches!(c, 'i' | 'm' | 's' | 'x')));
        pat.push(')');
    }
    pat.push_str(source);
    let opts = RegexOptions {
        unicode: true,
        ..RegexOptions::default()
    };
    match hooks
        .sq_host
        .as_deref_mut()
        .and_then(SqHostHook::regex_cache)
    {
        Some(cache) => cache.get_or_compile(&pat, &opts),
        None => CompiledRegex::compile(&pat, &opts).map(Arc::new),
    }
    .map_err(|e| alloc::format!("regex compile error: {e}"))
}

fn match_regex_to_obj(
    subj: VH,
    source: &str,
    flags: &str,
    typed: &[(String, String)],
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    limits: EvalLimits<'_>,
) -> Result<Option<VH>, String> {
    let Some(s) = vh_str(subj, st) else {
        return Ok(None);
    };
    let re = compile_sq_regex(source, flags, hooks)?;
    let mut sc = re.new_scratch();
    let mut work = 0usize;
    Ok(
        regex_find_typed(&re, &mut sc, &s, 0, typed, st, &mut work, limits)?
            .map(|(_, _, c)| make_obj(c, st)),
    )
}

type CompiledSqRegex = (Arc<CompiledRegex>, Vec<(String, String)>);

fn compile_regex_arg(
    h: VH,
    flags_arg: Option<VH>,
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<CompiledSqRegex, String> {
    let extra = flags_arg.and_then(|v| vh_str(v, st)).unwrap_or_default();
    let (src, flags, typed) = if let Some((_, slot)) = h.as_pattern()
        && let Some(spec) = prog.patterns.get(slot as usize)
    {
        if spec.kind != SqPatternKind::Regex {
            return Err(String::from("expected regex pattern, got non-regex"));
        }
        (
            spec.source.clone(),
            alloc::format!("{}{extra}", spec.flags),
            spec.typed_captures.clone(),
        )
    } else {
        (
            vh_str(h, st).ok_or_else(|| String::from("expected regex pattern or string"))?,
            extra,
            Vec::new(),
        )
    };
    Ok((compile_sq_regex(&src, &flags, hooks)?, typed))
}

#[allow(clippy::too_many_arguments)]
fn next_typed_match(
    re: &CompiledRegex,
    sc: &mut RegexScratch,
    text: &str,
    mut pos: usize,
    typed: &[(String, String)],
    spans: &mut Vec<Option<(usize, usize)>>,
    work: &mut usize,
    limits: EvalLimits<'_>,
) -> Result<Option<(usize, usize)>, String> {
    while pos <= text.len() {
        limits.check_work(work, "regex work budget exceeded")?;
        spans.clear();
        if !re.captures_at(text.as_bytes(), pos, false, sc, spans) {
            return Ok(None);
        }
        let Some((s, e)) = spans.first().copied().flatten() else {
            return Ok(None);
        };
        let ok = spans.iter().enumerate().skip(1).all(|(idx, sp)| {
            let (Some(gn), Some((gs, ge))) = (re.group_name(idx), sp) else {
                return true;
            };
            let Some((_, tag)) = typed.iter().find(|(n, _)| n == gn) else {
                return true;
            };
            match tag.as_str() {
                "int" => text[*gs..*ge].parse::<i64>().is_ok(),
                "float" => text[*gs..*ge].parse::<f64>().is_ok_and(f64::is_finite),
                "bool" => matches!(
                    text[*gs..*ge].to_ascii_lowercase().as_str(),
                    "true" | "false"
                ),
                _ => true,
            }
        });
        if ok {
            return Ok(Some((s, e)));
        }
        if e == s {
            if s >= text.len() {
                break;
            }
            pos = next_char_pos(text, s);
        } else {
            pos = e;
        }
    }
    Ok(None)
}

type TypedMatchSpan = (usize, usize, Vec<(String, VH)>);

#[allow(clippy::too_many_arguments)]
fn regex_find_typed(
    re: &CompiledRegex,
    sc: &mut RegexScratch,
    text: &str,
    pos: usize,
    typed: &[(String, String)],
    st: &mut VmStore<'_>,
    work: &mut usize,
    limits: EvalLimits<'_>,
) -> Result<Option<TypedMatchSpan>, String> {
    let mut spans = Vec::new();
    let Some((s, e)) = next_typed_match(re, sc, text, pos, typed, &mut spans, work, limits)? else {
        return Ok(None);
    };
    let caps = spans
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(idx, sp)| {
            let gn = re.group_name(idx)?;
            let val = match sp {
                None => VH::NULL,
                Some((gs, ge)) => {
                    let raw = &text[*gs..*ge];
                    match typed.iter().find(|(n, _)| n == gn).map(|(_, t)| t.as_str()) {
                        Some("int") => VH::from_i64(raw.parse::<i64>().unwrap_or(0)),
                        Some("float") => VH::from_f64(raw.parse::<f64>().unwrap_or(0.0)),
                        Some("bool") => VH::from_bool(raw.eq_ignore_ascii_case("true")),
                        _ => st.alloc_owned_str(raw.as_bytes()),
                    }
                }
            };
            Some((String::from(gn), val))
        })
        .collect();
    Ok(Some((s, e, caps)))
}

#[allow(clippy::too_many_arguments)]
fn regex_replace_typed(
    re: &CompiledRegex,
    sc: &mut RegexScratch,
    text: &str,
    repl: &str,
    all: bool,
    typed: &[(String, String)],
    work: &mut usize,
    limits: EvalLimits<'_>,
) -> Result<String, String> {
    let str_lim = limits.str_limit();
    let push_checked = |out: &mut String, piece: &str| -> Result<(), String> {
        if out.len().saturating_add(piece.len()) > str_lim {
            return Err(String::from("regex_replace exceeds memory limit"));
        }
        out.push_str(piece);
        Ok(())
    };
    let (mut out, mut last, mut pos, mut spans) = (
        String::with_capacity(text.len().min(str_lim)),
        0,
        0,
        Vec::new(),
    );
    while let Some((s, e)) = next_typed_match(re, sc, text, pos, typed, &mut spans, work, limits)? {
        limits.check_work(work, "regex_replace work budget exceeded")?;
        push_checked(&mut out, &text[last..s])?;
        let (rb, mut i) = (repl.as_bytes(), 0);
        while i < rb.len() {
            if rb[i] == b'$' && i + 1 < rb.len() {
                if rb[i + 1] == b'$' {
                    push_checked(&mut out, "$")?;
                    i += 2;
                    continue;
                }
                let group_cap = if rb[i + 1] == b'{' {
                    repl[i + 2..]
                        .find('}')
                        .map(|rel| (re.group_name_index(&repl[i + 2..i + 2 + rel]), i + 3 + rel))
                } else if rb[i + 1].is_ascii_digit() {
                    let mut j = i + 1;
                    while j < rb.len() && rb[j].is_ascii_digit() && j - i <= 2 {
                        j += 1;
                    }
                    Some((repl[i + 1..j].parse().ok(), j))
                } else {
                    None
                };
                if let Some((gi, next_i)) = group_cap {
                    if let Some(Some((gs, ge))) = gi.and_then(|g| spans.get(g)) {
                        push_checked(&mut out, &text[*gs..*ge])?;
                    }
                    i = next_i;
                    continue;
                }
            }
            let next = next_char_pos(repl, i);
            push_checked(&mut out, &repl[i..next])?;
            i = next;
        }
        last = e;
        if !all {
            break;
        }
        if e == s {
            if s >= text.len() {
                break;
            }
            let next = next_char_pos(text, s);
            push_checked(&mut out, &text[s..next])?;
            (last, pos) = (next, next);
        } else {
            pos = e;
        }
    }
    push_checked(&mut out, &text[last..])?;
    Ok(out)
}

fn glob_matches(pat: &str, text: &str) -> bool {
    let (p, t): (Vec<char>, Vec<char>) = (pat.chars().collect(), text.chars().collect());
    let (mut pi, mut ti, mut sp, mut st) = (0, 0, None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            (pi, ti) = (pi + 1, ti + 1);
        } else if pi < p.len() && p[pi] == '*' {
            (sp, st, pi) = (Some(pi), ti, pi + 1);
        } else if let Some(s) = sp {
            (pi, st, ti) = (s + 1, st + 1, st + 1);
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

pub(super) fn match_pattern_spec(
    subj: VH,
    spec: &SqPatternSpec,
    sq_specs: Option<&SqSpecs>,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    limits: EvalLimits<'_>,
) -> Result<Option<VH>, String> {
    match spec.kind {
        SqPatternKind::Glob => Ok(vh_str(subj, st)
            .filter(|s| glob_matches(&spec.source, s))
            .map(|_| make_obj(Vec::new(), st))),
        SqPatternKind::Regex => match_regex_to_obj(
            subj,
            &spec.source,
            &spec.flags,
            &spec.typed_captures,
            st,
            hooks,
            limits,
        ),
        SqPatternKind::Peg => {
            let Some(s) = vh_str(subj, st) else {
                return Ok(None);
            };
            let Some((h, _)) = host_mut(hooks, "PEG parsing requires host bridge")?.eval_peg(
                &spec.source,
                s.as_bytes(),
                None,
                false,
                st,
            )?
            else {
                return Ok(None);
            };
            Ok(Some(if vh_to_obj(h, st).is_ok() {
                h
            } else {
                make_obj(Vec::new(), st)
            }))
        }
        SqPatternKind::Struct => match (spec.struct_pat, sq_specs) {
            (Some(pid), Some(specs)) => {
                let mut work = 0usize;
                match_struct_pat(subj, pid, specs, st, hooks, &mut work, limits, 0)
            }
            _ => Ok(None),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn match_struct_pat(
    subj: VH,
    pid: u32,
    sq_specs: &SqSpecs,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    work: &mut usize,
    limits: EvalLimits<'_>,
    depth: usize,
) -> Result<Option<VH>, String> {
    if depth > 64 {
        return Err(String::from("structural pattern depth limit exceeded"));
    }
    limits.check_work(work, "pattern match work budget exceeded")?;
    let Some(pat) = sq_specs.struct_pats.get(pid as usize) else {
        return Ok(None);
    };
    let emp = |st: &mut VmStore<'_>| make_obj(Vec::new(), st);
    match pat {
        SqStructPat::Any => Ok((subj.tag() != VT::Absent).then(|| emp(st))),
        SqStructPat::Absent => Ok((subj.tag() == VT::Absent).then(|| emp(st))),
        SqStructPat::Glob(g) => Ok(vh_str(subj, st)
            .filter(|s| glob_matches(g, s))
            .map(|_| emp(st))),
        SqStructPat::Regex { source, flags } => {
            match_regex_to_obj(subj, source, flags, &[], st, hooks, limits)
        }
        SqStructPat::LitJson(lit) => {
            let mut s = String::new();
            let mut w = limits.work_used.map_or(*work, core::cell::Cell::get);
            let matched = write_handle_json_with_work(
                unwrap_val(subj, st),
                st,
                &mut s,
                lit.len().min(limits.str_limit()),
                &mut w,
                limits.max_work,
                limits.cancel,
            )
            .is_ok()
                && s == *lit;
            if let Some(cell) = limits.work_used {
                cell.set(w);
            }
            *work = w;
            Ok(matched.then(|| emp(st)))
        }
        SqStructPat::Object(fields) => {
            let Ok(es) = vh_to_obj(subj, st) else {
                return Ok(None);
            };
            let mut caps = Vec::new();
            for (k, sub) in fields {
                let fv = es
                    .iter()
                    .rfind(|(ek, _)| ek == k)
                    .map_or(VH::ABSENT, |(_, v)| *v);
                let Some(sc) =
                    match_struct_pat(fv, *sub, sq_specs, st, hooks, work, limits, depth + 1)?
                else {
                    return Ok(None);
                };
                if let Ok(sce) = vh_to_obj(sc, st) {
                    caps.extend(sce);
                }
            }
            Ok(Some(make_obj(caps, st)))
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum SearchScope {
    #[default]
    Values,
    Keys,
    All,
}

#[derive(Default)]
struct SearchOpts {
    overlap: bool,
    ignore_case: bool,
    comments: bool,
    max_matches: Option<usize>,
    scope: SearchScope,
    rule: Option<String>,
}

enum PathSeg {
    Key(String),
    Index(usize),
}

fn path_to_vh(path: &[PathSeg], st: &mut VmStore<'_>) -> VH {
    let elems: Vec<VH> = path
        .iter()
        .map(|seg| match seg {
            PathSeg::Key(k) => st.alloc_owned_str(k.as_bytes()),
            PathSeg::Index(i) => VH::from_i64(*i as i64),
        })
        .collect();
    st.alloc_array(elems)
}

pub(super) fn eval_sq_search(
    args: &[VH],
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    limits: EvalLimits<'_>,
) -> Result<Vec<VH>, String> {
    let mut o = SearchOpts::default();
    if let Some(&opt_h) = args.get(2) {
        for (k, v) in vh_to_obj(opt_h, st)? {
            let req_b = |st: &mut VmStore<'_>| {
                unwrap_val(v, st)
                    .as_bool()
                    .ok_or_else(|| alloc::format!("{k} must be bool"))
            };
            match k.as_str() {
                "overlap" => o.overlap = req_b(st)?,
                "ignore_case" => o.ignore_case = req_b(st)?,
                "comments" => o.comments = req_b(st)?,
                "max_matches" => {
                    o.max_matches = Some(
                        as_i64(v, st)
                            .ok_or_else(|| String::from("max_matches must be int"))?
                            .max(0) as usize,
                    );
                }
                "scope" => {
                    let s = vh_str(v, st).ok_or_else(|| String::from("scope must be string"))?;
                    o.scope = match s.as_str() {
                        "values" => SearchScope::Values,
                        "keys" => SearchScope::Keys,
                        "all" => SearchScope::All,
                        other => {
                            return Err(alloc::format!(
                                "invalid search scope '{other}' (expected 'values', 'keys', or 'all')"
                            ));
                        }
                    };
                }
                "rule" => {
                    o.rule = Some(
                        vh_str(v, st)
                            .ok_or_else(|| String::from("option 'rule' must be a string"))?,
                    );
                }
                other => return Err(alloc::format!("unknown search option '{other}'")),
            }
        }
    }
    let hit_cap = limits.elem_limit(128);
    let (mut hits, pat) = (Vec::new(), args[1]);
    if let Some((_, slot)) = pat.as_pattern()
        && let Some(spec) = prog.patterns.get(slot as usize)
        && spec.kind == SqPatternKind::Struct
    {
        search_struct_tree(
            args[0],
            spec,
            prog.sq_specs(),
            &o,
            hit_cap,
            st,
            hooks,
            limits,
            &mut hits,
        )?;
    } else {
        search_text_tree(
            args[0], pat, &o, hit_cap, prog, st, hooks, limits, &mut hits,
        )?;
    }
    Ok(hits)
}

#[allow(clippy::too_many_arguments)]
fn search_struct_tree(
    root: VH,
    spec: &SqPatternSpec,
    sq_specs: Option<&SqSpecs>,
    o: &SearchOpts,
    hit_cap: usize,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    limits: EvalLimits<'_>,
    hits: &mut Vec<VH>,
) -> Result<(), String> {
    enum Step {
        Visit {
            node: VH,
            depth: usize,
            seg: Option<PathSeg>,
        },
        MatchKey {
            key: String,
        },
        PopPath,
    }

    let mut stack = vec![Step::Visit {
        node: root,
        depth: 0,
        seg: None,
    }];
    let mut path: Vec<PathSeg> = Vec::new();
    let mut work = 0usize;
    while let Some(step) = stack.pop() {
        if o.max_matches.is_some_and(|m| hits.len() >= m) {
            break;
        }
        let (node, depth) = match step {
            Step::PopPath => {
                path.pop();
                continue;
            }
            Step::MatchKey { key } => {
                limits.check_work(&mut work, "search work budget exceeded")?;
                check_sq_mem(st, limits, "search exceeds memory limit")?;
                let kv = st.alloc_owned_str(key.as_bytes());
                if let Some(caps) = match_pattern_spec(kv, spec, sq_specs, st, hooks, limits)? {
                    if hits.len() >= hit_cap {
                        return Err(String::from("search exceeds memory limit"));
                    }
                    path.push(PathSeg::Key(key));
                    let ph = path_to_vh(&path, st);
                    path.pop();
                    let kh = st.alloc_owned_str(b"node");
                    hits.push(
                        obj!(st; "kind" => kh, "value" => kv, "path" => ph, "captures" => caps),
                    );
                }
                continue;
            }
            Step::Visit { node, depth, seg } => {
                if let Some(s) = seg {
                    path.push(s);
                    stack.push(Step::PopPath);
                }
                (node, depth)
            }
        };
        limits.check_work(&mut work, "search work budget exceeded")?;
        check_sq_mem(st, limits, "search exceeds memory limit")?;
        if o.scope != SearchScope::Keys
            && let Some(caps) = match_pattern_spec(node, spec, sq_specs, st, hooks, limits)?
        {
            if hits.len() >= hit_cap {
                return Err(String::from("search exceeds memory limit"));
            }
            let kh = st.alloc_owned_str(b"node");
            let ph = path_to_vh(&path, st);
            hits.push(obj!(st; "kind" => kh, "value" => node, "path" => ph, "captures" => caps));
            if o.max_matches.is_some_and(|m| hits.len() >= m) {
                break;
            }
        }
        if let Ok(es) = vh_to_obj(node, st) {
            if !es.is_empty() {
                if depth >= MAX_JSON_DEPTH {
                    return Err(String::from("search exceeds the depth limit"));
                }
                for (k, v) in es.into_iter().rev() {
                    stack.push(Step::Visit {
                        node: v,
                        depth: depth + 1,
                        seg: Some(PathSeg::Key(k.clone())),
                    });
                    if o.scope != SearchScope::Values {
                        stack.push(Step::MatchKey { key: k });
                    }
                }
            }
        } else if !matches!(unwrap_val(node, st).tag(), VT::Null | VT::Absent)
            && let Ok(xs) = vh_to_arr(node, st)
            && !xs.is_empty()
        {
            if depth >= MAX_JSON_DEPTH {
                return Err(String::from("search exceeds the depth limit"));
            }
            for (idx, el) in xs.into_iter().enumerate().rev() {
                stack.push(Step::Visit {
                    node: el,
                    depth: depth + 1,
                    seg: Some(PathSeg::Index(idx)),
                });
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn search_text_tree(
    root: VH,
    pat: VH,
    o: &SearchOpts,
    hit_cap: usize,
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    limits: EvalLimits<'_>,
    hits: &mut Vec<VH>,
) -> Result<(), String> {
    enum Item {
        Node {
            node: VH,
            depth: usize,
            seg: Option<PathSeg>,
        },
        KeyText {
            key: String,
        },
        Comment(String),
        PopPath,
    }

    let mut stack = vec![Item::Node {
        node: root,
        depth: 0,
        seg: None,
    }];
    let mut path: Vec<PathSeg> = Vec::new();
    let mut work = 0usize;
    while let Some(item) = stack.pop() {
        if o.max_matches.is_some_and(|m| hits.len() >= m) {
            break;
        }
        let (node, depth) = match item {
            Item::PopPath => {
                path.pop();
                continue;
            }
            Item::KeyText { key } => {
                limits.check_work(&mut work, "search work budget exceeded")?;
                check_sq_mem(st, limits, "search exceeds memory limit")?;
                path.push(PathSeg::Key(key.clone()));
                let res = search_text_slice(
                    &key, pat, o, &path, hit_cap, prog, st, hooks, &mut work, limits, hits,
                );
                path.pop();
                res?;
                continue;
            }
            Item::Comment(cs) => {
                limits.check_work(&mut work, "search work budget exceeded")?;
                check_sq_mem(st, limits, "search exceeds memory limit")?;
                search_text_slice(
                    &cs, pat, o, &path, hit_cap, prog, st, hooks, &mut work, limits, hits,
                )?;
                continue;
            }
            Item::Node { node, depth, seg } => {
                if let Some(s) = seg {
                    path.push(s);
                    stack.push(Item::PopPath);
                }
                (node, depth)
            }
        };
        limits.check_work(&mut work, "search work budget exceeded")?;
        check_sq_mem(st, limits, "search exceeds memory limit")?;
        if o.comments
            && o.scope != SearchScope::Keys
            && let Ok(cs) = vh_to_arr(eval_fact_step(node, "comment", false, true, st)?, st)
        {
            for c in cs {
                if let Some(s) = vh_str(c, st) {
                    search_text_slice(
                        &s, pat, o, &path, hit_cap, prog, st, hooks, &mut work, limits, hits,
                    )?;
                }
            }
        }
        if let Some(s) = vh_str(node, st) {
            if o.scope != SearchScope::Keys {
                search_text_slice(
                    &s, pat, o, &path, hit_cap, prog, st, hooks, &mut work, limits, hits,
                )?;
            }
            continue;
        }
        if o.comments
            && let Some((tid, nidx)) = node.as_tree_node()
            && let Some(tv) = st.tape_view(tid)
            && let Some(tf) = st.tape_facts(tid)
            && tv.nodes.get(nidx as usize).and_then(|n| n.kind()) == Some(NK::Object)
        {
            let mut key_buf = Vec::new();
            let pairs: Vec<(String, Vec<String>, VH)> = tv
                .object_pairs(nidx as usize)
                .into_iter()
                .map(|(ki, vi)| {
                    let kname =
                        String::from_utf8_lossy(tv.key_bytes(tv.nodes[ki as usize], &mut key_buf))
                            .into_owned();
                    let kcs = tf
                        .entries()
                        .iter()
                        .filter(|e| e.node == ki)
                        .filter_map(|e| match e.kind {
                            FactKind::Comment(sp) => sp
                                .resolve(tv.src, tf.arena())
                                .map(|b| String::from_utf8_lossy(b).into_owned()),
                            _ => None,
                        })
                        .collect();
                    (kname, kcs, VH::from_tree_node(tid, vi))
                })
                .collect();
            if !pairs.is_empty() {
                if depth >= MAX_JSON_DEPTH {
                    return Err(String::from("search exceeds the depth limit"));
                }
                for (kname, kcs, vh) in pairs.into_iter().rev() {
                    stack.push(Item::Node {
                        node: vh,
                        depth: depth + 1,
                        seg: Some(PathSeg::Key(kname.clone())),
                    });
                    if o.scope != SearchScope::Values {
                        stack.push(Item::KeyText { key: kname });
                    }
                    if o.scope != SearchScope::Keys {
                        for cs in kcs.into_iter().rev() {
                            stack.push(Item::Comment(cs));
                        }
                    }
                }
            }
            continue;
        }
        if let Ok(es) = vh_to_obj(node, st) {
            if !es.is_empty() {
                if depth >= MAX_JSON_DEPTH {
                    return Err(String::from("search exceeds the depth limit"));
                }
                for (k, v) in es.into_iter().rev() {
                    stack.push(Item::Node {
                        node: v,
                        depth: depth + 1,
                        seg: Some(PathSeg::Key(k.clone())),
                    });
                    if o.scope != SearchScope::Values {
                        stack.push(Item::KeyText { key: k });
                    }
                }
            }
        } else if !matches!(unwrap_val(node, st).tag(), VT::Null | VT::Absent)
            && let Ok(xs) = vh_to_arr(node, st)
            && !xs.is_empty()
        {
            if depth >= MAX_JSON_DEPTH {
                return Err(String::from("search exceeds the depth limit"));
            }
            for (idx, el) in xs.into_iter().enumerate().rev() {
                stack.push(Item::Node {
                    node: el,
                    depth: depth + 1,
                    seg: Some(PathSeg::Index(idx)),
                });
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_text_hit(
    text: &str,
    path: &[PathSeg],
    hits: &mut Vec<VH>,
    hit_cap: usize,
    limits: EvalLimits<'_>,
    val: Option<VH>,
    s: usize,
    e: usize,
    caps: Option<VH>,
    st: &mut VmStore<'_>,
) -> Result<(), String> {
    if hits.len() >= hit_cap {
        return Err(String::from("search exceeds memory limit"));
    }
    check_sq_mem(st, limits, "search exceeds memory limit")?;
    let (s, e) = (s.min(text.len()), e.min(text.len()));
    let kh = st.alloc_owned_str(b"text");
    let vh = val.unwrap_or_else(|| st.alloc_owned_str(&text.as_bytes()[s..e]));
    let ph = path_to_vh(path, st);
    let ch = caps.unwrap_or_else(|| make_obj(Vec::new(), st));
    hits.push(obj!(st;
        "kind" => kh, "value" => vh, "path" => ph,
        "offset" => VH::from_i64(text[..s].chars().count() as i64),
        "length" => VH::from_i64(text[s..e].chars().count() as i64),
        "captures" => ch,
    ));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn search_text_slice(
    text: &str,
    pat: VH,
    o: &SearchOpts,
    path: &[PathSeg],
    hit_cap: usize,
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    work: &mut usize,
    limits: EvalLimits<'_>,
    hits: &mut Vec<VH>,
) -> Result<(), String> {
    if let Some(ndl) = vh_str(pat, st) {
        if ndl.is_empty() {
            return Ok(());
        }
        let (hay, n) = if o.ignore_case {
            (text.to_ascii_lowercase(), ndl.to_ascii_lowercase())
        } else {
            (String::from(text), ndl)
        };
        let mut pos = 0;
        while pos <= hay.len() && o.max_matches.is_none_or(|m| hits.len() < m) {
            limits.check_work(work, "search work budget exceeded")?;
            let Some(rel) = hay[pos..].find(&n) else {
                break;
            };
            let (s, e) = (pos + rel, pos + rel + n.len());
            push_text_hit(text, path, hits, hit_cap, limits, None, s, e, None, st)?;
            pos = if o.overlap { next_char_pos(text, s) } else { e };
        }
        return Ok(());
    }
    let Some(spec) = pat
        .as_pattern()
        .and_then(|(_, slot)| prog.patterns.get(slot as usize))
    else {
        return Ok(());
    };
    match spec.kind {
        SqPatternKind::Glob => {
            let ok = if o.ignore_case {
                glob_matches(
                    &spec.source.to_ascii_lowercase(),
                    &text.to_ascii_lowercase(),
                )
            } else {
                glob_matches(&spec.source, text)
            };
            if ok && o.max_matches.is_none_or(|m| hits.len() < m) {
                push_text_hit(
                    text,
                    path,
                    hits,
                    hit_cap,
                    limits,
                    None,
                    0,
                    text.len(),
                    None,
                    st,
                )?;
            }
        }
        SqPatternKind::Regex => {
            let mut fl = spec.flags.clone();
            if o.ignore_case && !fl.contains('i') {
                fl.push('i');
            }
            let re = compile_sq_regex(&spec.source, &fl, hooks)?;
            let (mut sc, mut pos) = (re.new_scratch(), 0);
            while pos <= text.len() && o.max_matches.is_none_or(|m| hits.len() < m) {
                limits.check_work(work, "search work budget exceeded")?;
                let Some((s, e, caps)) = regex_find_typed(
                    &re,
                    &mut sc,
                    text,
                    pos,
                    &spec.typed_captures,
                    st,
                    work,
                    limits,
                )?
                else {
                    break;
                };
                let ch = make_obj(caps, st);
                push_text_hit(text, path, hits, hit_cap, limits, None, s, e, Some(ch), st)?;
                pos = if o.overlap || e == s {
                    if s >= text.len() {
                        break;
                    }
                    next_char_pos(text, s)
                } else {
                    e
                };
            }
        }
        SqPatternKind::Peg => {
            let mut pos = 0;
            while pos < text.len() && o.max_matches.is_none_or(|m| hits.len() < m) {
                limits.check_work(work, "search work budget exceeded")?;
                if let Some((val, len)) = host_mut(hooks, "PEG parsing requires host bridge")?
                    .eval_peg(
                        &spec.source,
                        &text.as_bytes()[pos..],
                        o.rule.as_deref(),
                        true,
                        st,
                    )?
                    && len > 0
                {
                    let caps = vh_to_obj(val, st).ok().map(|_| val);
                    push_text_hit(
                        text,
                        path,
                        hits,
                        hit_cap,
                        limits,
                        Some(val),
                        pos,
                        pos + len,
                        caps,
                        st,
                    )?;
                    pos = if o.overlap {
                        next_char_pos(text, pos)
                    } else {
                        pos + len
                    };
                } else {
                    pos = next_char_pos(text, pos);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::vm::handle_to_scalar;
    use crate::model::columnar::ScalarValue;

    struct MockPegHost {
        seen_rules: Vec<Option<String>>,
    }

    impl SqHostHook for MockPegHost {
        fn eval_peg(
            &mut self,
            _src: &str,
            input: &[u8],
            rule: Option<&str>,
            _partial: bool,
            st: &mut VmStore<'_>,
        ) -> Result<Option<(VH, usize)>, String> {
            self.seen_rules.push(rule.map(String::from));
            if input.starts_with(b"hit") {
                Ok(Some((st.alloc_owned_str(b"HIT"), 3)))
            } else {
                Ok(None)
            }
        }
    }

    fn default_limits() -> EvalLimits<'static> {
        EvalLimits::UNBOUNDED
    }

    #[test]
    fn search_scope_path_and_invalid_scope() {
        let mut st = VmStore::new(&[]);
        let mut hooks = JqRuntimeHooks::default();
        let prog = JqProgram::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            crate::ir::EvalDialect::Sq,
        );

        // { "foo_key": ["bar", { "foo_nested": "foo_val" }] }
        let inner = make_obj(
            vec![(String::from("foo_nested"), st.alloc_owned_str(b"foo_val"))],
            &mut st,
        );
        let bar = st.alloc_owned_str(b"bar");
        let arr = st.alloc_array(vec![bar, inner]);
        let root = make_obj(vec![(String::from("foo_key"), arr)], &mut st);
        let pat = st.alloc_owned_str(b"foo");

        // Default scope ("values")
        let hits = eval_sq_search(&[root, pat], &prog, &mut st, &mut hooks, default_limits())
            .expect("values search");
        assert_eq!(hits.len(), 1);
        let hit0 = handle_to_scalar(hits[0], &st);
        let ScalarValue::Struct(fields) = hit0 else {
            panic!("expected struct hit");
        };
        let path_val = fields.iter().find(|(k, _)| k.as_ref() == "path").unwrap();
        assert_eq!(
            path_val.1,
            ScalarValue::List(vec![
                ScalarValue::Utf8(String::from("foo_key")),
                ScalarValue::Int64(1),
                ScalarValue::Utf8(String::from("foo_nested")),
            ])
        );

        // scope: "keys"
        let opt_keys = make_obj(
            vec![(String::from("scope"), st.alloc_owned_str(b"keys"))],
            &mut st,
        );
        let key_hits = eval_sq_search(
            &[root, pat, opt_keys],
            &prog,
            &mut st,
            &mut hooks,
            default_limits(),
        )
        .expect("keys search");
        assert_eq!(key_hits.len(), 2);
        let paths: Vec<ScalarValue> = key_hits
            .iter()
            .map(|&h| {
                let ScalarValue::Struct(fs) = handle_to_scalar(h, &st) else {
                    panic!("expected struct");
                };
                fs.into_iter()
                    .find(|(k, _)| k.as_ref() == "path")
                    .unwrap()
                    .1
            })
            .collect();
        assert_eq!(
            paths,
            vec![
                ScalarValue::List(vec![ScalarValue::Utf8(String::from("foo_key"))]),
                ScalarValue::List(vec![
                    ScalarValue::Utf8(String::from("foo_key")),
                    ScalarValue::Int64(1),
                    ScalarValue::Utf8(String::from("foo_nested")),
                ]),
            ]
        );

        // scope: "all"
        let opt_all = make_obj(
            vec![(String::from("scope"), st.alloc_owned_str(b"all"))],
            &mut st,
        );
        let all_hits = eval_sq_search(
            &[root, pat, opt_all],
            &prog,
            &mut st,
            &mut hooks,
            default_limits(),
        )
        .expect("all search");
        assert_eq!(all_hits.len(), 3);

        // Invalid scope string rejected
        let opt_bad = make_obj(
            vec![(String::from("scope"), st.alloc_owned_str(b"bogus"))],
            &mut st,
        );
        let err = eval_sq_search(
            &[root, pat, opt_bad],
            &prog,
            &mut st,
            &mut hooks,
            default_limits(),
        )
        .expect_err("invalid scope must fail");
        assert!(err.contains("invalid search scope"));
    }

    #[test]
    fn search_peg_forwards_rule_option() {
        let mut st = VmStore::new(&[]);
        let mut host = MockPegHost {
            seen_rules: Vec::new(),
        };
        let mut prog = JqProgram::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            crate::ir::EvalDialect::Sq,
        );
        prog.patterns.push(SqPatternSpec {
            kind: SqPatternKind::Peg,
            source: String::from("entry <- 'hit'"),
            flags: String::new(),
            typed_captures: Vec::new(),
            struct_pat: None,
        });
        let text = st.alloc_owned_str(b"xxhityy");
        let pat = VH::from_pattern(SqPatternKind::Peg as u8, 0);
        let opts = make_obj(
            vec![(String::from("rule"), st.alloc_owned_str(b"entry"))],
            &mut st,
        );
        let mut hooks = JqRuntimeHooks {
            sq_host: Some(&mut host),
            ..JqRuntimeHooks::default()
        };
        let hits = eval_sq_search(
            &[text, pat, opts],
            &prog,
            &mut st,
            &mut hooks,
            default_limits(),
        )
        .expect("peg search");
        assert_eq!(hits.len(), 1);
        assert!(
            host.seen_rules
                .iter()
                .all(|r| r.as_deref() == Some("entry"))
        );
    }
}
