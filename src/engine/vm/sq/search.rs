//! Regex, glob, structural pattern, PEG, and recursive tree search builtins for `EvalDialect::Sq`.

use alloc::string::String;
#[cfg(feature = "engine-peg")]
use alloc::sync::Arc;
use alloc::vec::Vec;

#[cfg(feature = "engine-peg")]
use crate::engine::auto::{CompiledRegex, RegexOptions, RegexScratch};
#[cfg(feature = "engine-peg")]
use crate::ir::Op;
use crate::ir::{JqProgram, SqPatternKind, SqPatternSpec, SqSpecs, SqStructPat};
use crate::model::NodeKind as NK;
use crate::model::facts::FactKind;

use super::super::jq::{eval_fact_step, handle_to_json};
use super::super::jq_exec::JqRuntimeHooks;
use super::super::store::VmStore;
use super::super::value::{ValueHandle as VH, ValueTag as VT};
use super::dispatch::host_mut;
#[cfg(feature = "engine-peg")]
use super::{Cx, SqBuiltinOut, SqHostHook};
use super::{
    as_i64, make_obj, next_char_pos, obj, unwrap_val, vh_str, vh_to_arr, vh_to_obj, visit_children,
};

#[cfg(feature = "engine-peg")]
pub(super) fn eval_regex_builtin(
    id: u16,
    c: &mut Cx<'_, '_>,
    prog: &JqProgram,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<SqBuiltinOut, String> {
    let s = c.s(0)?;
    let (flags_arg, is_match) = match id {
        Op::SQ_BI_REGEX_MATCH | Op::SQ_BI_REGEX_CAPTURE => (c.args.get(2).copied(), true),
        _ => (c.args.get(3).copied(), false),
    };
    let (re, typed) = compile_regex_arg(c.a(1), flags_arg, prog, c.st, hooks)?;
    let mut sc = re.new_scratch();
    if !is_match {
        let repl = c.s(2)?;
        let out = regex_replace_typed(
            &re,
            &mut sc,
            &s,
            &repl,
            id == Op::SQ_BI_REGEX_REPLACE_ALL,
            &typed,
        );
        return c.so(out.as_bytes());
    }
    let Some((ms, me, caps)) = regex_find_typed(&re, &mut sc, &s, 0, &typed, c.st)? else {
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

#[cfg(feature = "engine-peg")]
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

#[cfg(feature = "engine-peg")]
fn match_regex_to_obj(
    subj: VH,
    source: &str,
    flags: &str,
    typed: &[(String, String)],
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<Option<VH>, String> {
    let Some(s) = vh_str(subj, st) else {
        return Ok(None);
    };
    let re = compile_sq_regex(source, flags, hooks)?;
    let mut sc = re.new_scratch();
    Ok(regex_find_typed(&re, &mut sc, &s, 0, typed, st)?.map(|(_, _, c)| make_obj(c, st)))
}

#[cfg(feature = "engine-peg")]
type CompiledSqRegex = (Arc<CompiledRegex>, Vec<(String, String)>);

#[cfg(feature = "engine-peg")]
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

#[cfg(feature = "engine-peg")]
fn next_typed_match(
    re: &CompiledRegex,
    sc: &mut RegexScratch,
    text: &str,
    mut pos: usize,
    typed: &[(String, String)],
    spans: &mut Vec<Option<(usize, usize)>>,
) -> Option<(usize, usize)> {
    while pos <= text.len() {
        spans.clear();
        if !re.captures_at(text.as_bytes(), pos, false, sc, spans) {
            return None;
        }
        let (s, e) = spans.first().copied().flatten()?;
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
            return Some((s, e));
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
    None
}

#[cfg(feature = "engine-peg")]
type TypedMatchSpan = (usize, usize, Vec<(String, VH)>);

#[cfg(feature = "engine-peg")]
fn regex_find_typed(
    re: &CompiledRegex,
    sc: &mut RegexScratch,
    text: &str,
    pos: usize,
    typed: &[(String, String)],
    st: &mut VmStore<'_>,
) -> Result<Option<TypedMatchSpan>, String> {
    let mut spans = Vec::new();
    let Some((s, e)) = next_typed_match(re, sc, text, pos, typed, &mut spans) else {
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

#[cfg(feature = "engine-peg")]
fn regex_replace_typed(
    re: &CompiledRegex,
    sc: &mut RegexScratch,
    text: &str,
    repl: &str,
    all: bool,
    typed: &[(String, String)],
) -> String {
    let (mut out, mut last, mut pos, mut spans) =
        (String::with_capacity(text.len()), 0, 0, Vec::new());
    while let Some((s, e)) = next_typed_match(re, sc, text, pos, typed, &mut spans) {
        out.push_str(&text[last..s]);
        let (rb, mut i) = (repl.as_bytes(), 0);
        while i < rb.len() {
            if rb[i] == b'$' && i + 1 < rb.len() {
                if rb[i + 1] == b'$' {
                    out.push('$');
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
                        out.push_str(&text[*gs..*ge]);
                    }
                    i = next_i;
                    continue;
                }
            }
            let next = next_char_pos(repl, i);
            out.push_str(&repl[i..next]);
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
            out.push_str(&text[s..next]);
            (last, pos) = (next, next);
        } else {
            pos = e;
        }
    }
    out.push_str(&text[last..]);
    out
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
) -> Result<Option<VH>, String> {
    match spec.kind {
        SqPatternKind::Glob => Ok(vh_str(subj, st)
            .filter(|s| glob_matches(&spec.source, s))
            .map(|_| make_obj(Vec::new(), st))),
        #[cfg(feature = "engine-peg")]
        SqPatternKind::Regex => match_regex_to_obj(
            subj,
            &spec.source,
            &spec.flags,
            &spec.typed_captures,
            st,
            hooks,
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
            (Some(pid), Some(specs)) => match_struct_pat(subj, pid, specs, st, hooks),
            _ => Ok(None),
        },
        #[cfg(not(feature = "engine-peg"))]
        SqPatternKind::Regex => Err(String::from("regex patterns require engine-peg feature")),
    }
}

fn match_struct_pat(
    subj: VH,
    pid: u32,
    sq_specs: &SqSpecs,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<Option<VH>, String> {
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
        #[cfg(feature = "engine-peg")]
        SqStructPat::Regex { source, flags } => {
            match_regex_to_obj(subj, source, flags, &[], st, hooks)
        }
        #[cfg(not(feature = "engine-peg"))]
        SqStructPat::Regex { .. } => {
            let _ = hooks;
            Ok(None)
        }
        SqStructPat::LitJson(lit) => {
            Ok((handle_to_json(unwrap_val(subj, st), st) == *lit).then(|| emp(st)))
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
                let Some(sc) = match_struct_pat(fv, *sub, sq_specs, st, hooks)? else {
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

#[derive(Default)]
struct SearchOpts {
    overlap: bool,
    ignore_case: bool,
    comments: bool,
    max_matches: Option<usize>,
}

pub(super) fn eval_sq_search(
    args: &[VH],
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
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
                "scope" | "rule" => {}
                other => return Err(alloc::format!("unknown search option '{other}'")),
            }
        }
    }
    let (mut hits, pat) = (Vec::new(), args[1]);
    if let Some((_, slot)) = pat.as_pattern()
        && let Some(spec) = prog.patterns.get(slot as usize)
        && spec.kind == SqPatternKind::Struct
    {
        search_struct_tree(
            args[0],
            spec,
            prog.sq_specs(),
            o.max_matches,
            st,
            hooks,
            &mut hits,
        )?;
    } else {
        search_text_tree(args[0], pat, &o, prog, st, hooks, &mut hits)?;
    }
    Ok(hits)
}

fn search_struct_tree(
    node: VH,
    spec: &SqPatternSpec,
    sq_specs: Option<&SqSpecs>,
    max_m: Option<usize>,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    hits: &mut Vec<VH>,
) -> Result<(), String> {
    if max_m.is_some_and(|m| hits.len() >= m) {
        return Ok(());
    }
    if let Some(caps) = match_pattern_spec(node, spec, sq_specs, st, hooks)? {
        let kh = st.alloc_owned_str(b"node");
        hits.push(obj!(st; "kind" => kh, "value" => node, "captures" => caps));
    }
    visit_children(node, st, |ch, st| {
        search_struct_tree(ch, spec, sq_specs, max_m, st, hooks, hits)
    })
}

fn search_text_tree(
    node: VH,
    pat: VH,
    o: &SearchOpts,
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    hits: &mut Vec<VH>,
) -> Result<(), String> {
    if o.max_matches.is_some_and(|m| hits.len() >= m) {
        return Ok(());
    }
    if o.comments
        && let Ok(cs) = vh_to_arr(eval_fact_step(node, "comment", false, true, st)?, st)
    {
        for c in cs {
            if let Some(s) = vh_str(c, st) {
                search_text_slice(&s, pat, o, prog, st, hooks, hits)?;
            }
        }
    }
    if let Some(s) = vh_str(node, st) {
        return search_text_slice(&s, pat, o, prog, st, hooks, hits);
    }
    if o.comments
        && let Some((tid, nidx)) = node.as_tree_node()
        && let Some(tv) = st.tape_view(tid)
        && let Some(tf) = st.tape_facts(tid)
        && tv.nodes.get(nidx as usize).and_then(|n| n.kind()) == Some(NK::Object)
    {
        let pairs: Vec<(Vec<String>, VH)> = tv
            .object_pairs(nidx as usize)
            .into_iter()
            .map(|(ki, vi)| {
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
                (kcs, VH::from_tree_node(tid, vi))
            })
            .collect();
        for (kcs, vh) in pairs {
            for cs in kcs {
                search_text_slice(&cs, pat, o, prog, st, hooks, hits)?;
            }
            search_text_tree(vh, pat, o, prog, st, hooks, hits)?;
        }
        return Ok(());
    }
    visit_children(node, st, |ch, st| {
        search_text_tree(ch, pat, o, prog, st, hooks, hits)
    })
}

fn push_text_hit(
    text: &str,
    hits: &mut Vec<VH>,
    val: Option<VH>,
    s: usize,
    e: usize,
    caps: Option<VH>,
    st: &mut VmStore<'_>,
) {
    let (s, e) = (s.min(text.len()), e.min(text.len()));
    let kh = st.alloc_owned_str(b"text");
    let vh = val.unwrap_or_else(|| st.alloc_owned_str(&text.as_bytes()[s..e]));
    let ch = caps.unwrap_or_else(|| make_obj(Vec::new(), st));
    hits.push(obj!(st;
        "kind" => kh, "value" => vh,
        "offset" => VH::from_i64(text[..s].chars().count() as i64),
        "length" => VH::from_i64(text[s..e].chars().count() as i64),
        "captures" => ch,
    ));
}

fn search_text_slice(
    text: &str,
    pat: VH,
    o: &SearchOpts,
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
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
            let Some(rel) = hay[pos..].find(&n) else {
                break;
            };
            let (s, e) = (pos + rel, pos + rel + n.len());
            push_text_hit(text, hits, None, s, e, None, st);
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
            if ok {
                push_text_hit(text, hits, None, 0, text.len(), None, st);
            }
        }
        #[cfg(feature = "engine-peg")]
        SqPatternKind::Regex => {
            let mut fl = spec.flags.clone();
            if o.ignore_case && !fl.contains('i') {
                fl.push('i');
            }
            let re = compile_sq_regex(&spec.source, &fl, hooks)?;
            let (mut sc, mut pos) = (re.new_scratch(), 0);
            while pos <= text.len() && o.max_matches.is_none_or(|m| hits.len() < m) {
                let Some((s, e, caps)) =
                    regex_find_typed(&re, &mut sc, text, pos, &spec.typed_captures, st)?
                else {
                    break;
                };
                let ch = make_obj(caps, st);
                push_text_hit(text, hits, None, s, e, Some(ch), st);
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
                if let Some((val, len)) = host_mut(hooks, "PEG parsing requires host bridge")?
                    .eval_peg(&spec.source, &text.as_bytes()[pos..], None, true, st)?
                    && len > 0
                {
                    let caps = vh_to_obj(val, st).ok().map(|_| val);
                    push_text_hit(text, hits, Some(val), pos, pos + len, caps, st);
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
