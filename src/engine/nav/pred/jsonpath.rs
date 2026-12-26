//! RFC 9535 JSONPath filter predicate, value comparison, and §2.4 function evaluators.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::nav::{JsonPathFunc, NavCmpOp, NavOp, NavPred, NodeTest};
use crate::model::{Node, NodeKind, TreeTape, node_flags};

use super::super::NavError;
use super::super::eval::{EvalCtx, eval_plan_from};
use super::super::index::{TapeIndex, decode_node_str};
use super::super::iregexp::IRegexp;

const MAX_IREGEXP_CACHE: usize = 256;

#[derive(Debug, Clone)]
enum JsonVal<'a> {
    Nothing,
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Cow<'a, str>),
    NodeRef(u32),
    Nodes(Vec<u32>),
}

#[inline]
fn parse_small_uint(b: &[u8]) -> Option<i64> {
    if b.is_empty() || b.len() > 18 {
        return None;
    }
    let mut acc = 0i64;
    for &c in b {
        let d = c.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc * 10 + i64::from(d);
    }
    Some(acc)
}

impl<'a> JsonVal<'a> {
    fn from_tape(tape: &'a TreeTape<'_>, idx: u32) -> Self {
        let Some(&n) = tape.nodes().get(idx as usize) else {
            return Self::Nothing;
        };
        match n.kind() {
            Some(NodeKind::Null) => Self::Null,
            Some(NodeKind::False) => Self::Bool(false),
            Some(NodeKind::True) => Self::Bool(true),
            Some(NodeKind::Int) => Self::Int(n.lo() as i64),
            Some(NodeKind::Uint) => {
                if n.lo() <= i64::MAX as u64 {
                    Self::Int(n.lo() as i64)
                } else {
                    Self::Float(n.lo() as f64)
                }
            }
            Some(NodeKind::Float) => Self::Float(f64::from_bits(n.lo())),
            Some(NodeKind::Number) => {
                let raw = tape.raw_bytes(n).unwrap_or(b"");
                if (n.flags() & node_flags::HAS_FRAC_OR_EXP) == 0 {
                    if let Some(i) = parse_small_uint(raw) {
                        return Self::Int(i);
                    }
                    let s = core::str::from_utf8(raw).unwrap_or("");
                    if let Ok(i) = s.parse::<i64>() {
                        return Self::Int(i);
                    }
                    return s.parse::<f64>().map_or(Self::Nothing, Self::Float);
                }
                let s = core::str::from_utf8(raw).unwrap_or("");
                s.parse::<f64>().map_or(Self::Nothing, Self::Float)
            }
            Some(NodeKind::String) => Self::Str(decode_node_str(tape, n)),
            _ => Self::NodeRef(idx),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Int(i) => Some(i as f64),
            Self::Float(f) => Some(f),
            _ => None,
        }
    }
}

/// Zero-alloc fast evaluator for singular JSONPath chains (`[Root?, (Step(Key) | Step(Index))+]`).
/// Returns `None` if `ops` uses any other operator or hits duplicate keys on a non-final step
/// (falling back cleanly to `eval_plan_from`); returns `Some(Some(h))` on a unique hit and
/// `Some(None)` when absent or duplicated on the final step (matching `ns.len() == 1`).
#[inline]
fn eval_singular_fast(
    idx: &TapeIndex<'_, '_>,
    start: u32,
    ops: &[NavOp],
    require_unique: bool,
) -> Option<Option<u32>> {
    let tape = idx.tape();
    let nodes = tape.nodes();
    let mut cur = start;
    for (op_i, op) in ops.iter().enumerate() {
        let is_last = op_i + 1 == ops.len();
        match op {
            NavOp::Root => cur = 0,
            NavOp::Step {
                test: NodeTest::Key { name, hash16 },
                ..
            } => {
                let Some(&n) = nodes.get(cur as usize) else {
                    return Some(None);
                };
                if n.kind() != Some(NodeKind::Object) {
                    return Some(None);
                }
                let end = (cur as usize + n.n() as usize).min(nodes.len());
                let mut c = cur as usize + 1;
                let mut hit = None;
                while c + 1 < end {
                    let v = (c + 1) as u32;
                    if match_json_key(tape, nodes[c], name, *hash16) {
                        if hit.is_some() {
                            return if is_last { Some(None) } else { None };
                        }
                        hit = Some(v);
                        if !require_unique && is_last {
                            break;
                        }
                    }
                    let vn = nodes[c + 1];
                    c = (c + 1)
                        + if vn.is_container() {
                            vn.n() as usize
                        } else {
                            1
                        };
                }
                let Some(next) = hit else {
                    return Some(None);
                };
                cur = next;
            }
            NavOp::Step {
                test: NodeTest::Index(k),
                ..
            } => {
                let Some(&n) = nodes.get(cur as usize) else {
                    return Some(None);
                };
                if n.kind() != Some(NodeKind::Array) {
                    return Some(None);
                }
                let len = tape.container_len(cur).unwrap_or(0) as i64;
                let norm = if *k >= 0 { *k } else { len + *k };
                if norm < 0 || norm >= len {
                    return Some(None);
                }
                let target = norm as usize;
                if tape.is_all_scalar_array(cur) {
                    cur = cur + 1 + target as u32;
                } else {
                    let mut c = cur as usize + 1;
                    for _ in 0..target {
                        let cn = nodes[c];
                        c += if cn.is_container() {
                            cn.n() as usize
                        } else {
                            1
                        };
                    }
                    cur = c as u32;
                }
            }
            _ => return None,
        }
    }
    Some(Some(cur))
}

pub(crate) fn eval_json_pred(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    pred: &NavPred,
) -> Result<bool, NavError> {
    ctx.charge_step()?;
    match pred {
        NavPred::Bool(b) => Ok(*b),
        NavPred::Not(e) => Ok(!eval_json_pred(ctx, node, e)?),
        NavPred::And(l, r) => Ok(eval_json_pred(ctx, node, l)? && eval_json_pred(ctx, node, r)?),
        NavPred::Or(l, r) => Ok(eval_json_pred(ctx, node, l)? || eval_json_pred(ctx, node, r)?),
        NavPred::CmpJson(op, l, r) => {
            let lv = eval_json_val(ctx, node, l)?;
            let rv = eval_json_val(ctx, node, r)?;
            Ok(cmp_json(ctx.idx.tape(), *op, &lv, &rv))
        }
        NavPred::Query { plan, .. } => {
            if let Some(hit) = eval_singular_fast(ctx.idx, node, &plan.ops, false) {
                return Ok(hit.is_some());
            }
            Ok(!eval_plan_from(ctx, &[node], plan)?.is_empty())
        }
        NavPred::IRegexpMatch {
            input,
            pattern,
            anchored,
        } => eval_json_iregexp(ctx, node, input, pattern, *anchored),
        _ => Ok(false),
    }
}

fn match_iregexp_cached(
    ctx: &mut EvalCtx<'_, '_>,
    input: &str,
    pattern: &str,
    anchored: bool,
) -> bool {
    let sc = &mut ctx.iregexp_scratch;
    if let Some(cached) = ctx.iregexp_cache.get(pattern) {
        return cached.as_ref().is_some_and(|re| {
            if anchored {
                re.is_full_match_with(input, sc)
            } else {
                re.is_search_match_with(input, sc)
            }
        });
    }
    let compiled = IRegexp::compile(pattern);
    let matched = compiled.as_ref().is_some_and(|re| {
        if anchored {
            re.is_full_match_with(input, sc)
        } else {
            re.is_search_match_with(input, sc)
        }
    });
    if ctx.iregexp_cache.len() < MAX_IREGEXP_CACHE {
        ctx.iregexp_cache.insert(String::from(pattern), compiled);
    }
    matched
}

fn eval_json_iregexp(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    input: &NavPred,
    pattern: &NavPred,
    anchored: bool,
) -> Result<bool, NavError> {
    let JsonVal::Str(s) = eval_json_val(ctx, node, input)? else {
        return Ok(false);
    };
    if let NavPred::String(lit) = pattern {
        return Ok(match_iregexp_cached(ctx, &s, lit, anchored));
    }
    let JsonVal::Str(p) = eval_json_val(ctx, node, pattern)? else {
        return Ok(false);
    };
    Ok(match_iregexp_cached(ctx, &s, &p, anchored))
}

fn eval_json_nodes(
    ctx: &mut EvalCtx<'_, '_>,
    node: u32,
    expr: &NavPred,
) -> Result<Vec<u32>, NavError> {
    match expr {
        NavPred::Query { plan, .. } => eval_plan_from(ctx, &[node], plan),
        other => Ok(match eval_json_val(ctx, node, other)? {
            JsonVal::Nodes(ns) => ns,
            _ => Vec::new(),
        }),
    }
}

fn eval_json_val<'a, 'ctx: 'a, 'p: 'a>(
    ctx: &mut EvalCtx<'ctx, '_>,
    node: u32,
    expr: &'p NavPred,
) -> Result<JsonVal<'a>, NavError> {
    ctx.charge_step()?;
    match expr {
        NavPred::Null => Ok(JsonVal::Null),
        NavPred::Bool(b) => Ok(JsonVal::Bool(*b)),
        NavPred::Int(i) => Ok(JsonVal::Int(*i)),
        NavPred::Number(f) => Ok(JsonVal::Float(*f)),
        NavPred::String(s) => Ok(JsonVal::Str(Cow::Borrowed(s.as_str()))),
        NavPred::Query { plan, singular } => {
            if *singular && let Some(hit) = eval_singular_fast(ctx.idx, node, &plan.ops, true) {
                return Ok(match hit {
                    Some(h) => JsonVal::from_tape(ctx.idx.tape(), h),
                    None => JsonVal::Nothing,
                });
            }
            let ns = eval_plan_from(ctx, &[node], plan)?;
            Ok(if *singular {
                if ns.len() == 1 {
                    JsonVal::from_tape(ctx.idx.tape(), ns[0])
                } else {
                    JsonVal::Nothing
                }
            } else {
                JsonVal::Nodes(ns)
            })
        }
        NavPred::JsonPathFunc(func, args) => match (func, args.as_slice()) {
            (JsonPathFunc::Length, [a]) => Ok(match eval_json_val(ctx, node, a)? {
                JsonVal::Str(s) => JsonVal::Int(s.chars().count() as i64),
                JsonVal::NodeRef(i) => ctx
                    .idx
                    .tape()
                    .container_len(i)
                    .map_or(JsonVal::Nothing, |n| JsonVal::Int(i64::from(n))),
                _ => JsonVal::Nothing,
            }),
            (JsonPathFunc::Count, [a]) => {
                Ok(JsonVal::Int(eval_json_nodes(ctx, node, a)?.len() as i64))
            }
            (JsonPathFunc::Value, [a]) => {
                let ns = eval_json_nodes(ctx, node, a)?;
                Ok(if ns.len() == 1 {
                    JsonVal::from_tape(ctx.idx.tape(), ns[0])
                } else {
                    JsonVal::Nothing
                })
            }
            _ => Ok(JsonVal::Nothing),
        },
        _ => Ok(JsonVal::Nothing),
    }
}

fn cmp_json(tape: &TreeTape<'_>, op: NavCmpOp, l: &JsonVal<'_>, r: &JsonVal<'_>) -> bool {
    match op {
        NavCmpOp::Eq => json_eq(tape, l, r),
        NavCmpOp::Ne => !json_eq(tape, l, r),
        NavCmpOp::Lt => json_lt(l, r),
        NavCmpOp::Le => json_lt(l, r) || json_eq(tape, l, r),
        NavCmpOp::Gt => json_lt(r, l),
        NavCmpOp::Ge => json_lt(r, l) || json_eq(tape, l, r),
    }
}

fn json_lt(l: &JsonVal<'_>, r: &JsonVal<'_>) -> bool {
    match (l, r) {
        (JsonVal::Int(a), JsonVal::Int(b)) => a < b,
        (JsonVal::Str(a), JsonVal::Str(b)) => a < b,
        _ => l.as_f64().zip(r.as_f64()).is_some_and(|(a, b)| a < b),
    }
}

fn json_eq(tape: &TreeTape<'_>, l: &JsonVal<'_>, r: &JsonVal<'_>) -> bool {
    match (l, r) {
        (JsonVal::Nothing, JsonVal::Nothing) | (JsonVal::Null, JsonVal::Null) => true,
        (JsonVal::Bool(a), JsonVal::Bool(b)) => a == b,
        (JsonVal::Int(a), JsonVal::Int(b)) => a == b,
        (JsonVal::Str(a), JsonVal::Str(b)) => a == b,
        (JsonVal::NodeRef(a), JsonVal::NodeRef(b)) => tape_deep_eq(tape, *a, *b, 0),
        _ => l.as_f64().zip(r.as_f64()).is_some_and(|(a, b)| a == b),
    }
}

fn tape_deep_eq(tape: &TreeTape<'_>, a: u32, b: u32, depth: usize) -> bool {
    if a == b {
        return true;
    }
    if depth > 64 {
        return false;
    }
    let nodes = tape.nodes();
    let step = |u: usize| {
        u + if nodes[u].is_container() {
            nodes[u].n() as usize
        } else {
            1
        }
    };
    match (
        nodes.get(a as usize).and_then(|n| n.kind()),
        nodes.get(b as usize).and_then(|n| n.kind()),
    ) {
        (Some(NodeKind::Array), Some(NodeKind::Array)) => {
            let len = tape.container_len(a).unwrap_or(0);
            if len != tape.container_len(b).unwrap_or(0) {
                return false;
            }
            let (mut ca, mut cb) = (a as usize + 1, b as usize + 1);
            for _ in 0..len {
                if !tape_deep_eq(tape, ca as u32, cb as u32, depth + 1) {
                    return false;
                }
                (ca, cb) = (step(ca), step(cb));
            }
            true
        }
        (Some(NodeKind::Object), Some(NodeKind::Object)) => {
            let ma = resolved_object_members(tape, a);
            let mb = resolved_object_members(tape, b);
            ma.len() == mb.len()
                && ma
                    .iter()
                    .zip(&mb)
                    .all(|((ka, va), (kb, vb))| ka == kb && tape_deep_eq(tape, *va, *vb, depth + 1))
        }
        _ => json_eq(
            tape,
            &JsonVal::from_tape(tape, a),
            &JsonVal::from_tape(tape, b),
        ),
    }
}

fn resolved_object_members<'a>(tape: &'a TreeTape<'_>, obj: u32) -> Vec<(Cow<'a, str>, u32)> {
    let nodes = tape.nodes();
    let end = obj as usize + nodes[obj as usize].n() as usize;
    let mut entries: Vec<(Cow<'a, str>, usize, u32)> =
        Vec::with_capacity(tape.container_len(obj).unwrap_or(0) as usize);
    let mut c = obj as usize + 1;
    let mut ord = 0usize;
    while c + 1 < end {
        let val = (c + 1) as u32;
        entries.push((decode_node_str(tape, nodes[c]), ord, val));
        ord += 1;
        c = (c + 1)
            + if nodes[c + 1].is_container() {
                nodes[c + 1].n() as usize
            } else {
                1
            };
    }
    entries.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
    let mut out: Vec<(Cow<'a, str>, u32)> = Vec::with_capacity(entries.len());
    for (k, _, v) in entries {
        if let Some(last) = out.last_mut()
            && last.0 == k
        {
            last.1 = v;
        } else {
            out.push((k, v));
        }
    }
    out
}

#[inline]
pub(crate) fn match_json_key(tape: &TreeTape<'_>, key_node: Node, want: &str, hash16: u16) -> bool {
    if key_node.kind() != Some(NodeKind::String) {
        return false;
    }
    if (key_node.flags() & node_flags::NEEDS_DECODE) == 0 {
        let kh = key_node.name_hash16();
        return (kh == 0 || hash16 == 0 || kh == hash16)
            && tape.raw_bytes(key_node) == Some(want.as_bytes());
    }
    decode_node_str(tape, key_node).as_ref() == want
}
