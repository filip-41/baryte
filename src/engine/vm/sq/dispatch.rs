//! Compact `u16` ID dispatch for `sq` builtins, keeping hot `ValueHandle` ops inline and
//! routing cold scalar builtins through the shared `engine::stdlib` (`STDLIB_TABLE`) adapter.

use alloc::string::String;
use alloc::vec::Vec;

use crate::engine::stdlib::{
    base32_decode_str, base32_encode_bytes, base58_decode_str, base58_encode_bytes, bytes_to_hex,
    crc32_ieee, hmac_sha256_bytes, hmac_sha512_bytes, net, sha1_bytes, sha512_bytes,
    uuid_v7_string,
};
use crate::ir::{BuiltinId, EvalDialect, JqBinOp, JqProgram, Op, SqPatternKind};

use super::super::eval_vm_stdlib_builtin;
use super::super::jq::{
    EvalLimits, apply_with_facts, eval_fact_step, eval_jq_binop, jq_equal, promote_container,
    type_name_of,
};
use super::super::jq_exec::JqRuntimeHooks;
use super::super::store::VmStore;
use super::super::value::{ArenaSlotKind as ASK, ValueHandle as VH, ValueTag as VT};
use super::{
    Cx, KNOWN_SQ_FACTS, SqBuiltinOut, SqHostHook, agg, as_i64, fast_check, find_entry, make_obj,
    obj, search, tree_array_child_idxs, types, unwrap_anno, unwrap_val, upsert_entry,
    vh_display_into_limited, vh_obj_get, vh_str, vh_to_arr, vh_to_obj,
};

#[rustfmt::skip]
const fn sq_stdlib_id(id: u16) -> Option<BuiltinId> {
    Some(match id {
        Op::SQ_BI_LOWER => BuiltinId::Lower, Op::SQ_BI_UPPER => BuiltinId::Upper,
        Op::SQ_BI_TRIM => BuiltinId::Trim, Op::SQ_BI_LTRIM => BuiltinId::LTrim,
        Op::SQ_BI_RTRIM => BuiltinId::RTrim, Op::SQ_BI_REPLACE => BuiltinId::Replace,
        Op::SQ_BI_SPLIT => BuiltinId::StringSplit, Op::SQ_BI_ABS => BuiltinId::Abs,
        Op::SQ_BI_STARTS_WITH => BuiltinId::StartsWith, Op::SQ_BI_ENDS_WITH => BuiltinId::EndsWith,
        Op::SQ_BI_CONTAINS => BuiltinId::Contains, Op::SQ_BI_BYTE_LENGTH => BuiltinId::OctetLen,
        Op::SQ_BI_SQRT => BuiltinId::Sqrt, Op::SQ_BI_SIN => BuiltinId::Sin,
        Op::SQ_BI_COS => BuiltinId::Cos, Op::SQ_BI_TAN => BuiltinId::Tan,
        Op::SQ_BI_EXP => BuiltinId::Exp, Op::SQ_BI_LOG => BuiltinId::Ln,
        Op::SQ_BI_LOG2 => BuiltinId::Log2, Op::SQ_BI_LOG10 => BuiltinId::Log10,
        Op::SQ_BI_POW => BuiltinId::Pow, Op::SQ_BI_ROUND => BuiltinId::Round,
        Op::SQ_BI_BASE64_ENCODE => BuiltinId::Base64Encode,
        Op::SQ_BI_BASE64URL_ENCODE => BuiltinId::Base64UrlEncode,
        Op::SQ_BI_HEX_ENCODE => BuiltinId::ToHex,
        Op::SQ_BI_CODEPOINT_LENGTH | Op::SQ_BI_GRAPHEME_LENGTH => BuiltinId::StrLen,
        Op::SQ_BI_URI_ENCODE | Op::SQ_BI_URL_ENCODE => BuiltinId::UrlEncode,
        Op::SQ_BI_URI_DECODE | Op::SQ_BI_URL_DECODE => BuiltinId::UrlDecode,
        Op::SQ_BI_HTML_ESCAPE => BuiltinId::HtmlEscape,
        Op::SQ_BI_MD5 => BuiltinId::Md5, Op::SQ_BI_SHA256 => BuiltinId::Sha256,
        Op::SQ_BI_FNV1A64 => BuiltinId::Fnv1a64,
        _ => return None,
    })
}

fn eval_stdlib_sq(
    bid: BuiltinId,
    args: &[VH],
    name: &str,
    st: &mut VmStore<'_>,
) -> Result<SqBuiltinOut, String> {
    let mut clean: Vec<VH> = Vec::with_capacity(args.len());
    for (i, &a) in args.iter().enumerate() {
        let u = unwrap_val(a, st);
        if matches!(u.tag(), VT::Null | VT::Absent) {
            if i == 1
                && args.len() == 2
                && matches!(bid, BuiltinId::Trim | BuiltinId::LTrim | BuiltinId::RTrim)
            {
                break;
            }
            return Err(alloc::format!(
                "{name}(): argument {} cannot be null/absent",
                i + 1
            ));
        }
        clean.push(u);
    }
    if bid == BuiltinId::ToHex
        && let Some(&arg0) = clean.first()
        && !matches!(
            arg0.tag(),
            VT::StrInline | VT::StrSpan | VT::BytesInline | VT::BytesSpan
        )
        && vh_str(arg0, st).is_none()
    {
        return Err(alloc::format!(
            "{name}(): argument 1 must be a string or bytes"
        ));
    }
    let out = eval_vm_stdlib_builtin(bid, &clean, EvalDialect::Sq, st)?;
    if bid == BuiltinId::Fnv1a64
        && let Some(u) = out.as_u64()
    {
        return Ok(SqBuiltinOut::One(VH::from_i64(u as i64)));
    }
    Ok(SqBuiltinOut::One(out))
}

pub(super) fn host_mut<'a, 'b>(
    hooks: &'a mut JqRuntimeHooks<'b>,
    msg: &str,
) -> Result<&'a mut (dyn SqHostHook + 'b), String> {
    hooks
        .sq_host
        .as_deref_mut()
        .ok_or_else(|| String::from(msg))
}

/// Dispatches an `sq` builtin or internal VM helper by compact `u16` ID.
pub(crate) fn eval_sq_builtin_id(
    id: u16,
    args: &[VH],
    prog: &JqProgram,
    store: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    limits: EvalLimits<'_>,
) -> Result<SqBuiltinOut, String> {
    let one = |v: VH| Ok(SqBuiltinOut::One(v));
    let name = Op::sq_builtin_name(id).unwrap_or("");
    let mut c = Cx {
        name,
        args,
        st: store,
    };

    if let Some(bid) = sq_stdlib_id(id) {
        return eval_stdlib_sq(bid, args, name, c.st);
    }

    match id {
        Op::SQ_BI_FSTR => {
            let mut out = String::with_capacity((args.len() * 16).min(limits.str_limit()));
            for &a in args {
                let u = unwrap_val(a, c.st);
                if u.tag() == VT::Absent {
                    return Err(String::from(
                        "absent value cannot be interpolated in f-string",
                    ));
                }
                let tn = type_name_of(u, c.st);
                if matches!(tn, "array" | "object") {
                    return Err(alloc::format!(
                        "cannot interpolate {tn} in f-string; convert with to_string(...)"
                    ));
                }
                vh_display_into_limited(u, c.st, &mut out, limits, "f-string")?;
            }
            c.so(out.as_bytes())
        }
        Op::SQ_BI_OBJ_SPREAD => {
            let mut es = c.obj(0)?;
            for (k, v) in c.obj(1)? {
                if v.tag() != VT::Absent {
                    upsert_entry(&mut es, k, v);
                }
            }
            c.oo(es)
        }
        Op::SQ_BI_ITER_ARR => Ok(SqBuiltinOut::Stream(c.arr(0)?)),
        Op::SQ_BI_CAN_FAST_ITER => {
            if args[0].tag() == VT::ArenaArr {
                return one(VH::from_bool(true));
            }
            if let Some((tid, nidx)) = args[0].as_tree_node()
                && let Some(idxs) = tree_array_child_idxs(tid, nidx, c.st)
            {
                let nodes = c.st.tape_view(tid).unwrap().nodes;
                return if idxs.is_empty() {
                    Ok(SqBuiltinOut::Stream(Vec::new()))
                } else {
                    one(VH::from_bool(
                        idxs.into_iter().all(|i| nodes[i as usize].is_container()),
                    ))
                };
            }
            match type_name_of(c.u(0), c.st) {
                "null" | "absent" => Ok(SqBuiltinOut::Stream(Vec::new())),
                "array" => one(VH::from_bool(false)),
                tn => Err(alloc::format!("expected array or sequence, got {tn}")),
            }
        }
        Op::SQ_BI_PACK => c.ao(args.to_vec()),
        Op::SQ_BI_INPUTS => Ok(SqBuiltinOut::Stream(hooks.extra_inputs.clone())),
        Op::SQ_BI_PAT_LIT => one(VH::from_pattern(0, c.i(0).unwrap_or(0) as u32)),
        Op::SQ_BI_MATCH_PAT => {
            let spec = prog
                .patterns
                .get(c.i(1).unwrap_or(0) as usize)
                .ok_or_else(|| String::from("invalid pattern slot"))?;
            one(
                search::match_pattern_spec(args[0], spec, prog.sq_specs(), c.st, hooks, limits)?
                    .unwrap_or(VH::ABSENT),
            )
        }
        Op::SQ_BI_PAT_ARR => {
            let (min_len, has_rest) = (c.i(1).unwrap_or(0) as usize, c.i(2).unwrap_or(0) != 0);
            let Ok(elems) = c.arr(0) else {
                return one(VH::ABSENT);
            };
            if (has_rest && elems.len() < min_len) || (!has_rest && elems.len() != min_len) {
                return one(VH::ABSENT);
            }
            let mut out = elems[..min_len].to_vec();
            if has_rest {
                out.push(c.st.alloc_array(elems[min_len..].to_vec()));
            }
            c.ao(out)
        }
        Op::SQ_BI_PAT_OBJ => {
            let (kid, has_rest) = (c.i(1).unwrap_or(0) as usize, c.i(2).unwrap_or(0) != 0);
            let Ok(entries) = c.obj(0) else {
                return one(VH::ABSENT);
            };
            let rks = prog
                .sq_specs()
                .and_then(|s| s.obj_pat_keys.get(kid))
                .map_or(&[][..], Vec::as_slice);
            let mut vals: Vec<VH> = rks
                .iter()
                .map(|rk| find_entry(&entries, rk).unwrap_or(VH::ABSENT))
                .collect();
            if has_rest {
                let rest = entries
                    .into_iter()
                    .filter(|(k, _)| !rks.contains(k))
                    .collect();
                vals.push(make_obj(rest, c.st));
            }
            c.ao(vals)
        }
        Op::SQ_BI_MATCH_FAIL => Err(String::from(if args[0].tag() == VT::Absent {
            "no matching arm for absent"
        } else {
            "no matching arm in match expression"
        })),
        Op::SQ_BI_LET_FAIL => Err(String::from("let pattern did not match value")),
        Op::SQ_BI_VALIDATE_TYPE => {
            let (tid, lbl) = (as_i64(args[1], c.st).unwrap_or(0) as u32, c.s(2)?);
            if let Some(specs) = prog.sq_specs() {
                types::validate_vh_type(args[0], tid, specs, "", c.st, 0).map_err(|m| {
                    if lbl.is_empty() {
                        m
                    } else {
                        alloc::format!("{lbl}: {m}")
                    }
                })?;
            }
            one(args[0])
        }
        Op::SQ_BI_SORT_BY_KEYS => {
            agg::eval_sort_by_keys(args, prog.sq_specs(), c.st).map(SqBuiltinOut::One)
        }
        Op::SQ_BI_GROUP_BY_KEYS => {
            agg::eval_group_by_keys(args, prog.sq_specs(), c.st, hooks).map(SqBuiltinOut::One)
        }
        Op::SQ_BI_EVAL_WINDOW => {
            let spec = prog
                .sq_specs()
                .and_then(|s| s.windows.get(as_i64(args[0], c.st).unwrap_or(0) as usize))
                .ok_or_else(|| String::from("invalid window spec slot"))?;
            let (pr, or, a0, ex) = (c.arr(1)?, c.arr(2)?, c.arr(3)?, c.arr(4)?);
            let cancel = hooks.cancel;
            let out = host_mut(hooks, "window evaluation requires host bridge")?.eval_window(
                &spec.func,
                &spec.dirs,
                spec.ignore_nulls,
                spec.frame,
                &pr,
                &or,
                &a0,
                &ex,
                c.st,
                cancel,
            )?;
            c.ao(out)
        }
        Op::SQ_BI_CHECK_TREE_FOR => {
            let handled = usize::try_from(as_i64(args[1], c.st).unwrap_or(-1))
                .ok()
                .and_then(|i| prog.sq_specs()?.fast_checks.get(i))
                .is_some_and(|spec| {
                    fast_check::eval_fast_check_tree_for(args[0], spec, c.st, hooks)
                });
            one(VH::from_bool(handled))
        }
        Op::SQ_BI_FINDING => eval_finding(&mut c, hooks),
        Op::SQ_BI_EMIT_INTENT => {
            let (op_code, nidx, snidx) = (
                c.i(0).unwrap_or(0) as u8,
                c.i(2).and_then(|n| u32::try_from(n).ok()),
                c.i(7).and_then(|n| u32::try_from(n).ok()),
            );
            let (facet, extra) = (vh_str(c.a(3), c.st), vh_str(c.a(5), c.st));
            host_mut(hooks, "update intent recording requires host bridge")?.record_update_intent(
                op_code,
                c.a(1),
                nidx,
                facet.as_deref(),
                c.a(4),
                extra.as_deref(),
                c.a(6),
                snidx,
                c.st,
            )?;
            Ok(SqBuiltinOut::Stream(Vec::new()))
        }
        Op::SQ_BI_BEGIN_DOC_UPDATE => {
            let mark = host_mut(hooks, "doc update requires CST host bridge")?.begin_doc_update();
            one(VH::from_i64(mark as i64))
        }
        Op::SQ_BI_FINISH_DOC_UPDATE => {
            let mark = c.i(1).unwrap_or(0).max(0) as usize;
            host_mut(hooks, "doc update requires CST host bridge")?
                .finish_doc_update(args[0], mark, c.st)
                .map(SqBuiltinOut::One)
        }
        Op::SQ_BI_TREE_NODE_IDX => one(unwrap_anno(args[0], c.st)
            .as_tree_node()
            .map_or(VH::NULL, |(_, i)| VH::from_i64(i64::from(i)))),

        Op::SQ_BI_COUNT..=Op::SQ_BI_SUMMARY => agg::eval_agg_builtin(id, &mut c),

        Op::SQ_BI_PRESENT => one(VH::from_bool(args[0].tag() != VT::Absent)),
        Op::SQ_BI_TYPE => {
            let u = unwrap_val(args[0], c.st);
            let t = match u.tag() {
                VT::Absent => "absent",
                VT::Closure => "function",
                VT::Pattern => {
                    let s = u.as_pattern().map_or(0, |(_, s)| s) as usize;
                    if prog
                        .patterns
                        .get(s)
                        .is_some_and(|p| p.kind == SqPatternKind::Peg)
                    {
                        "grammar"
                    } else {
                        "pattern"
                    }
                }
                _ => type_name_of(u, c.st),
            };
            c.so(t.as_bytes())
        }
        Op::SQ_BI_IS_EMPTY => {
            let u = unwrap_val(args[0], c.st);
            let e = match type_name_of(u, c.st) {
                "null" | "absent" => true,
                "string" => c.st.str_bytes(&u).is_empty(),
                "array" => vh_to_arr(u, c.st).map_or(true, |x| x.is_empty()),
                "object" => vh_to_obj(u, c.st).map_or(true, |x| x.is_empty()),
                _ => false,
            };
            one(VH::from_bool(e))
        }
        Op::SQ_BI_NULLIF => one(if jq_equal(args[0], args[1], c.st) {
            VH::NULL
        } else {
            args[0]
        }),
        Op::SQ_BI_KEYS => {
            let mut ks: Vec<String> = c.obj(0)?.into_iter().map(|(k, _)| k).collect();
            ks.sort();
            ks.dedup();
            let hs = ks
                .into_iter()
                .map(|k| c.st.alloc_owned_str(k.as_bytes()))
                .collect();
            c.ao(hs)
        }
        Op::SQ_BI_VALUES => {
            let vs = c.obj(0)?.into_iter().map(|(_, v)| v).collect();
            c.ao(vs)
        }
        Op::SQ_BI_MEMBERS => {
            let hs = c
                .obj(0)?
                .into_iter()
                .map(|(k, v)| {
                    let kh = c.st.alloc_owned_str(k.as_bytes());
                    obj!(c.st; "key" => kh, "value" => v)
                })
                .collect();
            c.ao(hs)
        }
        Op::SQ_BI_HAS => {
            let u = c.u(0);
            let hit = if let Ok(es) = vh_to_obj(u, c.st) {
                vh_str(args[1], c.st).is_some_and(|k| es.iter().any(|(ek, _)| ek == &k))
            } else if let Ok(xs) = vh_to_arr(u, c.st) {
                c.i(1).is_some_and(|i| i >= 0 && (i as usize) < xs.len())
            } else {
                false
            };
            one(VH::from_bool(hit))
        }
        Op::SQ_BI_DEEP_MERGE => {
            let (ap, bp) = (
                promote_container(c.u(0), c.st)?,
                promote_container(c.u(1), c.st)?,
            );
            if ap.tag() != VT::ArenaObj || bp.tag() != VT::ArenaObj {
                return one(args[1]);
            }
            one(eval_jq_binop(JqBinOp::Mul, ap, bp, c.st, limits)?)
        }
        Op::SQ_BI_MERGE_PATCH => one(types::vh_merge_patch(args[0], args[1], c.st, limits)?),
        Op::SQ_BI_PRUNE | Op::SQ_BI_PRUNE_NULLS => {
            if args[0].tag() == VT::Absent {
                return Err(String::from("absent is not allowed for prune()"));
            }
            one(types::vh_prune(
                args[0],
                id == Op::SQ_BI_PRUNE,
                c.st,
                limits,
            )?)
        }
        Op::SQ_BI_HEX_DECODE | Op::SQ_BI_BASE64_DECODE | Op::SQ_BI_BASE64URL_DECODE => {
            let bid = match id {
                Op::SQ_BI_HEX_DECODE => BuiltinId::FromHex,
                Op::SQ_BI_BASE64_DECODE => BuiltinId::Base64Decode,
                _ => BuiltinId::Base64UrlDecode,
            };
            let SqBuiltinOut::One(h) = eval_stdlib_sq(bid, args, name, c.st)? else {
                unreachable!()
            };
            if matches!(h.tag(), VT::BytesInline | VT::BytesSpan) {
                let b = c.st.str_bytes(&h).to_vec();
                if core::str::from_utf8(&b).is_ok() {
                    return c.so(&b);
                }
            }
            one(h)
        }
        Op::SQ_BI_CLEAN_WHITESPACE..=Op::SQ_BI_TO_PASCAL => {
            let s = c.s(0)?;
            c.so(eval_str_case(id, &s).as_bytes())
        }
        Op::SQ_BI_PAD_LEFT | Op::SQ_BI_PAD_RIGHT => {
            let (s, w) = (
                c.s(0)?,
                c.i(1)
                    .ok_or_else(|| alloc::format!("{name}(): width must be int"))?
                    .max(0) as usize,
            );
            let fill = if args.len() > 2 {
                c.s(2)?
            } else {
                String::from(" ")
            };
            let len = s.chars().count();
            let out = if len >= w || fill.is_empty() {
                s
            } else {
                let need = w - len;
                let str_lim = limits.str_limit();
                let fill_chars = fill.chars().count();
                let full_reps = need / fill_chars;
                let rem_chars = need % fill_chars;
                let rem_bytes: usize = fill.chars().take(rem_chars).map(char::len_utf8).sum();
                let pad_bytes = full_reps
                    .checked_mul(fill.len())
                    .and_then(|b| b.checked_add(rem_bytes))
                    .ok_or_else(|| alloc::format!("{name}() exceeds memory limit"))?;
                let total_bytes = s
                    .len()
                    .checked_add(pad_bytes)
                    .ok_or_else(|| alloc::format!("{name}() exceeds memory limit"))?;
                if total_bytes > str_lim {
                    return Err(alloc::format!("{name}() exceeds memory limit"));
                }
                let mut out = String::new();
                out.try_reserve_exact(total_bytes)
                    .map_err(|_| alloc::format!("{name}() exceeds memory limit"))?;
                if id == Op::SQ_BI_PAD_RIGHT {
                    out.push_str(&s);
                }
                let mut work = 0usize;
                for _ in 0..full_reps {
                    limits.check_work(&mut work, "pad work budget exceeded")?;
                    out.push_str(&fill);
                }
                for ch in fill.chars().take(rem_chars) {
                    out.push(ch);
                }
                if id == Op::SQ_BI_PAD_LEFT {
                    out.push_str(&s);
                }
                out
            };
            c.so(out.as_bytes())
        }
        Op::SQ_BI_STR_JOIN => {
            let sep = args
                .get(1)
                .and_then(|&v| vh_str(v, c.st))
                .unwrap_or_default();
            let items = c.arr(0)?;
            let str_lim = limits.str_limit();
            let (mut out, mut work, mut wrote_any) = (String::new(), 0usize, false);
            for it in items {
                limits.check_work(&mut work, "str_join work budget exceeded")?;
                let u = unwrap_val(it, c.st);
                if matches!(u.tag(), VT::Null | VT::Absent) {
                    continue;
                }
                if wrote_any {
                    if out.len().saturating_add(sep.len()) > str_lim {
                        return Err(String::from("str_join() exceeds memory limit"));
                    }
                    out.push_str(&sep);
                }
                vh_display_into_limited(u, c.st, &mut out, limits, "str_join()")?;
                wrote_any = true;
            }
            c.so(out.as_bytes())
        }
        Op::SQ_BI_SUBSTR => {
            let (chars, start): (Vec<char>, i64) = (
                c.s(0)?.chars().collect(),
                c.i(1)
                    .ok_or_else(|| String::from("substr start must be int"))?,
            );
            let len = chars.len() as i64;
            let st_i = if start < 0 {
                (len + start).max(0)
            } else {
                start.min(len)
            } as usize;
            let sub: String = chars
                .into_iter()
                .skip(st_i)
                .take(c.i(2).map_or(len as usize, |n| n.max(0) as usize))
                .collect();
            c.so(sub.as_bytes())
        }
        Op::SQ_BI_FLOOR | Op::SQ_BI_CEIL | Op::SQ_BI_TRUNC => {
            let x = c.f(0)?;
            let f: fn(f64) -> f64 = match id {
                Op::SQ_BI_FLOOR => libm::floor,
                Op::SQ_BI_CEIL => libm::ceil,
                _ => libm::trunc,
            };
            one(VH::from_i64(f(x) as i64))
        }
        Op::SQ_BI_CLAMP => {
            let (x, lo, hi) = (c.f(0)?, c.f(1)?, c.f(2)?);
            if lo > hi {
                return Err(String::from("clamp(): min must be <= max"));
            }
            one(match (c.i(0), c.i(1), c.i(2)) {
                (Some(xi), Some(li), Some(hi_i)) => VH::from_i64(xi.clamp(li, hi_i)),
                _ => VH::from_f64(x.clamp(lo, hi)),
            })
        }
        Op::SQ_BI_TO_STRING..=Op::SQ_BI_DATE_PART => {
            types::eval_cast_time(id, args, c.st, limits).map(SqBuiltinOut::One)
        }
        Op::SQ_BI_BASE32_ENCODE..=Op::SQ_BI_IP_IN_CIDR => eval_extra_codec_net(id, &mut c, hooks),
        Op::SQ_BI_MATCHES => one(VH::from_bool(
            args[1]
                .as_pattern()
                .and_then(|(_, s)| prog.patterns.get(s as usize))
                .map(|spec| {
                    search::match_pattern_spec(args[0], spec, prog.sq_specs(), c.st, hooks, limits)
                })
                .transpose()?
                .flatten()
                .is_some(),
        )),
        Op::SQ_BI_REGEX_MATCH..=Op::SQ_BI_REGEX_REPLACE_ALL => {
            search::eval_regex_builtin(id, &mut c, prog, hooks, limits)
        }
        Op::SQ_BI_PARSE | Op::SQ_BI_TRY_PARSE => {
            search::eval_parse_builtin(id == Op::SQ_BI_TRY_PARSE, args, prog, c.st, hooks)
                .map(SqBuiltinOut::One)
        }
        Op::SQ_BI_SEARCH => Ok(SqBuiltinOut::Stream(search::eval_sq_search(
            args, prog, c.st, hooks, limits,
        )?)),
        Op::SQ_BI_FACT | Op::SQ_BI_ATTR => one(eval_fact_step(
            args[0],
            &c.s(1)?,
            id == Op::SQ_BI_ATTR,
            true,
            c.st,
        )?),
        Op::SQ_BI_FACTS => {
            let mut out = Vec::new();
            for &f in KNOWN_SQ_FACTS {
                let v = eval_fact_step(args[0], f, false, true, c.st)?;
                if v.tag() != VT::Absent {
                    let kh = c.st.alloc_owned_str(f.as_bytes());
                    out.push(obj!(c.st; "kind" => kh, "value" => v));
                }
            }
            c.ao(out)
        }
        Op::SQ_BI_COPY_FACTS => {
            let mut pairs = Vec::new();
            if let Some(ASK::Annotated(ov)) = args[1]
                .arena_slot()
                .filter(|_| args[1].tag() == VT::Annotated)
                .and_then(|s| c.st.arena.slot(s))
                .map(|s| &s.kind)
            {
                pairs.extend(ov.facts.iter().map(|(k, v)| (k.clone(), false, *v)));
                pairs.extend(ov.attrs.iter().map(|(k, v)| (k.clone(), true, *v)));
            }
            for &f in &KNOWN_SQ_FACTS[..7] {
                let v = eval_fact_step(args[1], f, false, true, c.st)?;
                if v.tag() != VT::Absent && !pairs.iter().any(|(k, a, _)| !a && k == f) {
                    pairs.push((String::from(f), false, v));
                }
            }
            one(if pairs.is_empty() {
                args[0]
            } else {
                apply_with_facts(args[0], pairs, c.st)?
            })
        }
        Op::SQ_BI_LOC => one(types::tree_node_loc(c.a(0), c.st, hooks).unwrap_or(VH::NULL)),
        Op::SQ_BI_RAW => {
            let bytes = unwrap_anno(args[0], c.st)
                .as_tree_node()
                .and_then(|(tid, nidx)| {
                    let tv = c.st.tape_view(tid)?;
                    if nidx == 0 {
                        Some(tv.src.to_vec())
                    } else {
                        tv.raw_bytes(*tv.nodes.get(nidx as usize)?)
                            .map(<[u8]>::to_vec)
                    }
                })
                .or_else(|| {
                    hooks
                        .sq_host
                        .as_deref()
                        .and_then(SqHostHook::doc_meta)
                        .map(|(b, _, _)| b.to_vec())
                });
            match bytes {
                Some(b) => c.so(&b),
                None => one(VH::ABSENT),
            }
        }
        Op::SQ_BI_TEXT => {
            let s = types::vh_extract_text(args[0], c.st, limits)?;
            c.so(s.as_bytes())
        }
        Op::SQ_BI_SOURCE_FORMAT => c.so(hooks
            .sq_host
            .as_deref()
            .and_then(SqHostHook::doc_meta)
            .map_or("unknown", |(_, f, _)| f)
            .as_bytes()),
        _ => Err(alloc::format!("unknown sq builtin '{name}'")),
    }
}

fn eval_finding(
    c: &mut Cx<'_, '_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<SqBuiltinOut, String> {
    let (sev, msg) = (c.s(0)?, c.s(1)?);
    if hooks
        .sq_host
        .as_deref()
        .is_some_and(SqHostHook::has_finding_sink)
    {
        let (loc_t, loc_fmt, loc_file) =
            if let Some((o, l, ln, cl)) = types::tree_node_loc_parts(c.args[2], c.st, hooks) {
                (Some((o, l, Some(ln), Some(cl))), None, None)
            } else if let Some(lh) = vh_obj_get(c.args[2], "loc", c.st) {
                let lu = |k, st: &mut VmStore<'_>| {
                    vh_obj_get(lh, k, st)
                        .and_then(|v| as_i64(v, st))
                        .and_then(|v| usize::try_from(v).ok())
                };
                (
                    Some((
                        lu("offset", c.st).unwrap_or(0),
                        lu("length", c.st).unwrap_or(0),
                        lu("line", c.st),
                        lu("column", c.st),
                    )),
                    vh_obj_get(lh, "format", c.st).and_then(|v| vh_str(v, c.st)),
                    vh_obj_get(lh, "file", c.st).and_then(|v| vh_str(v, c.st)),
                )
            } else {
                (None, None, None)
            };
        if hooks.sq_host.as_deref_mut().is_some_and(|h| {
            h.record_finding(
                sev == "warning",
                &msg,
                loc_t,
                loc_fmt.as_deref(),
                loc_file.as_deref(),
            )
        }) {
            return Ok(SqBuiltinOut::Stream(Vec::new()));
        }
    }
    let loc = types::tree_node_loc(c.args[2], c.st, hooks)
        .or_else(|| vh_obj_get(c.args[2], "loc", c.st))
        .unwrap_or(VH::NULL);
    let (sh, mh) = (
        c.st.alloc_owned_str(sev.as_bytes()),
        c.st.alloc_owned_str(msg.as_bytes()),
    );
    Ok(SqBuiltinOut::One(
        obj!(c.st; "severity" => sh, "message" => mh, "loc" => loc),
    ))
}

fn eval_extra_codec_net(
    id: u16,
    c: &mut Cx<'_, '_>,
    hooks: &JqRuntimeHooks<'_>,
) -> Result<SqBuiltinOut, String> {
    let one = |v: VH| Ok(SqBuiltinOut::One(v));
    match id {
        Op::SQ_BI_BASE32_ENCODE | Op::SQ_BI_BASE58_ENCODE | Op::SQ_BI_SHA1 | Op::SQ_BI_SHA512 => {
            let b = c.b(0)?;
            let s = match id {
                Op::SQ_BI_BASE32_ENCODE => base32_encode_bytes(&b),
                Op::SQ_BI_BASE58_ENCODE => base58_encode_bytes(&b),
                Op::SQ_BI_SHA1 => bytes_to_hex(&sha1_bytes(&b)),
                _ => bytes_to_hex(&sha512_bytes(&b)),
            };
            c.so(s.as_bytes())
        }
        Op::SQ_BI_BASE32_DECODE | Op::SQ_BI_BASE58_DECODE => {
            let s = c.s(0)?;
            let b = if id == Op::SQ_BI_BASE32_DECODE {
                base32_decode_str(&s)
            } else {
                base58_decode_str(&s)
            }
            .map_err(String::from)?;
            one(if core::str::from_utf8(&b).is_ok() {
                c.st.alloc_owned_str(&b)
            } else {
                c.st.alloc_owned_bytes(&b)
            })
        }
        Op::SQ_BI_HMAC_SHA256 | Op::SQ_BI_HMAC_SHA512 => {
            let (k, d) = (c.b(0)?, c.b(1)?);
            let h = if id == Op::SQ_BI_HMAC_SHA256 {
                bytes_to_hex(&hmac_sha256_bytes(&k, &d))
            } else {
                bytes_to_hex(&hmac_sha512_bytes(&k, &d))
            };
            c.so(h.as_bytes())
        }
        Op::SQ_BI_CRC32 => one(VH::from_i64(i64::from(crc32_ieee(&c.b(0)?)))),
        Op::SQ_BI_UUID_V7 => {
            let ms = hooks
                .clock
                .map_or(1_700_000_000_000u64, |ck| ck.now_ns() / 1_000_000);
            let seed = ms.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (hooks.input_line_number as u64);
            let mut r = [0u8; 10];
            r[..8].copy_from_slice(&seed.to_le_bytes());
            (r[8], r[9]) = ((seed >> 16) as u8, (seed >> 24) as u8);
            c.so(uuid_v7_string(ms, r).as_bytes())
        }
        Op::SQ_BI_PARSE_URL => {
            let p = net::parse_url(&c.s(0)?).map_err(String::from)?;
            let os = |o: Option<String>, st: &mut VmStore<'_>| {
                o.map_or(VH::NULL, |s| st.alloc_owned_str(s.as_bytes()))
            };
            let (sc, ui, ho, pa, qu, fr) = (
                os(p.scheme, c.st),
                os(p.userinfo, c.st),
                os(p.host, c.st),
                c.st.alloc_owned_str(p.path.as_bytes()),
                os(p.query, c.st),
                os(p.fragment, c.st),
            );
            one(
                obj!(c.st; "scheme" => sc, "userinfo" => ui, "host" => ho, "port" => p.port.map_or(VH::NULL, |n| VH::from_i64(i64::from(n))), "path" => pa, "query" => qu, "fragment" => fr),
            )
        }
        Op::SQ_BI_PARSE_QUERY..=Op::SQ_BI_PARSE_LOGFMT => {
            let s = c.s(0)?;
            let pairs = if id == Op::SQ_BI_PARSE_LOGFMT {
                net::parse_logfmt(&s).map_err(String::from)?
            } else {
                net::parse_query_string(&s)
            };
            let es = pairs
                .into_iter()
                .map(|(k, v)| (k, c.st.alloc_owned_str(v.as_bytes())))
                .collect();
            c.oo(es)
        }
        Op::SQ_BI_IP_VALID => one(VH::from_bool(
            vh_str(c.a(0), c.st).is_some_and(|s| net::ip_valid(&s)),
        )),
        Op::SQ_BI_IP_CANONICAL | Op::SQ_BI_IP_CLASS => {
            let s = c.s(0)?;
            let out = if id == Op::SQ_BI_IP_CANONICAL {
                net::ip_canonical(&s).map_err(String::from)?.into_bytes()
            } else {
                net::ip_class(&s).map_err(String::from)?.as_bytes().to_vec()
            };
            c.so(&out)
        }
        _ => one(VH::from_bool(
            net::ip_in_cidr(&c.s(0)?, &c.s(1)?).map_err(String::from)?,
        )),
    }
}

fn eval_str_case(id: u16, s: &str) -> String {
    if id == Op::SQ_BI_CLEAN_WHITESPACE {
        return s.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    let chars: Vec<char> = s.chars().collect();
    let (mut words, mut cur) = (Vec::new(), String::new());
    for (i, &ch) in chars.iter().enumerate() {
        if !ch.is_alphanumeric() {
            if !cur.is_empty() {
                words.push(core::mem::take(&mut cur));
            }
            continue;
        }
        if !cur.is_empty()
            && ch.is_uppercase()
            && (chars
                .get(i.wrapping_sub(1))
                .is_some_and(|p| p.is_lowercase() || p.is_ascii_digit())
                || chars.get(i + 1).is_some_and(|n| n.is_lowercase()))
        {
            words.push(core::mem::take(&mut cur));
        }
        cur.extend(ch.to_lowercase());
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    match id {
        Op::SQ_BI_TO_SNAKE => words.join("_"),
        Op::SQ_BI_TO_KEBAB => words.join("-"),
        _ => words
            .into_iter()
            .enumerate()
            .map(|(i, w)| {
                if id == Op::SQ_BI_TO_CAMEL && i == 0 {
                    w
                } else {
                    let mut cs = w.chars();
                    cs.next().map_or_else(String::new, |f| {
                        alloc::format!("{}{}", f.to_uppercase(), cs.as_str())
                    })
                }
            })
            .collect(),
    }
}
