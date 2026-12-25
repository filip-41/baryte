//! Native jq 1.8.2 builtin dispatch, zero-copy `TreeNode` collection/sort/group kernels,
//! `O(N + G log G)` hash-bucketing, and string/crypto helpers.

use alloc::string::String;
use alloc::{vec, vec::Vec};
use core::cmp::Ordering;

use crate::engine::auto::regex::{RegexCache, RegexScratch};
use crate::host::CancelToken;
use crate::ir::{BuiltinId, EvalDialect, JqBinOp, JqFormatKind, Op};
use crate::model::columnar::hash::{f64_to_sortable_u64, hash_bytes, mix64};
use crate::model::{NodeKind as NK, TreeTape, node_flags};

use super::super::eval_vm_stdlib_builtin;
use super::super::exec::{lookup_field_bytes, unbox_primitive};
use super::super::jq_exec::ModuleMetaHook;
use super::super::jq_math::{abs_exact, handle_as_f64, try_eval_math_builtin_id};
use super::super::jq_time::{
    eval_fromrfc3339, eval_gmtime, eval_mktime, eval_strftime, eval_strptime, eval_torfc3339,
};
use super::super::store::{
    JsonParseHook, MAX_JSON_DEPTH, TapeView, VmStore, decode_tree_scalar_inline, tape_next_sibling,
};
use super::super::value::{ArenaSlotKind as ASK, BigIntVal, ValueHandle as VH, ValueTag as VT};
use super::format::eval_jq_format;
use super::json_ser::{format_json_short, write_handle_json_with_work};
use super::ops::{cmp_jq_checked, eval_jq_add, eval_jq_binop, jq_equal_checked};
use super::regex::eval_match_impl;
use super::{
    EvalLimits, MAX_FLATTEN_ELEMS, arena_kind, array_elements, err_bin, err_val,
    object_entries_shared, promote_container, type_name_of,
};

pub(crate) struct BuiltinEnv<'a> {
    pub now_secs: f64,
    pub module_meta: &'a [(String, String)],
    pub modulemeta_hook: Option<ModuleMetaHook<'a>>,
    pub json_parse: Option<&'a dyn JsonParseHook>,
    pub input_filename: Option<&'a str>,
    pub input_line_number: i64,
    pub debug_out: &'a mut Vec<String>,
    pub limits: EvalLimits<'a>,
    pub uuid_counter: &'a mut u64,
    pub regex_cache: &'a mut RegexCache,
    pub regex_scratch: &'a mut RegexScratch,
}

pub(crate) enum BuiltinOutcome {
    Value(VH),
    Backtrack,
}

fn tojson_checked(
    input: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let mut out = String::new();
    let mut work = 0usize;
    let res = write_handle_json_with_work(
        input,
        store,
        &mut out,
        limits.str_limit(),
        &mut work,
        limits.max_work,
        limits.cancel,
    );
    limits.charge_work(work);
    res?;
    Ok(store.alloc_owned_str(out.as_bytes()))
}

#[inline]
fn shallow_tree_node(tape: &TreeTape<'_>, tid: u32, nidx: u32, store: &mut VmStore<'_>) -> VH {
    let cn = tape.nodes()[nidx as usize];
    if cn.is_container() {
        VH::from_tree_node(tid, nidx)
    } else {
        decode_tree_scalar_inline(tape, cn).unwrap_or_else(|| store.tree_node_to_handle(tid, nidx))
    }
}

/// Extracts direct child handles of an array without deep-promoting `TreeNode` children.
fn array_child_handles(h: VH, store: &mut VmStore<'_>) -> Result<Option<Vec<VH>>, String> {
    let h = unbox_primitive(h, store);
    match h.tag() {
        VT::ArenaArr => {
            let shared = store.arena.is_shared(h.arena_slot().unwrap());
            let Some(ASK::Array(v)) = arena_kind(h, store) else {
                return Ok(None);
            };
            let elems = v.clone();
            if shared {
                elems.iter().for_each(|&e| store.mark_shared(e));
            }
            Ok(Some(elems))
        }
        VT::TreeNode => {
            let Some((tid, nidx)) = h.as_tree_node() else {
                return Ok(None);
            };
            let Some(att) = store.clone_attached_tape(tid) else {
                return Ok(None);
            };
            let (tape, nodes) = (att.as_tape(), att.as_tape().nodes());
            let Some(&node) = nodes
                .get(nidx as usize)
                .filter(|n| n.kind() == Some(NK::Array))
            else {
                return Ok(None);
            };
            let end = (nidx as usize)
                .saturating_add(node.n() as usize)
                .min(nodes.len());
            let (mut cur, mut out) = (
                nidx as usize + 1,
                Vec::with_capacity(tape.container_len(nidx).unwrap_or(0) as usize),
            );
            while cur < end {
                out.push(shallow_tree_node(tape, tid, cur as u32, store));
                cur = tape_next_sibling(nodes, cur);
            }
            Ok(Some(out))
        }
        VT::VariantRef => Ok(array_elements(promote_container(h, store)?, store)),
        _ => Ok(None),
    }
}

/// Dispatches all native jq 1.8.2 builtins plus internal fast-path array/field kernels by `u16` ID.
pub(crate) fn eval_native_builtin_id(
    id: u16,
    input: VH,
    args: &[VH],
    store: &mut VmStore<'_>,
    env: &mut BuiltinEnv<'_>,
) -> Result<BuiltinOutcome, String> {
    let input = unbox_primitive(input, store);
    let mut uargs = [VH::NULL; 3];
    if args.len() <= 3 {
        for (i, &a) in args.iter().enumerate() {
            uargs[i] = unbox_primitive(a, store);
        }
        if let Some(res) = try_eval_math_builtin_id(id, input, &uargs[..args.len()], store)? {
            return Ok(BuiltinOutcome::Value(res));
        }
    }
    let ty = type_name_of(input, store);
    if let Some(keep) = match id {
        Op::JQ_BI_NULLS => Some(ty == "null"),
        Op::JQ_BI_BOOLEANS => Some(ty == "boolean"),
        Op::JQ_BI_NUMBERS => Some(ty == "number"),
        Op::JQ_BI_STRINGS => Some(ty == "string"),
        Op::JQ_BI_ARRAYS => Some(ty == "array"),
        Op::JQ_BI_OBJECTS => Some(ty == "object"),
        Op::JQ_BI_ITERABLES => Some(matches!(ty, "array" | "object")),
        Op::JQ_BI_SCALARS => Some(!matches!(ty, "array" | "object")),
        Op::JQ_BI_VALUES => Some(ty != "null"),
        _ => None,
    } {
        return Ok(if keep {
            BuiltinOutcome::Value(input)
        } else {
            BuiltinOutcome::Backtrack
        });
    }
    macro_rules! s_err {
        ($h:expr, $t:expr) => {
            store.str_ref(&$h).ok_or_else(|| err_val($h, store, $t))?
        };
    }
    macro_rules! s_msg {
        ($h:expr, $m:expr) => {
            store.str_ref(&$h).ok_or_else(|| String::from($m))?
        };
    }
    macro_rules! s_pair {
        ($m:expr) => {
            match (store.str_ref(&input), store.str_ref(&uargs[0])) {
                (Some(a), Some(b)) => (a, b),
                _ => return Err($m),
            }
        };
    }
    macro_rules! arr {
        ($e:expr) => {{
            let v = $e;
            store.alloc_array(v)
        }};
    }
    macro_rules! s_alloc {
        ($e:expr) => {{
            let b = $e;
            store.alloc_owned_str(b)
        }};
    }

    let val = match (id, args.len()) {
        (Op::JQ_BI_TYPE, 0) => s_alloc!(ty.as_bytes()),
        (Op::JQ_BI_LENGTH, 0) => eval_length(input, store)?,
        (Op::JQ_BI_UTF8BYTELENGTH, 0) => {
            VH::from_i64(s_err!(input, "only strings have UTF-8 byte length").len() as i64)
        }
        (Op::JQ_BI_KEYS | Op::JQ_BI_KEYS_UNSORTED, 0) => {
            eval_keys(input, id == Op::JQ_BI_KEYS, store)?
        }
        (Op::JQ_BI_HAS, 1) => eval_has(input, uargs[0], store)?,
        (Op::JQ_BI_CONTAINS, 1) => eval_contains(input, uargs[0], store, env.limits)?,
        (Op::JQ_BI_ADD, 0) => eval_add0(input, store, env.limits)?,
        (Op::JQ_BI_SORT..=Op::JQ_BI_MINMAX_FIELD, _) => {
            eval_order_op(id, input, args, store, env.limits.cancel)?
        }
        (Op::JQ_BI_MAP_FIELD_ADD, 1) => eval_field_fold(
            input,
            VH::NULL,
            args[0],
            JqBinOp::Add,
            0,
            true,
            store,
            env.limits,
        )?,
        (Op::JQ_BI_REDUCE_FIELD_OP, 3) => {
            let c = args[2].as_i64().unwrap_or(0);
            let bop = JqBinOp::from_u8((c & 0xFF) as u8).unwrap_or(JqBinOp::Add);
            eval_field_fold(input, args[0], args[1], bop, c, false, store, env.limits)?
        }
        (Op::JQ_BI_FLATTEN_IMPL, 1) => eval_flatten(input, args[0], store, env.limits)?,
        (Op::JQ_BI_BSEARCH, 1) => eval_bsearch(input, uargs[0], store, env.limits.cancel)?,
        (Op::JQ_BI_TOSTRING, 0) if matches!(input.tag(), VT::StrInline | VT::StrSpan) => input,
        (Op::JQ_BI_TOJSON | Op::JQ_BI_TOSTRING, 0) => tojson_checked(input, store, env.limits)?,
        (Op::JQ_BI_FROMJSON, 0) => {
            let b = s_err!(input, "only strings can be parsed")
                .as_bytes()
                .to_vec();
            env.json_parse
                .ok_or_else(|| String::from("JSON parsing requires a JsonParseHook"))?
                .parse_json(&b, store)?
        }
        (Op::JQ_BI_TONUMBER, 0) => eval_tonumber(input, store)?,
        (Op::JQ_BI_EXPLODE, 0) => eval_explode(input, store, env.limits)?,
        (Op::JQ_BI_IMPLODE, 0) => eval_implode(input, store)?,
        (Op::JQ_BI_STARTSWITH | Op::JQ_BI_ENDSWITH, 1) => {
            let name = Op::jq_builtin_name(id).unwrap_or("");
            let (a, b) = s_pair!(alloc::format!("{name}() requires string inputs"));
            VH::from_bool(if id == Op::JQ_BI_STARTSWITH {
                a.starts_with(b)
            } else {
                a.ends_with(b)
            })
        }
        (Op::JQ_BI_SPLIT, 1) => {
            if !matches!(input.tag(), VT::StrInline | VT::StrSpan)
                || !matches!(uargs[0].tag(), VT::StrInline | VT::StrSpan)
            {
                return Err(String::from("split input and separator must be strings"));
            }
            eval_split_handles(input, uargs[0], store, env.limits)?
        }
        (Op::JQ_BI_STRINDICES, 1) => {
            let (a, b) = (
                s_err!(input, "cannot be searched, as it is not a string"),
                s_err!(uargs[0], "is not a string"),
            );
            let out = eval_strindices(a, b, store.estimated_owned_bytes(), env.limits)?;
            arr!(out)
        }
        (
            Op::JQ_BI_ASCII_DOWNCASE
            | Op::JQ_BI_ASCII_UPCASE
            | Op::JQ_BI_TRIM
            | Op::JQ_BI_LTRIM
            | Op::JQ_BI_RTRIM,
            0,
        ) => {
            let s = store.str_ref(&input).ok_or_else(|| match id {
                Op::JQ_BI_ASCII_DOWNCASE => err_val(input, store, "cannot be lowercased"),
                Op::JQ_BI_ASCII_UPCASE => err_val(input, store, "cannot be uppercased"),
                _ => String::from("trim input must be a string"),
            })?;
            let out = match id {
                Op::JQ_BI_ASCII_DOWNCASE => s.to_ascii_lowercase(),
                Op::JQ_BI_ASCII_UPCASE => s.to_ascii_uppercase(),
                Op::JQ_BI_TRIM => String::from(s.trim()),
                Op::JQ_BI_LTRIM => String::from(s.trim_start()),
                _ => String::from(s.trim_end()),
            };
            s_alloc!(out.as_bytes())
        }
        (Op::JQ_BI_FORMAT, 1) => {
            let f = s_msg!(uargs[0], "format/1 requires a string format name");
            let kind = JqFormatKind::from_name(f)
                .ok_or_else(|| alloc::format!("{f} is not a valid format"))?;
            eval_jq_format(kind, input, store, env.limits)?
        }
        (Op::JQ_BI_NAN, 0) => VH::from_f64(f64::NAN),
        (Op::JQ_BI_INFINITE, 0) => VH::from_f64(f64::INFINITY),
        (Op::JQ_BI_ISNAN | Op::JQ_BI_ISINFINITE | Op::JQ_BI_ISNORMAL, 0) => {
            VH::from_bool(handle_as_f64(input, store).is_some_and(|f| match id {
                Op::JQ_BI_ISNAN => f.is_nan(),
                Op::JQ_BI_ISINFINITE => f.is_infinite(),
                _ => f.is_normal(),
            }))
        }
        (Op::JQ_BI_HAVE_DECNUM | Op::JQ_BI_HAVE_LITERAL_NUMBERS, 0) => VH::from_bool(false),
        (Op::JQ_BI_NOW, 0) => VH::from_f64(env.now_secs),
        (Op::JQ_BI_GMTIME | Op::JQ_BI_LOCALTIME, 0) => eval_gmtime(input, store)?,
        (Op::JQ_BI_MKTIME, 0) => eval_mktime(promote_container(input, store)?, store)?,
        (Op::JQ_BI_STRFTIME | Op::JQ_BI_STRFLOCALTIME, 1) => {
            let name = Op::jq_builtin_name(id).unwrap_or("strftime");
            eval_strftime(promote_container(input, store)?, uargs[0], store, name)?
        }
        (Op::JQ_BI_STRPTIME, 1) => eval_strptime(input, uargs[0], store)?,
        (Op::JQ_BI_FROMRFC3339, 0) => eval_fromrfc3339(input, store)?,
        (Op::JQ_BI_TORFC3339, 0) => eval_torfc3339(input, store)?,
        (Op::JQ_BI_UUID_V4 | Op::JQ_BI_UUID_V7, 0) => eval_uuid(
            id == Op::JQ_BI_UUID_V7,
            env.now_secs,
            env.uuid_counter,
            store,
        ),
        (Op::JQ_BI_DEBUG | Op::JQ_BI_STDERR, 0) => {
            let jh = tojson_checked(input, store, env.limits)?;
            env.debug_out
                .push(String::from(store.str_ref(&jh).unwrap_or("")));
            input
        }
        (Op::JQ_BI_BUILTINS, 0) => arr!(
            crate::ir::JQ_BUILTIN_NAMES
                .iter()
                .map(|s| store.alloc_owned_str(s.as_bytes()))
                .collect()
        ),
        (Op::JQ_BI_MODULEMETA, 0) => {
            let mn = String::from(s_msg!(
                input,
                "modulemeta input module name must be a string"
            ));
            let mj = if let Some((_, j)) = env.module_meta.iter().find(|(k, _)| *k == mn) {
                j.clone()
            } else if let Some(h) = env.modulemeta_hook {
                h(&mn)?
            } else {
                return Err(alloc::format!("module not found: {mn}"));
            };
            env.json_parse
                .ok_or_else(|| String::from("JSON parsing requires a JsonParseHook"))?
                .parse_json(mj.as_bytes(), store)?
        }
        (Op::JQ_BI_GET_SEARCH_LIST, 0) => store.alloc_array(Vec::new()),
        (Op::JQ_BI_GET_PROG_ORIGIN | Op::JQ_BI_GET_JQ_ORIGIN, 0) => s_alloc!(b""),
        (Op::JQ_BI_INPUT_FILENAME, 0) => env
            .input_filename
            .map_or(VH::NULL, |f| store.alloc_owned_str(f.as_bytes())),
        (Op::JQ_BI_INPUT_LINE_NUMBER, 0) => VH::from_i64(env.input_line_number),
        (
            Op::JQ_BI_HEX_ENCODE
            | Op::JQ_BI_BASE64URL_ENCODE
            | Op::JQ_BI_MD5
            | Op::JQ_BI_SHA256
            | Op::JQ_BI_HEX_DECODE
            | Op::JQ_BI_BASE64URL_DECODE,
            0,
        ) => {
            let (bid, str_only) = match id {
                Op::JQ_BI_HEX_ENCODE => (BuiltinId::ToHex, false),
                Op::JQ_BI_BASE64URL_ENCODE => (BuiltinId::Base64UrlEncode, false),
                Op::JQ_BI_MD5 => (BuiltinId::Md5, false),
                Op::JQ_BI_SHA256 => (BuiltinId::Sha256, false),
                Op::JQ_BI_HEX_DECODE => (BuiltinId::FromHex, true),
                _ => (BuiltinId::Base64UrlDecode, true),
            };
            let ok = if str_only {
                store.str_ref(&input).is_some()
            } else {
                matches!(
                    input.tag(),
                    VT::StrInline | VT::StrSpan | VT::BytesInline | VT::BytesSpan
                )
            };
            if !ok {
                let kind = if str_only {
                    "string"
                } else {
                    "string or bytes"
                };
                return Err(alloc::format!(
                    "{} requires {kind} input",
                    Op::jq_builtin_name(id).unwrap_or("builtin")
                ));
            }
            eval_vm_stdlib_builtin(bid, &[input], EvalDialect::Jq2vl, store)?
        }
        (Op::JQ_BI_MATCH_IMPL, 3) => {
            eval_match_impl(input, uargs[0], uargs[1], uargs[2], store, env)?
        }
        _ => {
            return Err(alloc::format!(
                "unknown builtin {}/{}",
                Op::jq_builtin_name(id).unwrap_or("<unknown>"),
                args.len()
            ));
        }
    };
    Ok(BuiltinOutcome::Value(val))
}

fn eval_implode(input: VH, store: &mut VmStore<'_>) -> Result<VH, String> {
    let elems = array_child_handles(input, store)?
        .ok_or_else(|| String::from("implode input must be an array"))?;
    let mut s = String::with_capacity(elems.len());
    for e in elems {
        let f = handle_as_f64(e, store).ok_or_else(|| {
            err_val(
                e,
                store,
                "can't be imploded, unicode codepoint needs to be numeric",
            )
        })?;
        if f.is_nan() {
            return Err(String::from(
                "number (null) can't be imploded, unicode codepoint needs to be numeric",
            ));
        }
        s.push(if !f.is_finite() || !(0.0..=0x10FFFF as f64).contains(&f) {
            '\u{FFFD}'
        } else {
            char::from_u32(libm::trunc(f) as u32).unwrap_or('\u{FFFD}')
        });
    }
    Ok(store.alloc_owned_str(s.as_bytes()))
}

fn eval_length(input: VH, store: &mut VmStore<'_>) -> Result<VH, String> {
    if let Some(abs) = abs_exact(input, store) {
        return Ok(abs);
    }
    let n = match input.tag() {
        VT::Null | VT::Absent => 0,
        VT::Bool => return Err(err_val(input, store, "has no length")),
        VT::StrInline | VT::StrSpan => store.str_ref(&input).unwrap_or("").chars().count(),
        VT::BytesInline | VT::BytesSpan => store.str_bytes(&input).len(),
        VT::TreeNode => input
            .as_tree_node()
            .and_then(|(t, i)| store.tape_view(t)?.container_len_jq(i as usize))
            .ok_or_else(|| err_val(input, store, "has no length"))?,
        _ => match arena_kind(promote_container(input, store)?, store) {
            Some(ASK::Array(v)) => v.len(),
            Some(ASK::Object(o)) => o.entries.len(),
            _ => return Err(err_val(input, store, "has no length")),
        },
    };
    Ok(VH::from_i64(n as i64))
}

fn eval_keys(input: VH, sorted: bool, store: &mut VmStore<'_>) -> Result<VH, String> {
    let ip = promote_container(input, store)?;
    match arena_kind(ip, store) {
        Some(ASK::Array(v)) => {
            let n = v.len() as i64;
            Ok(store.alloc_array((0..n).map(VH::from_i64).collect()))
        }
        Some(ASK::Object(o)) => {
            let mut ks: Vec<_> = o.entries.iter().map(|&(k, _)| k).collect();
            if sorted {
                ks.sort_by(|a, b| store.str_bytes(a).cmp(store.str_bytes(b)));
            }
            Ok(store.alloc_array(ks))
        }
        _ => Err(err_val(ip, store, "has no keys")),
    }
}

fn eval_uuid(is_v7: bool, now_secs: f64, ctr: &mut u64, store: &mut VmStore<'_>) -> VH {
    *ctr = ctr.wrapping_add(1);
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&mix64(*ctr).to_be_bytes());
    b[8..].copy_from_slice(
        &mix64(ctr.wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xA5A5_5A5A).to_be_bytes(),
    );
    if is_v7 {
        b[..6].copy_from_slice(&((now_secs * 1000.0).max(0.0) as u64).to_be_bytes()[2..]);
    }
    (b[6], b[8]) = (
        (b[6] & 0x0F) | if is_v7 { 0x70 } else { 0x40 },
        (b[8] & 0x3F) | 0x80,
    );
    let out = crate::engine::stdlib::format_uuid_bytes(b);
    store.alloc_owned_str(out.as_bytes())
}

fn eval_has(input: VH, key: VH, store: &mut VmStore<'_>) -> Result<VH, String> {
    if matches!(input.tag(), VT::Null | VT::Absent) {
        return Ok(VH::from_bool(false));
    }
    let ty = type_name_of(input, store);
    let bad = || {
        alloc::format!(
            "Cannot check whether {ty} has a {} key",
            type_name_of(key, store)
        )
    };
    match ty {
        "object" if matches!(key.tag(), VT::StrInline | VT::StrSpan) => {
            let kb = store.str_bytes(&key).to_vec();
            Ok(VH::from_bool(
                lookup_field_bytes(input, &kb, store).is_some(),
            ))
        }
        "array" => {
            let f = handle_as_f64(key, store).ok_or_else(bad)?;
            let len = eval_length(input, store)?.as_i64().unwrap_or(0) as usize;
            Ok(VH::from_bool(
                f.is_finite() && f >= 0.0 && (libm::trunc(f) as usize) < len,
            ))
        }
        _ => Err(bad()),
    }
}

fn eval_contains(
    a: VH,
    b: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let cancel = limits.cancel;
    let (ap, bp) = (promote_container(a, store)?, promote_container(b, store)?);
    let ta0 = type_name_of(ap, store);
    if ta0 != type_name_of(bp, store)
        || (ta0 == "boolean" && !jq_equal_checked(ap, bp, store, cancel)?)
    {
        return Err(err_bin(
            ap,
            bp,
            store,
            "cannot have their containment checked",
        ));
    }
    enum Fr {
        Arr(Vec<VH>, Vec<VH>, usize, usize, usize),
        Obj(u32, Vec<(Vec<u8>, VH)>, usize, usize),
    }
    let (mut stk, mut cur, mut work) = (Vec::new(), (ap, bp, 0usize), 0usize);
    loop {
        limits.check_work(&mut work, "Containment work budget exceeded")?;
        let (ca, cb, d) = cur;
        if d > MAX_JSON_DEPTH {
            return Err(String::from("Containment check too deep"));
        }
        let (ca, cb) = (promote_container(ca, store)?, promote_container(cb, store)?);
        let ta = type_name_of(ca, store);
        let imm = if ta != type_name_of(cb, store) {
            Some(false)
        } else if ta == "string" {
            Some(
                store
                    .str_ref(&ca)
                    .unwrap_or("")
                    .contains(store.str_ref(&cb).unwrap_or("")),
            )
        } else if ta == "array" {
            let (ea, eb) = (
                array_elements(ca, store).unwrap_or_default(),
                array_elements(cb, store).unwrap_or_default(),
            );
            if eb.is_empty() || ea.is_empty() {
                Some(eb.is_empty())
            } else {
                cur = (ea[0], eb[0], d + 1);
                stk.push(Fr::Arr(ea, eb, 0, 0, d + 1));
                None
            }
        } else if ta == "object" {
            let bs: Vec<_> = match arena_kind(cb, store) {
                Some(ASK::Object(o)) => o
                    .entries
                    .iter()
                    .map(|&(k, v)| (store.str_bytes(&k).to_vec(), v))
                    .collect(),
                _ => Vec::new(),
            };
            let aslot = ca.arena_slot().unwrap();
            if bs.is_empty() {
                Some(true)
            } else if let Some(av) = store.get_object_field(aslot, &bs[0].0) {
                cur = (av, bs[0].1, d + 1);
                stk.push(Fr::Obj(aslot, bs, 0, d + 1));
                None
            } else {
                Some(false)
            }
        } else {
            Some(jq_equal_checked(ca, cb, store, cancel)?)
        };
        let Some(mut res) = imm else { continue };
        while let Some(top) = stk.last_mut() {
            match top {
                Fr::Arr(ea, eb, bi, ai, d) => {
                    let (i, lim) = if res {
                        *bi += 1;
                        *ai = 0;
                        (*bi, eb.len())
                    } else {
                        *ai += 1;
                        (*ai, ea.len())
                    };
                    if i < lim {
                        cur = (ea[*ai], eb[*bi], *d);
                        break;
                    }
                }
                Fr::Obj(slot, bs, idx, d) if res && *idx + 1 < bs.len() => {
                    *idx += 1;
                    if let Some(av) = store.get_object_field(*slot, &bs[*idx].0) {
                        cur = (av, bs[*idx].1, *d);
                        break;
                    }
                    res = false;
                }
                _ => {}
            }
            stk.pop();
        }
        if stk.is_empty() {
            return Ok(VH::from_bool(res));
        }
    }
}

fn eval_add0(input: VH, store: &mut VmStore<'_>, limits: EvalLimits<'_>) -> Result<VH, String> {
    let elems = if let Some(arr) = array_child_handles(input, store)? {
        arr
    } else {
        let ip = promote_container(input, store)?;
        if let Some(entries) = object_entries_shared(ip, store) {
            entries.into_iter().map(|(_, v)| v).collect()
        } else {
            return Err(alloc::format!(
                "Cannot iterate over {}",
                err_val(ip, store, "")
            ));
        }
    };
    elems
        .into_iter()
        .try_fold(VH::NULL, |acc, e| eval_jq_add(acc, e, store, limits))
}

fn unwrap_scalar_keys(keys: &[VH], store: &VmStore<'_>) -> Option<Vec<VH>> {
    keys.iter()
        .map(|&k| match arena_kind(k, store)? {
            ASK::Array(v)
                if v.len() == 1
                    && !matches!(
                        v[0].tag(),
                        VT::ArenaArr | VT::ArenaObj | VT::TreeNode | VT::VariantRef
                    ) =>
            {
                Some(v[0])
            }
            _ => None,
        })
        .collect()
}

fn finish_pair_sort<T: Ord>(mut pairs: Vec<(T, u32)>, k_lim: Option<usize>) -> Vec<u32> {
    if let Some(k) = k_lim
        && k < pairs.len()
    {
        pairs.select_nth_unstable(k);
        pairs.truncate(k);
    }
    pairs.sort_unstable();
    pairs.into_iter().map(|(_, i)| i).collect()
}

fn sort_indices_by_keys(
    keys: &[VH],
    top_k: Option<usize>,
    store: &VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<Vec<u32>, String> {
    let n = keys.len();
    if n == 0 || top_k == Some(0) {
        return Ok(Vec::new());
    }
    let k_lim = top_k.map(|k| k.min(n));
    if keys.iter().all(|k| k.tag() == VT::Int) {
        let pairs = keys
            .iter()
            .enumerate()
            .map(|(i, k)| (k.as_i64().unwrap(), i as u32))
            .collect();
        return Ok(finish_pair_sort(pairs, k_lim));
    }
    if keys.iter().all(|k| {
        k.tag() == VT::Float
            || (k.tag() == VT::Int && k.as_i64().unwrap().unsigned_abs() <= (1u64 << 53))
    }) {
        let pairs = keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                (
                    f64_to_sortable_u64(k.as_f64().unwrap_or_else(|| k.as_i64().unwrap() as f64)),
                    i as u32,
                )
            })
            .collect();
        return Ok(finish_pair_sort(pairs, k_lim));
    }
    let (mut idxs, mut err): (Vec<u32>, Option<String>) = ((0..n as u32).collect(), None);
    let mut cmp_idx = |&a: &u32, &b: &u32| {
        if err.is_some() {
            return Ordering::Equal;
        }
        match cmp_jq_checked(keys[a as usize], keys[b as usize], store, cancel) {
            Ok(Ordering::Equal) => a.cmp(&b),
            Ok(o) => o,
            Err(e) => {
                err = Some(e);
                Ordering::Equal
            }
        }
    };
    if let Some(k) = k_lim.filter(|&k| k < n) {
        idxs.select_nth_unstable_by(k, &mut cmp_idx);
        idxs.truncate(k);
    }
    idxs.sort_unstable_by(&mut cmp_idx);
    err.map_or(Ok(idxs), Err)
}

#[inline]
fn bucket_rehash<T>(
    tbl: &mut Vec<u32>,
    mask: &mut usize,
    hv: u64,
    items: &[T],
    h_of: impl Fn(&T) -> u64,
) -> usize {
    *mask = tbl.len() * 2 - 1;
    *tbl = vec![0u32; tbl.len() * 2];
    for (gi, it) in items.iter().enumerate() {
        let mut p = (h_of(it) as usize) & *mask;
        while tbl[p] != 0 {
            p = (p + 1) & *mask;
        }
        tbl[p] = (gi + 1) as u32;
    }
    let mut at = (hv as usize) & *mask;
    while tbl[at] != 0 {
        at = (at + 1) & *mask;
    }
    at
}

/// Unified `O(N + G log G)` hash-bucketing for integer or string keys.
fn bucket_emit(
    elems: &[VH],
    is_group: bool,
    store: &mut VmStore<'_>,
    hash_at: impl Fn(usize, &VmStore<'_>) -> u64,
    eq_idx: impl Fn(usize, usize, &VmStore<'_>) -> bool,
    cmp_idx: impl Fn(usize, usize, &VmStore<'_>) -> Ordering,
) -> VH {
    let (mut tbl, mut mask) = (vec![0u32; 128], 127usize);
    let mut gs: Vec<(u32, u64, u32)> = Vec::with_capacity(32);
    let mut groups: Vec<Vec<VH>> = if is_group {
        Vec::with_capacity(32)
    } else {
        Vec::new()
    };
    for (i, &el) in elems.iter().enumerate() {
        let hv = hash_at(i, store);
        let (mut at, mut hit) = ((hv as usize) & mask, None);
        while tbl[at] != 0 {
            let gi = (tbl[at] - 1) as usize;
            if gs[gi].1 == hv && eq_idx(gs[gi].0 as usize, i, store) {
                hit = Some(gi);
                break;
            }
            at = (at + 1) & mask;
        }
        if let Some(gi) = hit {
            if is_group {
                groups[gi].push(el);
            }
            continue;
        }
        if gs.len() * 2 >= tbl.len() {
            at = bucket_rehash(&mut tbl, &mut mask, hv, &gs, |g| g.1);
        }
        let gi = gs.len() as u32;
        gs.push((i as u32, hv, gi));
        if is_group {
            groups.push(vec![el]);
        }
        tbl[at] = gi + 1;
    }
    gs.sort_unstable_by(|a, b| cmp_idx(a.0 as usize, b.0 as usize, store));
    let out = gs
        .into_iter()
        .map(|(head, _, gi)| {
            if !is_group {
                return elems[head as usize];
            }
            store.alloc_array(core::mem::take(&mut groups[gi as usize]))
        })
        .collect();
    store.alloc_array(out)
}

fn group_or_unique_with_keys(
    elems: &[VH],
    keys: &[VH],
    is_group: bool,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<VH, String> {
    if elems.is_empty() {
        return Ok(store.alloc_array(Vec::new()));
    }
    if keys.iter().all(|k| k.tag() == VT::Int) {
        return Ok(bucket_emit(
            elems,
            is_group,
            store,
            |i, _| mix64(keys[i].as_i64().unwrap() as u64),
            |a, b, _| keys[a].as_i64() == keys[b].as_i64(),
            |a, b, _| keys[a].as_i64().unwrap().cmp(&keys[b].as_i64().unwrap()),
        ));
    }
    if keys
        .iter()
        .all(|k| matches!(k.tag(), VT::StrInline | VT::StrSpan))
    {
        let seed = store.arena.hash_seed();
        return Ok(bucket_emit(
            elems,
            is_group,
            store,
            |i, st| hash_bytes(st.str_bytes(&keys[i]), seed),
            |a, b, st| st.str_bytes(&keys[a]) == st.str_bytes(&keys[b]),
            |a, b, st| st.str_bytes(&keys[a]).cmp(st.str_bytes(&keys[b])),
        ));
    }
    let order = sort_indices_by_keys(keys, None, store, cancel)?;
    let (mut out, mut run, mut prev) = (Vec::new(), Vec::new(), None::<VH>);
    for idx in order {
        let (e, k) = (elems[idx as usize], keys[idx as usize]);
        let same = match prev {
            Some(pk) => jq_equal_checked(pk, k, store, cancel)?,
            None => false,
        };
        if !same {
            if is_group && !run.is_empty() {
                out.push(store.alloc_array(core::mem::take(&mut run)));
            } else if !is_group {
                out.push(e);
            }
            prev = Some(k);
        }
        if is_group {
            run.push(e);
        }
    }
    if is_group && !run.is_empty() {
        out.push(store.alloc_array(run));
    }
    Ok(store.alloc_array(out))
}

enum TapeOrderOut {
    Empty,
    Single(VH),
    Flat(Vec<VH>),
    Groups(Vec<Vec<VH>>),
}

#[allow(clippy::too_many_arguments)]
fn tape_bucket_field<K: Copy + Eq + Ord>(
    tv: TapeView<'_>,
    tid: u32,
    first: usize,
    end: usize,
    kb: &[u8],
    is_group: bool,
    cancel: Option<&dyn CancelToken>,
    key_at: impl Fn(crate::model::Node) -> Option<(K, u64)>,
) -> Option<Result<TapeOrderOut, String>> {
    let nodes = tv.nodes;
    let (mut tbl, mut mask) = (vec![0u32; 128], 127usize);
    let mut keys: Vec<(K, u64, u32)> = Vec::with_capacity(32);
    let (mut groups, mut firsts) = (Vec::<Vec<VH>>::new(), Vec::<VH>::new());
    let (mut cur, mut step) = (first, 0usize);
    while cur < end {
        if (step & 4095) == 0 && cancel.is_some_and(CancelToken::is_cancelled) {
            return Some(Err(String::from("cancelled")));
        }
        step += 1;
        if nodes[cur].kind() != Some(NK::Object) {
            return None;
        }
        let (kv, hv) = key_at(nodes[tv.field_node(cur as u32, kb)? as usize])?;
        let (mut at, mut hit) = ((hv as usize) & mask, None);
        while tbl[at] != 0 {
            let gi = (tbl[at] - 1) as usize;
            if keys[gi].1 == hv && keys[gi].0 == kv {
                hit = Some(gi);
                break;
            }
            at = (at + 1) & mask;
        }
        let eh = VH::from_tree_node(tid, cur as u32);
        if let Some(gi) = hit {
            if is_group {
                groups[gi].push(eh);
            }
        } else {
            if keys.len() * 2 >= tbl.len() {
                at = bucket_rehash(&mut tbl, &mut mask, hv, &keys, |g| g.1);
            }
            let gi = keys.len() as u32;
            keys.push((kv, hv, gi));
            if is_group {
                groups.push(vec![eh]);
            } else {
                firsts.push(eh);
            }
            tbl[at] = gi + 1;
        }
        cur = tape_next_sibling(nodes, cur);
    }
    keys.sort_unstable_by_key(|a| a.0);
    Some(Ok(if is_group {
        TapeOrderOut::Groups(
            keys.into_iter()
                .map(|(_, _, gi)| core::mem::take(&mut groups[gi as usize]))
                .collect(),
        )
    } else {
        TapeOrderOut::Flat(
            keys.into_iter()
                .map(|(_, _, gi)| firsts[gi as usize])
                .collect(),
        )
    }))
}

#[allow(clippy::too_many_arguments)]
fn tape_sort_or_minmax<K: Copy + Ord>(
    tv: TapeView<'_>,
    tid: u32,
    first: usize,
    end: usize,
    kb: &[u8],
    cap: usize,
    k_lim: Option<usize>,
    minmax_max: Option<bool>,
    cancel: Option<&dyn CancelToken>,
    key_at: impl Fn(crate::model::Node) -> Option<K>,
) -> Option<Result<TapeOrderOut, String>> {
    let nodes = tv.nodes;
    if let Some(is_max) = minmax_max {
        let mut best_k = key_at(nodes[tv.field_node(first as u32, kb)? as usize])?;
        let (mut best_i, mut cur, mut step) =
            (first as u32, tape_next_sibling(nodes, first), 1usize);
        while cur < end {
            if (step & 4095) == 0 && cancel.is_some_and(CancelToken::is_cancelled) {
                return Some(Err(String::from("cancelled")));
            }
            step += 1;
            if nodes[cur].kind() != Some(NK::Object) {
                return None;
            }
            let kv = key_at(nodes[tv.field_node(cur as u32, kb)? as usize])?;
            if (is_max && kv >= best_k) || (!is_max && kv < best_k) {
                (best_k, best_i) = (kv, cur as u32);
            }
            cur = tape_next_sibling(nodes, cur);
        }
        return Some(Ok(TapeOrderOut::Single(VH::from_tree_node(tid, best_i))));
    }
    let mut pairs: Vec<(K, u32)> = Vec::with_capacity(cap);
    let (mut cur, mut step) = (first, 0usize);
    while cur < end {
        if (step & 4095) == 0 && cancel.is_some_and(CancelToken::is_cancelled) {
            return Some(Err(String::from("cancelled")));
        }
        step += 1;
        if nodes[cur].kind() != Some(NK::Object) {
            return None;
        }
        let kv = key_at(nodes[tv.field_node(cur as u32, kb)? as usize])?;
        pairs.push((kv, cur as u32));
        cur = tape_next_sibling(nodes, cur);
    }
    let ord = finish_pair_sort(pairs, k_lim);
    Some(Ok(TapeOrderOut::Flat(
        ord.into_iter()
            .map(|idx| VH::from_tree_node(tid, idx))
            .collect(),
    )))
}

/// Zero-copy single-pass `TapeView` fast path for `group_by(.k)`, `unique_by(.k)`,
/// `sort_by(.k)`, `min_by(.k)`, and `max_by(.k)` on homogeneous `TreeNode` object arrays.
fn try_eval_tape_field_order(
    id: u16,
    input: VH,
    args: &[VH],
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Option<Result<VH, String>> {
    let (tid, nidx) = input.as_tree_node()?;
    let kh = single_key_handle(args.first().copied()?, store)?;
    let mut kbuf = [0u8; 64];
    let klen = {
        let kb = store.str_bytes(&kh);
        if kb.len() > kbuf.len() {
            return None;
        }
        kbuf[..kb.len()].copy_from_slice(kb);
        kb.len()
    };
    let (kb, seed) = (&kbuf[..klen], store.arena.hash_seed());

    let out = {
        let tv = store.tape_view(tid)?;
        let nodes = tv.nodes;
        let arr = *nodes.get(nidx as usize)?;
        if arr.kind() != Some(NK::Array) {
            return None;
        }
        let end = (nidx as usize)
            .saturating_add(arr.n() as usize)
            .min(nodes.len());
        let first = nidx as usize + 1;
        if first >= end {
            Ok(TapeOrderOut::Empty)
        } else {
            if nodes[first].kind() != Some(NK::Object) {
                return None;
            }
            let n0 = nodes[tv.field_node(first as u32, kb)? as usize];
            let plain_str = |n: crate::model::Node| -> Option<&[u8]> {
                (n.kind() == Some(NK::String) && (n.flags() & node_flags::NEEDS_DECODE) == 0)
                    .then(|| tv.raw_bytes(n))?
            };
            let int_key =
                |n: crate::model::Node| -> Option<i64> { tv.decode_scalar_inline(n)?.as_i64() };
            let float_key = |n: crate::model::Node| -> Option<u64> {
                let h = tv.decode_scalar_inline(n)?;
                let fv = match h.as_f64() {
                    Some(f) => f,
                    None => {
                        let iv = h.as_i64()?;
                        if iv.unsigned_abs() > (1u64 << 53) {
                            return None;
                        }
                        iv as f64
                    }
                };
                Some(f64_to_sortable_u64(fv))
            };
            match id {
                Op::JQ_BI_GROUP_FIELD | Op::JQ_BI_UNIQUE_FIELD => {
                    let is_group = id == Op::JQ_BI_GROUP_FIELD;
                    if plain_str(n0).is_some() {
                        tape_bucket_field(tv, tid, first, end, kb, is_group, cancel, |n| {
                            let s = plain_str(n)?;
                            Some((s, hash_bytes(s, seed)))
                        })?
                    } else if int_key(n0).is_some() {
                        tape_bucket_field(tv, tid, first, end, kb, is_group, cancel, |n| {
                            let v = int_key(n)?;
                            Some((v, mix64(v as u64)))
                        })?
                    } else {
                        return None;
                    }
                }
                Op::JQ_BI_SORT_FIELD | Op::JQ_BI_MINMAX_FIELD => {
                    let cap = tv.container_len(nidx).unwrap_or(0) as usize;
                    let (k_lim, mm) = if id == Op::JQ_BI_SORT_FIELD {
                        let k = args.get(1).copied().and_then(VH::as_i64).unwrap_or(-1);
                        ((k >= 0).then_some(k as usize), None)
                    } else {
                        (
                            None,
                            Some(args.get(1).copied().and_then(VH::as_bool).unwrap_or(false)),
                        )
                    };
                    if int_key(n0).is_some() {
                        tape_sort_or_minmax(
                            tv, tid, first, end, kb, cap, k_lim, mm, cancel, int_key,
                        )?
                    } else if tv
                        .decode_scalar_inline(n0)
                        .is_some_and(|h| h.tag() == VT::Float)
                    {
                        tape_sort_or_minmax(
                            tv, tid, first, end, kb, cap, k_lim, mm, cancel, float_key,
                        )?
                    } else if mm.is_some() && plain_str(n0).is_some() {
                        tape_sort_or_minmax(
                            tv, tid, first, end, kb, cap, None, mm, cancel, plain_str,
                        )?
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    };

    Some(out.map(|res| match res {
        TapeOrderOut::Empty => {
            if id == Op::JQ_BI_MINMAX_FIELD {
                VH::NULL
            } else {
                store.alloc_array(Vec::new())
            }
        }
        TapeOrderOut::Single(h) => h,
        TapeOrderOut::Flat(v) => store.alloc_array(v),
        TapeOrderOut::Groups(gs) => {
            let arr = gs.into_iter().map(|g| store.alloc_array(g)).collect();
            store.alloc_array(arr)
        }
    }))
}

fn eval_order_op(
    id: u16,
    input: VH,
    args: &[VH],
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<VH, String> {
    if matches!(
        id,
        Op::JQ_BI_SORT_FIELD
            | Op::JQ_BI_GROUP_FIELD
            | Op::JQ_BI_UNIQUE_FIELD
            | Op::JQ_BI_MINMAX_FIELD
    ) && let Some(res) = try_eval_tape_field_order(id, input, args, store, cancel)
    {
        return res;
    }
    let verb = if matches!(id, Op::JQ_BI_GROUP_BY_IMPL | Op::JQ_BI_GROUP_FIELD) {
        "grouped"
    } else {
        "sorted"
    };
    let (elems, raw_keys) = if matches!(
        id,
        Op::JQ_BI_SORT_FIELD
            | Op::JQ_BI_GROUP_FIELD
            | Op::JQ_BI_UNIQUE_FIELD
            | Op::JQ_BI_MINMAX_FIELD
    ) {
        extract_field_elems_and_keys(input, args[0], verb, store)?
    } else {
        let elems = array_child_handles(input, store)?.ok_or_else(|| {
            err_val(
                input,
                store,
                &alloc::format!("cannot be {verb}, as it is not an array"),
            )
        })?;
        let keys = match args.first().copied() {
            Some(kh) => array_child_handles(kh, store)?.unwrap_or_default(),
            None => elems.clone(),
        };
        let n = elems.len().min(keys.len());
        (elems[..n].to_vec(), keys[..n].to_vec())
    };
    let uw = unwrap_scalar_keys(&raw_keys, store);
    let keys = uw.as_deref().unwrap_or(&raw_keys);
    match id {
        Op::JQ_BI_SORT | Op::JQ_BI_SORT_BY_IMPL | Op::JQ_BI_SORT_FIELD => {
            let k = if id == Op::JQ_BI_SORT_FIELD {
                args[1].as_i64().unwrap_or(-1)
            } else {
                -1
            };
            let ord = sort_indices_by_keys(keys, (k >= 0).then_some(k as usize), store, cancel)?;
            Ok(store.alloc_array(ord.into_iter().map(|i| elems[i as usize]).collect()))
        }
        Op::JQ_BI_GROUP_BY_IMPL | Op::JQ_BI_GROUP_FIELD => {
            group_or_unique_with_keys(&elems, keys, true, store, cancel)
        }
        Op::JQ_BI_UNIQUE | Op::JQ_BI_UNIQUE_BY_IMPL | Op::JQ_BI_UNIQUE_FIELD => {
            group_or_unique_with_keys(&elems, keys, false, store, cancel)
        }
        _ => {
            if elems.is_empty() {
                return Ok(VH::NULL);
            }
            let is_max = matches!(id, Op::JQ_BI_MAX | Op::JQ_BI_MAX_BY_IMPL)
                || (id == Op::JQ_BI_MINMAX_FIELD && args[1].as_bool().unwrap_or(false));
            let mut best = 0usize;
            for i in 1..elems.len() {
                let o = cmp_jq_checked(keys[i], keys[best], store, cancel)?;
                if (is_max && o != Ordering::Less) || (!is_max && o == Ordering::Less) {
                    best = i;
                }
            }
            Ok(elems[best])
        }
    }
}

#[inline]
fn single_key_handle(spec: VH, store: &VmStore<'_>) -> Option<VH> {
    match spec.tag() {
        VT::StrInline | VT::StrSpan => Some(spec),
        VT::ArenaArr => match arena_kind(spec, store) {
            Some(ASK::Array(v)) if v.len() == 1 => {
                let h = v[0];
                matches!(h.tag(), VT::StrInline | VT::StrSpan).then_some(h)
            }
            _ => None,
        },
        _ => None,
    }
}

fn parse_key_spec(spec: VH, store: &VmStore<'_>) -> Vec<Vec<u8>> {
    match spec.tag() {
        VT::StrInline | VT::StrSpan => vec![store.str_bytes(&spec).to_vec()],
        VT::ArenaArr => match arena_kind(spec, store) {
            Some(ASK::Array(v)) => v.iter().map(|h| store.str_bytes(h).to_vec()).collect(),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

fn eval_field_path_on_elem(
    mut cur: VH,
    path: &[Vec<u8>],
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    for kb in path {
        cur = unbox_primitive(cur, store);
        if matches!(cur.tag(), VT::Null | VT::Absent) {
            cur = VH::NULL;
        } else if type_name_of(cur, store) == "object" {
            cur = lookup_field_bytes(cur, kb, store).unwrap_or(VH::NULL);
        } else {
            let kh = store.alloc_owned_str(kb);
            return Err(alloc::format!(
                "Cannot index {} with string ({})",
                type_name_of(cur, store),
                format_json_short(kh, store)
            ));
        }
    }
    Ok(cur)
}

fn extract_field_elems_and_keys(
    input: VH,
    key_spec: VH,
    verb: &str,
    store: &mut VmStore<'_>,
) -> Result<(Vec<VH>, Vec<VH>), String> {
    let path = parse_key_spec(key_spec, store);
    let Some(elems) = array_child_handles(input, store)? else {
        if type_name_of(input, store) == "object" {
            let ip = promote_container(input, store)?;
            if let Some(ASK::Object(o)) = arena_kind(ip, store) {
                for v in o.entries.iter().map(|&(_, v)| v).collect::<Vec<_>>() {
                    let _ = eval_field_path_on_elem(v, &path, store)?;
                }
            }
            return Err(err_val(
                input,
                store,
                &alloc::format!("cannot be {verb}, as it is not an array"),
            ));
        }
        return Err(alloc::format!(
            "Cannot iterate over {}",
            err_val(input, store, "")
        ));
    };
    if path.is_empty() {
        return Ok((elems.clone(), elems));
    }
    let mut keys = Vec::with_capacity(elems.len());
    for &e in &elems {
        keys.push(eval_field_path_on_elem(e, &path, store)?);
    }
    Ok((elems, keys))
}

#[inline]
fn fold_num_step(st: &mut (u8, i64, f64), bop: JqBinOp, iv: Option<i64>, fv: f64) -> bool {
    if let Some(v) = iv {
        return match st.0 {
            0 if bop == JqBinOp::Add => {
                *st = (1, v, 0.0);
                true
            }
            1 => match bop {
                JqBinOp::Add => st.1.checked_add(v),
                JqBinOp::Sub => st.1.checked_sub(v),
                JqBinOp::Mul => st.1.checked_mul(v),
                _ => None,
            }
            .is_some_and(|n| {
                st.1 = n;
                true
            }),
            2 if v.unsigned_abs() <= (1u64 << 53) => fold_num_step(st, bop, None, v as f64),
            _ => false,
        };
    }
    let a = match st.0 {
        0 if bop == JqBinOp::Add => {
            *st = (2, 0, fv);
            return true;
        }
        2 => st.2,
        1 if st.1.unsigned_abs() <= (1u64 << 53) => st.1 as f64,
        _ => return false,
    };
    let r = match bop {
        JqBinOp::Add => a + fv,
        JqBinOp::Sub => a - fv,
        JqBinOp::Mul => a * fv,
        _ => return false,
    };
    *st = (2, 0, r);
    true
}

/// Zero-fork numeric fold powering `map(.field) | add` and `reduce .[] as $x (init; . <op> $x.<field>)`.
#[allow(clippy::too_many_arguments)]
fn eval_field_fold(
    input: VH,
    init: VH,
    key_spec: VH,
    bop: JqBinOp,
    flags: i64,
    is_map_add: bool,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let init = unbox_primitive(init, store);
    let init_st = if is_map_add {
        Some((0u8, 0i64, 0.0f64))
    } else {
        init.as_i64()
            .map(|i| (1, i, 0.0))
            .or_else(|| init.as_f64().map(|f| (2, 0, f)))
    };
    if let Some(mut st) = init_st
        && let Some(kh) = single_key_handle(key_spec, store)
    {
        let kb = store.str_bytes(&kh);
        let fold_obj = |st: &mut (u8, i64, f64), tv: TapeView<'_>, eidx: u32| -> bool {
            if tv.nodes.get(eidx as usize).and_then(|n| n.kind()) != Some(NK::Object) {
                return false;
            }
            let Some(vi) = tv.field_node(eidx, kb) else {
                return bop == JqBinOp::Add;
            };
            let Some(h) = tv.decode_scalar_inline(tv.nodes[vi as usize]) else {
                return false;
            };
            match h.tag() {
                VT::Null => bop == JqBinOp::Add,
                VT::Int => fold_num_step(st, bop, h.as_i64(), 0.0),
                VT::Float => fold_num_step(st, bop, None, h.as_f64().unwrap_or(0.0)),
                _ => false,
            }
        };
        let done = |st: (u8, i64, f64)| match st.0 {
            1 => VH::from_i64(st.1),
            2 => VH::from_f64(st.2),
            _ => VH::NULL,
        };
        if let Some((tid, nidx)) = input.as_tree_node()
            && let Some(tv) = store.tape_view(tid)
            && tv.nodes.get(nidx as usize).and_then(|n| n.kind()) == Some(NK::Array)
        {
            let nodes = tv.nodes;
            let end = (nidx as usize)
                .saturating_add(nodes[nidx as usize].n() as usize)
                .min(nodes.len());
            let (mut cur, mut ok) = (nidx as usize + 1, true);
            while cur < end && ok {
                ok = fold_obj(&mut st, tv, cur as u32);
                cur = tape_next_sibling(nodes, cur);
            }
            if ok {
                return Ok(done(st));
            }
        } else if input.tag() == VT::ArenaArr
            && let Some(ASK::Array(elems)) = arena_kind(input, store)
        {
            if elems.is_empty() {
                return Ok(if is_map_add { VH::NULL } else { init });
            }
            if let Some((tid, _)) = elems.first().and_then(|h| h.as_tree_node())
                && let Some(tv) = store.tape_view(tid)
                && elems.iter().all(|eh| {
                    eh.as_tree_node()
                        .is_some_and(|(et, ei)| et == tid && fold_obj(&mut st, tv, ei))
                })
            {
                return Ok(done(st));
            }
        }
    }
    let path = parse_key_spec(key_spec, store);
    let elems = if let Some(arr) = array_child_handles(input, store)? {
        arr
    } else if type_name_of(input, store) == "object" {
        let ip = promote_container(input, store)?;
        object_entries_shared(ip, store)
            .unwrap_or_default()
            .into_iter()
            .map(|(_, v)| v)
            .collect()
    } else if (flags & 0x100) != 0 {
        return Ok(init);
    } else {
        return Err(alloc::format!(
            "Cannot iterate over {}",
            err_val(input, store, "")
        ));
    };
    let mut acc = if is_map_add { VH::NULL } else { init };
    for e in elems {
        let rhs = eval_field_path_on_elem(e, &path, store)?;
        acc = if is_map_add {
            eval_jq_add(acc, rhs, store, limits)?
        } else {
            eval_jq_binop(bop, acc, rhs, store, limits)?
        };
    }
    Ok(acc)
}

fn eval_flatten(
    input: VH,
    depth_h: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let ip = promote_container(input, store)?;
    if ip.tag() != VT::ArenaArr {
        return Err(err_val(ip, store, "cannot be flattened"));
    }
    let d_f = handle_as_f64(depth_h, store).unwrap_or(-1.0);
    let max_d = if d_f < 0.0 || d_f.is_infinite() {
        usize::MAX
    } else {
        libm::trunc(d_f) as usize
    };
    let max_elems = limits
        .avail_elems(store.estimated_owned_bytes(), 16)
        .min(MAX_FLATTEN_ELEMS);
    let (mut out, mut work, mut steps) = (Vec::new(), vec![(ip, max_d, true)], 0usize);
    while let Some((h, rem, exp)) = work.pop() {
        limits.check_work(&mut steps, "flatten work budget exceeded")?;
        if exp {
            let es = array_elements(h, store).unwrap_or_default();
            if work.len().saturating_add(es.len()) > max_elems {
                return Err(String::from("flatten result exceeds memory limit"));
            }
            let sh = h.arena_slot().is_some_and(|s| store.arena.is_shared(s));
            for e in es.into_iter().rev() {
                if sh {
                    store.mark_shared(e);
                }
                if rem > 0 && type_name_of(e, store) == "array" {
                    work.push((promote_container(e, store)?, rem - 1, true));
                } else {
                    work.push((e, 0, false));
                }
            }
        } else {
            if out.len() >= max_elems {
                return Err(String::from("flatten result exceeds memory limit"));
            }
            out.push(h);
        }
    }
    Ok(store.alloc_array(out))
}

fn eval_bsearch(
    input: VH,
    target: VH,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<VH, String> {
    let elems = array_child_handles(input, store)?
        .ok_or_else(|| err_val(input, store, "cannot be searched from"))?;
    let (mut lo, mut hi) = (0usize, elems.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match cmp_jq_checked(elems[mid], target, store, cancel)? {
            Ordering::Equal if jq_equal_checked(elems[mid], target, store, cancel)? => {
                return Ok(VH::from_i64(mid as i64));
            }
            Ordering::Less => lo = mid + 1,
            Ordering::Equal | Ordering::Greater => hi = mid,
        }
    }
    Ok(VH::from_i64(-1 - (lo as i64)))
}

fn eval_tonumber(input: VH, store: &mut VmStore<'_>) -> Result<VH, String> {
    if type_name_of(input, store) == "number" {
        return Ok(input);
    }
    let bad = || err_val(input, store, "cannot be parsed as a number");
    let s = store.str_ref(&input).ok_or_else(bad)?;
    let b = s.as_bytes();
    if b.is_empty() || b[0].is_ascii_whitespace() || b[b.len() - 1].is_ascii_whitespace() {
        return Err(bad());
    }
    let (neg, rest) = match b[0] {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    if rest.eq_ignore_ascii_case("nan") {
        return Ok(VH::from_f64(f64::NAN));
    }
    if rest.eq_ignore_ascii_case("inf") || rest.eq_ignore_ascii_case("infinity") {
        return Ok(VH::from_f64(if neg { -f64::MAX } else { f64::MAX }));
    }
    if !b
        .iter()
        .all(|c| matches!(c, b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E'))
    {
        return Err(bad());
    }
    if !b.iter().any(|c| matches!(c, b'.' | b'e' | b'E')) {
        let ns = s.strip_prefix('+').unwrap_or(s);
        if let Ok(iv) = ns.parse::<i64>() {
            return Ok(VH::from_i64(iv));
        }
        if let Some(bi) = BigIntVal::parse_decimal_ascii(ns) {
            return Ok(store.alloc_bigint(bi));
        }
    }
    let f = s.parse::<f64>().map_err(|_| bad())?;
    Ok(VH::from_f64(if !f.is_infinite() {
        f
    } else if f.is_sign_negative() {
        -f64::MAX
    } else {
        f64::MAX
    }))
}

fn eval_explode(input: VH, store: &mut VmStore<'_>, limits: EvalLimits<'_>) -> Result<VH, String> {
    let s = store
        .str_ref(&input)
        .ok_or_else(|| err_val(input, store, "cannot be exploded"))?;
    let avail = limits.avail_elems(store.estimated_owned_bytes(), 16);
    let (mut out, mut work) = (Vec::with_capacity(s.len().min(avail).min(4096)), 0usize);
    for ch in s.chars() {
        limits.check_work(&mut work, "explode work budget exceeded")?;
        if out.len() >= avail {
            return Err(String::from("explode result exceeds memory limit"));
        }
        out.push(VH::from_i64(i64::from(ch as u32)));
    }
    Ok(store.alloc_array(out))
}

fn eval_strindices(
    a: &str,
    b: &str,
    owned_bytes: usize,
    limits: EvalLimits<'_>,
) -> Result<Vec<VH>, String> {
    if b.is_empty() || b.len() > a.len() {
        return Ok(Vec::new());
    }
    let (hb, nb) = (a.as_bytes(), b.as_bytes());
    let max_pi = limits.avail_elems(owned_bytes, core::mem::size_of::<usize>());
    if nb.len() > max_pi {
        return Err(String::from("indices result exceeds memory limit"));
    }
    let mut work = 0usize;
    let mut pi = vec![0usize; nb.len()];
    let mut k = 0usize;
    for i in 1..nb.len() {
        limits.check_work(&mut work, "indices work budget exceeded")?;
        while k > 0 && nb[i] != nb[k] {
            k = pi[k - 1];
        }
        if nb[i] == nb[k] {
            k += 1;
        }
        pi[i] = k;
    }
    let b_chars = nb.iter().filter(|&&c| (c & 0xC0) != 0x80).count();
    let max_out = limits.avail_elems(owned_bytes, 16);
    let mut out = Vec::new();
    let (mut j, mut chars_seen) = (0usize, 0usize);
    for &byte in hb {
        limits.check_work(&mut work, "indices work budget exceeded")?;
        if (byte & 0xC0) != 0x80 {
            chars_seen += 1;
        }
        while j > 0 && byte != nb[j] {
            j = pi[j - 1];
        }
        if byte == nb[j] {
            j += 1;
            if j == nb.len() {
                if out.len() >= max_out {
                    return Err(String::from("indices result exceeds memory limit"));
                }
                out.push(VH::from_i64((chars_seen - b_chars) as i64));
                j = pi[j - 1];
            }
        }
    }
    Ok(out)
}

pub(super) fn eval_split_handles(
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let avail = limits.avail_elems(store.estimated_owned_bytes(), 16);
    let (Some(s_ref), Some(sep_ref)) = (store.str_ref(&lhs), store.str_ref(&rhs)) else {
        return Err(String::from("split input and separator must be strings"));
    };
    let mut work = 0usize;
    if sep_ref.is_empty() {
        let mut out = Vec::with_capacity(s_ref.len().min(avail).min(4096));
        for (i, ch) in s_ref.char_indices() {
            limits.check_work(&mut work, "split work budget exceeded")?;
            if out.len() >= avail {
                return Err(String::from("split result exceeds memory limit"));
            }
            out.push(
                VH::try_str_inline(&s_ref.as_bytes()[i..i + ch.len_utf8()]).unwrap_or(VH::NULL),
            );
        }
        return Ok(store.alloc_array(out));
    }
    if s_ref.is_empty() {
        return Ok(store.alloc_array(Vec::new()));
    }
    let (s, sep) = (String::from(s_ref), String::from(sep_ref));
    let mut out = Vec::new();
    for part in s.split(&sep) {
        limits.check_work(&mut work, "split work budget exceeded")?;
        if out.len() >= avail
            || (limits.max_mem_bytes > 0
                && store
                    .estimated_owned_bytes()
                    .saturating_add(out.len().saturating_mul(16))
                    > limits.max_mem_bytes)
        {
            return Err(String::from("split result exceeds memory limit"));
        }
        out.push(store.alloc_owned_str(part.as_bytes()));
    }
    Ok(store.alloc_array(out))
}
