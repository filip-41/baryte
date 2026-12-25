//! Zero-VM-dispatch fast-path `check { for x in arr { assert/warn ... } }` evaluator over
//! borrowed [`crate::model::TreeTape`] arrays of objects.

use alloc::string::String;
use alloc::vec::Vec;

use crate::host::CancelToken;
use crate::ir::{JqBinOp, SqFastCheckSpec, SqFastMsgPart};
use crate::model::columnar::ScalarValue;
use crate::model::{NodeKind as NK, SPAN_OFFSET_MASK, node_flags};

use super::super::jq_exec::JqRuntimeHooks;
use super::super::store::{VmStore, fast_parse_i64, tape_next_sibling};
use super::super::value::{ValueHandle as VH, ValueTag as VT};
use super::{SqHostHook, types};

/// Evaluates `check { for x in arr { assert/warn ... } }` directly over a [`crate::model::TreeTape`]
/// array of objects without per-element VM dispatch. Returns `false` to fall back to full VM.
pub(super) fn eval_fast_check_tree_for(
    arr: VH,
    spec: &SqFastCheckSpec,
    st: &VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> bool {
    if !hooks
        .sq_host
        .as_deref()
        .is_some_and(SqHostHook::has_finding_sink)
        || hooks.cancel.is_some_and(CancelToken::is_cancelled)
    {
        return false;
    }
    if matches!(arr.tag(), VT::Null | VT::Absent) {
        return true;
    }
    let Some((tid, nidx)) = arr.as_tree_node() else {
        return false;
    };
    let Some(tv) = st.tape_view(tid) else {
        return false;
    };
    let (nodes, src) = (tv.nodes, tv.src);
    let Some(&arr_node) = nodes.get(nidx as usize) else {
        return false;
    };
    let (spec_fields, spec_rules) = spec;
    if arr_node.kind() != Some(NK::Array) || spec_fields.is_empty() || spec_fields.len() > 16 {
        return false;
    }
    let arr_end = (nidx as usize)
        .saturating_add(arr_node.n() as usize)
        .min(nodes.len());
    if nidx as usize + 1 >= arr_end {
        return true;
    }
    let mut fields: [&[u8]; 16] = [&[]; 16];
    for (slot, f) in fields.iter_mut().zip(spec_fields) {
        *slot = f.as_bytes();
    }
    let active_fields = &fields[..spec_fields.len()];
    let step_budget = hooks
        .sq_host
        .as_deref()
        .map_or(super::super::DEFAULT_MAX_STEPS, SqHostHook::max_steps);
    let (mut items_seen, mut key_buf, mut val_buf) = (0u64, Vec::new(), Vec::new());
    let mut pending = Vec::new();
    let is_fast_int = |n: crate::model::Node| {
        n.kind() == Some(NK::Number)
            && (n.flags() & node_flags::INT_FAST) != 0
            && (n.flags() & node_flags::HAS_FRAC_OR_EXP) == 0
    };
    let fast_raw = |n: crate::model::Node| -> Option<&[u8]> {
        if (n.flags() & (node_flags::NEEDS_DECODE | node_flags::IN_ARENA)) == 0 {
            let (len, off) = (n.n() as usize, (n.lo() & SPAN_OFFSET_MASK) as usize);
            src.get(off..off + len)
        } else {
            None
        }
    };

    let mut cur = nidx as usize + 1;
    while cur < arr_end {
        items_seen += 1;
        if ((items_seen & 255) == 0 && hooks.cancel.is_some_and(CancelToken::is_cancelled))
            || items_seen > step_budget
        {
            return false;
        }
        let elem = nodes[cur];
        if elem.kind() != Some(NK::Object) {
            return false;
        }
        let obj_end = cur.saturating_add(elem.n() as usize).min(nodes.len());
        let (mut found, mut p) = ([0u32; 16], cur + 1);
        while p + 1 < obj_end {
            let kn = nodes[p];
            let kb = fast_raw(kn).unwrap_or_else(|| tv.key_bytes(kn, &mut key_buf));
            for (fi, &fname) in active_fields.iter().enumerate() {
                if kb == fname {
                    found[fi] = (p + 1) as u32;
                }
            }
            p = tape_next_sibling(nodes, p + 1);
        }

        for &(is_warn, cond_field, op, ref rhs_val, on_field, ref msg_parts) in spec_rules {
            let vi = found.get(cond_field as usize).copied().unwrap_or(0);
            if vi == 0 {
                return false;
            }
            let vn = nodes[vi as usize];
            let pass = match rhs_val {
                ScalarValue::Int64(rhs) if is_fast_int(vn) => {
                    let Some(lhs) = tv.raw_bytes(vn).and_then(fast_parse_i64) else {
                        return false;
                    };
                    match op {
                        JqBinOp::Lt => lhs < *rhs,
                        JqBinOp::Le => lhs <= *rhs,
                        JqBinOp::Gt => lhs > *rhs,
                        JqBinOp::Ge => lhs >= *rhs,
                        JqBinOp::Eq => lhs == *rhs,
                        JqBinOp::Ne => lhs != *rhs,
                        _ => return false,
                    }
                }
                ScalarValue::Utf8(rhs) if vn.kind() == Some(NK::String) => {
                    let rb = rhs.as_bytes();
                    let eq = fast_raw(vn).unwrap_or_else(|| tv.key_bytes(vn, &mut val_buf)) == rb;
                    if op == JqBinOp::Eq { eq } else { !eq }
                }
                ScalarValue::Bool(rhs) => {
                    let lhs = match vn.kind() {
                        Some(NK::True) => true,
                        Some(NK::False) => false,
                        _ => return false,
                    };
                    (lhs == *rhs) == (op == JqBinOp::Eq)
                }
                _ => return false,
            };
            if !pass {
                let loc_nidx = match on_field {
                    None => cur as u32,
                    Some(fi) if found.get(fi as usize).copied().unwrap_or(0) != 0 => {
                        found[fi as usize]
                    }
                    _ => return false,
                };
                let mut msg = String::with_capacity(32);
                for part in msg_parts {
                    match part {
                        SqFastMsgPart::Lit(s) => msg.push_str(s),
                        SqFastMsgPart::Field(fi) => {
                            let mvi = found.get(*fi as usize).copied().unwrap_or(0);
                            if mvi == 0 {
                                return false;
                            }
                            let mvn = nodes[mvi as usize];
                            let piece = match mvn.kind() {
                                Some(NK::Number) if is_fast_int(mvn) => tv
                                    .raw_bytes(mvn)
                                    .filter(|&b| b != b"-0")
                                    .and_then(|b| core::str::from_utf8(b).ok()),
                                Some(NK::String)
                                    if (mvn.flags() & node_flags::NEEDS_DECODE) == 0 =>
                                {
                                    tv.raw_bytes(mvn).and_then(|b| core::str::from_utf8(b).ok())
                                }
                                Some(NK::True) => Some("true"),
                                Some(NK::False) => Some("false"),
                                Some(NK::Null) => Some("null"),
                                _ => None,
                            };
                            let Some(s) = piece else { return false };
                            msg.push_str(s);
                        }
                    }
                }
                let Some(loc) =
                    types::tree_node_loc_parts(VH::from_tree_node(tid, loc_nidx), st, hooks)
                else {
                    return false;
                };
                pending.push((is_warn, msg, loc));
            }
        }
        cur = obj_end;
    }

    if let Some(host) = hooks.sq_host.as_deref_mut() {
        for (is_warn, msg, (o, l, ln, cl)) in pending {
            let _ =
                host.record_finding(is_warn, &msg, Some((o, l, Some(ln), Some(cl))), None, None);
        }
    }
    true
}
