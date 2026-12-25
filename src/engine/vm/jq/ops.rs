//! Dialect-aware binary, unary, comparison, and exact-equality value operations.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::{vec, vec::Vec};
use core::cmp::Ordering;

use crate::engine::eval_ops::decimal_to_f64;
use crate::host::CancelToken;
use crate::ir::{DialectConfig, ErrorMode, JqBinOp as B, LogicMode, NumMode};
use crate::model::NodeKind as NK;
use crate::model::columnar::{VariantRef, decode_variant_framed};

use super::super::exec::{
    cmp_values_jq, cmp_values_jq_with_work, cmp_values_strict, try_add_numbers, unbox_primitive,
};
use super::super::jq_math::handle_as_f64;
use super::super::store::{MAX_JSON_DEPTH, VmStore};
use super::super::value::{ArenaSlotKind as ASK, BigIntVal, ValueHandle as VH, ValueTag as VT};
use super::builtins::eval_split_handles;
use super::{
    EvalLimits, MAX_BUILTIN_WORK, arena_kind, array_elements, array_elements_shared, err_bin,
    err_val, object_entries_shared, promote_container,
};

#[inline]
pub(crate) fn cmp_jq_checked(
    a: VH,
    b: VH,
    store: &VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<Ordering, String> {
    cmp_values_jq(a, b, store, MAX_JSON_DEPTH, false, MAX_BUILTIN_WORK, cancel)
        .map(|o| o.unwrap_or(Ordering::Equal))
        .map_err(String::from)
}

#[inline]
pub(super) fn jq_equal_checked(
    a: VH,
    b: VH,
    store: &VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<bool, String> {
    cmp_values_jq(a, b, store, MAX_JSON_DEPTH, true, MAX_BUILTIN_WORK, cancel)
        .map(|o| o == Some(Ordering::Equal))
        .map_err(String::from)
}

#[inline]
pub(crate) fn jq_equal_with_work(
    a: VH,
    b: VH,
    store: &VmStore<'_>,
    work: &mut usize,
    limits: EvalLimits<'_>,
) -> Result<bool, String> {
    let mut total = limits.work_used.map_or(*work, core::cell::Cell::get);
    let res = cmp_values_jq_with_work(
        a,
        b,
        store,
        MAX_JSON_DEPTH,
        true,
        &mut total,
        limits.max_work,
        limits.cancel,
    );
    if let Some(cell) = limits.work_used {
        cell.set(total);
    }
    *work = total;
    res.map(|o| o == Some(Ordering::Equal))
        .map_err(String::from)
}

/// Exact jq `==` equality (`NaN != NaN`, `-0.0 == 0`, `bytes != string`).
pub fn jq_equal(a: VH, b: VH, store: &VmStore<'_>) -> bool {
    jq_equal_checked(a, b, store, None).unwrap_or(false)
}

#[inline]
fn ord_matches(op: B, ord: Ordering) -> bool {
    match op {
        B::Lt => ord == Ordering::Less,
        B::Le => ord != Ordering::Greater,
        B::Gt => ord == Ordering::Greater,
        _ => ord != Ordering::Less,
    }
}

fn to_exact_bigint(h: VH, store: &VmStore<'_>) -> Option<BigIntVal> {
    match h.tag() {
        VT::Int => Some(BigIntVal::from_i128(i128::from(h.as_i64()?))),
        VT::UInt => Some(BigIntVal::from_i128(i128::from(h.as_u64()?))),
        VT::ArenaBigInt => match arena_kind(h, store)? {
            ASK::BigInt(bi) => Some(bi.clone()),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
fn bi_handle(bi: BigIntVal, store: &mut VmStore<'_>) -> VH {
    bi.to_i64()
        .map_or_else(|| store.alloc_bigint(bi), VH::from_i64)
}

fn try_concat_str_or_bytes(
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    str_lim: usize,
) -> Result<Option<VH>, String> {
    let (lt, rt) = (lhs.tag(), rhs.tag());
    if matches!(lt, VT::StrInline | VT::StrSpan) && matches!(rt, VT::StrInline | VT::StrSpan) {
        if store
            .str_bytes(&lhs)
            .len()
            .saturating_add(store.str_bytes(&rhs).len())
            > str_lim
        {
            return Err(String::from("string concatenation exceeds memory limit"));
        }
        return Ok(Some(store.concat_str_handles(lhs, rhs)));
    }
    if matches!(lt, VT::BytesInline | VT::BytesSpan)
        && matches!(rt, VT::BytesInline | VT::BytesSpan)
    {
        let (a, b) = (store.str_bytes(&lhs), store.str_bytes(&rhs));
        if a.len().saturating_add(b.len()) > str_lim {
            return Err(String::from("bytes concatenation exceeds memory limit"));
        }
        let mut out = Vec::with_capacity(a.len() + b.len());
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        return Ok(Some(store.alloc_owned_bytes(&out)));
    }
    Ok(None)
}

/// Evaluates binary operators with full [`DialectConfig`] semantics (`Jq2vl`, `Sq`, `Sql3vl`).
pub(crate) fn eval_binop_dialect(
    op: B,
    lhs: VH,
    rhs: VH,
    dcfg: DialectConfig,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    if dcfg.logic == LogicMode::Jq2vl {
        return eval_jq_binop(op, lhs, rhs, store, limits);
    }
    let cancel = limits.cancel;
    let raw_lhs = lhs;
    let raw_rhs = rhs;
    let (lhs, rhs) = (unbox_primitive(lhs, store), unbox_primitive(rhs, store));
    let (lt, rt, sq) = (
        lhs.tag(),
        rhs.tag(),
        dcfg.err_mode == ErrorMode::ErrorOnAbsent,
    );
    let (any_abs, any_null) = (
        lt == VT::Absent || rt == VT::Absent,
        lt == VT::Null || rt == VT::Null,
    );
    match op {
        B::Is => {
            if any_abs {
                return Err(String::from("absent operand in 'is' identity check"));
            }
            let same_origin = match (raw_lhs.as_tree_node(), raw_rhs.as_tree_node()) {
                (Some((d1, n1)), Some((d2, n2))) => d1 == d2 && n1 == n2,
                _ => false,
            };
            Ok(VH::from_bool(same_origin))
        }
        B::Same => {
            if any_abs {
                return Err(String::from("absent operand in 'same' comparison"));
            }
            Ok(VH::from_bool(eval_sq_same(
                raw_lhs, raw_rhs, store, limits,
            )?))
        }
        B::In => {
            if lt == VT::Absent || matches!(rt, VT::Null | VT::Absent) {
                return Ok(VH::from_bool(false));
            }
            if let Some(hs) = store.str_ref(&rhs) {
                if let Some(ndl) = store.str_ref(&lhs) {
                    return Ok(VH::from_bool(hs.contains(ndl)));
                }
                return Ok(VH::from_bool(false));
            }
            let rp = promote_container(rhs, store)?;
            if let Some(elems) = array_elements(rp, store) {
                for el in elems {
                    if jq_equal_checked(lhs, el, store, cancel)? {
                        return Ok(VH::from_bool(true));
                    }
                }
                return Ok(VH::from_bool(false));
            }
            if rp.tag() == VT::ArenaObj {
                if let Some(ks) = store.str_ref(&lhs) {
                    let kb = ks.as_bytes().to_vec();
                    let found = store
                        .get_object_field(rp.arena_slot().unwrap(), &kb)
                        .is_some();
                    return Ok(VH::from_bool(found));
                }
                return Ok(VH::from_bool(false));
            }
            Err(err_bin(
                lhs,
                rhs,
                store,
                "cannot check membership with 'in'",
            ))
        }
        B::Eq | B::Ne => {
            if !sq && (any_abs || any_null) {
                return Ok(VH::NULL);
            }
            let eq = if any_abs {
                lt == VT::Absent && rt == VT::Absent
            } else if any_null {
                lt == VT::Null && rt == VT::Null
            } else {
                jq_equal_checked(lhs, rhs, store, cancel)?
            };
            Ok(VH::from_bool((op == B::Eq) == eq))
        }
        B::Lt | B::Le | B::Gt | B::Ge => {
            if any_abs {
                return if sq {
                    Err(String::from("absent operand in ordering comparison"))
                } else {
                    Ok(VH::NULL)
                };
            }
            if any_null {
                return Ok(if dcfg.logic == LogicMode::Sql3vl {
                    VH::NULL
                } else {
                    VH::from_bool(false)
                });
            }
            let ord = cmp_values_strict(lhs, rhs, store).map_err(String::from)?;
            Ok(VH::from_bool(ord.is_some_and(|o| ord_matches(op, o))))
        }
        _ => {
            if any_abs {
                return if sq {
                    Err(String::from("absent operand in arithmetic"))
                } else {
                    Ok(VH::NULL)
                };
            }
            if any_null {
                return Ok(VH::NULL);
            }
            if op == B::Add {
                if let Some(n) = try_add_numbers(lhs, rhs, store, false)
                    .map_err(|_| String::from("integer arithmetic overflow"))?
                {
                    return Ok(n);
                }
                if sq {
                    if let Some(h) = try_concat_str_or_bytes(lhs, rhs, store, limits.str_limit())? {
                        return Ok(h);
                    }
                    if super::type_name_of(lhs, store) == "array"
                        && super::type_name_of(rhs, store) == "array"
                    {
                        let (lp, rp) = (
                            promote_container(lhs, store)?,
                            promote_container(rhs, store)?,
                        );
                        let mut elems = array_elements_shared(lp, store).unwrap_or_default();
                        elems.extend(array_elements_shared(rp, store).unwrap_or_default());
                        return Ok(store.alloc_array(elems));
                    }
                }
                return Err(String::from("incompatible operands for strict Add"));
            }
            let div0 = || {
                if dcfg.num_mode == NumMode::SqSafeDiv {
                    Ok(VH::NULL)
                } else {
                    Err(String::from("division by zero"))
                }
            };
            if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
                return match op {
                    B::Sub => a
                        .checked_sub(b)
                        .map(VH::from_i64)
                        .ok_or_else(|| String::from("integer arithmetic overflow")),
                    B::Mul => a
                        .checked_mul(b)
                        .map(VH::from_i64)
                        .ok_or_else(|| String::from("integer arithmetic overflow")),
                    B::Mod | B::Div if b == 0 => div0(),
                    B::Mod => Ok(VH::from_i64(i64_rem_safe(a, b))),
                    B::Div => Ok(VH::from_f64(a as f64 / b as f64)),
                    _ => unreachable!(),
                };
            }
            if op == B::Sub
                && (matches!(lt, VT::Decimal64 | VT::ArenaDecimal128)
                    || matches!(rt, VT::Decimal64 | VT::ArenaDecimal128))
                && lt != VT::Float
                && rt != VT::Float
                && let Some(res) = super::super::exec::try_sub_numbers(lhs, rhs, store, false)
                    .map_err(|_| String::from("decimal arithmetic overflow"))?
            {
                return Ok(res);
            }
            let (Some(fa), Some(fb)) = (handle_as_f64(lhs, store), handle_as_f64(rhs, store))
            else {
                return Err(String::from("incompatible operands for strict arithmetic"));
            };
            match op {
                B::Sub => Ok(VH::from_f64(fa - fb)),
                B::Mul => Ok(VH::from_f64(fa * fb)),
                B::Div | B::Mod if fb == 0.0 => div0(),
                B::Div => Ok(VH::from_f64(fa / fb)),
                B::Mod => Ok(VH::from_f64(fa % fb)),
                _ => unreachable!(),
            }
        }
    }
}

/// Evaluates unary negation with full [`DialectConfig`] semantics.
pub(crate) fn eval_neg_dialect(
    v: VH,
    dcfg: DialectConfig,
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    let v = unbox_primitive(v, store);
    let jq = dcfg.logic == LogicMode::Jq2vl;
    match v.tag() {
        VT::Absent if !jq => {
            if dcfg.err_mode == ErrorMode::ErrorOnAbsent {
                Err(String::from("absent operand in negation"))
            } else {
                Ok(VH::NULL)
            }
        }
        VT::Null if !jq => Ok(VH::NULL),
        VT::Int => {
            let n = v.as_i64().unwrap();
            match n.checked_neg() {
                Some(x) => Ok(VH::from_i64(x)),
                None if jq => Ok(store.alloc_bigint(BigIntVal::from_i128(-i128::from(n)))),
                None => Err(String::from("integer arithmetic overflow")),
            }
        }
        VT::UInt if jq => Ok(bi_handle(
            BigIntVal::from_i128(-i128::from(v.as_u64().unwrap())),
            store,
        )),
        VT::Float => Ok(VH::from_f64(-v.as_f64().unwrap())),
        VT::Decimal64 => {
            let (val, p, s) = v.as_decimal64().unwrap();
            Ok(val.checked_neg().map_or_else(
                || store.alloc_decimal128(-i128::from(val), p.max(19), s),
                |x| VH::from_decimal64(x, p, s),
            ))
        }
        VT::ArenaDecimal128 => match arena_kind(v, store) {
            Some(&ASK::Decimal128 {
                value,
                precision,
                scale,
            }) => value
                .checked_neg()
                .map(|x| store.alloc_decimal128(x, precision, scale))
                .ok_or_else(|| String::from("decimal arithmetic overflow")),
            _ => Err(err_val(v, store, "cannot be negated")),
        },
        VT::ArenaBigInt if jq => Ok(bi_handle(
            to_exact_bigint(v, store).unwrap().negate(),
            store,
        )),
        _ => Err(err_val(v, store, "cannot be negated")),
    }
}

/// Evaluates all jq binary operators (`+ - * / % == != < <= > >=`).
pub(crate) fn eval_jq_binop(
    op: B,
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let (lhs, rhs) = (unbox_primitive(lhs, store), unbox_primitive(rhs, store));
    match op {
        B::Eq | B::Ne => Ok(VH::from_bool(
            (op == B::Eq) == jq_equal_checked(lhs, rhs, store, limits.cancel)?,
        )),
        B::Lt | B::Le | B::Gt | B::Ge => Ok(VH::from_bool(ord_matches(
            op,
            cmp_jq_checked(lhs, rhs, store, limits.cancel)?,
        ))),
        B::Add => eval_jq_add(lhs, rhs, store, limits),
        B::Sub => eval_jq_sub(lhs, rhs, store, limits),
        B::Mul => eval_jq_mul(lhs, rhs, store, limits),
        B::Div => eval_jq_div(lhs, rhs, store, limits),
        B::Mod => eval_jq_mod(lhs, rhs, store),
        B::Same | B::Is | B::In => Err(String::from("operator not supported in jq dialect")),
    }
}

fn eval_sq_same(
    a: VH,
    b: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<bool, String> {
    let get_ov = |h: VH, store: &VmStore<'_>| {
        if h.tag() == VT::Annotated
            && let Some(ASK::Annotated(ov)) = arena_kind(h, store)
        {
            return (ov.inner, ov.facts.clone(), ov.attrs.clone());
        }
        (h, Vec::new(), Vec::new())
    };
    let mut stack = vec![(a, b, 0usize)];
    let mut work = 0usize;
    while let Some((ca, cb, depth)) = stack.pop() {
        limits.check_work(&mut work, "same comparison work budget exceeded")?;
        if ca == cb && !ca.as_f64().is_some_and(f64::is_nan) {
            continue;
        }
        if depth > MAX_JSON_DEPTH {
            return Err(String::from("same comparison exceeds the depth limit"));
        }
        let ((ai, af, aa), (bi, bf, ba)) = (get_ov(ca, store), get_ov(cb, store));
        if af.len() != bf.len() || aa.len() != ba.len() {
            return Ok(false);
        }
        for ((k1, v1), (k2, v2)) in af.iter().zip(&bf).chain(aa.iter().zip(&ba)) {
            if k1 != k2 || !jq_equal_with_work(*v1, *v2, store, &mut work, limits)? {
                return Ok(false);
            }
        }
        if ai.tag() == VT::TreeNode || bi.tag() == VT::TreeNode {
            for &fname in super::super::sq::KNOWN_SQ_FACTS {
                let fa = super::facts::eval_fact_step(ai, fname, false, true, store)?;
                let fb = super::facts::eval_fact_step(bi, fname, false, true, store)?;
                if (fa.tag() == VT::Absent) != (fb.tag() == VT::Absent)
                    || (fa.tag() != VT::Absent
                        && !jq_equal_with_work(fa, fb, store, &mut work, limits)?)
                {
                    return Ok(false);
                }
            }
        }
        let (au, bu) = (unbox_primitive(ai, store), unbox_primitive(bi, store));
        if au == bu && !au.as_f64().is_some_and(f64::is_nan) {
            continue;
        }
        if matches!(
            (au.tag(), bu.tag()),
            (VT::Int, VT::Float) | (VT::Float, VT::Int)
        ) {
            return Ok(false);
        }
        let (ta, tb) = (
            super::type_name_of(au, store),
            super::type_name_of(bu, store),
        );
        if ta != tb {
            return Ok(false);
        }
        match ta {
            "object" => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(String::from("same comparison exceeds the depth limit"));
                }
                let (ap, bp) = (promote_container(au, store)?, promote_container(bu, store)?);
                let (ae, be) = (
                    object_entries_shared(ap, store).unwrap_or_default(),
                    object_entries_shared(bp, store).unwrap_or_default(),
                );
                if ae.len() != be.len() {
                    return Ok(false);
                }
                for ((k1, v1), (k2, v2)) in ae.iter().zip(&be).rev() {
                    limits.check_work(&mut work, "same comparison work budget exceeded")?;
                    if store.str_bytes(k1) != store.str_bytes(k2) {
                        return Ok(false);
                    }
                    stack.push((*v1, *v2, depth + 1));
                }
            }
            "array" => {
                if depth >= MAX_JSON_DEPTH {
                    return Err(String::from("same comparison exceeds the depth limit"));
                }
                let (ap, bp) = (promote_container(au, store)?, promote_container(bu, store)?);
                let (ae, be) = (
                    array_elements_shared(ap, store).unwrap_or_default(),
                    array_elements_shared(bp, store).unwrap_or_default(),
                );
                if ae.len() != be.len() {
                    return Ok(false);
                }
                for (v1, v2) in ae.iter().zip(&be).rev() {
                    limits.check_work(&mut work, "same comparison work budget exceeded")?;
                    stack.push((*v1, *v2, depth + 1));
                }
            }
            _ => {
                if !jq_equal_with_work(au, bu, store, &mut work, limits)? {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

#[inline]
fn i64_rem_safe(a: i64, b: i64) -> i64 {
    if a == i64::MIN && b == -1 { 0 } else { a % b }
}

pub(super) fn eval_jq_add(
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    if matches!(lhs.tag(), VT::Null | VT::Absent) {
        return Ok(if rhs.tag() == VT::Absent {
            VH::NULL
        } else {
            rhs
        });
    }
    if matches!(rhs.tag(), VT::Null | VT::Absent) {
        return Ok(lhs);
    }
    if let Some(num) = try_add_numbers(lhs, rhs, store, true)
        .map_err(|_| String::from("BigInt exceeds maximum precision limit"))?
    {
        return Ok(num);
    }
    if let Some(h) = try_concat_str_or_bytes(lhs, rhs, store, limits.str_limit())? {
        return Ok(h);
    }
    let (lp, rp) = (
        promote_container(lhs, store)?,
        promote_container(rhs, store)?,
    );
    if lp.tag() == VT::ArenaArr && rp.tag() == VT::ArenaArr {
        let b = array_elements_shared(rp, store).unwrap_or_default();
        if let Some(lslot) = lp.arena_slot() {
            return Ok(store.array_extend(lslot, &b));
        }
    }
    if lp.tag() == VT::ArenaObj && rp.tag() == VT::ArenaObj {
        let r_entries = object_entries_shared(rp, store).unwrap_or_default();
        let mut obj_h = lp;
        for (k, v) in r_entries {
            obj_h = store.set_object_field(obj_h.arena_slot().unwrap(), k, v);
        }
        return Ok(obj_h);
    }
    Err(err_bin(lhs, rhs, store, "cannot be added"))
}

fn try_num_sub_or_mul(
    is_mul: bool,
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
) -> Result<Option<VH>, String> {
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        let r = if is_mul {
            a.checked_mul(b)
        } else {
            a.checked_sub(b)
        };
        let ov = || {
            if is_mul {
                i128::from(a) * i128::from(b)
            } else {
                i128::from(a) - i128::from(b)
            }
        };
        return Ok(Some(r.map_or_else(
            || store.alloc_bigint(BigIntVal::from_i128(ov())),
            VH::from_i64,
        )));
    }
    if let (Some(ba), Some(bb)) = (to_exact_bigint(lhs, store), to_exact_bigint(rhs, store)) {
        let res = if is_mul {
            ba.try_mul_exact(&bb)
        } else {
            ba.try_sub_exact(&bb)
        }
        .map_err(String::from)?;
        return Ok(Some(bi_handle(res, store)));
    }
    if let (Some(fa), Some(fb)) = (handle_as_f64(lhs, store), handle_as_f64(rhs, store)) {
        return Ok(Some(VH::from_f64(if is_mul { fa * fb } else { fa - fb })));
    }
    Ok(None)
}

fn shallow_jq_hash(h: VH, store: &VmStore<'_>) -> u64 {
    use crate::model::columnar::hash::{hash_bytes, mix64};
    let hash_num =
        |f: f64| mix64((if f == 0.0 { 0.0f64 } else { f }).to_bits() ^ 0x3333_3333_3333_3333);
    match h.tag() {
        VT::Null | VT::Absent => 0,
        VT::Bool => 1 + u64::from(h.as_bool().unwrap_or(false)),
        VT::Int | VT::UInt | VT::Float | VT::Decimal64 | VT::ArenaDecimal128 | VT::ArenaBigInt => {
            hash_num(handle_as_f64(h, store).unwrap_or(0.0))
        }
        VT::StrInline | VT::StrSpan => hash_bytes(store.str_bytes(&h), 0x4444_4444),
        VT::BytesInline | VT::BytesSpan => hash_bytes(store.str_bytes(&h), 0x5555_5555),
        VT::ArenaArr => match arena_kind(h, store) {
            Some(ASK::Array(v)) => mix64(v.len() as u64 ^ 0x7777_7777),
            _ => 0x7777_7777,
        },
        VT::ArenaObj => match arena_kind(h, store) {
            Some(ASK::Object(o)) => mix64(o.entries.len() as u64 ^ 0x8888_8888),
            _ => 0x8888_8888,
        },
        VT::TreeNode => {
            let Some((tid, nidx)) = h.as_tree_node() else {
                return 0;
            };
            let Some(tv) = store.tape_view(tid) else {
                return 0;
            };
            let Some(&node) = tv.nodes.get(nidx as usize) else {
                return 0;
            };
            match node.kind() {
                Some(NK::Null) | None => 0,
                Some(NK::False) => 1,
                Some(NK::True) => 2,
                Some(NK::Int | NK::Uint | NK::Float | NK::Number | NK::Decimal64) => {
                    if let Some(sh) = tv.decode_scalar_inline(node) {
                        hash_num(handle_as_f64(sh, store).unwrap_or(0.0))
                    } else {
                        let f = core::str::from_utf8(tv.raw_bytes(node).unwrap_or(b"0"))
                            .ok()
                            .and_then(|s| s.parse::<f64>().ok())
                            .unwrap_or(0.0);
                        hash_num(f)
                    }
                }
                Some(NK::Bytes) => hash_bytes(tv.raw_bytes(node).unwrap_or(&[]), 0x5555_5555),
                Some(NK::Array) => mix64(tv.container_len(nidx).unwrap_or(0) as u64 ^ 0x7777_7777),
                Some(NK::Object) => {
                    mix64(tv.container_len_jq(nidx as usize).unwrap_or(0) as u64 ^ 0x8888_8888)
                }
                Some(NK::Date32 | NK::Timestamp64) => 0x9999_9999,
                _ => {
                    let mut tmp = Vec::new();
                    hash_bytes(tv.key_bytes(node, &mut tmp), 0x4444_4444)
                }
            }
        }
        VT::VariantRef => {
            let Some(vref) = decode_variant_framed(store.str_bytes(&h))
                .and_then(|(m, v)| VariantRef::decode(m, v))
            else {
                return 0;
            };
            if let Some(sh) = VmStore::decode_inline_variant_prim(vref) {
                return shallow_jq_hash(sh, store);
            }
            match vref {
                VariantRef::Decimal16 { value, scale } => hash_num(decimal_to_f64(value, scale)),
                VariantRef::Str(s) => hash_bytes(s, 0x4444_4444),
                VariantRef::Binary(b) => hash_bytes(b, 0x5555_5555),
                VariantRef::Array(a) => mix64(a.len() as u64 ^ 0x7777_7777),
                VariantRef::Object(o) => mix64(o.len() as u64 ^ 0x8888_8888),
                _ => 0x9999_9999,
            }
        }
        _ => 0x9999_9999,
    }
}

fn eval_jq_sub(
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    if let Some(num) = try_num_sub_or_mul(false, lhs, rhs, store)? {
        return Ok(num);
    }
    let (lp, rp) = (
        promote_container(lhs, store)?,
        promote_container(rhs, store)?,
    );
    if lp.tag() != VT::ArenaArr || rp.tag() != VT::ArenaArr {
        return Err(err_bin(lhs, rhs, store, "cannot be subtracted"));
    }
    let (a, b) = (
        array_elements_shared(lp, store).unwrap_or_default(),
        array_elements(rp, store).unwrap_or_default(),
    );
    let use_hash = a.len().saturating_mul(b.len()) > 4096;
    let mut buckets: BTreeMap<u64, Vec<VH>> = BTreeMap::new();
    if use_hash {
        b.iter().for_each(|&y| {
            buckets
                .entry(shallow_jq_hash(y, store))
                .or_default()
                .push(y)
        });
    }
    let (mut out, mut work) = (Vec::with_capacity(a.len()), 0usize);
    'outer: for x in a {
        let cands = if use_hash {
            buckets
                .get(&shallow_jq_hash(x, store))
                .map_or(&[][..], Vec::as_slice)
        } else {
            &b
        };
        for &y in cands {
            limits.check_work(&mut work, "array subtraction work budget exceeded")?;
            if jq_equal_with_work(x, y, store, &mut work, limits)? {
                continue 'outer;
            }
        }
        out.push(x);
    }
    Ok(store.alloc_array(out))
}

fn eval_jq_mul(
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    if let Some(num) = try_num_sub_or_mul(true, lhs, rhs, store)? {
        return Ok(num);
    }
    let str_rep = if matches!(lhs.tag(), VT::StrInline | VT::StrSpan) {
        handle_as_f64(rhs, store).map(|n| (lhs, n))
    } else if matches!(rhs.tag(), VT::StrInline | VT::StrSpan) {
        handle_as_f64(lhs, store).map(|n| (rhs, n))
    } else {
        None
    };
    if let Some((sh, n)) = str_rep {
        if n.is_nan() || n < 0.0 {
            return Ok(VH::NULL);
        }
        let bytes = store.str_bytes(&sh);
        if bytes.is_empty() || n < 1.0 {
            return Ok(store.alloc_owned_str(b""));
        }
        let str_lim = limits.str_limit();
        let count = (n.is_finite() && n <= str_lim as f64)
            .then_some(libm::trunc(n) as usize)
            .filter(|&c| bytes.len().checked_mul(c).is_some_and(|t| t <= str_lim))
            .ok_or_else(|| String::from("Repeat string result too long"))?;
        let out = bytes.repeat(count);
        return Ok(store.alloc_owned_str(&out));
    }
    let (lp, rp) = (
        promote_container(lhs, store)?,
        promote_container(rhs, store)?,
    );
    if lp.tag() == VT::ArenaObj && rp.tag() == VT::ArenaObj {
        return deep_merge_objects_iter(lp, rp, store, limits);
    }
    Err(err_bin(lhs, rhs, store, "cannot be multiplied"))
}

fn deep_merge_objects_iter(
    root_l: VH,
    root_r: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let pend_of = |rhs: VH, st: &mut VmStore<'_>| {
        object_entries_shared(rhs, st)
            .unwrap_or_default()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
    };
    let (mut stack, mut work) = (vec![(root_l, pend_of(root_r, store), None::<VH>)], 0usize);
    loop {
        limits.check_work(&mut work, "Object merge work budget exceeded")?;
        if limits.max_mem_bytes > 0 && store.estimated_owned_bytes() > limits.max_mem_bytes {
            return Err(String::from("Object merge exceeds memory limit"));
        }
        if let Some((kh, rv)) = stack.last_mut().unwrap().1.pop() {
            let cur_obj = stack.last().unwrap().0;
            let kb = store.str_bytes(&kh).to_vec();
            if let Some(ev) = store.get_object_field(cur_obj.arena_slot().unwrap(), &kb) {
                let (ep, rvp) = (promote_container(ev, store)?, promote_container(rv, store)?);
                if ep.tag() == VT::ArenaObj && rvp.tag() == VT::ArenaObj {
                    if stack.len() > MAX_JSON_DEPTH {
                        return Err(String::from("Object merge too deep"));
                    }
                    let pend = pend_of(rvp, store);
                    stack.push((ep, pend, Some(kh)));
                    continue;
                }
            }
            stack.last_mut().unwrap().0 =
                store.set_object_field(cur_obj.arena_slot().unwrap(), kh, rv);
        } else {
            let (done, _, pkey) = stack.pop().unwrap();
            let Some(parent) = stack.last_mut() else {
                return Ok(done);
            };
            parent.0 = store.set_object_field(parent.0.arena_slot().unwrap(), pkey.unwrap(), done);
        }
    }
}

fn eval_jq_div(
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    if let (Some(fa), Some(fb)) = (handle_as_f64(lhs, store), handle_as_f64(rhs, store)) {
        if fb == 0.0 {
            return Err(err_bin(
                lhs,
                rhs,
                store,
                "cannot be divided because the divisor is zero",
            ));
        }
        return Ok(VH::from_f64(fa / fb));
    }
    if matches!(lhs.tag(), VT::StrInline | VT::StrSpan)
        && matches!(rhs.tag(), VT::StrInline | VT::StrSpan)
    {
        return eval_split_handles(lhs, rhs, store, limits);
    }
    Err(err_bin(lhs, rhs, store, "cannot be divided"))
}

fn eval_jq_mod(lhs: VH, rhs: VH, store: &mut VmStore<'_>) -> Result<VH, String> {
    let div0 = || {
        err_bin(
            lhs,
            rhs,
            store,
            "cannot be divided (remainder) because the divisor is zero",
        )
    };
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        return if b == 0 {
            Err(div0())
        } else {
            Ok(VH::from_i64(i64_rem_safe(a, b)))
        };
    }
    if let (Some(ba), Some(bb)) = (to_exact_bigint(lhs, store), to_exact_bigint(rhs, store)) {
        return Ok(bi_handle(
            ba.try_rem_exact(&bb)
                .map_err(String::from)?
                .ok_or_else(div0)?,
            store,
        ));
    }
    if let (Some(fa), Some(fb)) = (handle_as_f64(lhs, store), handle_as_f64(rhs, store)) {
        if fa.is_nan() || fb.is_nan() {
            return Ok(VH::from_f64(f64::NAN));
        }
        let (ai, bi) = (libm::trunc(fa) as i64, libm::trunc(fb) as i64);
        return if bi == 0 {
            Err(div0())
        } else {
            Ok(VH::from_i64(i64_rem_safe(ai, bi)))
        };
    }
    Err(err_bin(lhs, rhs, store, "cannot be divided (remainder)"))
}
