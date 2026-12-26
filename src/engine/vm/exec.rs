//! Shared VM value-unboxing, container iteration, exact numeric addition, and iterative total/strict
//! comparison helpers used by the unified resumable VM (`jq_exec`).

use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::engine::EngineError;
use crate::engine::eval_ops::decimal_to_f64;
use crate::host::CancelToken;
use crate::model::columnar::{
    VariantMetadata, VariantRef, cmp_decimal_vs_f64, cmp_decimal128_exact, decode_variant_framed,
    timestamp_to_nanos,
};
use crate::model::{NodeKind as NK, node_flags};

use super::jq::{NodeKey, NodeRef, UnpackedNode as UN, unpack_node};
use super::store::{VmStore, subslice_offset, tape_next_sibling};
use super::value::{
    ARENA_FLAG_SHARED, ArenaSlotKind as ASK, BigIntVal, ValueHandle as VH, ValueHandle,
    ValueTag as VT,
};

/// Default maximum bytecode steps executed per VM run.
pub(crate) const DEFAULT_MAX_STEPS: u64 = 10_000_000;
/// Sentinel indicating an empty arena-linked stack chain in the VM.
pub(crate) const STACK_EMPTY: u32 = u32::MAX;

/// Snapshot descriptor for fork-stack backtrack points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForkFrame {
    /// Instruction pointer to resume on backtrack.
    pub pc: usize,
    /// Dual-mode backtrack opcode (`on_backtrack(op)`).
    pub backtrack_opcode: u8,
    /// Saved value-stack head index (`STACK_EMPTY` when empty).
    pub saved_sp: u32,
    /// Generator container or branch value preserved across backtracks.
    pub saved_val: ValueHandle,
    /// Next logical element index for iteration forks.
    pub next_idx: u32,
}

impl ForkFrame {
    /// Constructs a [`ForkFrame`] snapshot.
    #[inline]
    #[must_use]
    pub const fn new(
        pc: usize,
        backtrack_opcode: u8,
        saved_sp: u32,
        saved_val: ValueHandle,
        next_idx: u32,
    ) -> Self {
        Self {
            pc,
            backtrack_opcode,
            saved_sp,
            saved_val,
            next_idx,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum ExtractedVariant {
    Handle(VH),
    Decimal16(i128, i8),
    SubVariant(u32, u32, u32, u32, u32),
}

#[inline]
fn extract_bytes_handle(bid: u32, base: u32, framed: &[u8], bytes: &[u8], bin: bool) -> VH {
    let inl = if bin {
        VH::try_bytes_inline(bytes)
    } else {
        VH::try_str_inline(bytes)
    };
    inl.unwrap_or_else(|| {
        let off = base + subslice_offset(framed, bytes).unwrap_or(0) as u32;
        VmStore::make_span(
            if bin { VT::BytesSpan } else { VT::StrSpan },
            bid,
            off,
            bytes.len() as u32,
        )
    })
}

#[inline]
pub(super) fn extract_variant_child(
    (bid, base): (u32, u32),
    framed: &[u8],
    meta: &[u8],
    raw: &[u8],
) -> ExtractedVariant {
    use ExtractedVariant as EV;
    let Some(vref) = VariantRef::decode(meta, raw) else {
        return EV::Handle(VH::NULL);
    };
    if let Some(h) = VmStore::decode_inline_variant_prim(vref) {
        return EV::Handle(h);
    }
    match vref {
        VariantRef::Decimal16 { value, scale } => EV::Decimal16(value, scale),
        VariantRef::Str(s) => EV::Handle(extract_bytes_handle(bid, base, framed, s, false)),
        VariantRef::Binary(b) => EV::Handle(extract_bytes_handle(bid, base, framed, b, true)),
        VariantRef::Array(_) | VariantRef::Object(_) => EV::SubVariant(
            bid,
            base + subslice_offset(framed, meta).unwrap_or(4) as u32,
            meta.len() as u32,
            base + subslice_offset(framed, raw).unwrap_or(0) as u32,
            raw.len() as u32,
        ),
        _ => EV::Handle(VH::NULL),
    }
}

#[inline]
pub(super) fn materialize_extracted(ext: ExtractedVariant, store: &mut VmStore<'_>) -> VH {
    match ext {
        ExtractedVariant::Handle(h) => h,
        ExtractedVariant::Decimal16(v, s) => store.alloc_decimal128(v, 38, s),
        ExtractedVariant::SubVariant(b, mo, ml, ro, rl) => {
            store.alloc_variant_subvalue_from_buf(b, mo, ml, ro, rl)
        }
    }
}

type DecodedVariant<'a> = (u32, u32, &'a [u8], &'a [u8], &'a [u8], VariantRef<'a>);

#[inline]
fn decode_variant_ref<'a>(h: VH, store: &'a VmStore<'_>) -> Option<DecodedVariant<'a>> {
    if h.tag() != VT::VariantRef {
        return None;
    }
    let (bid, base, len) = h.as_span()?;
    let framed = store.get_span(bid, base, len)?;
    let (meta, val) = decode_variant_framed(framed)?;
    Some((bid, base, framed, meta, val, VariantRef::decode(meta, val)?))
}

#[inline]
pub(super) fn unbox_primitive(mut h: VH, store: &mut VmStore<'_>) -> VH {
    if h.tag() == VT::Annotated {
        h = store.unwrap_annotated(h);
    }
    match h.tag() {
        VT::TreeNode => store.unbox_tree_scalar(h),
        VT::VariantRef => {
            let Some((bid, base, framed, meta, val, vref)) = decode_variant_ref(h, store) else {
                return VH::NULL;
            };
            if matches!(vref, VariantRef::Array(_) | VariantRef::Object(_)) {
                return h;
            }
            let ext = extract_variant_child((bid, base), framed, meta, val);
            materialize_extracted(ext, store)
        }
        _ => h,
    }
}

#[inline]
pub(super) fn tree_field_lookup(
    store: &mut VmStore<'_>,
    tid: u32,
    obj_idx: u32,
    kb: &[u8],
) -> Option<VH> {
    let hit = store.tape_view(tid)?.field_node(obj_idx, kb)?;
    Some(store.tree_node_to_handle(tid, hit))
}

#[inline]
pub(super) fn lookup_field_bytes(target: VH, kb: &[u8], store: &mut VmStore<'_>) -> Option<VH> {
    if let Some((tid, nidx)) = target.as_tree_node() {
        tree_field_lookup(store, tid, nidx, kb)
    } else if target.tag() == VT::ArenaObj
        && let Some(slot) = target.arena_slot()
    {
        store.get_object_field(slot, kb)
    } else {
        let ext = decode_variant_ref(target, store).and_then(|(bid, base, f, m, _, v)| match v {
            VariantRef::Object(o) => o
                .get_raw_by_key(kb)
                .map(|r| extract_variant_child((bid, base), f, m, r)),
            _ => None,
        });
        ext.map(|e| materialize_extracted(e, store))
    }
}

pub(super) fn promote_tree_object_shallow(
    store: &mut VmStore<'_>,
    tid: u32,
    obj_idx: u32,
) -> Option<u32> {
    let pairs = {
        let tv = store.tape_view(tid)?;
        if tv.nodes.get(obj_idx as usize)?.kind() != Some(NK::Object) {
            return None;
        }
        tv.object_pairs(obj_idx as usize)
    };
    let es = pairs
        .into_iter()
        .map(|(k, v)| {
            (
                store.tree_node_to_handle(tid, k),
                store.tree_node_to_handle(tid, v),
            )
        })
        .collect();
    store.alloc_object(es).arena_slot()
}

#[inline]
pub(super) fn mix_prov_bytes(base: u32, key: &[u8]) -> u32 {
    let mut h = (u64::from(base)).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F;
    for &b in key {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3);
    }
    ((h ^ (h >> 32)) as u32).max(2)
}

#[inline]
pub(super) fn mix_prov_i64(base: u32, idx: i64) -> u32 {
    let h = (u64::from(base)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let h = (h ^ (h >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h ^ (h >> 32)) as u32).max(2)
}

pub(super) struct IterStep {
    pub elem: VH,
    pub elem_prov: u32,
    pub more: bool,
    pub next_cursor: u32,
    pub path_step: Option<VH>,
}

#[inline]
pub(super) fn iter_handle_elem(
    store: &mut VmStore<'_>,
    h: VH,
    cont_prov: u32,
    idx: usize,
    cursor: u32,
    rec: bool,
) -> Option<IterStep> {
    if let Some((tid, nidx)) = h.as_tree_node() {
        let (is_obj, kidx, vidx, next_cursor, more, elem_prov) = {
            let tv = store.tape_view(tid)?;
            let nodes = tv.nodes;
            let c = *nodes.get(nidx as usize)?;
            let end = (nidx as usize)
                .saturating_add(c.n() as usize)
                .min(nodes.len());
            let cur = if idx == 0 {
                nidx as usize + 1
            } else {
                cursor as usize
            };
            match c.kind() {
                Some(NK::Array) if cur < end => {
                    let nxt = tape_next_sibling(nodes, cur);
                    (
                        false,
                        0u32,
                        cur as u32,
                        nxt as u32,
                        nxt < end,
                        mix_prov_i64(cont_prov, idx as i64),
                    )
                }
                Some(NK::Object) if cur + 1 < end => {
                    let nxt = tape_next_sibling(nodes, cur + 1);
                    let kn = nodes[cur];
                    let ep = if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                        mix_prov_bytes(cont_prov, tv.raw_bytes(kn).unwrap_or(&[]))
                    } else {
                        let mut tmp = Vec::new();
                        mix_prov_bytes(cont_prov, tv.key_bytes(kn, &mut tmp))
                    };
                    (
                        true,
                        cur as u32,
                        (cur + 1) as u32,
                        nxt as u32,
                        nxt + 1 < end,
                        ep,
                    )
                }
                _ => return None,
            }
        };
        let elem = store.tree_node_to_handle(tid, vidx);
        let path_step = rec.then(|| {
            if is_obj {
                store.tree_node_to_handle(tid, kidx)
            } else {
                VH::from_i64(idx as i64)
            }
        });
        return Some(IterStep {
            elem,
            elem_prov,
            more,
            next_cursor,
            path_step,
        });
    }
    if h.tag() == VT::VariantRef {
        let (ext, more, key_opt, elem_prov) = {
            let (bid, base, framed, meta, _, vref) = decode_variant_ref(h, store)?;
            let (raw, len, kh, ep) = match vref {
                VariantRef::Array(a) => (
                    a.get_raw(idx)?,
                    a.len(),
                    None,
                    mix_prov_i64(cont_prov, idx as i64),
                ),
                VariantRef::Object(o) => {
                    let (fid, raw) = o.get_raw_at(idx)?;
                    let pm = VariantMetadata::parse(meta);
                    let kb = pm.and_then(|m| m.get_key(fid));
                    let ep = mix_prov_bytes(cont_prov, kb.unwrap_or(&[]));
                    let kh = rec
                        .then(|| kb.map(|k| extract_bytes_handle(bid, base, framed, k, false)))
                        .flatten();
                    (raw, o.len(), kh, ep)
                }
                _ => return None,
            };
            (
                extract_variant_child((bid, base), framed, meta, raw),
                idx + 1 < len,
                kh,
                ep,
            )
        };
        return Some(IterStep {
            elem: materialize_extracted(ext, store),
            elem_prov,
            more,
            next_cursor: 0,
            path_step: rec.then(|| key_opt.unwrap_or_else(|| VH::from_i64(idx as i64))),
        });
    }
    let slot = store.arena.slot(h.arena_slot()?)?;
    let shared = (slot.flags & ARENA_FLAG_SHARED) != 0;
    let step = match &slot.kind {
        ASK::Array(v) => v.get(idx).map(|&elem| IterStep {
            elem,
            elem_prov: mix_prov_i64(cont_prov, idx as i64),
            more: idx + 1 < v.len(),
            next_cursor: 0,
            path_step: rec.then_some(VH::from_i64(idx as i64)),
        }),
        ASK::Object(o) => o.entries.get(idx).map(|&(k, elem)| {
            let elem_prov = mix_prov_bytes(cont_prov, store.str_bytes(&k));
            IterStep {
                elem,
                elem_prov,
                more: idx + 1 < o.entries.len(),
                next_cursor: 0,
                path_step: rec.then_some(k),
            }
        }),
        _ => None,
    }?;
    if shared {
        store.mark_shared(step.elem);
    }
    Some(step)
}

pub(super) fn promote_variant_object(h: VH, store: &mut VmStore<'_>) -> Option<u32> {
    let extracted: Vec<_> = {
        let (bid, base, framed, meta, _, VariantRef::Object(obj)) = decode_variant_ref(h, store)?
        else {
            return None;
        };
        let pm = VariantMetadata::parse(meta)?;
        (0..obj.len())
            .map(|i| {
                let (fid, raw) = obj.get_raw_at(i)?;
                Some((
                    extract_bytes_handle(bid, base, framed, pm.get_key(fid)?, false),
                    extract_variant_child((bid, base), framed, meta, raw),
                ))
            })
            .collect::<Option<Vec<_>>>()?
    };
    let es = extracted
        .into_iter()
        .map(|(kh, ve)| (kh, materialize_extracted(ve, store)))
        .collect();
    store.alloc_object(es).arena_slot()
}

enum VmNum<'a> {
    Float(f64),
    Decimal(i128, u8, i8),
    BigInt(&'a BigIntVal),
    BigIntOwned(BigIntVal),
}

impl VmNum<'_> {
    #[inline]
    fn to_f64(&self) -> f64 {
        match self {
            Self::Float(f) => *f,
            Self::Decimal(v, _, s) => decimal_to_f64(*v, *s),
            Self::BigInt(b) => b.to_f64(),
            Self::BigIntOwned(b) => b.to_f64(),
        }
    }
}

#[inline]
fn dec_to_bigint(v: i128, s: i8) -> BigIntVal {
    BigIntVal::from_i128(v).mul_pow10((-i32::from(s)) as u32)
}

fn as_vm_num<'a>(h: VH, store: &'a VmStore<'_>) -> Option<VmNum<'a>> {
    match h.tag() {
        VT::Int => Some(VmNum::Decimal(i128::from(h.as_i64()?), 18, 0)),
        VT::UInt => Some(VmNum::Decimal(i128::from(h.as_u64()?), 20, 0)),
        VT::Float => Some(VmNum::Float(h.as_f64()?)),
        VT::Decimal64 => h
            .as_decimal64()
            .map(|(v, p, s)| VmNum::Decimal(i128::from(v), p, s)),
        VT::ArenaDecimal128 => match store.arena.slot(h.arena_slot()?)?.kind {
            ASK::Decimal128 {
                value,
                precision,
                scale,
            } => Some(VmNum::Decimal(value, precision, scale)),
            _ => None,
        },
        VT::ArenaBigInt => match &store.arena.slot(h.arena_slot()?)?.kind {
            ASK::BigInt(b) => Some(
                b.to_i128()
                    .map_or(VmNum::BigInt(b), |v| VmNum::Decimal(v, 38, 0)),
            ),
            _ => None,
        },
        _ => None,
    }
}

/// Shared numeric scalar addition (`Ok(None)` if not both numeric, `Err(Overflow)` on cap).
pub(super) fn try_add_numbers(
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    allow_bi: bool,
) -> Result<Option<VH>, EngineError> {
    try_add_or_sub_numbers(lhs, rhs, store, allow_bi, false)
}

pub(super) fn try_sub_numbers(
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    allow_bi: bool,
) -> Result<Option<VH>, EngineError> {
    try_add_or_sub_numbers(lhs, rhs, store, allow_bi, true)
}

fn try_add_or_sub_numbers(
    lhs: VH,
    rhs: VH,
    store: &mut VmStore<'_>,
    allow_bi: bool,
    sub: bool,
) -> Result<Option<VH>, EngineError> {
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        let res = if sub {
            a.checked_sub(b)
        } else {
            a.checked_add(b)
        };
        return match res {
            Some(s) => Ok(Some(VH::from_i64(s))),
            None if allow_bi => {
                let wide = if sub {
                    i128::from(a) - i128::from(b)
                } else {
                    i128::from(a) + i128::from(b)
                };
                Ok(Some(store.alloc_bigint(BigIntVal::from_i128(wide))))
            }
            None => Err(EngineError::Overflow),
        };
    }
    let Some((na, nb)) = as_vm_num(lhs, store).zip(as_vm_num(rhs, store)) else {
        return Ok(None);
    };
    if matches!(na, VmNum::Float(_)) || matches!(nb, VmNum::Float(_)) {
        let f = if sub {
            na.to_f64() - nb.to_f64()
        } else {
            na.to_f64() + nb.to_f64()
        };
        return Ok(Some(VH::from_f64(f)));
    }
    let big = match (na, nb) {
        (VmNum::Decimal(va, pa, sa), VmNum::Decimal(vb, pb, sb)) => {
            let ts = sa.max(sb);
            let sc = |v: i128, s: i8| {
                if s == ts {
                    Some(v)
                } else {
                    10i128
                        .checked_pow((i32::from(ts) - i32::from(s)) as u32)
                        .and_then(|p| v.checked_mul(p))
                }
            };
            if let Some(sum) = sc(va, sa).zip(sc(vb, sb)).and_then(|(a, b)| {
                if sub {
                    a.checked_sub(b)
                } else {
                    a.checked_add(b)
                }
            }) {
                let is_int = |t| matches!(t, VT::Int | VT::UInt | VT::ArenaBigInt);
                return Ok(Some(if ts == 0 && is_int(lhs.tag()) && is_int(rhs.tag()) {
                    if let Ok(v) = i64::try_from(sum) {
                        VH::from_i64(v)
                    } else if let Ok(v) = u64::try_from(sum) {
                        VH::from_u64(v)
                    } else if allow_bi {
                        store.alloc_bigint(BigIntVal::from_i128(sum))
                    } else {
                        return Err(EngineError::Overflow);
                    }
                } else if pa.max(pb) <= 18
                    && let Ok(v) = i64::try_from(sum)
                {
                    VH::from_decimal64(v, pa.max(pb), ts)
                } else {
                    store.alloc_decimal128(sum, 38, ts)
                }));
            }
            if ts != 0 || !allow_bi {
                return Err(EngineError::Overflow);
            }
            if sub {
                dec_to_bigint(va, sa)
                    .try_add_exact(&dec_to_bigint(vb, sb).negate())
                    .map_err(|_| EngineError::Overflow)?
            } else {
                dec_to_bigint(va, sa)
                    .try_add_exact(&dec_to_bigint(vb, sb))
                    .map_err(|_| EngineError::Overflow)?
            }
        }
        (VmNum::BigInt(a), VmNum::BigInt(b)) if allow_bi => {
            a.try_add_exact(b).map_err(|_| EngineError::Overflow)?
        }
        (VmNum::BigInt(a), VmNum::Decimal(vb, _, sb))
        | (VmNum::Decimal(vb, _, sb), VmNum::BigInt(a)) => {
            if sb > 0 {
                return Ok(Some(VH::from_f64(a.to_f64() + decimal_to_f64(vb, sb))));
            }
            if !allow_bi {
                return Err(EngineError::Overflow);
            }
            a.try_add_exact(&dec_to_bigint(vb, sb))
                .map_err(|_| EngineError::Overflow)?
        }
        _ => return Err(EngineError::Overflow),
    };
    Ok(Some(
        big.to_i64()
            .map_or_else(|| store.alloc_bigint(big), VH::from_i64),
    ))
}

#[inline]
fn unpacked_rank(u: &UN<'_>) -> u8 {
    match u {
        UN::Scalar(h) => match h.tag() {
            VT::Bool => 1 + u8::from(h.as_bool() == Some(true)),
            VT::Int
            | VT::UInt
            | VT::Float
            | VT::Decimal64
            | VT::ArenaDecimal128
            | VT::ArenaBigInt => 3,
            VT::StrInline | VT::StrSpan => 4,
            VT::BytesInline | VT::BytesSpan => 5,
            VT::Date32 | VT::Timestamp64 => 6,
            _ => 0,
        },
        UN::TreeNum(..) | UN::Decimal16(..) => 3,
        UN::Str(_) => 4,
        UN::Bytes(_) => 5,
        UN::Array(_) => 7,
        UN::Object(_) => 8,
    }
}

#[inline]
fn unpacked_num<'a>(u: &UN<'a>, store: &'a VmStore<'_>) -> Option<VmNum<'a>> {
    match u {
        UN::Scalar(h) => as_vm_num(*h, store),
        UN::Decimal16(v, s) => Some(VmNum::Decimal(*v, 38, *s)),
        UN::TreeNum(s, _) => s
            .parse::<i128>()
            .ok()
            .map(|v| VmNum::Decimal(v, 38, 0))
            .or_else(|| BigIntVal::parse_decimal_ascii(s).map(VmNum::BigIntOwned))
            .or_else(|| s.parse::<f64>().ok().map(VmNum::Float)),
        _ => None,
    }
}

#[inline]
fn unpacked_bytes<'b, 'a: 'b>(
    u: &'b UN<'a>,
    store: &'b VmStore<'_>,
    tmp: &'b mut Vec<u8>,
) -> &'b [u8] {
    match u {
        UN::Scalar(h) => store.str_bytes(h),
        UN::Str(k) => k.as_bytes(store, tmp),
        UN::Bytes(b) => b,
        _ => &[],
    }
}

#[inline]
fn unpacked_temporal(u: &UN<'_>) -> Option<(u8, i128)> {
    let &UN::Scalar(h) = u else { return None };
    h.as_date32().map(|d| (0, i128::from(d))).or_else(|| {
        h.as_timestamp64()
            .map(|(t, _, u)| (1, timestamp_to_nanos(t, u)))
    })
}

#[inline]
fn cmp_bi(bi: &BigIntVal, o: VmNum<'_>) -> Option<Ordering> {
    match o {
        VmNum::BigInt(b) => Some(bi.cmp_exact(b)),
        VmNum::BigIntOwned(ref b) => Some(bi.cmp_exact(b)),
        VmNum::Float(f) => bi.cmp_f64(f),
        VmNum::Decimal(v, _, s) => Some(if s <= 0 {
            bi.cmp_exact(&dec_to_bigint(v, s))
        } else {
            bi.mul_pow10(s as u32).cmp_exact(&BigIntVal::from_i128(v))
        }),
    }
}

#[inline]
fn cmp_unpacked_num<'a>(a: &UN<'a>, b: &UN<'a>, store: &'a VmStore<'_>) -> Option<Ordering> {
    if let (&UN::Scalar(lh), &UN::Scalar(rh)) = (a, b) {
        if let (Some(x), Some(y)) = (lh.as_i64(), rh.as_i64()) {
            return Some(x.cmp(&y));
        }
        if let (Some(x), Some(y)) = (lh.as_u64(), rh.as_u64()) {
            return Some(x.cmp(&y));
        }
        if let (Some(x), Some(y)) = (lh.as_f64(), rh.as_f64()) {
            return x.partial_cmp(&y);
        }
    }
    match (unpacked_num(a, store)?, unpacked_num(b, store)?) {
        (VmNum::Float(fa), VmNum::Float(fb)) => fa.partial_cmp(&fb),
        (VmNum::Decimal(va, _, sa), VmNum::Decimal(vb, _, sb)) => {
            Some(cmp_decimal128_exact(va, sa, vb, sb))
        }
        (VmNum::Decimal(v, _, s), VmNum::Float(f)) => cmp_decimal_vs_f64(v, s, f),
        (VmNum::Float(f), VmNum::Decimal(v, _, s)) => {
            cmp_decimal_vs_f64(v, s, f).map(Ordering::reverse)
        }
        (VmNum::BigInt(ba), o) => cmp_bi(ba, o),
        (VmNum::BigIntOwned(ref ba), o) => cmp_bi(ba, o),
        (o, VmNum::BigInt(bb)) => cmp_bi(bb, o).map(Ordering::reverse),
        (o, VmNum::BigIntOwned(ref bb)) => cmp_bi(bb, o).map(Ordering::reverse),
    }
}

/// Unified iterative jq comparison supporting `Arena`, `TreeNode`, and `VariantRef`.
#[allow(clippy::too_many_arguments)]
pub(super) fn cmp_values_jq_with_work(
    a: VH,
    b: VH,
    store: &VmStore<'_>,
    max_depth: usize,
    nan_neq: bool,
    work: &mut usize,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<Option<Ordering>, &'static str> {
    match (a.tag(), b.tag()) {
        (VT::Int, VT::Int) => return Ok(Some(a.as_i64().unwrap().cmp(&b.as_i64().unwrap()))),
        (VT::StrInline | VT::StrSpan, VT::StrInline | VT::StrSpan) => {
            return Ok(Some(store.str_bytes(&a).cmp(store.str_bytes(&b))));
        }
        (VT::Float, VT::Float) => {
            let (fa, fb) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            return Ok(fa
                .partial_cmp(&fb)
                .or_else(|| (!nan_neq).then_some(fb.is_nan().cmp(&fa.is_nan()))));
        }
        _ if a == b
            && !matches!(
                a.tag(),
                VT::Float | VT::ArenaArr | VT::ArenaObj | VT::TreeNode | VT::VariantRef
            ) =>
        {
            return Ok(Some(Ordering::Equal));
        }
        _ => {}
    }
    let mut stack: Vec<(Vec<NodeRef<'_>>, Vec<NodeRef<'_>>, usize, usize)> = Vec::new();
    let (mut cur_a, mut cur_b) = (NodeRef::Handle(a), NodeRef::Handle(b));
    let (mut depth, mut ta, mut tb) = (0usize, Vec::new(), Vec::new());
    let (mut va_len, mut vb_len);
    loop {
        *work = work.saturating_add(1);
        if *work > work_limit {
            return Err("Comparison work budget exceeded");
        }
        if (*work & 255) == 0 && cancel.is_some_and(CancelToken::is_cancelled) {
            return Err("cancelled");
        }
        let (ua, ub) = (unpack_node(cur_a, store), unpack_node(cur_b, store));
        let (ra, rb) = (unpacked_rank(&ua), unpacked_rank(&ub));
        let ord = if ra != rb {
            ra.cmp(&rb)
        } else {
            match ra {
                0..=2 => Ordering::Equal,
                3 => match cmp_unpacked_num(&ua, &ub, store) {
                    Some(o) => o,
                    None if nan_neq => return Ok(None),
                    None => {
                        let is_nan = |u: &UN<'_>| matches!(u, &UN::Scalar(h) if h.as_f64().is_some_and(f64::is_nan));
                        is_nan(&ub).cmp(&is_nan(&ua))
                    }
                },
                4 | 5 => {
                    unpacked_bytes(&ua, store, &mut ta).cmp(unpacked_bytes(&ub, store, &mut tb))
                }
                6 => unpacked_temporal(&ua)
                    .unwrap_or((0, 0))
                    .cmp(&unpacked_temporal(&ub).unwrap_or((0, 0))),
                7 | 8 => {
                    if depth >= max_depth {
                        return Err(if nan_neq {
                            "Equality check too deep"
                        } else {
                            "Comparison too deep"
                        });
                    }
                    let (va, vb) = match (ua, ub) {
                        (UN::Array(va), UN::Array(vb)) => (va, vb),
                        (UN::Object(mut ea), UN::Object(mut eb)) => {
                            if nan_neq && ea.len() != eb.len() {
                                return Ok(Some(ea.len().cmp(&eb.len())));
                            }
                            let cmp_k = |ka: &NodeKey<'_>, kb: &NodeKey<'_>| {
                                ka.as_bytes(store, &mut Vec::new())
                                    .cmp(kb.as_bytes(store, &mut Vec::new()))
                            };
                            ea.sort_unstable_by(|(ka, _), (kb, _)| cmp_k(ka, kb));
                            eb.sort_unstable_by(|(ka, _), (kb, _)| cmp_k(ka, kb));
                            let ko = ea
                                .iter()
                                .zip(&eb)
                                .find_map(|((ka, _), (kb, _))| {
                                    let o = cmp_k(ka, kb);
                                    (o != Ordering::Equal).then_some(o)
                                })
                                .unwrap_or_else(|| ea.len().cmp(&eb.len()));
                            if ko != Ordering::Equal {
                                return Ok(Some(ko));
                            }
                            (
                                ea.into_iter().map(|(_, v)| v).collect(),
                                eb.into_iter().map(|(_, v)| v).collect(),
                            )
                        }
                        _ => unreachable!(),
                    };
                    (va_len, vb_len) = (va.len(), vb.len());
                    if nan_neq && va_len != vb_len {
                        return Ok(Some(va_len.cmp(&vb_len)));
                    }
                    if let (Some(&ea), Some(&eb)) = (va.first(), vb.first()) {
                        depth += 1;
                        if va_len > 1 || vb_len > 1 {
                            stack.push((va, vb, 1, depth));
                        }
                        (cur_a, cur_b) = (ea, eb);
                        continue;
                    }
                    va_len.cmp(&vb_len)
                }
                _ => Ordering::Equal,
            }
        };
        if ord != Ordering::Equal {
            return Ok(Some(ord));
        }
        while let Some(top) = stack.last_mut() {
            if top.2 < top.0.len() && top.2 < top.1.len() {
                (cur_a, cur_b, depth) = (top.0[top.2], top.1[top.2], top.3);
                top.2 += 1;
                break;
            }
            let lo = top.0.len().cmp(&top.1.len());
            if lo != Ordering::Equal {
                return Ok(Some(lo));
            }
            stack.pop();
        }
        if stack.is_empty() {
            return Ok(Some(Ordering::Equal));
        }
    }
}

pub(super) fn cmp_values_jq(
    a: VH,
    b: VH,
    store: &VmStore<'_>,
    max_depth: usize,
    nan_neq: bool,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<Option<Ordering>, &'static str> {
    let mut work = 0usize;
    cmp_values_jq_with_work(
        a, b, store, max_depth, nan_neq, &mut work, work_limit, cancel,
    )
}

/// Strict same-category comparison for `Sql3vl`/`Sq` ordering operators (`Ok(None)` on NaN).
pub(super) fn cmp_values_strict(
    lhs: VH,
    rhs: VH,
    store: &VmStore<'_>,
) -> Result<Option<Ordering>, &'static str> {
    let (ua, ub) = (
        unpack_node(NodeRef::Handle(lhs), store),
        unpack_node(NodeRef::Handle(rhs), store),
    );
    let (mut ta, mut tb) = (Vec::new(), Vec::new());
    match (unpacked_rank(&ua), unpacked_rank(&ub)) {
        (ra @ (1 | 2), rb @ (1 | 2)) => Ok(Some(ra.cmp(&rb))),
        (3, 3) => Ok(cmp_unpacked_num(&ua, &ub, store)),
        (4, 4) | (5, 5) => Ok(Some(
            unpacked_bytes(&ua, store, &mut ta).cmp(unpacked_bytes(&ub, store, &mut tb)),
        )),
        (6, 6) => match (unpacked_temporal(&ua), unpacked_temporal(&ub)) {
            (Some((ta, xa)), Some((tb, xb))) if ta == tb => Ok(Some(xa.cmp(&xb))),
            _ => Err("incompatible operands for strict comparison"),
        },
        _ => Err("incompatible operands for strict comparison"),
    }
}

#[cfg(test)]
mod tests {
    use super::super::jq::EvalLimits;
    use super::super::value::ValueTag;
    use super::*;
    use crate::ir::{EvalDialect, JqBinOp};
    use crate::model::columnar::TimeUnit;

    #[test]
    fn dialect_cmp_and_add_handle_bigints_decimals_timestamps_and_trees() {
        let mut store = VmStore::new(b"");
        let h50 = store.alloc_bigint(BigIntVal::from_i128(1).mul_pow10(50));
        let h49 = store.alloc_bigint(BigIntVal::from_i128(1).mul_pow10(49));
        let (arr50, arr49) = (
            store.alloc_array(alloc::vec![h50]),
            store.alloc_array(alloc::vec![h49]),
        );
        let (jq_cfg, sql_cfg) = (EvalDialect::Jq2vl.config(), EvalDialect::Sql3vl.config());
        assert_eq!(
            super::super::jq::eval_binop_dialect(
                JqBinOp::Gt,
                arr50,
                arr49,
                jq_cfg,
                &mut store,
                EvalLimits::UNBOUNDED,
            )
            .unwrap(),
            ValueHandle::from_bool(true)
        );
        let (dec_big, dec_small) = (
            store.alloc_decimal128(2, 38, -20),
            store.alloc_decimal128(1, 38, -20),
        );
        assert_eq!(
            super::super::jq::eval_binop_dialect(
                JqBinOp::Gt,
                dec_big,
                dec_small,
                sql_cfg,
                &mut store,
                EvalLimits::UNBOUNDED,
            )
            .unwrap(),
            ValueHandle::from_bool(true)
        );
        let ts_sec = ValueHandle::from_timestamp64(20_000_000_000, 0, TimeUnit::Second);
        let ts_ms = ValueHandle::from_timestamp64(19_999_999_999_000, 0, TimeUnit::Millisecond);
        assert_eq!(
            super::super::jq::eval_binop_dialect(
                JqBinOp::Gt,
                ts_sec,
                ts_ms,
                sql_cfg,
                &mut store,
                EvalLimits::UNBOUNDED,
            )
            .unwrap(),
            ValueHandle::from_bool(true)
        );
        assert!(matches!(
            try_add_numbers(
                ValueHandle::from_i64(1),
                ValueHandle::from_u64(u64::MAX),
                &mut store,
                false
            ),
            Err(EngineError::Overflow)
        ));
        assert_eq!(
            try_add_numbers(
                ValueHandle::from_i64(1),
                ValueHandle::from_u64(u64::MAX),
                &mut store,
                true
            )
            .unwrap()
            .unwrap()
            .tag(),
            ValueTag::ArenaBigInt
        );

        {
            use crate::model::{Node, NodeKind as NK, NodeRole as NR, TreeTape};
            let j1 = br#"{"b":[1, 200000000000000000000000000000000000000000000],"a":1}"#;
            let j2 = br#"{"a":1,"b":[1, 100000000000000000000000000000000000000000000]}"#;
            let t1 = TreeTape::from_parallel_parts(
                j1,
                alloc::vec![
                    Node::new_raw(0, 7, NK::Object, NR::Value, 2),
                    Node::new_raw(2, 1, NK::String, NR::Key, 0),
                    Node::new_raw(5, 3, NK::Array, NR::Value, 2),
                    Node::new_raw(6, 1, NK::Number, NR::Value, 0),
                    Node::new_raw(9, 45, NK::Number, NR::Value, 0),
                    Node::new_raw(57, 1, NK::String, NR::Key, 0),
                    Node::new_raw(60, 1, NK::Number, NR::Value, 0),
                ],
                Vec::new(),
                Vec::new(),
                j1.len() as u64,
            );
            let t2 = TreeTape::from_parallel_parts(
                j2,
                alloc::vec![
                    Node::new_raw(0, 7, NK::Object, NR::Value, 2),
                    Node::new_raw(2, 1, NK::String, NR::Key, 0),
                    Node::new_raw(5, 1, NK::Number, NR::Value, 0),
                    Node::new_raw(8, 1, NK::String, NR::Key, 0),
                    Node::new_raw(11, 3, NK::Array, NR::Value, 2),
                    Node::new_raw(12, 1, NK::Number, NR::Value, 0),
                    Node::new_raw(15, 45, NK::Number, NR::Value, 0),
                ],
                Vec::new(),
                Vec::new(),
                j2.len() as u64,
            );
            let mut zc_store = VmStore::new(b"");
            let (h1, h2) = (
                ValueHandle::from_tree_node(zc_store.attach_tape(&t1), 0),
                ValueHandle::from_tree_node(zc_store.attach_tape(&t2), 0),
            );
            assert_eq!(
                super::super::jq::eval_binop_dialect(
                    JqBinOp::Gt,
                    h1,
                    h2,
                    jq_cfg,
                    &mut zc_store,
                    EvalLimits::UNBOUNDED,
                )
                .unwrap(),
                ValueHandle::from_bool(true)
            );
            assert_eq!(zc_store.arena.len(), 0);
            let big = b"100000000000000000000000000000000000000000000000000";
            let tb = TreeTape::from_parallel_parts(
                big,
                alloc::vec![Node::new_raw(0, big.len() as u32, NK::Number, NR::Value, 0)],
                Vec::new(),
                Vec::new(),
                big.len() as u64,
            );
            let mut sql_st = VmStore::new(big);
            sql_st.num_mode = crate::ir::NumMode::SqlStrict;
            let bid = sql_st.attach_tape(&tb);
            assert_eq!(sql_st.tree_node_to_handle(bid, 0).tag(), ValueTag::Float);
        }
    }
}
