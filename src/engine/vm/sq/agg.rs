//! Aggregates, approximate sketches, `std/stats` kernels, sorting, grouping, and data wrangling
//! builtins for `EvalDialect::Sq`.

use alloc::string::String;
use alloc::{vec, vec::Vec};
use core::cmp::Ordering;

use crate::engine::sketches::{DdSketch, KllSketch, UltraLogLog};
use crate::engine::stdlib::stats;
use crate::host::CancelToken;
use crate::ir::{Op, SqSpecs};
use crate::model::columnar::ScalarValue;
use crate::model::columnar::hash::hash_bytes;

use super::super::jq::{cmp_jq_checked, handle_to_json, jq_equal, type_name_of};
use super::super::jq_exec::JqRuntimeHooks;
use super::super::store::VmStore;
use super::super::value::{ValueHandle as VH, ValueTag as VT};
use super::{
    Cx, SqBuiltinOut, SqHostHook, as_f64, as_i64, find_entry, make_obj, obj, push_unique, raw_f64,
    sq_cmp_sort, unwrap_val, upsert_entry, vh_display, vh_obj_get, vh_str, vh_to_arr, vh_to_obj,
};

pub(super) fn eval_agg_builtin(id: u16, c: &mut Cx<'_, '_>) -> Result<SqBuiltinOut, String> {
    let one = |v: VH| Ok(SqBuiltinOut::One(v));
    let is_nullish = |u: VH| matches!(u.tag(), VT::Null | VT::Absent);
    match id {
        Op::SQ_BI_COUNT => one(VH::from_i64(c.arr(0)?.len() as i64)),
        Op::SQ_BI_COUNT_DISTINCT | Op::SQ_BI_DISTINCT | Op::SQ_BI_DEDUP => {
            let drop_null = id == Op::SQ_BI_COUNT_DISTINCT;
            let mut uniq = Vec::new();
            for it in c.arr(0)? {
                let u = if drop_null { unwrap_val(it, c.st) } else { it };
                if !drop_null || !is_nullish(u) {
                    push_unique(&mut uniq, u, c.st);
                }
            }
            if drop_null {
                one(VH::from_i64(uniq.len() as i64))
            } else {
                c.ao(uniq)
            }
        }
        Op::SQ_BI_APPROX_COUNT_DISTINCT => {
            let mut ull = UltraLogLog::default();
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                if !is_nullish(u) {
                    ull.insert_hash(hash_bytes(
                        vh_display(u, c.st)?.as_bytes(),
                        0x9e37_79b9_7f4a_7c15,
                    ));
                }
            }
            one(VH::from_i64(ull.estimate_i64()))
        }
        Op::SQ_BI_APPROX_MEDIAN | Op::SQ_BI_APPROX_QUANTILE => {
            let q = if id == Op::SQ_BI_APPROX_MEDIAN {
                0.5
            } else {
                c.f(1)?
            };
            let mut kll = KllSketch::new(200, 0x243f_6a88_85a3_08d3);
            c.nums(0)?
                .into_iter()
                .for_each(|f| kll.update(ScalarValue::Float64(f)));
            one(kll.quantile(q).map_or(VH::NULL, |sv| c.st.from_scalar(&sv)))
        }
        Op::SQ_BI_APPROX_QUANTILE_REL => {
            let (nums, q, alpha) = (c.nums(0)?, c.f(1)?, c.f(2)?);
            if alpha <= 0.0 {
                return Err(String::from("alpha must be > 0"));
            }
            let mut dd = DdSketch::new(alpha);
            nums.into_iter().for_each(|f| dd.update(f));
            one(dd.quantile(q).map_or(VH::NULL, VH::from_f64))
        }
        Op::SQ_BI_SUM => {
            let (mut all_int, mut isum, mut fsum, mut any) = (true, 0i128, 0.0f64, false);
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                if is_nullish(u) {
                    continue;
                }
                any = true;
                if let Some(i) = as_i64(u, c.st) {
                    (isum, fsum) = (isum + i128::from(i), fsum + i as f64);
                } else if let Some(f) = raw_f64(u, c.st) {
                    (all_int, fsum) = (false, fsum + f);
                } else {
                    return Err(alloc::format!(
                        "sum() expects numbers, got {}",
                        type_name_of(u, c.st)
                    ));
                }
            }
            one(if !any {
                VH::NULL
            } else if all_int && let Ok(i) = i64::try_from(isum) {
                VH::from_i64(i)
            } else {
                VH::from_f64(fsum)
            })
        }
        Op::SQ_BI_MIN | Op::SQ_BI_MAX => {
            let want = if id == Op::SQ_BI_MIN {
                Ordering::Less
            } else {
                Ordering::Greater
            };
            let mut best = None;
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                if !is_nullish(u)
                    && best.is_none_or(|cur| {
                        cmp_jq_checked(u, unwrap_val(cur, c.st), c.st, None) == Ok(want)
                    })
                {
                    best = Some(it);
                }
            }
            one(best.unwrap_or(VH::NULL))
        }
        Op::SQ_BI_FIRST | Op::SQ_BI_LAST => {
            let mut it = c.arr(0)?.into_iter();
            one(if id == Op::SQ_BI_FIRST {
                it.next()
            } else {
                it.next_back()
            }
            .unwrap_or(VH::ABSENT))
        }
        Op::SQ_BI_COLLECT => {
            let xs = c.arr(0)?;
            c.ao(xs)
        }
        Op::SQ_BI_ANY | Op::SQ_BI_ALL => {
            let is_any = id == Op::SQ_BI_ANY;
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                let b = match u.tag() {
                    VT::Bool => u.as_bool().unwrap_or(false),
                    VT::Null | VT::Absent => false,
                    _ => return Err(String::from("any()/all() require boolean elements")),
                };
                if is_any == b {
                    return one(VH::from_bool(is_any));
                }
            }
            one(VH::from_bool(!is_any))
        }
        Op::SQ_BI_SORT => {
            let mut items = c.arr(0)?;
            let u1 = c.u(1);
            let desc = u1.as_bool() == Some(true)
                || c.st
                    .str_ref(&u1)
                    .is_some_and(|s| matches!(s, "desc" | "descending"));
            items.sort_by(|&a, &b| sq_cmp_sort(a, b, desc, None, c.st));
            c.ao(items)
        }
        Op::SQ_BI_REVERSE => {
            let u = c.u(0);
            if let Some(s) = c.st.str_ref(&u) {
                let rev: String = s.chars().rev().collect();
                return c.so(rev.as_bytes());
            }
            let mut xs = vh_to_arr(u, c.st)?;
            xs.reverse();
            c.ao(xs)
        }
        Op::SQ_BI_FLATTEN => {
            let (items, d) = (c.arr(0)?, c.i(1).map_or(usize::MAX, |n| n.max(0) as usize));
            let mut out = Vec::new();
            flatten_vh(&items, d, c.st, &mut out);
            c.ao(out)
        }
        Op::SQ_BI_CHUNK | Op::SQ_BI_WINDOWS => {
            let (items, sz) = (c.arr(0)?, c.i(1).unwrap_or(0));
            if sz <= 0 {
                return Err(alloc::format!("{} size must be > 0", c.name));
            }
            let w = sz as usize;
            let out: Vec<VH> = if id == Op::SQ_BI_CHUNK {
                items
                    .chunks(w)
                    .map(|ch| c.st.alloc_array(ch.to_vec()))
                    .collect()
            } else {
                items
                    .windows(w)
                    .map(|ch| c.st.alloc_array(ch.to_vec()))
                    .collect()
            };
            c.ao(out)
        }
        Op::SQ_BI_ZIP => {
            let seqs: Vec<Vec<VH>> = c
                .args
                .iter()
                .map(|&a| vh_to_arr(a, c.st))
                .collect::<Result<_, _>>()?;
            let n = seqs.iter().map(Vec::len).min().unwrap_or(0);
            Ok(SqBuiltinOut::Stream(
                (0..n)
                    .map(|i| c.st.alloc_array(seqs.iter().map(|s| s[i]).collect()))
                    .collect(),
            ))
        }
        Op::SQ_BI_UNION | Op::SQ_BI_INTERSECT | Op::SQ_BI_EXCEPT => {
            let (a, b) = (c.arr(0)?, c.arr(1)?);
            let mut out = Vec::new();
            let extra = if id == Op::SQ_BI_UNION {
                b.as_slice()
            } else {
                &[]
            };
            for x in a.into_iter().chain(extra.iter().copied()) {
                if id == Op::SQ_BI_UNION
                    || (b.iter().any(|&y| jq_equal(x, y, c.st)) == (id == Op::SQ_BI_INTERSECT))
                {
                    push_unique(&mut out, x, c.st);
                }
            }
            c.ao(out)
        }
        Op::SQ_BI_FROM_MEMBERS => {
            let mut es = Vec::new();
            for it in c.arr(0)? {
                let k = vh_obj_get(it, "key", c.st)
                    .ok_or_else(|| String::from("from_members record has no 'key'"))?;
                let ks = vh_str(k, c.st)
                    .ok_or_else(|| String::from("from_members key must be a string"))?;
                let v = vh_obj_get(it, "value", c.st).unwrap_or(VH::ABSENT);
                if v.tag() != VT::Absent {
                    upsert_entry(&mut es, ks, v);
                }
            }
            c.oo(es)
        }
        Op::SQ_BI_FILL_FORWARD | Op::SQ_BI_FILL_BACKWARD => {
            let items = c.arr(0)?;
            let (mut out, mut last, fwd) = (
                vec![VH::NULL; items.len()],
                VH::NULL,
                id == Op::SQ_BI_FILL_FORWARD,
            );
            for step in 0..items.len() {
                let i = if fwd { step } else { items.len() - 1 - step };
                if unwrap_val(items[i], c.st).tag() != VT::Null {
                    last = items[i];
                }
                out[i] = last;
            }
            c.ao(out)
        }
        Op::SQ_BI_UNSPARSIFY..=Op::SQ_BI_MELT => {
            eval_wrangle(id, c.args, c.st).map(SqBuiltinOut::One)
        }
        _ => eval_stats_builtin(id, c),
    }
}

fn eval_stats_builtin(id: u16, c: &mut Cx<'_, '_>) -> Result<SqBuiltinOut, String> {
    let opt = |o: Option<f64>| Ok(SqBuiltinOut::One(o.map_or(VH::NULL, VH::from_f64)));
    type StatScalar = fn(&[f64]) -> Option<f64>;
    type StatVec = fn(&[f64]) -> Vec<f64>;
    let f1: Option<StatScalar> = match id {
        Op::SQ_BI_AVG | Op::SQ_BI_MEAN => Some(stats::mean),
        Op::SQ_BI_MEDIAN => Some(stats::median),
        Op::SQ_BI_VARIANCE => Some(|x| stats::variance(x, false)),
        Op::SQ_BI_STDDEV => Some(|x| stats::stddev(x, false)),
        Op::SQ_BI_SAMPLE_VARIANCE => Some(|x| stats::variance(x, true)),
        Op::SQ_BI_SAMPLE_STDDEV => Some(|x| stats::stddev(x, true)),
        Op::SQ_BI_IQR => Some(stats::iqr),
        Op::SQ_BI_MAD => Some(stats::mad),
        _ => None,
    };
    if let Some(f) = f1 {
        return opt(f(&c.nums(0)?));
    }
    let fv: Option<StatVec> = match id {
        Op::SQ_BI_MINMAX_SCALE => Some(stats::minmax_scale),
        Op::SQ_BI_CUMSUM => Some(stats::cumsum),
        Op::SQ_BI_CUMMIN => Some(stats::cummin),
        Op::SQ_BI_CUMMAX => Some(stats::cummax),
        Op::SQ_BI_DELTAS => Some(stats::deltas),
        _ => None,
    };
    if let Some(f) = fv {
        let out = f(&c.nums(0)?).into_iter().map(VH::from_f64).collect();
        return c.ao(out);
    }
    match id {
        Op::SQ_BI_PERCENTILE | Op::SQ_BI_EWMA => {
            let (xs, p) = (c.nums(0)?, c.f(1)?);
            opt(if id == Op::SQ_BI_PERCENTILE {
                stats::percentile(&xs, p)
            } else {
                stats::ewma(&xs, p)
            })
        }
        Op::SQ_BI_COV | Op::SQ_BI_CORR => {
            let (a, b) = (c.nums(0)?, c.nums(1)?);
            opt(if id == Op::SQ_BI_COV {
                stats::covariance(&a, &b)
            } else {
                stats::correlation(&a, &b)
            })
        }
        Op::SQ_BI_LINREG => Ok(SqBuiltinOut::One(
            match stats::linreg(&c.nums(0)?, &c.nums(1)?) {
                Some(r) => {
                    obj!(c.st; "slope" => VH::from_f64(r.slope), "intercept" => VH::from_f64(r.intercept), "r2" => VH::from_f64(r.r2))
                }
                None => VH::NULL,
            },
        )),
        Op::SQ_BI_MOVING_AVG => {
            let (nums, w) = (c.nums(0)?, c.i(1).unwrap_or(0));
            if w <= 0 {
                return Err(String::from("moving_avg window must be > 0"));
            }
            c.ao(stats::moving_avg(&nums, w as usize)
                .into_iter()
                .map(VH::from_f64)
                .collect())
        }
        Op::SQ_BI_HISTOGRAM => {
            let (nums, bins) = (c.nums(0)?, c.i(1).unwrap_or(10).max(1) as usize);
            let hs = stats::histogram(&nums, bins)
                .into_iter()
                .map(|b| obj!(c.st; "lo" => VH::from_f64(b.low), "hi" => VH::from_f64(b.high), "count" => VH::from_i64(b.count as i64)))
                .collect();
            c.ao(hs)
        }
        Op::SQ_BI_SUMMARY => Ok(SqBuiltinOut::One(match stats::summary(&c.nums(0)?) {
            None => VH::NULL,
            Some(s) => obj!(c.st;
                "count" => VH::from_i64(s.count as i64), "min" => VH::from_f64(s.min),
                "p25" => VH::from_f64(s.q1), "median" => VH::from_f64(s.median),
                "mean" => VH::from_f64(s.mean), "p75" => VH::from_f64(s.q3),
                "max" => VH::from_f64(s.max), "stddev" => VH::from_f64(s.stddev),
            ),
        })),
        _ => {
            let f: fn(&[f64]) -> Vec<Option<f64>> = match id {
                Op::SQ_BI_ZSCORE => stats::zscore,
                Op::SQ_BI_FRACTIONS => stats::fractions,
                _ => stats::pct_change,
            };
            let out = f(&c.nums(0)?)
                .into_iter()
                .map(|o| o.map_or(VH::NULL, VH::from_f64))
                .collect();
            c.ao(out)
        }
    }
}

pub(super) fn eval_sort_by_keys(
    args: &[VH],
    sq_specs: Option<&SqSpecs>,
    st: &mut VmStore<'_>,
) -> Result<VH, String> {
    let (rows, keys_arr) = (vh_to_arr(args[0], st)?, vh_to_arr(args[1], st)?);
    let dirs = sq_specs
        .and_then(|s| s.sort_dirs.get(as_i64(args[2], st).unwrap_or(0) as usize))
        .map_or(&[][..], Vec::as_slice);
    let kts: Vec<Vec<VH>> = keys_arr
        .into_iter()
        .map(|k| vh_to_arr(k, st))
        .collect::<Result<_, _>>()?;
    let mut idxs: Vec<usize> = (0..rows.len()).collect();
    idxs.sort_by(|&a, &b| {
        dirs.iter()
            .enumerate()
            .find_map(|(ki, &(desc, nf))| {
                let get = |r: usize| {
                    kts.get(r)
                        .and_then(|t| t.get(ki))
                        .copied()
                        .unwrap_or(VH::NULL)
                };
                match sq_cmp_sort(get(a), get(b), desc, nf, st) {
                    Ordering::Equal => None,
                    ord => Some(ord),
                }
            })
            .unwrap_or_else(|| a.cmp(&b))
    });
    Ok(st.alloc_array(idxs.into_iter().map(|i| rows[i]).collect()))
}

fn sq_group_key_eq(a: VH, b: VH, st: &mut VmStore<'_>) -> bool {
    let (au, bu) = (unwrap_val(a, st), unwrap_val(b, st));
    match (au.tag() == VT::Absent, bu.tag() == VT::Absent) {
        (true, true) => true,
        (true, false) | (false, true) => false,
        (false, false) => jq_equal(au, bu, st),
    }
}

fn hash_group_key(kv: &[VH], st: &mut VmStore<'_>) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| acc = (acc ^ v).wrapping_mul(0x0000_0100_0000_01b3);
    for &k in kv {
        let u = unwrap_val(k, st);
        match u.tag() {
            VT::Absent => mix(0),
            VT::Null => mix(1),
            VT::Bool => mix(2 + u64::from(u.as_bool().unwrap_or(false))),
            VT::Int | VT::UInt | VT::Float | VT::Decimal64 | VT::ArenaDecimal128 => {
                let f = as_f64(u, st).unwrap_or(0.0);
                mix(4);
                mix(if f == 0.0 { 0 } else { f.to_bits() });
            }
            VT::StrInline | VT::StrSpan | VT::BytesInline | VT::BytesSpan => {
                mix(5);
                mix(hash_bytes(st.str_bytes(&u), 0x9e37_79b9_7f4a_7c15));
            }
            _ => {
                mix(6);
                mix(hash_bytes(
                    handle_to_json(u, st).as_bytes(),
                    0x517c_c1b7_2722_0a95,
                ));
            }
        }
    }
    acc
}

type GroupBucket = (Vec<VH>, Vec<VH>);

pub(super) fn eval_group_by_keys(
    args: &[VH],
    sq_specs: Option<&SqSpecs>,
    st: &mut VmStore<'_>,
    hooks: &JqRuntimeHooks<'_>,
) -> Result<VH, String> {
    let (rows, keys_arr) = (vh_to_arr(args[0], st)?, vh_to_arr(args[1], st)?);
    let (knames, sets) = sq_specs
        .and_then(|s| s.groups.get(as_i64(args[2], st).unwrap_or(0) as usize))
        .ok_or_else(|| String::from("invalid group spec slot"))?;
    let max_steps = hooks
        .sq_host
        .as_deref()
        .map_or(super::super::DEFAULT_MAX_STEPS, SqHostHook::max_steps);
    let mut work = 0u64;
    let mut tick = |n: u64| -> Result<(), String> {
        work = work.saturating_add(n);
        if work > max_steps {
            return Err(String::from("step budget exceeded"));
        }
        if (work & 63) == 0 && hooks.cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(String::from("cancelled"));
        }
        Ok(())
    };
    let mut row_keys = Vec::with_capacity(keys_arr.len());
    for kh in keys_arr {
        tick(1)?;
        let tup = vh_to_arr(kh, st)?;
        if tup
            .iter()
            .any(|&k| matches!(type_name_of(unwrap_val(k, st), st), "array" | "object"))
        {
            return Err(String::from("group by key must be a scalar value"));
        }
        row_keys.push(tup);
    }
    let (mut out, nbuckets) = (Vec::new(), rows.len().next_power_of_two().max(16));
    let mask = nbuckets - 1;
    for active in sets {
        let mut buckets: Vec<GroupBucket> = Vec::new();
        let mut index: Vec<Vec<usize>> = vec![Vec::new(); nbuckets];
        for (ri, &row) in rows.iter().enumerate() {
            tick(1)?;
            let kv: Vec<VH> = (0..knames.len())
                .map(|ki| {
                    if active.contains(&ki) {
                        row_keys
                            .get(ri)
                            .and_then(|t| t.get(ki))
                            .copied()
                            .unwrap_or(VH::ABSENT)
                    } else {
                        VH::NULL
                    }
                })
                .collect();
            let slot = (hash_group_key(&kv, st) as usize) & mask;
            let mut found = None;
            for &bi in &index[slot] {
                tick(1)?;
                if buckets[bi]
                    .0
                    .iter()
                    .zip(&kv)
                    .all(|(&a, &b)| sq_group_key_eq(a, b, st))
                {
                    found = Some(bi);
                    break;
                }
            }
            if let Some(p) = found {
                buckets[p].1.push(row);
            } else {
                index[slot].push(buckets.len());
                buckets.push((kv, vec![row]));
            }
        }
        if buckets.is_empty() && knames.is_empty() {
            buckets.push((Vec::new(), Vec::new()));
        }
        for (kv, brows) in buckets {
            let g_obj = make_obj(
                knames
                    .iter()
                    .enumerate()
                    .map(|(ki, kn)| (kn.clone(), VH::from_bool(!active.contains(&ki))))
                    .collect(),
                st,
            );
            let (ka, ra) = (st.alloc_array(kv), st.alloc_array(brows));
            out.push(obj!(st; "keys" => ka, "grouping" => g_obj, "rows" => ra));
        }
    }
    Ok(st.alloc_array(out))
}

fn extract_str_list(h: VH, st: &mut VmStore<'_>) -> Result<Vec<String>, String> {
    if let Some(s) = vh_str(h, st) {
        return Ok(vec![s]);
    }
    vh_to_arr(h, st)?
        .into_iter()
        .map(|v| vh_str(v, st).ok_or_else(|| String::from("expected string element")))
        .collect()
}

fn flatten_vh(items: &[VH], depth: usize, st: &mut VmStore<'_>, out: &mut Vec<VH>) {
    for &it in items {
        if depth > 0
            && !matches!(unwrap_val(it, st).tag(), VT::Null | VT::Absent)
            && let Ok(sub) = vh_to_arr(it, st)
        {
            flatten_vh(&sub, depth - 1, st, out);
        } else {
            out.push(it);
        }
    }
}

fn eval_wrangle(id: u16, args: &[VH], st: &mut VmStore<'_>) -> Result<VH, String> {
    let mut out = Vec::new();
    match id {
        Op::SQ_BI_UNSPARSIFY => {
            let (items, def_v) = (
                vh_to_arr(args[0], st)?,
                args.get(1).copied().unwrap_or(VH::NULL),
            );
            let (mut keys, mut parsed) = (Vec::new(), Vec::with_capacity(items.len()));
            for it in items {
                let es = vh_to_obj(it, st).ok();
                if let Some(ref e) = es {
                    for (k, _) in e {
                        if !keys.contains(k) {
                            keys.push(k.clone());
                        }
                    }
                }
                parsed.push((it, es));
            }
            for (orig, es) in parsed {
                out.push(match es {
                    Some(e) => make_obj(
                        keys.iter()
                            .map(|k| (k.clone(), find_entry(&e, k).unwrap_or(def_v)))
                            .collect(),
                        st,
                    ),
                    None => orig,
                });
            }
        }
        Op::SQ_BI_UNNEST => {
            let items = vh_to_arr(args[0], st).unwrap_or_else(|_| vec![args[0]]);
            let field =
                vh_str(args[1], st).ok_or_else(|| String::from("unnest field must be string"))?;
            for row in items {
                let Ok(es) = vh_to_obj(row, st) else { continue };
                let Some(fv) = find_entry(&es, &field).map(|v| unwrap_val(v, st)) else {
                    continue;
                };
                if matches!(fv.tag(), VT::Null | VT::Absent) {
                    continue;
                }
                if let Ok(elems) = vh_to_arr(fv, st) {
                    for el in elems {
                        let mut ne = es.clone();
                        upsert_entry(&mut ne, field.clone(), el);
                        out.push(make_obj(ne, st));
                    }
                } else {
                    out.push(row);
                }
            }
        }
        Op::SQ_BI_PIVOT => {
            let (items, id_keys) = (vh_to_arr(args[0], st)?, extract_str_list(args[1], st)?);
            let col_key =
                vh_str(args[2], st).ok_or_else(|| String::from("pivot col must be string"))?;
            let val_key =
                vh_str(args[3], st).ok_or_else(|| String::from("pivot val must be string"))?;
            type PivotGroups = Vec<(Vec<VH>, Vec<(String, VH)>)>;
            let (mut groups, mut cnames): (PivotGroups, Vec<String>) = (Vec::new(), Vec::new());
            for row in items {
                let ivals: Vec<VH> = id_keys
                    .iter()
                    .map(|k| vh_obj_get(row, k, st).unwrap_or(VH::NULL))
                    .collect();
                let cname = vh_obj_get(row, &col_key, st)
                    .and_then(|v| vh_display(v, st).ok())
                    .unwrap_or_default();
                if !cnames.contains(&cname) {
                    cnames.push(cname.clone());
                }
                let vval = vh_obj_get(row, &val_key, st).unwrap_or(VH::NULL);
                if let Some(p) = groups
                    .iter()
                    .position(|(g, _)| g.iter().zip(&ivals).all(|(&a, &b)| jq_equal(a, b, st)))
                {
                    upsert_entry(&mut groups[p].1, cname, vval);
                } else {
                    groups.push((ivals, vec![(cname, vval)]));
                }
            }
            for (ivals, es) in groups {
                out.push(make_obj(
                    id_keys
                        .iter()
                        .cloned()
                        .zip(ivals)
                        .chain(
                            cnames
                                .iter()
                                .map(|cn| (cn.clone(), find_entry(&es, cn).unwrap_or(VH::NULL))),
                        )
                        .collect(),
                    st,
                ));
            }
        }
        _ => {
            let (items, id_keys) = (vh_to_arr(args[0], st)?, extract_str_list(args[1], st)?);
            let var_n = args
                .get(2)
                .and_then(|&v| vh_str(v, st))
                .unwrap_or_else(|| String::from("variable"));
            let val_n = args
                .get(3)
                .and_then(|&v| vh_str(v, st))
                .unwrap_or_else(|| String::from("value"));
            for row in items {
                let Ok(es) = vh_to_obj(row, st) else { continue };
                for (k, v) in &es {
                    if id_keys.contains(k) {
                        continue;
                    }
                    let mut r: Vec<_> = id_keys
                        .iter()
                        .filter_map(|ik| find_entry(&es, ik).map(|iv| (ik.clone(), iv)))
                        .collect();
                    r.push((var_n.clone(), st.alloc_owned_str(k.as_bytes())));
                    r.push((val_n.clone(), *v));
                    out.push(make_obj(r, st));
                }
            }
        }
    }
    Ok(st.alloc_array(out))
}
