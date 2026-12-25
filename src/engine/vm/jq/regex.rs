//! Linear-time jq `_match_impl` regex execution and Oniguruma-to-automata pattern translation.

use alloc::string::String;
#[cfg(feature = "engine-peg")]
use alloc::{vec, vec::Vec};
#[cfg(feature = "engine-peg")]
use core::fmt::Write as _;

#[cfg(feature = "engine-peg")]
use crate::engine::auto::regex::RegexOptions;

use super::super::store::VmStore;
use super::super::value::ValueHandle as VH;
#[cfg(feature = "engine-peg")]
use super::super::value::ValueTag as VT;
use super::builtins::BuiltinEnv;
#[cfg(feature = "engine-peg")]
use super::{err_val, is_truthy};

#[cfg(feature = "engine-peg")]
fn alloc_match_obj(store: &mut VmStore<'_>, fields: [(&[u8], VH); 4]) -> VH {
    let entries = fields
        .into_iter()
        .map(|(k, v)| (store.alloc_owned_str(k), v))
        .collect();
    store.alloc_object(entries)
}

#[cfg(feature = "engine-peg")]
pub(super) fn eval_match_impl(
    input: VH,
    re_h: VH,
    flags_h: VH,
    is_test_h: VH,
    store: &mut VmStore<'_>,
    env: &mut BuiltinEnv<'_>,
) -> Result<VH, String> {
    let hay = String::from(
        store
            .str_ref(&input)
            .ok_or_else(|| err_val(input, store, "cannot be matched, as it is not a string"))?,
    );
    let pat = store
        .str_ref(&re_h)
        .ok_or_else(|| err_val(re_h, store, "is not a string"))?;
    let flags = if matches!(flags_h.tag(), VT::Null | VT::Absent) {
        ""
    } else {
        store
            .str_ref(&flags_h)
            .ok_or_else(|| err_val(flags_h, store, "is not a string"))?
    };
    let is_test = is_truthy(is_test_h, store);
    let (mut global, mut ignore_empty, mut ci, mut dot_all, mut extended) =
        (false, false, false, false, false);
    for ch in flags.chars() {
        match ch {
            'g' => global = true,
            'n' => ignore_empty = true,
            'i' => ci = true,
            'm' | 'p' => dot_all = true,
            'x' => extended = true,
            's' | 'l' => {}
            _ => return Err(alloc::format!("{flags} is not a valid modifier string")),
        }
    }
    let translated = translate_onig_pattern(pat, extended);
    let opts = RegexOptions {
        unicode: true,
        case_insensitive: ci,
        multi_line: false,
        dot_matches_new_line: dot_all,
        ..RegexOptions::default()
    };
    let regex = env
        .regex_cache
        .get_or_compile(&translated, &opts)
        .map_err(|e| alloc::format!("regex compile error: {e}"))?;
    if is_test && !ignore_empty {
        return Ok(VH::from_bool(
            regex.is_match(hay.as_bytes(), env.regex_scratch),
        ));
    }
    let (hb, is_ascii) = (hay.as_bytes(), hay.is_ascii());
    let limits = env.limits;
    let b2c = if is_ascii {
        Vec::new()
    } else {
        if limits.max_mem_bytes > 0
            && hb.len().saturating_mul(size_of::<usize>()) > limits.max_mem_bytes
        {
            return Err(String::from("match result exceeds memory limit"));
        }
        let (mut tbl, mut ci_idx) = (vec![0usize; hb.len() + 1], 0usize);
        for (bi, ch) in hay.char_indices() {
            tbl[bi] = ci_idx;
            ci_idx += 1;
            tbl[bi + 1..bi + ch.len_utf8()].fill(ci_idx);
        }
        tbl[hb.len()] = ci_idx;
        tbl
    };
    let to_char = |bi: usize| if is_ascii { bi } else { b2c[bi] };
    let max_objs = limits.elem_limit(128);
    let (mut matches, mut pos, mut caps) = (Vec::new(), 0usize, Vec::new());
    let (mut work, mut objs) = (0usize, 0usize);
    while pos <= hb.len()
        && regex.captures_at(hb, pos, false, env.regex_scratch, &mut caps)
        && let Some(&Some((ms, me))) = caps.first()
    {
        limits.check_work(&mut work, "match work budget exceeded")?;
        let is_empty = ms == me;
        if !(ignore_empty && is_empty) {
            if is_test {
                return Ok(VH::from_bool(true));
            }
            objs = objs.saturating_add(caps.len().max(1));
            if objs > max_objs
                || (limits.max_mem_bytes > 0
                    && store.estimated_owned_bytes() > limits.max_mem_bytes)
            {
                return Err(String::from("match result exceeds memory limit"));
            }
            let (cs, ce) = (to_char(ms), to_char(me));
            let m_str = store.alloc_owned_str(&hb[ms..me]);
            let mut cap_hs = Vec::with_capacity(caps.len().saturating_sub(1));
            for (gi, sp) in caps.iter().enumerate().skip(1) {
                limits.check_work(&mut work, "match work budget exceeded")?;
                let (oh, lh, sh) = match *sp {
                    Some((gs, ge)) => {
                        let (gcs, gce) = (to_char(gs), to_char(ge));
                        (
                            VH::from_i64(gcs as i64),
                            VH::from_i64((gce - gcs) as i64),
                            store.alloc_owned_str(&hb[gs..ge]),
                        )
                    }
                    None => (VH::from_i64(-1), VH::from_i64(0), VH::NULL),
                };
                let nh = regex
                    .group_name(gi)
                    .map_or(VH::NULL, |g| store.alloc_owned_str(g.as_bytes()));
                cap_hs.push(alloc_match_obj(
                    store,
                    [
                        (b"offset", oh),
                        (b"length", lh),
                        (b"string", sh),
                        (b"name", nh),
                    ],
                ));
            }
            let ca = store.alloc_array(cap_hs);
            matches.push(alloc_match_obj(
                store,
                [
                    (b"offset", VH::from_i64(cs as i64)),
                    (b"length", VH::from_i64((ce - cs) as i64)),
                    (b"string", m_str),
                    (b"captures", ca),
                ],
            ));
        }
        if !global {
            break;
        }
        pos = if is_empty {
            if me >= hb.len() {
                break;
            }
            me + hay[me..].chars().next().map_or(1, char::len_utf8)
        } else {
            me
        };
    }
    Ok(if is_test {
        VH::from_bool(false)
    } else {
        store.alloc_array(matches)
    })
}

#[cfg(feature = "engine-peg")]
fn translate_onig_pattern(pat: &str, extended: bool) -> String {
    let mut out = String::with_capacity(pat.len() + 8);
    if extended {
        out.push_str("(?x)");
    }
    let b = pat.as_bytes();
    let (mut i, mut depth, mut first) = (0usize, 0usize, false);
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            first = false;
            match b[i + 1] {
                b'R' if depth == 0 => {
                    out.push_str("(?:\\r\\n|[\\n\\x0B\\x0C\\r\\u{0085}\\u{2028}\\u{2029}])");
                    i += 2;
                    continue;
                }
                b'h' => {
                    out.push_str(if depth > 0 {
                        "0-9A-Fa-f"
                    } else {
                        "[0-9A-Fa-f]"
                    });
                    i += 2;
                    continue;
                }
                b'H' => {
                    out.push_str("[^0-9A-Fa-f]");
                    i += 2;
                    continue;
                }
                b'p' | b'P'
                    if pat[i + 2..].starts_with('{')
                        && let Some(rel) = pat[i + 3..].find('}') =>
                {
                    let (neg, raw) = (b[i + 1] == b'P', &pat[i + 3..i + 3 + rel]);
                    let (en, prop) = raw.strip_prefix('^').map_or((neg, raw), |p| (!neg, p));
                    match (en, prop) {
                        (false, "Word") => out.push_str("\\w"),
                        (true, "Word") => out.push_str("\\W"),
                        (false, "In_Basic_Latin") => out.push_str("[\\x00-\\x7F]"),
                        (true, "In_Basic_Latin") => out.push_str("[^\\x00-\\x7F]"),
                        (false, "ASCII_Hex_Digit") => out.push_str("[0-9A-Fa-f]"),
                        (true, "ASCII_Hex_Digit") => out.push_str("[^0-9A-Fa-f]"),
                        _ => {
                            let _ = write!(out, "\\{}{{{prop}}}", if en { 'P' } else { 'p' });
                        }
                    }
                    i += 4 + rel;
                    continue;
                }
                _ => {
                    out.push('\\');
                    let ch = pat[i + 1..].chars().next().unwrap();
                    out.push(ch);
                    i += 1 + ch.len_utf8();
                    continue;
                }
            }
        }
        if depth > 0 {
            if b[i] == b'['
                && b.get(i + 1) == Some(&b':')
                && let Some(end) = pat[i + 2..].find(":]")
            {
                out.push_str(&pat[i..i + 4 + end]);
                (i, first) = (i + 4 + end, false);
                continue;
            }
            if b[i] == b'[' {
                (depth, first) = (depth + 1, true);
            } else if b[i] == b']' && !first {
                depth -= 1;
            } else if !(first && b[i] == b'^') {
                first = false;
            }
        } else if b[i] == b'[' {
            (depth, first) = (1, true);
        }
        let ch = pat[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[cfg(not(feature = "engine-peg"))]
pub(super) fn eval_match_impl(
    _: VH,
    _: VH,
    _: VH,
    _: VH,
    _: &mut VmStore<'_>,
    _: &mut BuiltinEnv<'_>,
) -> Result<VH, String> {
    Err(String::from(
        "regex builtins require the `engine-peg` crate feature",
    ))
}
