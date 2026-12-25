//! Streaming INI `FormatWriter` emitting top-level scalars followed by `[section]` blocks.

#![forbid(unsafe_code)]

use alloc::{string::String, vec, vec::Vec};

use super::parse::is_ini_number;
use crate::model::NodeKind;
use crate::model::TreeTape;
use crate::model::cst::helpers::{
    LINEAR_NAME_LIMIT, NameIndex, decode_tape_str, define_config_writer, finish_buf_write,
    format_kv_tape_scalar, is_hws,
};
use crate::model::cst::tree::token_flags as TF;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    WriteError, present_facts, write_f64_json_bytes, write_quoted_escaped_str,
};

pub(crate) fn is_valid_ini_name(name: &str, is_section: bool) -> bool {
    let b = name.as_bytes();
    !b.is_empty()
        && !is_hws(b[0])
        && !is_hws(b[b.len() - 1])
        && (is_section
            || (!matches!(b[0], b'[' | b'#' | b';') && !b.starts_with(&[0xEF, 0xBB, 0xBF])))
        && b.iter().all(|&c| {
            !(c < 0x20 && c != b'\t' || c == 0x7F)
                && if is_section {
                    c != b']'
                } else {
                    !matches!(c, b'=' | b':')
                }
        })
}

pub(crate) fn fmt_ini_f64_body(f: f64) -> Option<Vec<u8>> {
    if !f.is_finite() {
        return None;
    }
    let mut o = Vec::new();
    write_f64_json_bytes(f, &mut o);
    if o == b"-0" {
        o.remove(0);
    }
    Some(o)
}

pub(crate) fn fmt_ini_str_body(s: &str, style: Option<FactStyle>, ascii: bool) -> (u8, Vec<u8>) {
    let b = s.as_bytes();
    let can_sq = b.iter().all(|&c| {
        !(matches!(c, b'\'' | b'\r' | b'\n' | 0x7F)
            || (c < 0x20 && c != b'\t')
            || (ascii && c >= 0x80))
    });
    let need_q = !b.is_empty()
        && (is_hws(b[0])
            || is_hws(b[b.len() - 1])
            || matches!(b[0], b'"' | b'\'')
            || b.iter().any(|&c| {
                c < 0x20
                    || c == 0x7F
                    || matches!(c, b'#' | b';' | b'"' | b'\'' | b'\\')
                    || (ascii && c >= 0x80)
            })
            || matches!(s, "true" | "false")
            || is_ini_number(b).is_some());
    let mut o = Vec::with_capacity(b.len() + 2);
    if style == Some(FactStyle::Single) && can_sq {
        o.push(b'\'');
        o.extend_from_slice(b);
        o.push(b'\'');
        (TF::SINGLE_QUOTED, o)
    } else if style == Some(FactStyle::Double) || need_q {
        write_quoted_escaped_str(b, b'"', ascii, &mut o);
        (TF::DOUBLE_QUOTED, o)
    } else {
        o.extend_from_slice(b);
        (0, o)
    }
}

fn push_ini_comment_line(line: &[u8], force_prefix: bool, out: &mut Vec<u8>) {
    if force_prefix || !line.starts_with(b"#") && !line.starts_with(b";") {
        out.extend_from_slice(b"# ");
    }
    for &b in line {
        out.push(if (b < 0x20 && b != b'\t') || b == 0x7F {
            b' '
        } else {
            b
        });
    }
}

fn emit_ini_comments(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
    ind: &[u8],
    out: &mut Vec<u8>,
) {
    let Some(f) = facts else { return };
    let Ok(ni) = u32::try_from(idx) else { return };
    let src = tape.src();
    for e in f.facts_for(ni) {
        if let FactKind::Comment(sp) = e.kind
            && let Some(raw) = f.resolve_span(sp, src)
            && !raw.is_empty()
        {
            for (li, line) in raw.split(|&b| b == b'\n').enumerate() {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                out.extend_from_slice(ind);
                push_ini_comment_line(line, li > 0, out);
                out.push(b'\n');
            }
        }
    }
}

fn emit_ini_inline_comments(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
    ind: &[u8],
    out: &mut Vec<u8>,
) {
    let Some(f) = facts else { return };
    let Ok(ni) = u32::try_from(idx) else { return };
    let src = tape.src();
    let mut first = true;
    for e in f.facts_for(ni) {
        if let FactKind::Comment(sp) = e.kind
            && let Some(raw) = f.resolve_span(sp, src)
            && !raw.is_empty()
        {
            for (li, line) in raw.split(|&b| b == b'\n').enumerate() {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                if first {
                    out.push(b' ');
                    push_ini_comment_line(line, li > 0, out);
                    first = false;
                } else {
                    out.push(b'\n');
                    out.extend_from_slice(ind);
                    push_ini_comment_line(line, li > 0, out);
                }
            }
        }
    }
}

define_config_writer!(
    IniWriter,
    FormatId::Ini,
    true,
    true,
    |w: &mut IniWriter, tape, facts, out| {
        let nodes = tape.nodes();
        if nodes.first().and_then(|n| n.kind()) != Some(NodeKind::Object) {
            return Err(WriteError::UnsupportedValue("INI root must be an object"));
        }
        let dropped = present_facts(tape, facts) - FactMask::STYLE.union(FactMask::COMMENT);
        type IniEntry = (String, usize, usize, Vec<u8>);
        let (ascii, mut sc, mut scalars, mut secs, end, mut ki) = (
            w.opts.ascii,
            Vec::new(),
            Vec::<IniEntry>::new(),
            Vec::<(String, usize, usize, Vec<IniEntry>)>::new(),
            (nodes[0].n() as usize).min(nodes.len()),
            1usize,
        );
        let fmt_v = |vn: usize, sc: &mut Vec<u8>| {
            format_kv_tape_scalar(tape, facts, vn, false, true, sc, |s, st, o| {
                o.extend_from_slice(&fmt_ini_str_body(s, st, ascii).1);
            })
        };
        while ki < end {
            let vi = tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            let k = decode_tape_str(tape, ki, &mut sc)?;
            if nodes[vi].kind() == Some(NodeKind::Object) {
                let (se, mut ski, mut es) = (
                    vi.saturating_add(nodes[vi].n() as usize).min(nodes.len()),
                    vi + 1,
                    Vec::new(),
                );
                while ski < se {
                    let svi = tape.next_sibling(ski);
                    if svi >= se {
                        break;
                    }
                    es.push((
                        decode_tape_str(tape, ski, &mut sc)?,
                        ski,
                        svi,
                        fmt_v(svi, &mut sc)?,
                    ));
                    ski = tape.next_sibling(svi);
                }
                secs.push((k, ki, vi, es));
            } else {
                scalars.push((k, ki, vi, fmt_v(vi, &mut sc)?));
            }
            ki = tape.next_sibling(vi);
        }
        let mut sec_idx: Option<NameIndex> = None;
        for (i, (sn, _, _, es)) in secs.iter().enumerate() {
            if !is_valid_ini_name(sn, true)
                || es.iter().any(|(ek, _, _, _)| !is_valid_ini_name(ek, false))
            {
                return Err(WriteError::UnsupportedValue(
                    "invalid or colliding INI key/section",
                ));
            }
            let dup = match &sec_idx {
                Some(ni) => ni
                    .find(sn.as_bytes(), |j| secs[j as usize].0.as_bytes())
                    .is_some(),
                None => secs[..i].iter().any(|(p, _, _, _)| p == sn),
            };
            if dup {
                return Err(WriteError::UnsupportedValue(
                    "invalid or colliding INI key/section",
                ));
            }
            if let Some(ref mut ni) = sec_idx {
                if (i + 1) * 2 > ni.len() {
                    *ni = NameIndex::build(0, i + 1, |j| secs[j as usize].0.as_bytes());
                } else {
                    ni.insert_slot(i as u32, sn.as_bytes());
                }
            } else if i + 1 > LINEAR_NAME_LIMIT {
                sec_idx = Some(NameIndex::build(0, i + 1, |j| {
                    secs[j as usize].0.as_bytes()
                }));
            }
        }
        let bad_g = scalars.iter().any(|(k, _, _, _)| {
            !is_valid_ini_name(k, false)
                || match &sec_idx {
                    Some(ni) => ni
                        .find(k.as_bytes(), |j| secs[j as usize].0.as_bytes())
                        .is_some(),
                    None => secs.iter().any(|(s, _, _, _)| s == k),
                }
        });
        if bad_g {
            return Err(WriteError::UnsupportedValue(
                "invalid or colliding INI key/section",
            ));
        }
        if w.opts.sort_keys {
            scalars.sort_by(|a, b| a.0.cmp(&b.0));
            secs.sort_by(|a, b| a.0.cmp(&b.0));
        }
        let sec_ind = if w.opts.compact {
            Vec::new()
        } else if w.opts.tab {
            vec![b'\t']
        } else {
            vec![b' '; usize::from(w.opts.indent)]
        };
        let mut buf = Vec::new();
        emit_ini_comments(tape, facts, 0, &[], &mut buf);
        let emit_kv = |buf: &mut Vec<u8>, ind: &[u8], k: &str, ki: usize, vi: usize, v: &[u8]| {
            emit_ini_comments(tape, facts, ki, ind, buf);
            buf.extend_from_slice(ind);
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(if v.is_empty() { b" =" } else { b" = " });
            buf.extend_from_slice(v);
            emit_ini_inline_comments(tape, facts, vi, ind, buf);
            buf.push(b'\n');
        };
        for (k, ki, vi, v) in &scalars {
            emit_kv(&mut buf, &[], k, *ki, *vi, v);
        }
        for (sn, ski, svi, mut es) in secs {
            if !buf.is_empty() {
                buf.push(b'\n');
            }
            emit_ini_comments(tape, facts, ski, &[], &mut buf);
            emit_ini_comments(tape, facts, svi, &[], &mut buf);
            buf.push(b'[');
            buf.extend_from_slice(sn.as_bytes());
            buf.extend_from_slice(b"]\n");
            if w.opts.sort_keys {
                es.sort_by(|a, b| a.0.cmp(&b.0));
            }
            for (ek, eki, evi, ev) in &es {
                emit_kv(&mut buf, &sec_ind, ek, *eki, *evi, ev);
            }
        }
        finish_buf_write(&buf, out, &mut w.bytes_written, dropped)
    }
);
