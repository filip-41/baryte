//! Streaming Lua 5.4 `FormatWriter` supporting compact/pretty/tab indentation, key sorting,
//! ASCII `\u{...}` escaping, long bracket strings, and non-finite floats.

#![forbid(unsafe_code)]

use alloc::{string::String, vec, vec::Vec};

use super::parse::{FLAG_LONG_STR, is_valid_ident};
use crate::model::cst::helpers::{
    decode_tape_str, define_config_writer, finish_buf_write, push_write_indent, tape_style_of,
};
use crate::model::cst::tree::token_flags as TF;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    WriteError, WriteOptions, present_facts, write_f64_json_bytes, write_i64_bytes, write_u64_bytes,
};
use crate::model::{NodeKind, TreeTape};

pub(crate) fn format_lua_float(f: f64, out: &mut Vec<u8>) {
    if f.is_nan() {
        out.extend_from_slice(b"0/0");
    } else if f.is_infinite() {
        out.extend_from_slice(if f.is_sign_negative() {
            b"-math.huge"
        } else {
            b"math.huge"
        });
    } else {
        write_f64_json_bytes(f, out);
    }
}

fn min_long_eq(s: &[u8]) -> usize {
    let cap = s.iter().filter(|&&b| b == b']').count();
    if cap == 0 {
        return 0;
    }
    let (mut used, mut i) = (vec![false; cap], 0usize);
    while i < s.len() {
        if s[i] == b']' {
            let mut j = i + 1;
            while j < s.len() && s[j] == b'=' {
                j += 1;
            }
            let eq = j - (i + 1);
            if (j == s.len() || s[j] == b']') && eq < used.len() {
                used[eq] = true;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    used.iter().position(|&u| !u).unwrap_or(cap)
}

/// Emits a Lua string literal in `style` (double, single, or long bracket) and returns CST flags.
pub(crate) fn emit_lua_string_bytes(
    s: &str,
    style: FactStyle,
    ascii: bool,
    out: &mut Vec<u8>,
) -> u8 {
    let raw = s.as_bytes();
    if style == FactStyle::Literal
        && !ascii
        && !raw
            .iter()
            .any(|&b| b == b'\r' || b < 0x09 || (b > 0x0D && b < 0x20) || b == 0x7F)
    {
        let eq = min_long_eq(raw);
        out.push(b'[');
        out.resize(out.len() + eq, b'=');
        out.push(b'[');
        if raw.first() == Some(&b'\n') {
            out.push(b'\n');
        }
        out.extend_from_slice(raw);
        out.push(b']');
        out.resize(out.len() + eq, b'=');
        out.push(b']');
        return FLAG_LONG_STR;
    }
    let q = if style == FactStyle::Single {
        b'\''
    } else {
        b'"'
    };
    out.push(q);
    const H: &[u8; 16] = b"0123456789abcdef";
    for ch in s.chars() {
        let cp = ch as u32;
        if cp >= 0x80 {
            if ascii {
                out.extend_from_slice(b"\\u{");
                let (mut digs, mut dn, mut v) = ([0u8; 8], 0, cp);
                while v > 0 || dn == 0 {
                    (digs[dn], v, dn) = (H[(v & 0xF) as usize], v >> 4, dn + 1);
                }
                for &d in digs[..dn].iter().rev() {
                    out.push(d);
                }
                out.push(b'}');
            } else {
                let mut cbuf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
            }
            continue;
        }
        let esc: Option<&[u8]> = match ch {
            '\\' => Some(b"\\\\"),
            '\n' => Some(b"\\n"),
            '\r' => Some(b"\\r"),
            '\t' => Some(b"\\t"),
            '\x07' => Some(b"\\a"),
            '\x08' => Some(b"\\b"),
            '\x0C' => Some(b"\\f"),
            '\x0B' => Some(b"\\v"),
            '"' if q == b'"' => Some(b"\\\""),
            '\'' if q == b'\'' => Some(b"\\'"),
            _ => None,
        };
        if let Some(e) = esc {
            out.extend_from_slice(e);
        } else if cp < 0x20 || cp == 0x7F {
            out.extend_from_slice(&[b'\\', b'x', H[(cp >> 4) as usize], H[(cp & 0xF) as usize]]);
        } else {
            out.push(cp as u8);
        }
    }
    out.push(q);
    if q == b'\'' {
        TF::SINGLE_QUOTED
    } else {
        TF::DOUBLE_QUOTED
    }
}

fn emit_lua_comments(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
    depth: usize,
    opts: &WriteOptions,
    compact: bool,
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
            if compact {
                let body = raw.strip_prefix(b"--").unwrap_or(raw);
                let eq = min_long_eq(body);
                out.extend_from_slice(b"--[");
                out.resize(out.len() + eq, b'=');
                out.push(b'[');
                for &b in body {
                    out.push(if b == 0 { b' ' } else { b });
                }
                out.push(b']');
                out.resize(out.len() + eq, b'=');
                out.extend_from_slice(b"] ");
            } else {
                for (li, line) in raw.split(|&b| b == b'\n').enumerate() {
                    let line = line.strip_suffix(b"\r").unwrap_or(line);
                    push_write_indent(out, depth, opts, 0);
                    if li > 0 || !line.starts_with(b"--") {
                        out.extend_from_slice(b"-- ");
                    }
                    for &b in line {
                        out.push(if (b < 0x20 && b != b'\t') || b == 0x7F {
                            b' '
                        } else {
                            b
                        });
                    }
                    out.push(b'\n');
                }
            }
        }
    }
}

fn write_tape_lua(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: &WriteOptions,
    compact: bool,
) -> Result<Vec<u8>, WriteError> {
    enum Frame {
        Arr(usize, usize, usize),
        Obj(Vec<(String, usize, usize)>, usize),
    }
    let nodes = tape.nodes();
    if nodes.is_empty() {
        return Err(WriteError::UnsupportedValue("empty tape"));
    }
    let mut buf = Vec::new();
    emit_lua_comments(tape, facts, 0, 0, opts, compact, &mut buf);
    buf.extend_from_slice(b"return ");
    let (mut scratch, mut stack, mut emit_idx) = (Vec::new(), Vec::<Frame>::new(), Some(0usize));
    loop {
        if let Some(idx) = emit_idx.take() {
            let n = nodes[idx];
            match n.kind() {
                Some(NodeKind::Null) => buf.extend_from_slice(b"nil"),
                Some(NodeKind::True) => buf.extend_from_slice(b"true"),
                Some(NodeKind::False) => buf.extend_from_slice(b"false"),
                Some(NodeKind::Int) => write_i64_bytes(n.lo() as i64, &mut buf),
                Some(NodeKind::Uint) => write_u64_bytes(n.lo(), &mut buf),
                Some(NodeKind::Float) => format_lua_float(f64::from_bits(n.lo()), &mut buf),
                Some(NodeKind::Number) => buf.extend_from_slice(tape.raw_bytes(n).unwrap_or(&[])),
                Some(NodeKind::String) => {
                    let st = tape_style_of(facts, idx).unwrap_or(FactStyle::Double);
                    emit_lua_string_bytes(
                        &decode_tape_str(tape, idx, &mut scratch)?,
                        st,
                        opts.ascii,
                        &mut buf,
                    );
                }
                Some(NodeKind::Array) => {
                    let end = idx.saturating_add(n.n() as usize).min(nodes.len());
                    if idx + 1 >= end {
                        buf.extend_from_slice(b"{}");
                    } else {
                        buf.extend_from_slice(if compact { b"{" } else { b"{\n" });
                        stack.push(Frame::Arr(idx + 1, end, 0));
                    }
                }
                Some(NodeKind::Object) => {
                    let (end, mut cur, mut es) = (
                        idx.saturating_add(n.n() as usize).min(nodes.len()),
                        idx + 1,
                        Vec::new(),
                    );
                    while cur < end {
                        let vi = tape.next_sibling(cur);
                        if vi >= end {
                            break;
                        }
                        es.push((decode_tape_str(tape, cur, &mut scratch)?, cur, vi));
                        cur = tape.next_sibling(vi);
                    }
                    if es.is_empty() {
                        buf.extend_from_slice(b"{}");
                    } else {
                        if opts.sort_keys {
                            es.sort_by(|a, b| a.0.cmp(&b.0));
                        }
                        buf.extend_from_slice(if compact { b"{" } else { b"{\n" });
                        stack.push(Frame::Obj(es, 0));
                    }
                }
                _ => {
                    return Err(WriteError::UnsupportedValue(
                        "Lua cannot spell bytes/markup",
                    ));
                }
            }
        }
        let depth = stack.len();
        match stack.last_mut() {
            None => break,
            Some(Frame::Arr(cur, end, pos)) if *cur < *end => {
                if *pos > 0 {
                    buf.extend_from_slice(if compact { b"," } else { b",\n" });
                }
                let next = *cur;
                emit_lua_comments(tape, facts, next, depth, opts, compact, &mut buf);
                if !compact {
                    push_write_indent(&mut buf, depth, opts, 0);
                }
                (*cur, *pos, emit_idx) = (tape.next_sibling(next), *pos + 1, Some(next));
            }
            Some(Frame::Obj(es, pos)) if *pos < es.len() => {
                if *pos > 0 {
                    buf.extend_from_slice(if compact { b"," } else { b",\n" });
                }
                let (ref k, ki, vi) = es[*pos];
                emit_lua_comments(tape, facts, ki, depth, opts, compact, &mut buf);
                emit_lua_comments(tape, facts, vi, depth, opts, compact, &mut buf);
                if !compact {
                    push_write_indent(&mut buf, depth, opts, 0);
                }
                if is_valid_ident(k) {
                    buf.extend_from_slice(k.as_bytes());
                } else {
                    buf.push(b'[');
                    emit_lua_string_bytes(k, FactStyle::Double, opts.ascii, &mut buf);
                    buf.push(b']');
                }
                buf.extend_from_slice(if compact { b"=" } else { b" = " });
                (*pos, emit_idx) = (*pos + 1, Some(vi));
            }
            _ => {
                stack.pop();
                if !compact {
                    buf.push(b'\n');
                    push_write_indent(&mut buf, stack.len(), opts, 0);
                }
                buf.push(b'}');
            }
        }
    }
    buf.push(b'\n');
    Ok(buf)
}

define_config_writer!(
    LuaWriter,
    FormatId::Lua,
    true,
    false,
    |w: &mut LuaWriter, tape, facts, out| {
        let compact = w.opts.compact || (w.opts.indent == 0 && !w.opts.tab);
        let dropped = present_facts(tape, facts) - FactMask::STYLE.union(FactMask::COMMENT);
        let buf = write_tape_lua(tape, facts, &w.opts, compact)?;
        finish_buf_write(&buf, out, &mut w.bytes_written, dropped)
    }
);
