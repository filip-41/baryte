//! Streaming Dotenv `FormatWriter` emitting flat `KEY=VALUE\n` lines with optional key sorting,
//! ASCII escaping, and style-preserving quoting.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::parse::is_valid_key;
use crate::model::cst::helpers::{
    decode_tape_str, define_config_writer, finish_buf_write, format_kv_tape_scalar, is_hws,
};
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{WriteError, present_facts, write_quoted_escaped_str};
use crate::model::{NodeKind, TreeTape};

pub(crate) fn is_safe_bare_value(s: &str, ascii: bool) -> bool {
    let b = s.as_bytes();
    b.is_empty()
        || (!is_hws(b[0])
            && !is_hws(b[b.len() - 1])
            && !matches!(b[0], b'"' | b'\'' | b'`' | b'#')
            && !b.iter().enumerate().any(|(i, &c)| {
                c < 0x20
                    || c == 0x7F
                    || (ascii && c >= 0x80)
                    || (c == b'#' && i > 0 && is_hws(b[i - 1]))
            }))
}

pub(crate) fn can_literal_quote(s: &str, quote: u8, ascii: bool) -> bool {
    s.bytes()
        .all(|ch| ch != quote && ch != 0x7F && !(ascii && ch >= 0x80))
}

fn fmt_str(s: &str, st: Option<FactStyle>, ascii: bool, out: &mut Vec<u8>) {
    if st == Some(FactStyle::Single) && can_literal_quote(s, b'\'', ascii) {
        out.push(b'\'');
        out.extend_from_slice(s.as_bytes());
        out.push(b'\'');
    } else if st == Some(FactStyle::Literal) && can_literal_quote(s, b'`', ascii) {
        out.push(b'`');
        out.extend_from_slice(s.as_bytes());
        out.push(b'`');
    } else if st != Some(FactStyle::Double) && is_safe_bare_value(s, ascii) {
        out.extend_from_slice(s.as_bytes());
    } else {
        write_quoted_escaped_str(s.as_bytes(), b'"', ascii, out);
    }
}

fn push_dotenv_comment_line(line: &[u8], force_hash: bool, out: &mut Vec<u8>) {
    if force_hash || !line.starts_with(b"#") {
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

fn emit_dotenv_comments(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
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
                push_dotenv_comment_line(line, li > 0, out);
                out.push(b'\n');
            }
        }
    }
}

fn emit_dotenv_inline_comments(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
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
                    push_dotenv_comment_line(line, li > 0, out);
                    first = false;
                } else {
                    out.push(b'\n');
                    push_dotenv_comment_line(line, li > 0, out);
                }
            }
        }
    }
}

define_config_writer!(
    DotenvWriter,
    FormatId::Dotenv,
    false,
    true,
    |w: &mut DotenvWriter, tape, facts, out| {
        let nodes = tape.nodes();
        if nodes.first().and_then(|n| n.kind()) != Some(NodeKind::Object) {
            return Err(WriteError::UnsupportedValue("root must be an object"));
        }
        let dropped = present_facts(tape, facts) - FactMask::STYLE.union(FactMask::COMMENT);
        let ascii = w.opts.ascii;
        let (mut sc, mut entries, end, mut ki) = (
            Vec::new(),
            Vec::new(),
            (nodes[0].n() as usize).min(nodes.len()),
            1usize,
        );
        while ki < end {
            let vi = tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            let k = decode_tape_str(tape, ki, &mut sc)?;
            let v = format_kv_tape_scalar(tape, facts, vi, true, false, &mut sc, |s, st, o| {
                fmt_str(s, st, ascii, o);
            })?;
            entries.push((k, ki, vi, v));
            ki = tape.next_sibling(vi);
        }
        if w.opts.sort_keys {
            entries.sort_by(|a, b| a.0.cmp(&b.0));
        }
        let mut buf = Vec::new();
        emit_dotenv_comments(tape, facts, 0, &mut buf);
        for (k, ki, vi, v) in entries {
            if !is_valid_key(&k) {
                return Err(WriteError::UnsupportedValue("invalid Dotenv key"));
            }
            emit_dotenv_comments(tape, facts, ki, &mut buf);
            buf.extend_from_slice(k.as_bytes());
            buf.push(b'=');
            buf.extend_from_slice(&v);
            emit_dotenv_inline_comments(tape, facts, vi, &mut buf);
            buf.push(b'\n');
        }
        finish_buf_write(&buf, out, &mut w.bytes_written, dropped)
    }
);
