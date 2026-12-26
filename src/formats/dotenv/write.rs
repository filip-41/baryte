//! Streaming Dotenv `FormatWriter` emitting flat `KEY=VALUE\n` lines with optional key sorting,
//! ASCII escaping, and style-preserving quoting.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::parse::is_valid_key;
use crate::model::NodeKind;
use crate::model::cst::helpers::{
    decode_tape_str, define_config_writer, finish_buf_write, format_kv_tape_scalar, is_hws,
};
use crate::model::facts::{FactMask, FactStyle};
use crate::model::format::FormatId;
use crate::model::write::{
    WriteError, emit_comments_with, present_facts, write_quoted_escaped_str,
};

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
        emit_comments_with(tape, facts, 0, b"# ", &[b"#"], false, |_| {}, &mut buf);
        for (k, ki, vi, v) in entries {
            if !is_valid_key(&k) {
                return Err(WriteError::UnsupportedValue("invalid Dotenv key"));
            }
            emit_comments_with(tape, facts, ki, b"# ", &[b"#"], false, |_| {}, &mut buf);
            buf.extend_from_slice(k.as_bytes());
            buf.push(b'=');
            buf.extend_from_slice(&v);
            emit_comments_with(tape, facts, vi, b"# ", &[b"#"], true, |_| {}, &mut buf);
            buf.push(b'\n');
        }
        finish_buf_write(&buf, out, &mut w.bytes_written, dropped)
    }
);
