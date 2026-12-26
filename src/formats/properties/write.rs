//! Streaming Java `.properties` `FormatWriter` emitting `key=value\n` lines with proper
//! Java `.properties` escaping, key sorting, and optional ASCII `\uXXXX` escaping.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::model::NodeKind;
use crate::model::cst::helpers::{
    decode_tape_str, define_config_writer, finish_buf_write, format_kv_tape_scalar, write_u_escape,
};
use crate::model::facts::FactMask;
use crate::model::format::FormatId;
use crate::model::write::{WriteError, emit_comments_with, present_facts};

/// Escapes a Java `.properties` key (`is_key = true`) or value (`is_key = false`) into `out`.
pub(crate) fn escape_prop_bytes(s: &str, is_key: bool, ascii: bool, out: &mut Vec<u8>) {
    let mut lead = true;
    for (idx, ch) in s.char_indices() {
        let cp = ch as u32;
        if cp >= 0x80 {
            lead = false;
            if ascii {
                for u in ch.encode_utf16(&mut [0u16; 2]) {
                    write_u_escape(u32::from(*u), false, out);
                }
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
            continue;
        }
        if ch == ' ' {
            out.extend_from_slice(if is_key || lead { b"\\ " } else { b" " });
            continue;
        }
        lead = false;
        match ch {
            '\\' => out.extend_from_slice(b"\\\\"),
            '\t' => out.extend_from_slice(b"\\t"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\x0C' => out.extend_from_slice(b"\\f"),
            '=' | ':' if is_key => out.extend_from_slice(&[b'\\', cp as u8]),
            '#' | '!' if is_key && idx == 0 => out.extend_from_slice(&[b'\\', cp as u8]),
            _ if cp < 0x20 || cp == 0x7F => write_u_escape(cp, false, out),
            _ => out.push(cp as u8),
        }
    }
}

define_config_writer!(
    PropertiesWriter,
    FormatId::Properties,
    false,
    true,
    |w: &mut PropertiesWriter, tape, facts, out| {
        let nodes = tape.nodes();
        if nodes.first().and_then(|n| n.kind()) != Some(NodeKind::Object) {
            return Err(WriteError::UnsupportedValue("root must be an object"));
        }
        let dropped = present_facts(tape, facts) - FactMask::COMMENT;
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
            let v = format_kv_tape_scalar(tape, facts, vi, true, false, &mut sc, |s, _, o| {
                escape_prop_bytes(s, false, ascii, o);
            })?;
            entries.push((k, ki, vi, v));
            ki = tape.next_sibling(vi);
        }
        if w.opts.sort_keys {
            entries.sort_by(|a, b| a.0.cmp(&b.0));
        }
        let mut buf = Vec::new();
        emit_comments_with(
            tape,
            facts,
            0,
            b"# ",
            &[b"#", b"!"],
            false,
            |_| {},
            &mut buf,
        );
        for (k, ki, vi, v) in entries {
            emit_comments_with(
                tape,
                facts,
                ki,
                b"# ",
                &[b"#", b"!"],
                false,
                |_| {},
                &mut buf,
            );
            emit_comments_with(
                tape,
                facts,
                vi,
                b"# ",
                &[b"#", b"!"],
                false,
                |_| {},
                &mut buf,
            );
            escape_prop_bytes(&k, true, ascii, &mut buf);
            buf.push(b'=');
            buf.extend_from_slice(&v);
            buf.push(b'\n');
        }
        finish_buf_write(&buf, out, &mut w.bytes_written, dropped)
    }
);
