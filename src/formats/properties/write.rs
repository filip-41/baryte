//! Streaming Java `.properties` `FormatWriter` emitting `key=value\n` lines with proper
//! Java `.properties` escaping, key sorting, and optional ASCII `\uXXXX` escaping.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::model::cst::helpers::{define_config_writer, emit_flat_kv_tree, write_u_escape};
use crate::model::facts::FactMask;
use crate::model::format::FormatId;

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
        let ascii = w.opts.ascii;
        emit_flat_kv_tree(
            tape,
            facts,
            (&w.opts, FactMask::NONE),
            out,
            &mut w.bytes_written,
            |k, buf| {
                escape_prop_bytes(k, true, ascii, buf);
                Ok(())
            },
            |s, _, o| escape_prop_bytes(s, false, ascii, o),
        )
    }
);
