//! Streaming Dotenv `FormatWriter` emitting flat `KEY=VALUE\n` lines with optional key sorting,
//! ASCII escaping, and style-preserving quoting.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::parse::is_valid_key;
use crate::model::cst::helpers::{define_config_writer, emit_flat_kv_tree, is_hws};
use crate::model::facts::{FactMask, FactStyle};
use crate::model::format::FormatId;
use crate::model::write::{WriteError, write_quoted_escaped_str};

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
        let ascii = w.opts.ascii;
        emit_flat_kv_tree(
            tape,
            facts,
            (&w.opts, FactMask::STYLE),
            out,
            &mut w.bytes_written,
            |k, buf| {
                if !is_valid_key(k) {
                    return Err(WriteError::UnsupportedValue("invalid Dotenv key"));
                }
                buf.extend_from_slice(k.as_bytes());
                Ok(())
            },
            |s, st, o| fmt_str(s, st, ascii, o),
        )
    }
);
