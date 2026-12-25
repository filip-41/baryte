//! Streaming Dotenv `FormatWriter` emitting flat `KEY=VALUE\n` lines with optional key sorting,
//! ASCII escaping, and style-preserving quoting.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use super::parse::{is_hws, is_valid_key};
use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_f64_json_bytes,
    write_i64_bytes, write_quoted_escaped_str, write_u64_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;

/// Reports whether `s` can be written bare in Dotenv without changing its parsed value.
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

/// Reports whether `s` can be wrapped literally in `quote` (`b'\''` or `b'`'`).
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

fn emit_dotenv(
    mut entries: Vec<(String, Vec<u8>)>,
    sort: bool,
    out: &mut dyn ByteWrite,
    total: &mut u64,
    dropped: FactMask,
) -> Result<WriteReport, WriteError> {
    if sort {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let mut buf = Vec::new();
    for (k, v) in entries {
        if !is_valid_key(&k) {
            return Err(WriteError::UnsupportedValue("invalid Dotenv key"));
        }
        buf.extend_from_slice(k.as_bytes());
        buf.push(b'=');
        buf.extend_from_slice(&v);
        buf.push(b'\n');
    }
    out.write_all(&buf)?;
    *total += buf.len() as u64;
    Ok(WriteReport {
        bytes_written: buf.len() as u64,
        dropped_facts: dropped,
    })
}

fn dec_str(tape: &TreeTape<'_>, idx: usize, buf: &mut Vec<u8>) -> Result<String, WriteError> {
    let n = *tape
        .nodes()
        .get(idx)
        .ok_or(WriteError::UnsupportedValue("invalid node"))?;
    if n.kind() != Some(NodeKind::String) {
        return Err(WriteError::UnsupportedValue("expected string"));
    }
    let b = if (n.flags() & node_flags::NEEDS_DECODE) == 0 {
        tape.raw_bytes(n).unwrap_or(&[])
    } else if matches!(tape.decode_string(n, buf), Some(Ok(()))) {
        buf.as_slice()
    } else {
        return Err(WriteError::UnsupportedValue("decode failed"));
    };
    core::str::from_utf8(b)
        .map(String::from)
        .map_err(|_| WriteError::UnsupportedValue("invalid UTF-8"))
}

/// Streaming Dotenv document writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct DotenvWriter {
    opts: WriteOptions,
    bytes_written: u64,
}

impl DotenvWriter {
    /// Creates a new [`DotenvWriter`] with `opts`.
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        Ok(Self {
            opts,
            bytes_written: 0,
        })
    }
}

impl FormatWriter for DotenvWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Dotenv
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let nodes = tape.nodes();
        if nodes.first().and_then(|n| n.kind()) != Some(NodeKind::Object) {
            return Err(WriteError::UnsupportedValue(
                "Dotenv root must be an object",
            ));
        }
        let dropped = present_facts(tape, facts) - FormatId::Dotenv.caps().native_facts;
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
            let k = dec_str(tape, ki, &mut sc)?;
            let (vn, mut v) = (nodes[vi], Vec::new());
            match vn.kind() {
                Some(NodeKind::Null) => {}
                Some(NodeKind::True) => v.extend_from_slice(b"true"),
                Some(NodeKind::False) => v.extend_from_slice(b"false"),
                Some(NodeKind::Int) => write_i64_bytes(vn.lo() as i64, &mut v),
                Some(NodeKind::Uint) => write_u64_bytes(vn.lo(), &mut v),
                Some(NodeKind::Float) => {
                    let f = f64::from_bits(vn.lo());
                    if !f.is_finite() {
                        return Err(WriteError::UnsupportedValue(
                            "Dotenv forbids non-finite floats",
                        ));
                    }
                    write_f64_json_bytes(f, &mut v);
                }
                Some(NodeKind::Number) => v.extend_from_slice(tape.raw_bytes(vn).unwrap_or(&[])),
                Some(NodeKind::String) => {
                    let st = u32::try_from(vi).ok().and_then(|i| {
                        facts?.facts_for(i).iter().find_map(|e| match e.kind {
                            FactKind::Style(s) => Some(s),
                            _ => None,
                        })
                    });
                    fmt_str(&dec_str(tape, vi, &mut sc)?, st, self.opts.ascii, &mut v);
                }
                _ => {
                    return Err(WriteError::UnsupportedValue(
                        "Dotenv forbids nested containers",
                    ));
                }
            }
            entries.push((k, v));
            ki = tape.next_sibling(vi);
        }
        emit_dotenv(
            entries,
            self.opts.sort_keys,
            out,
            &mut self.bytes_written,
            dropped,
        )
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let ScalarValue::Struct(fields) = value else {
            return Err(WriteError::UnsupportedValue(
                "Dotenv root must be an object",
            ));
        };
        let mut entries = Vec::with_capacity(fields.len());
        for (k, val) in fields {
            let mut v = Vec::new();
            match val {
                ScalarValue::Null => {}
                ScalarValue::Bool(b) => v.extend_from_slice(if *b { b"true" } else { b"false" }),
                ScalarValue::Int64(n) => write_i64_bytes(*n, &mut v),
                ScalarValue::UInt64(n) => write_u64_bytes(*n, &mut v),
                ScalarValue::Float64(f) if f.is_finite() => write_f64_json_bytes(*f, &mut v),
                ScalarValue::Utf8(s) => fmt_str(s, None, self.opts.ascii, &mut v),
                _ => return Err(WriteError::UnsupportedValue("unsupported Dotenv value")),
            }
            entries.push((String::from(k.as_ref()), v));
        }
        emit_dotenv(
            entries,
            self.opts.sort_keys,
            out,
            &mut self.bytes_written,
            FactMask::NONE,
        )
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
