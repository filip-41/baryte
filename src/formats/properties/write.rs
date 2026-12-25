//! Streaming Java `.properties` `FormatWriter` emitting `key=value\n` lines with proper
//! Java `.properties` escaping, key sorting, and optional ASCII `\uXXXX` escaping.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactMask, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_f64_json_bytes,
    write_i64_bytes, write_u64_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;

fn write_u16_escape(v: u16, out: &mut Vec<u8>) {
    const H: &[u8; 16] = b"0123456789abcdef";
    out.extend_from_slice(&[
        b'\\',
        b'u',
        H[((v >> 12) & 0xF) as usize],
        H[((v >> 8) & 0xF) as usize],
        H[((v >> 4) & 0xF) as usize],
        H[(v & 0xF) as usize],
    ]);
}

/// Escapes a Java `.properties` key (`is_key = true`) or value (`is_key = false`) into `out`.
pub(crate) fn escape_prop_bytes(s: &str, is_key: bool, ascii: bool, out: &mut Vec<u8>) {
    let mut lead = true;
    for (idx, ch) in s.char_indices() {
        let cp = ch as u32;
        if cp >= 0x80 {
            lead = false;
            if ascii {
                for u in ch.encode_utf16(&mut [0u16; 2]) {
                    write_u16_escape(*u, out);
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
            '=' | ':' if is_key => {
                out.push(b'\\');
                out.push(cp as u8);
            }
            '#' | '!' if is_key && idx == 0 => {
                out.push(b'\\');
                out.push(cp as u8);
            }
            _ if cp < 0x20 || cp == 0x7F => write_u16_escape(cp as u16, out),
            _ => out.push(cp as u8),
        }
    }
}

enum PropVal<'a> {
    Empty,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Raw(&'a [u8]),
    Str(String),
}

fn render_props(
    mut entries: Vec<(String, PropVal<'_>)>,
    opts: &WriteOptions,
) -> Result<Vec<u8>, WriteError> {
    if opts.sort_keys {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let mut buf = Vec::new();
    for (k, v) in entries {
        escape_prop_bytes(&k, true, opts.ascii, &mut buf);
        buf.push(b'=');
        match v {
            PropVal::Empty => {}
            PropVal::Bool(b) => buf.extend_from_slice(if b { b"true" } else { b"false" }),
            PropVal::Int(n) => write_i64_bytes(n, &mut buf),
            PropVal::Uint(n) => write_u64_bytes(n, &mut buf),
            PropVal::Float(f) if f.is_finite() => write_f64_json_bytes(f, &mut buf),
            PropVal::Float(_) => {
                return Err(WriteError::UnsupportedValue(
                    "Properties forbids non-finite floats",
                ));
            }
            PropVal::Raw(r) => buf.extend_from_slice(r),
            PropVal::Str(s) => escape_prop_bytes(&s, false, opts.ascii, &mut buf),
        }
        buf.push(b'\n');
    }
    Ok(buf)
}

fn decode_str(tape: &TreeTape<'_>, idx: usize, buf: &mut Vec<u8>) -> Result<String, WriteError> {
    let n = *tape
        .nodes()
        .get(idx)
        .ok_or(WriteError::UnsupportedValue("invalid node"))?;
    if n.kind() != Some(NodeKind::String) {
        return Err(WriteError::UnsupportedValue("expected string"));
    }
    let bytes = if (n.flags() & node_flags::NEEDS_DECODE) == 0 {
        tape.raw_bytes(n).unwrap_or(&[])
    } else {
        if !matches!(tape.decode_string(n, buf), Some(Ok(()))) {
            return Err(WriteError::UnsupportedValue("decode failed"));
        }
        buf.as_slice()
    };
    core::str::from_utf8(bytes)
        .map(String::from)
        .map_err(|_| WriteError::UnsupportedValue("invalid UTF-8"))
}

/// Streaming Java `.properties` document writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct PropertiesWriter {
    opts: WriteOptions,
    bytes_written: u64,
}

impl PropertiesWriter {
    /// Creates a new [`PropertiesWriter`] with `opts`.
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        Ok(Self {
            opts,
            bytes_written: 0,
        })
    }
}

impl FormatWriter for PropertiesWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Properties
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
                "Properties root must be an object",
            ));
        }
        let dropped = present_facts(tape, facts) - FormatId::Properties.caps().native_facts;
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
            let k = decode_str(tape, ki, &mut sc)?;
            let vn = nodes[vi];
            let v = match vn.kind() {
                Some(NodeKind::Null) => PropVal::Empty,
                Some(NodeKind::True) => PropVal::Bool(true),
                Some(NodeKind::False) => PropVal::Bool(false),
                Some(NodeKind::Int) => PropVal::Int(vn.lo() as i64),
                Some(NodeKind::Uint) => PropVal::Uint(vn.lo()),
                Some(NodeKind::Float) => PropVal::Float(f64::from_bits(vn.lo())),
                Some(NodeKind::Number) => PropVal::Raw(tape.raw_bytes(vn).unwrap_or(&[])),
                Some(NodeKind::String) => PropVal::Str(decode_str(tape, vi, &mut sc)?),
                _ => {
                    return Err(WriteError::UnsupportedValue(
                        "Properties forbids nested containers",
                    ));
                }
            };
            entries.push((k, v));
            ki = tape.next_sibling(vi);
        }
        let buf = render_props(entries, &self.opts)?;
        out.write_all(&buf)?;
        self.bytes_written += buf.len() as u64;
        Ok(WriteReport {
            bytes_written: buf.len() as u64,
            dropped_facts: dropped,
        })
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let ScalarValue::Struct(fields) = value else {
            return Err(WriteError::UnsupportedValue(
                "Properties root must be an object",
            ));
        };
        let entries = fields
            .iter()
            .map(|(k, v)| {
                let pv = match v {
                    ScalarValue::Null => PropVal::Empty,
                    ScalarValue::Bool(b) => PropVal::Bool(*b),
                    ScalarValue::Int64(n) => PropVal::Int(*n),
                    ScalarValue::UInt64(n) => PropVal::Uint(*n),
                    ScalarValue::Float64(f) => PropVal::Float(*f),
                    ScalarValue::Utf8(s) => PropVal::Str(s.clone()),
                    _ => return Err(WriteError::UnsupportedValue("unsupported Properties value")),
                };
                Ok((String::from(k.as_ref()), pv))
            })
            .collect::<Result<Vec<_>, WriteError>>()?;
        let buf = render_props(entries, &self.opts)?;
        out.write_all(&buf)?;
        self.bytes_written += buf.len() as u64;
        Ok(WriteReport {
            bytes_written: buf.len() as u64,
            dropped_facts: FactMask::NONE,
        })
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
