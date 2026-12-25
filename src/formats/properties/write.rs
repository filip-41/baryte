//! Streaming Java `.properties` `FormatWriter` emitting `key=value\n` lines with proper
//! Java `.properties` escaping, key sorting, and optional ASCII `\uXXXX` escaping.

#![forbid(unsafe_code)]

use alloc::{string::String, vec::Vec};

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

macro_rules! prop_w_helpers {
    ($($vis:vis fn $name:ident $(<$lt:lifetime>)? ($($a:ident : $t:ty),*) $(-> $r:ty)? = $b:expr;)*) => {$( $vis fn $name $(<$lt>)? ($($a: $t),*) $(-> $r)? { $b } )*};
}
prop_w_helpers!(
    fn write_u16_escape(v: u16, out: &mut Vec<u8>) = { const H: &[u8; 16] = b"0123456789abcdef"; out.extend_from_slice(&[b'\\', b'u', H[((v >> 12) & 0xF) as usize], H[((v >> 8) & 0xF) as usize], H[((v >> 4) & 0xF) as usize], H[(v & 0xF) as usize]]); };
    fn decode_str(tape: &TreeTape<'_>, idx: usize, buf: &mut Vec<u8>) -> Result<String, WriteError> = { let n = *tape.nodes().get(idx).filter(|n| n.kind() == Some(NodeKind::String)).ok_or(WriteError::UnsupportedValue("expected string"))?; let bytes = if (n.flags() & node_flags::NEEDS_DECODE) == 0 { tape.raw_bytes(n).unwrap_or(&[]) } else if matches!(tape.decode_string(n, buf), Some(Ok(()))) { buf.as_slice() } else { return Err(WriteError::UnsupportedValue("decode failed")); }; core::str::from_utf8(bytes).map(String::from).map_err(|_| WriteError::UnsupportedValue("invalid UTF-8")) };
);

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
            '=' | ':' if is_key => out.extend_from_slice(&[b'\\', cp as u8]),
            '#' | '!' if is_key && idx == 0 => out.extend_from_slice(&[b'\\', cp as u8]),
            _ if cp < 0x20 || cp == 0x7F => write_u16_escape(cp as u16, out),
            _ => out.push(cp as u8),
        }
    }
}

fn emit_props(
    mut entries: Vec<(String, Vec<u8>)>,
    opts: &WriteOptions,
    out: &mut dyn ByteWrite,
    total: &mut u64,
    dropped: FactMask,
) -> Result<WriteReport, WriteError> {
    if opts.sort_keys {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let mut buf = Vec::new();
    for (k, v) in entries {
        escape_prop_bytes(&k, true, opts.ascii, &mut buf);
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
        let dropped = present_facts(tape, facts);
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
            let (k, vn, mut v) = (decode_str(tape, ki, &mut sc)?, nodes[vi], Vec::new());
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
                            "Properties forbids non-finite floats",
                        ));
                    }
                    write_f64_json_bytes(f, &mut v);
                }
                Some(NodeKind::Number) => v.extend_from_slice(tape.raw_bytes(vn).unwrap_or(&[])),
                Some(NodeKind::String) => {
                    escape_prop_bytes(
                        &decode_str(tape, vi, &mut sc)?,
                        false,
                        self.opts.ascii,
                        &mut v,
                    );
                }
                _ => {
                    return Err(WriteError::UnsupportedValue(
                        "Properties forbids nested containers",
                    ));
                }
            }
            entries.push((k, v));
            ki = tape.next_sibling(vi);
        }
        emit_props(entries, &self.opts, out, &mut self.bytes_written, dropped)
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
        let mut entries = Vec::with_capacity(fields.len());
        for (k, val) in fields {
            let mut v = Vec::new();
            match val {
                ScalarValue::Null => {}
                ScalarValue::Bool(b) => v.extend_from_slice(if *b { b"true" } else { b"false" }),
                ScalarValue::Int64(n) => write_i64_bytes(*n, &mut v),
                ScalarValue::UInt64(n) => write_u64_bytes(*n, &mut v),
                ScalarValue::Float64(f) if f.is_finite() => write_f64_json_bytes(*f, &mut v),
                ScalarValue::Utf8(s) => escape_prop_bytes(s, false, self.opts.ascii, &mut v),
                _ => return Err(WriteError::UnsupportedValue("unsupported Properties value")),
            }
            entries.push((String::from(k.as_ref()), v));
        }
        emit_props(
            entries,
            &self.opts,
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
