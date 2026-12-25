//! Streaming INI `FormatWriter` emitting top-level scalars followed by `[section]` blocks.

#![forbid(unsafe_code)]

use alloc::{string::String, vec::Vec};

use super::parse::{is_hws, is_ini_number};
use crate::host::ByteWrite;
use crate::model::cst::tree::token_flags as TF;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_f64_json_bytes,
    write_i64_bytes, write_quoted_escaped_str, write_u64_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;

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

pub(crate) fn fmt_ini_f64_body(f: f64) -> Option<Vec<u8>> {
    if !f.is_finite() {
        return None;
    }
    let mut o = Vec::new();
    write_f64_json_bytes(f, &mut o);
    if o == b"-0" {
        o = b"0".to_vec();
    }
    Some(o)
}

type IniEntry = (String, Vec<u8>);

fn emit_doc(
    mut scalars: Vec<IniEntry>,
    mut secs: Vec<(String, Vec<IniEntry>)>,
    sort: bool,
    out: &mut dyn ByteWrite,
    total: &mut u64,
    dropped: FactMask,
) -> Result<WriteReport, WriteError> {
    let bad_g = scalars
        .iter()
        .any(|(k, _)| !is_valid_ini_name(k, false) || secs.iter().any(|(s, _)| s == k));
    let bad_s = secs.iter().enumerate().any(|(i, (sn, es))| {
        !is_valid_ini_name(sn, true)
            || secs[..i].iter().any(|(p, _)| p == sn)
            || es.iter().any(|(ek, _)| !is_valid_ini_name(ek, false))
    });
    if bad_g || bad_s {
        return Err(WriteError::UnsupportedValue(
            "invalid or colliding INI key/section",
        ));
    }
    if sort {
        scalars.sort_by(|a, b| a.0.cmp(&b.0));
        secs.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let mut buf = Vec::new();
    let emit_kv = |buf: &mut Vec<u8>, k: &str, v: &[u8]| {
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(if v.is_empty() { b" =" } else { b" = " });
        buf.extend_from_slice(v);
        buf.push(b'\n');
    };
    for (k, v) in &scalars {
        emit_kv(&mut buf, k, v);
    }
    for (sn, mut es) in secs {
        if !buf.is_empty() {
            buf.push(b'\n');
        }
        buf.push(b'[');
        buf.extend_from_slice(sn.as_bytes());
        buf.extend_from_slice(b"]\n");
        if sort {
            es.sort_by(|a, b| a.0.cmp(&b.0));
        }
        for (ek, ev) in &es {
            emit_kv(&mut buf, ek, ev);
        }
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
        return Err(WriteError::UnsupportedValue("INI requires string keys"));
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

fn fmt_tape_val(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    vn: usize,
    ascii: bool,
    sc: &mut Vec<u8>,
) -> Result<Vec<u8>, WriteError> {
    let (n, mut o) = (tape.nodes()[vn], Vec::new());
    match n.kind() {
        Some(NodeKind::True) => o.extend_from_slice(b"true"),
        Some(NodeKind::False) => o.extend_from_slice(b"false"),
        Some(NodeKind::Int) => write_i64_bytes(n.lo() as i64, &mut o),
        Some(NodeKind::Uint) => write_u64_bytes(n.lo(), &mut o),
        Some(NodeKind::Float) => {
            return fmt_ini_f64_body(f64::from_bits(n.lo())).ok_or(WriteError::UnsupportedValue(
                "INI forbids non-finite floats",
            ));
        }
        Some(NodeKind::Number) => {
            let r = tape.raw_bytes(n).unwrap_or(&[]);
            o.extend_from_slice(if r == b"-0" { b"0" } else { r });
        }
        Some(NodeKind::String) => {
            let st = u32::try_from(vn).ok().and_then(|i| {
                facts?.facts_for(i).iter().find_map(|e| match e.kind {
                    FactKind::Style(s) => Some(s),
                    _ => None,
                })
            });
            return Ok(fmt_ini_str_body(&dec_str(tape, vn, sc)?, st, ascii).1);
        }
        _ => {
            return Err(WriteError::UnsupportedValue(
                "INI forbids null, arrays, or nested objects",
            ));
        }
    }
    Ok(o)
}

/// Streaming INI document writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct IniWriter {
    opts: WriteOptions,
    bytes_written: u64,
}

impl IniWriter {
    /// Creates a new [`IniWriter`] with `opts`.
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        if opts.indent > 7 {
            return Err(WriteError::BadOption("indent must be between 0 and 7"));
        }
        Ok(Self {
            opts,
            bytes_written: 0,
        })
    }
}

impl FormatWriter for IniWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Ini
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let nodes = tape.nodes();
        if nodes.first().and_then(|n| n.kind()) != Some(NodeKind::Object) {
            return Err(WriteError::UnsupportedValue("INI root must be an object"));
        }
        let dropped = present_facts(tape, facts) - FormatId::Ini.caps().native_facts;
        let (mut sc, mut scalars, mut secs, end, mut ki) = (
            Vec::new(),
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
                        dec_str(tape, ski, &mut sc)?,
                        fmt_tape_val(tape, facts, svi, self.opts.ascii, &mut sc)?,
                    ));
                    ski = tape.next_sibling(svi);
                }
                secs.push((k, es));
            } else {
                scalars.push((k, fmt_tape_val(tape, facts, vi, self.opts.ascii, &mut sc)?));
            }
            ki = tape.next_sibling(vi);
        }
        emit_doc(
            scalars,
            secs,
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
            return Err(WriteError::UnsupportedValue("INI root must be an object"));
        };
        let (ascii, mut scalars, mut secs) = (self.opts.ascii, Vec::new(), Vec::new());
        let fmt_sv = |v: &ScalarValue| -> Result<Vec<u8>, WriteError> {
            let mut o = Vec::new();
            match v {
                ScalarValue::Bool(b) => o.extend_from_slice(if *b { b"true" } else { b"false" }),
                ScalarValue::Int64(n) => write_i64_bytes(*n, &mut o),
                ScalarValue::UInt64(n) => write_u64_bytes(*n, &mut o),
                ScalarValue::Float64(f) => {
                    return fmt_ini_f64_body(*f).ok_or(WriteError::UnsupportedValue(
                        "INI forbids non-finite floats",
                    ));
                }
                ScalarValue::Utf8(s) => return Ok(fmt_ini_str_body(s, None, ascii).1),
                _ => return Err(WriteError::UnsupportedValue("unsupported INI scalar")),
            }
            Ok(o)
        };
        for (k, v) in fields {
            if let ScalarValue::Struct(sub) = v {
                secs.push((
                    String::from(k.as_ref()),
                    sub.iter()
                        .map(|(ek, ev)| Ok((String::from(ek.as_ref()), fmt_sv(ev)?)))
                        .collect::<Result<Vec<_>, WriteError>>()?,
                ));
            } else {
                scalars.push((String::from(k.as_ref()), fmt_sv(v)?));
            }
        }
        emit_doc(
            scalars,
            secs,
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
