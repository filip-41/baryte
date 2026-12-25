//! Streaming Lua 5.4 `FormatWriter` supporting compact/pretty/tab indentation, key sorting,
//! ASCII `\u{...}` escaping, long bracket strings, and non-finite floats.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use super::parse::{FLAG_LONG_STR, is_valid_ident};
use crate::host::ByteWrite;
use crate::model::cst::tree::token_flags as TF;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_f64_json_bytes,
    write_i64_bytes, write_u64_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::{DemandSink, NodeRole, SinkAction, TapeSink, columnar::ScalarValue};

/// Formats a Lua `f64` (including `0/0`, `math.huge`, `-math.huge`) into `out`.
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
    for eq in 0usize.. {
        let hit = (0..s.len().saturating_sub(eq + 1)).any(|i| {
            s[i] == b']' && s[i + 1..i + 1 + eq].iter().all(|&c| c == b'=') && s[i + 1 + eq] == b']'
        });
        let tail = s.len() > eq
            && s[s.len() - eq - 1] == b']'
            && s[s.len() - eq..].iter().all(|&c| c == b'=');
        if !hit && !tail {
            return eq;
        }
    }
    unreachable!()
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
                    digs[dn] = H[(v & 0xF) as usize];
                    v >>= 4;
                    dn += 1;
                }
                for k in (0..dn).rev() {
                    out.push(digs[k]);
                }
                out.push(b'}');
            } else {
                let mut cbuf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
            }
            continue;
        }
        match ch {
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            '\x07' => out.extend_from_slice(b"\\a"),
            '\x08' => out.extend_from_slice(b"\\b"),
            '\x0C' => out.extend_from_slice(b"\\f"),
            '\x0B' => out.extend_from_slice(b"\\v"),
            '"' if q == b'"' => out.extend_from_slice(b"\\\""),
            '\'' if q == b'\'' => out.extend_from_slice(b"\\'"),
            _ if cp < 0x20 || cp == 0x7F => {
                out.extend_from_slice(&[b'\\', b'x', H[(cp >> 4) as usize], H[(cp & 0xF) as usize]])
            }
            _ => out.push(cp as u8),
        }
    }
    out.push(q);
    if q == b'\'' {
        TF::SINGLE_QUOTED
    } else {
        TF::DOUBLE_QUOTED
    }
}

fn push_indent(out: &mut Vec<u8>, depth: usize, opts: &WriteOptions) {
    if opts.tab {
        out.resize(out.len() + depth, b'\t');
    } else {
        out.resize(
            out.len() + depth.saturating_mul(usize::from(opts.indent)),
            b' ',
        );
    }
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
    } else if matches!(tape.decode_string(n, buf), Some(Ok(()))) {
        buf.as_slice()
    } else {
        return Err(WriteError::UnsupportedValue("decode failed"));
    };
    core::str::from_utf8(bytes)
        .map(String::from)
        .map_err(|_| WriteError::UnsupportedValue("invalid UTF-8"))
}

fn write_tape_lua(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: &WriteOptions,
    compact: bool,
) -> Result<Vec<u8>, WriteError> {
    enum Frame {
        Arr(usize, usize, usize),
        Obj(Vec<(String, usize)>, usize),
    }
    let nodes = tape.nodes();
    if nodes.is_empty() {
        return Err(WriteError::UnsupportedValue("empty tape"));
    }
    let (mut buf, mut scratch, mut stack, mut emit_idx) = (
        b"return ".to_vec(),
        Vec::new(),
        Vec::<Frame>::new(),
        Some(0usize),
    );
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
                    let st = u32::try_from(idx)
                        .ok()
                        .and_then(|i| {
                            facts?.facts_for(i).iter().find_map(|e| match e.kind {
                                FactKind::Style(s) => Some(s),
                                _ => None,
                            })
                        })
                        .unwrap_or(FactStyle::Double);
                    emit_lua_string_bytes(
                        &decode_str(tape, idx, &mut scratch)?,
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
                        buf.push(b'{');
                        if !compact {
                            buf.push(b'\n');
                        }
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
                        es.push((decode_str(tape, cur, &mut scratch)?, vi));
                        cur = tape.next_sibling(vi);
                    }
                    if es.is_empty() {
                        buf.extend_from_slice(b"{}");
                    } else {
                        if opts.sort_keys {
                            es.sort_by(|a, b| a.0.cmp(&b.0));
                        }
                        buf.push(b'{');
                        if !compact {
                            buf.push(b'\n');
                        }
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
                if !compact {
                    push_indent(&mut buf, depth, opts);
                }
                let next = *cur;
                (*cur, *pos, emit_idx) = (tape.next_sibling(next), *pos + 1, Some(next));
            }
            Some(Frame::Obj(es, pos)) if *pos < es.len() => {
                if *pos > 0 {
                    buf.extend_from_slice(if compact { b"," } else { b",\n" });
                }
                if !compact {
                    push_indent(&mut buf, depth, opts);
                }
                let (ref k, vi) = es[*pos];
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
                    push_indent(&mut buf, stack.len(), opts);
                }
                buf.push(b'}');
            }
        }
    }
    buf.push(b'\n');
    Ok(buf)
}

#[cfg(feature = "__columnar")]
fn scalar_to_tape(root: &ScalarValue) -> Result<TreeTape<'static>, WriteError> {
    enum Work<'a> {
        Val(&'a ScalarValue, NodeRole),
        Key(&'a str),
        Close(NodeKind),
    }
    let mut sink = TapeSink::new(&[]);
    let (mut regs, mut stack) = (
        sink.init_regs(),
        alloc::vec![Work::Val(root, NodeRole::Value)],
    );
    while let Some(w) = stack.pop() {
        let (r, a) = match w {
            Work::Close(k) => sink.on_close(regs, 0, k),
            Work::Key(k) => {
                sink.on_scalar_bytes(regs, k.as_bytes(), NodeKind::String, NodeRole::Key, 0)
            }
            Work::Val(v, role) => match v {
                ScalarValue::Null => sink.on_scalar_bytes(regs, b"nil", NodeKind::Null, role, 0),
                ScalarValue::Bool(b) => sink.on_scalar_bytes(
                    regs,
                    &[],
                    if *b { NodeKind::True } else { NodeKind::False },
                    role,
                    0,
                ),
                ScalarValue::Int64(n) => {
                    sink.on_typed_scalar(regs, *n as u64, 0, NodeKind::Int, role, 0)
                }
                ScalarValue::UInt64(n) => {
                    sink.on_typed_scalar(regs, *n, 0, NodeKind::Uint, role, 0)
                }
                ScalarValue::Float64(f) => {
                    sink.on_typed_scalar(regs, f.to_bits(), 0, NodeKind::Float, role, 0)
                }
                ScalarValue::Utf8(s) => {
                    sink.on_scalar_bytes(regs, s.as_bytes(), NodeKind::String, role, 0)
                }
                ScalarValue::List(xs) => {
                    stack.push(Work::Close(NodeKind::Array));
                    for x in xs.iter().rev() {
                        stack.push(Work::Val(x, NodeRole::Value));
                    }
                    sink.on_open(regs, 0, NodeKind::Array, role)
                }
                ScalarValue::Struct(fs) => {
                    stack.push(Work::Close(NodeKind::Object));
                    for (k, v) in fs.iter().rev() {
                        stack.push(Work::Val(v, NodeRole::Value));
                        stack.push(Work::Key(k));
                    }
                    sink.on_open(regs, 0, NodeKind::Object, role)
                }
                _ => {
                    sink.finish_regs(regs);
                    return Err(WriteError::UnsupportedValue(
                        "unsupported ScalarValue for Lua",
                    ));
                }
            },
        };
        regs = r;
        if a != SinkAction::Continue {
            sink.finish_regs(regs);
            return Err(WriteError::UnsupportedValue("tape build failed"));
        }
    }
    sink.finish_regs(regs);
    sink.finish(0)
        .map_err(|_| WriteError::UnsupportedValue("tape build failed"))
}

/// Streaming Lua 5.4 data-table writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct LuaWriter {
    opts: WriteOptions,
    bytes_written: u64,
}

impl LuaWriter {
    /// Creates a new [`LuaWriter`] with `opts`.
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        if opts.indent > 7 {
            return Err(WriteError::BadOption("indent must be between 0 and 7"));
        }
        Ok(Self {
            opts,
            bytes_written: 0,
        })
    }
    fn is_compact(&self) -> bool {
        self.opts.compact || (self.opts.indent == 0 && !self.opts.tab)
    }
}

impl FormatWriter for LuaWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Lua
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let dropped = present_facts(tape, facts) - FormatId::Lua.caps().native_facts;
        let buf = write_tape_lua(tape, facts, &self.opts, self.is_compact())?;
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
        let tape = scalar_to_tape(value)?;
        self.write_tree(&tape, None, out)
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
