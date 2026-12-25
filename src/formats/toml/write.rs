//! Streaming TOML 1.0/1.1 writer implementing [`crate::model::write::FormatWriter`]
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`) with comment and style preservation.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, civil_from_days_i64, present_facts,
    write_date32_bytes, write_i64_bytes, write_u64_bytes,
};
use crate::model::{Node, NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{ScalarValue, TimeUnit};

use super::TomlSpec;
use super::scalar::{
    can_single_quote, is_valid_bare_key, parse_toml_datetime, write_toml_basic_string,
    write_toml_f64,
};

/// Streaming TOML writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct TomlWriter {
    opts: WriteOptions,
    spec: TomlSpec,
    bytes_written: u64,
}

impl TomlWriter {
    /// Creates a new TOML 1.1 [`TomlWriter`] with `opts`.
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        Self::with_spec(TomlSpec::V1_1, opts)
    }

    /// Creates a new [`TomlWriter`] targeting an explicit [`TomlSpec`].
    pub fn with_spec(spec: TomlSpec, opts: WriteOptions) -> Result<Self, WriteError> {
        if opts.indent > 7 {
            return Err(WriteError::BadOption("indent must be between 0 and 7"));
        }
        Ok(Self {
            opts,
            spec,
            bytes_written: 0,
        })
    }
}

/// Convenience helper writing `tape` (and optional `facts`) as TOML to `out`.
pub fn write_toml(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: WriteOptions,
    out: &mut dyn ByteWrite,
) -> Result<WriteReport, WriteError> {
    let mut w = TomlWriter::new(opts)?;
    let r = w.write_tree(tape, facts, out)?;
    let _ = w.finish(out)?;
    Ok(r)
}

impl FormatWriter for TomlWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Toml
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let dropped = present_facts(tape, facts) - FactMask::COMMENT.union(FactMask::STYLE);
        if tape.nodes().first().and_then(|n| n.kind()) != Some(NodeKind::Object) {
            return Err(WriteError::UnsupportedValue(
                "TOML root document must be an object/table",
            ));
        }
        let mut buf = Vec::with_capacity(256);
        let mut ctx = TomlEmitCtx {
            tape,
            facts,
            opts: &self.opts,
            spec: self.spec,
            out: &mut buf,
            wrote_any: false,
            scratch: Vec::new(),
        };
        ctx.emit_table_body(0, &[], 0)?;
        out.write_all(&buf)?;
        let written = buf.len() as u64;
        self.bytes_written += written;
        Ok(WriteReport {
            bytes_written: written,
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
                "TOML root document must be a struct/table",
            ));
        };
        let (mut buf, mut wrote) = (Vec::with_capacity(256), false);
        emit_scalar_table(fields, &[], &self.opts, &mut buf, &mut wrote)?;
        out.write_all(&buf)?;
        let written = buf.len() as u64;
        self.bytes_written += written;
        Ok(WriteReport {
            bytes_written: written,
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

fn emit_key_raw(k: &str, ascii: bool, out: &mut Vec<u8>) {
    if is_valid_bare_key(k) {
        out.extend_from_slice(k.as_bytes());
    } else {
        write_toml_basic_string(k.as_bytes(), ascii, out);
    }
}

fn emit_dotted_raw(path: &[String], ascii: bool, out: &mut Vec<u8>) {
    for (i, seg) in path.iter().enumerate() {
        if i > 0 {
            out.push(b'.');
        }
        emit_key_raw(seg, ascii, out);
    }
}

struct TomlEmitCtx<'a> {
    tape: &'a TreeTape<'a>,
    facts: Option<&'a TreeFacts>,
    opts: &'a WriteOptions,
    spec: TomlSpec,
    out: &'a mut Vec<u8>,
    wrote_any: bool,
    scratch: Vec<u8>,
}

impl<'a> TomlEmitCtx<'a> {
    fn style_of(&self, idx: usize) -> Option<FactStyle> {
        self.facts?
            .facts_for(idx as u32)
            .iter()
            .find_map(|e| match e.kind {
                FactKind::Style(st) => Some(st),
                _ => None,
            })
    }

    fn emit_comments_for(&mut self, idx: usize, indent: usize) {
        let Some(facts) = self.facts else { return };
        let src = self.tape.src();
        for e in facts.facts_for(idx as u32) {
            if let FactKind::Comment(span) = e.kind
                && let Some(raw) = facts.resolve_span(span, src)
                && !raw.is_empty()
            {
                self.push_indent(indent);
                if raw[0] != b'#' {
                    self.out.extend_from_slice(b"# ");
                }
                self.out.extend_from_slice(raw);
                self.out.push(b'\n');
                self.wrote_any = true;
            }
        }
    }

    fn push_indent(&mut self, depth: usize) {
        if depth == 0 || self.opts.compact {
            return;
        }
        let (n, ch) = if self.opts.tab {
            (depth, b'\t')
        } else {
            (depth.saturating_mul(usize::from(self.opts.indent)), b' ')
        };
        self.out.resize(self.out.len() + n, ch);
    }

    fn decode_key(&mut self, kn: Node) -> Result<String, WriteError> {
        match kn.kind() {
            Some(NodeKind::String) => {
                if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                    return Ok(
                        String::from_utf8_lossy(self.tape.raw_bytes(kn).unwrap_or(&[]))
                            .into_owned(),
                    );
                }
                self.scratch.clear();
                let _ = self.tape.decode_string(kn, &mut self.scratch);
                Ok(String::from_utf8_lossy(&self.scratch).into_owned())
            }
            Some(NodeKind::Int) => {
                let mut b = Vec::new();
                write_i64_bytes(kn.lo() as i64, &mut b);
                Ok(String::from_utf8(b).unwrap_or_default())
            }
            Some(NodeKind::Uint) => {
                let mut b = Vec::new();
                write_u64_bytes(kn.lo(), &mut b);
                Ok(String::from_utf8(b).unwrap_or_default())
            }
            _ => Err(WriteError::UnsupportedValue("unspellable TOML key")),
        }
    }

    fn is_array_of_tables(&self, arr_idx: usize) -> bool {
        let nodes = self.tape.nodes();
        let arr = nodes[arr_idx];
        if arr.kind() != Some(NodeKind::Array) || self.style_of(arr_idx) == Some(FactStyle::Flow) {
            return false;
        }
        let (end, mut ci) = (arr_idx + arr.n() as usize, arr_idx + 1);
        if ci >= end {
            return false;
        }
        while ci < end {
            if nodes[ci].kind() != Some(NodeKind::Object) {
                return false;
            }
            ci = self.tape.next_sibling(ci);
        }
        true
    }

    fn emit_table_body(
        &mut self,
        obj_idx: usize,
        path: &[String],
        depth: usize,
    ) -> Result<(), WriteError> {
        let nodes = self.tape.nodes();
        let end = obj_idx + nodes[obj_idx].n() as usize;
        let (mut members, mut ki) = (Vec::new(), obj_idx + 1);
        while ki < end {
            let key = self.decode_key(nodes[ki])?;
            let vi = self.tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            members.push((key, ki, vi));
            ki = self.tape.next_sibling(vi);
        }
        if self.opts.sort_keys {
            members.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        }
        let mut sub_tables = Vec::new();
        for (key, k_idx, v_idx) in members {
            match nodes[v_idx].kind() {
                Some(NodeKind::Object) if self.style_of(v_idx) != Some(FactStyle::Flow) => {
                    sub_tables.push((key, k_idx, v_idx, false));
                }
                Some(NodeKind::Array) if self.is_array_of_tables(v_idx) => {
                    sub_tables.push((key, k_idx, v_idx, true));
                }
                _ => {
                    self.emit_comments_for(k_idx, depth);
                    self.push_indent(depth);
                    emit_key_raw(&key, self.opts.ascii, self.out);
                    self.out.extend_from_slice(b" = ");
                    self.emit_inline_value(v_idx)?;
                    self.out.push(b'\n');
                    self.wrote_any = true;
                }
            }
        }
        for (key, k_idx, v_idx, is_aot) in sub_tables {
            let mut sub_path = path.to_vec();
            sub_path.push(key);
            if is_aot {
                let (end_arr, mut elem) = (v_idx + nodes[v_idx].n() as usize, v_idx + 1);
                while elem < end_arr {
                    if self.wrote_any {
                        self.out.push(b'\n');
                    }
                    self.emit_comments_for(elem, depth);
                    self.push_indent(depth);
                    self.out.extend_from_slice(b"[[");
                    emit_dotted_raw(&sub_path, self.opts.ascii, self.out);
                    self.out.extend_from_slice(b"]]\n");
                    self.wrote_any = true;
                    self.emit_table_body(elem, &sub_path, depth + 1)?;
                    elem = self.tape.next_sibling(elem);
                }
            } else {
                let emit_hdr = self.style_of(v_idx) != Some(FactStyle::Implicit)
                    || self.has_direct_entries(v_idx);
                if emit_hdr {
                    if self.wrote_any {
                        self.out.push(b'\n');
                    }
                    self.emit_comments_for(k_idx, depth);
                    self.emit_comments_for(v_idx, depth);
                    self.push_indent(depth);
                    self.out.push(b'[');
                    emit_dotted_raw(&sub_path, self.opts.ascii, self.out);
                    self.out.extend_from_slice(b"]\n");
                    self.wrote_any = true;
                }
                self.emit_table_body(v_idx, &sub_path, depth + usize::from(emit_hdr))?;
            }
        }
        Ok(())
    }

    fn has_direct_entries(&self, obj_idx: usize) -> bool {
        let nodes = self.tape.nodes();
        let (end, mut ki, mut count) = (obj_idx + nodes[obj_idx].n() as usize, obj_idx + 1, 0);
        while ki < end {
            let vi = self.tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            count += 1;
            let is_sub = (nodes[vi].kind() == Some(NodeKind::Object)
                && self.style_of(vi) != Some(FactStyle::Flow))
                || (nodes[vi].kind() == Some(NodeKind::Array) && self.is_array_of_tables(vi));
            if !is_sub {
                return true;
            }
            ki = self.tape.next_sibling(vi);
        }
        count == 0
    }

    fn emit_inline_value(&mut self, idx: usize) -> Result<(), WriteError> {
        let nodes = self.tape.nodes();
        let n = nodes[idx];
        match n.kind() {
            Some(NodeKind::Null) => Err(WriteError::UnsupportedValue("TOML does not support null")),
            Some(NodeKind::True) => {
                self.out.extend_from_slice(b"true");
                Ok(())
            }
            Some(NodeKind::False) => {
                self.out.extend_from_slice(b"false");
                Ok(())
            }
            Some(NodeKind::Int) => {
                let v = n.lo() as i64;
                if v >= 0 {
                    let s = match self.style_of(idx) {
                        Some(FactStyle::Hex) => Some(alloc::format!("0x{v:x}")),
                        Some(FactStyle::Octal) => Some(alloc::format!("0o{v:o}")),
                        Some(FactStyle::Binary) => Some(alloc::format!("0b{v:b}")),
                        _ => None,
                    };
                    if let Some(s) = s {
                        self.out.extend_from_slice(s.as_bytes());
                        return Ok(());
                    }
                }
                write_i64_bytes(v, self.out);
                Ok(())
            }
            Some(NodeKind::Uint) => {
                if n.lo() > i64::MAX as u64 {
                    return Err(WriteError::UnsupportedValue(
                        "TOML integers must fit signed i64",
                    ));
                }
                write_u64_bytes(n.lo(), self.out);
                Ok(())
            }
            Some(NodeKind::Float) => {
                write_toml_f64(f64::from_bits(n.lo()), self.out);
                Ok(())
            }
            Some(NodeKind::Number) => {
                let raw = self
                    .tape
                    .raw_bytes(n)
                    .ok_or(WriteError::UnsupportedValue("invalid number"))?;
                self.out.extend_from_slice(raw);
                Ok(())
            }
            Some(NodeKind::Date32) => {
                write_date32_bytes(n.lo() as i32, self.out);
                Ok(())
            }
            Some(NodeKind::Timestamp64) => {
                write_toml_timestamp64(n.lo() as i64, n.n(), self.out);
                Ok(())
            }
            Some(NodeKind::String) => {
                let mut tmp = Vec::new();
                let raw = if (n.flags() & node_flags::NEEDS_DECODE) == 0 {
                    self.tape.raw_bytes(n).unwrap_or(&[])
                } else {
                    let _ = self.tape.decode_string(n, &mut tmp);
                    tmp.as_slice()
                };
                if self.style_of(idx) == Some(FactStyle::Plain)
                    && parse_toml_datetime(raw, self.spec).is_ok()
                {
                    self.out.extend_from_slice(raw);
                } else if self.style_of(idx) == Some(FactStyle::Single)
                    && core::str::from_utf8(raw).is_ok_and(|s| can_single_quote(s, self.opts.ascii))
                {
                    self.out.push(b'\'');
                    self.out.extend_from_slice(raw);
                    self.out.push(b'\'');
                } else {
                    write_toml_basic_string(raw, self.opts.ascii, self.out);
                }
                Ok(())
            }
            Some(NodeKind::Array) => {
                self.out.push(b'[');
                let (end, mut ci, mut first) = (idx + n.n() as usize, idx + 1, true);
                while ci < end {
                    if !first {
                        self.out.extend_from_slice(b", ");
                    }
                    first = false;
                    self.emit_inline_value(ci)?;
                    ci = self.tape.next_sibling(ci);
                }
                self.out.push(b']');
                Ok(())
            }
            Some(NodeKind::Object) => {
                let (end, mut members, mut ki) = (idx + n.n() as usize, Vec::new(), idx + 1);
                while ki < end {
                    let k = self.decode_key(nodes[ki])?;
                    let vi = self.tape.next_sibling(ki);
                    if vi >= end {
                        break;
                    }
                    members.push((k, vi));
                    ki = self.tape.next_sibling(vi);
                }
                if self.opts.sort_keys {
                    members.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                }
                self.out
                    .extend_from_slice(if members.is_empty() { b"{" } else { b"{ " });
                for (i, (k, vi)) in members.iter().enumerate() {
                    if i > 0 {
                        self.out.extend_from_slice(b", ");
                    }
                    emit_key_raw(k, self.opts.ascii, self.out);
                    self.out.extend_from_slice(b" = ");
                    self.emit_inline_value(*vi)?;
                }
                self.out
                    .extend_from_slice(if members.is_empty() { b"}" } else { b" }" });
                Ok(())
            }
            _ => Err(WriteError::UnsupportedValue(
                "unsupported node kind for TOML",
            )),
        }
    }
}

fn write_toml_timestamp64(ticks: i64, meta: u32, out: &mut Vec<u8>) {
    let (unit, tz_id) = ((meta >> 16) & 3, meta & 0xFFFF);
    let (tps, width): (i128, usize) = match unit {
        0 => (1, 0),
        1 => (1_000, 3),
        2 => (1_000_000, 6),
        _ => (1_000_000_000, 9),
    };
    let t = i128::from(ticks);
    let (secs, frac) = (t.div_euclid(tps), t.rem_euclid(tps) as u32);
    let (days, sod) = (
        secs.div_euclid(86_400) as i64,
        secs.rem_euclid(86_400) as u32,
    );
    let (y, mo, d) = civil_from_days_i64(days);
    let base = alloc::format!(
        "{y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}",
        sod / 3600,
        (sod % 3600) / 60,
        sod % 60
    );
    out.extend_from_slice(base.as_bytes());
    if frac > 0 && width > 0 {
        let f = match width {
            3 => alloc::format!(".{frac:03}"),
            6 => alloc::format!(".{frac:06}"),
            _ => alloc::format!(".{frac:09}"),
        };
        out.extend_from_slice(f.trim_end_matches('0').as_bytes());
    }
    if tz_id != 0 {
        out.push(b'Z');
    }
}

#[cfg(feature = "__columnar")]
fn emit_scalar_table(
    fields: &[(alloc::boxed::Box<str>, ScalarValue)],
    path: &[String],
    opts: &WriteOptions,
    out: &mut Vec<u8>,
    wrote: &mut bool,
) -> Result<(), WriteError> {
    let mut ordered: Vec<_> = fields.iter().collect();
    if opts.sort_keys {
        ordered.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    }
    let mut subs = Vec::new();
    for (k, v) in ordered {
        let is_aot = matches!(v, ScalarValue::List(it) if !it.is_empty() && it.iter().all(|x| matches!(x, ScalarValue::Struct(_))));
        if matches!(v, ScalarValue::Struct(_)) || is_aot {
            subs.push((k.as_ref(), v));
        } else {
            emit_key_raw(k, opts.ascii, out);
            out.extend_from_slice(b" = ");
            emit_scalar_inline(v, opts, out)?;
            out.push(b'\n');
            *wrote = true;
        }
    }
    for (k, v) in subs {
        let mut sp = path.to_vec();
        sp.push(String::from(k));
        match v {
            ScalarValue::Struct(sf) => {
                if *wrote {
                    out.push(b'\n');
                }
                out.push(b'[');
                emit_dotted_raw(&sp, opts.ascii, out);
                out.extend_from_slice(b"]\n");
                *wrote = true;
                emit_scalar_table(sf, &sp, opts, out, wrote)?;
            }
            ScalarValue::List(items) => {
                for item in items {
                    if let ScalarValue::Struct(sf) = item {
                        if *wrote {
                            out.push(b'\n');
                        }
                        out.extend_from_slice(b"[[");
                        emit_dotted_raw(&sp, opts.ascii, out);
                        out.extend_from_slice(b"]]\n");
                        *wrote = true;
                        emit_scalar_table(sf, &sp, opts, out, wrote)?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(feature = "__columnar")]
fn emit_scalar_inline(
    v: &ScalarValue,
    opts: &WriteOptions,
    out: &mut Vec<u8>,
) -> Result<(), WriteError> {
    match v {
        ScalarValue::Null => Err(WriteError::UnsupportedValue("TOML does not support null")),
        ScalarValue::Bool(b) => {
            out.extend_from_slice(if *b { b"true" } else { b"false" });
            Ok(())
        }
        ScalarValue::Int64(n) => {
            write_i64_bytes(*n, out);
            Ok(())
        }
        ScalarValue::Int32(n) => {
            write_i64_bytes(i64::from(*n), out);
            Ok(())
        }
        ScalarValue::UInt64(n) if *n <= i64::MAX as u64 => {
            write_u64_bytes(*n, out);
            Ok(())
        }
        ScalarValue::Float64(f) => {
            write_toml_f64(*f, out);
            Ok(())
        }
        ScalarValue::Utf8(s) => {
            write_toml_basic_string(s.as_bytes(), opts.ascii, out);
            Ok(())
        }
        ScalarValue::Date32(d) => {
            write_date32_bytes(*d, out);
            Ok(())
        }
        ScalarValue::Timestamp64 { ticks, unit, tz_id } => {
            let u = match unit {
                TimeUnit::Second => 0,
                TimeUnit::Millisecond => 1,
                TimeUnit::Microsecond => 2,
                TimeUnit::Nanosecond => 3,
            };
            write_toml_timestamp64(*ticks, (u << 16) | u32::from(*tz_id), out);
            Ok(())
        }
        ScalarValue::List(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(b", ");
                }
                emit_scalar_inline(item, opts, out)?;
            }
            out.push(b']');
            Ok(())
        }
        ScalarValue::Struct(fields) => {
            out.extend_from_slice(if fields.is_empty() { b"{" } else { b"{ " });
            for (i, (k, fv)) in fields.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(b", ");
                }
                emit_key_raw(k, opts.ascii, out);
                out.extend_from_slice(b" = ");
                emit_scalar_inline(fv, opts, out)?;
            }
            out.extend_from_slice(if fields.is_empty() { b"}" } else { b" }" });
            Ok(())
        }
        _ => Err(WriteError::UnsupportedValue(
            "unsupported scalar value for TOML",
        )),
    }
}
