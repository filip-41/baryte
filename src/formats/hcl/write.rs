//! Streaming HCL2 writer implementing [`crate::model::write::FormatWriter`] (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`) with idiomatic block/label reconstruction and comment preservation.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_f64_display_bytes,
    write_i64_bytes, write_u64_bytes,
};
use crate::model::{Node, NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;

use super::scalar::{is_hcl_ident, write_hcl_quoted_string};

/// Streaming HCL2 writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct HclWriter {
    opts: WriteOptions,
    bytes_written: u64,
}

impl HclWriter {
    /// Creates a new [`HclWriter`] with `opts`.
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

/// Convenience helper writing `tape` (and optional `facts`) as HCL2 to `out`.
pub fn write_hcl(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: WriteOptions,
    out: &mut dyn ByteWrite,
) -> Result<WriteReport, WriteError> {
    let mut w = HclWriter::new(opts)?;
    let r = w.write_tree(tape, facts, out)?;
    let _ = w.finish(out)?;
    Ok(r)
}

impl FormatWriter for HclWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Hcl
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
                "HCL root document must be an object/body",
            ));
        }
        let mut buf = Vec::with_capacity(256);
        let mut ctx = HclEmitCtx {
            tape,
            facts,
            opts: &self.opts,
            out: &mut buf,
            scratch: Vec::new(),
        };
        ctx.emit_body(0, 0)?;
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
                "HCL root document must be a struct/body",
            ));
        };
        let mut buf = Vec::with_capacity(256);
        emit_scalar_body(fields, 0, &self.opts, &mut buf)?;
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

fn push_indent(depth: usize, opts: &WriteOptions, out: &mut Vec<u8>) {
    if depth == 0 {
        return;
    }
    let (n, ch) = if opts.tab {
        (depth, b'\t')
    } else {
        (
            depth * usize::from(if opts.indent == 0 { 2 } else { opts.indent }),
            b' ',
        )
    };
    out.resize(out.len() + n, ch);
}

fn emit_obj_key(key: &str, ascii: bool, out: &mut Vec<u8>) {
    if is_hcl_ident(key) {
        out.extend_from_slice(key.as_bytes());
    } else {
        write_hcl_quoted_string(key.as_bytes(), ascii, true, out);
    }
}

struct HclEmitCtx<'a> {
    tape: &'a TreeTape<'a>,
    facts: Option<&'a TreeFacts>,
    opts: &'a WriteOptions,
    out: &'a mut Vec<u8>,
    scratch: Vec<u8>,
}

impl<'a> HclEmitCtx<'a> {
    fn style_of(&self, idx: usize) -> Option<FactStyle> {
        self.facts?
            .facts_for(idx as u32)
            .iter()
            .find_map(|e| match e.kind {
                FactKind::Style(st) => Some(st),
                _ => None,
            })
    }

    fn emit_comments_for(&mut self, idx: usize, depth: usize) {
        let Some(facts) = self.facts else { return };
        let src = self.tape.src();
        for e in facts.facts_for(idx as u32) {
            if let FactKind::Comment(span) = e.kind
                && let Some(raw) = facts.resolve_span(span, src)
                && !raw.is_empty()
            {
                push_indent(depth, self.opts, self.out);
                if !raw.starts_with(b"#") && !raw.starts_with(b"//") && !raw.starts_with(b"/*") {
                    self.out.extend_from_slice(b"# ");
                }
                self.out.extend_from_slice(raw);
                self.out.push(b'\n');
            }
        }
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
            _ => Err(WriteError::UnsupportedValue("unspellable HCL key")),
        }
    }

    fn collect_members(
        &mut self,
        obj_idx: usize,
    ) -> Result<Vec<(String, usize, usize)>, WriteError> {
        let nodes = self.tape.nodes();
        let (end, mut members, mut ki) = (
            obj_idx + nodes[obj_idx].n() as usize,
            Vec::new(),
            obj_idx + 1,
        );
        while ki < end {
            let k = self.decode_key(nodes[ki])?;
            let vi = self.tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            members.push((k, ki, vi));
            ki = self.tape.next_sibling(vi);
        }
        if self.opts.sort_keys {
            members.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        }
        Ok(members)
    }

    fn emit_body(&mut self, obj_idx: usize, depth: usize) -> Result<(), WriteError> {
        let nodes = self.tape.nodes();
        for (key, k_idx, v_idx) in self.collect_members(obj_idx)? {
            if is_hcl_ident(&key)
                && matches!(
                    self.style_of(v_idx),
                    Some(FactStyle::Block | FactStyle::Implicit)
                )
                && matches!(
                    nodes[v_idx].kind(),
                    Some(NodeKind::Object | NodeKind::Array)
                )
            {
                let mut labels = Vec::new();
                self.emit_block_group(&key, &mut labels, v_idx, depth)?;
                continue;
            }
            if !is_hcl_ident(&key) {
                return Err(WriteError::UnsupportedValue(
                    "HCL body attribute name must be a valid identifier",
                ));
            }
            self.emit_comments_for(k_idx, depth);
            push_indent(depth, self.opts, self.out);
            self.out.extend_from_slice(key.as_bytes());
            self.out.extend_from_slice(b" = ");
            self.emit_expr(v_idx, depth)?;
            self.out.push(b'\n');
        }
        Ok(())
    }

    fn emit_block_group(
        &mut self,
        btype: &str,
        labels: &mut Vec<String>,
        val_idx: usize,
        depth: usize,
    ) -> Result<(), WriteError> {
        let vn = self.tape.nodes()[val_idx];
        match (vn.kind(), self.style_of(val_idx)) {
            (Some(NodeKind::Object), Some(FactStyle::Implicit)) => {
                for (lbl, _, sub_idx) in self.collect_members(val_idx)? {
                    labels.push(lbl);
                    self.emit_block_group(btype, labels, sub_idx, depth)?;
                    labels.pop();
                }
                Ok(())
            }
            (Some(NodeKind::Array), Some(FactStyle::Implicit)) => {
                let (end, mut ci) = (val_idx + vn.n() as usize, val_idx + 1);
                while ci < end {
                    self.emit_block_group(btype, labels, ci, depth)?;
                    ci = self.tape.next_sibling(ci);
                }
                Ok(())
            }
            (Some(NodeKind::Object), _) => {
                self.emit_comments_for(val_idx, depth);
                push_indent(depth, self.opts, self.out);
                self.out.extend_from_slice(btype.as_bytes());
                for lbl in labels.iter() {
                    self.out.push(b' ');
                    write_hcl_quoted_string(lbl.as_bytes(), self.opts.ascii, true, self.out);
                }
                self.out.extend_from_slice(b" {\n");
                self.emit_body(val_idx, depth + 1)?;
                push_indent(depth, self.opts, self.out);
                self.out.extend_from_slice(b"}\n");
                Ok(())
            }
            _ => Err(WriteError::UnsupportedValue("invalid HCL block body")),
        }
    }

    fn emit_expr(&mut self, idx: usize, depth: usize) -> Result<(), WriteError> {
        let n = self.tape.nodes()[idx];
        match n.kind() {
            Some(NodeKind::Null) => {
                self.out.extend_from_slice(b"null");
                Ok(())
            }
            Some(NodeKind::True) => {
                self.out.extend_from_slice(b"true");
                Ok(())
            }
            Some(NodeKind::False) => {
                self.out.extend_from_slice(b"false");
                Ok(())
            }
            Some(NodeKind::Int) => {
                write_i64_bytes(n.lo() as i64, self.out);
                Ok(())
            }
            Some(NodeKind::Uint) => {
                write_u64_bytes(n.lo(), self.out);
                Ok(())
            }
            Some(NodeKind::Float) => {
                let f = f64::from_bits(n.lo());
                if !f.is_finite() {
                    return Err(WriteError::UnsupportedValue(
                        "HCL does not support NaN or Infinity",
                    ));
                }
                write_f64_display_bytes(f, self.out);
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
            Some(NodeKind::String) => {
                let mut tmp = Vec::new();
                let raw = if (n.flags() & node_flags::NEEDS_DECODE) == 0 {
                    self.tape.raw_bytes(n).unwrap_or(&[])
                } else {
                    let _ = self.tape.decode_string(n, &mut tmp);
                    tmp.as_slice()
                };
                if self.style_of(idx) == Some(FactStyle::Plain) {
                    self.out.extend_from_slice(raw);
                } else {
                    let esc_tpl = !raw.windows(2).any(|w| w == b"${" || w == b"%{");
                    write_hcl_quoted_string(raw, self.opts.ascii, esc_tpl, self.out);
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
                    self.emit_expr(ci, depth + 1)?;
                    ci = self.tape.next_sibling(ci);
                }
                self.out.push(b']');
                Ok(())
            }
            Some(NodeKind::Object) => {
                let members = self.collect_members(idx)?;
                if members.is_empty() {
                    self.out.extend_from_slice(b"{}");
                    return Ok(());
                }
                if self.opts.compact {
                    self.out.extend_from_slice(b"{ ");
                    for (i, (k, _, vi)) in members.iter().enumerate() {
                        if i > 0 {
                            self.out.extend_from_slice(b", ");
                        }
                        emit_obj_key(k, self.opts.ascii, self.out);
                        self.out.extend_from_slice(b" = ");
                        self.emit_expr(*vi, depth + 1)?;
                    }
                    self.out.extend_from_slice(b" }");
                    return Ok(());
                }
                self.out.extend_from_slice(b"{\n");
                for (k, _, vi) in members {
                    push_indent(depth + 1, self.opts, self.out);
                    emit_obj_key(&k, self.opts.ascii, self.out);
                    self.out.extend_from_slice(b" = ");
                    self.emit_expr(vi, depth + 1)?;
                    self.out.push(b'\n');
                }
                push_indent(depth, self.opts, self.out);
                self.out.push(b'}');
                Ok(())
            }
            _ => Err(WriteError::UnsupportedValue(
                "unsupported node kind for HCL",
            )),
        }
    }
}

#[cfg(feature = "__columnar")]
fn emit_scalar_body(
    fields: &[(alloc::boxed::Box<str>, ScalarValue)],
    depth: usize,
    opts: &WriteOptions,
    out: &mut Vec<u8>,
) -> Result<(), WriteError> {
    let mut ordered: Vec<_> = fields.iter().collect();
    if opts.sort_keys {
        ordered.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    }
    for (k, v) in ordered {
        if !is_hcl_ident(k) {
            return Err(WriteError::UnsupportedValue(
                "HCL body attribute name must be a valid identifier",
            ));
        }
        push_indent(depth, opts, out);
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b" = ");
        emit_scalar_expr(v, depth, opts, out)?;
        out.push(b'\n');
    }
    Ok(())
}

#[cfg(feature = "__columnar")]
fn emit_scalar_expr(
    v: &ScalarValue,
    depth: usize,
    opts: &WriteOptions,
    out: &mut Vec<u8>,
) -> Result<(), WriteError> {
    match v {
        ScalarValue::Null => {
            out.extend_from_slice(b"null");
            Ok(())
        }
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
        ScalarValue::UInt64(n) => {
            write_u64_bytes(*n, out);
            Ok(())
        }
        ScalarValue::Float64(f) if f.is_finite() => {
            write_f64_display_bytes(*f, out);
            Ok(())
        }
        ScalarValue::Utf8(s) => {
            write_hcl_quoted_string(s.as_bytes(), opts.ascii, true, out);
            Ok(())
        }
        ScalarValue::List(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(b", ");
                }
                emit_scalar_expr(item, depth + 1, opts, out)?;
            }
            out.push(b']');
            Ok(())
        }
        ScalarValue::Struct(fields) => {
            if fields.is_empty() {
                out.extend_from_slice(b"{}");
                return Ok(());
            }
            out.extend_from_slice(b"{\n");
            for (k, fv) in fields {
                push_indent(depth + 1, opts, out);
                emit_obj_key(k, opts.ascii, out);
                out.extend_from_slice(b" = ");
                emit_scalar_expr(fv, depth + 1, opts, out)?;
                out.push(b'\n');
            }
            push_indent(depth, opts, out);
            out.push(b'}');
            Ok(())
        }
        _ => Err(WriteError::UnsupportedValue(
            "unsupported scalar value for HCL",
        )),
    }
}
