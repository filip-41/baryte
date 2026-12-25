//! Streaming HCL2 writer implementing [`crate::model::write::FormatWriter`] (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`) with iterative traversal, idiomatic block reconstruction, template
//! escaping, cross-format safety, and comment preservation.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::host::ByteWrite;
use crate::model::cst::helpers::{
    collect_tape_members, decode_tape_key, decode_tape_raw_or_alloc, define_config_writer,
    finish_buf_write, push_write_indent, tape_style_of, write_ts64_bytes,
};
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError as WE, WriteOptions, WriteReport, present_facts, write_date32_bytes,
    write_f64_display_bytes, write_i64_bytes, write_u64_bytes,
};
use crate::model::{NodeKind as NK, TreeTape};

use super::scalar::{is_hcl_ident, write_hcl_quoted_string, write_hcl_template_string};

define_config_writer!(
    HclWriter,
    FormatId::Hcl,
    true,
    true,
    |w: &mut HclWriter, tape, facts, out| {
        let dropped = present_facts(tape, facts)
            - FactMask::COMMENT
                .union(FactMask::STYLE)
                .union(FactMask::TEMPLATE_EXPR);
        if tape.nodes().first().and_then(|n| n.kind()) != Some(NK::Object) {
            return Err(WE::UnsupportedValue(
                "HCL root document must be an object/body",
            ));
        }
        let mut buf = Vec::with_capacity(256);
        HclEmitCtx {
            tape,
            facts,
            opts: &w.opts,
            out: &mut buf,
            scratch: Vec::new(),
        }
        .emit_root()?;
        finish_buf_write(&buf, out, &mut w.bytes_written, dropped)
    }
);

/// Convenience helper writing `tape` (and optional `facts`) as HCL2 to `out`.
pub fn write_hcl(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: WriteOptions,
    out: &mut dyn ByteWrite,
) -> Result<WriteReport, WE> {
    let mut w = HclWriter::new(opts)?;
    let r = w.write_tree(tape, facts, out)?;
    let _ = w.finish(out)?;
    Ok(r)
}

fn emit_obj_key(k: &str, ascii: bool, out: &mut Vec<u8>) {
    if is_hcl_ident(k) {
        out.extend_from_slice(k.as_bytes());
    } else {
        write_hcl_quoted_string(k.as_bytes(), ascii, true, out);
    }
}

enum WFrame {
    Body(Vec<(String, usize, usize)>, usize, usize, bool),
    Blk(String, Vec<String>, usize, usize),
    Expr(usize, usize, bool),
    Arr(usize, usize, bool, usize, bool),
    Obj(Vec<(String, usize)>, usize, usize, bool, bool),
}

struct HclEmitCtx<'a> {
    tape: &'a TreeTape<'a>,
    facts: Option<&'a TreeFacts>,
    opts: &'a WriteOptions,
    out: &'a mut Vec<u8>,
    scratch: Vec<u8>,
}

impl<'a> HclEmitCtx<'a> {
    fn style_of(&self, i: usize) -> Option<FactStyle> {
        tape_style_of(self.facts, i)
    }

    fn emit_comments(&mut self, i: usize, d: usize) {
        let Some(f) = self.facts else { return };
        let src = self.tape.src();
        for e in f.facts_for(i as u32) {
            if let FactKind::Comment(sp) = e.kind
                && let Some(raw) = f.resolve_span(sp, src)
                && !raw.is_empty()
            {
                let is_single_bc = raw.len() >= 4
                    && raw.starts_with(b"/*")
                    && raw.ends_with(b"*/")
                    && !raw[2..raw.len() - 2].windows(2).any(|w| w == b"*/");
                if is_single_bc {
                    push_write_indent(self.out, d, self.opts, 2);
                    self.out.extend_from_slice(raw);
                    self.out.push(b'\n');
                } else {
                    for line in raw.split(|&b| b == b'\n') {
                        let line = line.strip_suffix(b"\r").unwrap_or(line);
                        push_write_indent(self.out, d, self.opts, 2);
                        if !line.starts_with(b"#") && !line.starts_with(b"//") {
                            self.out.extend_from_slice(b"# ");
                        }
                        self.out.extend_from_slice(line);
                        self.out.push(b'\n');
                    }
                }
            }
        }
    }

    fn all_body_keys_valid(&mut self, idx: usize) -> bool {
        let n = self.tape.nodes()[idx];
        let (end, mut ki) = (idx + n.n() as usize, idx + 1);
        while ki < end {
            if !decode_tape_key(self.tape, self.tape.nodes()[ki], &mut self.scratch)
                .is_ok_and(|k| is_hcl_ident(&k))
            {
                return false;
            }
            let vi = self.tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            ki = self.tape.next_sibling(vi);
        }
        true
    }

    fn can_emit_block(&mut self, root_idx: usize) -> bool {
        let mut st = vec![(root_idx, 0usize)];
        let mut expected_depth: Option<usize> = None;
        while let Some((idx, depth)) = st.pop() {
            if depth > 32 {
                return false;
            }
            let n = self.tape.nodes()[idx];
            match (n.kind(), self.style_of(idx)) {
                (Some(NK::Object), Some(FactStyle::Implicit)) => {
                    let (end, mut ki, mut any) = (idx + n.n() as usize, idx + 1, false);
                    while ki < end {
                        if decode_tape_key(self.tape, self.tape.nodes()[ki], &mut self.scratch)
                            .is_err()
                        {
                            return false;
                        }
                        let vi = self.tape.next_sibling(ki);
                        if vi >= end {
                            break;
                        }
                        any = true;
                        st.push((vi, depth + 1));
                        ki = self.tape.next_sibling(vi);
                    }
                    if !any {
                        return false;
                    }
                }
                (Some(NK::Array), Some(FactStyle::Implicit)) => {
                    if expected_depth.is_some_and(|e| e != depth) {
                        return false;
                    }
                    expected_depth = Some(depth);
                    let (end, mut ci, mut any) = (idx + n.n() as usize, idx + 1, false);
                    while ci < end {
                        let cn = self.tape.nodes()[ci];
                        if cn.kind() != Some(NK::Object)
                            || self.style_of(ci) != Some(FactStyle::Block)
                            || !self.all_body_keys_valid(ci)
                        {
                            return false;
                        }
                        any = true;
                        ci = self.tape.next_sibling(ci);
                    }
                    if !any {
                        return false;
                    }
                }
                (Some(NK::Object), Some(FactStyle::Block)) => {
                    if expected_depth.is_some_and(|e| e != depth) {
                        return false;
                    }
                    expected_depth = Some(depth);
                    if !self.all_body_keys_valid(idx) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        expected_depth.is_some()
    }

    fn emit_root(&mut self) -> Result<(), WE> {
        self.emit_comments(0, 0);
        let root_ms = collect_tape_members(self.tape, 0, self.opts.sort_keys, &mut self.scratch)?;
        let mut st = vec![WFrame::Body(root_ms, 0, 0, false)];
        while let Some(top) = st.last_mut() {
            match top {
                WFrame::Body(ms, n, d, _) if *n < ms.len() => {
                    let ((key, ki, vi), d) = (ms[*n].clone(), *d);
                    *n += 1;
                    if is_hcl_ident(&key)
                        && matches!(
                            self.style_of(vi),
                            Some(FactStyle::Block | FactStyle::Implicit)
                        )
                        && self.can_emit_block(vi)
                    {
                        st.push(WFrame::Blk(key, Vec::new(), vi, d));
                        continue;
                    }
                    if !is_hcl_ident(&key) {
                        return Err(WE::UnsupportedValue(
                            "HCL body attribute name must be a valid identifier",
                        ));
                    }
                    self.emit_comments(ki, d);
                    push_write_indent(self.out, d, self.opts, 2);
                    self.out.extend_from_slice(key.as_bytes());
                    self.out.extend_from_slice(b" = ");
                    st.push(WFrame::Expr(vi, d, true));
                }
                WFrame::Body(_, _, d, cb) => {
                    let (cb, d) = (*cb, *d);
                    st.pop();
                    if cb {
                        push_write_indent(self.out, d.saturating_sub(1), self.opts, 2);
                        self.out.extend_from_slice(b"}\n");
                    }
                }
                WFrame::Blk(..) => {
                    let Some(WFrame::Blk(bt, ls, vi, d)) = st.pop() else {
                        unreachable!()
                    };
                    let vn = self.tape.nodes()[vi];
                    match (vn.kind(), self.style_of(vi)) {
                        (Some(NK::Object), Some(FactStyle::Implicit)) => {
                            let ms = collect_tape_members(
                                self.tape,
                                vi,
                                self.opts.sort_keys,
                                &mut self.scratch,
                            )?;
                            for (lbl, _, si) in ms.into_iter().rev() {
                                let mut sl = ls.clone();
                                sl.push(lbl);
                                st.push(WFrame::Blk(bt.clone(), sl, si, d));
                            }
                        }
                        (Some(NK::Array), Some(FactStyle::Implicit)) => {
                            let (end, mut ci, mut items) =
                                (vi + vn.n() as usize, vi + 1, Vec::new());
                            while ci < end {
                                items.push(ci);
                                ci = self.tape.next_sibling(ci);
                            }
                            for ci in items.into_iter().rev() {
                                st.push(WFrame::Blk(bt.clone(), ls.clone(), ci, d));
                            }
                        }
                        (Some(NK::Object), _) => {
                            self.emit_comments(vi, d);
                            push_write_indent(self.out, d, self.opts, 2);
                            self.out.extend_from_slice(bt.as_bytes());
                            for l in &ls {
                                self.out.push(b' ');
                                write_hcl_quoted_string(
                                    l.as_bytes(),
                                    self.opts.ascii,
                                    true,
                                    self.out,
                                );
                            }
                            self.out.extend_from_slice(b" {\n");
                            let ms = collect_tape_members(
                                self.tape,
                                vi,
                                self.opts.sort_keys,
                                &mut self.scratch,
                            )?;
                            st.push(WFrame::Body(ms, 0, d + 1, true));
                        }
                        _ => return Err(WE::UnsupportedValue("invalid HCL block body")),
                    }
                }
                WFrame::Expr(i, d, nl) => {
                    let (idx, d, nl) = (*i, *d, *nl);
                    st.pop();
                    let n = self.tape.nodes()[idx];
                    match n.kind() {
                        Some(NK::Null) => self.out.extend_from_slice(b"null"),
                        Some(NK::True) => self.out.extend_from_slice(b"true"),
                        Some(NK::False) => self.out.extend_from_slice(b"false"),
                        Some(NK::Int) => write_i64_bytes(n.lo() as i64, self.out),
                        Some(NK::Uint) => write_u64_bytes(n.lo(), self.out),
                        Some(NK::Float) => {
                            let f = f64::from_bits(n.lo());
                            if !f.is_finite() {
                                return Err(WE::UnsupportedValue(
                                    "HCL does not support NaN or Infinity",
                                ));
                            }
                            write_f64_display_bytes(f, self.out);
                        }
                        Some(NK::Number) => self.out.extend_from_slice(
                            self.tape
                                .raw_bytes(n)
                                .ok_or(WE::UnsupportedValue("invalid number"))?,
                        ),
                        Some(NK::Date32) => {
                            self.out.push(b'"');
                            write_date32_bytes(n.lo() as i32, self.out);
                            self.out.push(b'"');
                        }
                        Some(NK::Timestamp64) => {
                            self.out.push(b'"');
                            write_ts64_bytes(n.lo() as i64, n.n(), self.out);
                            self.out.push(b'"');
                        }
                        Some(NK::String) => {
                            let mut tmp = Vec::new();
                            let raw = decode_tape_raw_or_alloc(self.tape, n, &mut tmp);
                            match self.style_of(idx) {
                                Some(FactStyle::RawExpr) => self.out.extend_from_slice(raw),
                                Some(FactStyle::Template) => {
                                    write_hcl_template_string(raw, self.opts.ascii, self.out);
                                }
                                _ => write_hcl_quoted_string(raw, self.opts.ascii, true, self.out),
                            }
                        }
                        Some(NK::Array) => {
                            self.out.push(b'[');
                            st.push(WFrame::Arr(idx + 1, idx + n.n() as usize, true, d, nl));
                            continue;
                        }
                        Some(NK::Object) => {
                            let ms: Vec<_> = collect_tape_members(
                                self.tape,
                                idx,
                                self.opts.sort_keys,
                                &mut self.scratch,
                            )?
                            .into_iter()
                            .map(|(k, _, vi)| (k, vi))
                            .collect();
                            if ms.is_empty() {
                                self.out.extend_from_slice(b"{}");
                            } else {
                                let cmp = self.opts.compact;
                                self.out.extend_from_slice(if cmp { b"{ " } else { b"{\n" });
                                st.push(WFrame::Obj(ms, 0, d, cmp, nl));
                                continue;
                            }
                        }
                        _ => return Err(WE::UnsupportedValue("unsupported node kind for HCL")),
                    }
                    if nl {
                        self.out.push(b'\n');
                    }
                }
                WFrame::Arr(c, e, first, d, _) if *c < *e => {
                    if !*first {
                        self.out.extend_from_slice(b", ");
                    }
                    *first = false;
                    let (it, nd) = (*c, *d + 1);
                    *c = self.tape.next_sibling(it);
                    st.push(WFrame::Expr(it, nd, false));
                }
                WFrame::Arr(.., nl) => {
                    let nl = *nl;
                    st.pop();
                    self.out.push(b']');
                    if nl {
                        self.out.push(b'\n');
                    }
                }
                WFrame::Obj(ms, n, d, cmp, _) if *n < ms.len() => {
                    let ((k, vi), i, d, cmp) = (ms[*n].clone(), *n, *d, *cmp);
                    *n += 1;
                    if cmp {
                        if i > 0 {
                            self.out.extend_from_slice(b", ");
                        }
                    } else {
                        push_write_indent(self.out, d + 1, self.opts, 2);
                    }
                    emit_obj_key(&k, self.opts.ascii, self.out);
                    self.out.extend_from_slice(b" = ");
                    st.push(WFrame::Expr(vi, d + 1, !cmp));
                }
                WFrame::Obj(_, _, d, cmp, nl) => {
                    let (d, cmp, nl) = (*d, *cmp, *nl);
                    st.pop();
                    if cmp {
                        self.out.extend_from_slice(b" }");
                    } else {
                        push_write_indent(self.out, d, self.opts, 2);
                        self.out.push(b'}');
                    }
                    if nl {
                        self.out.push(b'\n');
                    }
                }
            }
        }
        Ok(())
    }
}
