//! Streaming TOML 1.0/1.1 writer implementing [`crate::model::write::FormatWriter`]
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`) with iterative traversal, comment sanitization,
//! and style preservation.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::host::ByteWrite;
use crate::model::cst::helpers::{
    collect_tape_members, decode_tape_raw_or_alloc, finish_buf_write, impl_config_format_writer,
    push_write_indent, tape_style_of, write_ts64_bytes,
};
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError as WE, WriteOptions, WriteReport, present_facts, write_date32_bytes,
    write_i64_bytes, write_u64_bytes,
};
use crate::model::{NodeKind as NK, TreeTape};

use super::TomlSpec;
use super::scalar::{
    can_single_quote, is_plain_toml_ascii, is_valid_bare_key, parse_toml_datetime,
    parse_toml_number, write_toml_basic_string, write_toml_f64,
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
    pub fn new(opts: WriteOptions) -> Result<Self, WE> {
        Self::with_spec(TomlSpec::V1_1, opts)
    }
    /// Creates a new [`TomlWriter`] targeting an explicit [`TomlSpec`].
    pub fn with_spec(spec: TomlSpec, opts: WriteOptions) -> Result<Self, WE> {
        if opts.indent > 7 {
            Err(WE::BadOption("indent must be between 0 and 7"))
        } else {
            Ok(Self {
                opts,
                spec,
                bytes_written: 0,
            })
        }
    }
}

/// Convenience helper writing `tape` (and optional `facts`) as TOML to `out`.
pub fn write_toml(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: WriteOptions,
    out: &mut dyn ByteWrite,
) -> Result<WriteReport, WE> {
    let mut w = TomlWriter::new(opts)?;
    let r = w.write_tree(tape, facts, out)?;
    let _ = w.finish(out)?;
    Ok(r)
}

fn emit_key_raw(k: &str, ascii: bool, out: &mut Vec<u8>) {
    if is_valid_bare_key(k) {
        out.extend_from_slice(k.as_bytes());
    } else {
        write_toml_basic_string(k.as_bytes(), ascii, out);
    }
}

fn emit_dotted(path: &[String], ascii: bool, out: &mut Vec<u8>) {
    for (i, s) in path.iter().enumerate() {
        if i > 0 {
            out.push(b'.');
        }
        emit_key_raw(s, ascii, out);
    }
}

impl_config_format_writer!(
    TomlWriter,
    FormatId::Toml,
    true,
    |w: &mut TomlWriter, tape, facts, out| {
        let dropped = present_facts(tape, facts) - FactMask::COMMENT.union(FactMask::STYLE);
        if tape.nodes().first().and_then(|n| n.kind()) != Some(NK::Object) {
            return Err(WE::UnsupportedValue(
                "TOML root document must be an object/table",
            ));
        }
        let mut buf = Vec::with_capacity(256);
        TomlEmitCtx {
            tape,
            facts,
            opts: &w.opts,
            spec: w.spec,
            out: &mut buf,
            wrote: false,
            scratch: Vec::new(),
        }
        .emit_root()?;
        finish_buf_write(&buf, out, &mut w.bytes_written, dropped)
    }
);

struct TableJob(
    usize,
    Vec<String>,
    usize,
    Option<(usize, Option<usize>, bool)>,
);
enum InlineJob {
    Val(usize),
    Arr(usize, usize, bool),
    Obj(Vec<(String, usize)>, usize),
}

struct TomlEmitCtx<'a> {
    tape: &'a TreeTape<'a>,
    facts: Option<&'a TreeFacts>,
    opts: &'a WriteOptions,
    spec: TomlSpec,
    out: &'a mut Vec<u8>,
    wrote: bool,
    scratch: Vec<u8>,
}

impl<'a> TomlEmitCtx<'a> {
    fn style_of(&self, i: usize) -> Option<FactStyle> {
        tape_style_of(self.facts, i)
    }

    fn has_temporal_tag(&self, i: usize) -> bool {
        let Some(f) = self.facts else {
            return false;
        };
        let Ok(ni) = u32::try_from(i) else {
            return false;
        };
        let src = self.tape.src();
        f.facts_for(ni).iter().any(|e| {
            matches!(e.kind, FactKind::YamlTag(sp) if matches!(
                f.resolve_span(sp, src),
                Some(b"!!timestamp" | b"tag:yaml.org,2002:timestamp")
            ))
        })
    }

    fn push_indent(&mut self, d: usize) {
        if !self.opts.compact {
            push_write_indent(self.out, d, self.opts, 0);
        }
    }

    fn push_sanitized_comment_line(&mut self, line: &[u8], force_hash: bool) {
        if force_hash || !line.starts_with(b"#") {
            self.out.extend_from_slice(b"# ");
        }
        for &b in line {
            self.out.push(if b < 0x80 && !is_plain_toml_ascii(b) {
                b' '
            } else {
                b
            });
        }
    }

    fn emit_comments(&mut self, i: usize, ind: usize) {
        let Some(f) = self.facts else { return };
        let Ok(ni) = u32::try_from(i) else { return };
        let src = self.tape.src();
        for e in f.facts_for(ni) {
            if let FactKind::Comment(sp) = e.kind
                && let Some(raw) = f.resolve_span(sp, src)
                && !raw.is_empty()
            {
                for (li, line) in raw.split(|&b| b == b'\n').enumerate() {
                    let line = line.strip_suffix(b"\r").unwrap_or(line);
                    self.push_indent(ind);
                    self.push_sanitized_comment_line(line, li > 0);
                    self.out.push(b'\n');
                    self.wrote = true;
                }
            }
        }
    }

    fn emit_inline_comments(&mut self, i: usize, ind: usize) {
        let Some(f) = self.facts else { return };
        let Ok(ni) = u32::try_from(i) else { return };
        let src = self.tape.src();
        let mut first = true;
        for e in f.facts_for(ni) {
            if let FactKind::Comment(sp) = e.kind
                && let Some(raw) = f.resolve_span(sp, src)
                && !raw.is_empty()
            {
                for (li, line) in raw.split(|&b| b == b'\n').enumerate() {
                    let line = line.strip_suffix(b"\r").unwrap_or(line);
                    if first {
                        self.out.push(b' ');
                        self.push_sanitized_comment_line(line, li > 0);
                        first = false;
                    } else {
                        self.out.push(b'\n');
                        self.push_indent(ind);
                        self.push_sanitized_comment_line(line, li > 0);
                    }
                }
            }
        }
    }

    fn is_aot(&self, ai: usize) -> bool {
        let (ns, arr) = (self.tape.nodes(), self.tape.nodes()[ai]);
        if arr.kind() != Some(NK::Array) || self.style_of(ai) == Some(FactStyle::Flow) {
            return false;
        }
        let (end, mut ci) = (ai + arr.n() as usize, ai + 1);
        if ci >= end {
            return false;
        }
        while ci < end {
            if ns[ci].kind() != Some(NK::Object) {
                return false;
            }
            ci = self.tape.next_sibling(ci);
        }
        true
    }

    fn has_direct(&self, oi: usize) -> bool {
        let ns = self.tape.nodes();
        let (end, mut ki, mut cnt) = (oi + ns[oi].n() as usize, oi + 1, 0);
        while ki < end {
            let vi = self.tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            cnt += 1;
            let sub = (ns[vi].kind() == Some(NK::Object)
                && self.style_of(vi) != Some(FactStyle::Flow))
                || (ns[vi].kind() == Some(NK::Array) && self.is_aot(vi));
            if !sub {
                return true;
            }
            ki = self.tape.next_sibling(vi);
        }
        cnt == 0
    }

    fn emit_root(&mut self) -> Result<(), WE> {
        let mut work = vec![TableJob(0, Vec::new(), 0, None)];
        while let Some(TableJob(oi, path, mut d, hdr)) = work.pop() {
            if let Some((ki, arr_idx, aot)) = hdr {
                let emit_h =
                    aot || self.style_of(oi) != Some(FactStyle::Implicit) || self.has_direct(oi);
                if emit_h {
                    if self.wrote {
                        self.out.push(b'\n');
                    }
                    if !aot || arr_idx.is_some() {
                        self.emit_comments(ki, d);
                    }
                    if let Some(ai) = arr_idx {
                        self.emit_comments(ai, d);
                    }
                    self.emit_comments(oi, d);
                    self.push_indent(d);
                    self.out.extend_from_slice(if aot { b"[[" } else { b"[" });
                    emit_dotted(&path, self.opts.ascii, self.out);
                    self.out
                        .extend_from_slice(if aot { b"]]\n" } else { b"]\n" });
                    self.wrote = true;
                    d += 1;
                }
            } else {
                self.emit_comments(oi, d);
            }
            let ns = self.tape.nodes();
            let ms = collect_tape_members(self.tape, oi, self.opts.sort_keys, &mut self.scratch)?;
            let mut subs = Vec::new();
            for (k, ki, vi) in ms {
                match ns[vi].kind() {
                    Some(NK::Object) if self.style_of(vi) != Some(FactStyle::Flow) => {
                        subs.push((k, ki, vi, false))
                    }
                    Some(NK::Array) if self.is_aot(vi) => subs.push((k, ki, vi, true)),
                    _ => {
                        self.emit_comments(ki, d);
                        let v_end = vi.saturating_add(ns[vi].n().max(1) as usize).min(ns.len());
                        for ci in (vi + 1)..v_end {
                            self.emit_comments(ci, d);
                        }
                        self.push_indent(d);
                        emit_key_raw(&k, self.opts.ascii, self.out);
                        self.out.extend_from_slice(b" = ");
                        self.emit_inline(vi)?;
                        self.emit_inline_comments(vi, d);
                        self.out.push(b'\n');
                        self.wrote = true;
                    }
                }
            }
            let mut q = Vec::new();
            for (k, ki, vi, aot) in subs {
                let mut sp = path.clone();
                sp.push(k);
                if aot {
                    let (ea, mut el, mut first_el) = (vi + ns[vi].n() as usize, vi + 1, true);
                    while el < ea {
                        let arr_owner = first_el.then_some(vi);
                        first_el = false;
                        q.push(TableJob(el, sp.clone(), d, Some((ki, arr_owner, true))));
                        el = self.tape.next_sibling(el);
                    }
                } else {
                    q.push(TableJob(vi, sp, d, Some((ki, None, false))));
                }
            }
            work.extend(q.into_iter().rev());
        }
        Ok(())
    }

    fn emit_inline(&mut self, root_idx: usize) -> Result<(), WE> {
        let mut st = vec![InlineJob::Val(root_idx)];
        while let Some(top) = st.last_mut() {
            match top {
                InlineJob::Val(i) => {
                    let (idx, n) = (*i, self.tape.nodes()[*i]);
                    st.pop();
                    match n.kind() {
                        Some(NK::Null) => {
                            return Err(WE::UnsupportedValue("TOML does not support null"));
                        }
                        Some(NK::True) => self.out.extend_from_slice(b"true"),
                        Some(NK::False) => self.out.extend_from_slice(b"false"),
                        Some(NK::Int) => {
                            let v = n.lo() as i64;
                            let styled = (v >= 0)
                                .then(|| match self.style_of(idx) {
                                    Some(FactStyle::Hex) => Some(alloc::format!("0x{v:x}")),
                                    Some(FactStyle::Octal) => Some(alloc::format!("0o{v:o}")),
                                    Some(FactStyle::Binary) => Some(alloc::format!("0b{v:b}")),
                                    _ => None,
                                })
                                .flatten();
                            if let Some(s) = styled {
                                self.out.extend_from_slice(s.as_bytes());
                            } else {
                                write_i64_bytes(v, self.out);
                            }
                        }
                        Some(NK::Uint) if n.lo() <= i64::MAX as u64 => {
                            write_u64_bytes(n.lo(), self.out)
                        }
                        Some(NK::Uint) => {
                            return Err(WE::UnsupportedValue("TOML integers must fit signed i64"));
                        }
                        Some(NK::Float) => write_toml_f64(f64::from_bits(n.lo()), self.out),
                        Some(NK::Number) => {
                            let raw = self
                                .tape
                                .raw_bytes(n)
                                .ok_or(WE::UnsupportedValue("invalid number"))?;
                            let _ = parse_toml_number(raw).map_err(|_| {
                                WE::UnsupportedValue("TOML integers must fit signed i64")
                            })?;
                            self.out.extend_from_slice(raw);
                        }
                        Some(NK::Date32) => write_date32_bytes(n.lo() as i32, self.out),
                        Some(NK::Timestamp64) => write_ts64_bytes(n.lo() as i64, n.n(), self.out),
                        Some(NK::String) => {
                            let mut tmp = Vec::new();
                            let raw = decode_tape_raw_or_alloc(self.tape, n, &mut tmp);
                            if (self.style_of(idx) == Some(FactStyle::Temporal)
                                || self.has_temporal_tag(idx))
                                && parse_toml_datetime(raw, self.spec).is_ok()
                            {
                                self.out.extend_from_slice(raw);
                            } else if self.style_of(idx) == Some(FactStyle::Single)
                                && core::str::from_utf8(raw)
                                    .is_ok_and(|s| can_single_quote(s, self.opts.ascii))
                            {
                                self.out.push(b'\'');
                                self.out.extend_from_slice(raw);
                                self.out.push(b'\'');
                            } else {
                                write_toml_basic_string(raw, self.opts.ascii, self.out);
                            }
                        }
                        Some(NK::Array) => {
                            self.out.push(b'[');
                            st.push(InlineJob::Arr(idx + 1, idx + n.n() as usize, true));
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
                                self.out.extend_from_slice(b"{ ");
                                st.push(InlineJob::Obj(ms, 0));
                            }
                        }
                        _ => return Err(WE::UnsupportedValue("unsupported node kind for TOML")),
                    }
                }
                InlineJob::Arr(c, e, first) if *c < *e => {
                    if !*first {
                        self.out.extend_from_slice(b", ");
                    }
                    *first = false;
                    let it = *c;
                    *c = self.tape.next_sibling(it);
                    st.push(InlineJob::Val(it));
                }
                InlineJob::Arr(..) => {
                    self.out.push(b']');
                    st.pop();
                }
                InlineJob::Obj(ms, n) if *n < ms.len() => {
                    if *n > 0 {
                        self.out.extend_from_slice(b", ");
                    }
                    let (ref k, vi) = ms[*n];
                    emit_key_raw(k, self.opts.ascii, self.out);
                    self.out.extend_from_slice(b" = ");
                    *n += 1;
                    st.push(InlineJob::Val(vi));
                }
                InlineJob::Obj(..) => {
                    self.out.extend_from_slice(b" }");
                    st.pop();
                }
            }
        }
        Ok(())
    }
}
