//! Streaming HCL2 writer implementing [`crate::model::write::FormatWriter`] (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`) with iterative traversal, idiomatic block reconstruction, template
//! escaping, cross-format safety, and comment preservation.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError as WE, WriteOptions, WriteReport, civil_from_days_i64, present_facts,
    write_date32_bytes, write_f64_display_bytes, write_i64_bytes, write_u64_bytes,
};
use crate::model::{Node, NodeKind as NK, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{ScalarValue as SV, TimeUnit};
#[cfg(feature = "__columnar")]
use crate::model::{DemandSink, NodeRole as NR, SinkAction, TapeSink};

use super::scalar::{is_hcl_ident, write_hcl_quoted_string, write_hcl_template_string};
use super::{TAPE_FLAG_HCL_EXPR, TAPE_FLAG_HCL_TEMPLATE};

macro_rules! fns {
    ($($(#[$m:meta])* $vis:vis fn $name:ident ($($a:tt)*) $(-> $r:ty)? = $b:expr;)*) => {$(
        $(#[$m])* $vis fn $name ($($a)*) $(-> $r)? { $b }
    )*};
}

/// Streaming HCL2 writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct HclWriter {
    opts: WriteOptions,
    bytes_written: u64,
}

impl HclWriter {
    fns!(
        /// Creates a new [`HclWriter`] with `opts`.
        pub fn new(opts: WriteOptions) -> Result<Self, WE> = if opts.indent > 7 { Err(WE::BadOption("indent must be between 0 and 7")) } else { Ok(Self { opts, bytes_written: 0 }) };
    );
}

fns!(
    /// Convenience helper writing `tape` (and optional `facts`) as HCL2 to `out`.
    pub fn write_hcl(tape: &TreeTape<'_>, facts: Option<&TreeFacts>, opts: WriteOptions, out: &mut dyn ByteWrite) -> Result<WriteReport, WE> = { let mut w = HclWriter::new(opts)?; let r = w.write_tree(tape, facts, out)?; let _ = w.finish(out)?; Ok(r) };
    fn push_indent(d: usize, opts: &WriteOptions, out: &mut Vec<u8>) = if d > 0 { let (n, ch) = if opts.tab { (d, b'\t') } else { (d * usize::from(if opts.indent == 0 { 2 } else { opts.indent }), b' ') }; out.resize(out.len() + n, ch); };
    fn emit_obj_key(k: &str, ascii: bool, out: &mut Vec<u8>) = if is_hcl_ident(k) { out.extend_from_slice(k.as_bytes()); } else { write_hcl_quoted_string(k.as_bytes(), ascii, true, out); };
    fn write_hcl_ts64(ticks: i64, meta: u32, out: &mut Vec<u8>) = {
        let ((u, tz), t) = (((meta >> 16) & 3, meta & 0xFFFF), i128::from(ticks));
        let (tps, w): (i128, usize) = match u { 0 => (1, 0), 1 => (1_000, 3), 2 => (1_000_000, 6), _ => (1_000_000_000, 9) };
        let (secs, frac) = (t.div_euclid(tps), t.rem_euclid(tps) as u32);
        let (days, sod) = (secs.div_euclid(86_400) as i64, secs.rem_euclid(86_400) as u32);
        let (y, mo, d) = civil_from_days_i64(days);
        out.extend_from_slice(alloc::format!("{y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}", sod / 3600, (sod % 3600) / 60, sod % 60).as_bytes());
        if frac > 0 && w > 0 {
            let f = match w { 3 => alloc::format!(".{frac:03}"), 6 => alloc::format!(".{frac:06}"), _ => alloc::format!(".{frac:09}") };
            out.extend_from_slice(f.trim_end_matches('0').as_bytes());
        }
        if tz != 0 { out.push(b'Z'); }
    };
);

impl FormatWriter for HclWriter {
    fns!(
        #[inline] fn format(&self) -> FormatId = FormatId::Hcl;
        fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WE> = { out.flush()?; Ok(WriteReport { bytes_written: self.bytes_written, dropped_facts: FactMask::NONE }) };
        #[cfg(feature = "__columnar")]
        fn write_scalar(&mut self, value: &SV, out: &mut dyn ByteWrite) -> Result<WriteReport, WE> = { if !matches!(value, SV::Struct(_)) { return Err(WE::UnsupportedValue("HCL root document must be a struct/body")); } let tape = scalar_to_tape(value)?; self.write_tree(&tape, None, out) };
    );

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WE> {
        let dropped = present_facts(tape, facts) - FactMask::COMMENT.union(FactMask::STYLE);
        if tape.nodes().first().and_then(|n| n.kind()) != Some(NK::Object) {
            return Err(WE::UnsupportedValue(
                "HCL root document must be an object/body",
            ));
        }
        let mut buf = Vec::with_capacity(256);
        HclEmitCtx {
            tape,
            facts,
            opts: &self.opts,
            out: &mut buf,
            scratch: Vec::new(),
        }
        .emit_root()?;
        out.write_all(&buf)?;
        let written = buf.len() as u64;
        self.bytes_written += written;
        Ok(WriteReport {
            bytes_written: written,
            dropped_facts: dropped,
        })
    }
}

#[cfg(feature = "__columnar")]
fn scalar_to_tape(root: &SV) -> Result<TreeTape<'static>, WE> {
    enum F<'a> {
        L(&'a [SV], usize),
        S(&'a [(alloc::boxed::Box<str>, SV)], usize),
    }
    fn push<'a>(
        s: &mut TapeSink<'static>,
        r: &mut <TapeSink<'static> as DemandSink>::Regs,
        st: &mut Vec<F<'a>>,
        v: &'a SV,
    ) -> Result<(), WE> {
        let res = match v {
            SV::Null => s.on_scalar(*r, 0, 0, NK::Null, NR::Value, 0),
            SV::Bool(b) => s.on_scalar(
                *r,
                0,
                0,
                if *b { NK::True } else { NK::False },
                NR::Value,
                0,
            ),
            SV::Int64(n) => s.on_typed_scalar(*r, *n as u64, 0, NK::Int, NR::Value, 0),
            SV::Int32(n) => s.on_typed_scalar(*r, i64::from(*n) as u64, 0, NK::Int, NR::Value, 0),
            SV::UInt64(n) => s.on_typed_scalar(*r, *n, 0, NK::Uint, NR::Value, 0),
            SV::Float64(f) if f.is_finite() => {
                s.on_typed_scalar(*r, f.to_bits(), 0, NK::Float, NR::Value, 0)
            }
            SV::Utf8(x) => s.on_scalar_bytes(
                *r,
                x.as_bytes(),
                NK::String,
                NR::Value,
                if x.is_ascii() {
                    node_flags::PURE_ASCII
                } else {
                    0
                },
            ),
            SV::Date32(d) => {
                s.on_typed_scalar(*r, i64::from(*d) as u64, 0, NK::Date32, NR::Value, 0)
            }
            SV::Timestamp64 { ticks, unit, tz_id } => {
                let u: u32 = match unit {
                    TimeUnit::Second => 0,
                    TimeUnit::Millisecond => 1,
                    TimeUnit::Microsecond => 2,
                    TimeUnit::Nanosecond => 3,
                };
                s.on_typed_scalar(
                    *r,
                    *ticks as u64,
                    (u << 16) | u32::from(*tz_id),
                    NK::Timestamp64,
                    NR::Value,
                    0,
                )
            }
            SV::List(it) => {
                st.push(F::L(it, 0));
                s.on_open(*r, 0, NK::Array, NR::Value)
            }
            SV::Struct(fs) => {
                st.push(F::S(fs, 0));
                s.on_open(*r, 0, NK::Object, NR::Value)
            }
            _ => return Err(WE::UnsupportedValue("unsupported scalar value for HCL")),
        };
        *r = res.0;
        (res.1 != SinkAction::Abort)
            .then_some(())
            .ok_or(WE::OutOfMemory)
    }
    let mut sink = TapeSink::new(b"");
    let (mut r, mut st) = (sink.init_regs(), Vec::new());
    push(&mut sink, &mut r, &mut st, root)?;
    while let Some(top) = st.last_mut() {
        match top {
            F::L(it, n) if *n < it.len() => {
                let v = &it[*n];
                *n += 1;
                push(&mut sink, &mut r, &mut st, v)?;
            }
            F::L(..) => {
                st.pop();
                r = sink.on_close(r, 0, NK::Array).0;
            }
            F::S(fs, n) if *n < fs.len() => {
                let (k, v) = &fs[*n];
                *n += 1;
                r = sink
                    .on_scalar_bytes(
                        r,
                        k.as_bytes(),
                        NK::String,
                        NR::Key,
                        if k.is_ascii() {
                            node_flags::PURE_ASCII
                        } else {
                            0
                        },
                    )
                    .0;
                push(&mut sink, &mut r, &mut st, v)?;
            }
            F::S(..) => {
                st.pop();
                r = sink.on_close(r, 0, NK::Object).0;
            }
        }
    }
    sink.finish_regs(r);
    sink.finish(0).map_err(|_| WE::OutOfMemory)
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
    fns!(
        fn style_of(&self, i: usize) -> Option<FactStyle> = self.facts?.facts_for(i as u32).iter().find_map(|e| match e.kind { FactKind::Style(st) => Some(st), _ => None });
        fn emit_comments(&mut self, i: usize, d: usize) = if let Some(f) = self.facts {
            let src = self.tape.src();
            for e in f.facts_for(i as u32) {
                if let FactKind::Comment(sp) = e.kind && let Some(raw) = f.resolve_span(sp, src) && !raw.is_empty() {
                    let is_single_bc = raw.len() >= 4
                        && raw.starts_with(b"/*")
                        && raw.ends_with(b"*/")
                        && !raw[2..raw.len() - 2].windows(2).any(|w| w == b"*/");
                    if is_single_bc {
                        push_indent(d, self.opts, self.out);
                        self.out.extend_from_slice(raw);
                        self.out.push(b'\n');
                    } else {
                        for line in raw.split(|&b| b == b'\n') {
                            let line = line.strip_suffix(b"\r").unwrap_or(line);
                            push_indent(d, self.opts, self.out);
                            if !line.starts_with(b"#") && !line.starts_with(b"//") { self.out.extend_from_slice(b"# "); }
                            self.out.extend_from_slice(line);
                            self.out.push(b'\n');
                        }
                    }
                }
            }
        };
        fn decode_key(&mut self, kn: Node) -> Result<String, WE> = match kn.kind() {
            Some(NK::String) if (kn.flags() & node_flags::NEEDS_DECODE) == 0 => Ok(String::from_utf8_lossy(self.tape.raw_bytes(kn).unwrap_or(&[])).into_owned()),
            Some(NK::String) => { self.scratch.clear(); let _ = self.tape.decode_string(kn, &mut self.scratch); Ok(String::from_utf8_lossy(&self.scratch).into_owned()) }
            Some(NK::Int) => { let mut b = Vec::new(); write_i64_bytes(kn.lo() as i64, &mut b); Ok(String::from_utf8(b).unwrap_or_default()) }
            Some(NK::Uint) => { let mut b = Vec::new(); write_u64_bytes(kn.lo(), &mut b); Ok(String::from_utf8(b).unwrap_or_default()) }
            _ => Err(WE::UnsupportedValue("unspellable HCL key")),
        };
        fn collect_members(&mut self, oi: usize) -> Result<Vec<(String, usize, usize)>, WE> = {
            let ns = self.tape.nodes();
            let (end, mut ms, mut ki) = (oi + ns[oi].n() as usize, Vec::new(), oi + 1);
            while ki < end {
                let k = self.decode_key(ns[ki])?;
                let vi = self.tape.next_sibling(ki);
                if vi >= end { break; }
                ms.push((k, ki, vi));
                ki = self.tape.next_sibling(vi);
            }
            if self.opts.sort_keys { ms.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes())); }
            Ok(ms)
        };
    );

    fn all_body_keys_valid(&mut self, idx: usize) -> bool {
        let n = self.tape.nodes()[idx];
        let (end, mut ki) = (idx + n.n() as usize, idx + 1);
        while ki < end {
            if !self
                .decode_key(self.tape.nodes()[ki])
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
                        if self.decode_key(self.tape.nodes()[ki]).is_err() {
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
        let mut st = vec![WFrame::Body(self.collect_members(0)?, 0, 0, false)];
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
                    push_indent(d, self.opts, self.out);
                    self.out.extend_from_slice(key.as_bytes());
                    self.out.extend_from_slice(b" = ");
                    st.push(WFrame::Expr(vi, d, true));
                }
                WFrame::Body(_, _, d, cb) => {
                    let (cb, d) = (*cb, *d);
                    st.pop();
                    if cb {
                        push_indent(d.saturating_sub(1), self.opts, self.out);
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
                            for (lbl, _, si) in self.collect_members(vi)?.into_iter().rev() {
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
                            push_indent(d, self.opts, self.out);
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
                            let ms = self.collect_members(vi)?;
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
                            write_hcl_ts64(n.lo() as i64, n.n(), self.out);
                            self.out.push(b'"');
                        }
                        Some(NK::String) => {
                            let mut tmp = Vec::new();
                            let raw = if (n.flags() & node_flags::NEEDS_DECODE) == 0 {
                                self.tape.raw_bytes(n).unwrap_or(&[])
                            } else {
                                let _ = self.tape.decode_string(n, &mut tmp);
                                tmp.as_slice()
                            };
                            if (n.flags() & TAPE_FLAG_HCL_EXPR) != 0
                                && self.style_of(idx) == Some(FactStyle::Plain)
                            {
                                self.out.extend_from_slice(raw);
                            } else if (n.flags() & TAPE_FLAG_HCL_TEMPLATE) != 0 {
                                write_hcl_template_string(raw, self.opts.ascii, self.out);
                            } else {
                                write_hcl_quoted_string(raw, self.opts.ascii, true, self.out);
                            }
                        }
                        Some(NK::Array) => {
                            self.out.push(b'[');
                            st.push(WFrame::Arr(idx + 1, idx + n.n() as usize, true, d, nl));
                            continue;
                        }
                        Some(NK::Object) => {
                            let ms: Vec<_> = self
                                .collect_members(idx)?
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
                        push_indent(d + 1, self.opts, self.out);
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
                        push_indent(d, self.opts, self.out);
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
