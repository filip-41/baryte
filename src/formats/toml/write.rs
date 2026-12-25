//! Streaming TOML 1.0/1.1 writer implementing [`crate::model::write::FormatWriter`]
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`) with iterative traversal, comment sanitization,
//! and style preservation.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError as WE, WriteOptions, WriteReport, civil_from_days_i64, present_facts,
    write_date32_bytes, write_i64_bytes, write_u64_bytes,
};
use crate::model::{Node, NodeKind as NK, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{ScalarValue as SV, TimeUnit};
#[cfg(feature = "__columnar")]
use crate::model::{DemandSink, NodeRole as NR, SinkAction, TapeSink};

use super::TomlSpec;
use super::scalar::{
    can_single_quote, is_plain_toml_ascii, is_valid_bare_key, parse_toml_datetime,
    parse_toml_number, write_toml_basic_string, write_toml_f64,
};

macro_rules! fns {
    ($($(#[$m:meta])* $vis:vis fn $name:ident ($($a:tt)*) $(-> $r:ty)? = $b:expr;)*) => {$(
        $(#[$m])* $vis fn $name ($($a)*) $(-> $r)? { $b }
    )*};
}

/// Streaming TOML writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct TomlWriter {
    opts: WriteOptions,
    spec: TomlSpec,
    bytes_written: u64,
}

impl TomlWriter {
    fns!(
        /// Creates a new TOML 1.1 [`TomlWriter`] with `opts`.
        pub fn new(opts: WriteOptions) -> Result<Self, WE> = Self::with_spec(TomlSpec::V1_1, opts);
        /// Creates a new [`TomlWriter`] targeting an explicit [`TomlSpec`].
        pub fn with_spec(spec: TomlSpec, opts: WriteOptions) -> Result<Self, WE> = if opts.indent > 7 { Err(WE::BadOption("indent must be between 0 and 7")) } else { Ok(Self { opts, spec, bytes_written: 0 }) };
    );
}

fns!(
    /// Convenience helper writing `tape` (and optional `facts`) as TOML to `out`.
    pub fn write_toml(tape: &TreeTape<'_>, facts: Option<&TreeFacts>, opts: WriteOptions, out: &mut dyn ByteWrite) -> Result<WriteReport, WE> = { let mut w = TomlWriter::new(opts)?; let r = w.write_tree(tape, facts, out)?; let _ = w.finish(out)?; Ok(r) };
    fn emit_key_raw(k: &str, ascii: bool, out: &mut Vec<u8>) = if is_valid_bare_key(k) { out.extend_from_slice(k.as_bytes()); } else { write_toml_basic_string(k.as_bytes(), ascii, out); };
    fn emit_dotted(path: &[String], ascii: bool, out: &mut Vec<u8>) = for (i, s) in path.iter().enumerate() { if i > 0 { out.push(b'.'); } emit_key_raw(s, ascii, out); };
    fn write_toml_ts64(ticks: i64, meta: u32, out: &mut Vec<u8>) = {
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

impl FormatWriter for TomlWriter {
    fns!(
        #[inline] fn format(&self) -> FormatId = FormatId::Toml;
        fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WE> = { out.flush()?; Ok(WriteReport { bytes_written: self.bytes_written, dropped_facts: FactMask::NONE }) };
        #[cfg(feature = "__columnar")]
        fn write_scalar(&mut self, value: &SV, out: &mut dyn ByteWrite) -> Result<WriteReport, WE> = { if !matches!(value, SV::Struct(_)) { return Err(WE::UnsupportedValue("TOML root document must be a struct/table")); } let tape = scalar_to_tape(value)?; self.write_tree(&tape, None, out) };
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
                "TOML root document must be an object/table",
            ));
        }
        let mut buf = Vec::with_capacity(256);
        TomlEmitCtx {
            tape,
            facts,
            opts: &self.opts,
            spec: self.spec,
            out: &mut buf,
            wrote: false,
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
            SV::Null => return Err(WE::UnsupportedValue("TOML does not support null")),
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
            SV::UInt64(n) if *n <= i64::MAX as u64 => {
                s.on_typed_scalar(*r, *n, 0, NK::Uint, NR::Value, 0)
            }
            SV::Float64(f) => s.on_typed_scalar(*r, f.to_bits(), 0, NK::Float, NR::Value, 0),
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
            _ => return Err(WE::UnsupportedValue("unsupported scalar value for TOML")),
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

struct TableJob(usize, Vec<String>, usize, Option<(usize, bool)>);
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
    fns!(
        fn style_of(&self, i: usize) -> Option<FactStyle> = self.facts?.facts_for(i as u32).iter().find_map(|e| match e.kind { FactKind::Style(st) => Some(st), _ => None });
        fn push_indent(&mut self, d: usize) = if d > 0 && !self.opts.compact { let (n, ch) = if self.opts.tab { (d, b'\t') } else { (d.saturating_mul(usize::from(self.opts.indent)), b' ') }; self.out.resize(self.out.len() + n, ch); };
        fn emit_comments(&mut self, i: usize, ind: usize) = if let Some(f) = self.facts {
            let src = self.tape.src();
            for e in f.facts_for(i as u32) {
                if let FactKind::Comment(sp) = e.kind && let Some(raw) = f.resolve_span(sp, src) && !raw.is_empty() {
                    for (li, line) in raw.split(|&b| b == b'\n').enumerate() {
                        let line = line.strip_suffix(b"\r").unwrap_or(line);
                        self.push_indent(ind);
                        if li > 0 || !line.starts_with(b"#") { self.out.extend_from_slice(b"# "); }
                        for &b in line { self.out.push(if b < 0x80 && !is_plain_toml_ascii(b) { b' ' } else { b }); }
                        self.out.push(b'\n');
                        self.wrote = true;
                    }
                }
            }
        };
        fn decode_key(&mut self, kn: Node) -> Result<String, WE> = match kn.kind() {
            Some(NK::String) if (kn.flags() & node_flags::NEEDS_DECODE) == 0 => Ok(String::from_utf8_lossy(self.tape.raw_bytes(kn).unwrap_or(&[])).into_owned()),
            Some(NK::String) => { self.scratch.clear(); let _ = self.tape.decode_string(kn, &mut self.scratch); Ok(String::from_utf8_lossy(&self.scratch).into_owned()) }
            Some(NK::Int) => { let mut b = Vec::new(); write_i64_bytes(kn.lo() as i64, &mut b); Ok(String::from_utf8(b).unwrap_or_default()) }
            Some(NK::Uint) => { let mut b = Vec::new(); write_u64_bytes(kn.lo(), &mut b); Ok(String::from_utf8(b).unwrap_or_default()) }
            _ => Err(WE::UnsupportedValue("unspellable TOML key")),
        };
        fn is_aot(&self, ai: usize) -> bool = {
            let (ns, arr) = (self.tape.nodes(), self.tape.nodes()[ai]);
            if arr.kind() != Some(NK::Array) || self.style_of(ai) == Some(FactStyle::Flow) { return false; }
            let (end, mut ci) = (ai + arr.n() as usize, ai + 1);
            if ci >= end { return false; }
            while ci < end { if ns[ci].kind() != Some(NK::Object) { return false; } ci = self.tape.next_sibling(ci); }
            true
        };
        fn has_direct(&self, oi: usize) -> bool = {
            let ns = self.tape.nodes();
            let (end, mut ki, mut cnt) = (oi + ns[oi].n() as usize, oi + 1, 0);
            while ki < end {
                let vi = self.tape.next_sibling(ki);
                if vi >= end { break; }
                cnt += 1;
                let sub = (ns[vi].kind() == Some(NK::Object) && self.style_of(vi) != Some(FactStyle::Flow)) || (ns[vi].kind() == Some(NK::Array) && self.is_aot(vi));
                if !sub { return true; }
                ki = self.tape.next_sibling(vi);
            }
            cnt == 0
        };
    );

    fn emit_root(&mut self) -> Result<(), WE> {
        let mut work = vec![TableJob(0, Vec::new(), 0, None)];
        while let Some(TableJob(oi, path, mut d, hdr)) = work.pop() {
            if let Some((ki, aot)) = hdr {
                let emit_h =
                    aot || self.style_of(oi) != Some(FactStyle::Implicit) || self.has_direct(oi);
                if emit_h {
                    if self.wrote {
                        self.out.push(b'\n');
                    }
                    if !aot {
                        self.emit_comments(ki, d);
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
            }
            let ns = self.tape.nodes();
            let (end, mut ms, mut ki) = (oi + ns[oi].n() as usize, Vec::new(), oi + 1);
            while ki < end {
                let k = self.decode_key(ns[ki])?;
                let vi = self.tape.next_sibling(ki);
                if vi >= end {
                    break;
                }
                ms.push((k, ki, vi));
                ki = self.tape.next_sibling(vi);
            }
            if self.opts.sort_keys {
                ms.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            }
            let mut subs = Vec::new();
            for (k, ki, vi) in ms {
                match ns[vi].kind() {
                    Some(NK::Object) if self.style_of(vi) != Some(FactStyle::Flow) => {
                        subs.push((k, ki, vi, false))
                    }
                    Some(NK::Array) if self.is_aot(vi) => subs.push((k, ki, vi, true)),
                    _ => {
                        self.emit_comments(ki, d);
                        self.push_indent(d);
                        emit_key_raw(&k, self.opts.ascii, self.out);
                        self.out.extend_from_slice(b" = ");
                        self.emit_inline(vi)?;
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
                    let (ea, mut el) = (vi + ns[vi].n() as usize, vi + 1);
                    while el < ea {
                        q.push(TableJob(el, sp.clone(), d, Some((ki, true))));
                        el = self.tape.next_sibling(el);
                    }
                } else {
                    q.push(TableJob(vi, sp, d, Some((ki, false))));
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
                        Some(NK::Timestamp64) => write_toml_ts64(n.lo() as i64, n.n(), self.out),
                        Some(NK::String) => {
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
                            let ns = self.tape.nodes();
                            let (end, mut ms, mut ki) = (idx + n.n() as usize, Vec::new(), idx + 1);
                            while ki < end {
                                let k = self.decode_key(ns[ki])?;
                                let vi = self.tape.next_sibling(ki);
                                if vi >= end {
                                    break;
                                }
                                ms.push((k, vi));
                                ki = self.tape.next_sibling(vi);
                            }
                            if self.opts.sort_keys {
                                ms.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
                            }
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
