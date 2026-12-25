//! Lossless INI CST parser, escape/continuation decoder, and `TreeTape`/`TreeFacts` projector.

#![forbid(unsafe_code)]

use alloc::{borrow::Cow, vec, vec::Vec};

use super::{IniOptions, root_value_node};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::eol_len;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    ChildId, CstBuilder, CstTree, NodeId, TokenId, TriviaKind as TrK, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind, FactSpan, FactStyle, TreeFacts};
use crate::model::format::Duplicates;
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape, node_flags,
};

pub(crate) const FLAG_CONT: u8 = TF::BLOCK_SCALAR;
type KeyEntry<'a> = (&'a [u8], NodeId);
type SecGroup<'a> = (&'a [u8], Vec<NodeId>, Vec<KeyEntry<'a>>);

macro_rules! ini_p_helpers {
    ($($vis:vis fn $name:ident $(<$lt:lifetime>)? ($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$( $vis fn $name $(<$lt>)? ($($a: $t),*) -> $r { $b } )*};
}
ini_p_helpers!(
    pub(crate) fn is_hws(b: u8) -> bool = matches!(b, b' ' | b'\t');
    fn hex_n(b: &[u8], n: usize) -> Option<u32> = b.get(..n)?.iter().try_fold(0u32, |v, &c| Some((v << 4) | u32::from(match c { b'0'..=b'9' => c - b'0', b'a'..=b'f' => c - b'a' + 10, b'A'..=b'F' => c - b'A' + 10, _ => return None })));
    fn trim_hws(b: &[u8], lo: usize, hi: usize) -> usize = hi - b[lo..hi].iter().rev().take_while(|&&c| is_hws(c)).count();
    fn push_hws(b: &mut CstBuilder, i: usize) -> Result<usize, EE> = { let mut i = i; loop { let s = b.source_bytes(); let Some(&ch) = s.get(i) else { return Ok(i) }; if !is_hws(ch) { return Ok(i); } let lo = i; i += 1 + s[i + 1..].iter().take_while(|&&c| c == ch).count(); b.push_src_trivia(if ch == b'\t' { TrK::Tab } else { TrK::Space }, lo, i - lo)?; } };
    fn push_eol(b: &mut CstBuilder, i: usize) -> Result<usize, EE> = { let s = b.source_bytes(); if i < s.len() && matches!(s[i], b'\n' | b'\r') { let l = eol_len(s, i); b.push_src_trivia(TrK::Newline, i, l)?; return Ok(i + l); } Ok(i) };
    fn scan_tail(b: &mut CstBuilder, i: usize) -> Result<usize, EE> = { let i = push_hws(b, i)?; let s = b.source_bytes(); if i < s.len() && matches!(s[i], b';' | b'#') { let ce = s[i..].iter().position(|&c| matches!(c, b'\n' | b'\r')).map_or(s.len(), |d| i + d); b.push_src_trivia(TrK::LineComment, i, ce - i)?; push_eol(b, ce) } else if i < s.len() && !matches!(s[i], b'\n' | b'\r') { Err(EE::SyntaxError) } else { push_eol(b, i) } };
    fn push_tok(b: &mut CstBuilder, k: TK, fl: u8, lo: usize, hi: usize, tr: (u32, u32, u32)) -> Result<(), EE> = { b.push_token_marked(k, fl, SpanRef::source(lo, hi - lo)?, tr.0, tr.1, tr.2)?; Ok(()) };
    fn push_leaf(b: &mut CstBuilder, k: TK, fl: u8, lo: usize, hi: usize, t0: u32) -> Result<(), EE> = { let t1 = b.mark_trivia(); b.push_leaf_node_marked(SK::SCALAR, 0, k, fl, SpanRef::source(lo, hi - lo)?, (t0, t0, t1))?; Ok(()) };
    fn scan_name(b: &[u8], lo: usize, stop: fn(u8) -> bool) -> Result<(usize, usize), EE> = { let mut p = lo; while p < b.len() && !stop(b[p]) { if (b[p] < 0x20 && b[p] != b'\t') || b[p] == 0x7F { return Err(EE::SyntaxError); } p += 1; } let hi = trim_hws(b, lo, p); (p < b.len() && hi > lo).then_some((hi, p)).ok_or(EE::SyntaxError) };
    pub(crate) fn section_name_token(t: &CstTree, s: NodeId) -> Option<TokenId> = t.children_of(s).get(1)?.as_token();
    pub(crate) fn member_key_token(t: &CstTree, m: NodeId) -> Option<TokenId> = t.children_of(m).first()?.as_token();
    pub(crate) fn member_sep_token(t: &CstTree, m: NodeId) -> Option<TokenId> = t.children_of(m).get(1)?.as_token();
    pub(crate) fn member_val_node(t: &CstTree, m: NodeId) -> Option<NodeId> = t.children_of(m).get(2)?.as_node();
    fn filter_dups(entries: Vec<KeyEntry<'_>>, dups: Duplicates) -> Result<Vec<NodeId>, EE> = { if dups == Duplicates::All { return Ok(entries.into_iter().map(|(_, n)| n).collect()); } let (mut keys, mut out) = (Vec::with_capacity(entries.len()), Vec::with_capacity(entries.len())); for (k, n) in entries { if let Some(p) = keys.iter().position(|&ek| ek == k) { if dups == Duplicates::Refuse { return Err(EE::SyntaxError); } else if dups == Duplicates::Last { out[p] = n; } } else { keys.push(k); out.push(n); } } Ok(out) };
);

fn decode_esc(b: &[u8], i: usize) -> Result<(char, usize), EE> {
    match *b.get(i + 1).ok_or(EE::SyntaxError)? {
        b'n' => Ok(('\n', 2)),
        b'r' => Ok(('\r', 2)),
        b't' => Ok(('\t', 2)),
        b'0' => Ok(('\0', 2)),
        b'b' => Ok(('\u{0008}', 2)),
        b'f' => Ok(('\u{000C}', 2)),
        c @ (b'"' | b'\\' | b'\'' | b';' | b'#') => Ok((char::from(c), 2)),
        b'x' => Ok((
            char::from(hex_n(&b[i + 2..], 2).ok_or(EE::SyntaxError)? as u8),
            4,
        )),
        b'U' => Ok((
            char::from_u32(hex_n(&b[i + 2..], 8).ok_or(EE::SyntaxError)?).ok_or(EE::SyntaxError)?,
            10,
        )),
        b'u' => {
            let hi = hex_n(&b[i + 2..], 4).ok_or(EE::SyntaxError)?;
            if !(0xD800..=0xDBFF).contains(&hi) {
                return Ok((char::from_u32(hi).ok_or(EE::SyntaxError)?, 6));
            }
            let lo = (b.get(i + 6..i + 8) == Some(b"\\u"))
                .then(|| hex_n(&b[i + 8..], 4))
                .flatten()
                .filter(|v| (0xDC00..=0xDFFF).contains(v))
                .ok_or(EE::SyntaxError)?;
            let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
            Ok((char::from_u32(cp).ok_or(EE::SyntaxError)?, 12))
        }
        _ => Err(EE::SyntaxError),
    }
}

/// Decodes a raw INI value token (double-quoted, single-quoted, or unquoted with continuations).
pub fn decode_ini_value(raw: &[u8], flags: u8) -> Result<Cow<'_, [u8]>, EE> {
    if (flags & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED)) != 0 {
        let q = if (flags & TF::SINGLE_QUOTED) != 0 {
            b'\''
        } else {
            b'"'
        };
        let inner = raw
            .strip_prefix(&[q])
            .and_then(|s| s.strip_suffix(&[q]))
            .ok_or(EE::SyntaxError)?;
        if q == b'\'' || !inner.contains(&b'\\') {
            return Ok(Cow::Borrowed(inner));
        }
        let (mut out, mut i, mut cbuf) = (Vec::with_capacity(inner.len()), 0, [0u8; 4]);
        while i < inner.len() {
            if inner[i] == b'\\' {
                let (ch, step) = decode_esc(inner, i)?;
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
                i += step;
            } else {
                out.push(inner[i]);
                i += 1;
            }
        }
        return Ok(Cow::Owned(out));
    }
    if (flags & FLAG_CONT) == 0 {
        return Ok(Cow::Borrowed(raw));
    }
    let mut tr = raw;
    loop {
        tr = &tr[..trim_hws(tr, 0, tr.len())];
        let Some(r) = tr
            .strip_suffix(b"\\\r\n")
            .or_else(|| tr.strip_suffix(b"\\\n"))
            .or_else(|| tr.strip_suffix(b"\\\r"))
        else {
            break;
        };
        tr = r;
    }
    let (mut out, mut i) = (Vec::with_capacity(tr.len()), 0);
    while i < tr.len() {
        if tr[i] == b'\\' && tr.get(i + 1).is_some_and(|&c| matches!(c, b'\n' | b'\r')) {
            i += 1 + eol_len(tr, i + 1);
            i += tr[i..].iter().take_while(|&&c| is_hws(c)).count();
        } else {
            out.push(tr[i]);
            i += 1;
        }
    }
    Ok(Cow::Owned(out))
}

/// Checks whether `b` is a canonical RFC 8259 JSON number (excluding `-0`).
pub(crate) fn is_ini_number(b: &[u8]) -> Option<u16> {
    if b.is_empty() || b == b"-0" {
        return None;
    }
    let digs = |p: usize| {
        b.get(p..)
            .map_or(0, |r| r.iter().take_while(|c| c.is_ascii_digit()).count())
    };
    let mut i = usize::from(b[0] == b'-');
    match *b.get(i)? {
        b'0' if b.get(i + 1).is_some_and(u8::is_ascii_digit) => return None,
        b'0' => i += 1,
        b'1'..=b'9' => i += digs(i),
        _ => return None,
    }
    let mut fe = false;
    if b.get(i) == Some(&b'.') {
        let d = digs(i + 1);
        if d == 0 {
            return None;
        }
        (fe, i) = (true, i + 1 + d);
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        let s = i + 1 + usize::from(matches!(b.get(i + 1), Some(b'+' | b'-')));
        let d = digs(s);
        if d == 0 {
            return None;
        }
        (fe, i) = (true, s + d);
    }
    let fl = if fe {
        node_flags::HAS_FRAC_OR_EXP
    } else if b.strip_prefix(b"-").unwrap_or(b).len() <= 18 {
        node_flags::INT_FAST
    } else {
        0
    };
    (i == b.len()).then_some(fl)
}

/// Parses `src` into a lossless INI [`CstTree`] with default options.
pub fn parse_ini_cst(src: SourceBuf) -> Result<CstTree, EE> {
    parse_ini_cst_with_options(src, IniOptions::default())
}

/// Parses `src` into a lossless INI [`CstTree`] under `opts`.
pub fn parse_ini_cst_with_options(src: SourceBuf, opts: IniOptions) -> Result<CstTree, EE> {
    let n = src.len();
    let mut builder = CstBuilder::new(FormatId::Ini, src);
    builder.start_node(SK::ROOT, 0, 0)?;
    builder.start_node(SK::OBJECT, 0, 0)?;
    let (mut pos, mut in_sec, mut count, mut l0) = (0usize, false, 0usize, 0u32);
    if builder.source_bytes().starts_with(&[0xEF, 0xBB, 0xBF]) {
        builder.push_src_trivia(TrK::Other, 0, 3)?;
        pos = 3;
    }
    let (l0, l1) = loop {
        while pos < n {
            pos = push_hws(&mut builder, pos)?;
            if pos < n && matches!(builder.source_bytes()[pos], b'\n' | b'\r' | b';' | b'#') {
                pos = scan_tail(&mut builder, pos)?;
            } else {
                break;
            }
        }
        let l1 = builder.mark_trivia();
        if pos >= n {
            break (l0, l1);
        }
        if opts.max_nodes != 0 {
            count += 1;
            if count > opts.max_nodes {
                return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
            }
        }
        let ch = builder.source_bytes()[pos];
        if ch == b'[' {
            if in_sec {
                builder.finish_node()?;
            }
            builder.start_node(SK::MAPPING, 0, 0)?;
            in_sec = true;
            let name_lo = push_hws(&mut builder, pos + 1)?;
            let o1 = builder.mark_trivia();
            push_tok(&mut builder, TK::PUNCT, 0, pos, pos + 1, (l0, l1, o1))?;
            let (name_hi, p) = scan_name(builder.source_bytes(), name_lo, |c| c == b']')?;
            push_hws(&mut builder, name_hi)?;
            let n1 = builder.mark_trivia();
            push_tok(&mut builder, TK::SCALAR, 0, name_lo, name_hi, (o1, o1, n1))?;
            pos = scan_tail(&mut builder, p + 1)?;
            l0 = builder.mark_trivia();
            push_tok(&mut builder, TK::PUNCT, 0, p, p + 1, (n1, n1, l0))?;
            continue;
        }
        if ch < 0x20 || ch == 0x7F {
            return Err(EE::SyntaxError);
        }
        let (key_hi, p) = scan_name(builder.source_bytes(), pos, |c| matches!(c, b'=' | b':'))?;
        push_hws(&mut builder, key_hi)?;
        let k1 = builder.mark_trivia();
        let val_lo = push_hws(&mut builder, p + 1)?;
        let s1 = builder.mark_trivia();
        builder.start_node(SK::MEMBER, 0, 0)?;
        push_tok(&mut builder, TK::SCALAR, 0, pos, key_hi, (l0, l1, k1))?;
        push_tok(&mut builder, TK::PUNCT, 0, p, p + 1, (k1, k1, s1))?;
        let (tk, fl, val_hi) =
            if val_lo < n && matches!(builder.source_bytes()[val_lo], b'"' | b'\'') {
                let b = builder.source_bytes();
                let (q, mut vp) = (b[val_lo], val_lo + 1);
                while vp < n && b[vp] != q {
                    if q == b'"' && b[vp] == b'\\' {
                        vp += decode_esc(b, vp)?.1;
                    } else if (b[vp] < 0x20 && b[vp] != b'\t') || b[vp] == 0x7F {
                        return Err(EE::SyntaxError);
                    } else {
                        vp += 1;
                    }
                }
                if vp >= n {
                    return Err(EE::SyntaxError);
                }
                pos = scan_tail(&mut builder, vp + 1)?;
                let fl = if q == b'"' {
                    TF::DOUBLE_QUOTED
                } else {
                    TF::SINGLE_QUOTED
                };
                (TK::STRING, fl, vp + 1)
            } else {
                let (val_hi, cont, np) = scan_unquoted(&mut builder, val_lo, val_lo > p + 1)?;
                pos = np;
                let rv = &builder.source_bytes()[val_lo..val_hi];
                let (tk, fl) = if cont {
                    (TK::SCALAR, FLAG_CONT)
                } else if rv == b"true" || rv == b"false" {
                    (TK::BOOL, 0)
                } else if is_ini_number(rv).is_some() {
                    (TK::NUMBER, 0)
                } else {
                    (TK::SCALAR, 0)
                };
                (tk, fl, val_hi)
            };
        push_leaf(&mut builder, tk, fl, val_lo, val_hi, s1)?;
        builder.finish_node()?;
        l0 = builder.mark_trivia();
    };
    if in_sec {
        builder.finish_node()?;
    }
    builder.finish_node()?;
    push_tok(&mut builder, TK::EOF, 0, n, n, (l0, l1, l1))?;
    builder.finish_node()?;
    Ok(builder.finish()?)
}

fn scan_unquoted(
    builder: &mut CstBuilder,
    val_lo: usize,
    prec_ws: bool,
) -> Result<(usize, bool, usize), EE> {
    let b = builder.source_bytes();
    let (n, mut line_lo, mut seg_lo, mut p) = (b.len(), val_lo, val_lo, val_lo);
    let (mut cont, mut prior, mut seg_ws) = (false, false, prec_ws);
    let hi = 'scan: loop {
        while p < n && !matches!(b[p], b'\n' | b'\r') {
            let ch = b[p];
            if matches!(ch, b';' | b'#') {
                let aws = if p > seg_lo { is_hws(b[p - 1]) } else { seg_ws };
                let is_c = if ch == b';' {
                    aws || (!prior && p == seg_lo)
                } else {
                    aws && (prior
                        || p > seg_lo
                        || p + 1 >= n
                        || is_hws(b[p + 1])
                        || matches!(b[p + 1], b'\n' | b'\r'))
                };
                if is_c {
                    break 'scan trim_hws(b, line_lo, p).max(val_lo);
                }
            } else if (ch < 0x20 && ch != b'\t') || ch == 0x7F {
                return Err(EE::SyntaxError);
            }
            p += 1;
        }
        if p < n && p > seg_lo && b[p - 1] == b'\\' {
            (cont, prior, line_lo) = (true, prior | (p - 1 > seg_lo), p + eol_len(b, p));
            let s = line_lo + b[line_lo..].iter().take_while(|&&c| is_hws(c)).count();
            (seg_lo, seg_ws, p) = (s, s > line_lo, s);
            continue;
        }
        break trim_hws(b, line_lo, p).max(val_lo);
    };
    Ok((hi, cont, scan_tail(builder, hi)?))
}

struct Proj<'a> {
    tree: &'a CstTree,
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
}

impl<'a> Proj<'a> {
    fn step(&mut self, res: (<TapeSink<'a> as DemandSink>::Regs, SinkAction)) -> Result<(), EE> {
        self.regs = res.0;
        (res.1 == SinkAction::Continue)
            .then_some(())
            .ok_or(EE::InvalidResult)
    }
    fn emit(
        &mut self,
        off: Option<u64>,
        b: &[u8],
        nk: NK,
        role: NR,
        fl: u16,
        cid: ChildId,
    ) -> Result<(), EE> {
        let r = match off {
            Some(o) => self
                .sink
                .on_scalar(self.regs, o, b.len() as u32, nk, role, fl),
            None => self.sink.on_scalar_bytes(self.regs, b, nk, role, fl),
        };
        self.step(r)?;
        self.prov.push(TapeProvenance::Direct(cid));
        Ok(())
    }
    fn str_val(&mut self, off: Option<u64>, b: &[u8], role: NR, cid: ChildId) -> Result<(), EE> {
        self.emit(
            off,
            b,
            NK::String,
            role,
            if b.is_ascii() {
                node_flags::PURE_ASCII
            } else {
                0
            },
            cid,
        )
    }
    fn comments(&mut self, tid: TokenId, ti: u32) {
        if !self.tree.token(tid).is_some_and(|t| t.has_comment()) {
            return;
        }
        for &p in self
            .tree
            .leading_trivia(tid)
            .iter()
            .chain(self.tree.trailing_trivia(tid))
        {
            if p.kind().is_comment()
                && let Some(sp) = if p.is_synth() {
                    self.facts.push_arena(self.tree.trivia_bytes(p))
                } else {
                    Some(FactSpan::source(u64::from(p.offset()), p.len()))
                }
            {
                self.facts.push(ti, FactKind::Comment(sp));
            }
        }
    }
    fn member(&mut self, mn: NodeId) -> Result<(), EE> {
        let kt = member_key_token(self.tree, mn).ok_or(EE::InvalidTarget)?;
        let ktok = self.tree.token(kt).ok_or(EE::InvalidTarget)?;
        self.comments(kt, self.prov.len() as u32);
        let koff = (!ktok.span.is_synth()).then_some(u64::from(ktok.span.offset()));
        self.str_val(
            koff,
            self.tree.token_bytes(kt),
            NR::Key,
            ChildId::token(kt)?,
        )?;
        let vn = member_val_node(self.tree, mn).ok_or(EE::InvalidTarget)?;
        let vt = self.tree.first_token(vn).ok_or(EE::InvalidTarget)?;
        let (vtok, raw, vi, vcid) = (
            self.tree.token(vt).ok_or(EE::InvalidTarget)?,
            self.tree.token_bytes(vt),
            self.prov.len() as u32,
            ChildId::node(vn)?,
        );
        self.comments(vt, vi);
        let off = (!vtok.span.is_synth()).then_some(u64::from(vtok.span.offset()));
        if (vtok.flags & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED | FLAG_CONT)) != 0 {
            let st = if vtok.has_flag(TF::SINGLE_QUOTED) {
                FactStyle::Single
            } else if vtok.has_flag(TF::DOUBLE_QUOTED) {
                FactStyle::Double
            } else {
                FactStyle::Plain
            };
            self.facts.push(vi, FactKind::Style(st));
            let dec = decode_ini_value(raw, vtok.flags)?;
            let src_o = (!vtok.has_flag(FLAG_CONT) && matches!(dec, Cow::Borrowed(_)))
                .then(|| off.map(|o| o + 1))
                .flatten();
            self.str_val(src_o, &dec, NR::Value, vcid)
        } else if raw == b"true" || raw == b"false" {
            self.emit(
                off,
                raw,
                if raw == b"true" { NK::True } else { NK::False },
                NR::Value,
                0,
                vcid,
            )
        } else if let Some(nfl) = is_ini_number(raw) {
            self.emit(off, raw, NK::Number, NR::Value, nfl, vcid)
        } else {
            self.facts.push(vi, FactKind::Style(FactStyle::Plain));
            self.str_val(off, raw, NR::Value, vcid)
        }
    }
}

/// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from an INI [`CstTree`].
pub fn project_ini_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    project_ini_tape_with_options(tree, IniOptions::default())
}

/// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from an INI [`CstTree`] under `opts`.
pub fn project_ini_tape_with_options(
    tree: &CstTree,
    opts: IniOptions,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    let root_obj = root_value_node(tree).ok_or(EE::InvalidTarget)?;
    let (mut globals, mut sections): (Vec<KeyEntry<'_>>, Vec<SecGroup<'_>>) =
        (Vec::new(), Vec::new());
    for &c in tree.children_of(root_obj) {
        let Some(nid) = c.as_node() else { continue };
        match tree.kind_of(nid) {
            Some(SK::MEMBER) => {
                let kb = tree.token_bytes(member_key_token(tree, nid).ok_or(EE::InvalidTarget)?);
                if sections.iter().any(|(sn, _, _)| *sn == kb) {
                    return Err(EE::SyntaxError);
                }
                globals.push((kb, nid));
            }
            Some(SK::MAPPING) => {
                let sb = tree.token_bytes(section_name_token(tree, nid).ok_or(EE::InvalidTarget)?);
                if globals.iter().any(|(gk, _)| *gk == sb) {
                    return Err(EE::SyntaxError);
                }
                let si = if let Some(i) = sections.iter().position(|(sn, _, _)| *sn == sb) {
                    sections[i].1.push(nid);
                    i
                } else {
                    sections.push((sb, vec![nid], Vec::new()));
                    sections.len() - 1
                };
                for &mc in tree.children_of(nid) {
                    if let Some(mn) = mc
                        .as_node()
                        .filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))
                    {
                        sections[si].2.push((
                            tree.token_bytes(member_key_token(tree, mn).ok_or(EE::InvalidTarget)?),
                            mn,
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    let kept_globals = filter_dups(globals, opts.duplicates)?;
    let kept_secs: Vec<_> = sections
        .into_iter()
        .map(|(_, hs, ms)| Ok((hs, filter_dups(ms, opts.duplicates)?)))
        .collect::<Result<_, EE>>()?;
    let src = tree.source().as_bytes();
    let mut sink = TapeSink::new(src);
    let regs = sink.init_regs();
    let mut p = Proj {
        tree,
        sink,
        regs,
        facts: TreeFacts::new(),
        prov: Vec::with_capacity(tree.nodes().len()),
    };
    if let Some(eof) = tree
        .last_child_token(tree.root())
        .filter(|&t| tree.is_tok_kind(t, TK::EOF))
    {
        p.comments(eof, 0);
    }
    let run = (|| -> Result<(), EE> {
        let r = p.sink.on_open(p.regs, 0, NK::Object, NR::Value);
        p.step(r)?;
        p.prov
            .push(TapeProvenance::Direct(ChildId::node(root_obj)?));
        for mn in kept_globals {
            p.member(mn)?;
        }
        for (sec_nodes, members) in kept_secs {
            let (first_sn, last_sn) = (sec_nodes[0], *sec_nodes.last().unwrap_or(&sec_nodes[0]));
            let nt = section_name_token(tree, first_sn).ok_or(EE::InvalidTarget)?;
            let ntok = tree.token(nt).ok_or(EE::InvalidTarget)?;
            let ki = p.prov.len() as u32;
            for &sn in &sec_nodes {
                for idx in [0usize, 2] {
                    if let Some(t) = tree.children_of(sn).get(idx).and_then(|c| c.as_token()) {
                        p.comments(t, ki);
                    }
                }
            }
            let koff = (!ntok.span.is_synth()).then_some(u64::from(ntok.span.offset()));
            p.str_val(koff, tree.token_bytes(nt), NR::Key, ChildId::token(nt)?)?;
            let oo = tree
                .first_token(first_sn)
                .and_then(|t| tree.token(t))
                .map_or(0, |t| u64::from(t.span.offset()));
            let r = p.sink.on_open(p.regs, oo, NK::Object, NR::Value);
            p.step(r)?;
            p.prov
                .push(TapeProvenance::Direct(ChildId::node(first_sn)?));
            for mn in members {
                p.member(mn)?;
            }
            let co = tree
                .last_token(last_sn)
                .and_then(|t| tree.token(t))
                .map_or(0, |t| t.span.end() as u64);
            let r = p.sink.on_close(p.regs, co, NK::Object);
            p.step(r)?;
        }
        let r = p.sink.on_close(p.regs, src.len() as u64, NK::Object);
        p.step(r)
    })();
    p.sink.finish_regs(p.regs);
    run?;
    let tape = p
        .sink
        .finish(src.len() as u64)
        .map_err(|_| EE::InvalidResult)?;
    Ok((
        tape,
        (!p.facts.is_empty()).then(|| {
            p.facts.finalize();
            p.facts
        }),
        p.prov,
    ))
}
