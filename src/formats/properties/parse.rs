//! Lossless Java `.properties` CST parser, escape/continuation decoder, and tape projector.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::vec::Vec;

use super::{PropertiesOptions, root_value_node};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::eol_len;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    ChildId, CstBuilder, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece as Tp,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind, FactSpan, TreeFacts};
use crate::model::format::Duplicates;
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape, node_flags,
};

#[inline]
pub(crate) const fn is_prop_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\x0C')
}

fn hex4(b: &[u8]) -> Option<u32> {
    b.get(..4)?.iter().try_fold(0u32, |acc, &c| {
        let d = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => return None,
        };
        Some((acc << 4) | u32::from(d))
    })
}

fn decode_u_escape(b: &[u8], i: usize) -> Result<(char, usize), EE> {
    let hi = hex4(&b[i + 2..]).ok_or(EE::SyntaxError)?;
    if !(0xD800..=0xDBFF).contains(&hi) {
        return Ok((char::from_u32(hi).ok_or(EE::SyntaxError)?, 6));
    }
    if b.get(i + 6..i + 8) != Some(b"\\u") {
        return Err(EE::SyntaxError);
    }
    let lo = hex4(&b[i + 8..]).ok_or(EE::SyntaxError)?;
    if !(0xDC00..=0xDFFF).contains(&lo) {
        return Err(EE::SyntaxError);
    }
    let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
    Ok((char::from_u32(cp).ok_or(EE::SyntaxError)?, 12))
}

/// Decodes a raw Java `.properties` key or value slice (handling `\` continuations,
/// `\t`/`\n`/`\r`/`\f`/`\\`, `\uXXXX` with surrogate pairs, and `\<other>` -> `<other>`).
pub fn decode_properties_text(raw: &[u8]) -> Result<Cow<'_, [u8]>, EE> {
    if !raw.contains(&b'\\') {
        return Ok(Cow::Borrowed(raw));
    }
    let (mut out, mut i, mut cbuf) = (Vec::with_capacity(raw.len()), 0usize, [0u8; 4]);
    while i < raw.len() {
        if raw[i] != b'\\' {
            out.push(raw[i]);
            i += 1;
            continue;
        }
        if i + 1 >= raw.len() {
            break;
        }
        let nb = raw[i + 1];
        if matches!(nb, b'\n' | b'\r') {
            i += 1 + eol_len(raw, i + 1);
            while i < raw.len() && is_prop_ws(raw[i]) {
                i += 1;
            }
            continue;
        }
        match nb {
            b't' => {
                out.push(b'\t');
                i += 2;
            }
            b'n' => {
                out.push(b'\n');
                i += 2;
            }
            b'r' => {
                out.push(b'\r');
                i += 2;
            }
            b'f' => {
                out.push(0x0C);
                i += 2;
            }
            b'\\' => {
                out.push(b'\\');
                i += 2;
            }
            b'u' => {
                let (ch, step) = decode_u_escape(raw, i)?;
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
                i += step;
            }
            c if c < 0x80 => {
                out.push(c);
                i += 2;
            }
            _ => {
                let ch = core::str::from_utf8(&raw[i + 1..])
                    .map_err(|_| EE::SyntaxError)?
                    .chars()
                    .next()
                    .ok_or(EE::SyntaxError)?;
                out.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
                i += 1 + ch.len_utf8();
            }
        }
    }
    Ok(Cow::Owned(out))
}

fn push_prop_ws(b: &[u8], mut i: usize, out: &mut Vec<Tp>) -> Result<usize, EE> {
    while i < b.len() && is_prop_ws(b[i]) {
        let s = i;
        let k = match b[i] {
            b'\t' => TrK::Tab,
            b' ' => TrK::Space,
            _ => TrK::Other,
        };
        while i < b.len() && b[i] == b[s] {
            i += 1;
        }
        Tp::push_split(out, k, false, s, i - s)?;
    }
    Ok(i)
}

fn push_sep_ws_cont(b: &[u8], mut i: usize, out: &mut Vec<Tp>) -> Result<usize, EE> {
    loop {
        i = push_prop_ws(b, i, out)?;
        if i + 1 < b.len() && b[i] == b'\\' && matches!(b[i + 1], b'\n' | b'\r') {
            let l = 1 + eol_len(b, i + 1);
            out.push(Tp::new(TrK::Other, false, i, l)?);
            i += l;
        } else {
            break;
        }
    }
    Ok(i)
}

fn scan_prop_span(b: &[u8], mut p: usize, is_key: bool) -> Result<usize, EE> {
    while p < b.len() {
        let ch = b[p];
        if ch == b'\\' {
            if p + 1 >= b.len() {
                return Ok(b.len());
            }
            let nb = b[p + 1];
            if matches!(nb, b'\n' | b'\r') {
                p += 1 + eol_len(b, p + 1);
                while p < b.len() && is_prop_ws(b[p]) {
                    p += 1;
                }
            } else if nb == b'u' {
                p += decode_u_escape(b, p)?.1;
            } else if nb < 0x80 {
                p += 2;
            } else {
                let c = core::str::from_utf8(&b[p + 1..])
                    .map_err(|_| EE::SyntaxError)?
                    .chars()
                    .next()
                    .ok_or(EE::SyntaxError)?;
                p += 1 + c.len_utf8();
            }
            continue;
        }
        if matches!(ch, b'\n' | b'\r') || (is_key && (matches!(ch, b'=' | b':') || is_prop_ws(ch)))
        {
            break;
        }
        p += 1;
    }
    Ok(p)
}

fn push_tok(b: &mut CstBuilder, k: TK, lo: usize, hi: usize, l: &[Tp], r: &[Tp]) -> Result<(), EE> {
    b.push_token(k, 0, SpanRef::source(lo, hi - lo)?, l, r)?;
    Ok(())
}

/// Parses `src` into a lossless Java `.properties` [`CstTree`] with default options.
pub fn parse_properties_cst(src: SourceBuf) -> Result<CstTree, EE> {
    parse_properties_cst_with_options(src, PropertiesOptions::default())
}

/// Parses `src` into a lossless Java `.properties` [`CstTree`] under `opts`.
pub fn parse_properties_cst_with_options(
    src: SourceBuf,
    opts: PropertiesOptions,
) -> Result<CstTree, EE> {
    let raw = src.as_bytes().to_vec();
    let (b, n) = (raw.as_slice(), raw.len());
    let mut builder = CstBuilder::new(FormatId::Properties, src);
    builder.start_node(SK::ROOT, 0, 0)?;
    builder.start_node(SK::OBJECT, 0, 0)?;
    let (mut pos, mut lead, mut count) = (0usize, Vec::new(), 0usize);
    if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
        lead.push(Tp::new(TrK::Other, false, 0, 3)?);
        pos = 3;
    }

    loop {
        while pos < n {
            pos = push_prop_ws(b, pos, &mut lead)?;
            if pos >= n {
                break;
            }
            if matches!(b[pos], b'\n' | b'\r') {
                let l = eol_len(b, pos);
                lead.push(Tp::new(TrK::Newline, false, pos, l)?);
                pos += l;
            } else if matches!(b[pos], b'#' | b'!') {
                let mut ce = pos;
                while ce < n && !matches!(b[ce], b'\n' | b'\r') {
                    ce += 1;
                }
                Tp::push_split(&mut lead, TrK::LineComment, false, pos, ce - pos)?;
                pos = ce;
                if pos < n {
                    let l = eol_len(b, pos);
                    lead.push(Tp::new(TrK::Newline, false, pos, l)?);
                    pos += l;
                }
            } else {
                break;
            }
        }
        if pos >= n {
            break;
        }
        if opts.max_nodes != 0 {
            count += 1;
            if count > opts.max_nodes {
                return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
            }
        }
        let key_lo = pos;
        let key_hi = scan_prop_span(b, key_lo, true)?;
        let mut key_tr = Vec::new();
        let after_ws = push_sep_ws_cont(b, key_hi, &mut key_tr)?;
        builder.start_node(SK::MEMBER, 0, 0)?;
        push_tok(&mut builder, TK::SCALAR, key_lo, key_hi, &lead, &key_tr)?;
        lead.clear();
        let val_lo = if after_ws < n && matches!(b[after_ws], b'=' | b':') {
            let mut sep_tr = Vec::new();
            let vs = push_sep_ws_cont(b, after_ws + 1, &mut sep_tr)?;
            push_tok(
                &mut builder,
                TK::PUNCT,
                after_ws,
                after_ws + 1,
                &[],
                &sep_tr,
            )?;
            vs
        } else {
            after_ws
        };
        let val_hi = scan_prop_span(b, val_lo, false)?;
        let mut val_tr = Vec::new();
        pos = val_hi;
        if pos < n && matches!(b[pos], b'\n' | b'\r') {
            let l = eol_len(b, pos);
            val_tr.push(Tp::new(TrK::Newline, false, pos, l)?);
            pos += l;
        }
        builder.start_node(SK::SCALAR, 0, 0)?;
        push_tok(&mut builder, TK::SCALAR, val_lo, val_hi, &[], &val_tr)?;
        builder.finish_node()?;
        builder.finish_node()?;
    }
    builder.finish_node()?;
    push_tok(&mut builder, TK::EOF, n, n, &lead, &[])?;
    builder.finish_node()?;
    Ok(builder.finish()?)
}

pub(crate) fn member_key_token(t: &CstTree, m: NodeId) -> Option<TokenId> {
    t.children_of(m).first()?.as_token()
}
pub(crate) fn member_sep_token(t: &CstTree, m: NodeId) -> Option<TokenId> {
    t.children_of(m).get(1)?.as_token()
}
pub(crate) fn member_val_node(t: &CstTree, m: NodeId) -> Option<NodeId> {
    t.children_of(m).last()?.as_node()
}

fn record_comments(tree: &CstTree, facts: &mut TreeFacts, tid: TokenId, ti: u32) {
    if !tree.token(tid).is_some_and(|t| t.has_comment()) {
        return;
    }
    for &p in tree
        .leading_trivia(tid)
        .iter()
        .chain(tree.trailing_trivia(tid))
    {
        if p.kind().is_comment() {
            let sp = if p.is_synth() {
                let Some(s) = facts.push_arena(tree.trivia_bytes(p)) else {
                    continue;
                };
                s
            } else {
                FactSpan::source(u64::from(p.offset()), p.len())
            };
            facts.push(ti, FactKind::Comment(sp));
        }
    }
}

fn emit_str<'a>(
    sink: &mut TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    off: Option<u64>,
    b: &[u8],
    role: NR,
) -> Result<<TapeSink<'a> as DemandSink>::Regs, EE> {
    let fl = if b.is_ascii() {
        node_flags::PURE_ASCII
    } else {
        0
    };
    let (r, a) = match off {
        Some(o) => sink.on_scalar(regs, o, b.len() as u32, NK::String, role, fl),
        None => sink.on_scalar_bytes(regs, b, NK::String, role, fl),
    };
    (a == SinkAction::Continue)
        .then_some(r)
        .ok_or(EE::InvalidResult)
}

/// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from a `.properties` [`CstTree`].
pub fn project_properties_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    project_properties_tape_with_options(tree, PropertiesOptions::default())
}

/// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from a `.properties` [`CstTree`] under `opts`.
pub fn project_properties_tape_with_options(
    tree: &CstTree,
    opts: PropertiesOptions,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    let root_obj = root_value_node(tree).ok_or(EE::InvalidTarget)?;
    let mut kept: Vec<(Cow<'_, [u8]>, NodeId)> = Vec::new();
    for &c in tree.children_of(root_obj) {
        let Some(mn) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER)) else {
            continue;
        };
        let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?;
        let dk = decode_properties_text(tree.token_bytes(kt))?;
        if opts.duplicates == Duplicates::All {
            kept.push((dk, mn));
        } else if let Some(slot) = kept.iter_mut().find(|(ek, _)| ek.as_ref() == dk.as_ref()) {
            match opts.duplicates {
                Duplicates::Refuse => return Err(EE::SyntaxError),
                Duplicates::Last => slot.1 = mn,
                _ => {}
            }
        } else {
            kept.push((dk, mn));
        }
    }
    let src = tree.source().as_bytes();
    let mut sink = TapeSink::new(src);
    let (mut regs, mut facts, mut prov) = (
        sink.init_regs(),
        TreeFacts::new(),
        Vec::with_capacity(kept.len() * 2 + 1),
    );
    if let Some(eof) = tree
        .last_child_token(tree.root())
        .filter(|&t| tree.is_tok_kind(t, TK::EOF))
    {
        record_comments(tree, &mut facts, eof, 0);
    }
    let run = (|| -> Result<(), EE> {
        let (r, a) = sink.on_open(regs, 0, NK::Object, NR::Value);
        regs = r;
        if a != SinkAction::Continue {
            return Err(EE::InvalidResult);
        }
        prov.push(TapeProvenance::Direct(ChildId::node(root_obj)?));
        for (dk, mn) in kept {
            let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?;
            let ktok = tree.token(kt).ok_or(EE::InvalidTarget)?;
            record_comments(tree, &mut facts, kt, prov.len() as u32);
            let koff = (!ktok.span.is_synth() && matches!(dk, Cow::Borrowed(_)))
                .then_some(u64::from(ktok.span.offset()));
            regs = emit_str(&mut sink, regs, koff, &dk, NR::Key)?;
            prov.push(TapeProvenance::Direct(ChildId::token(kt)?));
            let vn = member_val_node(tree, mn).ok_or(EE::InvalidTarget)?;
            let vt = tree.first_token(vn).ok_or(EE::InvalidTarget)?;
            let vtok = tree.token(vt).ok_or(EE::InvalidTarget)?;
            let dv = decode_properties_text(tree.token_bytes(vt))?;
            let voff = (!vtok.span.is_synth() && matches!(dv, Cow::Borrowed(_)))
                .then_some(u64::from(vtok.span.offset()));
            regs = emit_str(&mut sink, regs, voff, &dv, NR::Value)?;
            prov.push(TapeProvenance::Direct(ChildId::node(vn)?));
        }
        let (r, a) = sink.on_close(regs, src.len() as u64, NK::Object);
        regs = r;
        (a == SinkAction::Continue)
            .then_some(())
            .ok_or(EE::InvalidResult)
    })();
    sink.finish_regs(regs);
    run?;
    let tape = sink
        .finish(src.len() as u64)
        .map_err(|_| EE::InvalidResult)?;
    Ok((
        tape,
        (!facts.is_empty()).then(|| {
            facts.finalize();
            facts
        }),
        prov,
    ))
}
