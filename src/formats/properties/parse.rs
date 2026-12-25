//! Lossless Java `.properties` CST parser, escape/continuation decoder, and tape projector.

#![forbid(unsafe_code)]

use alloc::{borrow::Cow, vec::Vec};

use super::{PropertiesOptions, root_value_node};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::eol_len;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{ChildId, CstBuilder, CstTree, NodeId, TokenId, TriviaKind as TrK};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind, FactSpan, TreeFacts};
use crate::model::format::Duplicates;
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape, node_flags,
};

macro_rules! prop_p_helpers {
    ($($vis:vis fn $name:ident $(<$lt:lifetime>)? ($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$( $vis fn $name $(<$lt>)? ($($a: $t),*) -> $r { $b } )*};
}
prop_p_helpers!(
    pub(crate) fn is_prop_ws(b: u8) -> bool = matches!(b, b' ' | b'\t' | b'\x0C');
    fn hex4(b: &[u8]) -> Option<u32> = b.get(..4)?.iter().try_fold(0u32, |acc, &c| Some((acc << 4) | u32::from(match c { b'0'..=b'9' => c - b'0', b'a'..=b'f' => c - b'a' + 10, b'A'..=b'F' => c - b'A' + 10, _ => return None })));
    fn decode_u_escape(b: &[u8], i: usize) -> Result<(char, usize), EE> = { let hi = hex4(&b[i + 2..]).ok_or(EE::SyntaxError)?; if !(0xD800..=0xDBFF).contains(&hi) { return Ok((char::from_u32(hi).ok_or(EE::SyntaxError)?, 6)); } let lo = (b.get(i + 6..i + 8) == Some(b"\\u")).then(|| hex4(&b[i + 8..])).flatten().filter(|v| (0xDC00..=0xDFFF).contains(v)).ok_or(EE::SyntaxError)?; Ok((char::from_u32(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)).ok_or(EE::SyntaxError)?, 12)) };
    fn push_prop_ws(b: &mut CstBuilder, i: usize) -> Result<usize, EE> = { let mut i = i; loop { let s = b.source_bytes(); let Some(&ch) = s.get(i) else { return Ok(i) }; if !is_prop_ws(ch) { return Ok(i); } let (lo, k) = (i, match ch { b'\t' => TrK::Tab, b' ' => TrK::Space, _ => TrK::Other }); i += 1 + s[i + 1..].iter().take_while(|&&c| c == ch).count(); b.push_src_trivia(k, lo, i - lo)?; } };
    fn push_sep_ws_cont(b: &mut CstBuilder, i: usize) -> Result<usize, EE> = { let mut i = i; loop { i = push_prop_ws(b, i)?; let s = b.source_bytes(); if i + 1 < s.len() && s[i] == b'\\' && matches!(s[i + 1], b'\n' | b'\r') { let l = 1 + eol_len(s, i + 1); b.push_src_trivia(TrK::Other, i, l)?; i += l; } else { return Ok(i); } } };
    fn scan_prop_span(b: &[u8], p: usize, is_key: bool) -> Result<usize, EE> = { let mut p = p; while p < b.len() { let ch = b[p]; if ch == b'\\' { p = step_prop_escape(b, p, None)?; } else if matches!(ch, b'\n' | b'\r') || (is_key && (matches!(ch, b'=' | b':') || is_prop_ws(ch))) { break; } else { p += 1; } } Ok(p) };
    fn push_tok(b: &mut CstBuilder, k: TK, lo: usize, hi: usize, l0: u32, l1: u32, t1: u32) -> Result<(), EE> = { b.push_token_marked(k, 0, SpanRef::source(lo, hi - lo)?, l0, l1, t1)?; Ok(()) };
    fn push_leaf(b: &mut CstBuilder, lo: usize, hi: usize, t0: u32) -> Result<(), EE> = { let t1 = b.mark_trivia(); b.push_leaf_node_marked(SK::SCALAR, 0, TK::SCALAR, 0, SpanRef::source(lo, hi - lo)?, (t0, t0, t1))?; Ok(()) };
    pub(crate) fn member_key_token(t: &CstTree, m: NodeId) -> Option<TokenId> = t.children_of(m).first()?.as_token();
    pub(crate) fn member_sep_token(t: &CstTree, m: NodeId) -> Option<TokenId> = t.children_of(m).get(1)?.as_token();
    pub(crate) fn member_val_node(t: &CstTree, m: NodeId) -> Option<NodeId> = t.children_of(m).last()?.as_node();
    fn record_comments(tree: &CstTree, facts: &mut TreeFacts, tid: TokenId, ti: u32) -> () = { if !tree.token(tid).is_some_and(|t| t.has_comment()) { return; } for &p in tree.leading_trivia(tid).iter().chain(tree.trailing_trivia(tid)) { if p.kind().is_comment() && let Some(sp) = if p.is_synth() { facts.push_arena(tree.trivia_bytes(p)) } else { Some(FactSpan::source(u64::from(p.offset()), p.len())) } { facts.push(ti, FactKind::Comment(sp)); } } };
    fn emit_str<'a>(sink: &mut TapeSink<'a>, regs: <TapeSink<'a> as DemandSink>::Regs, off: Option<u64>, b: &[u8], role: NR) -> Result<<TapeSink<'a> as DemandSink>::Regs, EE> = { let fl = if b.is_ascii() { node_flags::PURE_ASCII } else { 0 }; let (r, a) = match off { Some(o) => sink.on_scalar(regs, o, b.len() as u32, NK::String, role, fl), None => sink.on_scalar_bytes(regs, b, NK::String, role, fl) }; (a == SinkAction::Continue).then_some(r).ok_or(EE::InvalidResult) };
);

fn step_prop_escape(b: &[u8], i: usize, out: Option<&mut Vec<u8>>) -> Result<usize, EE> {
    let Some(&nb) = b.get(i + 1) else {
        return Ok(b.len());
    };
    if matches!(nb, b'\n' | b'\r') {
        let mut p = i + 1 + eol_len(b, i + 1);
        p += b[p..].iter().take_while(|&&c| is_prop_ws(c)).count();
        return Ok(p);
    }
    let (ch, step) = match nb {
        b't' => ('\t', 2),
        b'n' => ('\n', 2),
        b'r' => ('\r', 2),
        b'f' => ('\x0C', 2),
        b'\\' => ('\\', 2),
        b'u' => decode_u_escape(b, i)?,
        c if c < 0x80 => (char::from(c), 2),
        _ => {
            let ch = core::str::from_utf8(&b[i + 1..])
                .map_err(|_| EE::SyntaxError)?
                .chars()
                .next()
                .ok_or(EE::SyntaxError)?;
            (ch, 1 + ch.len_utf8())
        }
    };
    if let Some(o) = out {
        let mut cbuf = [0u8; 4];
        o.extend_from_slice(ch.encode_utf8(&mut cbuf).as_bytes());
    }
    Ok(i + step)
}

/// Decodes a raw Java `.properties` key or value slice (handling `\` continuations,
/// `\t`/`\n`/`\r`/`\f`/`\\`, `\uXXXX` with surrogate pairs, and `\<other>` -> `<other>`).
pub fn decode_properties_text(raw: &[u8]) -> Result<Cow<'_, [u8]>, EE> {
    if !raw.contains(&b'\\') {
        return Ok(Cow::Borrowed(raw));
    }
    let (mut out, mut i) = (Vec::with_capacity(raw.len()), 0usize);
    while i < raw.len() {
        if raw[i] == b'\\' {
            i = step_prop_escape(raw, i, Some(&mut out))?;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    Ok(Cow::Owned(out))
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
    let n = src.len();
    let mut builder = CstBuilder::new(FormatId::Properties, src);
    builder.start_node(SK::ROOT, 0, 0)?;
    builder.start_node(SK::OBJECT, 0, 0)?;
    let (mut pos, mut count, mut l0) = (0usize, 0usize, 0u32);
    if builder.source_bytes().starts_with(&[0xEF, 0xBB, 0xBF]) {
        builder.push_src_trivia(TrK::Other, 0, 3)?;
        pos = 3;
    }
    let (l0, l1) = loop {
        while pos < n {
            pos = push_prop_ws(&mut builder, pos)?;
            let s = builder.source_bytes();
            if pos < n && matches!(s[pos], b'\n' | b'\r') {
                let l = eol_len(s, pos);
                builder.push_src_trivia(TrK::Newline, pos, l)?;
                pos += l;
            } else if pos < n && matches!(s[pos], b'#' | b'!') {
                let ce = s[pos..]
                    .iter()
                    .position(|&c| matches!(c, b'\n' | b'\r'))
                    .map_or(n, |d| pos + d);
                builder.push_src_trivia(TrK::LineComment, pos, ce - pos)?;
                pos = ce;
                if pos < n {
                    let l = eol_len(builder.source_bytes(), pos);
                    builder.push_src_trivia(TrK::Newline, pos, l)?;
                    pos += l;
                }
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
        let key_lo = pos;
        let key_hi = scan_prop_span(builder.source_bytes(), key_lo, true)?;
        let after_ws = push_sep_ws_cont(&mut builder, key_hi)?;
        let k1 = builder.mark_trivia();
        builder.start_node(SK::MEMBER, 0, 0)?;
        push_tok(&mut builder, TK::SCALAR, key_lo, key_hi, l0, l1, k1)?;
        let (val_lo, s1) =
            if after_ws < n && matches!(builder.source_bytes()[after_ws], b'=' | b':') {
                let vs = push_sep_ws_cont(&mut builder, after_ws + 1)?;
                let s1 = builder.mark_trivia();
                push_tok(&mut builder, TK::PUNCT, after_ws, after_ws + 1, k1, k1, s1)?;
                (vs, s1)
            } else {
                (after_ws, k1)
            };
        let val_hi = scan_prop_span(builder.source_bytes(), val_lo, false)?;
        pos = val_hi;
        if pos < n && matches!(builder.source_bytes()[pos], b'\n' | b'\r') {
            let l = eol_len(builder.source_bytes(), pos);
            builder.push_src_trivia(TrK::Newline, pos, l)?;
            pos += l;
        }
        push_leaf(&mut builder, val_lo, val_hi, s1)?;
        builder.finish_node()?;
        l0 = builder.mark_trivia();
    };
    builder.finish_node()?;
    push_tok(&mut builder, TK::EOF, n, n, l0, l1, l1)?;
    builder.finish_node()?;
    Ok(builder.finish()?)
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
        let dk = decode_properties_text(
            tree.token_bytes(member_key_token(tree, mn).ok_or(EE::InvalidTarget)?),
        )?;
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
