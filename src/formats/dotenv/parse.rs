//! Lossless Dotenv CST parser, escape decoder, optional `$VAR` expander, and tape projector.

#![forbid(unsafe_code)]

use alloc::{borrow::Cow, collections::BTreeMap, string::String, vec::Vec};

use super::{DotenvOptions, root_value_node};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::eol_len;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    ChildId, CstBuilder, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece as Tp,
    token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind, FactSpan, FactStyle, TreeFacts};
use crate::model::format::Duplicates;
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape, node_flags,
};

pub(crate) const FLAG_BACKTICK: u8 = TF::BLOCK_SCALAR;
const MAX_EXPAND_DEPTH: usize = 32;
const MAX_EXPAND_BYTES: usize = 16 * 1024 * 1024;

macro_rules! env_p_helpers {
    ($($vis:vis fn $name:ident $(<$lt:lifetime>)? ($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$( $vis fn $name $(<$lt>)? ($($a: $t),*) -> $r { $b } )*};
}
env_p_helpers!(
    pub(crate) fn is_hws(b: u8) -> bool = matches!(b, b' ' | b'\t');
    pub(crate) fn is_key_start(b: u8) -> bool = b.is_ascii_alphabetic() || b == b'_';
    pub(crate) fn is_key_cont(b: u8) -> bool = b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-');
    pub(crate) fn is_valid_key(key: &str) -> bool = { let b = key.as_bytes(); !b.is_empty() && is_key_start(b[0]) && b[1..].iter().all(|&c| is_key_cont(c)) };
    fn hex4(b: &[u8]) -> Option<u32> = b.get(..4)?.iter().try_fold(0u32, |v, &c| Some((v << 4) | u32::from(match c { b'0'..=b'9' => c - b'0', b'a'..=b'f' => c - b'a' + 10, b'A'..=b'F' => c - b'A' + 10, _ => return None })));
    fn push_hws(b: &[u8], i: usize, out: &mut Vec<Tp>) -> Result<usize, EE> = { let mut i = i; while i < b.len() && is_hws(b[i]) { let (s, k) = (i, if b[i] == b'\t' { TrK::Tab } else { TrK::Space }); while i < b.len() && b[i] == b[s] { i += 1; } Tp::push_split(out, k, false, s, i - s)?; } Ok(i) };
    fn push_eol(b: &[u8], i: usize, out: &mut Vec<Tp>) -> Result<usize, EE> = { if i < b.len() && matches!(b[i], b'\n' | b'\r') { let l = eol_len(b, i); out.push(Tp::new(TrK::Newline, false, i, l)?); return Ok(i + l); } Ok(i) };
    fn scan_comment(b: &[u8], p: usize, out: &mut Vec<Tp>) -> Result<usize, EE> = { let ce = b[p..].iter().position(|&c| matches!(c, b'\n' | b'\r')).map_or(b.len(), |d| p + d); Tp::push_split(out, TrK::LineComment, false, p, ce - p)?; push_eol(b, ce, out) };
    fn push_checked(out: &mut Vec<u8>, chunk: &[u8], budget: &mut usize) -> Result<(), EE> = { if chunk.len() > *budget { return Err(EE::Limit(CstLimitError::NodeLimitExceeded)); } *budget -= chunk.len(); out.extend_from_slice(chunk); Ok(()) };
    fn push_tok(b: &mut CstBuilder, k: TK, fl: u8, lo: usize, hi: usize, l: &[Tp], r: &[Tp]) -> Result<(), EE> = { b.push_token(k, fl, SpanRef::source(lo, hi - lo)?, l, r)?; Ok(()) };
    pub(crate) fn member_has_export(t: &CstTree, m: NodeId) -> bool = t.children_of(m).first().and_then(|c| c.as_token()).is_some_and(|tk| t.is_tok_kind(tk, TK::DIRECTIVE));
    pub(crate) fn member_key_token(t: &CstTree, m: NodeId) -> Option<TokenId> = t.children_of(m).get(usize::from(member_has_export(t, m)))?.as_token();
    pub(crate) fn member_val_node(t: &CstTree, m: NodeId) -> Option<NodeId> = t.children_of(m).get(2 + usize::from(member_has_export(t, m)))?.as_node();
    fn record_comments(tree: &CstTree, facts: &mut TreeFacts, tid: TokenId, ti: u32) -> () = { if !tree.token(tid).is_some_and(|t| t.has_comment()) { return; } for &p in tree.leading_trivia(tid).iter().chain(tree.trailing_trivia(tid)) { if p.kind().is_comment() && let Some(sp) = if p.is_synth() { facts.push_arena(tree.trivia_bytes(p)) } else { Some(FactSpan::source(u64::from(p.offset()), p.len())) } { facts.push(ti, FactKind::Comment(sp)); } } };
    fn emit_str<'a>(sink: &mut TapeSink<'a>, regs: <TapeSink<'a> as DemandSink>::Regs, off: Option<u64>, b: &[u8], role: NR) -> Result<<TapeSink<'a> as DemandSink>::Regs, EE> = { let fl = if b.is_ascii() { node_flags::PURE_ASCII } else { 0 }; let (r, a) = match off { Some(o) => sink.on_scalar(regs, o, b.len() as u32, NK::String, role, fl), None => sink.on_scalar_bytes(regs, b, NK::String, role, fl) }; (a == SinkAction::Continue).then_some(r).ok_or(EE::InvalidResult) };
);

fn decode_esc(b: &[u8], i: usize) -> Result<(char, usize), EE> {
    match *b.get(i + 1).ok_or(EE::SyntaxError)? {
        b'n' => Ok(('\n', 2)),
        b'r' => Ok(('\r', 2)),
        b't' => Ok(('\t', 2)),
        b'f' => Ok(('\u{000C}', 2)),
        b'b' => Ok(('\u{0008}', 2)),
        b'v' => Ok(('\u{000B}', 2)),
        b'0' => Ok(('\0', 2)),
        b'u' => {
            let hi = hex4(&b[i + 2..]).ok_or(EE::SyntaxError)?;
            if !(0xD800..=0xDBFF).contains(&hi) {
                return Ok((char::from_u32(hi).ok_or(EE::SyntaxError)?, 6));
            }
            let lo = (b.get(i + 6..i + 8) == Some(b"\\u"))
                .then(|| hex4(&b[i + 8..]))
                .flatten()
                .filter(|v| (0xDC00..=0xDFFF).contains(v))
                .ok_or(EE::SyntaxError)?;
            let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
            Ok((char::from_u32(cp).ok_or(EE::SyntaxError)?, 12))
        }
        c if c < 0x80 => Ok((char::from(c), 2)),
        _ => {
            let c = core::str::from_utf8(&b[i + 1..])
                .map_err(|_| EE::SyntaxError)?
                .chars()
                .next()
                .ok_or(EE::SyntaxError)?;
            Ok((c, 1 + c.len_utf8()))
        }
    }
}

/// Decodes a raw Dotenv value token (double-quoted, single-quoted, backtick, or bare).
pub fn decode_dotenv_value(raw: &[u8], flags: u8) -> Result<Cow<'_, [u8]>, EE> {
    let q = match flags & (TF::SINGLE_QUOTED | FLAG_BACKTICK | TF::DOUBLE_QUOTED) {
        f if (f & TF::SINGLE_QUOTED) != 0 => b'\'',
        f if (f & FLAG_BACKTICK) != 0 => b'`',
        f if (f & TF::DOUBLE_QUOTED) != 0 => b'"',
        _ => return Ok(Cow::Borrowed(raw)),
    };
    let inner = raw
        .strip_prefix(&[q])
        .and_then(|s| s.strip_suffix(&[q]))
        .ok_or(EE::SyntaxError)?;
    if q != b'"' || !inner.contains(&b'\\') {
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
    Ok(Cow::Owned(out))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExpandMode {
    Bare,
    EscDollar,
    DoubleQuoted,
}

fn expand_bytes(
    b: &[u8],
    env: &BTreeMap<String, String>,
    mode: ExpandMode,
    depth: usize,
    budget: &mut usize,
    out: &mut Vec<u8>,
) -> Result<(), EE> {
    if depth > MAX_EXPAND_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    let (mut i, mut cbuf) = (0usize, [0u8; 4]);
    while i < b.len() {
        if mode == ExpandMode::DoubleQuoted && b[i] == b'\\' {
            let (ch, step) = decode_esc(b, i)?;
            push_checked(out, ch.encode_utf8(&mut cbuf).as_bytes(), budget)?;
            i += step;
        } else if mode == ExpandMode::EscDollar && b[i] == b'\\' && b.get(i + 1) == Some(&b'$') {
            push_checked(out, b"$", budget)?;
            i += 2;
        } else if b[i] != b'$' {
            let s = i;
            i += 1;
            while i < b.len() && b[i] != b'$' && !(mode != ExpandMode::Bare && b[i] == b'\\') {
                i += 1;
            }
            push_checked(out, &b[s..i], budget)?;
        } else if b.get(i + 1) == Some(&b'{') {
            let (mut d, mut j) = (1usize, i + 2);
            while j < b.len() && d > 0 {
                if mode == ExpandMode::DoubleQuoted && b[j] == b'\\' && j + 1 < b.len() {
                    j += decode_esc(b, j)?.1;
                    continue;
                }
                if mode == ExpandMode::EscDollar && b[j] == b'\\' && b.get(j + 1) == Some(&b'$') {
                    j += 2;
                    continue;
                }
                d = d + usize::from(b[j] == b'{') - usize::from(b[j] == b'}');
                j += 1;
            }
            if d != 0 {
                push_checked(out, b"$", budget)?;
                i += 1;
                continue;
            }
            let expr = &b[i + 2..j - 1];
            let k = expr
                .iter()
                .take_while(|&&c| c.is_ascii_alphanumeric() || c == b'_')
                .count();
            let (name, rest) = expr.split_at(k);
            let val = core::str::from_utf8(name)
                .ok()
                .and_then(|ns| env.get(ns))
                .map(String::as_str);
            let non_empty = val.is_some_and(|v| !v.is_empty());
            if let Some(def) = rest.strip_prefix(b":-") {
                if let Some(v) = val.filter(|_| non_empty) {
                    push_checked(out, v.as_bytes(), budget)?;
                } else {
                    expand_bytes(def, env, mode, depth + 1, budget, out)?;
                }
            } else if let Some(def) = rest.strip_prefix(b"-") {
                match val {
                    Some(v) => push_checked(out, v.as_bytes(), budget)?,
                    None => expand_bytes(def, env, mode, depth + 1, budget, out)?,
                }
            } else if let Some(alt) = rest
                .strip_prefix(b":+")
                .filter(|_| non_empty)
                .or_else(|| rest.strip_prefix(b"+").filter(|_| val.is_some()))
            {
                expand_bytes(alt, env, mode, depth + 1, budget, out)?;
            } else if let Some(v) = val.filter(|_| rest.is_empty()) {
                push_checked(out, v.as_bytes(), budget)?;
            }
            i = j;
        } else if b.get(i + 1).is_some_and(|&c| is_key_start(c)) {
            let j = i
                + 2
                + b[i + 2..]
                    .iter()
                    .take_while(|&&c| c.is_ascii_alphanumeric() || c == b'_')
                    .count();
            if let Some(v) = core::str::from_utf8(&b[i + 1..j])
                .ok()
                .and_then(|ns| env.get(ns))
            {
                push_checked(out, v.as_bytes(), budget)?;
            }
            i = j;
        } else {
            push_checked(out, b"$", budget)?;
            i += 1;
        }
    }
    Ok(())
}

/// Expands `$VAR`, `${VAR}`, `${VAR:-default}`, `${VAR-default}`, `${VAR:+alt}`, and `${VAR+alt}`
/// references in `input` using `env` (preserving `\$` escapes when `honor_backslash_dollar`).
#[must_use]
pub fn expand_dotenv_vars(
    input: &str,
    env: &BTreeMap<String, String>,
    honor_backslash_dollar: bool,
) -> String {
    let (mut out, mut budget) = (Vec::with_capacity(input.len()), MAX_EXPAND_BYTES);
    let mode = if honor_backslash_dollar {
        ExpandMode::EscDollar
    } else {
        ExpandMode::Bare
    };
    let _ = expand_bytes(input.as_bytes(), env, mode, 0, &mut budget, &mut out);
    String::from_utf8(out).unwrap_or_default()
}

/// Parses `src` into a lossless Dotenv [`CstTree`] with default options.
pub fn parse_dotenv_cst(src: SourceBuf) -> Result<CstTree, EE> {
    parse_dotenv_cst_with_options(src, DotenvOptions::default())
}

/// Parses `src` into a lossless Dotenv [`CstTree`] under `opts`.
pub fn parse_dotenv_cst_with_options(src: SourceBuf, opts: DotenvOptions) -> Result<CstTree, EE> {
    let raw = src.as_bytes().to_vec();
    let (b, n) = (raw.as_slice(), raw.len());
    let mut builder = CstBuilder::new(FormatId::Dotenv, src);
    builder.start_node(SK::ROOT, 0, 0)?;
    builder.start_node(SK::OBJECT, 0, 0)?;
    let (mut pos, mut lead, mut count) = (0usize, Vec::new(), 0usize);
    if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
        lead.push(Tp::new(TrK::Other, false, 0, 3)?);
        pos = 3;
    }
    loop {
        while pos < n {
            pos = push_hws(b, pos, &mut lead)?;
            if pos < n && matches!(b[pos], b'\n' | b'\r') {
                pos = push_eol(b, pos, &mut lead)?;
            } else if pos < n && b[pos] == b'#' {
                pos = scan_comment(b, pos, &mut lead)?;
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
        builder.start_node(SK::MEMBER, 0, 0)?;
        if b[pos..].starts_with(b"export") && b.get(pos + 6).is_some_and(|&c| is_hws(c)) {
            let mut exp_tr = Vec::new();
            let next = push_hws(b, pos + 6, &mut exp_tr)?;
            if next < n && b[next] != b'=' {
                push_tok(&mut builder, TK::DIRECTIVE, 0, pos, pos + 6, &lead, &exp_tr)?;
                lead.clear();
                pos = next;
            }
        }
        if pos >= n || !is_key_start(b[pos]) {
            return Err(EE::SyntaxError);
        }
        let key_lo = pos;
        pos += 1 + b[pos + 1..].iter().take_while(|&&c| is_key_cont(c)).count();
        let key_hi = pos;
        let (mut key_tr, mut eq_tr, mut val_tr) = (Vec::new(), Vec::new(), Vec::new());
        pos = push_hws(b, pos, &mut key_tr)?;
        if pos >= n || b[pos] != b'=' {
            return Err(EE::SyntaxError);
        }
        let eq_pos = pos;
        let val_lo = push_hws(b, eq_pos + 1, &mut eq_tr)?;
        push_tok(&mut builder, TK::IDENT, 0, key_lo, key_hi, &lead, &key_tr)?;
        lead.clear();
        push_tok(&mut builder, TK::PUNCT, 0, eq_pos, eq_pos + 1, &[], &eq_tr)?;
        builder.start_node(SK::SCALAR, 0, 0)?;
        if val_lo >= n || matches!(b[val_lo], b'\n' | b'\r') {
            pos = push_eol(b, val_lo, &mut val_tr)?;
            push_tok(&mut builder, TK::SCALAR, 0, val_lo, val_lo, &[], &val_tr)?;
        } else if matches!(b[val_lo], b'"' | b'\'' | b'`') {
            let (q, mut vp) = (b[val_lo], val_lo + 1);
            while vp < n && b[vp] != q {
                vp += if q == b'"' && b[vp] == b'\\' {
                    decode_esc(b, vp)?.1
                } else {
                    1
                };
            }
            if vp >= n {
                return Err(EE::SyntaxError);
            }
            let after = push_hws(b, vp + 1, &mut val_tr)?;
            pos = if after < n && b[after] == b'#' {
                scan_comment(b, after, &mut val_tr)?
            } else if after < n && !matches!(b[after], b'\n' | b'\r') {
                return Err(EE::SyntaxError);
            } else {
                push_eol(b, after, &mut val_tr)?
            };
            let fl = match q {
                b'"' => TF::DOUBLE_QUOTED,
                b'\'' => TF::SINGLE_QUOTED,
                _ => FLAG_BACKTICK,
            };
            push_tok(&mut builder, TK::STRING, fl, val_lo, vp + 1, &[], &val_tr)?;
        } else if b[val_lo] == b'#' && val_lo > eq_pos + 1 {
            pos = scan_comment(b, val_lo, &mut val_tr)?;
            push_tok(&mut builder, TK::SCALAR, 0, val_lo, val_lo, &[], &val_tr)?;
        } else {
            let (mut vp, mut c_at) = (val_lo, None);
            while vp < n && !matches!(b[vp], b'\n' | b'\r') {
                if b[vp] == b'#' && vp > val_lo && is_hws(b[vp - 1]) {
                    c_at = Some(vp);
                    break;
                }
                vp += 1;
            }
            let mut hi = c_at.unwrap_or(vp);
            while hi > val_lo && is_hws(b[hi - 1]) {
                hi -= 1;
            }
            push_hws(b, hi, &mut val_tr)?;
            pos = match c_at {
                Some(cp) => scan_comment(b, cp, &mut val_tr)?,
                None => push_eol(b, vp, &mut val_tr)?,
            };
            push_tok(&mut builder, TK::SCALAR, 0, val_lo, hi, &[], &val_tr)?;
        }
        builder.finish_node()?;
        builder.finish_node()?;
    }
    builder.finish_node()?;
    push_tok(&mut builder, TK::EOF, 0, n, n, &lead, &[])?;
    builder.finish_node()?;
    Ok(builder.finish()?)
}

/// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from a Dotenv [`CstTree`].
pub fn project_dotenv_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    project_dotenv_tape_with_options(tree, DotenvOptions::default())
}

/// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from a Dotenv [`CstTree`] under `opts`.
pub fn project_dotenv_tape_with_options(
    tree: &CstTree,
    opts: DotenvOptions,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    let root_obj = root_value_node(tree).ok_or(EE::InvalidTarget)?;
    let (mut env, mut expanded, mut keys, mut kept, mut budget) = (
        BTreeMap::<String, String>::new(),
        BTreeMap::<NodeId, Vec<u8>>::new(),
        Vec::<&[u8]>::new(),
        Vec::<NodeId>::new(),
        MAX_EXPAND_BYTES,
    );
    for &c in tree.children_of(root_obj) {
        let Some(mn) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER)) else {
            continue;
        };
        let kb = tree.token_bytes(member_key_token(tree, mn).ok_or(EE::InvalidTarget)?);
        let dup_pos = (opts.duplicates != Duplicates::All)
            .then(|| keys.iter().position(|&ek| ek == kb))
            .flatten();
        if dup_pos.is_some() && opts.duplicates == Duplicates::Refuse {
            return Err(EE::SyntaxError);
        }
        let mut exp_val = None;
        if opts.expand {
            let vt = tree
                .first_token(member_val_node(tree, mn).ok_or(EE::InvalidTarget)?)
                .ok_or(EE::InvalidTarget)?;
            let (vtok, vraw) = (
                tree.token(vt).ok_or(EE::InvalidTarget)?,
                tree.token_bytes(vt),
            );
            let mut vb = Vec::new();
            if (vtok.flags & (TF::SINGLE_QUOTED | FLAG_BACKTICK)) != 0 {
                let dec = decode_dotenv_value(vraw, vtok.flags)?;
                push_checked(&mut vb, &dec, &mut budget)?;
            } else if vtok.has_flag(TF::DOUBLE_QUOTED) {
                let inner = vraw
                    .strip_prefix(b"\"")
                    .and_then(|s| s.strip_suffix(b"\""))
                    .ok_or(EE::SyntaxError)?;
                expand_bytes(
                    inner,
                    &env,
                    ExpandMode::DoubleQuoted,
                    0,
                    &mut budget,
                    &mut vb,
                )?;
            } else {
                expand_bytes(vraw, &env, ExpandMode::Bare, 0, &mut budget, &mut vb)?;
            }
            if let (Ok(ks), Ok(vs)) = (core::str::from_utf8(kb), core::str::from_utf8(&vb))
                && (opts.duplicates != Duplicates::First || !env.contains_key(ks))
            {
                env.insert(String::from(ks), String::from(vs));
            }
            exp_val = Some(vb);
        }
        match dup_pos {
            None => {
                if opts.duplicates != Duplicates::All {
                    keys.push(kb);
                }
                kept.push(mn);
                if let Some(vb) = exp_val {
                    expanded.insert(mn, vb);
                }
            }
            Some(p) if opts.duplicates == Duplicates::Last => {
                let prev = core::mem::replace(&mut kept[p], mn);
                expanded.remove(&prev);
                if let Some(vb) = exp_val {
                    expanded.insert(mn, vb);
                }
            }
            Some(_) => {}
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
        for mn in kept {
            let (ft, kt) = (
                tree.first_token(mn).ok_or(EE::InvalidTarget)?,
                member_key_token(tree, mn).ok_or(EE::InvalidTarget)?,
            );
            let ktok = tree.token(kt).ok_or(EE::InvalidTarget)?;
            let ki = prov.len() as u32;
            record_comments(tree, &mut facts, ft, ki);
            if ft != kt {
                record_comments(tree, &mut facts, kt, ki);
            }
            regs = emit_str(
                &mut sink,
                regs,
                (!ktok.span.is_synth()).then_some(u64::from(ktok.span.offset())),
                tree.token_bytes(kt),
                NR::Key,
            )?;
            prov.push(TapeProvenance::Direct(ChildId::token(kt)?));
            let vn = member_val_node(tree, mn).ok_or(EE::InvalidTarget)?;
            let vt = tree.first_token(vn).ok_or(EE::InvalidTarget)?;
            let vtok = tree.token(vt).ok_or(EE::InvalidTarget)?;
            let vi = prov.len() as u32;
            record_comments(tree, &mut facts, vt, vi);
            let st = if vtok.has_flag(TF::SINGLE_QUOTED) {
                FactStyle::Single
            } else if vtok.has_flag(TF::DOUBLE_QUOTED) {
                FactStyle::Double
            } else if vtok.has_flag(FLAG_BACKTICK) {
                FactStyle::Literal
            } else {
                FactStyle::Plain
            };
            facts.push(vi, FactKind::Style(st));
            regs = if let Some(exp) = expanded.get(&mn) {
                emit_str(&mut sink, regs, None, exp, NR::Value)?
            } else {
                let dec = decode_dotenv_value(tree.token_bytes(vt), vtok.flags)?;
                let q = (vtok.flags & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED | FLAG_BACKTICK)) != 0;
                let off = (!vtok.span.is_synth() && matches!(dec, Cow::Borrowed(_)))
                    .then_some(u64::from(vtok.span.offset()) + u64::from(q));
                emit_str(&mut sink, regs, off, &dec, NR::Value)?
            };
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
