//! Zero-CST streaming HCL2 validator and surgical path-edit byte splicer (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::{vec, vec::Vec};

use crate::model::cst::CstLimitError;
use crate::model::cst::driver::{EditStep, ValueSpec};
use crate::model::cst::editor::TextEdit;
use crate::model::cst::helpers::NameIndex;
use crate::model::cst::layout::EditError;
use crate::model::cst::source::{SourceBuf, SourceEncoding, SpanRef};

use super::HclLimits;
use super::parse::{
    ATTR_TAG, NameTable, has_expr_cont, looks_like_for, scan_general_expr_raw,
    scan_leaf_or_expr_raw, scan_obj_key_raw, skip_bc, skip_run,
};
use super::scalar::{
    decode_hcl_string, format_hcl_scalar, scan_hcl_quoted_budgeted, scan_ident_end, step_eol_at,
};

const MAX_FAST_OPS: usize = 64;

/// Result of a zero-CST surgical [`fast_edit`] on HCL2 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HclFastEdit {
    /// Final normalized UTF-8 document bytes.
    pub bytes: Vec<u8>,
    /// Minimal sorted non-overlapping byte-range edits relative to epoch-0 UTF-8 source.
    pub edits: Vec<TextEdit>,
    /// Original document encoding and BOM state.
    pub encoding: SourceEncoding,
}

/// Validates raw UTF-8 HCL2 bytes in one streaming pass without allocating a CST.
pub(super) fn validate_hcl_streaming(src: &[u8]) -> Result<(), EditError> {
    if src.len() > SpanRef::MAX_LEN {
        return super::parse::parse_hcl_cst(SourceBuf::from_utf8(src.to_vec())?).map(|_| ());
    }
    core::str::from_utf8(src).map_err(|_| EditError::Limit(CstLimitError::InvalidUtf8))?;
    HclFastScanner::new(src, HclLimits::default(), &[]).run()
}

/// Attempts a zero-CST surgical byte-span patch on HCL2 `raw` bytes for static scalar `Set` ops.
pub fn fast_edit(
    raw: &[u8],
    sets: &[(&[EditStep<'_>], &ValueSpec)],
) -> Result<Option<HclFastEdit>, EditError> {
    if sets.is_empty()
        || sets.len() > MAX_FAST_OPS
        || sets.iter().any(|(p, _)| p.is_empty())
        || (0..sets.len()).any(|i| sets[i + 1..].iter().any(|(p, _)| *p == sets[i].0))
    {
        return Ok(None);
    }
    let Some(repls) = sets
        .iter()
        .map(|(_, v)| {
            matches!(
                v,
                ValueSpec::Null
                    | ValueSpec::Bool(_)
                    | ValueSpec::Int(_)
                    | ValueSpec::Float(_)
                    | ValueSpec::String(_)
            )
            .then(|| format_hcl_scalar(v).ok().map(|(_, _, b)| b))
            .flatten()
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let enc = SourceBuf::detect_encoding(raw);
    let (src_utf8, encoding) = if matches!(enc, SourceEncoding::Utf8 { has_bom: false }) {
        if raw.len() > u32::MAX as usize {
            return Err(EditError::Limit(CstLimitError::SourceTooLarge));
        }
        core::str::from_utf8(raw).map_err(|_| EditError::Limit(CstLimitError::InvalidUtf8))?;
        (Cow::Borrowed(raw), enc)
    } else {
        let sbuf = SourceBuf::from_encoded(raw, enc)?;
        (Cow::Owned(sbuf.as_bytes().to_vec()), sbuf.encoding())
    };
    let src = src_utf8.as_ref();
    if src.len() > SpanRef::MAX_LEN {
        return Ok(None);
    }
    let paths: Vec<&[EditStep<'_>]> = sets.iter().map(|(p, _)| *p).collect();
    let mut sc = HclFastScanner::new(src, HclLimits::default(), &paths);
    sc.run()?;
    if sc.fallback || sc.spans.iter().any(Option::is_none) {
        return Ok(None);
    }
    let raw_edits = sc
        .spans
        .into_iter()
        .zip(repls)
        .map(|(sp, r)| {
            let (s, e) = sp.unwrap();
            (s, e, r)
        })
        .collect();
    Ok(splice_edits(src, raw_edits, encoding))
}

fn splice_edits(
    src: &[u8],
    mut raw: Vec<(usize, usize, Vec<u8>)>,
    encoding: SourceEncoding,
) -> Option<HclFastEdit> {
    raw.sort_by_key(|&(s, _, _)| s);
    if raw.windows(2).any(|w| w[0].1 >= w[1].0) {
        return None;
    }
    let cont = |b: Option<&u8>| b.is_some_and(|&x| (x & 0xC0) == 0x80);
    let (mut edits, mut flen) = (Vec::with_capacity(raw.len()), src.len());
    for (mut s, mut e, mut r) in raw {
        if let Some(orig) = src.get(s..e) {
            let mut pfx = orig.iter().zip(&r).take_while(|(a, b)| a == b).count();
            while pfx > 0 && (cont(orig.get(pfx)) || cont(r.get(pfx))) {
                pfx -= 1;
            }
            (s, _) = (s + pfx, r.drain(..pfx));
            let orig = &src[s..e];
            let mut sfx = orig
                .iter()
                .rev()
                .zip(r.iter().rev())
                .take_while(|(a, b)| a == b)
                .count();
            while sfx > 0 && (cont(orig.get(orig.len() - sfx)) || cont(r.get(r.len() - sfx))) {
                sfx -= 1;
            }
            e -= sfx;
            r.truncate(r.len() - sfx);
        }
        if s != e || !r.is_empty() {
            flen = flen - (e - s) + r.len();
            edits.push(TextEdit {
                start: s,
                end: e,
                replacement: r,
            });
        }
    }
    let (mut bytes, mut cur) = (Vec::with_capacity(flen), 0usize);
    for ed in &edits {
        bytes.extend_from_slice(&src[cur..ed.start]);
        bytes.extend_from_slice(&ed.replacement);
        cur = ed.end;
    }
    bytes.extend_from_slice(&src[cur..]);
    Some(HclFastEdit {
        bytes,
        edits,
        encoding,
    })
}

type SavedOcc = Vec<(u8, u16, usize)>;

enum Frame {
    // (in_blk, estart, idx, depth, active, saved[(oi, step, occ)])
    Body(bool, usize, Option<NameIndex>, usize, u64, SavedOcc),
    // (se, ab, after_item, depth, expr_start, saved_nodes, item_idx, tmask, dmask, saved_steps)
    Tuple(
        bool,
        bool,
        bool,
        usize,
        usize,
        usize,
        usize,
        u64,
        u64,
        Vec<(u8, u16)>,
    ),
    // (se, ab, estart, astart, idx, val_start, depth, expr_start, saved_nodes, tmask, dmask, saved_steps)
    Object(
        bool,
        bool,
        usize,
        usize,
        Option<NameIndex>,
        Option<usize>,
        usize,
        usize,
        usize,
        u64,
        u64,
        Vec<(u8, u16)>,
    ),
}

struct HclFastScanner<'a> {
    src: &'a [u8],
    pos: usize,
    limits: HclLimits,
    node_count: usize,
    rescan_budget: usize,
    labels: Vec<(bool, usize, usize)>,
    names: NameTable,
    paths: &'a [&'a [EditStep<'a>]],
    op_step: [u16; MAX_FAST_OPS],
    block_occ: [usize; MAX_FAST_OPS],
    spans: Vec<Option<(usize, usize)>>,
    fallback: bool,
}

impl<'a> HclFastScanner<'a> {
    fn new(src: &'a [u8], limits: HclLimits, paths: &'a [&'a [EditStep<'a>]]) -> Self {
        Self {
            src,
            pos: 0,
            limits,
            node_count: 0,
            rescan_budget: src.len().saturating_mul(4).max(64 * 1024),
            labels: Vec::new(),
            names: NameTable::new(),
            paths,
            op_step: [0; MAX_FAST_OPS],
            block_occ: [0; MAX_FAST_OPS],
            spans: vec![None; paths.len()],
            fallback: false,
        }
    }

    #[inline(always)]
    fn bump(&mut self) -> Result<(), EditError> {
        self.node_count += 1;
        if self.limits.max_nodes > 0 && self.node_count > self.limits.max_nodes {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }

    #[inline(always)]
    fn check_depth(&self, d: usize) -> Result<(), EditError> {
        if d > self.limits.max_depth {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }

    #[inline]
    fn match_step(&self, mut mask: u64, key: Option<&[u8]>, idx: usize) -> (u64, u64) {
        let (mut tm, mut dm) = (0u64, 0u64);
        while mask != 0 {
            let oi = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let st = self.op_step[oi] as usize;
            let hit = match (key, self.paths[oi].get(st)) {
                (Some(kb), Some(EditStep::Key(k))) => k.as_bytes() == kb,
                (None, Some(EditStep::Index(i))) => *i == idx,
                _ => false,
            };
            if hit {
                if st + 1 == self.paths[oi].len() {
                    tm |= 1u64 << oi;
                } else {
                    dm |= 1u64 << oi;
                }
            }
        }
        (tm, dm)
    }

    #[inline]
    fn set_spans(&mut self, mut mask: u64, val: Option<(usize, usize)>) {
        while mask != 0 {
            let oi = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.spans[oi] = val;
        }
    }

    fn run(&mut self) -> Result<(), EditError> {
        if self.src.starts_with(&[0xEF, 0xBB, 0xBF]) {
            self.pos = 3;
        }
        let root_act = if self.paths.len() == MAX_FAST_OPS {
            u64::MAX
        } else {
            (1u64 << self.paths.len()) - 1
        };
        let mut stack = vec![Frame::Body(false, 0, None, 0, root_act, Vec::new())];
        while !stack.is_empty() {
            let parent_in_blk = stack.len() >= 3;
            match stack.last_mut().unwrap() {
                Frame::Body(in_blk, estart, idx, depth, active, saved) => {
                    let (ib, es, d, act) = (*in_blk, *estart, *depth, *active);
                    let _ = self.skip_ws_nl()?;
                    if self.pos >= self.src.len() {
                        if ib {
                            return Err(EditError::SyntaxError);
                        }
                        self.names.entries.truncate(es);
                        stack.pop();
                        break;
                    }
                    if ib && self.src[self.pos] == b'}' {
                        self.pos += 1;
                        if !self.skip_stmt_tail(parent_in_blk)? {
                            return Err(EditError::SyntaxError);
                        }
                        self.names.entries.truncate(es);
                        for &(oi, st, occ) in saved.iter() {
                            (self.op_step[oi as usize], self.block_occ[oi as usize]) = (st, occ);
                        }
                        stack.pop();
                        continue;
                    }
                    let start = self.pos;
                    let ie = scan_ident_end(self.src, start)?.ok_or(EditError::SyntaxError)?;
                    self.pos = ie;
                    self.skip_hws_bc()?;
                    if self.src.get(self.pos) == Some(&b'=')
                        && !matches!(self.src.get(self.pos + 1), Some(b'=' | b'>'))
                    {
                        if self
                            .names
                            .find(self.src, es, idx.as_ref(), &self.src[start..ie])
                            .is_some()
                        {
                            return Err(EditError::SyntaxError);
                        }
                        self.names.push_src(self.src, es, idx, start, ie, ATTR_TAG);
                        self.bump()?;
                        self.pos += 1;
                        self.skip_hws_bc()?;
                        let (tm, dm) = if act != 0 {
                            self.match_step(act, Some(&self.src[start..ie]), 0)
                        } else {
                            (0, 0)
                        };
                        self.start_expr(true, ib, d + 1, tm, dm, &mut stack)?;
                    } else {
                        self.labels.clear();
                        while self.pos < self.src.len() && self.src[self.pos] != b'{' {
                            self.check_depth(
                                d.saturating_add(2).saturating_add(self.labels.len()),
                            )?;
                            let ls = self.pos;
                            let (quoted, le) = if self.src[ls] == b'"' {
                                let md = self.limits.max_depth.saturating_sub(d).saturating_add(1);
                                let (e, _) = scan_hcl_quoted_budgeted(
                                    self.src,
                                    ls,
                                    md,
                                    &mut self.rescan_budget,
                                )?;
                                (true, e)
                            } else if let Some(e) = scan_ident_end(self.src, ls)? {
                                (false, e)
                            } else {
                                return Err(EditError::SyntaxError);
                            };
                            self.pos = le;
                            self.skip_hws_bc()?;
                            self.labels.push((quoted, ls, le));
                        }
                        if self.src.get(self.pos) != Some(&b'{') {
                            return Err(EditError::SyntaxError);
                        }
                        let arity = self.labels.len();
                        let next_d = d.saturating_add(1).saturating_add(arity);
                        match self
                            .names
                            .find(self.src, es, idx.as_ref(), &self.src[start..ie])
                        {
                            Some(ATTR_TAG) => return Err(EditError::SyntaxError),
                            Some(p) if p as usize != arity => return Err(EditError::SyntaxError),
                            None => self
                                .names
                                .push_src(self.src, es, idx, start, ie, arity as u32),
                            _ => {}
                        }
                        self.check_depth(next_d)?;
                        self.bump()?;
                        self.pos += 1;
                        let _ = self.skip_stmt_tail(true)?;
                        let (c_act, c_sv) = if act != 0 {
                            self.match_block_ops(act, &self.src[start..ie], arity)?
                        } else {
                            (0, Vec::new())
                        };
                        stack.push(Frame::Body(
                            true,
                            self.names.entries.len(),
                            None,
                            next_d,
                            c_act,
                            c_sv,
                        ));
                    }
                }
                Frame::Tuple(se, ab, after, d, es, sn, item_i, tm, dm, sv) => {
                    let (se, ab, d, es, sn, tm, dm) = (*se, *ab, *d, *es, *sn, *tm, *dm);
                    if *after {
                        *after = false;
                        let _ = self.skip_ws_nl()?;
                        match self.src.get(self.pos) {
                            Some(b',') => {
                                self.pos += 1;
                                self.skip_inline_tail()?;
                            }
                            Some(b']') => {
                                let saved = core::mem::take(sv);
                                self.close_delim(se, ab, d, es, sn, tm, dm)?;
                                for (oi, st) in saved {
                                    self.op_step[oi as usize] = st;
                                }
                                stack.pop();
                                continue;
                            }
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    let _ = self.skip_ws_nl()?;
                    match *self.src.get(self.pos).ok_or(EditError::SyntaxError)? {
                        b']' => {
                            let saved = core::mem::take(sv);
                            self.close_delim(se, ab, d, es, sn, tm, dm)?;
                            for (oi, st) in saved {
                                self.op_step[oi as usize] = st;
                            }
                            stack.pop();
                        }
                        b',' => return Err(EditError::SyntaxError),
                        _ => {
                            self.bump()?;
                            let i = *item_i;
                            (*item_i, *after) = (i + 1, true);
                            let (it_t, it_d) = if dm != 0 {
                                self.match_step(dm, None, i)
                            } else {
                                (0, 0)
                            };
                            self.start_expr(false, false, d + 1, it_t, it_d, &mut stack)?;
                        }
                    }
                }
                Frame::Object(se, ab, es, as_, idx, vs_opt, d, expr_s, sn, tm, dm, sv) => {
                    let (se, ab, es, as_, d, expr_s, sn, tm, dm) =
                        (*se, *ab, *es, *as_, *d, *expr_s, *sn, *tm, *dm);
                    if let Some(vs) = vs_opt.take() {
                        let av = self.pos;
                        let pnl = self.skip_ws_nl()?;
                        let vnl = self.src[vs..av].ends_with(b"\n");
                        match self.src.get(self.pos) {
                            Some(b',') => {
                                self.pos += 1;
                                self.skip_inline_tail()?;
                            }
                            Some(b'}') => {
                                let saved = core::mem::take(sv);
                                self.names.entries.truncate(es);
                                self.names.arena.truncate(as_);
                                self.close_delim(se, ab, d, expr_s, sn, tm, dm)?;
                                for (oi, st) in saved {
                                    self.op_step[oi as usize] = st;
                                }
                                stack.pop();
                                continue;
                            }
                            _ if pnl || vnl => {}
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    let _ = self.skip_ws_nl()?;
                    let c = *self.src.get(self.pos).ok_or(EditError::SyntaxError)?;
                    if c == b'}' {
                        let saved = core::mem::take(sv);
                        self.names.entries.truncate(es);
                        self.names.arena.truncate(as_);
                        self.close_delim(se, ab, d, expr_s, sn, tm, dm)?;
                        for (oi, st) in saved {
                            self.op_step[oi as usize] = st;
                        }
                        stack.pop();
                        continue;
                    }
                    if c == b',' {
                        return Err(EditError::SyntaxError);
                    }
                    self.bump()?;
                    let ks = self.pos;
                    let (ktk, _, ke) = scan_obj_key_raw(
                        self.src,
                        &mut self.pos,
                        ks,
                        c,
                        d + 1,
                        self.limits.max_depth,
                        &mut self.rescan_budget,
                    )?;
                    let ke_entry = self.names.intern_obj_key(self.src, ktk, ks, ke)?;
                    if self
                        .names
                        .find(
                            self.src,
                            es,
                            idx.as_ref(),
                            ke_entry.bytes(self.src, &self.names.arena),
                        )
                        .is_some()
                    {
                        return Err(EditError::SyntaxError);
                    }
                    self.names.push(self.src, es, idx, ke_entry);
                    let _ = self.skip_ws_nl()?;
                    let sp = self.pos;
                    let sep = *self.src.get(sp).ok_or(EditError::SyntaxError)?;
                    if !matches!(sep, b'=' | b':')
                        || (sep == b'=' && matches!(self.src.get(sp + 1), Some(b'=' | b'>')))
                    {
                        return Err(EditError::SyntaxError);
                    }
                    self.pos += 1;
                    let _ = self.skip_ws_nl()?;
                    *vs_opt = Some(self.pos);
                    let (mt, md) = if dm != 0 {
                        self.match_step(dm, Some(ke_entry.bytes(self.src, &self.names.arena)), 0)
                    } else {
                        (0, 0)
                    };
                    self.start_expr(false, true, d + 1, mt, md, &mut stack)?;
                }
            }
        }
        (self.pos >= self.src.len())
            .then_some(())
            .ok_or(EditError::SyntaxError)
    }

    fn match_block_ops(
        &mut self,
        mut m: u64,
        btype: &[u8],
        arity: usize,
    ) -> Result<(u64, SavedOcc), EditError> {
        let (mut c_act, mut c_sv) = (0u64, Vec::new());
        while m != 0 {
            let oi = m.trailing_zeros() as usize;
            m &= m - 1;
            let (st, path) = (self.op_step[oi] as usize, self.paths[oi]);
            if !matches!(path.get(st), Some(EditStep::Key(k)) if k.as_bytes() == btype) {
                continue;
            }
            let check_n = (path.len() - (st + 1)).min(arity);
            let mut ok = true;
            for j in 0..check_n {
                if !matches!(path[st + 1 + j], EditStep::Key(w) if label_eq(self.src, self.labels[j], w)?)
                {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let next = st + 1 + arity;
            if next >= path.len() {
                self.fallback = true;
            } else if let EditStep::Index(want) = path[next] {
                let occ = self.block_occ[oi];
                self.block_occ[oi] = occ + 1;
                if occ == want {
                    if next + 1 == path.len() {
                        self.fallback = true;
                    } else {
                        c_act |= 1u64 << oi;
                        c_sv.push((oi as u8, st as u16, occ + 1));
                        (self.op_step[oi], self.block_occ[oi]) = ((next + 1) as u16, 0);
                    }
                }
            } else if self.block_occ[oi] == 0 {
                c_act |= 1u64 << oi;
                c_sv.push((oi as u8, st as u16, 1));
                (self.op_step[oi], self.block_occ[oi]) = (next as u16, 0);
            }
        }
        Ok((c_act, c_sv))
    }

    fn start_expr(
        &mut self,
        se: bool,
        ab: bool,
        d: usize,
        tm: u64,
        dm: u64,
        stack: &mut Vec<Frame>,
    ) -> Result<(), EditError> {
        self.check_depth(d)?;
        let s = self.pos;
        let b = *self.src.get(s).ok_or(EditError::SyntaxError)?;
        if matches!(b, b'[' | b'{') && !looks_like_for(self.src, s + 1, b) {
            let sn = self.node_count;
            self.bump()?;
            self.pos += 1;
            self.skip_inline_tail()?;
            let mut sv = Vec::new();
            let mut m = dm;
            while m != 0 {
                let oi = m.trailing_zeros() as usize;
                m &= m - 1;
                sv.push((oi as u8, self.op_step[oi]));
                self.op_step[oi] += 1;
            }
            stack.push(if b == b'[' {
                Frame::Tuple(se, ab, false, d, s, sn, 0, tm, dm, sv)
            } else {
                Frame::Object(
                    se,
                    ab,
                    self.names.entries.len(),
                    self.names.arena.len(),
                    None,
                    None,
                    d,
                    s,
                    sn,
                    tm,
                    dm,
                    sv,
                )
            });
            return Ok(());
        }
        let (_, _, _, end) = scan_leaf_or_expr_raw(
            self.src,
            &mut self.pos,
            s,
            b,
            se,
            d,
            self.limits.max_depth,
            &mut self.rescan_budget,
        )?;
        self.finish_val_trailing(se, ab)?;
        if tm != 0 {
            self.set_spans(tm, Some((s, end)));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn close_delim(
        &mut self,
        se: bool,
        ab: bool,
        depth: usize,
        expr_s: usize,
        sn: usize,
        tm: u64,
        dm: u64,
    ) -> Result<(), EditError> {
        let cp = self.pos;
        if has_expr_cont(self.src, cp + 1, se) {
            if dm != 0 {
                self.set_spans(dm, None);
            }
            (self.pos, self.node_count) = (expr_s, sn);
            let end = scan_general_expr_raw(
                self.src,
                &mut self.pos,
                se,
                depth,
                self.limits.max_depth,
                &mut self.rescan_budget,
            )?;
            let cost = end.saturating_sub(expr_s);
            if cost > self.rescan_budget {
                return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
            }
            self.rescan_budget -= cost;
            self.finish_val_trailing(se, ab)?;
            if tm != 0 {
                self.set_spans(tm, Some((expr_s, end)));
            }
            return Ok(());
        }
        self.pos = cp + 1;
        self.finish_val_trailing(se, ab)?;
        if tm != 0 {
            self.set_spans(tm, Some((expr_s, cp + 1)));
        }
        Ok(())
    }

    #[inline(always)]
    fn finish_val_trailing(&mut self, se: bool, ab: bool) -> Result<(), EditError> {
        if let Some(&b) = self.src.get(self.pos) {
            if b == b'\n' {
                self.pos += 1;
                return Ok(());
            }
            if !se && matches!(b, b',' | b']' | b'}') {
                return Ok(());
            }
        }
        if se {
            if !self.skip_stmt_tail(ab)?
                && self.pos < self.src.len()
                && !(ab && self.src[self.pos] == b'}')
            {
                return Err(EditError::SyntaxError);
            }
        } else {
            self.skip_hws_bc()?;
            if !matches!(self.src.get(self.pos), Some(b',' | b']' | b'}')) {
                self.skip_inline_tail()?;
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn skip_lc(&mut self) -> bool {
        let lead = match (self.src.get(self.pos), self.src.get(self.pos + 1)) {
            (Some(b'#'), _) => 1,
            (Some(b'/'), Some(b'/')) => 2,
            _ => return false,
        };
        let s = self.pos;
        self.pos = match memchr::memchr(b'\n', &self.src[s + lead..]) {
            Some(rel) => {
                let nl = s + lead + rel;
                nl - usize::from(nl > s + lead && self.src[nl - 1] == b'\r')
            }
            None => self.src.len(),
        };
        true
    }

    #[inline(always)]
    fn skip_hws_bc(&mut self) -> Result<(), EditError> {
        let (src, mut p) = (self.src, self.pos);
        loop {
            let Some(&b) = src.get(p) else {
                self.pos = p;
                return Ok(());
            };
            if b == b' ' || b == b'\t' {
                p = skip_run(src, p + 1, b);
                if b == b' ' && !matches!(src.get(p), Some(b'\t' | b'/')) {
                    self.pos = p;
                    return Ok(());
                }
            } else if b == b'/' && src.get(p + 1) == Some(&b'*') {
                p = skip_bc(src, p).ok_or(EditError::SyntaxError)?;
            } else {
                self.pos = p;
                return Ok(());
            }
        }
    }

    #[inline(always)]
    fn skip_inline_tail(&mut self) -> Result<(), EditError> {
        if self.src.get(self.pos) == Some(&b'\n') {
            self.pos += 1;
            return Ok(());
        }
        self.skip_hws_bc()?;
        let _ = self.skip_lc();
        if let Some(n) = step_eol_at(self.src, self.pos) {
            self.pos = n;
        }
        Ok(())
    }

    #[inline(always)]
    fn skip_stmt_tail(&mut self, ab: bool) -> Result<bool, EditError> {
        if self.src.get(self.pos) == Some(&b'\n') {
            self.pos += 1;
            return Ok(true);
        }
        self.skip_hws_bc()?;
        let lc = self.skip_lc();
        let eol = step_eol_at(self.src, self.pos)
            .map(|n| self.pos = n)
            .is_some();
        Ok(
            self.pos >= self.src.len()
                || lc
                || eol
                || (ab && self.src.get(self.pos) == Some(&b'}')),
        )
    }

    #[inline(always)]
    fn skip_ws_nl(&mut self) -> Result<bool, EditError> {
        let (src, mut nl, mut p) = (self.src, false, self.pos);
        loop {
            let Some(&b) = src.get(p) else {
                self.pos = p;
                return Ok(nl);
            };
            match b {
                b' ' | b'\t' => {
                    p = skip_run(src, p + 1, b);
                    if b == b' '
                        && src
                            .get(p)
                            .is_none_or(|&nb| nb > b' ' && nb != b'#' && nb != b'/')
                    {
                        self.pos = p;
                        return Ok(nl);
                    }
                }
                b'\n' => (p, nl) = (p + 1, true),
                b'\r' if src.get(p + 1) == Some(&b'\n') => (p, nl) = (p + 2, true),
                b'#' | b'/' if b == b'#' || src.get(p + 1) == Some(&b'/') => {
                    self.pos = p;
                    let _ = self.skip_lc();
                    (p, nl) = (self.pos, true);
                }
                b'/' if src.get(p + 1) == Some(&b'*') => {
                    let e = skip_bc(src, p).ok_or(EditError::SyntaxError)?;
                    nl |= memchr::memchr(b'\n', &src[p..e]).is_some();
                    p = e;
                }
                _ => {
                    self.pos = p;
                    return Ok(nl);
                }
            }
        }
    }
}

#[inline]
fn label_eq(
    src: &[u8],
    (quoted, ls, le): (bool, usize, usize),
    want: &str,
) -> Result<bool, EditError> {
    if !quoted {
        return Ok(&src[ls..le] == want.as_bytes());
    }
    let body = &src[ls + 1..le - 1];
    if memchr::memchr3(b'\\', b'$', b'%', body).is_none() {
        return Ok(body == want.as_bytes());
    }
    Ok(decode_hcl_string(&src[ls..le])?.as_bytes() == want.as_bytes())
}
