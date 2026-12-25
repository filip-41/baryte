//! Style-inheriting YAML 1.2 CST value builder, raw fragment importer, decoration cloner, and
//! multiline scalar re-indenter.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::scalar::{
    QuotingPolicy, ScalarFmtCtx, YamlScalarStyle, format_yaml_f64, format_yaml_i64,
    format_yaml_string_ctx, parse_block_scalar_header,
};
use super::{
    YamlCstAdapter, is_block_container, is_flow_container, node_anchor_token, node_base_indent_col,
    node_tag_token, pack_yaml_meta, root_value_node, scalar_payload_token,
};
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, clone_trivia, collect_subtree_tokens, detect_newline_with_ancestors,
    ends_with_nl_byte, eol_len, has_nl, shift_interior_lines,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, IndentedBlock};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::trivia::is_multiline_interior;
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};

pub(super) const MAX_BUILD_DEPTH: usize = 256;

#[derive(Debug, Clone)]
pub(super) struct YamlBuildCtx {
    pub flow: bool,
    pub multiline_flow: bool,
    pub indent_col: usize,
    pub indent_step: usize,
    pub nl: &'static [u8],
    pub quoting: QuotingPolicy,
}

impl YamlBuildCtx {
    fn build(
        tree: &CstTree,
        nid: NodeId,
        flow: bool,
        indent_col: usize,
        adapter: YamlCstAdapter,
    ) -> Self {
        Self {
            flow,
            multiline_flow: flow && is_multiline_interior(tree, nid),
            indent_col,
            indent_step: YamlCstAdapter::detect_indent_step(tree, nid),
            nl: detect_newline_with_ancestors(tree, nid),
            quoting: adapter.quoting_policy(),
        }
    }

    pub(super) fn for_container(tree: &CstTree, c: NodeId, adapter: YamlCstAdapter) -> Self {
        let flow = is_flow_container(tree, c);
        let col = if flow {
            node_base_indent_col(tree, c)
        } else {
            IndentedBlock::detect_indent_info(tree, c).indent_col as usize
        };
        Self::build(tree, c, flow, col, adapter)
    }

    pub(super) fn for_value_slot(tree: &CstTree, parent: NodeId, adapter: YamlCstAdapter) -> Self {
        Self::build(
            tree,
            parent,
            tree.node_has_flag(parent, node_flags::FLOW),
            node_base_indent_col(tree, parent),
            adapter,
        )
    }

    pub(super) fn child_block(&self) -> Self {
        Self {
            flow: false,
            multiline_flow: false,
            indent_col: self.indent_col + self.indent_step,
            ..*self
        }
    }
}

pub(super) fn push_spaces_trivia(
    ed: &mut BatchEditor<'_>,
    cols: usize,
    flow: bool,
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EditError> {
    if cols > 0 {
        out.push(ed.make_synth_trivia(
            if flow {
                TriviaKind::Space
            } else {
                TriviaKind::Indent
            },
            &vec![b' '; cols],
        )?);
    }
    Ok(())
}

pub(super) fn clone_node_decorations(
    ed: &mut BatchEditor<'_>,
    decorations: &[TokenId],
    lead: &[TriviaPiece],
    last_trail: &[TriviaPiece],
) -> Result<(Vec<TriviaPiece>, Vec<ChildId>), EditError> {
    if decorations.is_empty() {
        return Ok((lead.to_vec(), Vec::new()));
    }
    let mut kids = Vec::with_capacity(decorations.len() + 1);
    for (i, &tid) in decorations.iter().enumerate() {
        let tok = *ed.tree().token(tid).ok_or(EditError::InvalidTarget)?;
        let bytes = ed.tree().token_bytes(tid).to_vec();
        let tr = if i + 1 == decorations.len() {
            last_trail.to_vec()
        } else {
            vec![ed.sp()?]
        };
        kids.push(ChildId::token(ed.alloc_synth_token(
            tok.token_kind(),
            tok.flags,
            &bytes,
            if i == 0 { lead } else { &[] },
            &tr,
        )?)?);
    }
    Ok((Vec::new(), kids))
}

pub(super) fn format_scalar_value(
    value: &ValueSpec,
    preferred: Option<YamlScalarStyle>,
    existing_bytes: Option<&[u8]>,
    ctx: ScalarFmtCtx<'_>,
) -> Result<(TokenKind, u8, Vec<u8>), EditError> {
    match value {
        ValueSpec::Null => Ok((TokenKind::NULL, 0, b"null".to_vec())),
        ValueSpec::Bool(b) => Ok((
            TokenKind::BOOL,
            0,
            (if *b { b"true".as_slice() } else { b"false" }).to_vec(),
        )),
        ValueSpec::Int(v) => Ok((TokenKind::NUMBER, 0, format_yaml_i64(*v, existing_bytes))),
        ValueSpec::Float(v) => Ok((TokenKind::NUMBER, 0, format_yaml_f64(*v))),
        ValueSpec::String(s) => Ok(format_yaml_string_ctx(s, preferred, false, ctx)),
        _ => Err(EditError::InvalidTarget),
    }
}

pub(super) fn raw_block_scalar_content_indent(raw: &[u8], default_step: usize) -> usize {
    let Ok(hdr) = parse_block_scalar_header(raw) else {
        return default_step;
    };
    if let Some(m) = hdr.explicit_indent {
        return m;
    }
    let (body, mut pos) = (&raw[hdr.body_start..], 0);
    while pos < body.len() {
        let rel = body[pos..]
            .iter()
            .position(|&b| matches!(b, b'\n' | b'\r'))
            .unwrap_or(body.len() - pos);
        let line = &body[pos..pos + rel];
        let sp = line.iter().take_while(|&&b| b == b' ').count();
        if sp < line.len() {
            return sp;
        }
        pos += rel;
        if pos < body.len() {
            pos += eol_len(body, pos);
        }
    }
    default_step
}

pub(super) fn is_block_scalar_node(tree: &CstTree, nid: NodeId) -> bool {
    tree.is_kind(nid, SyntaxKind::SCALAR)
        && scalar_payload_token(tree, nid)
            .is_some_and(|(_, t)| tree.token_has_flag(t, token_flags::BLOCK_SCALAR))
}

fn clone_block_outer_trivia(
    ed: &mut BatchEditor<'_>,
    parsed: &CstTree,
    nid: NodeId,
    nl: &[u8],
) -> Result<(Vec<TriviaPiece>, Vec<TriviaPiece>), EditError> {
    let lead = parsed
        .first_token(nid)
        .map(|t| clone_trivia(ed, parsed, parsed.leading_trivia(t)))
        .transpose()?
        .unwrap_or_default();
    let mut trail = parsed
        .last_token(nid)
        .map(|t| clone_trivia(ed, parsed, parsed.trailing_trivia(t)))
        .transpose()?
        .unwrap_or_default();
    if !parsed
        .last_token(nid)
        .is_some_and(|t| ends_with_nl_byte(parsed.token_bytes(t)))
        && !has_nl(&trail)
    {
        trail.push(ed.nl(nl)?);
    }
    Ok((lead, trail))
}

pub(super) struct YamlValueBuilder<'a, 't> {
    pub ed: &'a mut BatchEditor<'t>,
    pub adapter: YamlCstAdapter,
    pub ctx: YamlBuildCtx,
    pub depth: usize,
}

enum SeqOrMap<'v> {
    Seq(&'v [ValueSpec]),
    Map(&'v [(alloc::string::String, ValueSpec)]),
}

impl<'v> SeqOrMap<'v> {
    fn len(&self) -> usize {
        match self {
            Self::Seq(s) => s.len(),
            Self::Map(m) => m.len(),
        }
    }

    fn is_seq(&self) -> bool {
        matches!(self, Self::Seq(_))
    }

    fn spec_at(&self, i: usize) -> (Option<&'v str>, &'v ValueSpec) {
        match self {
            Self::Seq(s) => (None, &s[i]),
            Self::Map(m) => (Some(m[i].0.as_str()), &m[i].1),
        }
    }
}

enum BuildFrame<'v> {
    Flow {
        items: SeqOrMap<'v>,
        next_idx: usize,
        children: Vec<ChildId>,
        trail: Vec<TriviaPiece>,
        item_ctx: YamlBuildCtx,
        item_depth: usize,
        cur_entry: Option<(NodeId, ChildId)>,
    },
    Block {
        items: SeqOrMap<'v>,
        next_idx: usize,
        children: Vec<ChildId>,
        ctx: YamlBuildCtx,
        depth: usize,
        cur_lead: Vec<TriviaPiece>,
        cur_kn: Option<NodeId>,
        cur_sep_tr: Vec<TriviaPiece>,
    },
}

struct BlockSep {
    sep_tr: Vec<TriviaPiece>,
    val_trail: Vec<TriviaPiece>,
    val_ctx: YamlBuildCtx,
    val_depth: usize,
    parsed_raw: Option<CstTree>,
}

struct PendingVal<'v> {
    spec: &'v ValueSpec,
    ctx: YamlBuildCtx,
    depth: usize,
    decorations: Vec<TokenId>,
    lead: Vec<TriviaPiece>,
    trail: Vec<TriviaPiece>,
}

impl<'v> PendingVal<'v> {
    fn plain(
        spec: &'v ValueSpec,
        ctx: YamlBuildCtx,
        depth: usize,
        trail: Vec<TriviaPiece>,
    ) -> Self {
        Self {
            spec,
            ctx,
            depth,
            decorations: Vec::new(),
            lead: Vec::new(),
            trail,
        }
    }
}

impl YamlValueBuilder<'_, '_> {
    pub(super) fn build_value(
        &mut self,
        value: &ValueSpec,
        decorations: Vec<TokenId>,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        self.run_value_loop(PendingVal {
            spec: value,
            ctx: self.ctx.clone(),
            depth: self.depth,
            decorations,
            lead,
            trail,
        })
    }

    fn flow_ctx(ctx: &YamlBuildCtx) -> YamlBuildCtx {
        YamlBuildCtx {
            flow: true,
            multiline_flow: false,
            ..ctx.clone()
        }
    }

    fn flow_entry_prefix(
        &mut self,
        ctx: &YamlBuildCtx,
        key: Option<&str>,
    ) -> Result<Option<(NodeId, ChildId)>, EditError> {
        let Some(k) = key else { return Ok(None) };
        let kn = self.build_key_node_ctx(ctx, k, true, &[])?;
        let sp = self.ed.sp()?;
        Ok(Some((kn, self.ed.synth_punct(b":", &[], &[sp])?)))
    }

    fn finish_block_child(
        &mut self,
        kn: Option<NodeId>,
        lead: &[TriviaPiece],
        sep_tr: &[TriviaPiece],
        val: NodeId,
    ) -> Result<ChildId, EditError> {
        let nid = if let Some(kn) = kn {
            let colon = self.ed.synth_punct(b":", &[], sep_tr)?;
            self.ed.alloc_synth_node(
                SyntaxKind::ENTRY,
                0,
                0,
                &[ChildId::node(kn)?, colon, ChildId::node(val)?],
            )?
        } else {
            let dash = self.ed.synth_punct(b"-", lead, sep_tr)?;
            self.ed
                .alloc_synth_node(SyntaxKind::ITEM, 0, 0, &[dash, ChildId::node(val)?])?
        };
        Ok(ChildId::node(nid)?)
    }

    fn run_value_loop(&mut self, initial: PendingVal<'_>) -> Result<NodeId, EditError> {
        let mut frames: Vec<BuildFrame<'_>> = Vec::new();
        let mut next_pending: Option<PendingVal<'_>> = Some(initial);
        while let Some(cur) = next_pending.take() {
            if cur.depth >= MAX_BUILD_DEPTH {
                return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
            }
            let built: Option<NodeId> = match cur.spec {
                ValueSpec::Raw(raw) => {
                    let parsed = self.adapter.validate_raw_value(raw)?;
                    Some(self.build_parsed_raw_ctx(
                        &cur.ctx,
                        &parsed,
                        cur.decorations,
                        cur.lead,
                        cur.trail,
                    )?)
                }
                ValueSpec::Array(elems) => {
                    self.start_container(SeqOrMap::Seq(elems), cur, &mut frames, &mut next_pending)?
                }
                ValueSpec::Object(members) => self.start_container(
                    SeqOrMap::Map(members),
                    cur,
                    &mut frames,
                    &mut next_pending,
                )?,
                _ => {
                    let (k, f, b) = format_scalar_value(
                        cur.spec,
                        None,
                        None,
                        ScalarFmtCtx {
                            flow: cur.ctx.flow,
                            policy: cur.ctx.quoting,
                            block_indent: cur.ctx.indent_col + cur.ctx.indent_step,
                            indent_step: cur.ctx.indent_step,
                            nl: cur.ctx.nl,
                        },
                    )?;
                    let (tok_lead, mut kids) =
                        self.attach_decorations_ctx(&cur.ctx, &cur.decorations, &cur.lead, false)?;
                    kids.push(ChildId::token(
                        self.ed.alloc_synth_token(k, f, &b, &tok_lead, &cur.trail)?,
                    )?);
                    Some(self.ed.alloc_synth_node(
                        SyntaxKind::SCALAR,
                        if cur.ctx.flow { node_flags::FLOW } else { 0 },
                        0,
                        &kids,
                    )?)
                }
            };
            let Some(mut node_id) = built else {
                continue;
            };
            loop {
                let Some(mut frame) = frames.pop() else {
                    return Ok(node_id);
                };
                match &mut frame {
                    BuildFrame::Flow {
                        items,
                        next_idx,
                        children,
                        trail,
                        item_ctx,
                        item_depth,
                        cur_entry,
                    } => {
                        let child_nid = if let Some((kn, colon)) = *cur_entry {
                            self.ed.alloc_synth_node(
                                SyntaxKind::ENTRY,
                                node_flags::FLOW,
                                0,
                                &[ChildId::node(kn)?, colon, ChildId::node(node_id)?],
                            )?
                        } else {
                            self.ed.alloc_synth_node(
                                SyntaxKind::ITEM,
                                node_flags::FLOW,
                                0,
                                &[ChildId::node(node_id)?],
                            )?
                        };
                        let i = *next_idx;
                        if i + 1 < items.len() {
                            let sp = self.ed.sp()?;
                            let cm = self.ed.synth_punct(b",", &[], &[sp])?;
                            self.ed.push_child(child_nid, cm);
                        }
                        children.push(ChildId::node(child_nid)?);
                        *next_idx = i + 1;
                        if *next_idx < items.len() {
                            let (key, spec) = items.spec_at(*next_idx);
                            *cur_entry = self.flow_entry_prefix(item_ctx, key)?;
                            next_pending = Some(PendingVal::plain(
                                spec,
                                item_ctx.clone(),
                                *item_depth,
                                Vec::new(),
                            ));
                            frames.push(frame);
                            break;
                        }
                        let (close, kind) = if items.is_seq() {
                            (b"]".as_slice(), SyntaxKind::SEQUENCE)
                        } else {
                            (b"}".as_slice(), SyntaxKind::MAPPING)
                        };
                        children.push(self.ed.synth_punct(close, &[], trail)?);
                        node_id = self
                            .ed
                            .alloc_synth_node(kind, node_flags::FLOW, 0, children)?;
                    }
                    BuildFrame::Block {
                        next_idx,
                        children,
                        cur_lead,
                        cur_kn,
                        cur_sep_tr,
                        ..
                    } => {
                        let ch = self.finish_block_child(*cur_kn, cur_lead, cur_sep_tr, node_id)?;
                        children.push(ch);
                        *next_idx += 1;
                        match self.advance_block(&mut frame)? {
                            Ok(next) => {
                                frames.push(frame);
                                next_pending = Some(next);
                                break;
                            }
                            Err(done_nid) => node_id = done_nid,
                        }
                    }
                }
            }
        }
        unreachable!("value loop exits via returning root node")
    }

    fn start_container<'v>(
        &mut self,
        items: SeqOrMap<'v>,
        cur: PendingVal<'v>,
        frames: &mut Vec<BuildFrame<'v>>,
        next_pending: &mut Option<PendingVal<'v>>,
    ) -> Result<Option<NodeId>, EditError> {
        if cur.ctx.flow || items.len() == 0 {
            let (open_lead, mut children) =
                self.attach_decorations_ctx(&cur.ctx, &cur.decorations, &cur.lead, false)?;
            let (open, close, kind) = if items.is_seq() {
                (b"[".as_slice(), b"]".as_slice(), SyntaxKind::SEQUENCE)
            } else {
                (b"{".as_slice(), b"}".as_slice(), SyntaxKind::MAPPING)
            };
            children.push(self.ed.synth_punct(open, &open_lead, &[])?);
            if items.len() == 0 {
                children.push(self.ed.synth_punct(close, &[], &cur.trail)?);
                return Ok(Some(self.ed.alloc_synth_node(
                    kind,
                    node_flags::FLOW,
                    0,
                    &children,
                )?));
            }
            let (item_ctx, item_depth) = (Self::flow_ctx(&cur.ctx), cur.depth + 1);
            let (key, spec) = items.spec_at(0);
            let cur_entry = self.flow_entry_prefix(&cur.ctx, key)?;
            frames.push(BuildFrame::Flow {
                items,
                next_idx: 0,
                children,
                trail: cur.trail,
                item_ctx: item_ctx.clone(),
                item_depth,
                cur_entry,
            });
            *next_pending = Some(PendingVal::plain(spec, item_ctx, item_depth, Vec::new()));
            return Ok(None);
        }
        let (_, children) =
            self.attach_decorations_ctx(&cur.ctx, &cur.decorations, &cur.lead, true)?;
        let mut frame = BuildFrame::Block {
            items,
            next_idx: 0,
            children,
            ctx: cur.ctx,
            depth: cur.depth,
            cur_lead: Vec::new(),
            cur_kn: None,
            cur_sep_tr: Vec::new(),
        };
        match self.advance_block(&mut frame)? {
            Ok(next) => {
                frames.push(frame);
                *next_pending = Some(next);
                Ok(None)
            }
            Err(done_nid) => Ok(Some(done_nid)),
        }
    }

    fn prep_block_sep(
        &mut self,
        ctx: &YamlBuildCtx,
        depth: usize,
        value: &ValueSpec,
        mut inline_trail: Vec<TriviaPiece>,
    ) -> Result<BlockSep, EditError> {
        let parsed_raw = match value {
            ValueSpec::Raw(raw) => Some(self.adapter.validate_raw_value(raw)?),
            _ => None,
        };
        let nonempty_block = match value {
            ValueSpec::Array(a) => !a.is_empty(),
            ValueSpec::Object(o) => !o.is_empty(),
            ValueSpec::Raw(_) => parsed_raw
                .as_ref()
                .is_some_and(|p| root_value_node(p).is_some_and(|rv| is_block_container(p, rv))),
            _ => false,
        };
        if !has_nl(&inline_trail) {
            inline_trail.push(self.ed.nl(ctx.nl)?);
        }
        let (sep_tr, val_trail, val_ctx, val_depth) = if nonempty_block {
            (inline_trail, Vec::new(), ctx.child_block(), depth + 1)
        } else {
            (vec![self.ed.sp()?], inline_trail, ctx.clone(), depth)
        };
        Ok(BlockSep {
            sep_tr,
            val_trail,
            val_ctx,
            val_depth,
            parsed_raw,
        })
    }

    fn advance_block<'v>(
        &mut self,
        frame: &mut BuildFrame<'v>,
    ) -> Result<Result<PendingVal<'v>, NodeId>, EditError> {
        let BuildFrame::Block {
            items,
            next_idx,
            children,
            ctx,
            depth,
            cur_lead,
            cur_kn,
            cur_sep_tr,
        } = frame
        else {
            unreachable!()
        };
        while *next_idx < items.len() {
            let mut lead = Vec::new();
            push_spaces_trivia(self.ed, ctx.indent_col, false, &mut lead)?;
            let (key, spec) = items.spec_at(*next_idx);
            let kn = key
                .map(|k| self.build_key_node_ctx(ctx, k, false, &lead))
                .transpose()?;
            let sep = self.prep_block_sep(ctx, *depth, spec, Vec::new())?;
            if let Some(parsed) = sep.parsed_raw {
                let vn = self.build_parsed_raw_ctx(
                    &sep.val_ctx,
                    &parsed,
                    Vec::new(),
                    Vec::new(),
                    sep.val_trail,
                )?;
                children.push(self.finish_block_child(kn, &lead, &sep.sep_tr, vn)?);
                *next_idx += 1;
            } else {
                *cur_lead = lead;
                *cur_kn = kn;
                *cur_sep_tr = sep.sep_tr;
                return Ok(Ok(PendingVal::plain(
                    spec,
                    sep.val_ctx,
                    sep.val_depth,
                    sep.val_trail,
                )));
            }
        }
        let (kind, step) = if items.is_seq() {
            (
                SyntaxKind::SEQUENCE,
                ctx.indent_step.min(u16::MAX as usize) as u16,
            )
        } else {
            (SyntaxKind::MAPPING, 0)
        };
        let meta = pack_yaml_meta(ctx.indent_col.min(u16::MAX as usize) as u16, step);
        Ok(Err(self.ed.alloc_synth_node(kind, 0, meta, children)?))
    }

    pub(super) fn build_parsed_raw(
        &mut self,
        parsed: &CstTree,
        decorations: Vec<TokenId>,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let ctx = self.ctx.clone();
        self.build_parsed_raw_ctx(&ctx, parsed, decorations, lead, trail)
    }

    fn build_parsed_raw_ctx(
        &mut self,
        ctx: &YamlBuildCtx,
        parsed: &CstTree,
        decorations: Vec<TokenId>,
        lead: Vec<TriviaPiece>,
        mut trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let src_val = root_value_node(parsed).ok_or(EditError::SyntaxError)?;
        let (src_is_block, src_is_bs) = (
            is_block_container(parsed, src_val),
            is_block_scalar_node(parsed, src_val),
        );
        if ctx.flow && (src_is_block || src_is_bs) {
            return Err(EditError::LayoutConflict);
        }
        let keep_decs = node_anchor_token(parsed, src_val).is_none()
            && node_tag_token(parsed, src_val).is_none();
        let (val_lead, mut prefix) = if keep_decs {
            self.attach_decorations_ctx(ctx, &decorations, &lead, src_is_block)?
        } else {
            (lead, Vec::new())
        };

        let cloned = if src_is_block {
            let src_col = IndentedBlock::detect_indent_info(parsed, src_val).indent_col as isize;
            let (ol, ot) = clone_block_outer_trivia(self.ed, parsed, src_val, ctx.nl)?;
            let c = clone_subtree(self.ed, Some(parsed), src_val, None, &ol, &ot)?;
            shift_yaml_subtree_indent(
                self.ed,
                c,
                ctx.indent_col as isize - src_col,
                ctx.indent_col + 1,
                true,
            )?;
            c
        } else if src_is_bs {
            if parsed
                .last_token(src_val)
                .is_some_and(|t| ends_with_nl_byte(parsed.token_bytes(t)))
                && trail
                    .last()
                    .is_some_and(|p| p.kind() == TriviaKind::Newline)
            {
                trail.pop();
            }
            let raw_ci = scalar_payload_token(parsed, src_val).map_or(ctx.indent_step, |(_, t)| {
                raw_block_scalar_content_indent(parsed.token_bytes(t), ctx.indent_step)
            });
            let delta = (ctx.indent_col as isize)
                .max((ctx.indent_col + ctx.indent_step) as isize - raw_ci as isize);
            let c = clone_subtree(self.ed, Some(parsed), src_val, None, &val_lead, &trail)?;
            if delta != 0 {
                IndentedBlock::shift_indent_delta(self.ed, c, delta, ctx.indent_col + 1, false)?;
            }
            c
        } else {
            let c = clone_subtree(self.ed, Some(parsed), src_val, None, &val_lead, &trail)?;
            if !ctx.flow && ctx.indent_col > 0 {
                shift_yaml_subtree_indent(
                    self.ed,
                    c,
                    ctx.indent_col as isize,
                    ctx.indent_col + 1,
                    false,
                )?;
            }
            c
        };
        if !prefix.is_empty() {
            let old_len = self.ed.tree().children_of(cloned).len();
            prefix.extend_from_slice(self.ed.tree().children_of(cloned));
            self.ed.splice_children(cloned, 0..old_len, prefix);
        }
        Ok(cloned)
    }

    fn attach_decorations_ctx(
        &mut self,
        ctx: &YamlBuildCtx,
        decorations: &[TokenId],
        lead: &[TriviaPiece],
        end_with_nl: bool,
    ) -> Result<(Vec<TriviaPiece>, Vec<ChildId>), EditError> {
        if decorations.is_empty() {
            return Ok((lead.to_vec(), Vec::new()));
        }
        let sep = if end_with_nl {
            self.ed.nl(ctx.nl)?
        } else {
            self.ed.sp()?
        };
        clone_node_decorations(self.ed, decorations, lead, &[sep])
    }

    fn build_block_sep_and_val(
        &mut self,
        value: &ValueSpec,
        inline_trail: Vec<TriviaPiece>,
    ) -> Result<(Vec<TriviaPiece>, NodeId), EditError> {
        let ctx = self.ctx.clone();
        let sep = self.prep_block_sep(&ctx, self.depth, value, inline_trail)?;
        let val_node = match sep.parsed_raw {
            Some(parsed) => self.build_parsed_raw_ctx(
                &sep.val_ctx,
                &parsed,
                Vec::new(),
                Vec::new(),
                sep.val_trail,
            )?,
            None => self.run_value_loop(PendingVal::plain(
                value,
                sep.val_ctx,
                sep.val_depth,
                sep.val_trail,
            ))?,
        };
        Ok((sep.sep_tr, val_node))
    }

    fn build_key_node_ctx(
        &mut self,
        ctx: &YamlBuildCtx,
        key: &str,
        flow: bool,
        lead: &[TriviaPiece],
    ) -> Result<NodeId, EditError> {
        let (kk, kf, kb) = format_yaml_string_ctx(
            key,
            None,
            true,
            ScalarFmtCtx {
                flow,
                policy: ctx.quoting,
                block_indent: ctx.indent_col,
                indent_step: ctx.indent_step,
                nl: ctx.nl,
            },
        );
        let kt = self.ed.alloc_synth_token(kk, kf, &kb, lead, &[])?;
        Ok(self.ed.alloc_synth_node(
            SyntaxKind::SCALAR,
            if flow { node_flags::FLOW } else { 0 },
            0,
            &[ChildId::token(kt)?],
        )?)
    }

    pub(super) fn build_block_entry(
        &mut self,
        key: &str,
        value: &ValueSpec,
        lead: Vec<TriviaPiece>,
        inline_trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let ctx = self.ctx.clone();
        let kn = self.build_key_node_ctx(&ctx, key, false, &lead)?;
        let (col_tr, vn) = self.build_block_sep_and_val(value, inline_trail)?;
        let colon = self.ed.synth_punct(b":", &[], &col_tr)?;
        Ok(self.ed.alloc_synth_node(
            SyntaxKind::ENTRY,
            0,
            0,
            &[ChildId::node(kn)?, colon, ChildId::node(vn)?],
        )?)
    }

    pub(super) fn build_block_item(
        &mut self,
        value: &ValueSpec,
        lead: Vec<TriviaPiece>,
        inline_trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let (dash_tr, vn) = self.build_block_sep_and_val(value, inline_trail)?;
        let dash = self.ed.synth_punct(b"-", &lead, &dash_tr)?;
        Ok(self
            .ed
            .alloc_synth_node(SyntaxKind::ITEM, 0, 0, &[dash, ChildId::node(vn)?])?)
    }

    pub(super) fn build_flow_entry(
        &mut self,
        key: &str,
        value: &ValueSpec,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let ctx = self.ctx.clone();
        let kn = self.build_key_node_ctx(&ctx, key, true, &lead)?;
        let sp = self.ed.sp()?;
        let colon = self.ed.synth_punct(b":", &[], &[sp])?;
        let vn = self.run_value_loop(PendingVal {
            spec: value,
            ctx: Self::flow_ctx(&ctx),
            depth: self.depth + 1,
            decorations: Vec::new(),
            lead: Vec::new(),
            trail,
        })?;
        Ok(self.ed.alloc_synth_node(
            SyntaxKind::ENTRY,
            node_flags::FLOW,
            0,
            &[ChildId::node(kn)?, colon, ChildId::node(vn)?],
        )?)
    }
}

pub(super) fn import_raw_yaml_entry(
    ed: &mut BatchEditor<'_>,
    adapter: YamlCstAdapter,
    ctx: &YamlBuildCtx,
    is_mapping: bool,
    raw: &str,
) -> Result<NodeId, EditError> {
    let wrapped = if ctx.flow {
        if is_mapping {
            format!("{{{raw}\n}}")
        } else {
            format!("[{raw}\n]")
        }
    } else if is_mapping || raw.trim_start().starts_with('-') {
        format!("{raw}\n")
    } else {
        format!("- {raw}\n")
    };
    let parsed = adapter.validate_raw_value(&wrapped)?;
    let root = root_value_node(&parsed).ok_or(EditError::SyntaxError)?;
    let expected = if is_mapping {
        SyntaxKind::MAPPING
    } else {
        SyntaxKind::SEQUENCE
    };
    if (!ctx.flow && !parsed.is_kind(root, expected))
        || DelimitedFlow::item_indices(&parsed, root).len() != 1
    {
        return Err(EditError::SyntaxError);
    }
    let idx = DelimitedFlow::first_item_index(&parsed, root).ok_or(EditError::SyntaxError)?;
    let en = parsed.children_of(root)[idx]
        .as_node()
        .ok_or(EditError::SyntaxError)?;
    if ctx.flow {
        let (mut lead, mut trail) = (Vec::new(), Vec::new());
        if ctx.multiline_flow {
            push_spaces_trivia(ed, ctx.indent_col + ctx.indent_step, true, &mut lead)?;
            trail.push(ed.nl(ctx.nl)?);
        }
        return clone_subtree(
            ed,
            Some(&parsed),
            en,
            DelimitedFlow::item_comma_token(&parsed, en),
            &lead,
            &trail,
        );
    }
    let src_col = IndentedBlock::detect_indent_info(&parsed, root).indent_col as isize;
    let (lead, trail) = clone_block_outer_trivia(ed, &parsed, en, ctx.nl)?;
    let cloned = clone_subtree(ed, Some(&parsed), en, None, &lead, &trail)?;
    shift_yaml_subtree_indent(
        ed,
        cloned,
        ctx.indent_col as isize - src_col,
        ctx.indent_col + 1,
        true,
    )?;
    Ok(cloned)
}

pub(super) fn shift_yaml_subtree_indent(
    ed: &mut BatchEditor<'_>,
    subtree: NodeId,
    delta: isize,
    min_flow: usize,
    starts_at_line_start: bool,
) -> Result<(), EditError> {
    if delta != 0 {
        IndentedBlock::shift_indent_delta(ed, subtree, delta, min_flow, starts_at_line_start)?;
        shift_multiline_scalars(ed, subtree, delta, min_flow)?;
    }
    Ok(())
}

pub(super) fn shift_multiline_scalars(
    ed: &mut BatchEditor<'_>,
    subtree: NodeId,
    delta: isize,
    min_col: usize,
) -> Result<(), EditError> {
    if delta == 0 && min_col == 0 {
        return Ok(());
    }
    let mut updates = Vec::new();
    for (owner, tid) in collect_subtree_tokens(ed.tree(), subtree) {
        if !ed.tree().token_has_flag(tid, token_flags::BLOCK_SCALAR) {
            let raw = ed.tree().token_bytes(tid);
            if (raw.contains(&b'\n') || raw.contains(&b'\r'))
                && let Some(shifted) = shift_interior_lines(raw, delta, Some(min_col))?
            {
                updates.push((owner, tid, shifted));
            }
        }
    }
    for (owner, tid, bytes) in updates {
        ed.replace_token_bytes_in(owner, tid, bytes);
    }
    Ok(())
}
