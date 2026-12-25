//! Style-inheriting YAML 1.2 CST value builder, raw fragment importer, decoration cloner, and
//! multiline scalar re-indenter.

#![forbid(unsafe_code)]

use alloc::{format, string::String, vec, vec::Vec};

use super::scalar::{
    QuotingPolicy, ScalarFmtCtx, YamlScalarStyle as YSS, for_each_block_line, format_yaml_f64,
    format_yaml_string_ctx, parse_block_scalar_header,
};
use super::{
    YamlCstAdapter, block_indent_col, count_leading_spaces, flow_item_trivia, has_nl_byte,
    is_block_container, is_flow_container, is_hws, is_nl, is_node_missing_nl, node_anchor_token,
    node_base_indent_col, node_tag_token, pack_container_meta, root_value_node,
    scalar_payload_token, spaces_trivia, synth_mapping_entry,
};
use crate::model::cst::driver::{InsertSpec as IS, ValueSpec as VS};
use crate::model::cst::editor::BatchEditor as Ed;
use crate::model::cst::helpers::{
    clone_subtree, clone_trivia, collect_subtree_tokens, detect_newline_with_ancestors,
    ends_with_nl_byte, format_int_with_radix, has_comment, has_nl, shift_interior_lines,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE, IndentedBlock as IB};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece as Tp, node_flags as NF,
    token_flags as TF,
};
use crate::model::cst::trivia::is_multiline_interior;
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};

pub(super) const MAX_BUILD_DEPTH: usize = 256;

#[derive(Debug, Clone, Copy)]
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
        a: YamlCstAdapter,
    ) -> Self {
        Self {
            flow,
            multiline_flow: flow && is_multiline_interior(tree, nid),
            indent_col,
            indent_step: YamlCstAdapter::detect_indent_step(tree, nid),
            nl: detect_newline_with_ancestors(tree, nid),
            quoting: a.quoting_policy(),
        }
    }

    pub(super) fn for_container(tree: &CstTree, c: NodeId, a: YamlCstAdapter) -> Self {
        let flow = is_flow_container(tree, c);
        let col = if flow {
            node_base_indent_col(tree, c)
        } else {
            block_indent_col(tree, c)
        };
        Self::build(tree, c, flow, col, a)
    }

    pub(super) fn for_value_slot(tree: &CstTree, p: NodeId, a: YamlCstAdapter) -> Self {
        Self::build(
            tree,
            p,
            tree.node_has_flag(p, NF::FLOW),
            node_base_indent_col(tree, p),
            a,
        )
    }

    pub(super) fn child_block(self) -> Self {
        Self {
            flow: false,
            multiline_flow: false,
            indent_col: self.indent_col + self.indent_step,
            ..self
        }
    }

    fn as_flow(self) -> Self {
        Self {
            flow: true,
            multiline_flow: false,
            ..self
        }
    }

    fn scalar_ctx(self, flow: bool, block_indent: usize) -> ScalarFmtCtx<'static> {
        ScalarFmtCtx {
            flow,
            policy: self.quoting,
            block_indent,
            indent_step: self.indent_step,
            nl: self.nl,
        }
    }
}

pub(super) fn clone_node_decorations(
    ed: &mut Ed<'_>,
    decs: &[TokenId],
    lead: &[Tp],
    last_trail: &[Tp],
) -> Result<(Vec<Tp>, Vec<ChildId>), EE> {
    if decs.is_empty() {
        return Ok((lead.to_vec(), Vec::new()));
    }
    let mut kids = Vec::with_capacity(decs.len() + 1);
    for (i, &tid) in decs.iter().enumerate() {
        let tok = *ed.tree().token(tid).ok_or(EE::InvalidTarget)?;
        let bytes = ed.tree().token_bytes(tid).to_vec();
        let tr = if i + 1 == decs.len() {
            last_trail.to_vec()
        } else {
            vec![ed.sp()?]
        };
        kids.push(ed.synth_tok(
            tok.token_kind(),
            tok.flags,
            &bytes,
            if i == 0 { lead } else { &[] },
            &tr,
        )?);
    }
    Ok((Vec::new(), kids))
}

pub(super) fn format_scalar_value(
    value: &VS,
    preferred: Option<YSS>,
    existing_bytes: Option<&[u8]>,
    ctx: ScalarFmtCtx<'_>,
) -> Result<(TK, u8, Vec<u8>), EE> {
    match value {
        VS::Null => Ok((TK::NULL, 0, b"null".to_vec())),
        VS::Bool(b) => Ok((
            TK::BOOL,
            0,
            if *b { b"true".as_slice() } else { b"false" }.to_vec(),
        )),
        VS::Int(v) => Ok((
            TK::NUMBER,
            0,
            format_int_with_radix(*v, existing_bytes, false, true),
        )),
        VS::Float(v) => Ok((TK::NUMBER, 0, format_yaml_f64(*v))),
        VS::String(s) => Ok(format_yaml_string_ctx(s, preferred, false, ctx)),
        _ => Err(EE::InvalidTarget),
    }
}

fn raw_block_scalar_content_indent(raw: &[u8], default_step: usize) -> usize {
    let Ok(hdr) = parse_block_scalar_header(raw) else {
        return default_step;
    };
    if let Some(m) = hdr.explicit_indent {
        return m;
    }
    let mut found = default_step;
    for_each_block_line(&raw[hdr.body_start..], |line| {
        let sp = count_leading_spaces(line);
        if sp < line.len() {
            found = sp;
            return false;
        }
        true
    });
    found
}

pub(super) fn is_block_scalar_node(tree: &CstTree, nid: NodeId) -> bool {
    tree.is_kind(nid, SK::SCALAR)
        && scalar_payload_token(tree, nid)
            .is_some_and(|(_, t)| tree.token_has_flag(t, TF::BLOCK_SCALAR))
}

pub(super) fn clone_and_patch_block_scalar(
    ed: &mut Ed<'_>,
    src_tree: Option<&CstTree>,
    src_val: NodeId,
    skip_tok: Option<TokenId>,
    lead: &[Tp],
    trail: &mut Vec<Tp>,
) -> Result<NodeId, EE> {
    let patched =
        hoist_or_trim_block_scalar_trail(ed.tree(), src_tree.unwrap_or(ed.tree()), src_val, trail);
    let c = clone_subtree(ed, src_tree, src_val, skip_tok, lead, trail)?;
    if let Some(bytes) = patched
        && let Some((_, bs_tid)) = scalar_payload_token(ed.tree(), c)
    {
        ed.replace_token_bytes_in(c, bs_tid, bytes);
    }
    Ok(c)
}

fn clone_block_from(
    ed: &mut Ed<'_>,
    parsed: &CstTree,
    nid: NodeId,
    src_col: isize,
    dst_col: usize,
    nl: &[u8],
) -> Result<NodeId, EE> {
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
    if is_node_missing_nl(parsed, nid, &trail) {
        trail.push(ed.nl(nl)?);
    }
    let c = clone_subtree(ed, Some(parsed), nid, None, &lead, &trail)?;
    shift_yaml_subtree_indent(ed, c, dst_col as isize - src_col, dst_col + 1, true)?;
    Ok(c)
}

type Specs<'v> = Result<&'v [VS], &'v [(String, VS)]>;
type PendingVal<'v> = (&'v VS, YamlBuildCtx, usize, Vec<Tp>);

pub(super) struct YamlValueBuilder<'a, 't> {
    pub ed: &'a mut Ed<'t>,
    pub adapter: YamlCstAdapter,
}

enum FrameMode {
    Flow {
        trail: Vec<Tp>,
        cur_key: Option<NodeId>,
    },
    Block {
        lead: Vec<Tp>,
        kn: Option<NodeId>,
        sep_tr: Vec<Tp>,
    },
}

struct BuildFrame<'v> {
    specs: Specs<'v>,
    idx: usize,
    children: Vec<ChildId>,
    ctx: YamlBuildCtx,
    depth: usize,
    mode: FrameMode,
}

fn specs_len(s: Specs<'_>) -> usize {
    match s {
        Ok(a) => a.len(),
        Err(m) => m.len(),
    }
}

fn specs_at<'v>(s: Specs<'v>, i: usize) -> (Option<&'v str>, &'v VS) {
    match s {
        Ok(a) => (None, &a[i]),
        Err(m) => (Some(m[i].0.as_str()), &m[i].1),
    }
}

fn make_block_entry_or_item(
    ed: &mut Ed<'_>,
    kn: Option<NodeId>,
    lead: &[Tp],
    sep_tr: &[Tp],
    vn: NodeId,
) -> Result<ChildId, EE> {
    if let Some(k) = kn {
        Ok(ChildId::node(synth_mapping_entry(
            ed,
            SK::ENTRY,
            0,
            k,
            &[],
            sep_tr,
            vn,
        )?)?)
    } else {
        let dash = ed.synth_punct(b"-", lead, sep_tr)?;
        Ok(ed.synth_node(SK::ITEM, 0, 0, &[dash, ChildId::node(vn)?])?)
    }
}

impl YamlValueBuilder<'_, '_> {
    pub(super) fn build_value(
        &mut self,
        init_ctx: YamlBuildCtx,
        init_depth: usize,
        init_value: &VS,
        init_decs: Vec<TokenId>,
        init_lead: Vec<Tp>,
        init_trail: Vec<Tp>,
    ) -> Result<NodeId, EE> {
        let mut frames: Vec<BuildFrame<'_>> = Vec::new();
        let (mut root_decs, mut root_lead) = (init_decs, init_lead);
        let mut cur: Option<PendingVal<'_>> = Some((init_value, init_ctx, init_depth, init_trail));
        while let Some((spec, ctx, depth, trail)) = cur.take() {
            let (decs, lead) = (
                core::mem::take(&mut root_decs),
                core::mem::take(&mut root_lead),
            );
            if depth >= MAX_BUILD_DEPTH {
                return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
            }
            let built: Option<NodeId> = match spec {
                VS::Raw(raw) => {
                    let parsed = self.adapter.validate_raw_value(raw)?;
                    Some(self.build_parsed_raw(ctx, &parsed, decs, lead, trail)?)
                }
                VS::Array(_) | VS::Object(_) => {
                    let specs = match spec {
                        VS::Array(a) => Ok(a.as_slice()),
                        VS::Object(m) => Err(m.as_slice()),
                        _ => unreachable!(),
                    };
                    let is_flow = ctx.flow || specs_len(specs) == 0;
                    let (open_lead, mut children) =
                        self.attach_decorations(ctx, &decs, &lead, !is_flow)?;
                    let mode = if is_flow {
                        children.push(self.ed.synth_punct(
                            if specs.is_ok() { b"[" } else { b"{" },
                            &open_lead,
                            &[],
                        )?);
                        FrameMode::Flow {
                            trail,
                            cur_key: None,
                        }
                    } else {
                        FrameMode::Block {
                            lead: Vec::new(),
                            kn: None,
                            sep_tr: Vec::new(),
                        }
                    };
                    let mut frame = BuildFrame {
                        specs,
                        idx: 0,
                        children,
                        ctx: if is_flow { ctx.as_flow() } else { ctx },
                        depth: depth + usize::from(is_flow),
                        mode,
                    };
                    match self.step_frame(&mut frame)? {
                        Ok(next) => {
                            frames.push(frame);
                            cur = Some(next);
                            None
                        }
                        Err(done) => Some(done),
                    }
                }
                _ => {
                    let sctx = ctx.scalar_ctx(ctx.flow, ctx.indent_col + ctx.indent_step);
                    let (k, f, b) = format_scalar_value(spec, None, None, sctx)?;
                    let (tok_lead, mut kids) = self.attach_decorations(ctx, &decs, &lead, false)?;
                    kids.push(self.ed.synth_tok(k, f, &b, &tok_lead, &trail)?);
                    Some(self.ed.alloc_synth_node(
                        SK::SCALAR,
                        if ctx.flow { NF::FLOW } else { 0 },
                        0,
                        &kids,
                    )?)
                }
            };
            let Some(mut nid) = built else { continue };
            loop {
                let Some(mut frame) = frames.pop() else {
                    return Ok(nid);
                };
                let child = match &frame.mode {
                    FrameMode::Flow { cur_key, .. } => {
                        let mut ekids = match *cur_key {
                            Some(kn) => {
                                let sp = self.ed.sp()?;
                                vec![
                                    ChildId::node(kn)?,
                                    self.ed.synth_punct(b":", &[], &[sp])?,
                                    ChildId::node(nid)?,
                                ]
                            }
                            None => vec![ChildId::node(nid)?],
                        };
                        if frame.idx + 1 < specs_len(frame.specs) {
                            let sp = self.ed.sp()?;
                            ekids.push(self.ed.synth_punct(b",", &[], &[sp])?);
                        }
                        let ek = if frame.specs.is_ok() {
                            SK::ITEM
                        } else {
                            SK::ENTRY
                        };
                        self.ed.synth_node(ek, NF::FLOW, 0, &ekids)?
                    }
                    FrameMode::Block { lead, kn, sep_tr } => {
                        make_block_entry_or_item(self.ed, *kn, lead, sep_tr, nid)?
                    }
                };
                frame.children.push(child);
                frame.idx += 1;
                match self.step_frame(&mut frame)? {
                    Ok(next) => {
                        frames.push(frame);
                        cur = Some(next);
                        break;
                    }
                    Err(done) => nid = done,
                }
            }
        }
        unreachable!()
    }

    fn step_frame<'v>(
        &mut self,
        frame: &mut BuildFrame<'v>,
    ) -> Result<Result<PendingVal<'v>, NodeId>, EE> {
        let (is_seq, len) = (frame.specs.is_ok(), specs_len(frame.specs));
        let kind = if is_seq { SK::SEQUENCE } else { SK::MAPPING };
        match &mut frame.mode {
            FrameMode::Flow { trail, cur_key } => {
                if frame.idx < len {
                    let (key, spec) = specs_at(frame.specs, frame.idx);
                    *cur_key = key
                        .map(|k| self.build_key_node(frame.ctx, k, true, &[]))
                        .transpose()?;
                    return Ok(Ok((spec, frame.ctx, frame.depth, Vec::new())));
                }
                frame.children.push(self.ed.synth_punct(
                    if is_seq { b"]" } else { b"}" },
                    &[],
                    trail,
                )?);
                Ok(Err(self.ed.alloc_synth_node(
                    kind,
                    NF::FLOW,
                    0,
                    &frame.children,
                )?))
            }
            FrameMode::Block { lead, kn, sep_tr } => {
                while frame.idx < len {
                    let l = spaces_trivia(self.ed, frame.ctx.indent_col, false)?;
                    let (key, spec) = specs_at(frame.specs, frame.idx);
                    let k = key
                        .map(|k| self.build_key_node(frame.ctx, k, false, &l))
                        .transpose()?;
                    let (st, val_trail, val_ctx, val_depth, parsed_raw) =
                        self.prep_block_sep(frame.ctx, frame.depth, spec, Vec::new())?;
                    if let Some(parsed) = parsed_raw {
                        let vn = self.build_parsed_raw(
                            val_ctx,
                            &parsed,
                            Vec::new(),
                            Vec::new(),
                            val_trail,
                        )?;
                        frame
                            .children
                            .push(make_block_entry_or_item(self.ed, k, &l, &st, vn)?);
                        frame.idx += 1;
                    } else {
                        (*lead, *kn, *sep_tr) = (l, k, st);
                        return Ok(Ok((spec, val_ctx, val_depth, val_trail)));
                    }
                }
                let meta = pack_container_meta(kind, frame.ctx.indent_col, frame.ctx.indent_step);
                Ok(Err(self.ed.alloc_synth_node(
                    kind,
                    0,
                    meta,
                    &frame.children,
                )?))
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn prep_block_sep(
        &mut self,
        ctx: YamlBuildCtx,
        depth: usize,
        value: &VS,
        mut inline_trail: Vec<Tp>,
    ) -> Result<(Vec<Tp>, Vec<Tp>, YamlBuildCtx, usize, Option<CstTree>), EE> {
        let parsed_raw = match value {
            VS::Raw(raw) => Some(self.adapter.validate_raw_value(raw)?),
            _ => None,
        };
        let nonempty_block = match value {
            VS::Array(a) => !a.is_empty(),
            VS::Object(o) => !o.is_empty(),
            VS::Raw(_) => parsed_raw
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
            (vec![self.ed.sp()?], inline_trail, ctx, depth)
        };
        Ok((sep_tr, val_trail, val_ctx, val_depth, parsed_raw))
    }

    pub(super) fn build_parsed_raw(
        &mut self,
        ctx: YamlBuildCtx,
        parsed: &CstTree,
        decs: Vec<TokenId>,
        lead: Vec<Tp>,
        mut trail: Vec<Tp>,
    ) -> Result<NodeId, EE> {
        let src_val = root_value_node(parsed).ok_or(EE::SyntaxError)?;
        let (src_is_block, src_is_bs) = (
            is_block_container(parsed, src_val),
            is_block_scalar_node(parsed, src_val),
        );
        if ctx.flow && (src_is_block || src_is_bs) {
            return Err(EE::LayoutConflict);
        }
        let keep_decs = node_anchor_token(parsed, src_val).is_none()
            && node_tag_token(parsed, src_val).is_none();
        let (val_lead, mut prefix) = if keep_decs {
            self.attach_decorations(ctx, &decs, &lead, src_is_block)?
        } else {
            (lead, Vec::new())
        };

        let cloned = if src_is_block {
            let src_col = block_indent_col(parsed, src_val) as isize;
            clone_block_from(self.ed, parsed, src_val, src_col, ctx.indent_col, ctx.nl)?
        } else if src_is_bs {
            let (explicit_indent, raw_ci) =
                scalar_payload_token(parsed, src_val).map_or((None, ctx.indent_step), |(_, t)| {
                    let bytes = parsed.token_bytes(t);
                    (
                        parse_block_scalar_header(bytes)
                            .ok()
                            .and_then(|h| h.explicit_indent),
                        raw_block_scalar_content_indent(bytes, ctx.indent_step),
                    )
                });
            let delta = if explicit_indent.is_some() {
                ctx.indent_col as isize
            } else {
                (ctx.indent_col as isize)
                    .max((ctx.indent_col + ctx.indent_step) as isize - raw_ci as isize)
            };
            let c = clone_and_patch_block_scalar(
                self.ed,
                Some(parsed),
                src_val,
                None,
                &val_lead,
                &mut trail,
            )?;
            if delta != 0 {
                IB::shift_indent_delta(self.ed, c, delta, ctx.indent_col + 1, false)?;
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

    fn attach_decorations(
        &mut self,
        ctx: YamlBuildCtx,
        decs: &[TokenId],
        lead: &[Tp],
        end_with_nl: bool,
    ) -> Result<(Vec<Tp>, Vec<ChildId>), EE> {
        if decs.is_empty() {
            return Ok((lead.to_vec(), Vec::new()));
        }
        let sep = if end_with_nl {
            self.ed.nl(ctx.nl)?
        } else {
            self.ed.sp()?
        };
        clone_node_decorations(self.ed, decs, lead, &[sep])
    }

    fn build_key_node(
        &mut self,
        ctx: YamlBuildCtx,
        key: &str,
        flow: bool,
        lead: &[Tp],
    ) -> Result<NodeId, EE> {
        let (kk, kf, kb) =
            format_yaml_string_ctx(key, None, true, ctx.scalar_ctx(flow, ctx.indent_col));
        let kt = self.ed.synth_tok(kk, kf, &kb, lead, &[])?;
        Ok(self
            .ed
            .alloc_synth_node(SK::SCALAR, if flow { NF::FLOW } else { 0 }, 0, &[kt])?)
    }

    pub(super) fn build_insert_entry(
        &mut self,
        ctx: YamlBuildCtx,
        ckind: SK,
        spec: IS,
        lead: Vec<Tp>,
        trail: Vec<Tp>,
    ) -> Result<NodeId, EE> {
        if let IS::Raw(raw) = spec {
            return match ckind {
                SK::MAPPING | SK::SEQUENCE => {
                    import_raw_yaml_entry(self.ed, self.adapter, ctx, ckind == SK::MAPPING, &raw)
                }
                _ => Err(EE::InvalidTarget),
            };
        }
        let (key_opt, value) = match (ckind, spec) {
            (SK::MAPPING, IS::Member { key, value }) => (Some(key), value),
            (SK::SEQUENCE, IS::Item(value)) => (None, value),
            _ => return Err(EE::InvalidTarget),
        };
        if ctx.flow {
            return if let Some(key) = key_opt {
                let kn = self.build_key_node(ctx, &key, true, &lead)?;
                let vn =
                    self.build_value(ctx.as_flow(), 1, &value, Vec::new(), Vec::new(), trail)?;
                let sp = self.ed.sp()?;
                synth_mapping_entry(self.ed, SK::ENTRY, NF::FLOW, kn, &[], &[sp], vn)
            } else {
                let vn = self.build_value(ctx, 0, &value, Vec::new(), lead, trail)?;
                Ok(self
                    .ed
                    .alloc_synth_node(SK::ITEM, NF::FLOW, 0, &[ChildId::node(vn)?])?)
            };
        }
        let kn = key_opt
            .as_deref()
            .map(|k| self.build_key_node(ctx, k, false, &lead))
            .transpose()?;
        let (sep_tr, val_trail, val_ctx, val_depth, parsed_raw) =
            self.prep_block_sep(ctx, 0, &value, trail)?;
        let vn = match parsed_raw {
            Some(parsed) => {
                self.build_parsed_raw(val_ctx, &parsed, Vec::new(), Vec::new(), val_trail)?
            }
            None => self.build_value(
                val_ctx,
                val_depth,
                &value,
                Vec::new(),
                Vec::new(),
                val_trail,
            )?,
        };
        make_block_entry_or_item(self.ed, kn, &lead, &sep_tr, vn)?
            .as_node()
            .ok_or(EE::InvalidTarget)
    }
}

fn import_raw_yaml_entry(
    ed: &mut Ed<'_>,
    adapter: YamlCstAdapter,
    ctx: YamlBuildCtx,
    is_mapping: bool,
    raw: &str,
) -> Result<NodeId, EE> {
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
    let root = root_value_node(&parsed).ok_or(EE::SyntaxError)?;
    let expected = if is_mapping {
        SK::MAPPING
    } else {
        SK::SEQUENCE
    };
    if (!ctx.flow && !parsed.is_kind(root, expected)) || DF::item_indices(&parsed, root).len() != 1
    {
        return Err(EE::SyntaxError);
    }
    let idx = DF::first_item_index(&parsed, root).ok_or(EE::SyntaxError)?;
    let en = parsed.child_node(root, idx).ok_or(EE::SyntaxError)?;
    if ctx.flow {
        let (lead, trail) = flow_item_trivia(
            ed,
            ctx.multiline_flow,
            ctx.indent_col + ctx.indent_step,
            ctx.nl,
        )?;
        return clone_subtree(
            ed,
            Some(&parsed),
            en,
            DF::item_comma_token(&parsed, en),
            &lead,
            &trail,
        );
    }
    let src_col = block_indent_col(&parsed, root) as isize;
    clone_block_from(ed, &parsed, en, src_col, ctx.indent_col, ctx.nl)
}

fn hoist_or_trim_block_scalar_trail(
    trail_tree: &CstTree,
    src_tree: &CstTree,
    src_val: NodeId,
    trail: &mut Vec<Tp>,
) -> Option<Vec<u8>> {
    let (_, tid) = scalar_payload_token(src_tree, src_val)?;
    let raw = src_tree.token_bytes(tid);
    if !ends_with_nl_byte(raw) {
        return None;
    }
    if !has_comment(trail) {
        if trail.last().is_some_and(|p| p.kind() == TrK::Newline) {
            trail.pop();
        }
        return None;
    }
    let nl_pos = raw.iter().position(|&b| is_nl(b))?;
    let first_nl = trail
        .iter()
        .position(|p| p.kind() == TrK::Newline)
        .unwrap_or(trail.len());
    if !raw[..nl_pos].contains(&b'#') && has_comment(&trail[..first_nl]) {
        let mut inline_bytes = Vec::new();
        for &p in &trail[..first_nl] {
            inline_bytes.extend_from_slice(trail_tree.trivia_bytes(p));
        }
        let mut patched = Vec::with_capacity(raw.len() + inline_bytes.len() + 1);
        patched.extend_from_slice(&raw[..nl_pos]);
        if !inline_bytes.first().is_some_and(|&b| is_hws(b)) {
            patched.push(b' ');
        }
        patched.extend_from_slice(&inline_bytes);
        patched.extend_from_slice(&raw[nl_pos..]);
        trail.drain(..(first_nl + 1).min(trail.len()));
        return Some(patched);
    }
    let first_non_ws = trail
        .iter()
        .position(|p| !p.kind().is_horizontal_ws())
        .unwrap_or(trail.len());
    trail.drain(..first_non_ws);
    None
}

pub(super) fn shift_yaml_subtree_indent(
    ed: &mut Ed<'_>,
    subtree: NodeId,
    delta: isize,
    min_flow: usize,
    starts_at_line_start: bool,
) -> Result<(), EE> {
    if delta != 0 {
        IB::shift_indent_delta(ed, subtree, delta, min_flow, starts_at_line_start)?;
        shift_multiline_scalars(ed, subtree, delta, min_flow)?;
    }
    Ok(())
}

pub(super) fn shift_multiline_scalars(
    ed: &mut Ed<'_>,
    subtree: NodeId,
    delta: isize,
    min_col: usize,
) -> Result<(), EE> {
    if delta == 0 && min_col == 0 {
        return Ok(());
    }
    let mut updates = Vec::new();
    for (owner, tid) in collect_subtree_tokens(ed.tree(), subtree) {
        if !ed.tree().token_has_flag(tid, TF::BLOCK_SCALAR) {
            let raw = ed.tree().token_bytes(tid);
            if has_nl_byte(raw)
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
