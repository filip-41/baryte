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
    node_tag_token, root_value_node, scalar_payload_token,
};
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, clone_trivia, detect_newline_with_ancestors, shift_interior_lines,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, IndentedBlock};
use crate::model::cst::tree::{
    ChildId, CstNode, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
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
    pub(super) fn for_container(tree: &CstTree, c: NodeId, adapter: YamlCstAdapter) -> Self {
        let flow = is_flow_container(tree, c);
        Self {
            flow,
            multiline_flow: flow && is_multiline_interior(tree, c),
            indent_col: if flow {
                node_base_indent_col(tree, c)
            } else {
                IndentedBlock::detect_indent_info(tree, c).indent_col as usize
            },
            indent_step: YamlCstAdapter::detect_indent_step(tree, c),
            nl: detect_newline_with_ancestors(tree, c),
            quoting: adapter.quoting_policy(),
        }
    }

    pub(super) fn for_value_slot(tree: &CstTree, parent: NodeId, adapter: YamlCstAdapter) -> Self {
        let flow = tree
            .node(parent)
            .is_some_and(|n| n.has_flag(node_flags::FLOW));
        Self {
            flow,
            multiline_flow: flow && is_multiline_interior(tree, parent),
            indent_col: node_base_indent_col(tree, parent),
            indent_step: YamlCstAdapter::detect_indent_step(tree, parent),
            nl: detect_newline_with_ancestors(tree, parent),
            quoting: adapter.quoting_policy(),
        }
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
        let kind = if flow {
            TriviaKind::Space
        } else {
            TriviaKind::Indent
        };
        out.push(ed.make_synth_trivia(kind, &vec![b' '; cols])?);
    }
    Ok(())
}

/// Clones anchor/tag decoration tokens into new synthetic tokens, placing `lead` on the first
/// decoration and `last_trail` on the final decoration (with single spaces between decorations).
pub(super) fn clone_node_decorations(
    ed: &mut BatchEditor<'_>,
    decorations: &[TokenId],
    lead: &[TriviaPiece],
    last_trail: &[TriviaPiece],
) -> Result<(Vec<TriviaPiece>, Vec<ChildId>), EditError> {
    if decorations.is_empty() {
        return Ok((lead.to_vec(), Vec::new()));
    }
    let count = decorations.len();
    let mut kids = Vec::with_capacity(count + 1);
    for (i, &tid) in decorations.iter().enumerate() {
        let (kind, flags, bytes) = {
            let tok = ed.tree().token(tid).ok_or(EditError::InvalidTarget)?;
            (
                tok.token_kind(),
                tok.flags,
                ed.tree().token_bytes(tid).to_vec(),
            )
        };
        let d_lead = if i == 0 { lead } else { &[] };
        let tr = if i + 1 == count {
            last_trail.to_vec()
        } else {
            vec![ed.make_synth_trivia(TriviaKind::Space, b" ")?]
        };
        kids.push(ChildId::token(
            ed.alloc_synth_token(kind, flags, &bytes, d_lead, &tr)?,
        )?);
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
            if *b { b"true".as_slice() } else { b"false" }.to_vec(),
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
    let body = &raw[hdr.body_start..];
    let mut pos = 0;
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
            pos += 1 + usize::from(body[pos] == b'\r' && body.get(pos + 1) == Some(&b'\n'));
        }
    }
    default_step
}

pub(super) fn is_block_scalar_node(tree: &CstTree, nid: NodeId) -> bool {
    tree.node(nid)
        .is_some_and(|n| n.syntax_kind() == SyntaxKind::SCALAR)
        && scalar_payload_token(tree, nid)
            .and_then(|(_, t)| tree.token(t))
            .is_some_and(|tok| tok.has_flag(token_flags::BLOCK_SCALAR))
}

pub(super) struct YamlValueBuilder<'a, 't> {
    pub ed: &'a mut BatchEditor<'t>,
    pub adapter: YamlCstAdapter,
    pub ctx: YamlBuildCtx,
    pub depth: usize,
}

impl YamlValueBuilder<'_, '_> {
    pub(super) fn build_value(
        &mut self,
        value: &ValueSpec,
        decorations: Vec<TokenId>,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        if self.depth >= MAX_BUILD_DEPTH {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        match value {
            ValueSpec::Null
            | ValueSpec::Bool(_)
            | ValueSpec::Int(_)
            | ValueSpec::Float(_)
            | ValueSpec::String(_) => {
                let (k, f, b) = format_scalar_value(
                    value,
                    None,
                    None,
                    ScalarFmtCtx {
                        flow: self.ctx.flow,
                        policy: self.ctx.quoting,
                        block_indent: self.ctx.indent_col + self.ctx.indent_step,
                        indent_step: self.ctx.indent_step,
                        nl: self.ctx.nl,
                    },
                )?;
                let (tok_lead, mut kids) = self.attach_decorations(&decorations, &lead, false)?;
                kids.push(ChildId::token(
                    self.ed.alloc_synth_token(k, f, &b, &tok_lead, &trail)?,
                )?);
                Ok(self.ed.alloc_synth_node(
                    SyntaxKind::SCALAR,
                    if self.ctx.flow { node_flags::FLOW } else { 0 },
                    0,
                    &kids,
                )?)
            }
            ValueSpec::Raw(raw) => {
                let parsed = self.adapter.validate_raw_value(raw)?;
                self.build_parsed_raw(&parsed, decorations, lead, trail)
            }
            ValueSpec::Array(elems) if self.ctx.flow || elems.is_empty() => {
                self.build_flow_seq(elems, decorations, lead, trail)
            }
            ValueSpec::Array(elems) => self.build_block_seq(elems, decorations, lead),
            ValueSpec::Object(members) if self.ctx.flow || members.is_empty() => {
                self.build_flow_map(members, decorations, lead, trail)
            }
            ValueSpec::Object(members) => self.build_block_map(members, decorations, lead),
        }
    }

    pub(super) fn build_parsed_raw(
        &mut self,
        parsed: &CstTree,
        decorations: Vec<TokenId>,
        lead: Vec<TriviaPiece>,
        mut trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let src_val = root_value_node(parsed).ok_or(EditError::SyntaxError)?;
        let src_is_block = is_block_container(parsed, src_val);
        let src_is_bs = is_block_scalar_node(parsed, src_val);
        if self.ctx.flow && (src_is_block || src_is_bs) {
            return Err(EditError::LayoutConflict);
        }
        let keep_decs = node_anchor_token(parsed, src_val).is_none()
            && node_tag_token(parsed, src_val).is_none();
        let (val_lead, mut prefix) = if keep_decs {
            self.attach_decorations(&decorations, &lead, src_is_block)?
        } else {
            (lead, Vec::new())
        };

        if src_is_block {
            let src_col = IndentedBlock::detect_indent_info(parsed, src_val).indent_col as isize;
            let orig_lead = parsed
                .first_token(src_val)
                .map(|t| clone_trivia(self.ed, parsed, parsed.leading_trivia(t)))
                .transpose()?
                .unwrap_or_default();
            let mut orig_trail = parsed
                .last_token(src_val)
                .map(|t| clone_trivia(self.ed, parsed, parsed.trailing_trivia(t)))
                .transpose()?
                .unwrap_or_default();
            if !parsed
                .last_token(src_val)
                .is_some_and(|t| matches!(parsed.token_bytes(t).last(), Some(b'\n' | b'\r')))
                && !orig_trail.iter().any(|p| p.kind() == TriviaKind::Newline)
            {
                orig_trail.push(
                    self.ed
                        .make_synth_trivia(TriviaKind::Newline, self.ctx.nl)?,
                );
            }
            let cloned = clone_subtree(
                self.ed,
                Some(parsed),
                src_val,
                None,
                &orig_lead,
                &orig_trail,
            )?;
            let delta = self.ctx.indent_col as isize - src_col;
            shift_yaml_subtree_indent(self.ed, cloned, delta, self.ctx.indent_col + 1, true)?;
            if !prefix.is_empty() {
                let old_len = self.ed.tree().children_of(cloned).len();
                prefix.extend_from_slice(self.ed.tree().children_of(cloned));
                self.ed.splice_children(cloned, 0..old_len, prefix);
            }
            return Ok(cloned);
        }

        if src_is_bs {
            let bs_ends_nl = parsed
                .last_token(src_val)
                .is_some_and(|t| matches!(parsed.token_bytes(t).last(), Some(b'\n' | b'\r')));
            if bs_ends_nl
                && trail
                    .last()
                    .is_some_and(|p| p.kind() == TriviaKind::Newline)
            {
                trail.pop();
            }
            let raw_ci =
                scalar_payload_token(parsed, src_val).map_or(self.ctx.indent_step, |(_, t)| {
                    raw_block_scalar_content_indent(parsed.token_bytes(t), self.ctx.indent_step)
                });
            let min_ci = self.ctx.indent_col + self.ctx.indent_step;
            let delta = (self.ctx.indent_col as isize).max(min_ci as isize - raw_ci as isize);
            let cloned = clone_subtree(self.ed, Some(parsed), src_val, None, &val_lead, &trail)?;
            if delta != 0 {
                IndentedBlock::shift_indent_delta(
                    self.ed,
                    cloned,
                    delta,
                    self.ctx.indent_col + 1,
                    false,
                )?;
            }
            if !prefix.is_empty() {
                let old_len = self.ed.tree().children_of(cloned).len();
                prefix.extend_from_slice(self.ed.tree().children_of(cloned));
                self.ed.splice_children(cloned, 0..old_len, prefix);
            }
            return Ok(cloned);
        }

        let cloned = clone_subtree(self.ed, Some(parsed), src_val, None, &val_lead, &trail)?;
        if !self.ctx.flow && self.ctx.indent_col > 0 {
            let delta = self.ctx.indent_col as isize;
            shift_yaml_subtree_indent(self.ed, cloned, delta, self.ctx.indent_col + 1, false)?;
        }
        if !prefix.is_empty() {
            let old_len = self.ed.tree().children_of(cloned).len();
            prefix.extend_from_slice(self.ed.tree().children_of(cloned));
            self.ed.splice_children(cloned, 0..old_len, prefix);
        }
        Ok(cloned)
    }

    fn attach_decorations(
        &mut self,
        decorations: &[TokenId],
        lead: &[TriviaPiece],
        end_with_nl: bool,
    ) -> Result<(Vec<TriviaPiece>, Vec<ChildId>), EditError> {
        if decorations.is_empty() {
            return Ok((lead.to_vec(), Vec::new()));
        }
        let sep = if end_with_nl {
            self.ed
                .make_synth_trivia(TriviaKind::Newline, self.ctx.nl)?
        } else {
            self.ed.make_synth_trivia(TriviaKind::Space, b" ")?
        };
        clone_node_decorations(self.ed, decorations, lead, &[sep])
    }

    fn build_block_sep_and_val(
        &mut self,
        value: &ValueSpec,
        inline_trail: Vec<TriviaPiece>,
    ) -> Result<(Vec<TriviaPiece>, NodeId), EditError> {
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
        let mut sep_tr = Vec::new();
        let val_node = if nonempty_block {
            sep_tr.extend(inline_trail);
            if !sep_tr.iter().any(|p| p.kind() == TriviaKind::Newline) {
                sep_tr.push(
                    self.ed
                        .make_synth_trivia(TriviaKind::Newline, self.ctx.nl)?,
                );
            }
            let mut sub = YamlValueBuilder {
                ed: self.ed,
                adapter: self.adapter,
                ctx: self.ctx.child_block(),
                depth: self.depth + 1,
            };
            if let Some(parsed) = parsed_raw {
                sub.build_parsed_raw(&parsed, Vec::new(), Vec::new(), Vec::new())?
            } else {
                sub.build_value(value, Vec::new(), Vec::new(), Vec::new())?
            }
        } else {
            sep_tr.push(self.ed.make_synth_trivia(TriviaKind::Space, b" ")?);
            let mut vt = inline_trail;
            if !vt.iter().any(|p| p.kind() == TriviaKind::Newline) {
                vt.push(
                    self.ed
                        .make_synth_trivia(TriviaKind::Newline, self.ctx.nl)?,
                );
            }
            if let Some(parsed) = parsed_raw {
                self.build_parsed_raw(&parsed, Vec::new(), Vec::new(), vt)?
            } else {
                self.build_value(value, Vec::new(), Vec::new(), vt)?
            }
        };
        Ok((sep_tr, val_node))
    }

    pub(super) fn build_block_entry(
        &mut self,
        key: &str,
        value: &ValueSpec,
        lead: Vec<TriviaPiece>,
        inline_trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let (kk, kf, kb) = format_yaml_string_ctx(
            key,
            None,
            true,
            ScalarFmtCtx {
                flow: false,
                policy: self.ctx.quoting,
                block_indent: self.ctx.indent_col,
                indent_step: self.ctx.indent_step,
                nl: self.ctx.nl,
            },
        );
        let kt = self.ed.alloc_synth_token(kk, kf, &kb, &lead, &[])?;
        let kn = self
            .ed
            .alloc_synth_node(SyntaxKind::SCALAR, 0, 0, &[ChildId::token(kt)?])?;
        let (col_tr, vn) = self.build_block_sep_and_val(value, inline_trail)?;
        let colon = self
            .ed
            .alloc_synth_token(TokenKind::PUNCT, 0, b":", &[], &col_tr)?;
        Ok(self.ed.alloc_synth_node(
            SyntaxKind::ENTRY,
            0,
            0,
            &[
                ChildId::node(kn)?,
                ChildId::token(colon)?,
                ChildId::node(vn)?,
            ],
        )?)
    }

    pub(super) fn build_block_item(
        &mut self,
        value: &ValueSpec,
        lead: Vec<TriviaPiece>,
        inline_trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let (dash_tr, vn) = self.build_block_sep_and_val(value, inline_trail)?;
        let dash = self
            .ed
            .alloc_synth_token(TokenKind::PUNCT, 0, b"-", &lead, &dash_tr)?;
        Ok(self.ed.alloc_synth_node(
            SyntaxKind::ITEM,
            0,
            0,
            &[ChildId::token(dash)?, ChildId::node(vn)?],
        )?)
    }

    fn build_block_map(
        &mut self,
        members: &[(alloc::string::String, ValueSpec)],
        decorations: Vec<TokenId>,
        lead: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let (_, mut children) = self.attach_decorations(&decorations, &lead, true)?;
        for (k, v) in members {
            let mut e_lead = Vec::new();
            push_spaces_trivia(self.ed, self.ctx.indent_col, false, &mut e_lead)?;
            children.push(ChildId::node(self.build_block_entry(
                k,
                v,
                e_lead,
                Vec::new(),
            )?)?);
        }
        let meta = CstNode::pack_yaml_meta(self.ctx.indent_col.min(u16::MAX as usize) as u16, 0);
        Ok(self
            .ed
            .alloc_synth_node(SyntaxKind::MAPPING, 0, meta, &children)?)
    }

    fn build_block_seq(
        &mut self,
        elems: &[ValueSpec],
        decorations: Vec<TokenId>,
        lead: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let (_, mut children) = self.attach_decorations(&decorations, &lead, true)?;
        for v in elems {
            let mut i_lead = Vec::new();
            push_spaces_trivia(self.ed, self.ctx.indent_col, false, &mut i_lead)?;
            children.push(ChildId::node(self.build_block_item(
                v,
                i_lead,
                Vec::new(),
            )?)?);
        }
        let meta = CstNode::pack_yaml_meta(
            self.ctx.indent_col.min(u16::MAX as usize) as u16,
            self.ctx.indent_step.min(u16::MAX as usize) as u16,
        );
        Ok(self
            .ed
            .alloc_synth_node(SyntaxKind::SEQUENCE, 0, meta, &children)?)
    }

    pub(super) fn build_flow_entry(
        &mut self,
        key: &str,
        value: &ValueSpec,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let (kk, kf, kb) = format_yaml_string_ctx(
            key,
            None,
            true,
            ScalarFmtCtx {
                flow: true,
                policy: self.ctx.quoting,
                block_indent: self.ctx.indent_col,
                indent_step: self.ctx.indent_step,
                nl: self.ctx.nl,
            },
        );
        let kt = self.ed.alloc_synth_token(kk, kf, &kb, &lead, &[])?;
        let kn = self.ed.alloc_synth_node(
            SyntaxKind::SCALAR,
            node_flags::FLOW,
            0,
            &[ChildId::token(kt)?],
        )?;
        let sp = self.ed.make_synth_trivia(TriviaKind::Space, b" ")?;
        let colon = self
            .ed
            .alloc_synth_token(TokenKind::PUNCT, 0, b":", &[], &[sp])?;
        let mut sub = YamlValueBuilder {
            ed: self.ed,
            adapter: self.adapter,
            ctx: YamlBuildCtx {
                flow: true,
                multiline_flow: false,
                ..self.ctx.clone()
            },
            depth: self.depth + 1,
        };
        let vn = sub.build_value(value, Vec::new(), Vec::new(), trail)?;
        Ok(self.ed.alloc_synth_node(
            SyntaxKind::ENTRY,
            node_flags::FLOW,
            0,
            &[
                ChildId::node(kn)?,
                ChildId::token(colon)?,
                ChildId::node(vn)?,
            ],
        )?)
    }

    fn build_flow_map(
        &mut self,
        members: &[(alloc::string::String, ValueSpec)],
        decorations: Vec<TokenId>,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let (open_lead, mut children) = self.attach_decorations(&decorations, &lead, false)?;
        children.push(ChildId::token(self.ed.alloc_synth_token(
            TokenKind::PUNCT,
            0,
            b"{",
            &open_lead,
            &[],
        )?)?);
        for (i, (k, v)) in members.iter().enumerate() {
            let en = self.build_flow_entry(k, v, Vec::new(), Vec::new())?;
            if i + 1 < members.len() {
                let sp = self.ed.make_synth_trivia(TriviaKind::Space, b" ")?;
                let cm = self
                    .ed
                    .alloc_synth_token(TokenKind::PUNCT, 0, b",", &[], &[sp])?;
                let end = self.ed.tree().children_of(en).len();
                self.ed
                    .splice_children(en, end..end, vec![ChildId::token(cm)?]);
            }
            children.push(ChildId::node(en)?);
        }
        children.push(ChildId::token(self.ed.alloc_synth_token(
            TokenKind::PUNCT,
            0,
            b"}",
            &[],
            &trail,
        )?)?);
        Ok(self
            .ed
            .alloc_synth_node(SyntaxKind::MAPPING, node_flags::FLOW, 0, &children)?)
    }

    fn build_flow_seq(
        &mut self,
        elems: &[ValueSpec],
        decorations: Vec<TokenId>,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let (open_lead, mut children) = self.attach_decorations(&decorations, &lead, false)?;
        children.push(ChildId::token(self.ed.alloc_synth_token(
            TokenKind::PUNCT,
            0,
            b"[",
            &open_lead,
            &[],
        )?)?);
        for (i, v) in elems.iter().enumerate() {
            let mut sub = YamlValueBuilder {
                ed: self.ed,
                adapter: self.adapter,
                ctx: YamlBuildCtx {
                    flow: true,
                    multiline_flow: false,
                    ..self.ctx.clone()
                },
                depth: self.depth + 1,
            };
            let mut ikids = vec![ChildId::node(sub.build_value(
                v,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )?)?];
            if i + 1 < elems.len() {
                let sp = self.ed.make_synth_trivia(TriviaKind::Space, b" ")?;
                ikids.push(ChildId::token(self.ed.alloc_synth_token(
                    TokenKind::PUNCT,
                    0,
                    b",",
                    &[],
                    &[sp],
                )?)?);
            }
            children.push(ChildId::node(self.ed.alloc_synth_node(
                SyntaxKind::ITEM,
                node_flags::FLOW,
                0,
                &ikids,
            )?)?);
        }
        children.push(ChildId::token(self.ed.alloc_synth_token(
            TokenKind::PUNCT,
            0,
            b"]",
            &[],
            &trail,
        )?)?);
        Ok(self
            .ed
            .alloc_synth_node(SyntaxKind::SEQUENCE, node_flags::FLOW, 0, &children)?)
    }
}

pub(super) fn import_raw_yaml_entry(
    ed: &mut BatchEditor<'_>,
    adapter: YamlCstAdapter,
    ctx: &YamlBuildCtx,
    is_mapping: bool,
    raw: &str,
) -> Result<NodeId, EditError> {
    if ctx.flow {
        let wrapped = if is_mapping {
            format!("{{{raw}\n}}")
        } else {
            format!("[{raw}\n]")
        };
        let parsed = adapter.validate_raw_value(&wrapped)?;
        let root = root_value_node(&parsed).ok_or(EditError::SyntaxError)?;
        let items = DelimitedFlow::item_indices(&parsed, root);
        if items.len() != 1 {
            return Err(EditError::SyntaxError);
        }
        let en = parsed.children_of(root)[items[0]]
            .as_node()
            .ok_or(EditError::SyntaxError)?;
        let (mut lead, mut trail) = (Vec::new(), Vec::new());
        if ctx.multiline_flow {
            push_spaces_trivia(ed, ctx.indent_col + ctx.indent_step, true, &mut lead)?;
            trail.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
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

    let wrapped = if is_mapping || raw.trim_start().starts_with('-') {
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
    if parsed
        .node(root)
        .is_none_or(|n| n.syntax_kind() != expected)
    {
        return Err(EditError::SyntaxError);
    }
    let items = DelimitedFlow::item_indices(&parsed, root);
    if items.len() != 1 {
        return Err(EditError::SyntaxError);
    }
    let en = parsed.children_of(root)[items[0]]
        .as_node()
        .ok_or(EditError::SyntaxError)?;
    let src_col = IndentedBlock::detect_indent_info(&parsed, root).indent_col as isize;
    let lead = parsed
        .first_token(en)
        .map(|t| clone_trivia(ed, &parsed, parsed.leading_trivia(t)))
        .transpose()?
        .unwrap_or_default();
    let mut trail = parsed
        .last_token(en)
        .map(|t| clone_trivia(ed, &parsed, parsed.trailing_trivia(t)))
        .transpose()?
        .unwrap_or_default();
    if !parsed
        .last_token(en)
        .is_some_and(|t| matches!(parsed.token_bytes(t).last(), Some(b'\n' | b'\r')))
        && !trail.iter().any(|p| p.kind() == TriviaKind::Newline)
    {
        trail.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
    }
    let cloned = clone_subtree(ed, Some(&parsed), en, None, &lead, &trail)?;
    let delta = ctx.indent_col as isize - src_col;
    shift_yaml_subtree_indent(ed, cloned, delta, ctx.indent_col + 1, true)?;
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
    let (mut stack, mut updates) = (vec![(subtree, ChildId::node(subtree)?)], Vec::new());
    while let Some((owner, cur)) = stack.pop() {
        if let Some(nid) = cur.as_node() {
            for &c in ed.tree().children_of(nid).iter().rev() {
                stack.push((nid, c));
            }
        } else if let Some(tid) = cur.as_token()
            && ed
                .tree()
                .token(tid)
                .is_some_and(|t| !t.has_flag(token_flags::BLOCK_SCALAR))
            && let raw = ed.tree().token_bytes(tid)
            && (raw.contains(&b'\n') || raw.contains(&b'\r'))
            && let Some(shifted) = shift_interior_lines(raw, delta, Some(min_col))?
        {
            updates.push((owner, tid, shifted));
        }
    }
    for (owner, tid, bytes) in updates {
        ed.replace_token_bytes_in(owner, tid, bytes);
    }
    Ok(())
}
