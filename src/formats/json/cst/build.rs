//! Style-inheriting JSON / JSONC / JSON5 CST value builder, raw fragment importer, and
//! append-only subtree cloner.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::format::push_inline_comment_piece;
use super::{JsonCstAdapter, JsonDialect, KeyStyle, root_value_node};
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, clone_trivia, detect_newline_with_ancestors, format_quoted_string,
    pre_comma_last_token, push_indent_trivia,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, QuoteStyle};
use crate::model::cst::tree::{
    ChildId, CstToken, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::trivia::{is_multiline_interior, leading_indent_bytes};
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};

const MAX_BUILD_DEPTH: usize = 256;

#[derive(Clone)]
pub(super) struct BuildCtx {
    pub multiline: bool,
    pub nl: &'static [u8],
    pub indent: Vec<u8>,
    pub indent_step: Vec<u8>,
    pub colon_ws: Vec<u8>,
    pub comma_ws: Vec<u8>,
    pub key_style: KeyStyle,
    pub val_quote: QuoteStyle,
}

impl BuildCtx {
    pub(super) fn for_container(tree: &CstTree, c: NodeId, adapter: JsonCstAdapter) -> Self {
        Self {
            multiline: is_multiline_interior(tree, c),
            nl: detect_newline_with_ancestors(tree, c),
            indent: JsonCstAdapter::detect_child_indent(tree, c),
            indent_step: JsonCstAdapter::detect_indent_step(tree, c),
            colon_ws: JsonCstAdapter::detect_colon_space(tree, c),
            comma_ws: JsonCstAdapter::detect_comma_space(tree, c),
            key_style: adapter.detect_key_style(tree, c),
            val_quote: adapter.detect_value_quote_style(tree, c),
        }
    }

    pub(super) fn for_parent(tree: &CstTree, parent: NodeId, adapter: JsonCstAdapter) -> Self {
        let c = tree
            .node(parent)
            .filter(|n| n.syntax_kind().is_entry_or_item())
            .map_or(parent, |n| NodeId(n.parent));
        let mut ctx = Self::for_container(tree, c, adapter);
        ctx.indent = leading_indent_bytes(tree, parent);
        ctx
    }

    fn nested(&self) -> Self {
        let mut out = self.clone();
        out.indent.extend_from_slice(&self.indent_step);
        out
    }
}

struct ContainerSpec<'a> {
    kind: SyntaxKind,
    open: &'a [u8],
    close: &'a [u8],
    len: usize,
}

pub(super) struct ValueBuilder<'a, 't> {
    pub ed: &'a mut BatchEditor<'t>,
    pub adapter: JsonCstAdapter,
    pub ctx: BuildCtx,
    pub depth: usize,
}

impl ValueBuilder<'_, '_> {
    fn sep_comma(&mut self) -> Result<TokenId, EditError> {
        let mut tr = Vec::new();
        if self.ctx.multiline {
            tr.push(
                self.ed
                    .make_synth_trivia(TriviaKind::Newline, self.ctx.nl)?,
            );
        } else {
            push_indent_trivia(self.ed, &self.ctx.comma_ws, &mut tr)?;
        }
        Ok(self
            .ed
            .alloc_synth_token(TokenKind::PUNCT, 0, b",", &[], &tr)?)
    }

    pub(super) fn build_member(
        &mut self,
        key: &str,
        value: &ValueSpec,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EditError> {
        let (kk, kf, kb) = format_key_token(self.adapter, key, self.ctx.key_style);
        let kt = self.ed.alloc_synth_token(kk, kf, &kb, &lead, &[])?;
        let mut ctr = Vec::new();
        push_indent_trivia(self.ed, &self.ctx.colon_ws, &mut ctr)?;
        let ct = self
            .ed
            .alloc_synth_token(TokenKind::PUNCT, 0, b":", &[], &ctr)?;
        let vn = self.build_value(value, Vec::new(), trail)?;
        Ok(self.ed.alloc_synth_node(
            SyntaxKind::MEMBER,
            node_flags::FLOW,
            0,
            &[ChildId::token(kt)?, ChildId::token(ct)?, ChildId::node(vn)?],
        )?)
    }

    pub(super) fn build_value(
        &mut self,
        value: &ValueSpec,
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
                let (k, f, b) =
                    format_scalar_spec(self.adapter, value, None, None, self.ctx.val_quote)?;
                let tok = self.ed.alloc_synth_token(k, f, &b, &lead, &trail)?;
                Ok(self.ed.alloc_synth_node(
                    SyntaxKind::SCALAR,
                    node_flags::FLOW,
                    0,
                    &[ChildId::token(tok)?],
                )?)
            }
            ValueSpec::Raw(raw) => {
                let parsed = self.adapter.validate_raw_value(raw)?;
                import_raw_value_node(self.ed, &parsed, lead, trail)
            }
            ValueSpec::Array(elems) => self.build_container(
                ContainerSpec {
                    kind: SyntaxKind::ARRAY,
                    open: b"[",
                    close: b"]",
                    len: elems.len(),
                },
                lead,
                trail,
                |vb, i, l, t| {
                    let vn = vb.build_value(&elems[i], l, t)?;
                    let mut kids = vec![ChildId::node(vn)?];
                    if i + 1 < elems.len() {
                        kids.push(ChildId::token(vb.sep_comma()?)?);
                    }
                    Ok(vb
                        .ed
                        .alloc_synth_node(SyntaxKind::ITEM, node_flags::FLOW, 0, &kids)?)
                },
            ),
            ValueSpec::Object(members) => self.build_container(
                ContainerSpec {
                    kind: SyntaxKind::OBJECT,
                    open: b"{",
                    close: b"}",
                    len: members.len(),
                },
                lead,
                trail,
                |vb, i, l, t| {
                    let mn = vb.build_member(&members[i].0, &members[i].1, l, t)?;
                    if i + 1 < members.len() {
                        let ct = vb.sep_comma()?;
                        let end = vb.ed.tree().children_of(mn).len();
                        vb.ed
                            .splice_children(mn, end..end, vec![ChildId::token(ct)?]);
                    }
                    Ok(mn)
                },
            ),
        }
    }

    fn build_container<F>(
        &mut self,
        spec: ContainerSpec<'_>,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
        mut item_fn: F,
    ) -> Result<NodeId, EditError>
    where
        F: FnMut(
            &mut ValueBuilder<'_, '_>,
            usize,
            Vec<TriviaPiece>,
            Vec<TriviaPiece>,
        ) -> Result<NodeId, EditError>,
    {
        let (mut open_tr, mut close_lead) = (Vec::new(), Vec::new());
        if self.ctx.multiline && spec.len > 0 {
            open_tr.push(
                self.ed
                    .make_synth_trivia(TriviaKind::Newline, self.ctx.nl)?,
            );
            push_indent_trivia(self.ed, &self.ctx.indent, &mut close_lead)?;
        }
        let ot = self
            .ed
            .alloc_synth_token(TokenKind::PUNCT, 0, spec.open, &lead, &open_tr)?;
        let mut children = Vec::with_capacity(spec.len + 2);
        children.push(ChildId::token(ot)?);
        let child_ctx = self.ctx.nested();
        for i in 0..spec.len {
            let (mut il, mut it) = (Vec::new(), Vec::new());
            if child_ctx.multiline {
                push_indent_trivia(self.ed, &child_ctx.indent, &mut il)?;
                if i + 1 == spec.len {
                    it.push(
                        self.ed
                            .make_synth_trivia(TriviaKind::Newline, child_ctx.nl)?,
                    );
                }
            }
            let mut sub = ValueBuilder {
                ed: self.ed,
                adapter: self.adapter,
                ctx: child_ctx.clone(),
                depth: self.depth + 1,
            };
            children.push(ChildId::node(item_fn(&mut sub, i, il, it)?)?);
        }
        let ct = self
            .ed
            .alloc_synth_token(TokenKind::PUNCT, 0, spec.close, &close_lead, &trail)?;
        children.push(ChildId::token(ct)?);
        Ok(self
            .ed
            .alloc_synth_node(spec.kind, node_flags::FLOW, 0, &children)?)
    }
}

pub(super) fn replace_raw_node(
    tree: &mut CstTree,
    adapter: JsonCstAdapter,
    val_nid: NodeId,
    raw: &str,
) -> Result<(), EditError> {
    let parsed = adapter.validate_raw_value(raw)?;
    let (parent, child_idx, lead, trail) = node_replacement_slot(tree, val_nid)?;
    let mut ed = BatchEditor::new(tree);
    let imp = import_raw_value_node(&mut ed, &parsed, lead, trail)?;
    ed.replace_subtree(parent, child_idx, ChildId::node(imp)?);
    ed.commit()?;
    Ok(())
}

pub(super) fn node_replacement_slot(
    tree: &CstTree,
    val_nid: NodeId,
) -> Result<(NodeId, usize, Vec<TriviaPiece>, Vec<TriviaPiece>), EditError> {
    let parent = NodeId(tree.node(val_nid).ok_or(EditError::InvalidTarget)?.parent);
    if parent.is_none() {
        return Err(EditError::InvalidTarget);
    }
    let cid = ChildId::node(val_nid)?;
    let idx = tree
        .children_of(parent)
        .iter()
        .position(|&c| c == cid)
        .ok_or(EditError::InvalidTarget)?;
    Ok((
        parent,
        idx,
        tree.first_token(val_nid)
            .map(|t| tree.leading_trivia(t).to_vec())
            .unwrap_or_default(),
        tree.last_token(val_nid)
            .map(|t| tree.trailing_trivia(t).to_vec())
            .unwrap_or_default(),
    ))
}

fn import_raw_value_node(
    ed: &mut BatchEditor<'_>,
    parsed: &CstTree,
    mut lead: Vec<TriviaPiece>,
    trail: Vec<TriviaPiece>,
) -> Result<NodeId, EditError> {
    let src_val = root_value_node(parsed).ok_or(EditError::SyntaxError)?;
    if let Some(ft) = parsed.first_token(src_val)
        && parsed
            .leading_trivia(ft)
            .iter()
            .any(|p| p.kind().is_comment())
    {
        lead.extend(clone_trivia(ed, parsed, parsed.leading_trivia(ft))?);
    }
    let mut merged_trail = Vec::new();
    for tr in [
        parsed
            .last_token(src_val)
            .map(|t| parsed.trailing_trivia(t)),
        parsed
            .children_of(parsed.root())
            .last()
            .and_then(|c| c.as_token())
            .map(|t| parsed.leading_trivia(t)),
    ]
    .into_iter()
    .flatten()
    {
        if tr.iter().any(|p| p.kind().is_comment()) {
            merged_trail.extend(clone_trivia(ed, parsed, tr)?);
        }
    }
    merged_trail.extend(trail);
    clone_subtree(ed, Some(parsed), src_val, None, &lead, &merged_trail)
}

pub(super) fn collect_trivia_bytes(
    tree: &CstTree,
    pieces: &[TriviaPiece],
    out: &mut Vec<(TriviaKind, Vec<u8>)>,
) {
    out.extend(
        pieces
            .iter()
            .map(|&p| (p.kind(), tree.trivia_bytes(p).to_vec())),
    );
}

pub(super) fn import_raw_entry(
    ed: &mut BatchEditor<'_>,
    adapter: JsonCstAdapter,
    ctx: &BuildCtx,
    is_object: bool,
    raw: &str,
) -> Result<NodeId, EditError> {
    let wrapped = if is_object {
        format!("{{{raw}\n}}")
    } else {
        format!("[{raw}\n]")
    };
    let parsed = adapter.validate_raw_value(&wrapped)?;
    let ro = root_value_node(&parsed).ok_or(EditError::SyntaxError)?;
    let mi = DelimitedFlow::item_indices(&parsed, ro);
    if mi.len() != 1 {
        return Err(EditError::SyntaxError);
    }
    let entry_nid = parsed.children_of(ro)[mi[0]]
        .as_node()
        .ok_or(EditError::SyntaxError)?;
    let skip_comma = DelimitedFlow::item_comma_token(&parsed, entry_nid);

    let (mut raw_lead, mut raw_trail) = (Vec::new(), Vec::new());
    if let Some(ot) = parsed.children_of(ro).first().and_then(|c| c.as_token()) {
        collect_trivia_bytes(&parsed, parsed.trailing_trivia(ot), &mut raw_lead);
    }
    if let Some(ft) = parsed.first_token(entry_nid) {
        collect_trivia_bytes(&parsed, parsed.leading_trivia(ft), &mut raw_lead);
    }
    if let Some(last) = pre_comma_last_token(&parsed, entry_nid, skip_comma) {
        collect_trivia_bytes(&parsed, parsed.trailing_trivia(last), &mut raw_trail);
    }
    if let Some(comma) = skip_comma {
        collect_trivia_bytes(&parsed, parsed.trailing_trivia(comma), &mut raw_trail);
    }
    if let Some(ct) = parsed.children_of(ro).last().and_then(|c| c.as_token()) {
        collect_trivia_bytes(&parsed, parsed.leading_trivia(ct), &mut raw_trail);
    }
    let (lead, trail) = build_entry_outer_trivia(
        ed,
        &raw_lead,
        &raw_trail,
        ctx.multiline,
        &ctx.indent,
        ctx.nl,
    )?;
    clone_subtree(ed, Some(&parsed), entry_nid, skip_comma, &lead, &trail)
}

pub(super) fn build_entry_outer_trivia(
    ed: &mut BatchEditor<'_>,
    raw_lead: &[(TriviaKind, Vec<u8>)],
    raw_trail: &[(TriviaKind, Vec<u8>)],
    multiline: bool,
    indent: &[u8],
    nl: &[u8],
) -> Result<(Vec<TriviaPiece>, Vec<TriviaPiece>), EditError> {
    let mut lead = Vec::new();
    if raw_lead.iter().any(|(k, _)| k.is_comment()) {
        if !multiline {
            for (idx, (k, b)) in raw_lead.iter().filter(|(k, _)| k.is_comment()).enumerate() {
                if idx > 0 {
                    lead.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
                }
                push_inline_comment_piece(ed, *k, b, &mut lead)?;
            }
            if !lead.is_empty() {
                lead.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
            }
        } else {
            let mut at_start = true;
            for (k, b) in raw_lead {
                if *k == TriviaKind::Newline {
                    lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    at_start = true;
                } else if k.is_horizontal_ws() {
                    if !at_start {
                        lead.push(ed.make_synth_trivia(*k, b)?);
                    }
                } else {
                    if at_start {
                        push_indent_trivia(ed, indent, &mut lead)?;
                        at_start = false;
                    }
                    lead.push(ed.make_synth_trivia(*k, b)?);
                }
            }
            if at_start {
                push_indent_trivia(ed, indent, &mut lead)?;
            } else if lead
                .last()
                .is_some_and(|p| p.kind() == TriviaKind::LineComment)
            {
                lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                push_indent_trivia(ed, indent, &mut lead)?;
            } else if !lead.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
                lead.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
            }
        }
    } else if multiline {
        push_indent_trivia(ed, indent, &mut lead)?;
    }

    let mut trail = Vec::new();
    let first_nl = raw_trail
        .iter()
        .position(|(k, _)| *k == TriviaKind::Newline)
        .unwrap_or(raw_trail.len());
    for (k, b) in raw_trail[..first_nl].iter().filter(|(k, _)| k.is_comment()) {
        trail.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
        if multiline {
            trail.push(ed.make_synth_trivia(*k, b)?);
        } else {
            push_inline_comment_piece(ed, *k, b, &mut trail)?;
        }
    }
    if multiline {
        trail.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
    }
    Ok((lead, trail))
}

pub(super) fn format_key_token(
    adapter: JsonCstAdapter,
    key: &str,
    style: KeyStyle,
) -> (TokenKind, u8, Vec<u8>) {
    let mut b = Vec::with_capacity(key.len() + 2);
    adapter.format_key_styled(key, style, &mut b);
    let (k, f) = if b.starts_with(b"\"") {
        (TokenKind::STRING, token_flags::DOUBLE_QUOTED)
    } else if b.starts_with(b"'") {
        (TokenKind::STRING, token_flags::SINGLE_QUOTED)
    } else {
        (TokenKind::IDENT, 0)
    };
    (k, f, b)
}

pub(super) fn format_scalar_spec(
    adapter: JsonCstAdapter,
    value: &ValueSpec,
    existing_tok: Option<&CstToken>,
    existing_bytes: Option<&[u8]>,
    default_quote: QuoteStyle,
) -> Result<(TokenKind, u8, Vec<u8>), EditError> {
    let mut out = Vec::new();
    match value {
        ValueSpec::Null => Ok((TokenKind::NULL, 0, b"null".to_vec())),
        ValueSpec::Bool(b) => Ok((
            TokenKind::BOOL,
            0,
            if *b {
                b"true".as_slice()
            } else {
                b"false".as_slice()
            }
            .to_vec(),
        )),
        ValueSpec::Int(v) => {
            adapter.format_i64(*v, existing_bytes, &mut out);
            Ok((TokenKind::NUMBER, 0, out))
        }
        ValueSpec::Float(v) => {
            adapter.format_f64(*v, &mut out)?;
            Ok((TokenKind::NUMBER, 0, out))
        }
        ValueSpec::String(s) => {
            let q = if adapter.dialect() == JsonDialect::Json5 {
                existing_tok.map_or(default_quote, |t| {
                    if t.has_flag(token_flags::SINGLE_QUOTED) {
                        QuoteStyle::Single
                    } else if t.has_flag(token_flags::DOUBLE_QUOTED) {
                        QuoteStyle::Double
                    } else {
                        default_quote
                    }
                })
            } else {
                QuoteStyle::Double
            };
            format_quoted_string(s, q, &mut out);
            let fl = if q == QuoteStyle::Single {
                token_flags::SINGLE_QUOTED
            } else {
                token_flags::DOUBLE_QUOTED
            };
            Ok((TokenKind::STRING, fl, out))
        }
        _ => Err(EditError::InvalidTarget),
    }
}
