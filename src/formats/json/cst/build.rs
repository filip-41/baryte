//! Style-inheriting JSON / JSONC / JSON5 CST value builder, raw fragment importer, and
//! append-only subtree cloner.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::format::push_inline_comment_piece;
use super::parse::is_valid_json5_ident;
use super::{JsonCstAdapter, JsonDialect, KeyStyle, root_value_node};
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, clone_trivia, detect_newline_with_ancestors, format_int_with_radix,
    format_quoted_string, has_comment, node_outer_trivia, node_parent_and_slot,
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
        let c = if tree
            .kind_of(parent)
            .is_some_and(SyntaxKind::is_entry_or_item)
        {
            tree.parent_of(parent)
        } else {
            parent
        };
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
            tr.push(self.ed.nl(self.ctx.nl)?);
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
        let ct = self.ed.synth_punct(b":", &[], &ctr)?;
        let vn = self.build_value(value, Vec::new(), trail)?;
        Ok(self.ed.alloc_synth_node(
            SyntaxKind::MEMBER,
            node_flags::FLOW,
            0,
            &[ChildId::token(kt)?, ct, ChildId::node(vn)?],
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
                SyntaxKind::ARRAY,
                b"[",
                b"]",
                elems.len(),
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
                SyntaxKind::OBJECT,
                b"{",
                b"}",
                members.len(),
                lead,
                trail,
                |vb, i, l, t| {
                    let mn = vb.build_member(&members[i].0, &members[i].1, l, t)?;
                    if i + 1 < members.len() {
                        let ct = ChildId::token(vb.sep_comma()?)?;
                        vb.ed.push_child(mn, ct);
                    }
                    Ok(mn)
                },
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_container<F>(
        &mut self,
        kind: SyntaxKind,
        open: &[u8],
        close: &[u8],
        len: usize,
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
        if self.ctx.multiline && len > 0 {
            open_tr.push(self.ed.nl(self.ctx.nl)?);
            push_indent_trivia(self.ed, &self.ctx.indent, &mut close_lead)?;
        }
        let mut children = Vec::with_capacity(len + 2);
        children.push(self.ed.synth_punct(open, &lead, &open_tr)?);
        let child_ctx = self.ctx.nested();
        for i in 0..len {
            let (mut il, mut it) = (Vec::new(), Vec::new());
            if child_ctx.multiline {
                push_indent_trivia(self.ed, &child_ctx.indent, &mut il)?;
                if i + 1 == len {
                    it.push(self.ed.nl(child_ctx.nl)?);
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
        children.push(self.ed.synth_punct(close, &close_lead, &trail)?);
        Ok(self
            .ed
            .alloc_synth_node(kind, node_flags::FLOW, 0, &children)?)
    }
}

pub(super) fn replace_raw_node(
    tree: &mut CstTree,
    adapter: JsonCstAdapter,
    val_nid: NodeId,
    raw: &str,
) -> Result<(), EditError> {
    let parsed = adapter.validate_raw_value(raw)?;
    let (parent, child_idx) = node_parent_and_slot(tree, val_nid)?;
    let (lead, trail) = node_outer_trivia(tree, val_nid);
    let mut ed = BatchEditor::new(tree);
    let imp = import_raw_value_node(&mut ed, &parsed, lead, trail)?;
    ed.replace_subtree(parent, child_idx, ChildId::node(imp)?);
    ed.commit()?;
    Ok(())
}

fn import_raw_value_node(
    ed: &mut BatchEditor<'_>,
    parsed: &CstTree,
    mut lead: Vec<TriviaPiece>,
    trail: Vec<TriviaPiece>,
) -> Result<NodeId, EditError> {
    let src_val = root_value_node(parsed).ok_or(EditError::SyntaxError)?;
    if let Some(ft) = parsed.first_token(src_val)
        && has_comment(parsed.leading_trivia(ft))
    {
        lead.extend(clone_trivia(ed, parsed, parsed.leading_trivia(ft))?);
    }
    let mut merged_trail = Vec::new();
    for tr in [
        parsed
            .last_token(src_val)
            .map(|t| parsed.trailing_trivia(t)),
        parsed
            .last_child_token(parsed.root())
            .map(|t| parsed.leading_trivia(t)),
    ]
    .into_iter()
    .flatten()
    {
        if has_comment(tr) {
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
    for tok in [
        pre_comma_last_token(&parsed, entry_nid, skip_comma),
        skip_comma,
    ]
    .into_iter()
    .flatten()
    {
        collect_trivia_bytes(&parsed, parsed.trailing_trivia(tok), &mut raw_trail);
    }
    if let Some(ct) = parsed.last_child_token(ro) {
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
                    lead.push(ed.sp()?);
                }
                push_inline_comment_piece(ed, *k, b, &mut lead)?;
            }
            if !lead.is_empty() {
                lead.push(ed.sp()?);
            }
        } else {
            let mut at_start = true;
            for (k, b) in raw_lead {
                if *k == TriviaKind::Newline {
                    lead.push(ed.nl(nl)?);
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
                lead.push(ed.nl(nl)?);
                push_indent_trivia(ed, indent, &mut lead)?;
            } else if !lead.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
                lead.push(ed.sp()?);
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
        trail.push(ed.sp()?);
        if multiline {
            trail.push(ed.make_synth_trivia(*k, b)?);
        } else {
            push_inline_comment_piece(ed, *k, b, &mut trail)?;
        }
    }
    if multiline {
        trail.push(ed.nl(nl)?);
    }
    Ok((lead, trail))
}

pub(super) fn format_key_token(
    adapter: JsonCstAdapter,
    key: &str,
    style: KeyStyle,
) -> (TokenKind, u8, Vec<u8>) {
    let mut b = Vec::with_capacity(key.len() + 2);
    if adapter.dialect() == JsonDialect::Json5 {
        if style == KeyStyle::Unquoted && is_valid_json5_ident(key) {
            return (TokenKind::IDENT, 0, key.as_bytes().to_vec());
        }
        if style == KeyStyle::Single {
            format_quoted_string(key, QuoteStyle::Single, &mut b);
            return (TokenKind::STRING, token_flags::SINGLE_QUOTED, b);
        }
    }
    format_quoted_string(key, QuoteStyle::Double, &mut b);
    (TokenKind::STRING, token_flags::DOUBLE_QUOTED, b)
}

pub(super) fn format_scalar_spec(
    adapter: JsonCstAdapter,
    value: &ValueSpec,
    existing_tok: Option<&CstToken>,
    existing_bytes: Option<&[u8]>,
    default_quote: QuoteStyle,
) -> Result<(TokenKind, u8, Vec<u8>), EditError> {
    let is_json5 = adapter.dialect() == JsonDialect::Json5;
    match value {
        ValueSpec::Null => Ok((TokenKind::NULL, 0, b"null".to_vec())),
        ValueSpec::Bool(b) => Ok((
            TokenKind::BOOL,
            0,
            (if *b { b"true".as_slice() } else { b"false" }).to_vec(),
        )),
        ValueSpec::Int(v) => Ok((
            TokenKind::NUMBER,
            0,
            format_int_with_radix(
                *v,
                is_json5.then_some(existing_bytes).flatten(),
                is_json5,
                false,
            ),
        )),
        ValueSpec::Float(v) => {
            let bytes = if v.is_finite() {
                format!("{v}").into_bytes()
            } else if !is_json5 {
                return Err(EditError::UnspellableValue);
            } else if v.is_nan() {
                b"NaN".to_vec()
            } else if v.is_sign_negative() {
                b"-Infinity".to_vec()
            } else {
                b"Infinity".to_vec()
            };
            Ok((TokenKind::NUMBER, 0, bytes))
        }
        ValueSpec::String(s) => {
            let q = if is_json5 {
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
            let mut out = Vec::with_capacity(s.len() + 2);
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
