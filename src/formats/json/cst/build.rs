//! Style-inheriting JSON / JSONC / JSON5 CST value builder, raw fragment importer, and
//! append-only subtree cloner.

#![forbid(unsafe_code)]

use alloc::{format, vec, vec::Vec};

use super::format::push_inline_comment_piece;
use super::parse::is_valid_json5_ident;
use super::{JsonCstAdapter, JsonDialect, KeyStyle, root_value_node};
use crate::model::cst::driver::ValueSpec as VS;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, clone_trivia, detect_newline_with_ancestors, format_int_with_radix,
    format_quoted_string, has_comment, node_outer_trivia, node_parent_and_slot,
    pre_comma_last_token, push_indent_trivia,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE, QuoteStyle};
use crate::model::cst::tree::{
    ChildId, CstToken, CstTree, NodeId, TriviaKind as TrK, TriviaPiece, node_flags as NF,
    token_flags as TF,
};
use crate::model::cst::trivia::{is_multiline_interior, leading_indent_bytes};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};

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
        let c = if tree.kind_of(parent).is_some_and(SK::is_entry_or_item) {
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

impl<'a, 't> ValueBuilder<'a, 't> {
    pub(super) fn new(ed: &'a mut BatchEditor<'t>, adapter: JsonCstAdapter, ctx: BuildCtx) -> Self {
        Self {
            ed,
            adapter,
            ctx,
            depth: 0,
        }
    }

    fn sep_comma(&mut self) -> Result<ChildId, EE> {
        let mut tr = Vec::new();
        if self.ctx.multiline {
            tr.push(self.ed.nl(self.ctx.nl)?);
        } else {
            push_indent_trivia(self.ed, &self.ctx.comma_ws, &mut tr)?;
        }
        Ok(self.ed.synth_punct(b",", &[], &tr)?)
    }

    pub(super) fn build_member(
        &mut self,
        key: &str,
        value: &VS,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
        comma: Option<ChildId>,
    ) -> Result<NodeId, EE> {
        let (kk, kf, kb) = format_key_token(self.adapter, key, self.ctx.key_style);
        let kt = self.ed.synth_tok(kk, kf, &kb, &lead, &[])?;
        let mut ctr = Vec::new();
        push_indent_trivia(self.ed, &self.ctx.colon_ws, &mut ctr)?;
        let ct = self.ed.synth_punct(b":", &[], &ctr)?;
        let vn = self.build_value(value, Vec::new(), trail)?;
        let mut kids = vec![kt, ct, ChildId::node(vn)?];
        kids.extend(comma);
        Ok(self.ed.alloc_synth_node(SK::MEMBER, NF::FLOW, 0, &kids)?)
    }

    pub(super) fn build_value(
        &mut self,
        value: &VS,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
    ) -> Result<NodeId, EE> {
        if self.depth >= MAX_BUILD_DEPTH {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        match value {
            VS::Null | VS::Bool(_) | VS::Int(_) | VS::Float(_) | VS::String(_) => {
                let (k, f, b) =
                    format_scalar_spec(self.adapter, value, None, None, self.ctx.val_quote)?;
                let tok = self.ed.synth_tok(k, f, &b, &lead, &trail)?;
                Ok(self.ed.alloc_synth_node(SK::SCALAR, NF::FLOW, 0, &[tok])?)
            }
            VS::Raw(raw) => {
                let parsed = self.adapter.validate_raw_value(raw)?;
                import_raw_value_node(
                    self.ed,
                    &parsed,
                    lead,
                    trail,
                    self.ctx.multiline,
                    self.ctx.nl,
                    false,
                )
            }
            VS::Array(elems) => self.build_container(
                SK::ARRAY,
                b"[",
                b"]",
                elems.len(),
                lead,
                trail,
                |vb, i, l, t, c| {
                    let vn = vb.build_value(&elems[i], l, t)?;
                    let mut kids = vec![ChildId::node(vn)?];
                    kids.extend(c);
                    Ok(vb.ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &kids)?)
                },
            ),
            VS::Object(members) => self.build_container(
                SK::OBJECT,
                b"{",
                b"}",
                members.len(),
                lead,
                trail,
                |vb, i, l, t, c| vb.build_member(&members[i].0, &members[i].1, l, t, c),
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_container<F>(
        &mut self,
        kind: SK,
        open: &[u8],
        close: &[u8],
        len: usize,
        lead: Vec<TriviaPiece>,
        trail: Vec<TriviaPiece>,
        mut item_fn: F,
    ) -> Result<NodeId, EE>
    where
        F: FnMut(
            &mut ValueBuilder<'_, '_>,
            usize,
            Vec<TriviaPiece>,
            Vec<TriviaPiece>,
            Option<ChildId>,
        ) -> Result<NodeId, EE>,
    {
        let (mut open_tr, mut close_lead) = (Vec::new(), Vec::new());
        if self.ctx.multiline && len > 0 {
            open_tr.push(self.ed.nl(self.ctx.nl)?);
            push_indent_trivia(self.ed, &self.ctx.indent, &mut close_lead)?;
        }
        let mut children = Vec::with_capacity(len + 2);
        children.push(self.ed.synth_punct(open, &lead, &open_tr)?);
        let nested = self.ctx.nested();
        let parent_ctx = core::mem::replace(&mut self.ctx, nested);
        self.depth += 1;
        let res = (|| -> Result<(), EE> {
            for i in 0..len {
                let (mut il, mut it) = (Vec::new(), Vec::new());
                if self.ctx.multiline {
                    push_indent_trivia(self.ed, &self.ctx.indent, &mut il)?;
                    if i + 1 == len {
                        it.push(self.ed.nl(self.ctx.nl)?);
                    }
                }
                let comma = if i + 1 < len {
                    Some(self.sep_comma()?)
                } else {
                    None
                };
                children.push(ChildId::node(item_fn(self, i, il, it, comma)?)?);
            }
            Ok(())
        })();
        self.depth -= 1;
        self.ctx = parent_ctx;
        res?;
        children.push(self.ed.synth_punct(close, &close_lead, &trail)?);
        Ok(self.ed.alloc_synth_node(kind, NF::FLOW, 0, &children)?)
    }
}

pub(super) fn replace_raw_node(
    tree: &mut CstTree,
    adapter: JsonCstAdapter,
    val_nid: NodeId,
    raw: &str,
) -> Result<(), EE> {
    let parsed = adapter.validate_raw_value(raw)?;
    let (parent, child_idx) = node_parent_and_slot(tree, val_nid)?;
    let is_root = !tree.kind_of(parent).is_some_and(SK::is_entry_or_item);
    let container = if is_root {
        parent
    } else {
        tree.parent_of(parent)
    };
    let (multiline, nl) = (
        is_multiline_interior(tree, container),
        detect_newline_with_ancestors(tree, parent),
    );
    let (lead, trail) = node_outer_trivia(tree, val_nid);
    BatchEditor::run(tree, |ed| {
        let imp = import_raw_value_node(ed, &parsed, lead, trail, multiline, nl, is_root)?;
        ed.replace_subtree(parent, child_idx, ChildId::node(imp)?);
        Ok(())
    })
}

fn import_raw_value_node(
    ed: &mut BatchEditor<'_>,
    parsed: &CstTree,
    mut lead: Vec<TriviaPiece>,
    trail: Vec<TriviaPiece>,
    multiline: bool,
    nl: &[u8],
    is_root: bool,
) -> Result<NodeId, EE> {
    let src_val = root_value_node(parsed).ok_or(EE::SyntaxError)?;
    if let Some(ft) = parsed.first_token(src_val)
        && has_comment(parsed.leading_trivia(ft))
    {
        lead.extend(clone_trivia(ed, parsed, parsed.leading_trivia(ft))?);
    }
    let mut raw_trail: Vec<TriviaPiece> = Vec::new();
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
            raw_trail.extend_from_slice(tr);
        }
    }
    let last_sig = raw_trail.iter().rposition(|p| !p.kind().is_horizontal_ws());
    let needs_lc_guard = last_sig.is_some_and(|i| raw_trail[i].kind() == TrK::LineComment)
        && (!is_root || !trail.is_empty())
        && !trail.first().is_some_and(|p| p.kind() == TrK::Newline);

    let mut merged_trail = Vec::new();
    if needs_lc_guard {
        let idx = last_sig.unwrap();
        merged_trail.extend(clone_trivia(ed, parsed, &raw_trail[..idx])?);
        let lc_bytes = parsed.trivia_bytes(raw_trail[idx]);
        match push_inline_comment_piece(ed, TrK::LineComment, lc_bytes, &mut merged_trail) {
            Ok(()) => merged_trail.extend(clone_trivia(ed, parsed, &raw_trail[idx + 1..])?),
            Err(EE::LayoutConflict) if multiline => {
                merged_trail.push(ed.make_synth_trivia(TrK::LineComment, lc_bytes)?);
                merged_trail.push(ed.nl(nl)?);
            }
            Err(e) => return Err(e),
        }
    } else {
        merged_trail.extend(clone_trivia(ed, parsed, &raw_trail)?);
    }
    merged_trail.extend(trail);
    clone_subtree(ed, Some(parsed), src_val, None, &lead, &merged_trail)
}

pub(super) fn collect_trivia_bytes(
    tree: &CstTree,
    pieces: &[TriviaPiece],
    out: &mut Vec<(TrK, Vec<u8>)>,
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
) -> Result<NodeId, EE> {
    let wrapped = if is_object {
        format!("{{{raw}\n}}")
    } else {
        format!("[{raw}\n]")
    };
    let parsed = adapter.validate_raw_value(&wrapped)?;
    let ro = root_value_node(&parsed).ok_or(EE::SyntaxError)?;
    let mi = DF::item_indices(&parsed, ro);
    if mi.len() != 1 {
        return Err(EE::SyntaxError);
    }
    let entry_nid = parsed.child_node(ro, mi[0]).ok_or(EE::SyntaxError)?;
    let skip_comma = DF::item_comma_token(&parsed, entry_nid);

    let (mut raw_lead, mut raw_trail) = (Vec::new(), Vec::new());
    if let Some(ot) = parsed.child_tok(ro, 0) {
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
    raw_lead: &[(TrK, Vec<u8>)],
    raw_trail: &[(TrK, Vec<u8>)],
    multiline: bool,
    indent: &[u8],
    nl: &[u8],
) -> Result<(Vec<TriviaPiece>, Vec<TriviaPiece>), EE> {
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
                if *k == TrK::Newline {
                    lead.push(ed.nl(nl)?);
                    at_start = true;
                } else if !k.is_horizontal_ws() || !at_start {
                    if at_start {
                        push_indent_trivia(ed, indent, &mut lead)?;
                        at_start = false;
                    }
                    lead.push(ed.make_synth_trivia(*k, b)?);
                }
            }
            if lead.last().is_some_and(|p| p.kind() == TrK::LineComment) {
                lead.push(ed.nl(nl)?);
                at_start = true;
            }
            if at_start {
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
        .position(|(k, _)| *k == TrK::Newline)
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
) -> (TK, u8, Vec<u8>) {
    let mut b = Vec::with_capacity(key.len() + 2);
    if adapter.dialect() == JsonDialect::Json5 {
        if style == KeyStyle::Unquoted && is_valid_json5_ident(key) {
            return (TK::IDENT, 0, key.as_bytes().to_vec());
        }
        if style == KeyStyle::Single {
            format_quoted_string(key, QuoteStyle::Single, &mut b);
            return (TK::STRING, TF::SINGLE_QUOTED, b);
        }
    }
    format_quoted_string(key, QuoteStyle::Double, &mut b);
    (TK::STRING, TF::DOUBLE_QUOTED, b)
}

pub(super) fn format_scalar_spec(
    adapter: JsonCstAdapter,
    value: &VS,
    existing_tok: Option<&CstToken>,
    existing_bytes: Option<&[u8]>,
    default_quote: QuoteStyle,
) -> Result<(TK, u8, Vec<u8>), EE> {
    let is_json5 = adapter.dialect() == JsonDialect::Json5;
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
            format_int_with_radix(
                *v,
                is_json5.then_some(existing_bytes).flatten(),
                is_json5,
                false,
            ),
        )),
        VS::Float(v) => Ok((
            TK::NUMBER,
            0,
            match (v.is_finite(), is_json5, v.is_nan(), v.is_sign_negative()) {
                (true, _, _, _) => format!("{v}").into_bytes(),
                (false, false, _, _) => return Err(EE::UnspellableValue),
                (false, true, true, _) => b"NaN".to_vec(),
                (false, true, false, true) => b"-Infinity".to_vec(),
                (false, true, false, false) => b"Infinity".to_vec(),
            },
        )),
        VS::String(s) => {
            let q = match (is_json5, existing_tok) {
                (false, _) => QuoteStyle::Double,
                (true, Some(t)) if t.has_flag(TF::SINGLE_QUOTED) => QuoteStyle::Single,
                (true, Some(t)) if t.has_flag(TF::DOUBLE_QUOTED) => QuoteStyle::Double,
                (true, _) => default_quote,
            };
            let mut out = Vec::with_capacity(s.len() + 2);
            format_quoted_string(s, q, &mut out);
            let fl = if q == QuoteStyle::Single {
                TF::SINGLE_QUOTED
            } else {
                TF::DOUBLE_QUOTED
            };
            Ok((TK::STRING, fl, out))
        }
        _ => Err(EE::InvalidTarget),
    }
}
