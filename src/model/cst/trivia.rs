//! Trivia policies, 4-zone comment ownership classification, and interior-only layout queries.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::TokenKind;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::push_indent_trivia;
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece};

/// Controls how item-leading comments (Zone 2) behave when their owning item is deleted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CommentPolicy {
    /// Delete all leading comments owned by the deleted item.
    DeleteAttached,
    /// Delete directly attached comments (`< 2` newlines) while hoisting detached comments
    /// (`>= 2` newlines) onto the next sibling or closing token.
    #[default]
    PreserveDetached,
}

/// Classification of an item's leading trivia (Zone 2) into detached prefix and attached suffix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LeadingSplit {
    /// Slice boundary: `leading[..detached_end]` is detached; `leading[detached_end..]` is attached.
    pub detached_end: usize,
    /// `true` if `leading[..detached_end]` contains at least one comment.
    pub has_detached_comment: bool,
    /// `true` if `leading[detached_end..]` contains at least one comment.
    pub has_attached_comment: bool,
}

/// Classification of a token's trailing trivia (Zone 3) for separator splicing and deletion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrailingSplit {
    /// Index in `trailing` where a comma/separator splices (before any Zone 3 inline comment).
    pub splice_point: usize,
    /// Index of the first same-line comment piece, if any.
    pub inline_comment_start: Option<usize>,
    /// Index of the first [`TriviaKind::Newline`], or `trailing.len()`.
    pub first_newline: usize,
}

impl TrailingSplit {
    /// Returns `true` if a same-line inline comment (Zone 3) is present.
    #[inline]
    #[must_use]
    pub(crate) const fn has_inline_comment(self) -> bool {
        self.inline_comment_start.is_some()
    }
}

/// Classifies an item's leading trivia (Zone 2) using blank-line (`>= 2` newlines) separation.
#[must_use]
pub(crate) fn classify_item_leading(leading: &[TriviaPiece]) -> LeadingSplit {
    let (mut detached_end, mut nl_run) = (0usize, 0usize);
    for (idx, piece) in leading.iter().enumerate() {
        match piece.kind() {
            TriviaKind::Newline => {
                nl_run += 1;
                if nl_run >= 2 {
                    detached_end = idx + 1;
                }
            }
            TriviaKind::Space | TriviaKind::Tab | TriviaKind::Indent => {}
            _ => nl_run = 0,
        }
    }
    let has_detached_comment = leading[..detached_end]
        .iter()
        .any(|p| p.kind().is_comment());
    let has_attached_comment = leading[detached_end..]
        .iter()
        .any(|p| p.kind().is_comment());
    LeadingSplit {
        detached_end: if has_detached_comment {
            detached_end
        } else {
            0
        },
        has_detached_comment,
        has_attached_comment,
    }
}

/// Classifies a token's trailing trivia for Zone 3 inline comments and separator splicing.
#[must_use]
pub(crate) fn classify_inline_trailing(trailing: &[TriviaPiece]) -> TrailingSplit {
    let first_newline = trailing
        .iter()
        .position(|p| p.kind() == TriviaKind::Newline)
        .unwrap_or(trailing.len());
    let inline_comment_start = trailing[..first_newline]
        .iter()
        .position(|p| p.kind().is_comment());
    TrailingSplit {
        splice_point: 0,
        inline_comment_start,
        first_newline,
    }
}

macro_rules! trivia_fns {
    ($($(#[$m:meta])* $vis:vis fn $name:ident($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$(
        $(#[$m])* #[inline] #[must_use] $vis fn $name($($a: $t),*) -> $r { $b }
    )*};
}

trivia_fns!(
    /// Zone 1 (Banner) trivia pinned to the container's opening delimiter token.
    #[cfg(test)] pub(crate) fn banner_trivia(tree: &CstTree, container: NodeId) -> &[TriviaPiece] = tree.children_of(container).first().and_then(|c| c.as_token()).map_or(&[], |t| tree.trailing_trivia(t));
    /// Zone 4 (Footer) trivia pinned to the container's closing delimiter token.
    #[cfg(test)] pub(crate) fn footer_trivia(tree: &CstTree, container: NodeId) -> &[TriviaPiece] = tree.last_child_token(container).map_or(&[], |t| tree.leading_trivia(t));
    /// Leading indentation bytes immediately preceding `node` on its starting line.
    pub(crate) fn leading_indent_bytes(tree: &CstTree, node: NodeId) -> Vec<u8> = tree.first_token(node).map_or_else(Vec::new, |t| extract_line_indent(tree, tree.leading_trivia(t)));
    /// Returns `true` if `container` contains any newline strictly inside its interior.
    pub(crate) fn is_multiline_interior(tree: &CstTree, container: NodeId) -> bool = find_interior_nl(tree, container, true).is_some();
    /// Detects the line-ending style (`b"\r\n"` vs `b"\n"`) strictly from interior tokens/trivia of `container`.
    pub(crate) fn detect_newline_style_opt(tree: &CstTree, container: NodeId) -> Option<&'static [u8]> = find_interior_nl(tree, container, false);
    /// Detects the line-ending style (`b"\r\n"` vs `b"\n"`) strictly from interior tokens/trivia of `container` (defaults to `b"\n"`).
    pub(crate) fn detect_newline_style(tree: &CstTree, container: NodeId) -> &'static [u8] = detect_newline_style_opt(tree, container).unwrap_or(b"\n");
    fn find_newline_in_bytes(bytes: &[u8]) -> Option<&'static [u8]> = bytes.iter().position(|&b| b == b'\n').map(|p| if p > 0 && bytes[p - 1] == b'\r' { b"\r\n".as_slice() } else { b"\n".as_slice() });
    fn leading_starts_at_line_start(leading: &[TriviaPiece], prev_had_nl: bool) -> bool = leading.iter().rev().find(|p| !p.kind().is_horizontal_ws()).map_or(prev_had_nl, |p| p.kind() == TriviaKind::Newline);
    pub(crate) fn token_ends_with_nl(tree: &CstTree, tid: TokenId, check_trail: bool) -> bool = (check_trail && tree.trailing_trivia(tid).iter().rev().find(|p| !p.kind().is_horizontal_ws()).is_some_and(|p| p.kind() == TriviaKind::Newline)) || tree.is_tok_kind(tid, TokenKind::NEWLINE) || matches!(tree.token_bytes(tid).last(), Some(b'\n' | b'\r'));
    fn has_any_line_break(s: &str) -> bool = s.contains(['\n', '\r', '\u{2028}', '\u{2029}']);
);

/// Extracts the indentation bytes from the final line of a leading trivia slice.
#[must_use]
pub(crate) fn extract_line_indent(tree: &CstTree, leading: &[TriviaPiece]) -> Vec<u8> {
    let mut indent = Vec::new();
    for &p in leading {
        if p.kind().is_horizontal_ws() {
            indent.extend_from_slice(tree.trivia_bytes(p));
        } else {
            indent.clear();
        }
    }
    indent
}

fn visit_interior_tokens<F: FnMut(TokenId, bool, bool) -> bool>(
    tree: &CstTree,
    container: NodeId,
    mut f: F,
) {
    let Ok(root_child) = ChildId::node(container) else {
        return;
    };
    let (first_tok, last_tok) = (tree.first_token(container), tree.last_token(container));
    let mut stack = vec![root_child];
    while let Some(cur) = stack.pop() {
        if let Some(tid) = cur.as_token() {
            if !f(tid, Some(tid) != first_tok, Some(tid) != last_tok) {
                return;
            }
        } else if let Some(nid) = cur.as_node() {
            stack.extend(tree.children_of(nid).iter().rev().copied());
        }
    }
}

fn find_newline_slice(tree: &CstTree, trivia: &[TriviaPiece]) -> Option<&'static [u8]> {
    for &p in trivia {
        if p.kind() == TriviaKind::Newline {
            return Some(if tree.trivia_bytes(p) == b"\r\n" {
                b"\r\n"
            } else {
                b"\n"
            });
        }
        if p.kind() == TriviaKind::BlockComment
            && let Some(nl) = find_newline_in_bytes(tree.trivia_bytes(p))
        {
            return Some(nl);
        }
    }
    None
}

fn find_interior_nl(
    tree: &CstTree,
    container: NodeId,
    count_nl_tok: bool,
) -> Option<&'static [u8]> {
    let mut found = None;
    visit_interior_tokens(tree, container, |tid, lead, trail| {
        found = (lead
            .then(|| find_newline_slice(tree, tree.leading_trivia(tid)))
            .flatten())
        .or_else(|| {
            trail
                .then(|| find_newline_slice(tree, tree.trailing_trivia(tid)))
                .flatten()
        })
        .or_else(|| find_newline_in_bytes(tree.token_bytes(tid)))
        .or_else(|| {
            (count_nl_tok && tree.is_tok_kind(tid, TokenKind::NEWLINE)).then_some(b"\n".as_slice())
        });
        found.is_none()
    });
    found
}

/// Detects the indentation prefix used by interior children of `container`.
#[must_use]
pub(crate) fn detect_indent(tree: &CstTree, container: NodeId) -> Option<Vec<u8>> {
    let (first_tok, last_tok) = (tree.first_token(container), tree.last_token(container));
    let indent_at = |tid: TokenId, prev_nl: bool| -> Option<Vec<u8>> {
        let leading = tree.leading_trivia(tid);
        if !leading_starts_at_line_start(leading, prev_nl) {
            return None;
        }
        let mut v = extract_line_indent(tree, leading);
        if tree.is_tok_kind(tid, TokenKind::INDENT) {
            v.extend_from_slice(tree.token_bytes(tid));
        }
        (!v.is_empty()).then_some(v)
    };
    let mut prev_nl = false;
    for &child in tree.children_of(container) {
        if let Some(nid) = child.as_node() {
            if let Some(tid) = tree.first_token(nid)
                && Some(tid) != first_tok
                && Some(tid) != last_tok
                && let Some(ind) = indent_at(tid, prev_nl)
            {
                return Some(ind);
            }
            if let Some(lt) = tree.last_token(nid) {
                prev_nl = token_ends_with_nl(tree, lt, Some(lt) != last_tok);
            }
        } else if let Some(tid) = child.as_token() {
            prev_nl = token_ends_with_nl(tree, tid, Some(tid) != last_tok);
        }
    }
    let (mut fallback, mut prev_nl) = (None, false);
    visit_interior_tokens(tree, container, |tid, lead, trail| {
        if lead && Some(tid) != last_tok {
            fallback = indent_at(tid, prev_nl);
            if fallback.is_some() {
                return false;
            }
        }
        prev_nl = token_ends_with_nl(tree, tid, trail);
        true
    });
    fallback
}

/// Comment syntax descriptor parameterizing [`CommentEditor`] across formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CommentStyle {
    /// Single-line comment prefix (e.g. `Some("// ")` or `Some("# ")`), or `None` if unsupported.
    pub line_prefix: Option<&'static str>,
    /// Block comment `(open, close)` delimiters (e.g. `Some(("/* ", " */"))` or `Some(("<!--", "-->"))`).
    pub block_delims: Option<(&'static str, &'static str)>,
    /// Optional substring forbidden inside a block comment body.
    pub block_forbidden: Option<&'static str>,
    /// Whether `block_delims` automatically pads spaces around text (used by XML `<!-- body -->`).
    pub pad_block_spaces: bool,
}

impl CommentStyle {
    /// C-style comments (`// ...` and `/* ... */`) for JSONC / JSON5.
    pub(crate) const C_STYLE: Self = Self {
        line_prefix: Some("// "),
        block_delims: Some(("/* ", " */")),
        block_forbidden: Some("*/"),
        pad_block_spaces: false,
    };
    /// Hash line comments (`# ...`) for YAML.
    pub(crate) const HASH_LINE: Self = Self {
        line_prefix: Some("# "),
        block_delims: None,
        block_forbidden: None,
        pad_block_spaces: false,
    };
    /// XML block comments (`<!-- ... -->`).
    pub(crate) const XML_BLOCK: Self = Self {
        line_prefix: None,
        block_delims: Some(("<!--", "-->")),
        block_forbidden: Some("--"),
        pad_block_spaces: true,
    };
}

/// Format-agnostic 4-zone comment surgery helper shared across JSONC/JSON5, YAML, and XML drivers.
pub(crate) struct CommentEditor;

impl CommentEditor {
    /// Formats a single comment [`TriviaPiece`] according to `style`.
    pub(crate) fn make_piece(
        ed: &mut BatchEditor<'_>,
        style: CommentStyle,
        text: &str,
        prefer_block: bool,
    ) -> Result<TriviaPiece, EditError> {
        if (prefer_block || style.line_prefix.is_none())
            && let Some((open, close)) = style.block_delims
        {
            if style.block_forbidden.is_some_and(|f| text.contains(f)) {
                return Err(if open == "<!--" {
                    EditError::BadXmlComment
                } else {
                    EditError::UnspellableValue
                });
            }
            let formatted =
                if style.pad_block_spaces && !text.starts_with(' ') && !text.ends_with(' ') {
                    format!("{open} {text} {close}")
                } else {
                    format!("{open}{text}{close}")
                };
            return Ok(ed.make_synth_trivia(TriviaKind::BlockComment, formatted.as_bytes())?);
        }
        let pfx = style.line_prefix.ok_or(EditError::UnspellableValue)?;
        Ok(ed.make_synth_trivia(TriviaKind::LineComment, format!("{pfx}{text}").as_bytes())?)
    }

    /// Appends one or more indented line comments (splitting `text` on `\n`) with trailing newlines.
    pub(crate) fn push_comment_lines(
        ed: &mut BatchEditor<'_>,
        style: CommentStyle,
        text: &str,
        indent: &[u8],
        use_indent_kind: bool,
        nl: &[u8],
        out: &mut Vec<TriviaPiece>,
    ) -> Result<(), EditError> {
        for line in text.split('\n') {
            let clean = line.strip_suffix('\r').unwrap_or(line);
            if !indent.is_empty() {
                if use_indent_kind {
                    out.push(ed.make_synth_trivia(TriviaKind::Indent, indent)?);
                } else {
                    push_indent_trivia(ed, indent, out)?;
                }
            }
            out.push(Self::make_piece(ed, style, clean, false)?);
            out.push(ed.nl(nl)?);
        }
        Ok(())
    }

    /// Replaces or deletes a Zone 2 head comment on `(owner, tok)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mutate_head(
        tree: &mut CstTree,
        owner: NodeId,
        tok: TokenId,
        style: CommentStyle,
        indent: &[u8],
        nl: &[u8],
        preserve_detached: bool,
        body: Option<&str>,
    ) -> Result<(), EditError> {
        let old_lead = tree.leading_trivia(tok).to_vec();
        let det = if preserve_detached {
            classify_item_leading(&old_lead).detached_end
        } else {
            0
        };
        BatchEditor::run(tree, |ed| {
            let mut lead = Vec::new();
            if det > 0 {
                lead.extend_from_slice(&old_lead[..det]);
            } else if preserve_detached
                && let Some(&bom) = old_lead.first().filter(|p| p.kind() == TriviaKind::Other)
            {
                lead.push(bom);
            }
            if let Some(text) = body {
                let blk = style.block_delims.is_some()
                    && (style.line_prefix.is_none() || has_any_line_break(text));
                push_indent_trivia(ed, indent, &mut lead)?;
                lead.push(Self::make_piece(ed, style, text, blk)?);
                lead.push(ed.nl(nl)?);
            }
            push_indent_trivia(ed, indent, &mut lead)?;
            ed.set_lead(owner, tok, lead);
            Ok(())
        })
    }

    /// Replaces or deletes a Zone 3 same-line trailing inline comment on `(owner, tok)`.
    pub(crate) fn mutate_inline(
        tree: &mut CstTree,
        owner: NodeId,
        tok: TokenId,
        style: CommentStyle,
        body: Option<&str>,
    ) -> Result<(), EditError> {
        let old_tr = tree.trailing_trivia(tok).to_vec();
        let nl_pos = old_tr.iter().position(|p| p.kind() == TriviaKind::Newline);
        BatchEditor::run(tree, |ed| {
            let mut tr = Vec::new();
            if let Some(text) = body {
                let blk = style.block_delims.is_some()
                    && (style.line_prefix.is_none()
                        || nl_pos.is_none()
                        || has_any_line_break(text));
                tr.extend([ed.sp()?, Self::make_piece(ed, style, text, blk)?]);
            }
            if let Some(p) = nl_pos {
                tr.extend_from_slice(&old_tr[p..]);
            } else if body.is_none() || style.line_prefix.is_some() {
                tr.extend(old_tr.into_iter().filter(|p| {
                    if body.is_some() {
                        p.kind().is_horizontal_ws()
                    } else {
                        !p.kind().is_comment()
                    }
                }));
            }
            ed.set_trail(owner, tok, tr);
            Ok(())
        })
    }

    /// Replaces or deletes a Zone 4 footer comment on a container's closing token `(owner, tok)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mutate_footer(
        tree: &mut CstTree,
        owner: NodeId,
        close_tok: TokenId,
        style: CommentStyle,
        multiline: bool,
        nl: &[u8],
        child_indent: &[u8],
        outer_indent: &[u8],
        body: Option<&str>,
    ) -> Result<(), EditError> {
        BatchEditor::run(tree, |ed| {
            let mut lead = Vec::new();
            if let Some(text) = body {
                let use_block =
                    (!multiline || has_any_line_break(text)) && style.block_delims.is_some();
                if use_block && style.line_prefix.is_some() {
                    lead.push(ed.sp()?);
                } else {
                    push_indent_trivia(ed, child_indent, &mut lead)?;
                }
                lead.push(Self::make_piece(ed, style, text, use_block)?);
                if !use_block || multiline {
                    lead.push(ed.nl(nl)?);
                    push_indent_trivia(ed, outer_indent, &mut lead)?;
                }
            } else if multiline {
                push_indent_trivia(ed, outer_indent, &mut lead)?;
            }
            ed.set_lead(owner, close_tok, lead);
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cst::source::{SourceBuf, SpanRef};
    use crate::model::cst::tree::{CstBuilder, node_flags};
    use crate::model::cst::{FormatId, SyntaxKind};

    #[test]
    fn four_zone_comment_classification_and_policies() {
        let c1 = TriviaPiece::new(TriviaKind::LineComment, false, 0, 5).unwrap();
        let nl1 = TriviaPiece::new(TriviaKind::Newline, false, 5, 1).unwrap();
        let sp = TriviaPiece::new(TriviaKind::Space, false, 6, 2).unwrap();
        let nl2 = TriviaPiece::new(TriviaKind::Newline, false, 8, 1).unwrap();
        let c2 = TriviaPiece::new(TriviaKind::LineComment, false, 9, 5).unwrap();
        let nl3 = TriviaPiece::new(TriviaKind::Newline, false, 14, 1).unwrap();

        let attached = classify_item_leading(&[c1, nl1, sp]);
        assert!(
            !attached.has_detached_comment
                && attached.has_attached_comment
                && attached.detached_end == 0
        );

        let detached = classify_item_leading(&[c1, nl1, sp, nl2, sp]);
        assert!(
            detached.has_detached_comment
                && !detached.has_attached_comment
                && detached.detached_end == 4
        );

        let mixed = classify_item_leading(&[c1, nl1, nl2, c2, nl3, sp]);
        assert!(
            mixed.has_detached_comment && mixed.has_attached_comment && mixed.detached_end == 3
        );

        let tr = classify_inline_trailing(&[sp, c2, nl3]);
        assert!(
            tr.has_inline_comment()
                && tr.splice_point == 0
                && tr.inline_comment_start == Some(1)
                && tr.first_newline == 2
        );
        let no_inline = classify_inline_trailing(&[nl1, c2]);
        assert!(!no_inline.has_inline_comment() && no_inline.first_newline == 0);
    }

    #[test]
    fn interior_only_layout_queries_ignore_outer_trivia() {
        let raw = b"\r\n    {\"a\": 1}\r\n".to_vec();
        let src = SourceBuf::from_utf8(raw).unwrap();
        let mut b = CstBuilder::new(FormatId::Jsonc, src);
        let obj = b
            .start_node(SyntaxKind::OBJECT, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(6, 1).unwrap(),
            &[
                TriviaPiece::new(TriviaKind::Newline, false, 0, 2).unwrap(),
                TriviaPiece::new(TriviaKind::Space, false, 2, 4).unwrap(),
            ],
            &[],
        )
        .unwrap();
        b.start_node(SyntaxKind::MEMBER, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::STRING,
            0,
            SpanRef::source(7, 3).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(10, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 11, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(12, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(13, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 14, 2).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();

        assert!(!is_multiline_interior(&tree, obj));
        assert_eq!(detect_newline_style(&tree, obj), b"\n");
        assert_eq!(detect_indent(&tree, obj), None);
        assert_eq!(leading_indent_bytes(&tree, obj), b"    ");
    }

    #[test]
    fn zone1_banner_and_zone4_footer_pinned_to_delimiters() {
        let raw = b"{ // banner\n  // footer\n}".to_vec();
        let src = SourceBuf::from_utf8(raw).unwrap();
        let mut b = CstBuilder::new(FormatId::Jsonc, src);
        let obj = b
            .start_node(SyntaxKind::OBJECT, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[
                TriviaPiece::new(TriviaKind::Space, false, 1, 1).unwrap(),
                TriviaPiece::new(TriviaKind::LineComment, false, 2, 9).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 11, 1).unwrap(),
            ],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(24, 1).unwrap(),
            &[
                TriviaPiece::new(TriviaKind::Space, false, 12, 2).unwrap(),
                TriviaPiece::new(TriviaKind::LineComment, false, 14, 9).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 23, 1).unwrap(),
            ],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();

        assert_eq!(banner_trivia(&tree, obj).len(), 3);
        assert_eq!(footer_trivia(&tree, obj).len(), 3);
        assert!(is_multiline_interior(&tree, obj));
    }

    #[test]
    fn single_line_padding_block_comment_nl_and_single_token_multiline() {
        // Single-line `{ "a": 1 }` must return `detect_indent == None` (not `Some(b" ")`).
        let raw = b"{ \"a\": 1 }".to_vec();
        let src = SourceBuf::from_utf8(raw).unwrap();
        let mut b = CstBuilder::new(FormatId::Json, src);
        let obj = b
            .start_node(SyntaxKind::OBJECT, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.start_node(SyntaxKind::MEMBER, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::STRING,
            0,
            SpanRef::source(2, 3).unwrap(),
            &[TriviaPiece::new(TriviaKind::Space, false, 1, 1).unwrap()],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(5, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 6, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(7, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(9, 1).unwrap(),
            &[TriviaPiece::new(TriviaKind::Space, false, 8, 1).unwrap()],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();
        assert_eq!(detect_indent(&tree, obj), None);
        assert!(!is_multiline_interior(&tree, obj));

        // Block comment with embedded `\r\n` triggers multiline and detects CRLF.
        let bc_raw = b"{/* a\r\n b */}".to_vec();
        let bc_src = SourceBuf::from_utf8(bc_raw).unwrap();
        let mut bc = CstBuilder::new(FormatId::Jsonc, bc_src);
        let bc_obj = bc
            .start_node(SyntaxKind::OBJECT, node_flags::FLOW, 0)
            .unwrap();
        bc.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::BlockComment, false, 1, 11).unwrap()],
        )
        .unwrap();
        bc.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(12, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        bc.finish_node().unwrap();
        let bc_tree = bc.finish().unwrap();
        assert!(is_multiline_interior(&bc_tree, bc_obj));
        assert_eq!(detect_newline_style(&bc_tree, bc_obj), b"\r\n");

        // Single-token container with multiline token bytes is detected as multiline.
        let st_raw = b"line1\r\nline2".to_vec();
        let st_src = SourceBuf::from_utf8(st_raw).unwrap();
        let mut st = CstBuilder::new(FormatId::Yaml, st_src);
        let sc = st.start_node(SyntaxKind::SCALAR, 0, 0).unwrap();
        st.push_token(
            TokenKind::SCALAR,
            0,
            SpanRef::source(0, 12).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        st.finish_node().unwrap();
        let st_tree = st.finish().unwrap();
        assert!(is_multiline_interior(&st_tree, sc));
        assert_eq!(detect_newline_style(&st_tree, sc), b"\r\n");
    }
}
