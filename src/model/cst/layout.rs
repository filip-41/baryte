//! Shared structural edit errors, refusal taxonomy, and container layout engines for delimited
//! flow collections and indented block collections.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, shift_interior_lines, validate_permutation,
};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::trivia::{
    CommentPolicy, classify_inline_trailing, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{CstLimitError, TokenKind};

/// High-level refusal category explaining why a structural edit was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefusalGroup {
    /// Target format cannot represent the value, name, comment, or root shape.
    FormatImpossible,
    /// Edit conflicts with indentation, block emptiness, or container layout rules.
    LayoutConflict,
    /// Mutating a shared YAML alias/anchor target without unsharing is refused.
    AliasUnshare,
    /// Target node is protected by a formula or computed expression.
    FormulaProtected,
}

/// Error returned by CST layout operations and format-aware structural edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditError {
    /// Value cannot be spelled in the target format.
    UnspellableValue,
    /// Invalid identifier, element, or attribute name.
    BadName,
    /// Comment text violates XML lexical rules (e.g. `--`).
    BadXmlComment,
    /// Markup formats cannot represent an empty element array.
    EmptyMarkupArray,
    /// Disallowed root node shape for the target format.
    RootShape,
    /// Mutation would silently unshare a YAML alias/anchor.
    AliasUnshare,
    /// Edit conflicts with indentation or block-layout invariants.
    LayoutConflict,
    /// Target node is protected by a formula.
    FormulaProtected,
    /// Post-edit output failed verification.
    InvalidResult,
    /// Underlying CST slab or encoding limit exceeded.
    Limit(CstLimitError),
    /// Invalid target node for the requested operation.
    InvalidTarget,
    /// Key, attribute, or child index not found.
    NotFound,
    /// Source document contains syntax errors.
    SyntaxError,
}

impl EditError {
    /// Returns the [`RefusalGroup`] for refusal-class errors, or `None` otherwise.
    #[inline]
    #[must_use]
    pub const fn refusal_group(self) -> Option<RefusalGroup> {
        match self {
            Self::UnspellableValue
            | Self::BadName
            | Self::BadXmlComment
            | Self::EmptyMarkupArray
            | Self::RootShape => Some(RefusalGroup::FormatImpossible),
            Self::LayoutConflict => Some(RefusalGroup::LayoutConflict),
            Self::AliasUnshare => Some(RefusalGroup::AliasUnshare),
            Self::FormulaProtected => Some(RefusalGroup::FormulaProtected),
            Self::InvalidResult
            | Self::Limit(_)
            | Self::InvalidTarget
            | Self::NotFound
            | Self::SyntaxError => None,
        }
    }
}

impl From<CstLimitError> for EditError {
    #[inline]
    fn from(err: CstLimitError) -> Self {
        Self::Limit(err)
    }
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Limit(e) => write!(f, "CST limit error: {e}"),
            other => f.write_str(match other {
                Self::UnspellableValue => "value cannot be spelled in target format",
                Self::BadName => "invalid identifier or markup name",
                Self::BadXmlComment => "invalid XML comment text",
                Self::EmptyMarkupArray => "markup format cannot represent an empty array",
                Self::RootShape => "disallowed root shape for target format",
                Self::AliasUnshare => "edit would unshare a YAML alias/anchor",
                Self::LayoutConflict => "edit conflicts with container layout",
                Self::FormulaProtected => "target is protected by a formula",
                Self::InvalidResult => "edit produced an invalid document",
                Self::InvalidTarget => "invalid edit target node",
                Self::NotFound => "target member or index not found",
                Self::SyntaxError => "syntax error in source document",
                Self::Limit(_) => "",
            }),
        }
    }
}

impl core::error::Error for EditError {}

/// Scalar edit payload distinguishing logical text from pre-formatted raw lexemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarEdit<'a> {
    /// Logical scalar text quoted/escaped according to format and inherited style.
    Logical(&'a str),
    /// Pre-formatted raw token lexeme inserted verbatim after validation.
    RawToken(&'a str),
}

/// Shared layout operations for comma-delimited flow containers.
pub struct DelimitedFlow;

impl DelimitedFlow {
    /// Returns the trailing `,` token attached to `item`, if present.
    #[must_use]
    pub fn item_comma_token(tree: &CstTree, item: NodeId) -> Option<TokenId> {
        let last = tree.children_of(item).last()?.as_token()?;
        let tok = tree.token(last)?;
        (tok.token_kind() == TokenKind::PUNCT && tree.token_bytes(last) == b",").then_some(last)
    }

    /// Lazily iterates indices of all member/entry/item branch children in `container`.
    #[inline]
    pub fn iter_item_indices(
        tree: &CstTree,
        container: NodeId,
    ) -> impl DoubleEndedIterator<Item = usize> + '_ {
        tree.children_of(container)
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                tree.node(c.as_node()?)?
                    .syntax_kind()
                    .is_entry_or_item()
                    .then_some(i)
            })
    }

    /// Indices of all member/entry/item branch children in `container`.
    #[must_use]
    pub fn item_indices(tree: &CstTree, container: NodeId) -> Vec<usize> {
        Self::iter_item_indices(tree, container).collect()
    }

    /// Returns the child index of the first item in `container` in O(1), with zero allocation.
    #[inline]
    #[must_use]
    pub fn first_item_index(tree: &CstTree, container: NodeId) -> Option<usize> {
        Self::iter_item_indices(tree, container).next()
    }

    /// Returns the child index of the last item in `container` in O(1), with zero allocation.
    #[inline]
    #[must_use]
    pub fn last_item_index(tree: &CstTree, container: NodeId) -> Option<usize> {
        Self::iter_item_indices(tree, container).next_back()
    }

    /// Returns the child index of the `n`-th item in `container`, with zero allocation.
    #[inline]
    #[must_use]
    pub fn nth_item_index(tree: &CstTree, container: NodeId, n: usize) -> Option<usize> {
        Self::iter_item_indices(tree, container).nth(n)
    }

    /// Returns the item [`NodeId`] immediately preceding `idx`, with zero allocation.
    #[inline]
    #[must_use]
    pub fn prev_item_before(tree: &CstTree, container: NodeId, idx: usize) -> Option<NodeId> {
        let kids = tree.children_of(container);
        kids[..idx.min(kids.len())].iter().rev().find_map(|c| {
            let nid = c.as_node()?;
            tree.node(nid)?
                .syntax_kind()
                .is_entry_or_item()
                .then_some(nid)
        })
    }

    /// Returns `true` if any item child exists at index `>= idx`, with zero allocation.
    #[inline]
    #[must_use]
    pub fn has_item_at_or_after(tree: &CstTree, container: NodeId, idx: usize) -> bool {
        let kids = tree.children_of(container);
        kids.get(idx..).is_some_and(|slice| {
            slice.iter().any(|c| {
                c.as_node()
                    .and_then(|n| tree.node(n))
                    .is_some_and(|n| n.syntax_kind().is_entry_or_item())
            })
        })
    }

    /// Returns `true` if the final item in `container` carries a trailing comma.
    #[must_use]
    pub fn detect_trailing_comma(tree: &CstTree, container: NodeId) -> bool {
        Self::last_item_index(tree, container)
            .and_then(|i| tree.children_of(container)[i].as_node())
            .is_some_and(|n| Self::item_comma_token(tree, n).is_some())
    }

    /// Splices `,` onto `item` strictly *before* Zone 3 inline trailing comments and newlines.
    pub fn splice_comma_before_zone3(
        editor: &mut BatchEditor<'_>,
        item: NodeId,
        multiline: bool,
    ) -> Result<TokenId, EditError> {
        if let Some(existing) = Self::item_comma_token(editor.tree(), item) {
            return Ok(existing);
        }
        let (tok_owner, last_tok) = editor
            .tree()
            .last_token_with_owner(item)
            .ok_or(EditError::InvalidTarget)?;
        let prev_tr = editor.tree().trailing_trivia(last_tok).to_vec();
        let sp = classify_inline_trailing(&prev_tr).splice_point;
        let mut comma_tr = prev_tr[sp..].to_vec();
        if !multiline && comma_tr.is_empty() {
            comma_tr.push(editor.make_synth_trivia(TriviaKind::Space, b" ")?);
        }
        editor.replace_trivia_in(tok_owner, last_tok, None, Some(prev_tr[..sp].to_vec()));
        let comma_tok = editor.alloc_synth_token(TokenKind::PUNCT, 0, b",", &[], &comma_tr)?;
        let end = editor.tree().children_of(item).len();
        editor.splice_children(item, end..end, vec![ChildId::token(comma_tok)?]);
        Ok(comma_tok)
    }

    /// Strips the trailing `,` from `item`, preserving its Zone 3 inline comment and newline on
    /// the preceding value token.
    pub fn strip_comma_preserving_zone3(
        editor: &mut BatchEditor<'_>,
        item: NodeId,
        multiline: bool,
    ) -> Result<(), EditError> {
        let Some(comma_tok) = Self::item_comma_token(editor.tree(), item) else {
            return Ok(());
        };
        let children = editor.tree().children_of(item);
        let comma_pos = children.len() - 1;
        let comma_tr = editor.tree().trailing_trivia(comma_tok).to_vec();
        let prev_tok = children[..comma_pos].iter().rev().find_map(|c| {
            c.as_token().map(|tid| (item, tid)).or_else(|| {
                c.as_node()
                    .and_then(|n| editor.tree().last_token_with_owner(n))
            })
        });
        editor.splice_children(item, comma_pos..comma_pos + 1, Vec::new());
        if let Some((owner, val_tok)) = prev_tok {
            let mut merged = editor.tree().trailing_trivia(val_tok).to_vec();
            if multiline || classify_inline_trailing(&comma_tr).has_inline_comment() {
                merged.extend(comma_tr);
            } else {
                merged.extend(
                    comma_tr
                        .into_iter()
                        .filter(|p| !p.kind().is_horizontal_ws()),
                );
            }
            editor.replace_trivia_in(owner, val_tok, None, Some(merged));
        }
        Ok(())
    }

    /// Inserts `new_item` at `insert_idx`, splicing Zone-3-safe commas as needed.
    pub fn insert_item(
        editor: &mut BatchEditor<'_>,
        container: NodeId,
        insert_idx: usize,
        new_item: NodeId,
        allow_trailing_comma: bool,
    ) -> Result<(), EditError> {
        let multiline = is_multiline_interior(editor.tree(), container);
        let trailing =
            allow_trailing_comma && Self::detect_trailing_comma(editor.tree(), container);
        let prev = Self::prev_item_before(editor.tree(), container, insert_idx);
        let has_after = Self::has_item_at_or_after(editor.tree(), container, insert_idx);
        if let Some(p) = prev {
            Self::splice_comma_before_zone3(editor, p, multiline)?;
        }
        if trailing || has_after {
            Self::splice_comma_before_zone3(editor, new_item, multiline)?;
        }
        editor.splice_children(
            container,
            insert_idx..insert_idx,
            vec![ChildId::node(new_item)?],
        );
        Ok(())
    }

    /// Deletes the item at `child_idx`, applying [`CommentPolicy`] and preserving Zone 3 comments
    /// on the new last item.
    pub fn delete_item(
        editor: &mut BatchEditor<'_>,
        container: NodeId,
        child_idx: usize,
        policy: CommentPolicy,
    ) -> Result<(), EditError> {
        let target = editor
            .tree()
            .children_of(container)
            .get(child_idx)
            .and_then(|c| c.as_node())
            .ok_or(EditError::NotFound)?;
        let multiline = is_multiline_interior(editor.tree(), container);
        hoist_detached_comments(editor, container, child_idx, target, policy);

        let is_last = Self::last_item_index(editor.tree(), container) == Some(child_idx);
        let had_comma = Self::item_comma_token(editor.tree(), target).is_some();
        let prev = Self::prev_item_before(editor.tree(), container, child_idx);
        editor.splice_children(container, child_idx..child_idx + 1, Vec::new());
        if is_last
            && !had_comma
            && let Some(p) = prev
        {
            Self::strip_comma_preserving_zone3(editor, p, multiline)?;
        }
        Ok(())
    }

    /// Reorders items according to `new_order` (permutation of `0..item_indices.len()`).
    pub fn reorder_items(
        editor: &mut BatchEditor<'_>,
        container: NodeId,
        new_order: &[usize],
    ) -> Result<(), EditError> {
        let items = Self::item_indices(editor.tree(), container);
        validate_permutation(items.len(), new_order)?;
        if items.is_empty() {
            return Ok(());
        }
        let multiline = is_multiline_interior(editor.tree(), container);
        let keep_trailing = Self::detect_trailing_comma(editor.tree(), container);
        let mut reordered = Vec::with_capacity(items.len());
        for &ord in new_order {
            reordered.push(
                editor.tree().children_of(container)[items[ord]]
                    .as_node()
                    .ok_or(EditError::InvalidTarget)?,
            );
        }
        for (pos, &nid) in reordered.iter().enumerate() {
            if pos + 1 < reordered.len() || keep_trailing {
                Self::splice_comma_before_zone3(editor, nid, multiline)?;
            } else {
                Self::strip_comma_preserving_zone3(editor, nid, multiline)?;
            }
        }
        let mut new_kids = editor.tree().children_of(container).to_vec();
        for (slot, &orig_idx) in items.iter().enumerate() {
            new_kids[orig_idx] = ChildId::node(reordered[slot])?;
        }
        editor.splice_children(container, 0..new_kids.len(), new_kids);
        Ok(())
    }

    /// Relocates a cloned entry within the same flow container and rebalances commas.
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
    pub(crate) fn move_item_in_place(
        editor: &mut BatchEditor<'_>,
        container: NodeId,
        src_idx: usize,
        insert_idx: usize,
        cloned: NodeId,
        multiline: bool,
        keep_trailing: bool,
    ) -> Result<(), EditError> {
        let orig_kids = editor.tree().children_of(container).to_vec();
        let mut new_kids = orig_kids.clone();
        new_kids.remove(src_idx);
        let adj = insert_idx - usize::from(src_idx < insert_idx);
        new_kids.insert(adj, ChildId::node(cloned)?);
        let reordered: Vec<NodeId> = new_kids
            .iter()
            .filter_map(|c| {
                let nid = c.as_node()?;
                editor
                    .tree()
                    .node(nid)?
                    .syntax_kind()
                    .is_entry_or_item()
                    .then_some(nid)
            })
            .collect();
        for (i, &nid) in reordered.iter().enumerate() {
            if i + 1 < reordered.len() || keep_trailing {
                Self::splice_comma_before_zone3(editor, nid, multiline)?;
            } else {
                Self::strip_comma_preserving_zone3(editor, nid, multiline)?;
            }
        }
        editor.splice_children(container, 0..orig_kids.len(), new_kids);
        Ok(())
    }
}

/// Indentation parameters for an indented block collection (`indent_col` and item indicator offset).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockIndentInfo {
    /// Base indentation column (`n_old`).
    pub indent_col: u16,
    /// Relative column offset of sequence indicators.
    pub seq_indent_offset: u16,
}

impl BlockIndentInfo {
    /// Packs `indent_col` and `seq_indent_offset` into a 32-bit [`crate::model::cst::CstNode::meta`] value.
    #[inline]
    #[must_use]
    pub const fn pack(indent_col: u16, seq_indent_offset: u16) -> u32 {
        (indent_col as u32) | ((seq_indent_offset as u32) << 16)
    }

    /// Unpacks a 32-bit [`crate::model::cst::CstNode::meta`] value into [`BlockIndentInfo`].
    #[inline]
    #[must_use]
    pub const fn from_meta(meta: u32) -> Self {
        Self {
            indent_col: (meta & 0xFFFF) as u16,
            seq_indent_offset: (meta >> 16) as u16,
        }
    }
}

/// Shared layout operations for indented block collections.
pub struct IndentedBlock;

impl IndentedBlock {
    /// Reads block indent metadata from `container`, falling back to first-child indent.
    #[must_use]
    pub fn detect_indent_info(tree: &CstTree, container: NodeId) -> BlockIndentInfo {
        let Some(node) = tree.node(container) else {
            return BlockIndentInfo {
                indent_col: 0,
                seq_indent_offset: 0,
            };
        };
        if node.meta != 0 {
            return BlockIndentInfo::from_meta(node.meta);
        }
        let col = tree
            .children_of(container)
            .iter()
            .find_map(|c| c.as_node())
            .map_or(0, |first| leading_indent_bytes(tree, first).len())
            .min(u16::MAX as usize) as u16;
        BlockIndentInfo {
            indent_col: col,
            seq_indent_offset: 0,
        }
    }

    /// Empty-block guard: refuses deleting all items of a nested YAML block container.
    pub fn check_non_empty_block(
        tree: &CstTree,
        container: NodeId,
        removing_count: usize,
    ) -> Result<(), EditError> {
        let count = tree
            .children_of(container)
            .iter()
            .filter(|c| {
                c.as_node()
                    .and_then(|n| tree.node(n))
                    .is_some_and(|n| n.syntax_kind().is_entry_or_item())
            })
            .count();
        let nested = tree
            .node(container)
            .is_some_and(|n| !NodeId(n.parent).is_none());
        if nested && removing_count >= count {
            return Err(EditError::LayoutConflict);
        }
        Ok(())
    }

    /// Returns `true` if `subtree`'s first token begins on a new line (either at start of document
    /// or immediately after a preceding token that ends with a newline).
    #[must_use]
    pub fn subtree_starts_at_line_start(tree: &CstTree, subtree: NodeId) -> bool {
        let mut cur = subtree;
        while let Some(node) = tree.node(cur) {
            let parent = NodeId(node.parent);
            if parent.is_none() {
                return true;
            }
            let Ok(cid) = ChildId::node(cur) else {
                return true;
            };
            let kids = tree.children_of(parent);
            if let Some(pos) = kids.iter().position(|&c| c == cid)
                && let Some(prev_tok) = kids[..pos].iter().rev().find_map(|c| {
                    c.as_token()
                        .or_else(|| c.as_node().and_then(|n| tree.last_token(n)))
                })
            {
                return token_ends_line(tree, prev_tok);
            }
            cur = parent;
        }
        true
    }

    /// Applies a localized `delta` indent shift across `subtree`, clamping flow continuation lines
    /// to at least `min_flow_col`.
    ///
    /// Pass `starts_at_line_start` (see [`Self::subtree_starts_at_line_start`]) to indicate whether
    /// `subtree`'s first token starts on a new line. Validates all collections and tokens before
    /// queueing any mutations into `editor`, so `Err(EditError::LayoutConflict)` leaves `editor`
    /// untouched.
    pub fn shift_indent_delta(
        editor: &mut BatchEditor<'_>,
        subtree: NodeId,
        delta: isize,
        min_flow_col: usize,
        starts_at_line_start: bool,
    ) -> Result<(), EditError> {
        if delta == 0 {
            return Ok(());
        }
        let tree = editor.tree();
        let mut stack = vec![(subtree, ChildId::node(subtree)?, false)];
        let (mut tokens, mut metas) = (Vec::new(), Vec::new());
        while let Some((owner, cur, in_flow)) = stack.pop() {
            if let Some(nid) = cur.as_node() {
                let Some(n) = tree.node(nid) else {
                    continue;
                };
                let flow = in_flow || n.has_flag(node_flags::FLOW);
                if !flow && n.syntax_kind().is_collection() {
                    let info = BlockIndentInfo::from_meta(n.meta);
                    let shifted = info.indent_col as isize + delta;
                    let col = u16::try_from(shifted).map_err(|_| EditError::LayoutConflict)?;
                    metas.push((nid, BlockIndentInfo::pack(col, info.seq_indent_offset)));
                }
                for &c in tree.children_of(nid).iter().rev() {
                    stack.push((nid, c, flow));
                }
            } else if let Some(tid) = cur.as_token() {
                tokens.push((owner, tid, in_flow));
            }
        }

        enum PlannedPiece {
            Existing(TriviaPiece),
            SynthSpaces(TriviaKind, usize),
        }
        let mut planned_trivia: Vec<(NodeId, TokenId, Vec<PlannedPiece>)> = Vec::new();
        let mut planned_bytes: Vec<(NodeId, TokenId, Vec<u8>)> = Vec::new();

        let mut prev_nl = starts_at_line_start;
        for idx in 0..tokens.len() {
            let (owner, tid, in_flow) = tokens[idx];
            let Some(tok) = tree.token(tid) else {
                continue;
            };
            let tok_kind = tok.token_kind();
            let leading = tree.leading_trivia(tid);
            let ws_kind = if in_flow {
                TriviaKind::Space
            } else {
                TriviaKind::Indent
            };

            // Plan shifted leading trivia line-by-line (including multi-line comment blocks).
            let mut pieces: Vec<PlannedPiece> = Vec::with_capacity(leading.len());
            let mut trivia_changed = false;
            let mut seg_start = 0usize;
            let mut line_at_start = prev_nl;

            for i in 0..leading.len() {
                if leading[i].kind() == TriviaKind::Newline {
                    let seg = &leading[seg_start..i];
                    let has_content = seg.iter().any(|p| !p.kind().is_horizontal_ws());
                    if line_at_start && has_content {
                        let (ws_end, cur_col) = leading_ws_prefix(tree, seg);
                        let shifted = compute_shifted_col(cur_col, delta, in_flow, min_flow_col)?;
                        if shifted != cur_col {
                            trivia_changed = true;
                            if shifted > 0 {
                                pieces.push(PlannedPiece::SynthSpaces(ws_kind, shifted));
                            }
                            pieces
                                .extend(seg[ws_end..].iter().copied().map(PlannedPiece::Existing));
                        } else {
                            pieces.extend(seg.iter().copied().map(PlannedPiece::Existing));
                        }
                    } else {
                        // Blank or mid-line segment: keep verbatim (never add spaces or underflow).
                        pieces.extend(seg.iter().copied().map(PlannedPiece::Existing));
                    }
                    pieces.push(PlannedPiece::Existing(leading[i]));
                    seg_start = i + 1;
                    line_at_start = true;
                }
            }

            // Final segment immediately before the token itself.
            let tail_seg = &leading[seg_start..];
            let tail_has_content = tail_seg.iter().any(|p| !p.kind().is_horizontal_ws());
            let is_blank_line_tok = tok_kind == TokenKind::NEWLINE && !tail_has_content;
            let next_is_newline = tokens
                .get(idx + 1)
                .and_then(|&(_, ntid, _)| tree.token(ntid))
                .is_some_and(|nt| nt.token_kind() == TokenKind::NEWLINE);

            if tok_kind == TokenKind::INDENT && line_at_start && !tail_has_content {
                // Load-bearing INDENT token: shift its token bytes directly unless on a blank line.
                pieces.extend(tail_seg.iter().copied().map(PlannedPiece::Existing));
                if !next_is_newline {
                    let cur_col = tree.token_bytes(tid).len();
                    let shifted = compute_shifted_col(cur_col, delta, in_flow, min_flow_col)?;
                    if shifted != cur_col {
                        planned_bytes.push((owner, tid, vec![b' '; shifted]));
                    }
                }
            } else if line_at_start && !is_blank_line_tok {
                let (ws_end, cur_col) = leading_ws_prefix(tree, tail_seg);
                let shifted = compute_shifted_col(cur_col, delta, in_flow, min_flow_col)?;
                if shifted != cur_col {
                    trivia_changed = true;
                    if shifted > 0 {
                        pieces.push(PlannedPiece::SynthSpaces(ws_kind, shifted));
                    }
                    pieces.extend(
                        tail_seg[ws_end..]
                            .iter()
                            .copied()
                            .map(PlannedPiece::Existing),
                    );
                } else {
                    pieces.extend(tail_seg.iter().copied().map(PlannedPiece::Existing));
                }
            } else {
                pieces.extend(tail_seg.iter().copied().map(PlannedPiece::Existing));
            }

            if trivia_changed {
                planned_trivia.push((owner, tid, pieces));
            }

            // Multiline BLOCK_SCALAR interior lines after the first `\n`.
            if tok.has_flag(token_flags::BLOCK_SCALAR) {
                let raw = tree.token_bytes(tid);
                if let Some(shifted_raw) = shift_block_scalar_interior(raw, delta)? {
                    planned_bytes.push((owner, tid, shifted_raw));
                }
            }

            prev_nl = token_ends_line(tree, tid);
        }

        // Phase 2: all validation passed; materialize synthetic trivia and queue mutations.
        let mut materialized_trivia = Vec::with_capacity(planned_trivia.len());
        for (owner, tid, pieces) in planned_trivia {
            let mut out = Vec::with_capacity(pieces.len());
            for piece in pieces {
                match piece {
                    PlannedPiece::Existing(p) => out.push(p),
                    PlannedPiece::SynthSpaces(kind, n) => {
                        out.push(editor.make_synth_trivia(kind, &vec![b' '; n])?);
                    }
                }
            }
            materialized_trivia.push((owner, tid, out));
        }

        for (nid, meta) in metas {
            editor.set_node_meta(nid, meta);
        }
        for (owner, tid, new_lead) in materialized_trivia {
            editor.replace_trivia_in(owner, tid, Some(new_lead), None);
        }
        for (owner, tid, new_bytes) in planned_bytes {
            editor.replace_token_bytes_in(owner, tid, new_bytes);
        }
        Ok(())
    }

    /// Deletes an entry/item from a YAML block container with empty-block guard and comment policy.
    pub fn delete_item(
        editor: &mut BatchEditor<'_>,
        container: NodeId,
        child_idx: usize,
        policy: CommentPolicy,
    ) -> Result<(), EditError> {
        Self::check_non_empty_block(editor.tree(), container, 1)?;
        let target = editor
            .tree()
            .children_of(container)
            .get(child_idx)
            .and_then(|c| c.as_node())
            .ok_or(EditError::NotFound)?;
        hoist_detached_comments(editor, container, child_idx, target, policy);
        editor.splice_children(container, child_idx..child_idx + 1, Vec::new());
        Ok(())
    }
}

/// String or attribute quote style inherited across siblings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuoteStyle {
    /// Double-quoted (`"..."`).
    #[default]
    Double,
    /// Single-quoted (`'...'`).
    Single,
}

impl QuoteStyle {
    /// Delimiter byte (`b'"'` or `b'\''`).
    #[inline]
    #[must_use]
    pub const fn byte(self) -> u8 {
        match self {
            Self::Double => b'"',
            Self::Single => b'\'',
        }
    }
}

fn token_ends_line(tree: &CstTree, tid: TokenId) -> bool {
    let trail_nl = tree
        .trailing_trivia(tid)
        .iter()
        .rev()
        .find(|p| !p.kind().is_horizontal_ws())
        .is_some_and(|p| p.kind() == TriviaKind::Newline);
    trail_nl
        || tree
            .token(tid)
            .is_some_and(|t| t.token_kind() == TokenKind::NEWLINE)
        || matches!(tree.token_bytes(tid).last(), Some(b'\n' | b'\r'))
}

fn leading_ws_prefix(tree: &CstTree, seg: &[TriviaPiece]) -> (usize, usize) {
    let mut end = 0usize;
    let mut cols = 0usize;
    while end < seg.len() && seg[end].kind().is_horizontal_ws() {
        cols += tree.trivia_bytes(seg[end]).len();
        end += 1;
    }
    (end, cols)
}

fn compute_shifted_col(
    cur_col: usize,
    delta: isize,
    in_flow: bool,
    min_flow_col: usize,
) -> Result<usize, EditError> {
    let raw = cur_col as isize + delta;
    if in_flow {
        Ok(raw.max(min_flow_col as isize) as usize)
    } else {
        usize::try_from(raw).map_err(|_| EditError::LayoutConflict)
    }
}

fn shift_block_scalar_interior(raw: &[u8], delta: isize) -> Result<Option<Vec<u8>>, EditError> {
    shift_interior_lines(raw, delta, None)
}

fn hoist_detached_comments(
    editor: &mut BatchEditor<'_>,
    container: NodeId,
    child_idx: usize,
    target: NodeId,
    policy: CommentPolicy,
) {
    let hoisted = compute_hoisted_comment(editor.tree(), container, child_idx, target, policy);
    apply_hoisted_comment(editor, hoisted.as_ref());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cst::source::{SourceBuf, SpanRef};
    use crate::model::cst::tree::CstBuilder;
    use crate::model::cst::{FormatId, SyntaxKind};

    #[test]
    fn delimited_flow_zone3_comma_splice_and_last_delete() {
        let raw =
            b"{\n  \"a\": 1, // keep a\n  // detached\n\n  // attached\n  \"b\": 2\n}".to_vec();
        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Jsonc, src);
        let obj = b
            .start_node(SyntaxKind::OBJECT, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 1, 1).unwrap()],
        )
        .unwrap();
        b.start_node(SyntaxKind::MEMBER, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::STRING,
            0,
            SpanRef::source(4, 3).unwrap(),
            &[TriviaPiece::new(TriviaKind::Space, false, 2, 2).unwrap()],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(7, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 8, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(9, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(10, 1).unwrap(),
            &[],
            &[
                TriviaPiece::new(TriviaKind::Space, false, 11, 1).unwrap(),
                TriviaPiece::new(TriviaKind::LineComment, false, 12, 9).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 21, 1).unwrap(),
            ],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.start_node(SyntaxKind::MEMBER, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::STRING,
            0,
            SpanRef::source(53, 3).unwrap(),
            &[
                TriviaPiece::new(TriviaKind::Space, false, 22, 2).unwrap(),
                TriviaPiece::new(TriviaKind::LineComment, false, 24, 11).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 35, 1).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 36, 1).unwrap(),
                TriviaPiece::new(TriviaKind::Space, false, 37, 2).unwrap(),
                TriviaPiece::new(TriviaKind::LineComment, false, 39, 11).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 50, 1).unwrap(),
                TriviaPiece::new(TriviaKind::Space, false, 51, 2).unwrap(),
            ],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(56, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 57, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(58, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 59, 1).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(60, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        let mut tree = b.finish().unwrap();
        assert_eq!(tree.render(), raw);

        let mut ed = BatchEditor::new(&mut tree);
        DelimitedFlow::delete_item(&mut ed, obj, 2, CommentPolicy::PreserveDetached).unwrap();
        ed.commit().unwrap();
        assert_eq!(
            core::str::from_utf8(&tree.render()).unwrap(),
            "{\n  \"a\": 1 // keep a\n  // detached\n\n}"
        );
    }

    #[test]
    fn indented_block_delta_shift_and_flow_clamp() {
        let raw = b"  a: 1\n  b: [\n    2\n  ]\n".to_vec();
        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Yaml, src);
        let map = b
            .start_node(SyntaxKind::MAPPING, 0, BlockIndentInfo::pack(2, 0))
            .unwrap();
        b.start_node(SyntaxKind::ENTRY, 0, 0).unwrap();
        b.push_token(
            TokenKind::SCALAR,
            0,
            SpanRef::source(2, 1).unwrap(),
            &[TriviaPiece::new(TriviaKind::Indent, false, 0, 2).unwrap()],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(3, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 4, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(5, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 6, 1).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.start_node(SyntaxKind::ENTRY, 0, 0).unwrap();
        b.push_token(
            TokenKind::SCALAR,
            0,
            SpanRef::source(9, 1).unwrap(),
            &[TriviaPiece::new(TriviaKind::Indent, false, 7, 2).unwrap()],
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
        b.start_node(SyntaxKind::SEQUENCE, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(12, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 13, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(18, 1).unwrap(),
            &[TriviaPiece::new(TriviaKind::Space, false, 14, 4).unwrap()],
            &[TriviaPiece::new(TriviaKind::Newline, false, 19, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(22, 1).unwrap(),
            &[TriviaPiece::new(TriviaKind::Space, false, 20, 2).unwrap()],
            &[TriviaPiece::new(TriviaKind::Newline, false, 23, 1).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        let mut tree = b.finish().unwrap();
        assert_eq!(tree.render(), raw);

        let mut ed = BatchEditor::new(&mut tree);
        let at_start = IndentedBlock::subtree_starts_at_line_start(ed.tree(), map);
        assert!(at_start);
        IndentedBlock::shift_indent_delta(&mut ed, map, -2, 1, at_start).unwrap();
        ed.commit().unwrap();
        assert_eq!(
            core::str::from_utf8(&tree.render()).unwrap(),
            "a: 1\nb: [\n  2\n ]\n"
        );
        assert_eq!(
            BlockIndentInfo::from_meta(tree.node(map).unwrap().meta).indent_col,
            0
        );
    }

    #[test]
    fn refusal_group_taxonomy_checks() {
        assert_eq!(
            EditError::AliasUnshare.refusal_group(),
            Some(RefusalGroup::AliasUnshare)
        );
        assert_eq!(
            EditError::BadXmlComment.refusal_group(),
            Some(RefusalGroup::FormatImpossible)
        );
    }

    #[test]
    fn delimited_flow_insert_before_zone3_and_reorder() {
        let raw = b"{\n  \"a\": 1 // keep\n}".to_vec();
        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Jsonc, src);
        let obj = b
            .start_node(SyntaxKind::OBJECT, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 1, 1).unwrap()],
        )
        .unwrap();
        b.start_node(SyntaxKind::MEMBER, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::STRING,
            0,
            SpanRef::source(4, 3).unwrap(),
            &[TriviaPiece::new(TriviaKind::Space, false, 2, 2).unwrap()],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(7, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 8, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(9, 1).unwrap(),
            &[],
            &[
                TriviaPiece::new(TriviaKind::Space, false, 10, 1).unwrap(),
                TriviaPiece::new(TriviaKind::LineComment, false, 11, 7).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 18, 1).unwrap(),
            ],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(19, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        let mut tree = b.finish().unwrap();
        assert_eq!(tree.render(), raw);

        {
            let mut ed = BatchEditor::new(&mut tree);
            let ind = ed.make_synth_trivia(TriviaKind::Space, b"  ").unwrap();
            let sp = ed.make_synth_trivia(TriviaKind::Space, b" ").unwrap();
            let nl = ed.make_synth_trivia(TriviaKind::Newline, b"\n").unwrap();
            let k = ed
                .alloc_synth_token(TokenKind::STRING, 0, b"\"b\"", &[ind], &[])
                .unwrap();
            let col = ed
                .alloc_synth_token(TokenKind::PUNCT, 0, b":", &[], &[sp])
                .unwrap();
            let v = ed
                .alloc_synth_token(TokenKind::NUMBER, 0, b"2", &[], &[nl])
                .unwrap();
            let mb = ed
                .alloc_synth_node(
                    SyntaxKind::MEMBER,
                    node_flags::FLOW,
                    0,
                    &[
                        ChildId::token(k).unwrap(),
                        ChildId::token(col).unwrap(),
                        ChildId::token(v).unwrap(),
                    ],
                )
                .unwrap();
            DelimitedFlow::insert_item(&mut ed, obj, 2, mb, false).unwrap();
            ed.commit().unwrap();
        }
        assert_eq!(
            core::str::from_utf8(&tree.render()).unwrap(),
            "{\n  \"a\": 1, // keep\n  \"b\": 2\n}"
        );

        {
            let mut ed = BatchEditor::new(&mut tree);
            DelimitedFlow::reorder_items(&mut ed, obj, &[1, 0]).unwrap();
            ed.commit().unwrap();
        }
        assert_eq!(
            core::str::from_utf8(&tree.render()).unwrap(),
            "{\n  \"b\": 2,\n  \"a\": 1 // keep\n}"
        );
    }

    #[test]
    fn indented_block_empty_guard() {
        let raw = b"a: 1\n".to_vec();
        let src = SourceBuf::from_utf8(raw).unwrap();
        let mut b = CstBuilder::new(FormatId::Yaml, src);
        b.start_node(SyntaxKind::YAML_DOCUMENT, 0, 0).unwrap();
        let nested = b
            .start_node(SyntaxKind::MAPPING, 0, BlockIndentInfo::pack(0, 0))
            .unwrap();
        b.start_node(SyntaxKind::ENTRY, 0, 0).unwrap();
        b.push_token(
            TokenKind::SCALAR,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(1, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 2, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(3, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 4, 1).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();
        assert_eq!(
            IndentedBlock::check_non_empty_block(&tree, nested, 1),
            Err(EditError::LayoutConflict)
        );
    }

    #[test]
    fn indented_block_shift_comments_blank_indent_block_scalar_and_atomicity() {
        // Multi-line comments + blank NEWLINE token + load-bearing INDENT + BLOCK_SCALAR + inline value.
        let raw = b"  # c1\n\n  # c2\n  k: |\n    line1\n\n    line2\n\n  m: 1\n".to_vec();
        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Yaml, src);
        let map = b
            .start_node(SyntaxKind::MAPPING, 0, BlockIndentInfo::pack(2, 0))
            .unwrap();
        b.start_node(SyntaxKind::ENTRY, 0, 0).unwrap();
        // Leading trivia: `  # c1\n\n  # c2\n  ` before `k`
        b.push_token(
            TokenKind::SCALAR,
            0,
            SpanRef::source(17, 1).unwrap(),
            &[
                TriviaPiece::new(TriviaKind::Indent, false, 0, 2).unwrap(),
                TriviaPiece::new(TriviaKind::LineComment, false, 2, 4).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 6, 1).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 7, 1).unwrap(),
                TriviaPiece::new(TriviaKind::Indent, false, 8, 2).unwrap(),
                TriviaPiece::new(TriviaKind::LineComment, false, 10, 4).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 14, 1).unwrap(),
                TriviaPiece::new(TriviaKind::Indent, false, 15, 2).unwrap(),
            ],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(18, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 19, 1).unwrap()],
        )
        .unwrap();
        let bs_node = b.start_node(SyntaxKind::SCALAR, 0, 0).unwrap();
        b.push_token(
            TokenKind::SCALAR,
            token_flags::BLOCK_SCALAR,
            SpanRef::source(20, 23).unwrap(), // `|\n    line1\n\n    line2\n`
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        // Standalone blank NEWLINE token
        b.push_token(
            TokenKind::NEWLINE,
            0,
            SpanRef::source(43, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        // Entry with load-bearing INDENT token
        b.start_node(SyntaxKind::ENTRY, 0, 0).unwrap();
        b.push_token(
            TokenKind::INDENT,
            0,
            SpanRef::source(44, 2).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::SCALAR,
            0,
            SpanRef::source(46, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(47, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 48, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(49, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 50, 1).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        let mut tree = b.finish().unwrap();
        assert_eq!(tree.render(), raw);

        // `bs_node` follows `: `, so it does NOT start at line start; shifting it by -2 must
        // keep `|` flush after `: ` without failing `LayoutConflict` on col 0.
        assert!(!IndentedBlock::subtree_starts_at_line_start(&tree, bs_node));
        {
            let mut clone = tree.clone();
            let mut ed = BatchEditor::new(&mut clone);
            IndentedBlock::shift_indent_delta(&mut ed, bs_node, -2, 0, false).unwrap();
            ed.commit().unwrap();
            assert_eq!(
                core::str::from_utf8(&clone.render()).unwrap(),
                "  # c1\n\n  # c2\n  k: |\n  line1\n\n  line2\n\n  m: 1\n"
            );
        }

        // Shifting by -4 fails with `LayoutConflict` (yaml_indent_col underflow) and leaves editor untouched!
        {
            let mut ed = BatchEditor::new(&mut tree);
            assert_eq!(
                IndentedBlock::shift_indent_delta(&mut ed, map, -4, 0, true),
                Err(EditError::LayoutConflict)
            );
            assert_eq!(ed.commit().unwrap().applied_ops, 0);
        }
        assert!(tree.is_clean());

        // Shifting by +2 shifts comments, key, INDENT token, and BLOCK_SCALAR interior,
        // without adding spaces to blank lines!
        {
            let mut ed = BatchEditor::new(&mut tree);
            IndentedBlock::shift_indent_delta(&mut ed, map, 2, 0, true).unwrap();
            ed.commit().unwrap();
        }
        assert_eq!(
            core::str::from_utf8(&tree.render()).unwrap(),
            "    # c1\n\n    # c2\n    k: |\n      line1\n\n      line2\n\n    m: 1\n"
        );
        assert_eq!(
            BlockIndentInfo::from_meta(tree.node(map).unwrap().meta).indent_col,
            4
        );

        // Shifting back by -4 succeeds cleanly down to column 0 (blank lines do not fail!).
        {
            let mut ed = BatchEditor::new(&mut tree);
            IndentedBlock::shift_indent_delta(&mut ed, map, -4, 0, true).unwrap();
            ed.commit().unwrap();
        }
        assert_eq!(
            core::str::from_utf8(&tree.render()).unwrap(),
            "# c1\n\n# c2\nk: |\n  line1\n\n  line2\n\nm: 1\n"
        );
        assert_eq!(
            BlockIndentInfo::from_meta(tree.node(map).unwrap().meta).indent_col,
            0
        );
    }

    #[test]
    fn yaml_delimiterless_hoist_detached_comment_to_eof() {
        let raw = b"a: 1\n# detached\n\nb: 2\n".to_vec();
        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Yaml, src);
        b.start_node(SyntaxKind::YAML_DOCUMENT, 0, 0).unwrap();
        let map = b
            .start_node(SyntaxKind::MAPPING, 0, BlockIndentInfo::pack(0, 0))
            .unwrap();
        b.start_node(SyntaxKind::ENTRY, 0, 0).unwrap();
        b.push_token(
            TokenKind::SCALAR,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(1, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 2, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(3, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 4, 1).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.start_node(SyntaxKind::ENTRY, 0, 0).unwrap();
        b.push_token(
            TokenKind::SCALAR,
            0,
            SpanRef::source(17, 1).unwrap(),
            &[
                TriviaPiece::new(TriviaKind::LineComment, false, 5, 10).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 15, 1).unwrap(),
                TriviaPiece::new(TriviaKind::Newline, false, 16, 1).unwrap(),
            ],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(18, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 19, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(20, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 21, 1).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        // Trailing EOF token on YAML_DOCUMENT root.
        b.push_token(TokenKind::EOF, 0, SpanRef::source(22, 0).unwrap(), &[], &[])
            .unwrap();
        b.finish_node().unwrap();
        let mut tree = b.finish().unwrap();
        assert_eq!(tree.render(), raw);

        let mut ed = BatchEditor::new(&mut tree);
        IndentedBlock::delete_item(&mut ed, map, 1, CommentPolicy::PreserveDetached).unwrap();
        ed.commit().unwrap();
        assert_eq!(
            core::str::from_utf8(&tree.render()).unwrap(),
            "a: 1\n# detached\n\n"
        );
    }
}
