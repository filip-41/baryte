//! Shared structural edit errors, refusal taxonomy, and container layout engines for delimited
//! flow collections and indented block collections.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::model::cst::editor::BatchEditor;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
use crate::model::cst::helpers::move_slot_in_parent;
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, shift_interior_lines, splice_reordered_slots,
    validate_permutation,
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
        let last = tree.last_child_token(item)?;
        (tree.is_tok_kind(last, TokenKind::PUNCT) && tree.token_bytes(last) == b",").then_some(last)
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
            .filter_map(|(i, c)| tree.kind_of(c.as_node()?)?.is_entry_or_item().then_some(i))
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
            tree.kind_of(nid)?.is_entry_or_item().then_some(nid)
        })
    }

    /// Returns `true` if any item child exists at index `>= idx`, with zero allocation.
    #[inline]
    #[must_use]
    pub fn has_item_at_or_after(tree: &CstTree, container: NodeId, idx: usize) -> bool {
        tree.children_of(container).get(idx..).is_some_and(|s| {
            s.iter().any(|c| {
                c.as_node()
                    .and_then(|n| tree.kind_of(n))
                    .is_some_and(crate::model::cst::SyntaxKind::is_entry_or_item)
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
        ed: &mut BatchEditor<'_>,
        item: NodeId,
        multiline: bool,
    ) -> Result<TokenId, EditError> {
        if let Some(existing) = Self::item_comma_token(ed.tree(), item) {
            return Ok(existing);
        }
        let (tok_owner, last_tok) = ed
            .tree()
            .last_token_with_owner(item)
            .ok_or(EditError::InvalidTarget)?;
        let prev_tr = ed.tree().trailing_trivia(last_tok).to_vec();
        let sp = classify_inline_trailing(&prev_tr).splice_point;
        let mut comma_tr = prev_tr[sp..].to_vec();
        if !multiline && comma_tr.is_empty() {
            comma_tr.push(ed.sp()?);
        }
        ed.set_trail(tok_owner, last_tok, prev_tr[..sp].to_vec());
        let comma_tok = ed.alloc_synth_token(TokenKind::PUNCT, 0, b",", &[], &comma_tr)?;
        ed.push_child(item, ChildId::token(comma_tok)?);
        Ok(comma_tok)
    }

    /// Strips the trailing `,` from `item`, preserving Zone 3 comments/newlines on the preceding token.
    pub fn strip_comma_preserving_zone3(
        ed: &mut BatchEditor<'_>,
        item: NodeId,
        multiline: bool,
    ) -> Result<(), EditError> {
        let Some(comma_tok) = Self::item_comma_token(ed.tree(), item) else {
            return Ok(());
        };
        let children = ed.tree().children_of(item);
        let comma_pos = children.len() - 1;
        let comma_tr = ed.tree().trailing_trivia(comma_tok).to_vec();
        let prev_tok = children[..comma_pos].iter().rev().find_map(|c| {
            c.as_token()
                .map(|tid| (item, tid))
                .or_else(|| c.as_node().and_then(|n| ed.tree().last_token_with_owner(n)))
        });
        ed.remove_child(item, comma_pos);
        if let Some((owner, val_tok)) = prev_tok {
            let mut merged = ed.tree().trailing_trivia(val_tok).to_vec();
            if multiline || classify_inline_trailing(&comma_tr).has_inline_comment() {
                merged.extend(comma_tr);
            } else {
                merged.extend(
                    comma_tr
                        .into_iter()
                        .filter(|p| !p.kind().is_horizontal_ws()),
                );
            }
            ed.set_trail(owner, val_tok, merged);
        }
        Ok(())
    }

    /// Inserts `new_item` at `insert_idx`, splicing Zone-3-safe commas as needed.
    pub fn insert_item(
        ed: &mut BatchEditor<'_>,
        container: NodeId,
        insert_idx: usize,
        new_item: NodeId,
        allow_trailing_comma: bool,
    ) -> Result<(), EditError> {
        let multiline = is_multiline_interior(ed.tree(), container);
        let trailing = allow_trailing_comma && Self::detect_trailing_comma(ed.tree(), container);
        let prev = Self::prev_item_before(ed.tree(), container, insert_idx);
        let has_after = Self::has_item_at_or_after(ed.tree(), container, insert_idx);
        if let Some(p) = prev {
            Self::splice_comma_before_zone3(ed, p, multiline)?;
        }
        if trailing || has_after {
            Self::splice_comma_before_zone3(ed, new_item, multiline)?;
        }
        ed.insert_child(container, insert_idx, ChildId::node(new_item)?);
        Ok(())
    }

    /// Deletes the item at `child_idx`, applying [`CommentPolicy`] and preserving Zone 3 comments.
    pub fn delete_item(
        ed: &mut BatchEditor<'_>,
        container: NodeId,
        child_idx: usize,
        policy: CommentPolicy,
    ) -> Result<(), EditError> {
        let target = ed
            .tree()
            .children_of(container)
            .get(child_idx)
            .and_then(|c| c.as_node())
            .ok_or(EditError::NotFound)?;
        let multiline = is_multiline_interior(ed.tree(), container);
        hoist_detached_comments(ed, container, child_idx, target, policy);
        let is_last = Self::last_item_index(ed.tree(), container) == Some(child_idx);
        let had_comma = Self::item_comma_token(ed.tree(), target).is_some();
        let prev = Self::prev_item_before(ed.tree(), container, child_idx);
        ed.remove_child(container, child_idx);
        if is_last
            && !had_comma
            && let Some(p) = prev
        {
            Self::strip_comma_preserving_zone3(ed, p, multiline)?;
        }
        Ok(())
    }

    fn rebalance_commas(
        ed: &mut BatchEditor<'_>,
        items: &[NodeId],
        multiline: bool,
        keep_trailing: bool,
    ) -> Result<(), EditError> {
        for (pos, &nid) in items.iter().enumerate() {
            if pos + 1 < items.len() || keep_trailing {
                Self::splice_comma_before_zone3(ed, nid, multiline)?;
            } else {
                Self::strip_comma_preserving_zone3(ed, nid, multiline)?;
            }
        }
        Ok(())
    }

    /// Reorders items according to `new_order` (permutation of `0..item_indices.len()`).
    pub fn reorder_items(
        ed: &mut BatchEditor<'_>,
        container: NodeId,
        new_order: &[usize],
    ) -> Result<(), EditError> {
        let items = Self::item_indices(ed.tree(), container);
        validate_permutation(items.len(), new_order)?;
        if items.is_empty() {
            return Ok(());
        }
        let multiline = is_multiline_interior(ed.tree(), container);
        let keep_trailing = Self::detect_trailing_comma(ed.tree(), container);
        let reordered: Vec<NodeId> = new_order
            .iter()
            .map(|&ord| {
                ed.tree().children_of(container)[items[ord]]
                    .as_node()
                    .ok_or(EditError::InvalidTarget)
            })
            .collect::<Result<_, _>>()?;
        Self::rebalance_commas(ed, &reordered, multiline, keep_trailing)?;
        splice_reordered_slots(ed, container, &items, &reordered)
    }

    /// Relocates a cloned entry within the same flow container and rebalances commas.
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
    pub(crate) fn move_item_in_place(
        ed: &mut BatchEditor<'_>,
        container: NodeId,
        src_idx: usize,
        insert_idx: usize,
        cloned: NodeId,
        multiline: bool,
        keep_trailing: bool,
    ) -> Result<(), EditError> {
        let new_kids =
            move_slot_in_parent(ed, container, src_idx, insert_idx, ChildId::node(cloned)?);
        let reordered: Vec<NodeId> = new_kids
            .iter()
            .filter_map(|c| {
                let nid = c.as_node()?;
                ed.tree().kind_of(nid)?.is_entry_or_item().then_some(nid)
            })
            .collect();
        Self::rebalance_commas(ed, &reordered, multiline, keep_trailing)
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

enum PlannedPiece {
    Existing(TriviaPiece),
    SynthSpaces(TriviaKind, usize),
}

fn plan_shifted_seg(
    tree: &CstTree,
    seg: &[TriviaPiece],
    delta: isize,
    in_flow: bool,
    min_flow_col: usize,
    ws_kind: TriviaKind,
    out: &mut Vec<PlannedPiece>,
) -> Result<bool, EditError> {
    let (mut ws_end, mut cur_col) = (0usize, 0usize);
    while ws_end < seg.len() && seg[ws_end].kind().is_horizontal_ws() {
        cur_col += tree.trivia_bytes(seg[ws_end]).len();
        ws_end += 1;
    }
    let shifted = compute_shifted_col(cur_col, delta, in_flow, min_flow_col)?;
    if shifted == cur_col {
        out.extend(seg.iter().copied().map(PlannedPiece::Existing));
        return Ok(false);
    }
    if shifted > 0 {
        out.push(PlannedPiece::SynthSpaces(ws_kind, shifted));
    }
    out.extend(seg[ws_end..].iter().copied().map(PlannedPiece::Existing));
    Ok(true)
}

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
        let count = DelimitedFlow::iter_item_indices(tree, container).count();
        if !tree.parent_of(container).is_none() && removing_count >= count {
            return Err(EditError::LayoutConflict);
        }
        Ok(())
    }

    /// Returns `true` if `subtree`'s first token begins on a new line.
    #[must_use]
    pub fn subtree_starts_at_line_start(tree: &CstTree, mut cur: NodeId) -> bool {
        while !tree.parent_of(cur).is_none() {
            let parent = tree.parent_of(cur);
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
    /// to at least `min_flow_col`. Validates all shifts before queueing any mutations.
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
                let Some(n) = tree.node(nid) else { continue };
                let flow = in_flow || n.has_flag(node_flags::FLOW);
                if !flow && n.syntax_kind().is_collection() {
                    let info = BlockIndentInfo::from_meta(n.meta);
                    let col = u16::try_from(info.indent_col as isize + delta)
                        .map_err(|_| EditError::LayoutConflict)?;
                    metas.push((nid, BlockIndentInfo::pack(col, info.seq_indent_offset)));
                }
                for &c in tree.children_of(nid).iter().rev() {
                    stack.push((nid, c, flow));
                }
            } else if let Some(tid) = cur.as_token() {
                tokens.push((owner, tid, in_flow));
            }
        }

        let (mut planned_trivia, mut planned_bytes) = (Vec::new(), Vec::new());
        let mut prev_nl = starts_at_line_start;
        for (idx, &(owner, tid, in_flow)) in tokens.iter().enumerate() {
            let Some(tok) = tree.token(tid) else { continue };
            let (tok_kind, leading) = (tok.token_kind(), tree.leading_trivia(tid));
            let ws_kind = if in_flow {
                TriviaKind::Space
            } else {
                TriviaKind::Indent
            };
            let (mut pieces, mut trivia_changed, mut seg_start, mut line_at_start) =
                (Vec::with_capacity(leading.len()), false, 0usize, prev_nl);

            for (i, &p) in leading.iter().enumerate() {
                if p.kind() == TriviaKind::Newline {
                    let seg = &leading[seg_start..i];
                    if line_at_start && seg.iter().any(|x| !x.kind().is_horizontal_ws()) {
                        trivia_changed |= plan_shifted_seg(
                            tree,
                            seg,
                            delta,
                            in_flow,
                            min_flow_col,
                            ws_kind,
                            &mut pieces,
                        )?;
                    } else {
                        pieces.extend(seg.iter().copied().map(PlannedPiece::Existing));
                    }
                    pieces.push(PlannedPiece::Existing(p));
                    seg_start = i + 1;
                    line_at_start = true;
                }
            }

            let tail_seg = &leading[seg_start..];
            let tail_has_content = tail_seg.iter().any(|p| !p.kind().is_horizontal_ws());
            if tok_kind == TokenKind::INDENT && line_at_start && !tail_has_content {
                pieces.extend(tail_seg.iter().copied().map(PlannedPiece::Existing));
                let next_is_nl = tokens
                    .get(idx + 1)
                    .is_some_and(|&(_, ntid, _)| tree.is_tok_kind(ntid, TokenKind::NEWLINE));
                if !next_is_nl {
                    let cur_col = tree.token_bytes(tid).len();
                    let shifted = compute_shifted_col(cur_col, delta, in_flow, min_flow_col)?;
                    if shifted != cur_col {
                        planned_bytes.push((owner, tid, vec![b' '; shifted]));
                    }
                }
            } else if line_at_start && (tok_kind != TokenKind::NEWLINE || tail_has_content) {
                trivia_changed |= plan_shifted_seg(
                    tree,
                    tail_seg,
                    delta,
                    in_flow,
                    min_flow_col,
                    ws_kind,
                    &mut pieces,
                )?;
            } else {
                pieces.extend(tail_seg.iter().copied().map(PlannedPiece::Existing));
            }
            if trivia_changed {
                planned_trivia.push((owner, tid, pieces));
            }
            if tok.has_flag(token_flags::BLOCK_SCALAR)
                && let Some(shifted_raw) = shift_interior_lines(tree.token_bytes(tid), delta, None)?
            {
                planned_bytes.push((owner, tid, shifted_raw));
            }
            prev_nl = token_ends_line(tree, tid);
        }

        let mut new_leads = Vec::with_capacity(planned_trivia.len());
        for (owner, tid, pieces) in planned_trivia {
            let mut out = Vec::with_capacity(pieces.len());
            for piece in pieces {
                out.push(match piece {
                    PlannedPiece::Existing(p) => p,
                    PlannedPiece::SynthSpaces(k, n) => {
                        editor.make_synth_trivia(k, &vec![b' '; n])?
                    }
                });
            }
            new_leads.push((owner, tid, out));
        }
        for (nid, meta) in metas {
            editor.set_node_meta(nid, meta);
        }
        for (owner, tid, new_lead) in new_leads {
            editor.set_lead(owner, tid, new_lead);
        }
        for (owner, tid, new_bytes) in planned_bytes {
            editor.replace_token_bytes_in(owner, tid, new_bytes);
        }
        Ok(())
    }

    /// Deletes an entry/item from a YAML block container with empty-block guard and comment policy.
    pub fn delete_item(
        ed: &mut BatchEditor<'_>,
        container: NodeId,
        child_idx: usize,
        policy: CommentPolicy,
    ) -> Result<(), EditError> {
        Self::check_non_empty_block(ed.tree(), container, 1)?;
        let target = ed
            .tree()
            .children_of(container)
            .get(child_idx)
            .and_then(|c| c.as_node())
            .ok_or(EditError::NotFound)?;
        hoist_detached_comments(ed, container, child_idx, target, policy);
        ed.remove_child(container, child_idx);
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
    tree.trailing_trivia(tid)
        .iter()
        .rev()
        .find(|p| !p.kind().is_horizontal_ws())
        .is_some_and(|p| p.kind() == TriviaKind::Newline)
        || tree.is_tok_kind(tid, TokenKind::NEWLINE)
        || matches!(tree.token_bytes(tid).last(), Some(b'\n' | b'\r'))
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

fn hoist_detached_comments(
    ed: &mut BatchEditor<'_>,
    container: NodeId,
    child_idx: usize,
    target: NodeId,
    policy: CommentPolicy,
) {
    let hoisted = compute_hoisted_comment(ed.tree(), container, child_idx, target, policy);
    apply_hoisted_comment(ed, hoisted.as_ref());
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
