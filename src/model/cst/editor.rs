//! Batched CST mutations, tape-to-CST provenance handles, and the 3-tier minimal-diff renderer.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::model::columnar::hash::hash_bytes;
use crate::model::cst::layout::EditError;
use crate::model::cst::source::OffsetMap;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};

/// Links a parsed semantic tape node back to its lossless CST representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapeProvenance {
    /// Direct 1-to-1 mapping to a CST branch node or leaf token.
    Direct(ChildId),
    /// Key inherited into a YAML mapping through a `<<` merge key.
    YamlInherited {
        /// Target mapping receiving the merged key.
        target_map: NodeId,
        /// Source entry node inside the merged mapping.
        source_node: NodeId,
    },
    /// Value resolved through a YAML alias (`*anchor`).
    YamlAlias {
        /// Alias site in the CST.
        alias_site: NodeId,
        /// Anchored definition node in the CST.
        anchor_node: NodeId,
    },
}

/// Stable provenance anchor + content fingerprint identifying a CST region for structural merges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProvenanceHandle {
    /// Source CST branch node anchoring the region.
    pub source_node: NodeId,
    /// Seeded 64-bit fingerprint of the node's rendered bytes.
    pub region_fingerprint: u64,
}

/// Minimal byte-range replacement against the epoch-0 normalized UTF-8 source buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextEdit {
    /// Inclusive UTF-8 byte start offset in epoch-0 source.
    pub start: usize,
    /// Exclusive UTF-8 byte end offset in epoch-0 source.
    pub end: usize,
    /// Replacement UTF-8 bytes.
    pub replacement: Vec<u8>,
}

impl TextEdit {
    /// Maps this edit's normalized UTF-8 range to original encoded byte offsets (e.g. UTF-16/BOM).
    #[inline]
    #[must_use]
    pub fn orig_range(&self, map: &OffsetMap) -> Range<usize> {
        map.utf8_range_to_orig(self.start..self.end)
    }
}

/// Applies sorted, non-overlapping [`TextEdit`]s to `base` in one linear pass.
#[must_use]
pub fn apply_edits(base: &[u8], edits: &[TextEdit]) -> Vec<u8> {
    if edits.is_empty() {
        return base.to_vec();
    }
    let mut out = Vec::with_capacity(base.len());
    let mut cursor = 0usize;
    for edit in edits {
        if edit.start > cursor {
            out.extend_from_slice(&base[cursor..edit.start.min(base.len())]);
        }
        out.extend_from_slice(&edit.replacement);
        cursor = edit.end.min(base.len());
    }
    if cursor < base.len() {
        out.extend_from_slice(&base[cursor..]);
    }
    out
}

/// Summary of mutations applied by [`BatchEditor::commit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CommitStats {
    /// Queued mutation operations applied.
    pub applied_ops: usize,
    /// Branch nodes marked dirty.
    pub dirty_nodes: usize,
    /// Leaf tokens marked dirty.
    pub dirty_tokens: usize,
}

enum QueuedOp {
    TokenBytes(NodeId, TokenId, Vec<u8>),
    Trivia(
        NodeId,
        TokenId,
        Option<Vec<TriviaPiece>>,
        Option<Vec<TriviaPiece>>,
    ),
    Splice(NodeId, Range<usize>, Vec<ChildId>),
    NodeMeta(NodeId, u32),
    NodeKindFlags(NodeId, SyntaxKind, u16),
}

/// Queues CST edits, applies copy-on-write child slices on [`commit`](Self::commit), and
/// propagates [`super::node_flags::SUBTREE_DIRTY`] bottom-up in a single pass.
pub struct BatchEditor<'a> {
    tree: &'a mut CstTree,
    ops: Vec<QueuedOp>,
}

macro_rules! editor_methods {
    ($($(#[$m:meta])* $vis:vis fn $name:ident(&mut $s:ident $(, $a:ident : $t:ty)*) $(-> $r:ty)? = $body:expr;)*) => {$(
        $(#[$m])* $vis fn $name(&mut $s $(, $a: $t)*) $(-> $r)? { $body }
    )*};
}

impl<'a> BatchEditor<'a> {
    /// Creates a [`BatchEditor`] borrowing `tree`.
    #[inline]
    #[must_use]
    pub fn new(tree: &'a mut CstTree) -> Self {
        Self {
            tree,
            ops: Vec::new(),
        }
    }
    /// Shared reference to the underlying [`CstTree`].
    #[inline]
    #[must_use]
    pub fn tree(&self) -> &CstTree {
        self.tree
    }
    #[inline(never)]
    fn run_dyn(
        tree: &'a mut CstTree,
        f: &mut dyn FnMut(&mut BatchEditor<'_>) -> Result<(), EditError>,
    ) -> Result<(), EditError> {
        let mut ed = Self::new(tree);
        f(&mut ed)?;
        ed.commit()?;
        Ok(())
    }

    #[inline]
    pub(crate) fn run<R>(
        tree: &'a mut CstTree,
        f: impl FnOnce(&mut BatchEditor<'_>) -> Result<R, EditError>,
    ) -> Result<R, EditError> {
        let mut f = Some(f);
        let mut out = None;
        Self::run_dyn(tree, &mut |ed| {
            let f = f.take().expect("BatchEditor::run closure invoked once");
            out = Some(f(ed)?);
            Ok(())
        })?;
        Ok(out.expect("BatchEditor::run closure succeeded without output"))
    }

    editor_methods!(
        /// Allocates a detached synthetic branch node in the underlying tree.
        #[inline] pub fn alloc_synth_node(&mut self, kind: SyntaxKind, flags: u16, meta: u32, children: &[ChildId]) -> Result<NodeId, CstLimitError> = self.tree.alloc_synth_node(kind, flags, meta, children);
        /// Allocates a detached synthetic leaf token in the underlying tree.
        #[inline] pub fn alloc_synth_token(&mut self, kind: TokenKind, flags: u8, bytes: &[u8], leading: &[TriviaPiece], trailing: &[TriviaPiece]) -> Result<TokenId, CstLimitError> = self.tree.alloc_synth_token(kind, flags, bytes, leading, trailing);
        /// Interns synthetic trivia bytes into the underlying tree's arena.
        #[inline] pub fn make_synth_trivia(&mut self, kind: TriviaKind, bytes: &[u8]) -> Result<TriviaPiece, CstLimitError> = self.tree.make_synth_trivia(kind, bytes);
        pub(crate) fn nl(&mut self, nl: &[u8]) -> Result<TriviaPiece, CstLimitError> = self.make_synth_trivia(TriviaKind::Newline, nl);
        pub(crate) fn sp(&mut self) -> Result<TriviaPiece, CstLimitError> = self.make_synth_trivia(TriviaKind::Space, b" ");
        #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
        pub(crate) fn synth_punct(&mut self, b: &[u8], l: &[TriviaPiece], t: &[TriviaPiece]) -> Result<ChildId, CstLimitError> = self.synth_tok(TokenKind::PUNCT, 0, b, l, t);
        #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
        pub(crate) fn synth_tok(&mut self, kind: TokenKind, flags: u8, b: &[u8], l: &[TriviaPiece], t: &[TriviaPiece]) -> Result<ChildId, CstLimitError> = ChildId::token(self.alloc_synth_token(kind, flags, b, l, t)?);
        #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
        pub(crate) fn synth_node(&mut self, kind: SyntaxKind, flags: u16, meta: u32, kids: &[ChildId]) -> Result<ChildId, CstLimitError> = ChildId::node(self.alloc_synth_node(kind, flags, meta, kids)?);
        pub(crate) fn set_lead(&mut self, o: NodeId, t: TokenId, l: Vec<TriviaPiece>) = self.replace_trivia_in(o, t, Some(l), None);
        pub(crate) fn set_trail(&mut self, o: NodeId, t: TokenId, r: Vec<TriviaPiece>) = self.replace_trivia_in(o, t, None, Some(r));
        pub(crate) fn remove_child(&mut self, p: NodeId, i: usize) = self.splice_children(p, i..i + 1, Vec::new());
        pub(crate) fn insert_child(&mut self, p: NodeId, i: usize, c: ChildId) = self.splice_children(p, i..i, vec![c]);
        pub(crate) fn push_child(&mut self, p: NodeId, c: ChildId) = { let end = self.tree.children_of(p).len(); self.splice_children(p, end..end, vec![c]); };
        /// Queues replacing `token`'s lexeme with an explicit owning branch hint.
        pub fn replace_token_bytes_in(&mut self, owner: NodeId, token: TokenId, bytes: impl Into<Vec<u8>>) = self.ops.push(QueuedOp::TokenBytes(owner, token, bytes.into()));
        /// Queues replacing leading and/or trailing trivia on `token` with an owning branch hint.
        pub fn replace_trivia_in(&mut self, owner: NodeId, token: TokenId, leading: Option<Vec<TriviaPiece>>, trailing: Option<Vec<TriviaPiece>>) = self.ops.push(QueuedOp::Trivia(owner, token, leading, trailing));
        /// Queues a copy-on-write child slice splice on `parent`.
        pub fn splice_children(&mut self, parent: NodeId, range: Range<usize>, replacement: Vec<ChildId>) = self.ops.push(QueuedOp::Splice(parent, range, replacement));
        /// Queues replacing a single child at `child_index` under `parent`.
        pub fn replace_subtree(&mut self, parent: NodeId, child_index: usize, new_child: ChildId) = self.splice_children(parent, child_index..child_index + 1, vec![new_child]);
        /// Queues updating [`CstNode::meta`](crate::model::cst::CstNode::meta) on `node`.
        pub fn set_node_meta(&mut self, node: NodeId, meta: u32) = self.ops.push(QueuedOp::NodeMeta(node, meta));
        /// Queues updating kind and flags on `node`.
        pub fn set_node_kind_flags(&mut self, node: NodeId, kind: SyntaxKind, flags: u16) = self.ops.push(QueuedOp::NodeKindFlags(node, kind, flags));
    );

    /// Applies all queued edits and propagates [`super::node_flags::SUBTREE_DIRTY`] bottom-up in one pass.
    pub fn commit(&mut self) -> Result<CommitStats, CstLimitError> {
        let ops = core::mem::take(&mut self.ops);
        if ops.is_empty() {
            return Ok(CommitStats::default());
        }
        let mut stats = CommitStats {
            applied_ops: ops.len(),
            ..Default::default()
        };
        let (mut dirty_roots, mut err) = (Vec::new(), None);
        for op in ops {
            let step: Result<(), CstLimitError> = match op {
                QueuedOp::TokenBytes(owner, tid, bytes) => {
                    self.record_origin_hi_chain(owner);
                    self.tree.synth.push(&bytes).map(|span| {
                        if let Some(tok) = self.tree.tokens.get_mut(tid.0 as usize) {
                            (tok.span, tok.flags) = (span, tok.flags | TF::DIRTY);
                            stats.dirty_tokens += 1;
                            dirty_roots.push(owner);
                        }
                    })
                }
                QueuedOp::Trivia(owner, tid, lead, trail) if self.tree.token(tid).is_some() => {
                    self.record_origin_hi_chain(owner);
                    let l = lead.unwrap_or_else(|| self.tree.leading_trivia(tid).to_vec());
                    let r = trail.unwrap_or_else(|| self.tree.trailing_trivia(tid).to_vec());
                    let hc = l.iter().chain(&r).any(|p| p.kind().is_comment());
                    self.tree.push_trivia_slice(&l, &r).map(|(ts, ll, rl)| {
                        if let Some(tok) = self.tree.tokens.get_mut(tid.0 as usize) {
                            (tok.trivia_start, tok.leading_len, tok.trailing_len) = (ts, ll, rl);
                            tok.flags = (tok.flags & !TF::HAS_COMMENT)
                                | TF::DIRTY
                                | if hc { TF::HAS_COMMENT } else { 0 };
                            stats.dirty_tokens += 1;
                            dirty_roots.push(owner);
                        }
                    })
                }
                QueuedOp::Trivia(..) => Ok(()),
                QueuedOp::Splice(parent, range, repl) => {
                    self.record_origin_hi_chain(parent);
                    self.apply_splice(parent, range, &repl).map(|()| {
                        stats.dirty_nodes += 1;
                        dirty_roots.push(parent);
                    })
                }
                QueuedOp::NodeMeta(node, meta) => {
                    if let Some(n) = self.tree.nodes.get_mut(node.0 as usize) {
                        n.meta = meta;
                    }
                    Ok(())
                }
                QueuedOp::NodeKindFlags(node, kind, flags) => {
                    self.record_origin_hi_chain(node);
                    if let Some(n) = self.tree.nodes.get_mut(node.0 as usize) {
                        n.kind = kind.0;
                        n.flags = (flags & !NF::SYNTHETIC) | (n.flags & NF::SYNTHETIC) | NF::DIRTY;
                        stats.dirty_nodes += 1;
                        dirty_roots.push(node);
                    }
                    Ok(())
                }
            };
            if let Err(e) = step {
                err = Some(e);
                break;
            }
        }
        self.propagate_dirty(dirty_roots);
        err.map_or(Ok(stats), Err)
    }

    fn record_origin_hi_chain(&mut self, mut cur: NodeId) {
        while !cur.is_none() && !self.tree.dirty_origin_hi.contains_key(&cur) {
            let Some(n) = self.tree.node(cur).copied() else {
                break;
            };
            if n.has_flag(NF::SYNTHETIC) {
                break;
            }
            let hi = if cur == self.tree.root {
                u32::try_from(self.tree.source.len()).ok()
            } else {
                self.tree
                    .last_token(cur)
                    .and_then(|t| self.tree.clean_token_origin_range(t))
                    .and_then(|r| u32::try_from(r.end).ok())
            };
            if let Some(end) = hi {
                self.tree.dirty_origin_hi.insert(cur, end);
            }
            cur = NodeId(n.parent);
        }
    }

    fn propagate_dirty(&mut self, dirty_roots: Vec<NodeId>) {
        let has_idx = self.tree.has_any_container_indices();
        for mut cur in dirty_roots {
            while !cur.is_none() {
                if has_idx {
                    self.tree.invalidate_container_index(cur);
                }
                let Some(n) = self.tree.nodes.get_mut(cur.0 as usize) else {
                    break;
                };
                let already = (n.flags & NF::SUBTREE_DIRTY) != 0;
                n.flags |= NF::SUBTREE_DIRTY;
                cur = NodeId(n.parent);
                if already && !has_idx {
                    break;
                }
            }
        }
    }

    fn apply_splice(
        &mut self,
        parent: NodeId,
        range: Range<usize>,
        replacement: &[ChildId],
    ) -> Result<(), CstLimitError> {
        let Some(p) = self.tree.nodes.get(parent.0 as usize).copied() else {
            return Ok(());
        };
        let overlay = self.tree.dirty_children.entry(parent).or_insert_with(|| {
            let s = p.child_start as usize;
            self.tree
                .children
                .get(s..s + p.child_len as usize)
                .unwrap_or(&[])
                .to_vec()
        });
        let old_len = overlay.len();
        let (r_start, r_end) = (
            range.start.min(old_len),
            range.end.min(old_len).max(range.start.min(old_len)),
        );
        let new_len_u32 = u32::try_from(old_len - (r_end - r_start) + replacement.len())
            .map_err(|_| CstLimitError::ChildLimitExceeded)?;
        if r_end - r_start == replacement.len() {
            overlay[r_start..r_end].copy_from_slice(replacement);
        } else if r_start == old_len {
            overlay.extend_from_slice(replacement);
        } else {
            overlay.splice(r_start..r_end, replacement.iter().copied());
        }
        for &c in replacement {
            if let Some(cid) = c.as_node()
                && let Some(cn) = self.tree.nodes.get_mut(cid.0 as usize)
            {
                cn.parent = parent.0;
            }
        }
        if let Some(pm) = self.tree.nodes.get_mut(parent.0 as usize) {
            (pm.child_len, pm.flags) = (new_len_u32, pm.flags | NF::DIRTY);
        }
        self.tree.invalidate_container_index(parent);
        Ok(())
    }
}

struct EditFrame {
    nid: NodeId,
    node_hi: usize,
    child_idx: usize,
    cursor: usize,
    pending: Vec<u8>,
}

impl EditFrame {
    fn flush_to(&mut self, src: &[u8], end: usize, edits: &mut Vec<TextEdit>) {
        let repl = core::mem::take(&mut self.pending);
        push_edit(src, self.cursor, end, repl, edits);
    }
}

impl CstTree {
    /// Returns `true` when zero nodes or tokens have been dirtied (Tier 1 O(1) fast path).
    #[inline]
    #[must_use]
    pub fn is_clean(&self) -> bool {
        const DIRTY_MASK: u16 = NF::DIRTY | NF::SUBTREE_DIRTY | NF::SYNTHETIC;
        self.node(self.root)
            .is_some_and(|r| (r.flags & DIRTY_MASK) == 0)
    }

    /// Tier 1 / Tier 3 renderer: borrows epoch-0 bytes in O(1) when clean, or bulk-span renders when dirty.
    #[must_use]
    pub fn render_cow(&self) -> Cow<'_, [u8]> {
        if self.is_clean() {
            Cow::Borrowed(self.source.as_bytes())
        } else {
            Cow::Owned(self.render())
        }
    }

    /// Computes a [`ProvenanceHandle`] fingerprinting `node`'s rendered bytes with `seed`.
    #[must_use]
    pub fn provenance_handle(&self, node: NodeId, seed: u64) -> ProvenanceHandle {
        let region_fingerprint = if let Some(r) = self.clean_subtree_origin_range(node) {
            hash_bytes(&self.source.as_bytes()[r], seed)
        } else {
            let mut buf = Vec::new();
            self.render_subtree_into(node, &mut buf);
            hash_bytes(&buf, seed)
        };
        ProvenanceHandle {
            source_node: node,
            region_fingerprint,
        }
    }

    /// Tier 1 / Tier 2 minimal-diff renderer: empty `Vec` in O(1) when clean, otherwise emits minimal [`TextEdit`]s.
    #[must_use]
    pub fn render_edits(&self) -> Vec<TextEdit> {
        if self.root.is_none() || self.is_clean() {
            return Vec::new();
        }
        let (mut edits, src) = (Vec::new(), self.source.as_bytes());
        let mut stack = vec![EditFrame {
            nid: self.root,
            node_hi: src.len(),
            child_idx: 0,
            cursor: 0,
            pending: Vec::new(),
        }];
        while let Some(frame) = stack.last_mut() {
            let children = self.children_of(frame.nid);
            if frame.child_idx >= children.len() {
                frame.flush_to(src, frame.node_hi, &mut edits);
                stack.pop();
                continue;
            }
            let idx = frame.child_idx;
            let child = children[idx];
            frame.child_idx += 1;
            let clean_anchor = child
                .as_node()
                .and_then(|n| self.clean_subtree_origin_range(n))
                .or_else(|| {
                    child
                        .as_token()
                        .and_then(|t| self.clean_token_origin_range(t))
                });
            if let Some(r) = clean_anchor
                && r.start >= frame.cursor
                && r.end <= frame.node_hi
            {
                frame.flush_to(src, r.start, &mut edits);
                frame.cursor = r.end;
            } else if let Some(cid) = child.as_node()
                && let Some((c_lo, c_hi)) =
                    self.descendable_range(frame.nid, idx, cid, frame.cursor, frame.node_hi)
            {
                frame.flush_to(src, c_lo, &mut edits);
                frame.cursor = c_hi;
                stack.push(EditFrame {
                    nid: cid,
                    node_hi: c_hi,
                    child_idx: 0,
                    cursor: c_lo,
                    pending: Vec::new(),
                });
            } else if let Some(cid) = child.as_node() {
                self.render_subtree_into(cid, &mut frame.pending);
            } else if let Some(tid) = child.as_token()
                && let Some(tok) = self.token(tid)
            {
                for &p in self.leading_trivia(tid) {
                    frame.pending.extend_from_slice(self.trivia_bytes(p));
                }
                frame.pending.extend_from_slice(self.span_bytes(tok.span));
                for &p in self.trailing_trivia(tid) {
                    frame.pending.extend_from_slice(self.trivia_bytes(p));
                }
            }
        }
        edits
    }

    fn descendable_range(
        &self,
        parent: NodeId,
        child_idx: usize,
        child_nid: NodeId,
        cursor: usize,
        parent_hi: usize,
    ) -> Option<(usize, usize)> {
        let (p, c) = (self.node(parent)?, self.node(child_nid)?);
        let c_lo = c.origin_lo as usize;
        if c.has_flag(NF::SYNTHETIC) || c_lo < cursor || c_lo > parent_hi {
            return None;
        }
        if let Some(&hi) = self.dirty_origin_hi.get(&child_nid) {
            let end = hi as usize;
            if end >= c_lo && end <= parent_hi {
                return Some((c_lo, end));
            }
        }
        if !p.has_flag(NF::DIRTY) {
            let kids = self.children_of(parent);
            if child_idx + 1 == kids.len() {
                return Some((c_lo, parent_hi));
            }
            let next = kids[child_idx + 1];
            let next_lo = if let Some(nn) = next.as_node() {
                let node = self.node(nn)?;
                (!node.has_flag(NF::SYNTHETIC) && self.first_token(nn).is_some())
                    .then_some(node.origin_lo as usize)
            } else {
                next.as_token()
                    .and_then(|t| self.clean_token_origin_range(t))
                    .map(|r| r.start)
            }?;
            return (next_lo >= c_lo && next_lo <= parent_hi).then_some((c_lo, next_lo));
        }
        if !c.has_flag(NF::DIRTY) {
            let end = self
                .clean_token_origin_range(self.last_token(child_nid)?)?
                .end;
            return (end >= c_lo && end <= parent_hi).then_some((c_lo, end));
        }
        None
    }
}

#[inline]
fn push_edit(
    src: &[u8],
    mut start: usize,
    mut end: usize,
    mut replacement: Vec<u8>,
    edits: &mut Vec<TextEdit>,
) {
    if let Some(orig) = src.get(start..end) {
        let is_cont = |b: Option<&u8>| b.is_some_and(|&x| (x & 0xC0) == 0x80);
        let mut pfx = orig
            .iter()
            .zip(&replacement)
            .take_while(|(a, b)| a == b)
            .count();
        while pfx > 0 && (is_cont(orig.get(pfx)) || is_cont(replacement.get(pfx))) {
            pfx -= 1;
        }
        if pfx > 0 {
            start += pfx;
            replacement.drain(..pfx);
        }
        let orig = &src[start..end];
        let mut sfx = orig
            .iter()
            .rev()
            .zip(replacement.iter().rev())
            .take_while(|(a, b)| a == b)
            .count();
        while sfx > 0
            && (is_cont(orig.get(orig.len() - sfx))
                || is_cont(replacement.get(replacement.len() - sfx)))
        {
            sfx -= 1;
        }
        if sfx > 0 {
            end -= sfx;
            replacement.truncate(replacement.len() - sfx);
        }
    }
    if start != end || !replacement.is_empty() {
        edits.push(TextEdit {
            start,
            end,
            replacement,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cst::source::{SourceBuf, SourceEncoding, SpanRef};
    use crate::model::cst::tree::CstBuilder;
    use crate::model::cst::{FormatId, node_flags};

    fn build_two_member_json() -> (CstTree, NodeId, TokenId) {
        let raw = b"{\"a\": 1, \"b\": 2}".to_vec();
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
            SpanRef::source(1, 3).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(4, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 5, 1).unwrap()],
        )
        .unwrap();
        b.push_token(
            TokenKind::NUMBER,
            0,
            SpanRef::source(6, 1).unwrap(),
            &[],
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
        b.finish_node().unwrap();
        b.start_node(SyntaxKind::MEMBER, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::STRING,
            0,
            SpanRef::source(9, 3).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(12, 1).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Space, false, 13, 1).unwrap()],
        )
        .unwrap();
        let val_b = b
            .push_token(
                TokenKind::NUMBER,
                0,
                SpanRef::source(14, 1).unwrap(),
                &[],
                &[],
            )
            .unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(15, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        (b.finish().unwrap(), obj, val_b)
    }

    #[test]
    fn three_tier_renderer_and_minimal_edits() {
        let (mut tree, obj, val_b) = build_two_member_json();
        assert!(tree.is_clean());
        assert!(matches!(tree.render_cow(), Cow::Borrowed(_)));
        assert!(tree.render_edits().is_empty());
        let h_before = tree.provenance_handle(obj, 0x55);

        let val_owner = tree.find_token_parent(val_b).unwrap();
        let mut ed = BatchEditor::new(&mut tree);
        ed.replace_token_bytes_in(val_owner, val_b, b"999".to_vec());
        assert_eq!(ed.commit().unwrap().dirty_tokens, 1);

        assert!(!tree.is_clean());
        let edits = tree.render_edits();
        assert_eq!(edits.len(), 1);
        assert_eq!(
            (
                edits[0].start,
                edits[0].end,
                edits[0].replacement.as_slice()
            ),
            (14, 15, b"999".as_slice())
        );
        let rendered = tree.render();
        assert_eq!(rendered, b"{\"a\": 1, \"b\": 999}");
        assert_eq!(apply_edits(tree.source().as_bytes(), &edits), rendered);
        assert_ne!(tree.provenance_handle(obj, 0x55), h_before);
    }

    #[test]
    fn text_edit_orig_range_maps_utf16_with_bom() {
        let enc = SourceEncoding::Utf16Le { has_bom: true };
        let raw = SourceBuf::encode_from_utf8("{\"k\":\"😀\"}".as_bytes(), enc).unwrap();
        let src = SourceBuf::from_encoded(&raw, enc).unwrap();
        let edit = TextEdit {
            start: 6,
            end: 10,
            replacement: b"ok".to_vec(),
        };
        assert_eq!(edit.orig_range(src.offset_map()), 14..18);
    }

    #[test]
    fn deep_nesting_2000_levels_iterative_no_stack_overflow() {
        const DEPTH: usize = 2000;
        let mut raw = vec![b'['; DEPTH];
        raw.push(b'1');
        raw.resize(DEPTH * 2 + 1, b']');

        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Json, src);
        for i in 0..DEPTH {
            b.start_node(SyntaxKind::ARRAY, node_flags::FLOW, 0)
                .unwrap();
            b.push_token(
                TokenKind::PUNCT,
                0,
                SpanRef::source(i, 1).unwrap(),
                &[],
                &[],
            )
            .unwrap();
        }
        let leaf = b
            .push_token(
                TokenKind::NUMBER,
                0,
                SpanRef::source(DEPTH, 1).unwrap(),
                &[],
                &[],
            )
            .unwrap();
        for i in (0..DEPTH).rev() {
            b.push_token(
                TokenKind::PUNCT,
                0,
                SpanRef::source(DEPTH + 1 + (DEPTH - 1 - i), 1).unwrap(),
                &[],
                &[],
            )
            .unwrap();
            b.finish_node().unwrap();
        }
        let mut tree = b.finish().unwrap();
        assert_eq!(tree.render(), raw);

        let leaf_owner = tree.find_token_parent(leaf).unwrap();
        let mut ed = BatchEditor::new(&mut tree);
        ed.replace_token_bytes_in(leaf_owner, leaf, b"42".to_vec());
        ed.commit().unwrap();

        let edits = tree.render_edits();
        assert_eq!(edits.len(), 1);
        assert_eq!(
            (
                edits[0].start,
                edits[0].end,
                edits[0].replacement.as_slice()
            ),
            (DEPTH, DEPTH + 1, b"42".as_slice())
        );
        let rendered = tree.render();
        assert_eq!(apply_edits(&raw, &edits), rendered);
    }

    #[test]
    fn splice_children_and_replace_subtree_emit_minimal_edits() {
        let (mut tree, obj, _) = build_two_member_json();
        let mut ed = BatchEditor::new(&mut tree);
        let k = ed
            .alloc_synth_token(TokenKind::STRING, 0, b"\"c\"", &[], &[])
            .unwrap();
        let sp = ed.make_synth_trivia(TriviaKind::Space, b" ").unwrap();
        let col = ed
            .alloc_synth_token(TokenKind::PUNCT, 0, b":", &[], &[sp])
            .unwrap();
        let v = ed
            .alloc_synth_token(TokenKind::NUMBER, 0, b"3", &[], &[])
            .unwrap();
        let member_c = ed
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
        ed.replace_subtree(obj, 2, ChildId::node(member_c).unwrap());
        ed.commit().unwrap();

        let edits = tree.render_edits();
        assert_eq!(edits.len(), 1);
        assert_eq!(edits[0].start, 10);
        assert_eq!(edits[0].end, 15);
        assert_eq!(edits[0].replacement, b"c\": 3");
        let rendered = tree.render();
        assert_eq!(rendered, b"{\"a\": 1, \"c\": 3}");
        assert_eq!(apply_edits(tree.source().as_bytes(), &edits), rendered);

        // `set_node_kind_flags` preserves `node_flags::SYNTHETIC`.
        let mut ed2 = BatchEditor::new(&mut tree);
        ed2.set_node_kind_flags(member_c, SyntaxKind::ENTRY, node_flags::FLOW);
        ed2.commit().unwrap();
        let n = tree.node(member_c).unwrap();
        assert_eq!(n.syntax_kind(), SyntaxKind::ENTRY);
        assert!(n.has_flag(node_flags::SYNTHETIC));
        assert!(n.has_flag(node_flags::DIRTY));
    }

    #[test]
    fn sparse_dirty_children_overlay_avoids_slab_growth_and_preserves_dirty_origin_hi() {
        let (mut tree, obj, val_b) = build_two_member_json();
        assert!(tree.dirty_children.is_empty());
        assert!(tree.dirty_origin_hi.is_empty());
        let slab_len_clean = tree.children_slab().len();

        // Repeated splices on `obj` mutate `dirty_children` in-place with zero slab growth.
        let mut inserted_nodes = Vec::new();
        for _ in 0..200usize {
            let mut ed = BatchEditor::new(&mut tree);
            let tok = ed
                .alloc_synth_token(TokenKind::NUMBER, 0, b", 0", &[], &[])
                .unwrap();
            let cid = ChildId::token(tok).unwrap();
            inserted_nodes.push(cid);
            let pos = ed.tree().children_of(obj).len() - 1;
            ed.insert_child(obj, pos, cid);
            ed.commit().unwrap();
        }
        assert_eq!(tree.children_slab().len(), slab_len_clean);
        assert_eq!(tree.dirty_children.len(), 1);
        assert_eq!(tree.children_of(obj).len(), 4 + 200);

        // Modifying a token inside member_b while `obj` is ALSO structurally DIRTY still descends
        // via `dirty_origin_hi` and emits minimal edits without rewriting untouched member_a.
        let owner_b = tree.find_token_parent(val_b).unwrap();
        let mut ed = BatchEditor::new(&mut tree);
        ed.replace_token_bytes_in(owner_b, val_b, b"77".to_vec());
        ed.commit().unwrap();
        let edits = tree.render_edits();
        // Untouched prefix `{"a": 1, "b": ` (bytes 0..14) must not be touched by any edit!
        assert!(edits.iter().all(|e| e.start >= 14), "edits={edits:?}");
        assert_eq!(apply_edits(tree.source().as_bytes(), &edits), tree.render());
    }
}
