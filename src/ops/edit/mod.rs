//! Unified format-aware byte-preserving document editing session ([`EditSession`]).

#![forbid(unsafe_code)]

/// Unified target resolution for paths, direct CST nodes, and tape provenance handles.
pub mod path;
/// Post-commit round-trip, edit-application, and tape-equivalence verifier.
pub mod verify;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::TreeTape;
use crate::model::cst::driver::{CstEditDriver, DeleteOutcome, HoistedComment, MutationKind};
use crate::model::cst::editor::{BatchEditor, TapeProvenance, TextEdit, apply_edits};
use crate::model::cst::layout::ScalarEdit;
use crate::model::cst::source::{SourceBuf, SourceEncoding};
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaPiece};
use crate::model::cst::trivia::CommentPolicy;
use crate::model::facts::{FactMask, TreeFacts};

pub use crate::model::cst::FormatId;
pub use crate::model::cst::driver::{
    FactEdit, FactSelector, InsertSpec, Position, UnshareEvent, ValueSpec,
};
pub use crate::model::cst::layout::EditError;
pub use path::{EditStep, EditTarget};

/// Resolves the active [`CstEditDriver`] for `format`.
pub(crate) fn driver_for_format(format: FormatId) -> Result<&'static dyn CstEditDriver, EditError> {
    match format {
        #[cfg(feature = "fmt-json")]
        FormatId::Json | FormatId::Jsonc | FormatId::Json5 => {
            use crate::formats::json::cst::{JsonDialect, json_driver};
            Ok(json_driver(
                JsonDialect::from_format_id(format).ok_or(EditError::InvalidTarget)?,
            ))
        }
        #[cfg(feature = "fmt-yaml")]
        FormatId::Yaml => Ok(crate::formats::yaml::cst::yaml_driver()),
        #[cfg(feature = "fmt-xml")]
        FormatId::Xml => Ok(crate::formats::xml::cst::xml_driver()),
        #[cfg(not(all(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml")))]
        _ => Err(EditError::InvalidTarget),
    }
}

/// Converts a live CST into `target_format` bytes, returning dropped semantic facts.
fn convert_tree_to_format(
    tree: &CstTree,
    target_format: FormatId,
) -> Result<(Vec<u8>, FactMask), EditError> {
    match (tree.format(), target_format) {
        #[cfg(feature = "fmt-json")]
        (FormatId::Json | FormatId::Jsonc | FormatId::Json5, FormatId::Json) => {
            crate::formats::json::cst::convert_cst_to_strict_json(tree)
        }
        #[cfg(feature = "fmt-json")]
        (FormatId::Json, FormatId::Jsonc | FormatId::Json5)
        | (FormatId::Jsonc, FormatId::Json5) => Ok((tree.render(), FactMask::NONE)),
        #[cfg(feature = "fmt-yaml")]
        (FormatId::Yaml, FormatId::Json | FormatId::Jsonc | FormatId::Json5) => {
            crate::formats::yaml::cst::convert_yaml_to_json(tree)
        }
        #[cfg(feature = "fmt-xml")]
        (FormatId::Xml, FormatId::Json) => crate::formats::xml::cst::convert_xml_to_json(tree),
        _ => Err(EditError::InvalidTarget),
    }
}

/// Options controlling [`EditSession::commit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditOptions {
    /// Permit layout reflow when formatting overrides are requested.
    pub reflow: bool,
    /// Allow unsharing YAML anchor/alias targets during edits.
    pub edit_anchors: bool,
    /// Controls whether detached comments (`>= 2` newlines) are preserved or deleted on removal.
    pub comment_policy: CommentPolicy,
    /// Optional space indentation width when `reflow` is enabled.
    pub indent: Option<usize>,
    /// Use tab indentation instead of spaces when `reflow` is enabled.
    pub tab: bool,
    /// Optional cross-spec output format (e.g. `Some(FormatId::Json)` to strip JSONC comments).
    pub target_format: Option<FormatId>,
    /// Run the post-commit CST verifier before returning.
    pub verify: bool,
}

impl Default for EditOptions {
    #[inline]
    fn default() -> Self {
        Self {
            reflow: false,
            edit_anchors: false,
            comment_policy: CommentPolicy::PreserveDetached,
            indent: None,
            tab: false,
            target_format: None,
            verify: false,
        }
    }
}

/// Output of [`EditSession::commit`], pairing rendered UTF-8 bytes with minimal [`TextEdit`]s,
/// dropped facts, and original source encoding metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitResult {
    /// Final normalized UTF-8 document bytes.
    pub bytes: Vec<u8>,
    /// Minimal sorted non-overlapping byte-range edits relative to epoch-0 UTF-8 source.
    pub edits: Vec<TextEdit>,
    /// Semantic fact kinds dropped due to cross-spec conversion.
    pub dropped: FactMask,
    /// Any YAML anchor/alias unsharing events triggered.
    pub unshared: Vec<UnshareEvent>,
    /// Original document encoding and BOM state.
    pub encoding: SourceEncoding,
}

impl CommitResult {
    /// Re-encodes [`Self::bytes`] into [`Self::encoding`] (restoring UTF-16LE/BE and/or BOM).
    #[must_use]
    pub fn render_original_encoding(&self) -> Vec<u8> {
        SourceBuf::encode_from_utf8(&self.bytes, self.encoding)
            .unwrap_or_else(|_| self.bytes.clone())
    }
}

/// Stateful, format-aware, byte-preserving document editor built directly over [`CstTree`].
#[derive(Debug, Clone)]
pub struct EditSession {
    format: FormatId,
    driver: &'static dyn CstEditDriver,
    tree: CstTree,
    comment_policy: CommentPolicy,
    edit_anchors: bool,
    pending_unshared: Vec<UnshareEvent>,
    hoisted_detached: Vec<HoistedComment>,
}

impl EditSession {
    /// Parses UTF-8 bytes without BOM into an [`EditSession`].
    pub fn parse(src: &[u8], format: FormatId) -> Result<Self, EditError> {
        Self::from_source_buf(SourceBuf::from_utf8(src.to_vec())?, format)
    }

    /// Decodes `raw` bytes using `encoding` (or auto-detected BOM encoding when `None`).
    pub fn parse_encoded(
        raw: &[u8],
        encoding: Option<SourceEncoding>,
        format: FormatId,
    ) -> Result<Self, EditError> {
        let enc = encoding.unwrap_or_else(|| SourceBuf::detect_encoding(raw));
        Self::from_source_buf(SourceBuf::from_encoded(raw, enc)?, format)
    }

    fn from_source_buf(buf: SourceBuf, format: FormatId) -> Result<Self, EditError> {
        let driver = driver_for_format(format)?;
        Ok(Self {
            format,
            driver,
            tree: driver.parse(buf)?,
            comment_policy: CommentPolicy::PreserveDetached,
            edit_anchors: false,
            pending_unshared: Vec::new(),
            hoisted_detached: Vec::new(),
        })
    }

    /// Shared reference to the live [`CstTree`].
    #[inline]
    #[must_use]
    pub fn tree(&self) -> &CstTree {
        &self.tree
    }

    /// Returns the session's [`FormatId`].
    #[inline]
    #[must_use]
    pub const fn format(&self) -> FormatId {
        self.format
    }

    /// Sets the default [`CommentPolicy`] used by [`Self::delete`] and [`Self::move_node`].
    #[inline]
    pub fn set_comment_policy(&mut self, policy: CommentPolicy) {
        self.comment_policy = policy;
    }

    /// Enables or disables automatic YAML alias/anchor unsharing during mutating edits.
    #[inline]
    pub fn set_edit_anchors(&mut self, allow: bool) {
        self.edit_anchors = allow;
    }

    /// Resolves `target` to a live CST [`ChildId`].
    pub fn resolve(&mut self, target: EditTarget<'_>) -> Result<ChildId, EditError> {
        path::resolve_target_with_driver(
            &mut self.tree,
            self.driver,
            target,
            path::ResolveMode::Read,
        )
    }

    /// Projects a [`TreeTape`], optional [`TreeFacts`], and [`TapeProvenance`] map from the live CST.
    pub fn project_tape(
        &self,
    ) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        self.driver.project_tape(&self.tree)
    }

    /// Resolves a [`TapeProvenance`] handle from [`Self::project_tape`] to a live CST [`ChildId`]
    /// for read-only inspection (refuses YAML aliases/inherited merge keys with
    /// [`EditError::AliasUnshare`]).
    pub fn resolve_provenance(&self, entry: TapeProvenance) -> Result<ChildId, EditError> {
        path::resolve_provenance_read(&self.tree, entry)
    }

    /// Resolves a [`TapeProvenance`] handle from [`Self::project_tape`] to a live mutable CST
    /// [`ChildId`], automatically unsharing YAML aliases or merge-inherited keys when
    /// [`Self::set_edit_anchors`] is enabled.
    pub fn resolve_provenance_for_edit(
        &mut self,
        entry: TapeProvenance,
    ) -> Result<ChildId, EditError> {
        self.driver.resolve_provenance_mut(
            &mut self.tree,
            entry,
            self.edit_anchors,
            &mut self.pending_unshared,
        )
    }

    fn resolve_for_mutation(&mut self, target: EditTarget<'_>) -> Result<ChildId, EditError> {
        path::resolve_target_with_driver(
            &mut self.tree,
            self.driver,
            target,
            path::ResolveMode::Mutate {
                allow_unshare: self.edit_anchors,
                unshared: &mut self.pending_unshared,
            },
        )
    }

    fn mutate_target<R>(
        &mut self,
        target: EditTarget<'_>,
        kind: MutationKind,
        op: impl FnOnce(&dyn CstEditDriver, &mut CstTree, ChildId) -> Result<R, EditError>,
    ) -> Result<R, EditError> {
        let cid = self.resolve_for_mutation(target)?;
        let cid = self.driver.prepare_mutation(
            &mut self.tree,
            cid,
            kind,
            self.edit_anchors,
            &mut self.pending_unshared,
        )?;
        op(self.driver, &mut self.tree, cid)
    }

    /// Replaces the value at `target` with `value`, preserving surrounding whitespace and comments.
    pub fn set(&mut self, target: EditTarget<'_>, value: ValueSpec) -> Result<(), EditError> {
        self.mutate_target(target, MutationKind::ValueReplace, |d, t, c| {
            d.set(t, c, value)
        })
    }

    /// Applies a [`ScalarEdit`] (`Logical` or `RawToken`) to the scalar at `target`.
    pub fn set_scalar(
        &mut self,
        target: EditTarget<'_>,
        edit: ScalarEdit<'_>,
    ) -> Result<(), EditError> {
        match edit {
            ScalarEdit::Logical(s) => self.set(target, ValueSpec::String(String::from(s))),
            ScalarEdit::RawToken(raw) => self.replace_raw(target, raw),
        }
    }

    /// Inserts a new member or item into `container` at `pos`, inheriting style and spacing.
    pub fn insert(
        &mut self,
        container: EditTarget<'_>,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError> {
        self.mutate_target(container, MutationKind::ContainerMutate, |d, t, c| {
            d.insert(t, c, pos, spec)
        })
    }

    /// Deletes the member or array item at `target` using the session's [`CommentPolicy`].
    pub fn delete(&mut self, target: EditTarget<'_>) -> Result<(), EditError> {
        self.delete_inner(target, self.comment_policy, true)
    }

    /// Deletes the member or array item at `target` using an explicit [`CommentPolicy`].
    pub fn delete_with_policy(
        &mut self,
        target: EditTarget<'_>,
        policy: CommentPolicy,
    ) -> Result<(), EditError> {
        self.delete_inner(target, policy, false)
    }

    fn delete_inner(
        &mut self,
        target: EditTarget<'_>,
        policy: CommentPolicy,
        record: bool,
    ) -> Result<(), EditError> {
        let outcome = self.mutate_target(target, MutationKind::DeleteEntry, |d, t, c| {
            d.delete(t, c, policy)
        })?;
        self.record_delete_outcome(outcome, policy, record);
        Ok(())
    }

    fn record_delete_outcome(
        &mut self,
        outcome: DeleteOutcome,
        policy: CommentPolicy,
        record: bool,
    ) {
        if let Some(ft) = outcome.deleted_first_token {
            if policy == CommentPolicy::DeleteAttached || record || outcome.hoisted.is_none() {
                self.hoisted_detached.retain(|h| h.token != ft);
            } else if let Some(ref new_h) = outcome.hoisted {
                for h in self.hoisted_detached.iter_mut().filter(|h| h.token == ft) {
                    (h.owner, h.token) = (new_h.owner, new_h.token);
                }
            }
        }
        if record
            && policy == CommentPolicy::PreserveDetached
            && let Some(h) = outcome.hoisted
        {
            self.hoisted_detached.push(h);
        }
    }

    /// Renames an object member key in place, inheriting its quote / unquoted identifier style.
    pub fn rename(&mut self, target: EditTarget<'_>, new_key: &str) -> Result<(), EditError> {
        self.mutate_target(target, MutationKind::RenameKey, |d, t, c| {
            d.rename(t, c, new_key)
        })
    }

    /// Replaces the value at `target` with a validated raw syntax fragment.
    pub fn replace_raw(&mut self, target: EditTarget<'_>, raw: &str) -> Result<(), EditError> {
        self.mutate_target(target, MutationKind::ValueReplace, |d, t, c| {
            d.replace_raw(t, c, raw)
        })
    }

    /// Reorders direct members/items of `container` according to the permutation `new_order`.
    pub fn reorder(
        &mut self,
        container: EditTarget<'_>,
        new_order: &[usize],
    ) -> Result<(), EditError> {
        self.mutate_target(container, MutationKind::ContainerMutate, |d, t, c| {
            d.reorder(t, c, new_order)
        })
    }

    /// Moves a member or item from `src` into `dst_container` at `pos`.
    pub fn move_node(
        &mut self,
        src: EditTarget<'_>,
        dst_container: EditTarget<'_>,
        pos: Position,
    ) -> Result<(), EditError> {
        let sc = self.resolve_for_mutation(src)?;
        let sc = self.driver.prepare_mutation(
            &mut self.tree,
            sc,
            MutationKind::DeleteEntry,
            self.edit_anchors,
            &mut self.pending_unshared,
        )?;
        let dc = self.resolve_for_mutation(dst_container)?;
        let dc = self.driver.prepare_mutation(
            &mut self.tree,
            dc,
            MutationKind::ContainerMutate,
            self.edit_anchors,
            &mut self.pending_unshared,
        )?;
        let pol = self.comment_policy;
        let outcome = self.driver.move_node(&mut self.tree, sc, dc, pos, pol)?;
        self.record_delete_outcome(outcome, pol, true);
        Ok(())
    }

    /// Sets a comment or format metadata fact on `target`.
    pub fn set_fact(&mut self, target: EditTarget<'_>, fact: FactEdit) -> Result<(), EditError> {
        let is_yaml_anchor = matches!(fact, FactEdit::YamlAnchor(_));
        self.mutate_target(
            target,
            MutationKind::FactMutate { is_yaml_anchor },
            |d, t, c| d.set_fact(t, c, fact),
        )
    }

    /// Removes comments or format metadata from the selected fact zone on `target`.
    pub fn delete_fact(
        &mut self,
        target: EditTarget<'_>,
        selector: FactSelector,
    ) -> Result<(), EditError> {
        let is_yaml_anchor = matches!(selector, FactSelector::YamlAnchor);
        self.mutate_target(
            target,
            MutationKind::FactMutate { is_yaml_anchor },
            |d, t, c| d.delete_fact(t, c, selector),
        )
    }

    /// Formats a flow container subtree into pretty-printed multiline block layout.
    pub fn flow_to_block(
        &mut self,
        target: EditTarget<'_>,
        indent: usize,
        tab: bool,
    ) -> Result<(), EditError> {
        self.mutate_target(target, MutationKind::LayoutConvert, |d, t, c| {
            d.flow_to_block(t, c, indent, tab)
        })
    }

    /// Collapses a multiline container subtree into compact single-line flow layout.
    pub fn block_to_flow(&mut self, target: EditTarget<'_>) -> Result<(), EditError> {
        self.mutate_target(target, MutationKind::LayoutConvert, |d, t, c| {
            d.block_to_flow(t, c)
        })
    }

    /// Finalizes the editing session, returning UTF-8 bytes, minimal [`TextEdit`]s, and metadata.
    pub fn commit(&mut self, opts: EditOptions) -> Result<CommitResult, EditError> {
        if !opts.edit_anchors && !self.pending_unshared.is_empty() {
            return Err(EditError::AliasUnshare);
        }
        let hoisted = core::mem::take(&mut self.hoisted_detached);
        if opts.comment_policy == CommentPolicy::DeleteAttached && !hoisted.is_empty() {
            strip_hoisted_comments(&mut self.tree, &hoisted)?;
        }
        if opts.reflow && (opts.indent.is_some() || opts.tab) {
            self.driver
                .reflow_root(&mut self.tree, opts.indent.unwrap_or(2), opts.tab)?;
        }
        let target_fmt = opts.target_format.unwrap_or(self.format);
        let (cross_spec, encoding) = (target_fmt != self.format, self.tree.source().encoding());
        let (bytes, edits, extra_dropped) = if cross_spec {
            let (bytes, dropped) = convert_tree_to_format(&self.tree, target_fmt)?;
            let edits = if bytes == self.tree.source().as_bytes() {
                Vec::new()
            } else {
                vec![TextEdit {
                    start: 0,
                    end: self.tree.source().len(),
                    replacement: bytes.clone(),
                }]
            };
            (bytes, edits, dropped)
        } else if self.tree.is_clean() {
            (
                self.tree.source().as_bytes().to_vec(),
                Vec::new(),
                FactMask::NONE,
            )
        } else {
            let edits = self.tree.render_edits();
            let bytes = apply_edits(self.tree.source().as_bytes(), &edits);
            (bytes, edits, FactMask::NONE)
        };
        let result = CommitResult {
            bytes,
            edits,
            dropped: extra_dropped,
            unshared: core::mem::take(&mut self.pending_unshared),
            encoding,
        };
        if opts.verify {
            verify::verify_commit(&self.tree, target_fmt, &result, cross_spec)?;
        }
        Ok(result)
    }
}

/// Strips exact hoisted [`TriviaPiece`] subsequences from live anchor tokens without double-slicing.
fn strip_hoisted_comments(tree: &mut CstTree, hoisted: &[HoistedComment]) -> Result<(), EditError> {
    let mut updates: Vec<(NodeId, TokenId, Vec<TriviaPiece>, bool)> = Vec::new();
    for h in hoisted {
        let Ok(tok_cid) = ChildId::token(h.token) else {
            continue;
        };
        if h.pieces.is_empty()
            || !tree.is_node_reachable_from_root(h.owner)
            || !tree.children_of(h.owner).contains(&tok_cid)
        {
            continue;
        }
        let slot = updates
            .iter()
            .position(|(_, t, _, _)| *t == h.token)
            .unwrap_or_else(|| {
                updates.push((
                    h.owner,
                    h.token,
                    tree.leading_trivia(h.token).to_vec(),
                    false,
                ));
                updates.len() - 1
            });
        let lead = &mut updates[slot].2;
        if let Some(pos) = lead.windows(h.pieces.len()).position(|w| w == h.pieces) {
            lead.drain(pos..pos + h.pieces.len());
            updates[slot].3 = true;
        }
    }
    let (mut ed, mut any) = (BatchEditor::new(tree), false);
    for (owner, token, lead, changed) in updates {
        if changed {
            ed.replace_trivia_in(owner, token, Some(lead), None);
            any = true;
        }
    }
    if any {
        ed.commit()?;
    }
    Ok(())
}

#[cfg(all(test, feature = "fmt-json"))]
mod tests {
    use super::*;

    #[test]
    fn edit_session_basic_roundtrip_and_strict_conversion() {
        let raw = b"{\n  \"a\": 1, // keep\n  \"b\": 'hi'\n}\n";
        let mut s = EditSession::parse(raw, FormatId::Json5).expect("parse");
        s.set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(42))
            .expect("set");
        s.insert(
            EditTarget::Path(&[]),
            Position::Last,
            InsertSpec::Member {
                key: String::from("c"),
                value: ValueSpec::Array(vec![ValueSpec::Bool(true), ValueSpec::Null]),
            },
        )
        .expect("insert");
        let res = s
            .commit(EditOptions {
                verify: true,
                ..Default::default()
            })
            .expect("commit");
        assert!(res.bytes.windows(16).any(|w| w == b"\"a\": 42, // keep"));
        let strict = s
            .commit(EditOptions {
                target_format: Some(FormatId::Json),
                verify: true,
                ..Default::default()
            })
            .expect("strict");
        assert!(strict.dropped.contains(FactMask::COMMENT | FactMask::STYLE));
    }
}
