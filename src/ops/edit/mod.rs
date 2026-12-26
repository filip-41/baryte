//! Unified format-aware byte-preserving document editing session ([`EditSession`]).

#![forbid(unsafe_code)]

#[cfg(feature = "fmt-json")]
pub(crate) mod fast_json;
/// Unified target resolution for paths, direct CST nodes, and tape provenance handles.
#[doc(hidden)]
pub mod path;
/// Post-commit round-trip, edit-application, and tape-equivalence verifier.
#[doc(hidden)]
pub mod verify;

use alloc::collections::BTreeSet;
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
    crate::formats::dispatch::cst_driver(format).ok_or(EditError::InvalidTarget)
}

/// Converts a live CST into `target_format` bytes, returning dropped semantic facts.
fn convert_tree_to_format(
    tree: &CstTree,
    driver: &dyn CstEditDriver,
    target_format: FormatId,
) -> Result<(Vec<u8>, FactMask), EditError> {
    use crate::model::write::{WriteError, WriteOptions};
    if tree.format().is_strict_subset_of(target_format) {
        return Ok((tree.render(), FactMask::NONE));
    }
    match (tree.format(), target_format) {
        #[cfg(feature = "fmt-json")]
        (FormatId::Jsonc | FormatId::Json5, FormatId::Json) => {
            return crate::formats::json::cst::convert_cst_to_strict_json(tree);
        }
        #[cfg(feature = "fmt-yaml")]
        (FormatId::Yaml, FormatId::Json | FormatId::Jsonc | FormatId::Json5) => {
            return crate::formats::yaml::cst::convert_yaml_to_json(tree);
        }
        #[cfg(feature = "fmt-xml")]
        (FormatId::Xml, FormatId::Json) => {
            return crate::formats::xml::cst::convert_xml_to_json(tree);
        }
        _ => {}
    }
    let map_we = |e: WriteError| match e {
        WriteError::UnsupportedValue(_) => EditError::UnspellableValue,
        _ => EditError::InvalidTarget,
    };
    let wfmt = match target_format {
        FormatId::Jsonc | FormatId::Json5 => FormatId::Json,
        other => other,
    };
    let (tape, facts, _) = driver.project_tape(tree)?;
    let mut writer =
        crate::formats::make_tree_writer(wfmt, WriteOptions::default()).map_err(map_we)?;
    let mut out = Vec::new();
    let r1 = writer
        .write_tree(&tape, facts.as_ref(), &mut out)
        .map_err(map_we)?;
    let r2 = writer.finish(&mut out).map_err(map_we)?;
    Ok((out, r1.dropped_facts | r2.dropped_facts))
}

/// Single path-addressed mutation inside an atomic [`EditSession::apply_batch`] call.
#[derive(Debug, Clone)]
pub enum BatchEditOp<'a> {
    /// Replaces the value at `path` with `value`.
    Set {
        /// Target path.
        path: &'a [EditStep<'a>],
        /// Replacement value.
        value: ValueSpec,
    },
    /// Replaces the value at `path` with a validated raw syntax fragment.
    ReplaceRaw {
        /// Target path.
        path: &'a [EditStep<'a>],
        /// Validated raw syntax bytes.
        raw: &'a str,
    },
    /// Inserts a member or item into `container` at `pos`.
    Insert {
        /// Container path.
        container: &'a [EditStep<'a>],
        /// Insertion position.
        pos: Position,
        /// Member or item to insert.
        spec: InsertSpec,
    },
    /// Deletes the member or item at `path`.
    Delete {
        /// Target path.
        path: &'a [EditStep<'a>],
    },
    /// Renames the member at `path` to `new_key`.
    Rename {
        /// Target path.
        path: &'a [EditStep<'a>],
        /// Replacement key name.
        new_key: &'a str,
    },
    /// Moves a member or item from `src` into `dst_container` at `pos`.
    Move {
        /// Source member or array item target.
        src: EditTarget<'a>,
        /// Destination container target.
        dst_container: EditTarget<'a>,
        /// Target insertion position inside `dst_container`.
        pos: Position,
    },
    /// Sets a comment or format metadata fact on `path`.
    SetFact {
        /// Target path.
        path: &'a [EditStep<'a>],
        /// Fact payload.
        fact: FactEdit,
    },
    /// Removes comments or format metadata from `path`.
    DeleteFact {
        /// Target path.
        path: &'a [EditStep<'a>],
        /// Fact zone selector.
        selector: FactSelector,
    },
}

/// Target-addressed mutation (supporting direct CST [`ChildId`]s and paths) inside an atomic
/// [`EditSession::apply_targeted_batch`] call.
#[derive(Debug, Clone)]
pub enum TargetedEditOp<'a> {
    /// Replaces the value at `target` with `value`.
    Set {
        /// Target node or path.
        target: EditTarget<'a>,
        /// Replacement value.
        value: ValueSpec,
    },
    /// Sets an existing leaf or inserts a missing object member at `path`, optionally creating
    /// missing intermediate object containers when `autovivify` is `true`.
    SetPath {
        /// Logical path from document root.
        path: &'a [EditStep<'a>],
        /// Replacement or inserted value.
        value: ValueSpec,
        /// Create missing intermediate `{}` objects when `true`.
        autovivify: bool,
    },
    /// Inserts a member or item into `container` at `pos`.
    Insert {
        /// Container target.
        container: EditTarget<'a>,
        /// Insertion position.
        pos: Position,
        /// Member or item to insert.
        spec: InsertSpec,
    },
    /// Deletes the member or item at `target`.
    Delete {
        /// Target node or path.
        target: EditTarget<'a>,
    },
    /// Renames the member at `target` to `new_key`.
    Rename {
        /// Target member node or path.
        target: EditTarget<'a>,
        /// Replacement key name.
        new_key: &'a str,
    },
    /// Moves a member or item from `src` into `dst_container` at `pos`.
    Move {
        /// Source member or array item target.
        src: EditTarget<'a>,
        /// Destination container target.
        dst_container: EditTarget<'a>,
        /// Target insertion position inside `dst_container`.
        pos: Position,
    },
    /// Sets a comment or format metadata fact on `target`.
    SetFact {
        /// Target node or path.
        target: EditTarget<'a>,
        /// Fact payload.
        fact: FactEdit,
    },
    /// Removes comments or format metadata from `target`.
    DeleteFact {
        /// Target node or path.
        target: EditTarget<'a>,
        /// Fact zone selector.
        selector: FactSelector,
    },
}

/// Options controlling [`EditSession::commit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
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

#[cfg(feature = "__columnar")]
impl ValueSpec {
    /// Converts an owned [`crate::model::columnar::ScalarValue`] into a [`ValueSpec`].
    #[must_use]
    pub fn from_scalar(v: &crate::model::columnar::ScalarValue) -> Self {
        use crate::model::columnar::ScalarValue;
        match v {
            ScalarValue::Null | ScalarValue::Absent => Self::Null,
            ScalarValue::Bool(b) => Self::Bool(*b),
            ScalarValue::Int32(i) => Self::Int(i64::from(*i)),
            ScalarValue::Int64(i) => Self::Int(*i),
            ScalarValue::UInt64(u) => i64::try_from(*u).map_or(Self::Float(*u as f64), Self::Int),
            ScalarValue::Float64(f) => Self::Float(*f),
            ScalarValue::Utf8(s) => Self::String(s.clone()),
            ScalarValue::List(xs) => Self::Array(xs.iter().map(Self::from_scalar).collect()),
            ScalarValue::Struct(fs) => Self::Object(
                fs.iter()
                    .map(|(k, val)| (String::from(k.as_ref()), Self::from_scalar(val)))
                    .collect(),
            ),
            other => Self::String(alloc::format!("{other:?}")),
        }
    }
}

impl CommitResult {
    /// Re-encodes [`Self::bytes`] into [`Self::encoding`] (restoring UTF-16LE/BE and/or BOM).
    #[must_use]
    pub fn render_original_encoding(&self) -> Vec<u8> {
        if matches!(self.encoding, SourceEncoding::Utf8 { has_bom: false }) {
            return self.bytes.clone();
        }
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

macro_rules! delegate_edit_ops {
    ($(
        $(#[$meta:meta])*
        pub fn $name:ident(&mut self, $target:ident: EditTarget<'_> $(, $arg:ident: $ty:ty)*) -> Result<$ret:ty, EditError>
            => $kind:expr;
    )*) => {
        $(
            $(#[$meta])*
            pub fn $name(&mut self, $target: EditTarget<'_> $(, $arg: $ty)*) -> Result<$ret, EditError> {
                self.mutate_target($target, $kind, |d, t, c| d.$name(t, c $(, $arg)*))
            }
        )*
    };
}

macro_rules! dispatch_common_op {
    ($self:ident, $op:expr, $e:ident, $tf:ident, $wrap:expr) => {
        match $op {
            $e::Set { $tf, value } => $self.set($wrap(*$tf), value.clone()),
            $e::Insert {
                container,
                pos,
                spec,
            } => $self
                .insert($wrap(*container), *pos, spec.clone())
                .map(|_| ()),
            $e::Delete { $tf } => $self.delete($wrap(*$tf)),
            $e::Rename { $tf, new_key } => $self.rename($wrap(*$tf), new_key),
            $e::Move {
                src,
                dst_container,
                pos,
            } => $self.move_node(*src, *dst_container, *pos),
            $e::SetFact { $tf, fact } => $self.set_fact($wrap(*$tf), fact.clone()),
            $e::DeleteFact { $tf, selector } => $self.delete_fact($wrap(*$tf), selector.clone()),
            _ => unreachable!(),
        }
    };
}

impl EditSession {
    /// Parses UTF-8 bytes without BOM into an [`EditSession`].
    pub fn parse(src: &[u8], format: FormatId) -> Result<Self, EditError> {
        Self::from_source_buf(SourceBuf::from_utf8(src.to_vec())?, format)
    }

    /// Attempts a zero-CST surgical byte-span patch on strict RFC 8259 JSON `raw` bytes for pure
    /// scalar `Set` and/or key `Rename` operations, returning `Ok(Some(commit))` when applicable
    /// or `Ok(None)` when the caller should fall back to [`EditSession::parse_encoded`].
    #[cfg(feature = "fmt-json")]
    pub fn try_fast_json_commit(
        raw: &[u8],
        ops: &[BatchEditOp<'_>],
        opts: EditOptions,
    ) -> Result<Option<CommitResult>, EditError> {
        fast_json::try_fast_json_commit(raw, ops, opts)
    }

    /// Attempts a zero-CST surgical byte-span patch on HCL2 `raw` bytes for static scalar `Set`
    /// operations on top-level or nested attribute/block/object/tuple paths, returning
    /// `Ok(Some(commit))` when applicable or `Ok(None)` when the caller should fall back to
    /// [`EditSession::parse_encoded`].
    #[cfg(feature = "fmt-config")]
    pub fn try_fast_hcl_commit(
        raw: &[u8],
        ops: &[BatchEditOp<'_>],
        opts: EditOptions,
    ) -> Result<Option<CommitResult>, EditError> {
        if ops.is_empty()
            || opts.verify
            || (opts.reflow && (opts.indent.is_some() || opts.tab))
            || opts.target_format.is_some_and(|tf| tf != FormatId::Hcl)
        {
            return Ok(None);
        }
        let Some(sets) = ops
            .iter()
            .map(|op| match op {
                BatchEditOp::Set { path, value } if !path.is_empty() => Some((*path, value)),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        let Some(res) = crate::formats::hcl::fast_edit(raw, &sets)? else {
            return Ok(None);
        };
        Ok(Some(CommitResult {
            bytes: res.bytes,
            edits: res.edits,
            dropped: FactMask::NONE,
            unshared: Vec::new(),
            encoding: res.encoding,
        }))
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

    /// Resolves a [`TapeProvenance`] handle to a live CST [`ChildId`] for read-only inspection.
    pub fn resolve_provenance(&self, entry: TapeProvenance) -> Result<ChildId, EditError> {
        path::resolve_provenance_read(&self.tree, entry)
    }

    /// Resolves a [`TapeProvenance`] handle to a live mutable CST [`ChildId`], unsharing YAML aliases when allowed.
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

    fn resolve_and_prepare(
        &mut self,
        target: EditTarget<'_>,
        kind: MutationKind,
    ) -> Result<ChildId, EditError> {
        let cid = path::resolve_target_with_driver(
            &mut self.tree,
            self.driver,
            target,
            path::ResolveMode::Mutate {
                allow_unshare: self.edit_anchors,
                unshared: &mut self.pending_unshared,
            },
        )?;
        self.driver.prepare_mutation(
            &mut self.tree,
            cid,
            kind,
            self.edit_anchors,
            &mut self.pending_unshared,
        )
    }

    fn with_unshare_rollback<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, EditError>,
    ) -> Result<R, EditError> {
        let saved = self
            .edit_anchors
            .then(|| (self.tree.clone(), self.pending_unshared.len()));
        let res = f(self);
        if res.is_err()
            && let Some((tree, len)) = saved
        {
            self.tree = tree;
            self.pending_unshared.truncate(len);
        }
        res
    }

    fn mutate_target<R>(
        &mut self,
        target: EditTarget<'_>,
        kind: MutationKind,
        op: impl FnOnce(&dyn CstEditDriver, &mut CstTree, ChildId) -> Result<R, EditError>,
    ) -> Result<R, EditError> {
        self.with_unshare_rollback(|s| {
            let cid = s.resolve_and_prepare(target, kind)?;
            op(s.driver, &mut s.tree, cid)
        })
    }

    /// Runs a group of session mutations atomically, rolling back on any error.
    pub fn transaction<E>(&mut self, f: impl FnOnce(&mut Self) -> Result<(), E>) -> Result<(), E> {
        let saved = (
            self.tree.clone(),
            self.pending_unshared.len(),
            self.hoisted_detached.clone(),
        );
        let res = f(self);
        if res.is_err() {
            (self.tree, self.hoisted_detached) = (saved.0, saved.2);
            self.pending_unshared.truncate(saved.1);
        }
        res
    }

    delegate_edit_ops! {
        /// Replaces the value at `target` with `value`, preserving surrounding whitespace and comments.
        pub fn set(&mut self, target: EditTarget<'_>, value: ValueSpec) -> Result<(), EditError>
            => MutationKind::ValueReplace;
        /// Inserts a new member or item into `container` at `pos`, inheriting style and spacing.
        pub fn insert(&mut self, container: EditTarget<'_>, pos: Position, spec: InsertSpec) -> Result<NodeId, EditError>
            => MutationKind::ContainerMutate;
        /// Renames an object member key in place, inheriting its quote / unquoted identifier style.
        pub fn rename(&mut self, target: EditTarget<'_>, new_key: &str) -> Result<(), EditError>
            => MutationKind::RenameKey;
        /// Replaces the value at `target` with a validated raw syntax fragment.
        pub fn replace_raw(&mut self, target: EditTarget<'_>, raw: &str) -> Result<(), EditError>
            => MutationKind::ValueReplace;
        /// Reorders direct members/items of `container` according to the permutation `new_order`.
        pub fn reorder(&mut self, container: EditTarget<'_>, new_order: &[usize]) -> Result<(), EditError>
            => MutationKind::ContainerMutate;
        /// Sets a comment or format metadata fact on `target`.
        pub fn set_fact(&mut self, target: EditTarget<'_>, fact: FactEdit) -> Result<(), EditError>
            => MutationKind::FactMutate {
                is_yaml_anchor: matches!(fact, FactEdit::YamlAnchor(_)),
            };
        /// Removes comments or format metadata from the selected fact zone on `target`.
        pub fn delete_fact(&mut self, target: EditTarget<'_>, selector: FactSelector) -> Result<(), EditError>
            => MutationKind::FactMutate {
                is_yaml_anchor: matches!(selector, FactSelector::YamlAnchor),
            };
        /// Formats a flow container subtree into pretty-printed multiline block layout.
        pub fn flow_to_block(&mut self, target: EditTarget<'_>, indent: usize, tab: bool) -> Result<(), EditError>
            => MutationKind::LayoutConvert;
        /// Collapses a multiline container subtree into compact single-line flow layout.
        pub fn block_to_flow(&mut self, target: EditTarget<'_>) -> Result<(), EditError>
            => MutationKind::LayoutConvert;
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

    /// Moves a member or item from `src` into `dst_container` at `pos`.
    pub fn move_node(
        &mut self,
        src: EditTarget<'_>,
        dst_container: EditTarget<'_>,
        pos: Position,
    ) -> Result<(), EditError> {
        let pol = self.comment_policy;
        let outcome = self.with_unshare_rollback(|s| {
            let sc = s.resolve_and_prepare(src, MutationKind::DeleteEntry)?;
            let dc = s.resolve_and_prepare(dst_container, MutationKind::ContainerMutate)?;
            s.driver.move_node(&mut s.tree, sc, dc, pos, pol)
        })?;
        self.record_delete_outcome(outcome, pol, true);
        Ok(())
    }

    /// Sets the value at `path`, inserting missing leaf object keys (and creating missing
    /// intermediate `{}` objects when `autovivify` is `true`).
    pub fn set_path(
        &mut self,
        path: &[EditStep<'_>],
        value: ValueSpec,
        autovivify: bool,
    ) -> Result<(), EditError> {
        if path.is_empty() {
            return Err(EditError::InvalidTarget);
        }
        if self.resolve(EditTarget::Path(path)).is_ok() {
            return self.set(EditTarget::Path(path), value);
        }
        let Some((EditStep::Key(leaf_key), parent)) = path.split_last() else {
            return Err(EditError::NotFound);
        };
        if autovivify {
            for depth in 1..=parent.len() {
                let prefix = &parent[..depth];
                if self.resolve(EditTarget::Path(prefix)).is_err() {
                    let Some((EditStep::Key(k), par)) = prefix.split_last() else {
                        return Err(EditError::NotFound);
                    };
                    let _ = self.insert(
                        EditTarget::Path(par),
                        Position::Last,
                        InsertSpec::Member {
                            key: String::from(*k),
                            value: ValueSpec::Object(Vec::new()),
                        },
                    )?;
                }
            }
        }
        let _ = self.insert(
            EditTarget::Path(parent),
            Position::Last,
            InsertSpec::Member {
                key: String::from(*leaf_key),
                value,
            },
        )?;
        Ok(())
    }

    /// Applies a batch of [`TargetedEditOp`] mutations atomically; any error rolls back the
    /// session completely.
    pub fn apply_targeted_batch(&mut self, ops: &[TargetedEditOp<'_>]) -> Result<(), EditError> {
        if ops.is_empty() {
            return Ok(());
        }
        self.transaction(|s| {
            for op in ops {
                match op {
                    TargetedEditOp::SetPath {
                        path,
                        value,
                        autovivify,
                    } => s.set_path(path, value.clone(), *autovivify)?,
                    other => dispatch_common_op!(s, other, TargetedEditOp, target, |t| t)?,
                }
            }
            Ok(())
        })
    }

    /// Applies a batch of path mutations atomically in one coalesced pass.
    ///
    /// Consecutive same-depth leaf value updates (`Set` / `ReplaceRaw`) are pre-resolved while
    /// container hash indices stay warm and coalesced per target; consecutive indexed `Delete`
    /// siblings are sorted descending so earlier removals never shift later indices. Any error
    /// rolls back the session completely.
    pub fn apply_batch(&mut self, ops: &[BatchEditOp<'_>]) -> Result<(), EditError> {
        if ops.is_empty() {
            return Ok(());
        }
        self.transaction(|s| s.apply_batch_inner(ops))
    }

    fn apply_batch_inner(&mut self, ops: &[BatchEditOp<'_>]) -> Result<(), EditError> {
        let mut i = 0usize;
        while i < ops.len() {
            if let Some(p0) = batch_value_path(&ops[i]) {
                let mut end = i + 1;
                while end < ops.len()
                    && batch_value_path(&ops[end]).is_some_and(|p| p.len() == p0.len())
                {
                    end += 1;
                }
                if end - i > 1 {
                    let unshared_before = self.pending_unshared.len();
                    let mut resolved: Vec<(ChildId, usize)> = Vec::with_capacity(end - i);
                    let mut seen: BTreeSet<ChildId> = BTreeSet::new();
                    for (off, op) in ops[i..end].iter().enumerate() {
                        let cid = self.resolve_and_prepare(
                            EditTarget::Path(batch_value_path(op).unwrap()),
                            MutationKind::ValueReplace,
                        )?;
                        if self.pending_unshared.len() != unshared_before {
                            resolved.push((cid, i + off));
                            end = i + off + 1;
                            break;
                        }
                        if !seen.insert(cid) {
                            end = i + off;
                            break;
                        }
                        resolved.push((cid, i + off));
                    }
                    for (cid, k) in resolved {
                        match &ops[k] {
                            BatchEditOp::Set { value, .. } => {
                                self.driver.set(&mut self.tree, cid, value.clone())?;
                            }
                            BatchEditOp::ReplaceRaw { raw, .. } => {
                                self.driver.replace_raw(&mut self.tree, cid, raw)?;
                            }
                            _ => unreachable!(),
                        }
                    }
                    i = end;
                    continue;
                }
            }
            if let BatchEditOp::Delete { path } = ops[i]
                && let Some((EditStep::Index(_), parent)) = path.split_last()
            {
                let mut end = i + 1;
                while end < ops.len()
                    && matches!(ops[end], BatchEditOp::Delete { path: p } if matches!(p.split_last(), Some((EditStep::Index(_), par)) if par == parent))
                {
                    end += 1;
                }
                if end - i > 1 {
                    let mut order: Vec<(usize, usize)> = (i..end)
                        .map(|k| match ops[k] {
                            BatchEditOp::Delete { path: p } => match p.last() {
                                Some(EditStep::Index(idx)) => (*idx, k),
                                _ => unreachable!(),
                            },
                            _ => unreachable!(),
                        })
                        .collect();
                    order.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    order.dedup_by_key(|(idx, _)| *idx);
                    for (_, k) in order {
                        if let BatchEditOp::Delete { path: p } = ops[k] {
                            self.delete(EditTarget::Path(p))?;
                        }
                    }
                    i = end;
                    continue;
                }
            }
            match &ops[i] {
                BatchEditOp::ReplaceRaw { path, raw } => {
                    self.replace_raw(EditTarget::Path(path), raw)?;
                }
                other => dispatch_common_op!(self, other, BatchEditOp, path, EditTarget::Path)?,
            }
            i += 1;
        }
        Ok(())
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
        let (bytes, edits, dropped) = if cross_spec {
            let (bytes, dropped) = convert_tree_to_format(&self.tree, self.driver, target_fmt)?;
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
            (
                apply_edits(self.tree.source().as_bytes(), &edits),
                edits,
                FactMask::NONE,
            )
        };
        let result = CommitResult {
            bytes,
            edits,
            dropped,
            unshared: core::mem::take(&mut self.pending_unshared),
            encoding,
        };
        if opts.verify {
            if !cross_spec || crate::formats::dispatch::cst_driver(target_fmt).is_some() {
                if let Err(err) = verify::verify_commit(&self.tree, target_fmt, &result, cross_spec)
                    && (err != EditError::InvalidResult
                        || !verify_typed_cst_commit(&self.tree, self.driver, target_fmt, &result))
                {
                    return Err(err);
                }
            } else {
                crate::formats::dispatch::validate_bytes(
                    &result.bytes,
                    target_fmt,
                    &crate::formats::dispatch::ReadOptions::default(),
                    &crate::host::InlineExecutor,
                    &crate::host::NeverCancel,
                )
                .map_err(|_| EditError::InvalidResult)?;
            }
        }
        Ok(result)
    }
}

fn verify_typed_cst_commit(
    tree: &CstTree,
    src_driver: &dyn CstEditDriver,
    target_fmt: FormatId,
    result: &CommitResult,
) -> bool {
    use crate::model::NodeKind as NK;
    let Ok(eff_driver) = driver_for_format(target_fmt) else {
        return false;
    };
    if apply_edits(tree.source().as_bytes(), &result.edits) != result.bytes
        || eff_driver.validate_bytes(&result.bytes).is_err()
    {
        return false;
    }
    let Ok(src) = SourceBuf::from_utf8(result.bytes.clone()) else {
        return false;
    };
    let Ok(reparsed) = eff_driver.parse(src) else {
        return false;
    };
    if reparsed.render() != result.bytes
        || !reparsed.is_clean()
        || !reparsed.render_edits().is_empty()
    {
        return false;
    }
    let (Ok((rt, _, _)), Ok((et, _, _))) = (
        eff_driver.project_tape(&reparsed),
        src_driver.project_tape(tree),
    ) else {
        return false;
    };
    let is_typed = |k: Option<NK>| {
        matches!(
            k,
            Some(NK::Int | NK::Uint | NK::Bytes | NK::Date32 | NK::Timestamp64 | NK::Decimal64)
        )
    };
    let has_typed = et.nodes().iter().any(|n| is_typed(n.kind()))
        || rt.nodes().iter().any(|n| is_typed(n.kind()));
    has_typed
        && crate::ops::diff::DiffValue::from_tape(&et, 0)
            == crate::ops::diff::DiffValue::from_tape(&rt, 0)
}

/// Resolves `path` to a [`TreeTape`] node index (`require_unique_key` rejects duplicate keys).
#[cfg_attr(not(feature = "query-core"), allow(dead_code))]
pub(crate) fn resolve_tape_path(
    tape: &TreeTape<'_>,
    path: &[EditStep<'_>],
    require_unique_key: bool,
) -> Option<usize> {
    let nodes = tape.nodes();
    let (mut cur, mut buf) = ((!nodes.is_empty()).then_some(0usize)?, Vec::new());
    for step in path {
        let node = *nodes.get(cur)?;
        let (end, mut p, mut found) = (
            cur.saturating_add(node.n() as usize).min(nodes.len()),
            cur + 1,
            None,
        );
        match (node.kind()?, step) {
            (crate::model::NodeKind::Object, EditStep::Key(want)) => {
                let mut count = 0usize;
                while p + 1 < end {
                    if tape.decode_string_lossy(nodes[p], &mut buf) == *want {
                        (found, count) = (Some(p + 1), count + 1);
                    }
                    p = tape.next_sibling(p + 1);
                }
                if require_unique_key && count != 1 {
                    return None;
                }
            }
            (crate::model::NodeKind::Array, EditStep::Index(idx)) => {
                let mut i = 0;
                while p < end {
                    if i == *idx {
                        found = Some(p);
                        break;
                    }
                    (i, p) = (i + 1, tape.next_sibling(p));
                }
            }
            _ => return None,
        }
        cur = found?;
    }
    Some(cur)
}

fn batch_value_path<'a>(op: &BatchEditOp<'a>) -> Option<&'a [EditStep<'a>]> {
    match op {
        BatchEditOp::Set { path, .. } | BatchEditOp::ReplaceRaw { path, .. } => Some(path),
        _ => None,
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
            ed.set_lead(owner, token, lead);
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

    #[test]
    fn apply_batch_validates_overwritten_ops_and_deduplicates_index_deletes() {
        let raw = b"{\"a\": 1, \"arr\": [10, 20, 30, 40]}";
        let mut s = EditSession::parse(raw, FormatId::Json).expect("parse");

        // Invalid overwritten ReplaceRaw must fail and roll back cleanly.
        assert!(
            s.apply_batch(&[
                BatchEditOp::ReplaceRaw {
                    path: &[EditStep::Key("a")],
                    raw: "{broken",
                },
                BatchEditOp::Set {
                    path: &[EditStep::Key("a")],
                    value: ValueSpec::Int(2),
                },
            ])
            .is_err()
        );
        // Non-finite float overwritten by a valid Set must still fail and roll back.
        assert!(
            s.apply_batch(&[
                BatchEditOp::Set {
                    path: &[EditStep::Key("a")],
                    value: ValueSpec::Float(f64::NAN),
                },
                BatchEditOp::Set {
                    path: &[EditStep::Key("a")],
                    value: ValueSpec::Int(3),
                },
            ])
            .is_err()
        );
        assert_eq!(
            s.commit(EditOptions::default()).unwrap().bytes,
            raw.as_slice()
        );

        // Duplicate indexed deletes targeting the same element remove it once.
        s.apply_batch(&[
            BatchEditOp::Delete {
                path: &[EditStep::Key("arr"), EditStep::Index(1)],
            },
            BatchEditOp::Delete {
                path: &[EditStep::Key("arr"), EditStep::Index(1)],
            },
        ])
        .expect("dedup delete");
        let out = s
            .commit(EditOptions {
                verify: true,
                ..Default::default()
            })
            .expect("commit");
        assert_eq!(out.bytes, b"{\"a\": 1, \"arr\": [10, 30, 40]}");
    }
}
