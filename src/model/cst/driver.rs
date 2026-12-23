//! Format-neutral CST editing driver trait and shared edit specification types.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::TreeTape;
use crate::model::cst::FormatId;
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaPiece};
use crate::model::cst::trivia::CommentPolicy;
use crate::model::facts::{FactMask, TreeFacts};

/// Single navigation step inside an edit path.
///
/// For objects/mappings containing duplicate keys, [`EditStep::Key`] always resolves to the
/// **first** matching member in document order regardless of spelling (escaped, single-quoted,
/// or unquoted).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EditStep<'a> {
    /// Object or mapping member lookup by decoded UTF-8 key name (first match in document order).
    Key(&'a str),
    /// Ordered array or sequence element lookup by zero-based index.
    Index(usize),
    /// XML attribute lookup by attribute name.
    Attr(&'a str),
    /// XML namespace-qualified element lookup by expanded `(uri, local)` name.
    ExpandedName {
        /// Namespace URI (empty string for unnamespaced elements).
        uri: &'a str,
        /// Element local name.
        local: &'a str,
    },
}

/// Insertion position relative to an existing container's items.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Position {
    /// Before the first item in the container.
    First,
    /// After the last item in the container.
    Last,
    /// At logical item index `idx` (`0..=len`).
    At(usize),
    /// Immediately before the specified item/member CST child.
    Before(ChildId),
    /// Immediately after the specified item/member CST child.
    After(ChildId),
}

/// Logical value payload for value replacement and insertion operations.
#[derive(Debug, Clone, PartialEq)]
pub enum ValueSpec {
    /// `null` literal.
    Null,
    /// Boolean literal (`true` / `false`).
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// IEEE-754 64-bit floating-point number.
    Float(f64),
    /// Logical UTF-8 string (quoted and escaped by the target format).
    String(String),
    /// Pre-formatted raw syntax fragment validated in the session's dialect.
    Raw(String),
    /// Ordered array of values.
    Array(Vec<ValueSpec>),
    /// Ordered list of `(key, value)` object members.
    Object(Vec<(String, ValueSpec)>),
}

impl ValueSpec {
    /// Returns `true` if this value is a primitive scalar (`Null`, `Bool`, `Int`, `Float`, or `String`).
    #[inline]
    #[must_use]
    pub const fn is_scalar(&self) -> bool {
        matches!(
            self,
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::Float(_) | Self::String(_)
        )
    }
}

/// Element or member payload for container insertion.
#[derive(Debug, Clone, PartialEq)]
pub enum InsertSpec {
    /// Object/mapping key-value member.
    Member {
        /// Decoded UTF-8 key name.
        key: String,
        /// Member value.
        value: ValueSpec,
    },
    /// Array/sequence element value.
    Item(ValueSpec),
    /// Pre-formatted raw item/member syntax fragment.
    Raw(String),
}

/// Selects a comment or metadata fact zone on a target node.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FactSelector {
    /// Leading comment block before an item or root value (Zone 2).
    HeadComment,
    /// Same-line trailing inline comment after an item (Zone 3).
    InlineComment,
    /// Footer comment inside a container before its closing delimiter (Zone 4).
    FooterComment,
    /// YAML type tag attached to a node (`!tag`, `!!str`, `!<uri>`).
    YamlTag,
    /// YAML anchor attached to a node (`&name`).
    YamlAnchor,
    /// XML attribute on an element identified by qualified name (e.g. `"id"`, `"xml:lang"`).
    XmlAttr(String),
    /// XML namespace declaration identified by prefix (`""` for default `xmlns`, `"ns"` for `xmlns:ns`).
    XmlNs(String),
    /// XML processing instruction identified by target name (e.g. `"xml-stylesheet"`).
    XmlPi(String),
}

/// Comment or metadata mutation payload for `set_fact`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FactEdit {
    /// Sets the leading head comment (Zone 2) on a target item or root value.
    HeadComment(String),
    /// Sets the same-line inline trailing comment (Zone 3) on a target item.
    InlineComment(String),
    /// Sets the container footer comment (Zone 4) before the closing delimiter.
    FooterComment(String),
    /// Sets or replaces the YAML tag (`!tag`, `!!str`, `!<uri>`) on a target node.
    YamlTag(String),
    /// Sets or replaces the YAML anchor (`&name` or `name`) on a target node.
    YamlAnchor(String),
    /// Sets or updates an XML attribute (`name="value"`) on an element.
    XmlAttr {
        /// Attribute qualified name (must not be `xmlns` or `xmlns:*`).
        name: String,
        /// Logical UTF-8 attribute value.
        value: String,
    },
    /// Sets or updates an XML namespace declaration (`xmlns="..."` or `xmlns:<prefix>="..."`).
    XmlNs {
        /// Namespace prefix (`""` for default `xmlns`).
        prefix: String,
        /// Namespace URI (`""` permitted only for default `xmlns=""`).
        uri: String,
    },
    /// Sets or updates an XML processing instruction (`<?target data?>`).
    XmlPi {
        /// Processing instruction target name.
        target: String,
        /// Processing instruction payload (empty emits `<?target?>`).
        data: String,
    },
}

/// Records a YAML alias/anchor unsharing event performed during editing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnshareEvent {
    /// Name of the unshared anchor.
    pub anchor: String,
    /// Static reason explaining why the anchor was unshared.
    pub reason: &'static str,
}

/// Category of CST mutation passed to [`CstEditDriver::prepare_mutation`] for alias/anchor
/// unsharing checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MutationKind {
    /// Replaces a value node (`set`, `replace_raw`).
    ValueReplace,
    /// Mutates a container's children (`insert`, `reorder`).
    ContainerMutate,
    /// Removes or relocates an entry (`delete`, `move_node`).
    DeleteEntry,
    /// Renames a mapping/object key (`rename`).
    RenameKey,
    /// Sets or deletes a fact on a node (`set_fact`, `delete_fact`).
    FactMutate {
        /// `true` when targeting a YAML anchor fact (`FactSelector::YamlAnchor`).
        is_yaml_anchor: bool,
    },
    /// Converts container layout (`flow_to_block`, `block_to_flow`).
    LayoutConvert,
}

/// Exact detached comment trivia hoisted onto an anchor token during deletion or move.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HoistedComment {
    /// Owning branch node of [`Self::token`].
    pub owner: NodeId,
    /// Anchor token whose leading trivia received [`Self::pieces`].
    pub token: TokenId,
    /// Exact hoisted [`TriviaPiece`] sequence.
    pub pieces: Vec<TriviaPiece>,
}

/// Details reported by a driver's delete or move operation for session-level policy tracking.
#[derive(Debug, Clone, Default)]
pub(crate) struct DeleteOutcome {
    /// First token of the removed entry (for invalidating/transferring earlier hoisted records).
    pub deleted_first_token: Option<TokenId>,
    /// Detached comment pieces hoisted onto the next live token when `PreserveDetached` was used.
    pub hoisted: Option<HoistedComment>,
}

/// Format-specific CST editing backend consumed by `ops::edit::EditSession`.
pub(crate) trait CstEditDriver: core::fmt::Debug + Sync {
    /// Parses `src` into a lossless [`CstTree`].
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EditError>;

    /// Runs any additional format-level strict byte validation (e.g. RFC 8259 JSON).
    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EditError>;

    /// Projects a [`TreeTape`], optional [`TreeFacts`], and [`TapeProvenance`] map from `tree`.
    fn project_tape<'t>(
        &self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError>;

    /// Returns the document's root value [`NodeId`].
    fn root_value_node(&self, tree: &CstTree) -> Option<NodeId>;

    /// Advances path resolution by one [`EditStep`] from `cur`.
    fn resolve_step(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EditError>;

    /// Advances path resolution by one [`EditStep`] during a mutating operation, allowing formats
    /// with aliases (such as YAML) to refuse or unshare intermediate alias nodes.
    fn resolve_step_mut(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
        _allow_unshare: bool,
        _unshared: &mut Vec<UnshareEvent>,
    ) -> Result<NodeId, EditError> {
        self.resolve_step(tree, cur, step)
    }

    /// Resolves a projected [`TapeProvenance`] handle for a mutating operation, refusing or
    /// unsharing virtual/alias/inherited targets as appropriate.
    fn resolve_provenance_mut(
        &self,
        tree: &mut CstTree,
        prov: TapeProvenance,
        _allow_unshare: bool,
        _unshared: &mut Vec<UnshareEvent>,
    ) -> Result<ChildId, EditError> {
        match prov {
            TapeProvenance::Direct(cid) => {
                if !tree.is_child_reachable_from_root(cid) {
                    return Err(EditError::NotFound);
                }
                Ok(cid)
            }
            _ => Err(EditError::InvalidTarget),
        }
    }

    /// Checks and, when `allow_unshare` is enabled, unshares any live alias/anchor references
    /// affected by mutating `target`, returning the live target [`ChildId`] to mutate.
    fn prepare_mutation(
        &self,
        _tree: &mut CstTree,
        target: ChildId,
        _kind: MutationKind,
        _allow_unshare: bool,
        _unshared: &mut Vec<UnshareEvent>,
    ) -> Result<ChildId, EditError> {
        Ok(target)
    }

    /// Replaces the value at `target` with `value`.
    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EditError>;

    /// Replaces the value at `target` with a validated raw syntax fragment.
    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EditError>;

    /// Inserts a new member or item into `container` at `pos`, returning the new entry [`NodeId`].
    fn insert(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError>;

    /// Deletes the member or item at `target` under `policy`.
    fn delete(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError>;

    /// Renames an object/mapping key in place.
    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EditError>;

    /// Reorders direct children of `container` according to `new_order`.
    fn reorder(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        new_order: &[usize],
    ) -> Result<(), EditError>;

    /// Atomically moves an entry from `src` into `dst_container` at `pos` under `policy`.
    fn move_node(
        &self,
        tree: &mut CstTree,
        src: ChildId,
        dst_container: ChildId,
        pos: Position,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError>;

    /// Sets a comment/metadata fact on `target`.
    fn set_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        fact: FactEdit,
    ) -> Result<(), EditError>;

    /// Deletes comments from the selected fact zone on `target`.
    fn delete_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        selector: FactSelector,
    ) -> Result<(), EditError>;

    /// Converts a flow container subtree into pretty-printed multiline block layout.
    fn flow_to_block(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        indent: usize,
        tab: bool,
    ) -> Result<(), EditError>;

    /// Collapses a multiline container subtree into single-line flow layout.
    fn block_to_flow(&self, tree: &mut CstTree, target: ChildId) -> Result<(), EditError>;

    /// Reflows the document root with the requested indentation settings.
    fn reflow_root(&self, tree: &mut CstTree, indent: usize, tab: bool) -> Result<(), EditError>;

    /// Converts `tree` into `target_format`, returning rendered bytes and dropped fact kinds.
    fn convert_to(
        &self,
        tree: &CstTree,
        target_format: FormatId,
    ) -> Result<(Vec<u8>, FactMask), EditError>;
}
