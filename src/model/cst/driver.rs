//! Format-neutral CST editing driver trait and shared edit specification types.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::TreeTape;
use crate::model::cst::FormatId;
use crate::model::cst::SyntaxKind;
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaPiece};
use crate::model::cst::trivia::CommentPolicy;
use crate::model::facts::TreeFacts;

/// Single navigation step inside an edit path (duplicate keys resolve to first match in document order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EditStep<'a> {
    /// Object or mapping member lookup by decoded UTF-8 key name.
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
    /// XML attribute on an element identified by qualified name.
    XmlAttr(String),
    /// XML namespace declaration identified by prefix (`""` for default `xmlns`).
    XmlNs(String),
    /// XML processing instruction identified by target name.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MutationKind {
    ValueReplace,
    ContainerMutate,
    DeleteEntry,
    RenameKey,
    FactMutate { is_yaml_anchor: bool },
    LayoutConvert,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HoistedComment {
    pub owner: NodeId,
    pub token: TokenId,
    pub pieces: Vec<TriviaPiece>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct DeleteOutcome {
    pub deleted_first_token: Option<TokenId>,
    pub hoisted: Option<HoistedComment>,
}

/// Format-specific step classification for RFC 6901 pointer resolution on a live CST.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PatchStep<'a> {
    Exact(EditStep<'a>),
    IndexOrKey(usize),
}

/// Request passed to [`CstEditDriver::plan_patch`].
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub(crate) enum PatchReq<'a> {
    Leaf {
        seg: &'a str,
        value: Option<(&'a ValueSpec, bool)>,
    },
    Replace {
        last: Option<EditStep<'a>>,
        value: &'a ValueSpec,
    },
    Add {
        last: Option<EditStep<'a>>,
    },
    Remove {
        last: Option<EditStep<'a>>,
    },
}

/// Format-specific CST patch plan returned by [`CstEditDriver::plan_patch`].
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) enum PatchPlan {
    Default,
    ReplaceRaw { target: NodeId, raw: String },
    SetFact(FactEdit),
    DeleteFact(FactSelector),
    ReconcileObject,
    ReconcileAot { nodes: Vec<NodeId> },
    DeleteNodes { nodes: Vec<NodeId>, then_add: bool },
}

#[allow(dead_code)]
pub(crate) mod patch_caps {
    pub(crate) const SPECIAL_SEG: u8 = 1 << 0;
    pub(crate) const MULTI_STEP: u8 = 1 << 1;
    pub(crate) const MERGE_GUARDS: u8 = 1 << 2;
}

/// Parses a canonical non-negative RFC 6901 array index (`0` or `[1-9][0-9]*`).
#[inline]
pub(crate) fn parse_canonical_index(seg: &str) -> Option<usize> {
    (!seg.is_empty()
        && (seg.len() == 1 || !seg.starts_with('0'))
        && seg.bytes().all(|b| b.is_ascii_digit()))
    .then(|| seg.parse().ok())
    .flatten()
}

/// Format-specific CST editing backend consumed by `ops::edit::EditSession`.
pub(crate) trait CstEditDriver: core::fmt::Debug + Sync {
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EditError>;
    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EditError>;
    fn project_tape<'t>(
        &self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError>;
    fn root_value_node(&self, tree: &CstTree) -> Option<NodeId>;
    fn resolve_step(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EditError>;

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

    fn resolve_provenance_mut(
        &self,
        tree: &mut CstTree,
        prov: TapeProvenance,
        _allow_unshare: bool,
        _unshared: &mut Vec<UnshareEvent>,
    ) -> Result<ChildId, EditError> {
        match prov {
            TapeProvenance::Direct(cid) => tree
                .is_child_reachable_from_root(cid)
                .then_some(cid)
                .ok_or(EditError::NotFound),
            _ => Err(EditError::InvalidTarget),
        }
    }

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

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EditError>;
    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EditError> {
        self.set(tree, target, ValueSpec::Raw(raw.into()))
    }
    fn insert(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError>;
    fn delete(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError>;
    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EditError>;
    fn reorder(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        new_order: &[usize],
    ) -> Result<(), EditError>;
    fn move_node(
        &self,
        _tree: &mut CstTree,
        _src: ChildId,
        _dst_container: ChildId,
        _pos: Position,
        _policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        Err(EditError::LayoutConflict)
    }
    fn set_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        fact: FactEdit,
    ) -> Result<(), EditError>;
    fn delete_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        selector: FactSelector,
    ) -> Result<(), EditError>;
    fn flow_to_block(
        &self,
        _tree: &mut CstTree,
        _target: ChildId,
        _indent: usize,
        _tab: bool,
    ) -> Result<(), EditError> {
        Ok(())
    }
    fn block_to_flow(&self, _tree: &mut CstTree, _target: ChildId) -> Result<(), EditError> {
        Err(EditError::LayoutConflict)
    }
    fn reflow_root(
        &self,
        _tree: &mut CstTree,
        _indent: usize,
        _tab: bool,
    ) -> Result<(), EditError> {
        Ok(())
    }

    fn project_tape_all_keys<'t>(
        &self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        self.project_tape(tree)
    }

    fn patch_caps(&self) -> u8 {
        0
    }

    fn is_merge_guarded(&self, _tree: &CstTree, _prov: TapeProvenance, _is_key: bool) -> bool {
        false
    }

    fn is_virtual_leaf_seg(&self, _seg: &str) -> bool {
        false
    }

    fn is_mutable_map_container(&self, tree: &CstTree, nid: NodeId) -> bool {
        matches!(
            tree.kind_of(nid),
            Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING)
        ) || (tree.format() == FormatId::Hcl
            && matches!(tree.kind_of(nid), Some(SyntaxKind::ROOT | SyntaxKind(202))))
    }

    fn is_array_container(
        &self,
        tree: &CstTree,
        nid: NodeId,
        _last: Option<EditStep<'_>>,
        _add_key: Option<&str>,
    ) -> bool {
        matches!(
            tree.kind_of(nid),
            Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE)
        )
    }

    fn patch_step_override<'s>(
        &self,
        _tree: &CstTree,
        _cur: NodeId,
        _seg: &'s str,
    ) -> Option<PatchStep<'s>> {
        None
    }

    fn plan_patch(
        &self,
        _tree: &CstTree,
        _nid: NodeId,
        _req: PatchReq<'_>,
    ) -> Result<PatchPlan, EditError> {
        Ok(PatchPlan::Default)
    }

    fn extract_subtree_doc(
        &self,
        _tree: &CstTree,
        _nid: NodeId,
        _last: Option<EditStep<'_>>,
    ) -> Option<(Vec<u8>, bool)> {
        None
    }
}

/// Default-implemented path- and fact-level convenience helpers over any [`CstEditDriver`].
#[allow(dead_code)]
pub(crate) trait CstEditDriverExt: CstEditDriver {
    fn resolve_path_mut(
        &self,
        tree: &mut CstTree,
        path: &[EditStep<'_>],
    ) -> Result<NodeId, EditError> {
        let mut cur = self.root_value_node(tree).ok_or(EditError::InvalidTarget)?;
        for &step in path {
            cur = self.resolve_step(tree, cur, step)?;
        }
        Ok(cur)
    }
    fn set_path(&self, t: &mut CstTree, p: &[EditStep<'_>], v: ValueSpec) -> Result<(), EditError> {
        let n = self.resolve_path_mut(t, p)?;
        self.set(t, ChildId::node(n)?, v)
    }
    fn insert_at(
        &self,
        t: &mut CstTree,
        p: &[EditStep<'_>],
        pos: Position,
        s: InsertSpec,
    ) -> Result<NodeId, EditError> {
        let c = self.resolve_path_mut(t, p)?;
        self.insert(t, ChildId::node(c)?, pos, s)
    }
    fn delete_path(
        &self,
        t: &mut CstTree,
        p: &[EditStep<'_>],
        pol: CommentPolicy,
    ) -> Result<(), EditError> {
        let n = self.resolve_path_mut(t, p)?;
        self.delete(t, ChildId::node(n)?, pol).map(|_| ())
    }
    fn rename_path(&self, t: &mut CstTree, p: &[EditStep<'_>], k: &str) -> Result<(), EditError> {
        let n = self.resolve_path_mut(t, p)?;
        self.rename(t, ChildId::node(n)?, k)
    }
    fn set_fact_at(
        &self,
        t: &mut CstTree,
        p: &[EditStep<'_>],
        f: FactEdit,
    ) -> Result<(), EditError> {
        let n = self.resolve_path_mut(t, p)?;
        self.set_fact(t, ChildId::node(n)?, f)
    }
    fn delete_fact_at(
        &self,
        t: &mut CstTree,
        p: &[EditStep<'_>],
        s: FactSelector,
    ) -> Result<(), EditError> {
        let n = self.resolve_path_mut(t, p)?;
        self.delete_fact(t, ChildId::node(n)?, s)
    }
}

impl<T: CstEditDriver + ?Sized> CstEditDriverExt for T {}

#[allow(unused_macros)]
macro_rules! impl_path_cst_adapter {
    ($ty:ident, $resolve_ro:expr) => {
        impl $ty {
            /// Parses `src` into a lossless [`CstTree`].
            pub fn parse_tree(self, src: SourceBuf) -> Result<CstTree, EditError> {
                CstEditDriver::parse(&self, src)
            }
            /// Projects `tree` into a [`TreeTape`], optional [`TreeFacts`], and [`TapeProvenance`].
            pub fn project<'t>(
                self,
                tree: &'t CstTree,
            ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
                CstEditDriver::project_tape(&self, tree)
            }
            /// Resolves a logical path (`&[EditStep]`) from the document root to a live CST [`NodeId`].
            pub fn resolve_path(
                self,
                tree: &CstTree,
                path: &[EditStep<'_>],
            ) -> Result<NodeId, EditError> {
                path.iter()
                    .try_fold(tree.root(), |c, &s| ($resolve_ro)(self, tree, c, s))
            }
            /// Replaces the value at `path` with `value`, preserving untargeted bytes and comments.
            pub fn set_path(
                self,
                tree: &mut CstTree,
                path: &[EditStep<'_>],
                value: ValueSpec,
            ) -> Result<(), EditError> {
                $crate::model::cst::driver::CstEditDriverExt::set_path(&self, tree, path, value)
            }
            /// Inserts a member or item into the container at `container_path`.
            pub fn insert_at(
                self,
                tree: &mut CstTree,
                container_path: &[EditStep<'_>],
                pos: Position,
                spec: InsertSpec,
            ) -> Result<NodeId, EditError> {
                $crate::model::cst::driver::CstEditDriverExt::insert_at(
                    &self,
                    tree,
                    container_path,
                    pos,
                    spec,
                )
            }
            /// Deletes the target at `path`.
            pub fn delete_path(
                self,
                tree: &mut CstTree,
                path: &[EditStep<'_>],
                policy: CommentPolicy,
            ) -> Result<(), EditError> {
                $crate::model::cst::driver::CstEditDriverExt::delete_path(&self, tree, path, policy)
            }
            /// Renames the leaf key at `path`.
            pub fn rename_path(
                self,
                tree: &mut CstTree,
                path: &[EditStep<'_>],
                new_key: &str,
            ) -> Result<(), EditError> {
                $crate::model::cst::driver::CstEditDriverExt::rename_path(
                    &self, tree, path, new_key,
                )
            }
            /// Sets a comment fact on `path`.
            pub fn set_fact_at(
                self,
                tree: &mut CstTree,
                path: &[EditStep<'_>],
                fact: FactEdit,
            ) -> Result<(), EditError> {
                $crate::model::cst::driver::CstEditDriverExt::set_fact_at(&self, tree, path, fact)
            }
            /// Deletes a comment fact from `path`.
            pub fn delete_fact_at(
                self,
                tree: &mut CstTree,
                path: &[EditStep<'_>],
                sel: FactSelector,
            ) -> Result<(), EditError> {
                $crate::model::cst::driver::CstEditDriverExt::delete_fact_at(&self, tree, path, sel)
            }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use impl_path_cst_adapter;

#[allow(unused_macros)]
macro_rules! impl_kv_cst_adapter {
    ($ty:ident $(, $mv:ident)?) => {
        impl $ty {
            /// Parses `src` into a lossless [`CstTree`].
            pub fn parse(&self, src: SourceBuf) -> Result<CstTree, EditError> { CstEditDriver::parse(self, src) }
            /// Validates raw bytes under this adapter's options.
            pub fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EditError> { CstEditDriver::validate_bytes(self, bytes) }
            /// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from `tree`.
            pub fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> { CstEditDriver::project_tape(self, tree) }
            /// Resolves a key/index path from the root value node.
            pub fn resolve_path(&self, tree: &mut CstTree, path: &[EditStep<'_>]) -> Result<NodeId, EditError> { $crate::model::cst::driver::CstEditDriverExt::resolve_path_mut(self, tree, path) }
            /// Replaces the value at `target` with `value`, preserving untargeted bytes and EOL.
            pub fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EditError> { CstEditDriver::set(self, tree, target, value) }
            /// Replaces the value at `target` with a validated raw syntax fragment.
            pub fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EditError> { CstEditDriver::replace_raw(self, tree, target, raw) }
            /// Inserts a member or item into `container` at `pos`.
            pub fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EditError> { CstEditDriver::insert(self, tree, container, pos, spec) }
            /// Deletes the entry at `target`, applying `policy` to leading comments.
            pub fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<(), EditError> { CstEditDriver::delete(self, tree, target, policy).map(|_| ()) }
            /// Renames the key at `target`.
            pub fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EditError> { CstEditDriver::rename(self, tree, target, new_key) }
            /// Reorders direct members of `container` according to `new_order`.
            pub fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EditError> { CstEditDriver::reorder(self, tree, container, new_order) }
            $(
                /// Moves an entry from `src` into `dst` at `pos`, applying `policy` to comments.
                pub fn $mv(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<(), EditError> { CstEditDriver::move_node(self, tree, src, dst, pos, policy).map(|_| ()) }
            )?
            /// Sets a comment fact on `target`.
            pub fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EditError> { CstEditDriver::set_fact(self, tree, target, fact) }
            /// Removes a comment fact from `target`.
            pub fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EditError> { CstEditDriver::delete_fact(self, tree, target, selector) }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use impl_kv_cst_adapter;

#[allow(unused_macros)]
macro_rules! define_kv_format_adapter {
    ($adapter:ident, $opts:ty, $driver_const:ident, $driver_fn:ident, $default_opts:expr, $parse_fn:ident, $project_fn:ident $(, $root_fn:ident)?) => {
        /// Validates `src` using default options.
        pub fn validate(src: &[u8]) -> Result<(), EditError> { validate_with_options(src, <$opts>::default()) }
        /// Validates `src` under `opts`.
        pub fn validate_with_options(src: &[u8], opts: $opts) -> Result<(), EditError> {
            let tree = $parse_fn(SourceBuf::from_utf8(src.to_vec())?, opts)?;
            $project_fn(&tree, opts).map(|_| ())
        }
        $(
            /// Returns the root object [`NodeId`] inside this CST.
            #[must_use]
            pub fn $root_fn(tree: &CstTree) -> Option<NodeId> {
                tree.children_of(tree.root()).iter().find_map(|c| c.as_node())
            }
        )?
        /// Format CST adapter implementing byte-preserving edits and tape projection.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
        pub struct $adapter { options: $opts }
        const $driver_const: $adapter = $adapter::new($default_opts);
        #[inline]
        #[allow(dead_code)]
        pub(crate) fn $driver_fn() -> &'static dyn CstEditDriver { &$driver_const }
        impl $adapter {
            /// Creates a CST adapter configured with `options`.
            #[inline]
            #[must_use]
            pub const fn new(options: $opts) -> Self { Self { options } }
            /// Returns this adapter's options.
            #[inline]
            #[must_use]
            pub const fn options(self) -> $opts { self.options }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use define_kv_format_adapter;
