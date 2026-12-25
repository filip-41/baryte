//! YAML 1.2 `TreeTape`, `TreeFacts`, and `TapeProvenance` projector with explicit heap state
//! stacks, zero-copy `Cow` scalar decoding, small-mapping linear dedup, alias/merge-key
//! resolution, cycle detection, and byte-weighted expansion budgets.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::parse::{MAX_TAG_HANDLES_PER_DOC, MAX_TAG_PREFIX_BYTES, is_valid_tag_handle};
use super::scalar::{
    DecodedBlockScalar, DecodedScalarCow, ResolvedKey, YamlNumStyle, YamlScalarStyle,
    YamlScalarValue, decode_block_scalar, decode_double_quoted_cow, decode_plain_scalar_cow,
    decode_single_quoted_cow, resolve_yaml_scalar,
};
use super::{
    detect_token_style, document_nodes, document_value_node, entry_key_node, entry_value_node,
    node_anchor_token, node_base_indent_col, node_tag_token, scalar_payload_token,
};
use crate::model::columnar::hash::{hash_bytes, mix64};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{ChildId, CstToken, CstTree, NodeId, TokenId, node_flags};
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};
use crate::model::facts::{FactKind, FactSpan, FactStyle, TreeFacts};
use crate::model::{
    DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, TreeTape, node_flags as tape_flags,
};

const MAX_PROJECTION_DEPTH: usize = 128;
const MAX_ALIAS_DEPTH: usize = 64;
const MAX_ALIAS_EXPANSION_NODES: usize = 65_536;
const BASE_ALIAS_BYTES: usize = 16 * 1024 * 1024;
const MAX_INPUT_FOR_ALIAS_BUDGET: usize = 32 * 1024 * 1024;
const NODE_COST_BYTES: usize = 256;
const MAX_EXPANDED_TAG_BYTES: usize = 16 * 1024 * 1024;
const SMALL_MAP_DEDUP_THRESHOLD: usize = 16;

/// Resource caps enforced during YAML CST-to-`TreeTape` projection to neutralize alias bombs,
/// merge-key DAG amplification, deep alias chains, and `%TAG` expansion bombs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YamlProjectionLimits {
    /// Maximum total structural/alias/merge nesting depth.
    pub max_depth: usize,
    /// Maximum nested alias/merge dereference chain length.
    pub max_alias_depth: usize,
    /// Maximum total expanded nodes/entries visited across alias and merge expansions.
    pub max_alias_nodes: usize,
    /// Maximum cumulative byte-weighted cost across alias and merge expansions.
    pub max_alias_bytes: usize,
    /// Maximum `%TAG` handle declarations allowed per document.
    pub max_tag_handles: usize,
    /// Maximum byte length of a single `%TAG` prefix.
    pub max_tag_prefix_bytes: usize,
    /// Maximum cumulative expanded tag bytes allocated during projection.
    pub max_expanded_tag_bytes: usize,
}

impl YamlProjectionLimits {
    /// Computes default projection limits scaled safely to `src_len`.
    #[inline]
    #[must_use]
    pub const fn for_source_len(src_len: usize) -> Self {
        let clamped = if src_len < MAX_INPUT_FOR_ALIAS_BUDGET {
            src_len
        } else {
            MAX_INPUT_FOR_ALIAS_BUDGET
        };
        Self {
            max_depth: MAX_PROJECTION_DEPTH,
            max_alias_depth: MAX_ALIAS_DEPTH,
            max_alias_nodes: MAX_ALIAS_EXPANSION_NODES,
            max_alias_bytes: BASE_ALIAS_BYTES.saturating_add(16usize.saturating_mul(clamped)),
            max_tag_handles: MAX_TAG_HANDLES_PER_DOC,
            max_tag_prefix_bytes: MAX_TAG_PREFIX_BYTES,
            max_expanded_tag_bytes: MAX_EXPANDED_TAG_BYTES,
        }
    }
}

impl Default for YamlProjectionLimits {
    #[inline]
    fn default() -> Self {
        Self::for_source_len(0)
    }
}

/// Policy governing duplicate mapping keys during YAML tape projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DuplicateKeyPolicy {
    /// Later entry with the same resolved key overrides earlier ones.
    #[default]
    Last,
    /// First entry with a given resolved key wins; later duplicates are ignored.
    First,
    /// Preserve every entry in document order without deduplication.
    All,
    /// Reject mappings containing duplicate resolved keys with [`EditError::SyntaxError`].
    Refuse,
}

/// Projects the first document of a YAML [`CstTree`] into a [`TreeTape`], optional [`TreeFacts`],
/// and [`TapeProvenance`] vector using [`DuplicateKeyPolicy::Last`].
pub fn project_yaml_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    project_yaml_document_tape(tree, 0, DuplicateKeyPolicy::Last)
}

/// Projects the first document of a YAML [`CstTree`] using an explicit [`DuplicateKeyPolicy`].
pub fn project_yaml_tape_with_policy(
    tree: &CstTree,
    dup_policy: DuplicateKeyPolicy,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    project_yaml_document_tape(tree, 0, dup_policy)
}

/// Projects document `doc_index` of a YAML stream [`CstTree`] into a [`TreeTape`], optional
/// [`TreeFacts`], and [`TapeProvenance`] vector.
pub fn project_yaml_document_tape(
    tree: &CstTree,
    doc_index: usize,
    dup_policy: DuplicateKeyPolicy,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    project_yaml_document_tape_with_limits(
        tree,
        doc_index,
        dup_policy,
        YamlProjectionLimits::for_source_len(tree.source().len()),
    )
}

/// Projects document `doc_index` of a YAML stream [`CstTree`] with explicit
/// [`YamlProjectionLimits`].
pub fn project_yaml_document_tape_with_limits(
    tree: &CstTree,
    doc_index: usize,
    dup_policy: DuplicateKeyPolicy,
    limits: YamlProjectionLimits,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    let docs = document_nodes(tree);
    let doc_nid = *docs.get(doc_index).ok_or(EditError::NotFound)?;
    let is_last_doc = doc_index + 1 == docs.len();
    let root_val = document_value_node(tree, doc_nid).ok_or(EditError::InvalidTarget)?;
    let tag_handles = collect_tag_handles(tree, doc_nid, &limits)?;
    let mut sink = TapeSink::new(tree.source().as_bytes());
    let regs = sink.init_regs();
    let hash_seed = mix64(tree.index_seed() ^ (tree.source().len() as u64));
    let mut proj = YamlProjector {
        tree,
        sink,
        regs,
        facts: TreeFacts::with_seed(tree.index_seed()),
        prov: Vec::with_capacity(tree.nodes().len()),
        anchors: BTreeMap::new(),
        tag_handles,
        dup_policy,
        limits,
        hash_seed,
        depth: 0,
        expanding: Vec::new(),
        expanded_nodes: 0,
        expanded_bytes: 0,
        expanded_tag_bytes: 0,
        merge_frames: Vec::new(),
        scratch_direct: Vec::new(),
        scratch_hash_slots: Vec::new(),
        scratch_merge_out: Vec::new(),
        scratch_merge_local: Vec::new(),
        scratch_merge_stack: Vec::new(),
    };
    proj.record_doc_outer_comments(doc_nid, is_last_doc);
    proj.run_projection(root_val)?;
    proj.sink.finish_regs(proj.regs);
    let root_close = tree
        .last_token(root_val)
        .and_then(|t| tree.token(t))
        .map_or(tree.source().len() as u64, |t| t.span.end() as u64);
    let tape = proj
        .sink
        .finish(root_close)
        .map_err(|_| EditError::Limit(CstLimitError::NodeLimitExceeded))?;
    proj.facts.finalize();
    Ok((
        tape,
        (!proj.facts.is_empty()).then_some(proj.facts),
        proj.prov,
    ))
}

#[derive(Debug, Clone, Copy)]
enum ProvCtx {
    Direct,
    Alias {
        alias_site: NodeId,
        anchor_node: NodeId,
    },
    Inherited {
        target_map: NodeId,
        source_node: NodeId,
    },
}

struct PreparedScalarKey<'a> {
    nid: NodeId,
    tid: TokenId,
    tok: CstToken,
    raw: &'a [u8],
    style: YamlScalarStyle,
    header_comment: Option<(usize, usize)>,
    val: YamlScalarValue<'a>,
}

enum PreparedKey<'a> {
    Scalar(PreparedScalarKey<'a>),
    Node(NodeId),
}

enum EmitTask<'a> {
    Node {
        nid: NodeId,
        role: NodeRole,
        ctx: ProvCtx,
    },
    PreparedKey {
        entry_nid: Option<NodeId>,
        key: PreparedScalarKey<'a>,
        ctx: ProvCtx,
    },
    EntryComments {
        entry_nid: NodeId,
    },
    ItemComments {
        item_nid: NodeId,
    },
    RegisterAnchors {
        nid: NodeId,
    },
    ExpandMerge {
        target_map: NodeId,
        merge_entry_nid: NodeId,
        ctx: ProvCtx,
    },
    PopMergeFrame,
    CloseContainer {
        nid: NodeId,
        lo: u64,
        kind: NodeKind,
    },
    PopAlias,
    LeaveDepth,
}

struct DirectEntry<'a> {
    entry_nid: NodeId,
    rk: Option<ResolvedKey<'a>>,
    prepared: Option<PreparedKey<'a>>,
    is_merge: bool,
    keep: bool,
}

struct MergeEntry<'a> {
    mk: NodeId,
    mv: NodeId,
    src_en: NodeId,
    rk: ResolvedKey<'a>,
    prepared: Option<PreparedKey<'a>>,
}

enum MergeTask {
    Target(NodeId),
    Map(NodeId),
    PopAlias,
    LeaveMergeDepth,
}

#[inline]
fn hash_resolved_key(rk: &ResolvedKey<'_>, seed: u64) -> u64 {
    match rk {
        ResolvedKey::Null => mix64(seed ^ 0x1111_2222_3333_4444),
        ResolvedKey::Bool(b) => mix64(
            seed ^ if *b {
                0x5555_6666_7777_8888
            } else {
                0x9999_aaaa_bbbb_cccc
            },
        ),
        ResolvedKey::Int(b) => hash_bytes(b.as_ref(), seed ^ 0x2222_3333_4444_5555),
        ResolvedKey::Float(b) => hash_bytes(b.as_ref(), seed ^ 0x3333_4444_5555_6666),
        ResolvedKey::String(b) => hash_bytes(b.as_ref(), seed ^ 0x4444_5555_6666_7777),
        ResolvedKey::Complex(b) => hash_bytes(b.as_slice(), seed ^ 0x5555_6666_7777_8888),
    }
}

struct KeySet<'a> {
    keys: Vec<ResolvedKey<'a>>,
    slots: Vec<u32>,
}

impl<'a> KeySet<'a> {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            slots: Vec::new(),
        }
    }

    fn contains(&self, rk: &ResolvedKey<'_>, seed: u64) -> bool {
        if self.slots.is_empty() {
            return self.keys.iter().any(|k| k == rk);
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash_resolved_key(rk, seed) as usize) & mask;
        loop {
            let cur = self.slots[idx];
            if cur == u32::MAX {
                return false;
            }
            if &self.keys[cur as usize] == rk {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn rebuild_slots(&mut self, seed: u64) {
        let cap = (self.keys.len().saturating_mul(2))
            .next_power_of_two()
            .max(32);
        self.slots.clear();
        self.slots.resize(cap, u32::MAX);
        let mask = cap - 1;
        for i in 0..self.keys.len() {
            let mut idx = (hash_resolved_key(&self.keys[i], seed) as usize) & mask;
            while self.slots[idx] != u32::MAX {
                idx = (idx + 1) & mask;
            }
            self.slots[idx] = i as u32;
        }
    }

    fn insert(&mut self, rk: ResolvedKey<'a>, seed: u64) -> bool {
        if self.contains(&rk, seed) {
            return false;
        }
        let pos = self.keys.len() as u32;
        self.keys.push(rk);
        if self.keys.len() > SMALL_MAP_DEDUP_THRESHOLD {
            if self.slots.is_empty() || self.keys.len().saturating_mul(2) > self.slots.len() {
                self.rebuild_slots(seed);
            } else {
                let mask = self.slots.len() - 1;
                let mut idx = (hash_resolved_key(&self.keys[pos as usize], seed) as usize) & mask;
                while self.slots[idx] != u32::MAX {
                    idx = (idx + 1) & mask;
                }
                self.slots[idx] = pos;
            }
        }
        true
    }
}

struct MergeMapState<'a> {
    direct_keys: KeySet<'a>,
    merged_seen: KeySet<'a>,
}

struct YamlProjector<'a> {
    tree: &'a CstTree,
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    anchors: BTreeMap<&'a [u8], NodeId>,
    tag_handles: BTreeMap<String, String>,
    dup_policy: DuplicateKeyPolicy,
    limits: YamlProjectionLimits,
    hash_seed: u64,
    depth: usize,
    expanding: Vec<NodeId>,
    expanded_nodes: usize,
    expanded_bytes: usize,
    expanded_tag_bytes: usize,
    merge_frames: Vec<MergeMapState<'a>>,
    scratch_direct: Vec<DirectEntry<'a>>,
    scratch_hash_slots: Vec<u32>,
    scratch_merge_out: Vec<MergeEntry<'a>>,
    scratch_merge_local: Vec<(MergeEntry<'a>, bool)>,
    scratch_merge_stack: Vec<MergeTask>,
}

impl<'a> YamlProjector<'a> {
    #[inline]
    fn next_idx(&self) -> u32 {
        self.prov.len() as u32
    }

    #[inline]
    fn enter_depth(&mut self) -> Result<(), EditError> {
        if self.depth >= self.limits.max_depth {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        self.depth += 1;
        Ok(())
    }

    #[inline]
    fn charge_expansion_node(&mut self, extra_bytes: usize) -> Result<(), EditError> {
        self.expanded_nodes = self.expanded_nodes.saturating_add(1);
        if self.expanded_nodes > self.limits.max_alias_nodes {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        self.charge_expansion_bytes(NODE_COST_BYTES.saturating_add(extra_bytes))
    }

    #[inline]
    fn charge_expansion_bytes(&mut self, bytes: usize) -> Result<(), EditError> {
        self.expanded_bytes = self.expanded_bytes.saturating_add(bytes);
        if self.expanded_bytes > self.limits.max_alias_bytes {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }

    #[inline]
    fn bump_budget(&mut self, ctx: ProvCtx) -> Result<(), EditError> {
        if !matches!(ctx, ProvCtx::Direct) {
            self.charge_expansion_node(0)?;
        }
        Ok(())
    }

    fn make_prov(&self, nid: NodeId, ctx: ProvCtx) -> Result<TapeProvenance, EditError> {
        Ok(match ctx {
            ProvCtx::Direct => TapeProvenance::Direct(ChildId::node(nid)?),
            ProvCtx::Alias {
                alias_site,
                anchor_node,
            } => TapeProvenance::YamlAlias {
                alias_site,
                anchor_node,
            },
            ProvCtx::Inherited {
                target_map,
                source_node,
            } => TapeProvenance::YamlInherited {
                target_map,
                source_node,
            },
        })
    }

    #[inline]
    fn check_act(
        &mut self,
        res: (<TapeSink<'a> as DemandSink>::Regs, SinkAction),
    ) -> Result<(), EditError> {
        self.regs = res.0;
        if res.1 == SinkAction::Continue {
            Ok(())
        } else {
            Err(EditError::Limit(CstLimitError::NodeLimitExceeded))
        }
    }

    #[inline]
    fn record_token_comments(&mut self, tid: TokenId, tape_idx: u32) {
        if !self.tree.token(tid).is_some_and(|t| t.has_comment()) {
            return;
        }
        self.record_token_comments_cold(tid, tape_idx);
    }

    #[cold]
    fn record_token_comments_cold(&mut self, tid: TokenId, tape_idx: u32) {
        for &p in self
            .tree
            .leading_trivia(tid)
            .iter()
            .chain(self.tree.trailing_trivia(tid))
        {
            if p.kind().is_comment() {
                let span = if p.is_synth() {
                    let Some(s) = self.facts.push_arena(self.tree.trivia_bytes(p)) else {
                        continue;
                    };
                    s
                } else {
                    FactSpan::source(u64::from(p.offset()), p.len())
                };
                self.facts.push(tape_idx, FactKind::Comment(span));
            }
        }
    }

    fn record_doc_outer_comments(&mut self, doc_nid: NodeId, is_last_doc: bool) {
        for &c in self.tree.children_of(doc_nid) {
            if let Some(tid) = c.as_token() {
                self.record_token_comments(tid, 0);
            }
        }
        if is_last_doc
            && let Some(eof) = self
                .tree
                .children_of(self.tree.root())
                .last()
                .and_then(|c| c.as_token())
            && self
                .tree
                .token(eof)
                .is_some_and(|t| t.token_kind() == TokenKind::EOF)
        {
            self.record_token_comments(eof, 0);
        }
    }

    fn register_subtree_anchors(&mut self, root: NodeId) {
        let mut stack = vec![root];
        while let Some(nid) = stack.pop() {
            if let Some(at) = node_anchor_token(self.tree, nid) {
                let raw = self.tree.token_bytes(at);
                let name = raw.strip_prefix(b"&").unwrap_or(raw);
                self.anchors.insert(name, nid);
            }
            for &c in self.tree.children_of(nid).iter().rev() {
                if let Some(cnid) = c.as_node() {
                    stack.push(cnid);
                }
            }
        }
    }

    fn record_decorations(&mut self, nid: NodeId, tape_idx: u32, register: bool) {
        if register && let Some(at) = node_anchor_token(self.tree, nid) {
            let raw = self.tree.token_bytes(at);
            let name = raw.strip_prefix(b"&").unwrap_or(raw);
            self.anchors.insert(name, nid);
            if let Some(span) = self.token_subspan(at, raw.len() - name.len(), name.len()) {
                self.facts.push(tape_idx, FactKind::YamlAnchor(span));
            }
            self.record_token_comments(at, tape_idx);
        }
        if let Some(tt) = node_tag_token(self.tree, nid) {
            let raw = self.tree.token_bytes(tt);
            if let Some(span) = self.token_subspan(tt, 0, raw.len()) {
                self.facts.push(tape_idx, FactKind::YamlTag(span));
            }
            self.record_token_comments(tt, tape_idx);
        }
    }

    fn record_container_header(
        &mut self,
        nid: NodeId,
        tape_idx: u32,
        ctx: ProvCtx,
    ) -> Result<u64, EditError> {
        let node = *self.tree.node(nid).ok_or(EditError::InvalidTarget)?;
        self.resolve_tag_str(nid)?;
        self.record_decorations(nid, tape_idx, matches!(ctx, ProvCtx::Direct));
        let st = if node.has_flag(node_flags::FLOW) {
            FactStyle::Flow
        } else {
            FactStyle::Block
        };
        self.facts.push(tape_idx, FactKind::Style(st));
        for &c in self.tree.children_of(nid) {
            if let Some(tid) = c.as_token()
                && self
                    .tree
                    .token(tid)
                    .is_some_and(|t| t.token_kind() == TokenKind::PUNCT)
            {
                self.record_token_comments(tid, tape_idx);
            }
        }
        Ok(self
            .tree
            .first_token(nid)
            .and_then(|t| self.tree.token(t))
            .map_or(0, |t| u64::from(t.span.offset())))
    }

    fn token_subspan(&mut self, tid: TokenId, rel: usize, len: usize) -> Option<FactSpan> {
        let tok = self.tree.token(tid)?;
        let slice = self.tree.token_bytes(tid).get(rel..rel + len)?;
        if tok.span.is_synth() {
            self.facts.push_arena(slice)
        } else {
            Some(FactSpan::source(
                u64::from(tok.span.offset()) + rel as u64,
                len as u32,
            ))
        }
    }

    fn charge_tag_bytes(&mut self, len: usize) -> Result<(), EditError> {
        self.expanded_tag_bytes = self.expanded_tag_bytes.saturating_add(len);
        if self.expanded_tag_bytes > self.limits.max_expanded_tag_bytes {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }

    fn resolve_tag_str(&mut self, nid: NodeId) -> Result<Option<Cow<'a, str>>, EditError> {
        let Some(tt) = node_tag_token(self.tree, nid) else {
            return Ok(None);
        };
        let raw =
            core::str::from_utf8(self.tree.token_bytes(tt)).map_err(|_| EditError::SyntaxError)?;
        if let Some(inner) = raw.strip_prefix("!<").and_then(|s| s.strip_suffix('>')) {
            self.charge_tag_bytes(inner.len())?;
            return Ok(Some(Cow::Borrowed(inner)));
        }
        if raw == "!" {
            self.charge_tag_bytes(1)?;
            return Ok(Some(Cow::Borrowed(raw)));
        }
        let rest = raw.strip_prefix('!').ok_or(EditError::SyntaxError)?;
        if let Some(b2) = rest.find('!') {
            let handle = &raw[..=b2 + 1];
            let suffix = &rest[b2 + 1..];
            if let Some(pfx_len) = self.tag_handles.get(handle).map(String::len) {
                let total = pfx_len.saturating_add(suffix.len());
                self.charge_tag_bytes(total)?;
                let mut full = String::with_capacity(total);
                if let Some(pfx) = self.tag_handles.get(handle) {
                    full.push_str(pfx);
                }
                full.push_str(suffix);
                return Ok(Some(Cow::Owned(full)));
            }
            if handle == "!!" {
                self.charge_tag_bytes(raw.len())?;
                return Ok(Some(Cow::Borrowed(raw)));
            }
            return Err(EditError::SyntaxError);
        }
        if let Some(pfx_len) = self.tag_handles.get("!").map(String::len) {
            let total = pfx_len.saturating_add(rest.len());
            self.charge_tag_bytes(total)?;
            let mut full = String::with_capacity(total);
            if let Some(pfx) = self.tag_handles.get("!") {
                full.push_str(pfx);
            }
            full.push_str(rest);
            return Ok(Some(Cow::Owned(full)));
        }
        self.charge_tag_bytes(raw.len())?;
        Ok(Some(Cow::Borrowed(raw)))
    }

    fn lookup_anchor(&self, alias_nid: NodeId) -> Result<(TokenId, &'a [u8], NodeId), EditError> {
        let tid = self
            .tree
            .first_token(alias_nid)
            .ok_or(EditError::InvalidTarget)?;
        let name = self
            .tree
            .token_bytes(tid)
            .strip_prefix(b"*")
            .ok_or(EditError::SyntaxError)?;
        let &target = self.anchors.get(name).ok_or(EditError::SyntaxError)?;
        Ok((tid, name, target))
    }

    /// Iterative explicit-heap-stack YAML tape projector (zero native Rust recursion).
    fn run_projection(&mut self, root_val: NodeId) -> Result<(), EditError> {
        let mut stack: Vec<EmitTask<'a>> = Vec::with_capacity(64);
        stack.push(EmitTask::Node {
            nid: root_val,
            role: NodeRole::Value,
            ctx: ProvCtx::Direct,
        });

        while let Some(task) = stack.pop() {
            match task {
                EmitTask::LeaveDepth => {
                    self.depth -= 1;
                }
                EmitTask::PopAlias => {
                    self.expanding.pop();
                }
                EmitTask::CloseContainer { nid, lo, kind } => {
                    let close_off = self
                        .tree
                        .last_token(nid)
                        .and_then(|t| self.tree.token(t))
                        .map_or(lo, |t| t.span.end() as u64);
                    let close = self.sink.on_close(self.regs, close_off, kind);
                    self.check_act(close)?;
                }
                EmitTask::ItemComments { item_nid } => {
                    let item_idx = self.next_idx();
                    for &ic in self.tree.children_of(item_nid) {
                        if let Some(tid) = ic.as_token() {
                            self.record_token_comments(tid, item_idx);
                        }
                    }
                }
                EmitTask::EntryComments { entry_nid } => {
                    let eidx = self.next_idx();
                    for &ec in self.tree.children_of(entry_nid) {
                        if let Some(tid) = ec.as_token() {
                            self.record_token_comments(tid, eidx);
                        }
                    }
                }
                EmitTask::PopMergeFrame => {
                    self.merge_frames.pop();
                }
                EmitTask::RegisterAnchors { nid } => {
                    self.register_subtree_anchors(nid);
                }
                EmitTask::ExpandMerge {
                    target_map,
                    merge_entry_nid,
                    ctx,
                } => {
                    let mv = entry_value_node(self.tree, merge_entry_nid)
                        .ok_or(EditError::InvalidTarget)?;
                    let mut merge_out = core::mem::take(&mut self.scratch_merge_out);
                    merge_out.clear();
                    let res = self.collect_merge_entries(mv, &mut merge_out);
                    if let Err(e) = res {
                        merge_out.clear();
                        self.scratch_merge_out = merge_out;
                        return Err(e);
                    }
                    let mark = stack.len();
                    let seed = self.hash_seed;
                    let frame = self
                        .merge_frames
                        .last_mut()
                        .ok_or(EditError::InvalidTarget)?;
                    for entry in merge_out.drain(..) {
                        if frame.direct_keys.contains(&entry.rk, seed) {
                            continue;
                        }
                        if !frame.merged_seen.insert(entry.rk, seed) {
                            continue;
                        }
                        let inh = match ctx {
                            ProvCtx::Direct => ProvCtx::Inherited {
                                target_map,
                                source_node: entry.src_en,
                            },
                            other => other,
                        };
                        match entry.prepared {
                            Some(PreparedKey::Scalar(sc)) => {
                                stack.push(EmitTask::PreparedKey {
                                    entry_nid: None,
                                    key: sc,
                                    ctx: inh,
                                });
                            }
                            _ => {
                                stack.push(EmitTask::Node {
                                    nid: entry.mk,
                                    role: NodeRole::Key,
                                    ctx: inh,
                                });
                            }
                        }
                        stack.push(EmitTask::Node {
                            nid: entry.mv,
                            role: NodeRole::Value,
                            ctx: inh,
                        });
                    }
                    stack[mark..].reverse();
                    self.scratch_merge_out = merge_out;
                }
                EmitTask::PreparedKey {
                    entry_nid,
                    key,
                    ctx,
                } => {
                    if let Some(enid) = entry_nid {
                        let eidx = self.next_idx();
                        for &ec in self.tree.children_of(enid) {
                            if let Some(tid) = ec.as_token() {
                                self.record_token_comments(tid, eidx);
                            }
                        }
                    }
                    self.bump_budget(ctx)?;
                    self.emit_prepared_scalar(key, NodeRole::Key, ctx)?;
                }
                EmitTask::Node { nid, role, ctx } => {
                    self.bump_budget(ctx)?;
                    match self
                        .tree
                        .node(nid)
                        .ok_or(EditError::InvalidTarget)?
                        .syntax_kind()
                    {
                        SyntaxKind::SCALAR => self.emit_scalar(nid, role, ctx)?,
                        SyntaxKind::YAML_ALIAS => {
                            let (tid, name, target) = self.lookup_anchor(nid)?;
                            let name_len = name.len();
                            if self.expanding.len() >= self.limits.max_alias_depth {
                                return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                            }
                            if self.expanding.contains(&target) {
                                return Err(EditError::SyntaxError);
                            }
                            let tape_idx = self.next_idx();
                            if let Some(span) = self.token_subspan(tid, 1, name_len) {
                                self.facts.push(tape_idx, FactKind::YamlAlias(span));
                            }
                            self.record_token_comments(tid, tape_idx);
                            self.expanding.push(target);
                            stack.push(EmitTask::PopAlias);
                            stack.push(EmitTask::Node {
                                nid: target,
                                role,
                                ctx: ProvCtx::Alias {
                                    alias_site: nid,
                                    anchor_node: target,
                                },
                            });
                        }
                        SyntaxKind::SEQUENCE | SyntaxKind::MAPPING if role == NodeRole::Key => {
                            self.enter_depth()?;
                            let res = (|| -> Result<(), EditError> {
                                self.resolve_tag_str(nid)?;
                                if !matches!(ctx, ProvCtx::Direct) {
                                    let est = self
                                        .tree
                                        .clean_subtree_origin_range(nid)
                                        .map_or(NODE_COST_BYTES, |r| r.len());
                                    self.charge_expansion_bytes(est)?;
                                }
                                let repr = self.canonical_complex_key(nid)?;
                                if !matches!(ctx, ProvCtx::Direct) {
                                    self.charge_expansion_bytes(repr.len())?;
                                }
                                self.prov.push(self.make_prov(nid, ctx)?);
                                let fl = if repr.is_ascii() {
                                    tape_flags::PURE_ASCII
                                } else {
                                    0
                                };
                                let act = self.sink.on_scalar_bytes(
                                    self.regs,
                                    &repr,
                                    NodeKind::String,
                                    NodeRole::Key,
                                    fl,
                                );
                                self.check_act(act)
                            })();
                            self.depth -= 1;
                            res?;
                        }
                        SyntaxKind::SEQUENCE => {
                            self.enter_depth()?;
                            stack.push(EmitTask::LeaveDepth);
                            let tape_idx = self.next_idx();
                            let lo = self.record_container_header(nid, tape_idx, ctx)?;
                            self.prov.push(self.make_prov(nid, ctx)?);
                            let open =
                                self.sink
                                    .on_open(self.regs, lo, NodeKind::Array, NodeRole::Value);
                            self.check_act(open)?;
                            stack.push(EmitTask::CloseContainer {
                                nid,
                                lo,
                                kind: NodeKind::Array,
                            });
                            for &c in self.tree.children_of(nid).iter().rev() {
                                let Some(item) = c.as_node() else { continue };
                                if self
                                    .tree
                                    .node(item)
                                    .is_none_or(|n| n.syntax_kind() != SyntaxKind::ITEM)
                                {
                                    continue;
                                }
                                if let Some(vn) = entry_value_node(self.tree, item) {
                                    stack.push(EmitTask::Node {
                                        nid: vn,
                                        role: NodeRole::Value,
                                        ctx,
                                    });
                                }
                                stack.push(EmitTask::ItemComments { item_nid: item });
                            }
                        }
                        SyntaxKind::MAPPING => {
                            self.enter_depth()?;
                            stack.push(EmitTask::LeaveDepth);
                            self.push_mapping_tasks(nid, ctx, &mut stack)?;
                        }
                        _ => return Err(EditError::InvalidTarget),
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_prepared_scalar(
        &mut self,
        sc: PreparedScalarKey<'a>,
        role: NodeRole,
        ctx: ProvCtx,
    ) -> Result<(), EditError> {
        let tape_idx = self.next_idx();
        self.record_decorations(sc.nid, tape_idx, matches!(ctx, ProvCtx::Direct));
        if !matches!(ctx, ProvCtx::Direct) {
            self.charge_expansion_bytes(sc.raw.len())?;
        }
        self.record_token_comments(sc.tid, tape_idx);
        if let Some((lo, hi)) = sc.header_comment
            && let Some(span) = self.token_subspan(sc.tid, lo, hi - lo)
        {
            self.facts.push(tape_idx, FactKind::Comment(span));
        }
        if sc.style != YamlScalarStyle::Plain {
            let fs = match sc.style {
                YamlScalarStyle::Single => FactStyle::Single,
                YamlScalarStyle::Double => FactStyle::Double,
                YamlScalarStyle::Literal => FactStyle::Literal,
                YamlScalarStyle::Folded => FactStyle::Folded,
                YamlScalarStyle::Plain => FactStyle::Plain,
            };
            self.facts.push(tape_idx, FactKind::Style(fs));
        }
        self.prov.push(self.make_prov(sc.nid, ctx)?);
        let off = u64::from(sc.tok.span.offset());
        let res = match sc.val {
            YamlScalarValue::Null => {
                if sc.tok.span.is_synth() {
                    self.sink
                        .on_scalar_bytes(self.regs, b"null", NodeKind::Null, role, 0)
                } else {
                    self.sink
                        .on_scalar(self.regs, off, 0, NodeKind::Null, role, 0)
                }
            }
            YamlScalarValue::Bool(b) => {
                let kind = if b { NodeKind::True } else { NodeKind::False };
                if sc.tok.span.is_synth() {
                    self.sink.on_scalar_bytes(
                        self.regs,
                        if b { b"true" } else { b"false" },
                        kind,
                        role,
                        0,
                    )
                } else {
                    self.sink
                        .on_scalar(self.regs, off, sc.raw.len() as u32, kind, role, 0)
                }
            }
            YamlScalarValue::Int(dec, nst) => {
                if nst == YamlNumStyle::Hex {
                    self.facts.push(tape_idx, FactKind::Style(FactStyle::Hex));
                } else if nst == YamlNumStyle::Octal {
                    self.facts.push(tape_idx, FactKind::Style(FactStyle::Octal));
                }
                let dec_b = dec.as_ref();
                let digits = dec_b.strip_prefix(b"-").unwrap_or(dec_b).len();
                let fl = if digits <= 18 {
                    tape_flags::INT_FAST
                } else {
                    0
                };
                if !sc.tok.span.is_synth() && dec_b == sc.raw {
                    self.sink.on_scalar(
                        self.regs,
                        off,
                        sc.raw.len() as u32,
                        NodeKind::Number,
                        role,
                        fl,
                    )
                } else {
                    self.sink
                        .on_scalar_bytes(self.regs, dec_b, NodeKind::Number, role, fl)
                }
            }
            YamlScalarValue::Float(dec) => {
                let dec_b = dec.as_ref();
                if !sc.tok.span.is_synth() && dec_b == sc.raw {
                    self.sink.on_scalar(
                        self.regs,
                        off,
                        sc.raw.len() as u32,
                        NodeKind::Number,
                        role,
                        tape_flags::HAS_FRAC_OR_EXP,
                    )
                } else {
                    self.sink.on_scalar_bytes(
                        self.regs,
                        dec_b,
                        NodeKind::Number,
                        role,
                        tape_flags::HAS_FRAC_OR_EXP,
                    )
                }
            }
            YamlScalarValue::NonFinite(f) => {
                self.sink
                    .on_typed_scalar(self.regs, f.to_bits(), 0, NodeKind::Float, role, 0)
            }
            YamlScalarValue::String(bytes) => {
                let slice = bytes.as_ref();
                let fl = if slice.is_ascii() {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                if !sc.tok.span.is_synth() && sc.style == YamlScalarStyle::Plain && slice == sc.raw
                {
                    self.sink.on_scalar(
                        self.regs,
                        off,
                        sc.raw.len() as u32,
                        NodeKind::String,
                        role,
                        fl,
                    )
                } else {
                    self.sink
                        .on_scalar_bytes(self.regs, slice, NodeKind::String, role, fl)
                }
            }
        };
        self.check_act(res)
    }

    fn prepare_scalar(&mut self, nid: NodeId) -> Result<PreparedScalarKey<'a>, EditError> {
        let (_, tid) = scalar_payload_token(self.tree, nid).ok_or(EditError::InvalidTarget)?;
        let tok = *self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let raw = self.tree.token_bytes(tid);
        let style = detect_token_style(&tok, Some(raw)).unwrap_or(YamlScalarStyle::Plain);
        // Lazy `scalar_parent_indent`: only walk parent indent for `|`/`>` block scalars.
        let parent_indent = match style {
            YamlScalarStyle::Literal | YamlScalarStyle::Folded => {
                scalar_parent_indent(self.tree, nid)
            }
            _ => 0,
        };
        let DecodedScalarCow {
            bytes: decoded,
            header_comment,
        } = decode_scalar_token_cow(raw, style, parent_indent)?;
        let tag = self.resolve_tag_str(nid)?;
        let val = resolve_yaml_scalar(decoded, style, tag.as_deref())?;
        Ok(PreparedScalarKey {
            nid,
            tid,
            tok,
            raw,
            style,
            header_comment,
            val,
        })
    }

    fn emit_scalar(&mut self, nid: NodeId, role: NodeRole, ctx: ProvCtx) -> Result<(), EditError> {
        let sc = self.prepare_scalar(nid)?;
        self.emit_prepared_scalar(sc, role, ctx)
    }

    fn push_mapping_tasks(
        &mut self,
        nid: NodeId,
        ctx: ProvCtx,
        stack: &mut Vec<EmitTask<'a>>,
    ) -> Result<(), EditError> {
        let tape_idx = self.next_idx();
        let lo = self.record_container_header(nid, tape_idx, ctx)?;

        let mut direct = core::mem::take(&mut self.scratch_direct);
        direct.clear();
        let mut slots = core::mem::take(&mut self.scratch_hash_slots);

        let res: Result<(), EditError> = (|| {
            let kids = self.tree.children_of(nid);
            let mut has_any_merge = false;
            for &c in kids {
                let Some(en) = c.as_node() else { continue };
                match self.tree.node(en).map(|n| n.syntax_kind()) {
                    Some(SyntaxKind::YAML_MERGE_KEY) => {
                        has_any_merge = true;
                        direct.push(DirectEntry {
                            entry_nid: en,
                            rk: None,
                            prepared: None,
                            is_merge: true,
                            keep: true,
                        });
                    }
                    Some(SyntaxKind::ENTRY) => {
                        let kn = entry_key_node(self.tree, en).ok_or(EditError::InvalidTarget)?;
                        let (rk, prepared) = self.resolve_key_prepared(kn)?;
                        direct.push(DirectEntry {
                            entry_nid: en,
                            rk: Some(rk),
                            prepared: Some(prepared),
                            is_merge: false,
                            keep: true,
                        });
                    }
                    _ => {}
                }
            }

            // Small-mapping linear dedup fast path (<= 16 entries): zero hash table / BTreeMap alloc.
            // Large-mapping fast path: reusable seeded open-addressed hash table (zero key clones).
            let use_hash = direct.len() > SMALL_MAP_DEDUP_THRESHOLD;
            let seed = self.hash_seed;
            if use_hash {
                let cap = (direct.len() * 2).next_power_of_two().max(32);
                slots.clear();
                slots.resize(cap, u32::MAX);
                let mask = cap - 1;
                for i in 0..direct.len() {
                    if direct[i].is_merge {
                        continue;
                    }
                    let rk_i = direct[i].rk.as_ref().ok_or(EditError::InvalidTarget)?;
                    let h = hash_resolved_key(rk_i, seed);
                    let mut idx = (h as usize) & mask;
                    loop {
                        let cur = slots[idx];
                        if cur == u32::MAX {
                            slots[idx] = i as u32;
                            break;
                        }
                        if direct[cur as usize].rk.as_ref() == Some(rk_i) {
                            match self.dup_policy {
                                DuplicateKeyPolicy::Refuse => return Err(EditError::SyntaxError),
                                DuplicateKeyPolicy::First => direct[i].keep = false,
                                DuplicateKeyPolicy::Last => {
                                    direct[cur as usize].keep = false;
                                    slots[idx] = i as u32;
                                }
                                DuplicateKeyPolicy::All => {}
                            }
                            break;
                        }
                        idx = (idx + 1) & mask;
                    }
                }
            } else {
                for i in 0..direct.len() {
                    if direct[i].is_merge {
                        continue;
                    }
                    let (head, tail) = direct.split_at_mut(i);
                    let entry_i = &mut tail[0];
                    let rk_i = entry_i.rk.as_ref().ok_or(EditError::InvalidTarget)?;
                    for entry_j in head.iter_mut() {
                        if entry_j.is_merge || !entry_j.keep {
                            continue;
                        }
                        if entry_j.rk.as_ref() == Some(rk_i) {
                            match self.dup_policy {
                                DuplicateKeyPolicy::Refuse => return Err(EditError::SyntaxError),
                                DuplicateKeyPolicy::First => {
                                    entry_i.keep = false;
                                    break;
                                }
                                DuplicateKeyPolicy::Last => {
                                    entry_j.keep = false;
                                }
                                DuplicateKeyPolicy::All => {}
                            }
                        }
                    }
                }
            }

            self.prov.push(self.make_prov(nid, ctx)?);
            let open = self
                .sink
                .on_open(self.regs, lo, NodeKind::Object, NodeRole::Value);
            self.check_act(open)?;

            stack.push(EmitTask::CloseContainer {
                nid,
                lo,
                kind: NodeKind::Object,
            });

            if has_any_merge {
                let mut direct_keys = KeySet::new();
                for entry in direct.iter_mut() {
                    if !entry.is_merge
                        && entry.keep
                        && let Some(rk) = entry.rk.take()
                    {
                        direct_keys.insert(rk, seed);
                    }
                }
                self.merge_frames.push(MergeMapState {
                    direct_keys,
                    merged_seen: KeySet::new(),
                });
                stack.push(EmitTask::PopMergeFrame);
            }

            let mark = stack.len();
            for entry in &mut direct {
                if !entry.keep {
                    if matches!(ctx, ProvCtx::Direct) {
                        stack.push(EmitTask::RegisterAnchors {
                            nid: entry.entry_nid,
                        });
                    }
                    continue;
                }
                if entry.is_merge {
                    // Defer merge resolution until all earlier entries in this mapping have run
                    // and registered (or shadowed) their `&anchor`s in `self.anchors`.
                    stack.push(EmitTask::ExpandMerge {
                        target_map: nid,
                        merge_entry_nid: entry.entry_nid,
                        ctx,
                    });
                } else {
                    let entry_nid = entry.entry_nid;
                    let vn =
                        entry_value_node(self.tree, entry_nid).ok_or(EditError::InvalidTarget)?;
                    match entry.prepared.take().ok_or(EditError::InvalidTarget)? {
                        PreparedKey::Scalar(sc) => {
                            stack.push(EmitTask::PreparedKey {
                                entry_nid: Some(entry_nid),
                                key: sc,
                                ctx,
                            });
                        }
                        PreparedKey::Node(kn) => {
                            stack.push(EmitTask::EntryComments { entry_nid });
                            stack.push(EmitTask::Node {
                                nid: kn,
                                role: NodeRole::Key,
                                ctx,
                            });
                        }
                    }
                    stack.push(EmitTask::Node {
                        nid: vn,
                        role: NodeRole::Value,
                        ctx,
                    });
                }
            }

            stack[mark..].reverse();
            Ok(())
        })();

        direct.clear();
        self.scratch_direct = direct;
        self.scratch_hash_slots = slots;
        res
    }

    /// Iterative merge-key entry collector using an explicit heap stack (zero native recursion).
    fn collect_merge_entries(
        &mut self,
        root_target: NodeId,
        out: &mut Vec<MergeEntry<'a>>,
    ) -> Result<(), EditError> {
        let mut stack = core::mem::take(&mut self.scratch_merge_stack);
        let mut local = core::mem::take(&mut self.scratch_merge_local);
        stack.clear();
        stack.push(MergeTask::Target(root_target));
        let mut merge_depth = 0usize;
        let max_merge_depth = self.limits.max_alias_depth.max(1);
        let res: Result<(), EditError> = (|| {
            while let Some(task) = stack.pop() {
                match task {
                    MergeTask::LeaveMergeDepth => {
                        merge_depth -= 1;
                    }
                    MergeTask::PopAlias => {
                        self.expanding.pop();
                    }
                    MergeTask::Target(target) => {
                        if merge_depth >= max_merge_depth {
                            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                        }
                        merge_depth += 1;
                        stack.push(MergeTask::LeaveMergeDepth);
                        self.charge_expansion_node(0)?;
                        match self
                            .tree
                            .node(target)
                            .ok_or(EditError::InvalidTarget)?
                            .syntax_kind()
                        {
                            SyntaxKind::YAML_ALIAS => {
                                let (_, _, anchor) = self.lookup_anchor(target)?;
                                if self.expanding.len() >= self.limits.max_alias_depth {
                                    return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                                }
                                if self.expanding.contains(&anchor) {
                                    return Err(EditError::SyntaxError);
                                }
                                self.expanding.push(anchor);
                                stack.push(MergeTask::PopAlias);
                                stack.push(MergeTask::Map(anchor));
                            }
                            SyntaxKind::MAPPING => {
                                stack.push(MergeTask::Map(target));
                            }
                            SyntaxKind::SEQUENCE => {
                                let mark = stack.len();
                                for &c in self.tree.children_of(target) {
                                    let Some(item) = c.as_node() else { continue };
                                    if self
                                        .tree
                                        .node(item)
                                        .is_none_or(|n| n.syntax_kind() != SyntaxKind::ITEM)
                                    {
                                        continue;
                                    }
                                    let elem = entry_value_node(self.tree, item)
                                        .ok_or(EditError::InvalidTarget)?;
                                    if !matches!(
                                        self.tree
                                            .node(elem)
                                            .ok_or(EditError::InvalidTarget)?
                                            .syntax_kind(),
                                        SyntaxKind::YAML_ALIAS | SyntaxKind::MAPPING
                                    ) {
                                        return Err(EditError::SyntaxError);
                                    }
                                    stack.push(MergeTask::Target(elem));
                                }
                                stack[mark..].reverse();
                            }
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    MergeTask::Map(map_nid) => {
                        if self
                            .tree
                            .node(map_nid)
                            .is_none_or(|n| n.syntax_kind() != SyntaxKind::MAPPING)
                        {
                            return Err(EditError::SyntaxError);
                        }
                        local.clear();
                        let nested_mark = stack.len();
                        for &c in self.tree.children_of(map_nid) {
                            let Some(en) = c.as_node() else { continue };
                            match self.tree.node(en).map(|n| n.syntax_kind()) {
                                Some(SyntaxKind::ENTRY) => {
                                    let mk = entry_key_node(self.tree, en)
                                        .ok_or(EditError::InvalidTarget)?;
                                    let mv = entry_value_node(self.tree, en)
                                        .ok_or(EditError::InvalidTarget)?;
                                    let key_bytes = self
                                        .tree
                                        .first_token(mk)
                                        .map_or(0, |t| self.tree.token_bytes(t).len());
                                    self.charge_expansion_node(key_bytes)?;
                                    let (rk, prepared) = self.resolve_key_prepared(mk)?;
                                    local.push((
                                        MergeEntry {
                                            mk,
                                            mv,
                                            src_en: en,
                                            rk,
                                            prepared: Some(prepared),
                                        },
                                        true,
                                    ));
                                }
                                Some(SyntaxKind::YAML_MERGE_KEY) => {
                                    self.charge_expansion_node(0)?;
                                    if let Some(mv) = entry_value_node(self.tree, en) {
                                        stack.push(MergeTask::Target(mv));
                                    }
                                }
                                _ => {}
                            }
                        }
                        stack[nested_mark..].reverse();
                        if local.len() <= SMALL_MAP_DEDUP_THRESHOLD {
                            for i in 0..local.len() {
                                for j in 0..i {
                                    if !local[j].1 {
                                        continue;
                                    }
                                    if local[j].0.rk == local[i].0.rk {
                                        match self.dup_policy {
                                            DuplicateKeyPolicy::Refuse => {
                                                return Err(EditError::SyntaxError);
                                            }
                                            DuplicateKeyPolicy::First => {
                                                local[i].1 = false;
                                                break;
                                            }
                                            DuplicateKeyPolicy::Last => local[j].1 = false,
                                            DuplicateKeyPolicy::All => {}
                                        }
                                    }
                                }
                            }
                        } else {
                            let mut seen: BTreeMap<ResolvedKey<'a>, usize> = BTreeMap::new();
                            for i in 0..local.len() {
                                if let Some(&prev) = seen.get(&local[i].0.rk) {
                                    match self.dup_policy {
                                        DuplicateKeyPolicy::Refuse => {
                                            return Err(EditError::SyntaxError);
                                        }
                                        DuplicateKeyPolicy::First => local[i].1 = false,
                                        DuplicateKeyPolicy::Last => {
                                            local[prev].1 = false;
                                            seen.insert(local[i].0.rk.clone(), i);
                                        }
                                        DuplicateKeyPolicy::All => {}
                                    }
                                } else {
                                    seen.insert(local[i].0.rk.clone(), i);
                                }
                            }
                        }
                        for (entry, k) in local.drain(..) {
                            if k {
                                out.push(entry);
                            }
                        }
                    }
                }
            }
            Ok(())
        })();
        if res.is_err() {
            while let Some(task) = stack.pop() {
                if matches!(task, MergeTask::PopAlias) {
                    self.expanding.pop();
                }
            }
        }
        stack.clear();
        local.clear();
        self.scratch_merge_stack = stack;
        self.scratch_merge_local = local;
        res
    }

    /// Iteratively resolves a YAML mapping key, returning both its [`ResolvedKey`] and a
    /// reusable [`PreparedKey`] so scalar keys are never decoded twice.
    fn resolve_key_prepared(
        &mut self,
        key_nid: NodeId,
    ) -> Result<(ResolvedKey<'a>, PreparedKey<'a>), EditError> {
        let first_kind = self
            .tree
            .node(key_nid)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind();
        if first_kind == SyntaxKind::SCALAR {
            let sc = self.prepare_scalar(key_nid)?;
            let rk = ResolvedKey::from_scalar(&sc.val);
            return Ok((rk, PreparedKey::Scalar(sc)));
        }
        // Iterative alias chain resolution (zero recursion).
        let mut cur = key_nid;
        let saved_exp_len = self.expanding.len();
        let res = (|| -> Result<ResolvedKey<'a>, EditError> {
            loop {
                match self
                    .tree
                    .node(cur)
                    .ok_or(EditError::InvalidTarget)?
                    .syntax_kind()
                {
                    SyntaxKind::SCALAR => {
                        let sc = self.prepare_scalar(cur)?;
                        return Ok(ResolvedKey::from_scalar(&sc.val));
                    }
                    SyntaxKind::YAML_ALIAS => {
                        let (_, _, target) = self.lookup_anchor(cur)?;
                        if self.expanding.len() >= self.limits.max_alias_depth {
                            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                        }
                        if self.expanding.contains(&target) {
                            return Err(EditError::SyntaxError);
                        }
                        self.expanding.push(target);
                        cur = target;
                    }
                    _ => return Ok(ResolvedKey::Complex(self.canonical_complex_key(cur)?)),
                }
            }
        })();
        self.expanding.truncate(saved_exp_len);
        Ok((res?, PreparedKey::Node(key_nid)))
    }

    fn canonical_complex_key(&self, nid: NodeId) -> Result<Vec<u8>, EditError> {
        let mut out = Vec::new();
        self.tree.render_subtree_into(nid, &mut out);
        Ok(core::str::from_utf8(&out)
            .map_err(|_| EditError::SyntaxError)?
            .trim()
            .as_bytes()
            .to_vec())
    }
}

#[inline]
fn scalar_parent_indent(tree: &CstTree, scalar_nid: NodeId) -> usize {
    let parent = tree
        .node(scalar_nid)
        .map_or(NodeId::NONE, |n| NodeId(n.parent));
    if tree
        .node(parent)
        .is_some_and(|p| p.syntax_kind() == SyntaxKind::YAML_DOCUMENT)
    {
        return 0;
    }
    node_base_indent_col(tree, parent)
}

pub(crate) fn decode_scalar_token_cow(
    raw: &[u8],
    style: YamlScalarStyle,
    parent_indent: usize,
) -> Result<DecodedScalarCow<'_>, EditError> {
    match style {
        YamlScalarStyle::Plain => Ok(DecodedScalarCow {
            bytes: decode_plain_scalar_cow(raw),
            header_comment: None,
        }),
        YamlScalarStyle::Single => Ok(DecodedScalarCow {
            bytes: decode_single_quoted_cow(raw)?,
            header_comment: None,
        }),
        YamlScalarStyle::Double => Ok(DecodedScalarCow {
            bytes: decode_double_quoted_cow(raw)?,
            header_comment: None,
        }),
        YamlScalarStyle::Literal | YamlScalarStyle::Folded => {
            let DecodedBlockScalar {
                bytes,
                header_comment,
            } = decode_block_scalar(raw, parent_indent)?;
            Ok(DecodedScalarCow {
                bytes: Cow::Owned(bytes),
                header_comment,
            })
        }
    }
}

pub(crate) fn decode_scalar_token(
    raw: &[u8],
    style: YamlScalarStyle,
    parent_indent: usize,
) -> Result<DecodedBlockScalar, EditError> {
    let DecodedScalarCow {
        bytes,
        header_comment,
    } = decode_scalar_token_cow(raw, style, parent_indent)?;
    Ok(DecodedBlockScalar {
        bytes: bytes.into_owned(),
        header_comment,
    })
}

fn collect_tag_handles(
    tree: &CstTree,
    doc_nid: NodeId,
    limits: &YamlProjectionLimits,
) -> Result<BTreeMap<String, String>, EditError> {
    let mut handles = BTreeMap::new();
    for &c in tree.children_of(doc_nid) {
        if let Some(nid) = c.as_node()
            && tree
                .node(nid)
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::YAML_DIRECTIVE)
            && let Some(tid) = tree.first_token(nid)
            && let Ok(text) = core::str::from_utf8(tree.token_bytes(tid))
            && let Some(rest) = text.strip_prefix("%TAG")
            && rest.starts_with([' ', '\t'])
        {
            let mut parts = rest.split_ascii_whitespace();
            let handle = parts.next().ok_or(EditError::SyntaxError)?;
            let pfx = parts.next().ok_or(EditError::SyntaxError)?;
            if parts.next().is_some()
                || !is_valid_tag_handle(handle)
                || pfx.is_empty()
                || pfx.len() > limits.max_tag_prefix_bytes
            {
                return Err(EditError::SyntaxError);
            }
            if handles.len() >= limits.max_tag_handles {
                return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
            }
            if handles
                .insert(String::from(handle), String::from(pfx))
                .is_some()
            {
                return Err(EditError::SyntaxError);
            }
        }
    }
    Ok(handles)
}
