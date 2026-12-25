//! YAML 1.2 `TreeTape`, `TreeFacts`, and `TapeProvenance` projector with explicit heap state
//! stacks, zero-copy `Cow` scalar decoding, small-mapping linear dedup, alias/merge-key
//! resolution, cycle detection, and byte-weighted expansion budgets.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::parse::{MAX_TAG_HANDLES_PER_DOC, MAX_TAG_PREFIX_BYTES, parse_tag_directive};
use super::scalar::{
    DecodedBlockScalar, ResolvedKey, YamlNumStyle, YamlScalarStyle, YamlScalarValue,
    decode_block_scalar, decode_double_quoted_cow, decode_plain_scalar_cow,
    decode_single_quoted_cow, resolve_yaml_scalar,
};
use super::{
    detect_token_style, document_nodes, document_value_node, entry_key_node, entry_value_node,
    node_anchor_token, node_base_indent_col, node_tag_token, scalar_payload_token,
};
use crate::model::columnar::hash::{hash_bytes, mix64};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::record_token_comments_to_facts;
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

/// Resource caps enforced during YAML CST-to-`TreeTape` projection.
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

/// Projects the first document of a YAML [`CstTree`] using [`DuplicateKeyPolicy::Last`].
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

/// Projects document `doc_index` of a YAML stream [`CstTree`].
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

/// Projects document `doc_index` of a YAML stream [`CstTree`] with explicit [`YamlProjectionLimits`].
pub fn project_yaml_document_tape_with_limits(
    tree: &CstTree,
    doc_index: usize,
    dup_policy: DuplicateKeyPolicy,
    limits: YamlProjectionLimits,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    let docs = document_nodes(tree);
    let doc_nid = *docs.get(doc_index).ok_or(EditError::NotFound)?;
    let root_val = document_value_node(tree, doc_nid).ok_or(EditError::InvalidTarget)?;
    let tag_handles = collect_tag_handles(tree, doc_nid, &limits)?;
    let mut sink = TapeSink::new(tree.source().as_bytes());
    let regs = sink.init_regs();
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
        hash_seed: mix64(tree.index_seed() ^ (tree.source().len() as u64)),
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
    proj.record_doc_outer_comments(doc_nid, doc_index + 1 == docs.len());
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
    Alias(NodeId, NodeId),
    Inherited(NodeId, NodeId),
}

struct PreparedScalar<'a> {
    nid: NodeId,
    tid: TokenId,
    tok: CstToken,
    raw: &'a [u8],
    style: YamlScalarStyle,
    header_comment: Option<(usize, usize)>,
    val: YamlScalarValue<'a>,
}

enum PreparedKey<'a> {
    Scalar(PreparedScalar<'a>),
    Node(NodeId),
}

enum EmitTask<'a> {
    Node(NodeId, NodeRole, ProvCtx),
    PreparedKey(Option<NodeId>, PreparedScalar<'a>, ProvCtx),
    TokenComments(NodeId),
    RegisterAnchors(NodeId),
    ExpandMerge(NodeId, NodeId, ProvCtx),
    PopMergeFrame,
    CloseContainer(NodeId, u64, NodeKind),
    PopAlias,
}

struct DirectEntry<'a>(
    NodeId,
    Option<ResolvedKey<'a>>,
    Option<PreparedKey<'a>>,
    bool,
    bool,
);
struct MergeEntry<'a>(
    NodeId,
    NodeId,
    NodeId,
    ResolvedKey<'a>,
    Option<PreparedKey<'a>>,
    bool,
);

enum MergeTask {
    Target(NodeId, usize),
    Map(NodeId, usize),
    PopAlias,
}

#[inline]
fn hash_resolved_key(rk: &ResolvedKey<'_>, seed: u64) -> u64 {
    match rk {
        ResolvedKey::Null => mix64(seed ^ 0x1111_2222_3333_4444),
        ResolvedKey::Bool(true) => mix64(seed ^ 0x5555_6666_7777_8888),
        ResolvedKey::Bool(false) => mix64(seed ^ 0x9999_aaaa_bbbb_cccc),
        ResolvedKey::Int(b) => hash_bytes(b.as_ref(), seed ^ 0x2222_3333_4444_5555),
        ResolvedKey::Float(b) => hash_bytes(b.as_ref(), seed ^ 0x3333_4444_5555_6666),
        ResolvedKey::String(b) => hash_bytes(b.as_ref(), seed ^ 0x4444_5555_6666_7777),
        ResolvedKey::Complex(b) => hash_bytes(b.as_slice(), seed ^ 0x5555_6666_7777_8888),
    }
}

fn dedup_entries<'a, T>(
    entries: &mut [T],
    policy: DuplicateKeyPolicy,
    seed: u64,
    slots: &mut Vec<u32>,
    key_of: impl Fn(&T) -> Option<&ResolvedKey<'a>>,
    keep_mut: impl Fn(&mut T) -> &mut bool,
) -> Result<(), EditError> {
    if policy == DuplicateKeyPolicy::All {
        return Ok(());
    }
    let resolve_dup = |prev_keep: &mut bool, cur_keep: &mut bool| -> Result<bool, EditError> {
        match policy {
            DuplicateKeyPolicy::Refuse => Err(EditError::SyntaxError),
            DuplicateKeyPolicy::First => {
                *cur_keep = false;
                Ok(false)
            }
            DuplicateKeyPolicy::Last => {
                *prev_keep = false;
                Ok(true)
            }
            DuplicateKeyPolicy::All => Ok(false),
        }
    };
    if entries.len() <= SMALL_MAP_DEDUP_THRESHOLD {
        for i in 0..entries.len() {
            for j in 0..i {
                if !*keep_mut(&mut entries[j]) {
                    continue;
                }
                let dup = key_of(&entries[i]).is_some_and(|rk| key_of(&entries[j]) == Some(rk));
                if dup {
                    let (h, t) = entries.split_at_mut(i);
                    if !resolve_dup(keep_mut(&mut h[j]), keep_mut(&mut t[0]))? {
                        break;
                    }
                }
            }
        }
        return Ok(());
    }
    let cap = (entries.len() * 2).next_power_of_two().max(32);
    slots.clear();
    slots.resize(cap, u32::MAX);
    let mask = cap - 1;
    for i in 0..entries.len() {
        let Some(rk_i) = key_of(&entries[i]) else {
            continue;
        };
        let mut idx = (hash_resolved_key(rk_i, seed) as usize) & mask;
        while slots[idx] != u32::MAX {
            let prev = slots[idx] as usize;
            if key_of(&entries[prev]) == Some(rk_i) {
                let (h, t) = entries.split_at_mut(i);
                if resolve_dup(keep_mut(&mut h[prev]), keep_mut(&mut t[0]))? {
                    slots[idx] = i as u32;
                }
                break;
            }
            idx = (idx + 1) & mask;
        }
        if slots[idx] == u32::MAX {
            slots[idx] = i as u32;
        }
    }
    Ok(())
}

struct KeySet<'a> {
    keys: Vec<ResolvedKey<'a>>,
    slots: Vec<u32>,
}

impl<'a> KeySet<'a> {
    const fn new() -> Self {
        Self {
            keys: Vec::new(),
            slots: Vec::new(),
        }
    }

    fn find_slot(
        keys: &[ResolvedKey<'_>],
        slots: &[u32],
        rk: &ResolvedKey<'_>,
        seed: u64,
    ) -> usize {
        let mask = slots.len() - 1;
        let mut idx = (hash_resolved_key(rk, seed) as usize) & mask;
        while slots[idx] != u32::MAX && &keys[slots[idx] as usize] != rk {
            idx = (idx + 1) & mask;
        }
        idx
    }

    fn contains(&self, rk: &ResolvedKey<'_>, seed: u64) -> bool {
        if self.slots.is_empty() {
            self.keys.iter().any(|k| k == rk)
        } else {
            self.slots[Self::find_slot(&self.keys, &self.slots, rk, seed)] != u32::MAX
        }
    }

    fn insert(&mut self, rk: ResolvedKey<'a>, seed: u64) -> bool {
        if self.contains(&rk, seed) {
            return false;
        }
        let pos = self.keys.len() as u32;
        self.keys.push(rk);
        if self.keys.len() > SMALL_MAP_DEDUP_THRESHOLD {
            if self.slots.len() < self.keys.len().saturating_mul(2) {
                let cap = self
                    .keys
                    .len()
                    .saturating_mul(2)
                    .next_power_of_two()
                    .max(32);
                self.slots.clear();
                self.slots.resize(cap, u32::MAX);
                for (i, k) in self.keys.iter().enumerate() {
                    let s = Self::find_slot(&self.keys, &self.slots, k, seed);
                    self.slots[s] = i as u32;
                }
            } else {
                let s = Self::find_slot(&self.keys, &self.slots, &self.keys[pos as usize], seed);
                self.slots[s] = pos;
            }
        }
        true
    }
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
    merge_frames: Vec<(KeySet<'a>, KeySet<'a>)>,
    scratch_direct: Vec<DirectEntry<'a>>,
    scratch_hash_slots: Vec<u32>,
    scratch_merge_out: Vec<MergeEntry<'a>>,
    scratch_merge_local: Vec<MergeEntry<'a>>,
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
    fn charge_expansion_bytes(&mut self, bytes: usize) -> Result<(), EditError> {
        self.expanded_bytes = self.expanded_bytes.saturating_add(bytes);
        if self.expanded_bytes > self.limits.max_alias_bytes {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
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

    fn make_prov(&self, nid: NodeId, ctx: ProvCtx) -> Result<TapeProvenance, EditError> {
        Ok(match ctx {
            ProvCtx::Direct => TapeProvenance::Direct(ChildId::node(nid)?),
            ProvCtx::Alias(alias_site, anchor_node) => TapeProvenance::YamlAlias {
                alias_site,
                anchor_node,
            },
            ProvCtx::Inherited(target_map, source_node) => TapeProvenance::YamlInherited {
                target_map,
                source_node,
            },
        })
    }

    #[inline]
    fn check_act(
        &mut self,
        (regs, act): (<TapeSink<'a> as DemandSink>::Regs, SinkAction),
    ) -> Result<(), EditError> {
        self.regs = regs;
        (act == SinkAction::Continue)
            .then_some(())
            .ok_or(EditError::Limit(CstLimitError::NodeLimitExceeded))
    }

    #[inline]
    fn record_token_comments(&mut self, tid: TokenId, tape_idx: u32) {
        record_token_comments_to_facts(self.tree, &mut self.facts, tid, tape_idx);
    }

    fn record_child_token_comments(&mut self, nid: NodeId, tape_idx: u32) {
        for &c in self.tree.children_of(nid) {
            if let Some(tid) = c.as_token() {
                record_token_comments_to_facts(self.tree, &mut self.facts, tid, tape_idx);
            }
        }
    }

    fn record_doc_outer_comments(&mut self, doc_nid: NodeId, is_last_doc: bool) {
        self.record_child_token_comments(doc_nid, 0);
        if is_last_doc
            && let Some(eof) = self.tree.last_child_token(self.tree.root())
            && self.tree.is_tok_kind(eof, TokenKind::EOF)
        {
            self.record_token_comments(eof, 0);
        }
    }

    fn register_subtree_anchors(&mut self, root: NodeId) {
        let mut stack = vec![root];
        while let Some(nid) = stack.pop() {
            if let Some(at) = node_anchor_token(self.tree, nid) {
                let raw = self.tree.token_bytes(at);
                self.anchors
                    .insert(raw.strip_prefix(b"&").unwrap_or(raw), nid);
            }
            stack.extend(
                self.tree
                    .children_of(nid)
                    .iter()
                    .rev()
                    .filter_map(|c| c.as_node()),
            );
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
        self.facts.push(
            tape_idx,
            FactKind::Style(if node.has_flag(node_flags::FLOW) {
                FactStyle::Flow
            } else {
                FactStyle::Block
            }),
        );
        for &c in self.tree.children_of(nid) {
            if let Some(tid) = c
                .as_token()
                .filter(|&t| self.tree.is_tok_kind(t, TokenKind::PUNCT))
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
        (self.expanded_tag_bytes <= self.limits.max_expanded_tag_bytes)
            .then_some(())
            .ok_or(EditError::Limit(CstLimitError::NodeLimitExceeded))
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
        let (handle, suffix, named) = match rest.find('!') {
            Some(b2) => (&raw[..=b2 + 1], &rest[b2 + 1..], true),
            None => ("!", rest, false),
        };
        if let Some(pfx_len) = self.tag_handles.get(handle).map(String::len) {
            let total = pfx_len.saturating_add(suffix.len());
            self.charge_tag_bytes(total)?;
            let mut full = String::with_capacity(total);
            full.push_str(self.tag_handles[handle].as_str());
            full.push_str(suffix);
            return Ok(Some(Cow::Owned(full)));
        }
        if named && handle != "!!" {
            return Err(EditError::SyntaxError);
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
        Ok((
            tid,
            name,
            *self.anchors.get(name).ok_or(EditError::SyntaxError)?,
        ))
    }

    fn push_alias_target(&mut self, target: NodeId) -> Result<(), EditError> {
        if self.expanding.len() >= self.limits.max_alias_depth {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        if self.expanding.contains(&target) {
            return Err(EditError::SyntaxError);
        }
        self.expanding.push(target);
        Ok(())
    }

    fn run_projection(&mut self, root_val: NodeId) -> Result<(), EditError> {
        let mut stack: Vec<EmitTask<'a>> = Vec::with_capacity(64);
        stack.push(EmitTask::Node(root_val, NodeRole::Value, ProvCtx::Direct));
        while let Some(task) = stack.pop() {
            match task {
                EmitTask::PopAlias => {
                    self.expanding.pop();
                }
                EmitTask::PopMergeFrame => {
                    self.merge_frames.pop();
                }
                EmitTask::RegisterAnchors(nid) => self.register_subtree_anchors(nid),
                EmitTask::TokenComments(nid) => {
                    let idx = self.next_idx();
                    self.record_child_token_comments(nid, idx);
                }
                EmitTask::CloseContainer(nid, lo, kind) => {
                    let close_off = self
                        .tree
                        .last_token(nid)
                        .and_then(|t| self.tree.token(t))
                        .map_or(lo, |t| t.span.end() as u64);
                    let close = self.sink.on_close(self.regs, close_off, kind);
                    self.check_act(close)?;
                    self.depth -= 1;
                }
                EmitTask::ExpandMerge(target_map, merge_entry_nid, ctx) => {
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
                    let (mark, seed) = (stack.len(), self.hash_seed);
                    let (direct_keys, merged_seen) = self
                        .merge_frames
                        .last_mut()
                        .ok_or(EditError::InvalidTarget)?;
                    for MergeEntry(mk, mv, src_en, rk, prepared, _) in merge_out.drain(..) {
                        if direct_keys.contains(&rk, seed) || !merged_seen.insert(rk, seed) {
                            continue;
                        }
                        let inh = match ctx {
                            ProvCtx::Direct => ProvCtx::Inherited(target_map, src_en),
                            other => other,
                        };
                        match prepared {
                            Some(PreparedKey::Scalar(key)) => {
                                stack.push(EmitTask::PreparedKey(None, key, inh))
                            }
                            _ => stack.push(EmitTask::Node(mk, NodeRole::Key, inh)),
                        }
                        stack.push(EmitTask::Node(mv, NodeRole::Value, inh));
                    }
                    stack[mark..].reverse();
                    self.scratch_merge_out = merge_out;
                }
                EmitTask::PreparedKey(entry_nid, key, ctx) => {
                    if let Some(enid) = entry_nid {
                        let eidx = self.next_idx();
                        self.record_child_token_comments(enid, eidx);
                    }
                    if !matches!(ctx, ProvCtx::Direct) {
                        self.charge_expansion_node(0)?;
                    }
                    self.emit_prepared_scalar(key, NodeRole::Key, ctx)?;
                }
                EmitTask::Node(nid, role, ctx) => {
                    if !matches!(ctx, ProvCtx::Direct) {
                        self.charge_expansion_node(0)?;
                    }
                    match self.tree.kind_of(nid).ok_or(EditError::InvalidTarget)? {
                        SyntaxKind::SCALAR => {
                            let sc = self.prepare_scalar(nid)?;
                            self.emit_prepared_scalar(sc, role, ctx)?;
                        }
                        SyntaxKind::YAML_ALIAS => {
                            let (tid, name, target) = self.lookup_anchor(nid)?;
                            let name_len = name.len();
                            self.push_alias_target(target)?;
                            let tape_idx = self.next_idx();
                            if let Some(span) = self.token_subspan(tid, 1, name_len) {
                                self.facts.push(tape_idx, FactKind::YamlAlias(span));
                            }
                            self.record_token_comments(tid, tape_idx);
                            stack.push(EmitTask::PopAlias);
                            stack.push(EmitTask::Node(target, role, ProvCtx::Alias(nid, target)));
                        }
                        SyntaxKind::SEQUENCE | SyntaxKind::MAPPING if role == NodeRole::Key => {
                            self.enter_depth()?;
                            let res = self.emit_complex_key(nid, ctx);
                            self.depth -= 1;
                            res?;
                        }
                        SyntaxKind::SEQUENCE => {
                            self.enter_depth()?;
                            let tape_idx = self.next_idx();
                            let lo = self.record_container_header(nid, tape_idx, ctx)?;
                            self.prov.push(self.make_prov(nid, ctx)?);
                            let open =
                                self.sink
                                    .on_open(self.regs, lo, NodeKind::Array, NodeRole::Value);
                            self.check_act(open)?;
                            stack.push(EmitTask::CloseContainer(nid, lo, NodeKind::Array));
                            for &c in self.tree.children_of(nid).iter().rev() {
                                if let Some(item) = c
                                    .as_node()
                                    .filter(|&n| self.tree.is_kind(n, SyntaxKind::ITEM))
                                {
                                    if let Some(vn) = entry_value_node(self.tree, item) {
                                        stack.push(EmitTask::Node(vn, NodeRole::Value, ctx));
                                    }
                                    stack.push(EmitTask::TokenComments(item));
                                }
                            }
                        }
                        SyntaxKind::MAPPING => {
                            self.enter_depth()?;
                            self.push_mapping_tasks(nid, ctx, &mut stack)?;
                        }
                        _ => return Err(EditError::InvalidTarget),
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_complex_key(&mut self, nid: NodeId, ctx: ProvCtx) -> Result<(), EditError> {
        self.resolve_tag_str(nid)?;
        if !matches!(ctx, ProvCtx::Direct) {
            self.charge_expansion_bytes(
                self.tree
                    .clean_subtree_origin_range(nid)
                    .map_or(NODE_COST_BYTES, |r| r.len()),
            )?;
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
        let act = self
            .sink
            .on_scalar_bytes(self.regs, &repr, NodeKind::String, NodeRole::Key, fl);
        self.check_act(act)
    }

    fn emit_prepared_scalar(
        &mut self,
        sc: PreparedScalar<'a>,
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
        if let Some(st) = match sc.style {
            YamlScalarStyle::Single => Some(FactStyle::Single),
            YamlScalarStyle::Double => Some(FactStyle::Double),
            YamlScalarStyle::Literal => Some(FactStyle::Literal),
            YamlScalarStyle::Folded => Some(FactStyle::Folded),
            YamlScalarStyle::Plain => None,
        } {
            self.facts.push(tape_idx, FactKind::Style(st));
        }
        self.prov.push(self.make_prov(sc.nid, ctx)?);
        let (off, synth) = (u64::from(sc.tok.span.offset()), sc.tok.span.is_synth());
        let res = match sc.val {
            YamlScalarValue::Null => {
                if synth {
                    self.sink
                        .on_scalar_bytes(self.regs, b"null", NodeKind::Null, role, 0)
                } else {
                    self.sink
                        .on_scalar(self.regs, off, 0, NodeKind::Null, role, 0)
                }
            }
            YamlScalarValue::Bool(b) => {
                let (k, lit): (_, &[u8]) = if b {
                    (NodeKind::True, b"true")
                } else {
                    (NodeKind::False, b"false")
                };
                self.emit_atom(!synth, off, if synth { lit } else { sc.raw }, k, role, 0)
            }
            YamlScalarValue::Int(dec, nst) => {
                if nst == YamlNumStyle::Hex {
                    self.facts.push(tape_idx, FactKind::Style(FactStyle::Hex));
                } else if nst == YamlNumStyle::Octal {
                    self.facts.push(tape_idx, FactKind::Style(FactStyle::Octal));
                }
                let dec_b = dec.as_ref();
                let fl = if dec_b.strip_prefix(b"-").unwrap_or(dec_b).len() <= 18 {
                    tape_flags::INT_FAST
                } else {
                    0
                };
                self.emit_atom(
                    !synth && dec_b == sc.raw,
                    off,
                    dec_b,
                    NodeKind::Number,
                    role,
                    fl,
                )
            }
            YamlScalarValue::Float(dec) => {
                let dec_b = dec.as_ref();
                self.emit_atom(
                    !synth && dec_b == sc.raw,
                    off,
                    dec_b,
                    NodeKind::Number,
                    role,
                    tape_flags::HAS_FRAC_OR_EXP,
                )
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
                self.emit_atom(
                    !synth && sc.style == YamlScalarStyle::Plain && slice == sc.raw,
                    off,
                    slice,
                    NodeKind::String,
                    role,
                    fl,
                )
            }
        };
        self.check_act(res)
    }

    #[inline]
    fn emit_atom(
        &mut self,
        zero_copy: bool,
        off: u64,
        bytes: &[u8],
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> (<TapeSink<'a> as DemandSink>::Regs, SinkAction) {
        if zero_copy {
            self.sink
                .on_scalar(self.regs, off, bytes.len() as u32, kind, role, flags)
        } else {
            self.sink
                .on_scalar_bytes(self.regs, bytes, kind, role, flags)
        }
    }

    fn prepare_scalar(&mut self, nid: NodeId) -> Result<PreparedScalar<'a>, EditError> {
        let (_, tid) = scalar_payload_token(self.tree, nid).ok_or(EditError::InvalidTarget)?;
        let tok = *self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let raw = self.tree.token_bytes(tid);
        let style = detect_token_style(&tok, Some(raw)).unwrap_or(YamlScalarStyle::Plain);
        let parent_indent = if matches!(style, YamlScalarStyle::Literal | YamlScalarStyle::Folded) {
            scalar_parent_indent(self.tree, nid)
        } else {
            0
        };
        let (decoded, header_comment) = decode_scalar_token_cow(raw, style, parent_indent)?;
        let tag = self.resolve_tag_str(nid)?;
        let val = resolve_yaml_scalar(decoded, style, tag.as_deref())?;
        Ok(PreparedScalar {
            nid,
            tid,
            tok,
            raw,
            style,
            header_comment,
            val,
        })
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
        let mut slots = core::mem::take(&mut self.scratch_hash_slots);
        direct.clear();

        let res: Result<(), EditError> = (|| {
            let mut has_any_merge = false;
            for &c in self.tree.children_of(nid) {
                let Some(en) = c.as_node() else { continue };
                match self.tree.kind_of(en) {
                    Some(SyntaxKind::YAML_MERGE_KEY) => {
                        has_any_merge = true;
                        direct.push(DirectEntry(en, None, None, true, true));
                    }
                    Some(SyntaxKind::ENTRY) => {
                        let kn = entry_key_node(self.tree, en).ok_or(EditError::InvalidTarget)?;
                        let (rk, prepared) = self.resolve_key_prepared(kn)?;
                        direct.push(DirectEntry(en, Some(rk), Some(prepared), false, true));
                    }
                    _ => {}
                }
            }
            let seed = self.hash_seed;
            dedup_entries(
                &mut direct,
                self.dup_policy,
                seed,
                &mut slots,
                |e| (!e.3).then_some(e.1.as_ref()).flatten(),
                |e| &mut e.4,
            )?;

            self.prov.push(self.make_prov(nid, ctx)?);
            let open = self
                .sink
                .on_open(self.regs, lo, NodeKind::Object, NodeRole::Value);
            self.check_act(open)?;
            stack.push(EmitTask::CloseContainer(nid, lo, NodeKind::Object));
            if has_any_merge {
                let mut direct_keys = KeySet::new();
                for entry in direct.iter_mut() {
                    if !entry.3
                        && entry.4
                        && let Some(rk) = entry.1.take()
                    {
                        direct_keys.insert(rk, seed);
                    }
                }
                self.merge_frames.push((direct_keys, KeySet::new()));
                stack.push(EmitTask::PopMergeFrame);
            }
            let mark = stack.len();
            for entry in &mut direct {
                if !entry.4 {
                    if matches!(ctx, ProvCtx::Direct) {
                        stack.push(EmitTask::RegisterAnchors(entry.0));
                    }
                    continue;
                }
                if entry.3 {
                    stack.push(EmitTask::ExpandMerge(nid, entry.0, ctx));
                } else {
                    let entry_nid = entry.0;
                    let vn =
                        entry_value_node(self.tree, entry_nid).ok_or(EditError::InvalidTarget)?;
                    match entry.2.take().ok_or(EditError::InvalidTarget)? {
                        PreparedKey::Scalar(key) => {
                            stack.push(EmitTask::PreparedKey(Some(entry_nid), key, ctx))
                        }
                        PreparedKey::Node(kn) => {
                            stack.push(EmitTask::TokenComments(entry_nid));
                            stack.push(EmitTask::Node(kn, NodeRole::Key, ctx));
                        }
                    }
                    stack.push(EmitTask::Node(vn, NodeRole::Value, ctx));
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

    fn collect_merge_entries(
        &mut self,
        root_target: NodeId,
        out: &mut Vec<MergeEntry<'a>>,
    ) -> Result<(), EditError> {
        let mut stack = core::mem::take(&mut self.scratch_merge_stack);
        let mut local = core::mem::take(&mut self.scratch_merge_local);
        let mut slots = core::mem::take(&mut self.scratch_hash_slots);
        stack.clear();
        stack.push(MergeTask::Target(root_target, 0));
        let max_merge_depth = self.limits.max_alias_depth.max(1);
        let res: Result<(), EditError> = (|| {
            while let Some(task) = stack.pop() {
                match task {
                    MergeTask::PopAlias => {
                        self.expanding.pop();
                    }
                    MergeTask::Target(target, mdepth) => {
                        if mdepth >= max_merge_depth {
                            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                        }
                        self.charge_expansion_node(0)?;
                        match self.tree.kind_of(target).ok_or(EditError::InvalidTarget)? {
                            SyntaxKind::YAML_ALIAS => {
                                let (_, _, anchor) = self.lookup_anchor(target)?;
                                self.push_alias_target(anchor)?;
                                stack.push(MergeTask::PopAlias);
                                stack.push(MergeTask::Map(anchor, mdepth + 1));
                            }
                            SyntaxKind::MAPPING => stack.push(MergeTask::Map(target, mdepth + 1)),
                            SyntaxKind::SEQUENCE => {
                                let mark = stack.len();
                                for &c in self.tree.children_of(target) {
                                    let Some(item) = c
                                        .as_node()
                                        .filter(|&n| self.tree.is_kind(n, SyntaxKind::ITEM))
                                    else {
                                        continue;
                                    };
                                    let elem = entry_value_node(self.tree, item)
                                        .ok_or(EditError::InvalidTarget)?;
                                    if !matches!(
                                        self.tree.kind_of(elem).ok_or(EditError::InvalidTarget)?,
                                        SyntaxKind::YAML_ALIAS | SyntaxKind::MAPPING
                                    ) {
                                        return Err(EditError::SyntaxError);
                                    }
                                    stack.push(MergeTask::Target(elem, mdepth + 1));
                                }
                                stack[mark..].reverse();
                            }
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    MergeTask::Map(map_nid, mdepth) => {
                        if !self.tree.is_kind(map_nid, SyntaxKind::MAPPING) {
                            return Err(EditError::SyntaxError);
                        }
                        local.clear();
                        let nested_mark = stack.len();
                        for &c in self.tree.children_of(map_nid) {
                            let Some(en) = c.as_node() else { continue };
                            match self.tree.kind_of(en) {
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
                                    local.push(MergeEntry(mk, mv, en, rk, Some(prepared), true));
                                }
                                Some(SyntaxKind::YAML_MERGE_KEY) => {
                                    self.charge_expansion_node(0)?;
                                    if let Some(mv) = entry_value_node(self.tree, en) {
                                        stack.push(MergeTask::Target(mv, mdepth));
                                    }
                                }
                                _ => {}
                            }
                        }
                        stack[nested_mark..].reverse();
                        dedup_entries(
                            &mut local,
                            self.dup_policy,
                            self.hash_seed,
                            &mut slots,
                            |e| Some(&e.3),
                            |e| &mut e.5,
                        )?;
                        out.extend(local.drain(..).filter(|e| e.5));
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
        self.scratch_hash_slots = slots;
        res
    }

    fn resolve_key_prepared(
        &mut self,
        key_nid: NodeId,
    ) -> Result<(ResolvedKey<'a>, PreparedKey<'a>), EditError> {
        if self.tree.is_kind(key_nid, SyntaxKind::SCALAR) {
            let sc = self.prepare_scalar(key_nid)?;
            return Ok((ResolvedKey::from_scalar(&sc.val), PreparedKey::Scalar(sc)));
        }
        let (mut cur, saved_exp_len) = (key_nid, self.expanding.len());
        let res = (|| -> Result<ResolvedKey<'a>, EditError> {
            loop {
                match self.tree.kind_of(cur).ok_or(EditError::InvalidTarget)? {
                    SyntaxKind::SCALAR => {
                        return Ok(ResolvedKey::from_scalar(&self.prepare_scalar(cur)?.val));
                    }
                    SyntaxKind::YAML_ALIAS => {
                        let (_, _, target) = self.lookup_anchor(cur)?;
                        self.push_alias_target(target)?;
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
    let parent = tree.parent_of(scalar_nid);
    if tree.is_kind(parent, SyntaxKind::YAML_DOCUMENT) {
        0
    } else {
        node_base_indent_col(tree, parent)
    }
}

pub(crate) type DecodedCow<'a> = (Cow<'a, [u8]>, Option<(usize, usize)>);

pub(crate) fn decode_scalar_token_cow(
    raw: &[u8],
    style: YamlScalarStyle,
    parent_indent: usize,
) -> Result<DecodedCow<'_>, EditError> {
    match style {
        YamlScalarStyle::Plain => Ok((decode_plain_scalar_cow(raw), None)),
        YamlScalarStyle::Single => Ok((decode_single_quoted_cow(raw)?, None)),
        YamlScalarStyle::Double => Ok((decode_double_quoted_cow(raw)?, None)),
        YamlScalarStyle::Literal | YamlScalarStyle::Folded => {
            let d = decode_block_scalar(raw, parent_indent)?;
            Ok((Cow::Owned(d.bytes), d.header_comment))
        }
    }
}

pub(crate) fn decode_scalar_token(
    raw: &[u8],
    style: YamlScalarStyle,
    parent_indent: usize,
) -> Result<DecodedBlockScalar, EditError> {
    let (bytes, header_comment) = decode_scalar_token_cow(raw, style, parent_indent)?;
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
        if let Some(nid) = c
            .as_node()
            .filter(|&n| tree.is_kind(n, SyntaxKind::YAML_DIRECTIVE))
            && let Some(tid) = tree.first_token(nid)
            && let Ok(text) = core::str::from_utf8(tree.token_bytes(tid))
            && let Some((handle, pfx)) = parse_tag_directive(text, limits.max_tag_prefix_bytes)?
        {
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
