//! YAML 1.2 `TreeTape`, `TreeFacts`, and `TapeProvenance` projector with explicit heap state
//! stacks, zero-copy `Cow` scalar decoding, small-mapping linear dedup, alias/merge-key
//! resolution, cycle detection, and byte-weighted expansion budgets.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::{string::String, vec, vec::Vec};

use super::parse::{MAX_TAG_HANDLES_PER_DOC, MAX_TAG_PREFIX_BYTES, parse_tag_directive};
use super::scalar::{
    ResolvedKey as RK, YamlNumStyle, YamlScalarStyle as YSS, YamlScalarValue as YSV,
    decode_block_scalar, decode_double_quoted_cow, decode_plain_scalar_cow,
    decode_single_quoted_cow, resolve_yaml_scalar,
};
use super::{
    anchor_bytes, document_nodes, document_value_node, entry_key_node, entry_value_node,
    node_anchor_token, node_base_indent_col, node_tag_token, scalar_payload_token, token_style,
};
use crate::model::columnar::hash::{hash_bytes, mix64};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::record_token_comments_to_facts;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::tree::{ChildId, CstToken, CstTree, NodeId, TokenId, node_flags as NF};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind as FK, FactSpan, FactStyle as FS, TreeFacts};
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape,
    node_flags as tape_flags,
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
    /// Reject mappings containing duplicate resolved keys with [`EE::SyntaxError`].
    Refuse,
}

/// Projects the first document of a YAML [`CstTree`] using [`DuplicateKeyPolicy::Last`].
pub fn project_yaml_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    project_yaml_document_tape(tree, 0, DuplicateKeyPolicy::Last)
}

/// Projects the first document of a YAML [`CstTree`] using an explicit [`DuplicateKeyPolicy`].
pub fn project_yaml_tape_with_policy(
    tree: &CstTree,
    dup_policy: DuplicateKeyPolicy,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    project_yaml_document_tape(tree, 0, dup_policy)
}

/// Projects document `doc_index` of a YAML stream [`CstTree`].
pub fn project_yaml_document_tape(
    tree: &CstTree,
    doc_index: usize,
    dup_policy: DuplicateKeyPolicy,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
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
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EE> {
    let docs = document_nodes(tree);
    let doc_nid = *docs.get(doc_index).ok_or(EE::NotFound)?;
    let root_val = document_value_node(tree, doc_nid).ok_or(EE::InvalidTarget)?;
    let mut tag_handles = BTreeMap::new();
    for &c in tree.children_of(doc_nid) {
        if let Some(tid) = c
            .as_node()
            .filter(|&n| tree.is_kind(n, SK::YAML_DIRECTIVE))
            .and_then(|n| tree.first_token(n))
            && let Ok(text) = core::str::from_utf8(tree.token_bytes(tid))
            && let Some((handle, pfx)) = parse_tag_directive(text, limits.max_tag_prefix_bytes)?
        {
            if tag_handles.len() >= limits.max_tag_handles {
                return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
            }
            if tag_handles
                .insert(String::from(handle), String::from(pfx))
                .is_some()
            {
                return Err(EE::SyntaxError);
            }
        }
    }
    let mut sink = TapeSink::new(tree.source().as_bytes());
    let regs = sink.init_regs();
    let mut proj = YamlProjector {
        tree,
        root_val,
        sink,
        regs,
        facts: TreeFacts::with_seed(tree.index_seed()),
        prov: Vec::with_capacity(tree.nodes().len()),
        anchors: BTreeMap::new(),
        anchor_timeline: None,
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
    proj.record_child_token_comments(doc_nid, 0);
    if doc_index + 1 == docs.len()
        && let Some(eof) = tree
            .last_child_token(tree.root())
            .filter(|&t| tree.is_tok_kind(t, TK::EOF))
    {
        proj.record_token_comments(eof, 0);
    }
    proj.run_projection(root_val)?;
    proj.sink.finish_regs(proj.regs);
    let root_close = tree
        .last_token(root_val)
        .and_then(|t| tree.token(t))
        .map_or(tree.source().len() as u64, |t| t.span.end() as u64);
    let tape = proj
        .sink
        .finish(root_close)
        .map_err(|_| EE::Limit(CstLimitError::NodeLimitExceeded))?;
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
    style: YSS,
    header_comment: Option<(usize, usize)>,
    val: YSV<'a>,
}

enum PreparedKey<'a> {
    Scalar(PreparedScalar<'a>),
    Node(NodeId),
}

enum EmitTask<'a> {
    Node(NodeId, NR, ProvCtx),
    PreparedKey(Option<NodeId>, PreparedScalar<'a>, ProvCtx),
    TokenComments(NodeId),
    RegisterAnchors(NodeId),
    ExpandMerge(NodeId, NodeId, ProvCtx),
    PopMergeFrame,
    CloseContainer(NodeId, u64, NK),
    PopAlias,
}

struct MapEntry<'a>(NodeId, Option<RK<'a>>, Option<PreparedKey<'a>>, bool);

enum MergeTask {
    Target(NodeId, usize),
    PopAlias,
}

#[inline]
fn charge_budget(acc: &mut usize, add: usize, limit: usize) -> Result<(), EE> {
    let next = acc.saturating_add(add);
    (next <= limit)
        .then(|| *acc = next)
        .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))
}

fn push_prepared_entry<'a>(
    stack: &mut Vec<EmitTask<'a>>,
    entry_nid: Option<NodeId>,
    prepared: PreparedKey<'a>,
    vn: NodeId,
    ctx: ProvCtx,
) {
    match prepared {
        PreparedKey::Scalar(key) => stack.push(EmitTask::PreparedKey(entry_nid, key, ctx)),
        PreparedKey::Node(kn) => {
            if let Some(en) = entry_nid {
                stack.push(EmitTask::TokenComments(en));
            }
            stack.push(EmitTask::Node(kn, NR::Key, ctx));
        }
    }
    stack.push(EmitTask::Node(vn, NR::Value, ctx));
}

#[inline]
fn hash_resolved_key(rk: &RK<'_>, seed: u64) -> u64 {
    match rk {
        RK::Null => mix64(seed ^ 0x1111_2222_3333_4444),
        RK::Bool(b) => mix64(
            seed ^ if *b {
                0x5555_6666_7777_8888
            } else {
                0x9999_aaaa_bbbb_cccc
            },
        ),
        RK::Int(b) => hash_bytes(b.as_ref(), seed ^ 0x2222_3333_4444_5555),
        RK::Float(b) => hash_bytes(b.as_ref(), seed ^ 0x3333_4444_5555_6666),
        RK::String(b) => hash_bytes(b.as_ref(), seed ^ 0x4444_5555_6666_7777),
        RK::Complex(b) => hash_bytes(b.as_slice(), seed ^ 0x5555_6666_7777_8888),
    }
}

fn probe_slot(slots: &[u32], rk: &RK<'_>, seed: u64, mut eq: impl FnMut(usize) -> bool) -> usize {
    let mask = slots.len() - 1;
    let mut idx = (hash_resolved_key(rk, seed) as usize) & mask;
    while slots[idx] != u32::MAX && !eq(slots[idx] as usize) {
        idx = (idx + 1) & mask;
    }
    idx
}

fn reset_hash_slots(slots: &mut Vec<u32>, len: usize) {
    slots.clear();
    if len > SMALL_MAP_DEDUP_THRESHOLD {
        slots.resize(len.saturating_mul(2).next_power_of_two().max(32), u32::MAX);
    }
}

fn dedup_entries(
    entries: &mut [MapEntry<'_>],
    policy: DuplicateKeyPolicy,
    seed: u64,
    slots: &mut Vec<u32>,
) -> Result<(), EE> {
    if policy == DuplicateKeyPolicy::All {
        return Ok(());
    }
    reset_hash_slots(slots, entries.len());
    let use_hash = !slots.is_empty();
    for i in 0..entries.len() {
        let Some(rk_i) = entries[i].1.as_ref() else {
            continue;
        };
        let (slot_idx, prev_opt) = if use_hash {
            let idx = probe_slot(slots, rk_i, seed, |j| entries[j].1.as_ref() == Some(rk_i));
            (idx, (slots[idx] != u32::MAX).then_some(slots[idx] as usize))
        } else {
            (
                0,
                (0..i).find(|&j| entries[j].3 && entries[j].1.as_ref() == Some(rk_i)),
            )
        };
        match prev_opt {
            Some(prev) => match policy {
                DuplicateKeyPolicy::Refuse => return Err(EE::SyntaxError),
                DuplicateKeyPolicy::First => entries[i].3 = false,
                DuplicateKeyPolicy::Last => {
                    entries[prev].3 = false;
                    if use_hash {
                        slots[slot_idx] = i as u32;
                    }
                }
                DuplicateKeyPolicy::All => {}
            },
            None if use_hash => slots[slot_idx] = i as u32,
            None => {}
        }
    }
    Ok(())
}

struct KeySet<'a> {
    keys: Vec<RK<'a>>,
    slots: Vec<u32>,
}

impl<'a> KeySet<'a> {
    const fn new() -> Self {
        Self {
            keys: Vec::new(),
            slots: Vec::new(),
        }
    }

    fn contains(&self, rk: &RK<'_>, seed: u64) -> bool {
        if self.slots.is_empty() {
            self.keys.iter().any(|k| k == rk)
        } else {
            self.slots[probe_slot(&self.slots, rk, seed, |j| &self.keys[j] == rk)] != u32::MAX
        }
    }

    fn insert(&mut self, rk: RK<'a>, seed: u64) -> bool {
        if self.contains(&rk, seed) {
            return false;
        }
        let pos = self.keys.len() as u32;
        self.keys.push(rk);
        if self.keys.len() > SMALL_MAP_DEDUP_THRESHOLD {
            if self.slots.len() < self.keys.len().saturating_mul(2) {
                reset_hash_slots(&mut self.slots, self.keys.len());
                for (i, k) in self.keys.iter().enumerate() {
                    let s = probe_slot(&self.slots, k, seed, |j| &self.keys[j] == k);
                    self.slots[s] = i as u32;
                }
            } else {
                let k = &self.keys[pos as usize];
                let s = probe_slot(&self.slots, k, seed, |j| &self.keys[j] == k);
                self.slots[s] = pos;
            }
        }
        true
    }
}

struct AnchorTimeline<'a> {
    preorder: Vec<u32>,
    by_name: BTreeMap<&'a [u8], Vec<(u32, NodeId)>>,
}

impl<'a> AnchorTimeline<'a> {
    fn build(tree: &'a CstTree, root: NodeId) -> Self {
        let mut preorder = vec![u32::MAX; tree.nodes().len()];
        let mut by_name: BTreeMap<&'a [u8], Vec<(u32, NodeId)>> = BTreeMap::new();
        let mut seq = 0u32;
        super::anchors::walk_preorder(tree, vec![root], |nid| {
            let p = seq;
            seq = seq.saturating_add(1);
            if let Some(slot) = preorder.get_mut(nid.0 as usize) {
                *slot = p;
            }
            if let Some(name) = anchor_bytes(tree, nid) {
                by_name.entry(name).or_default().push((p, nid));
            }
            true
        });
        Self { preorder, by_name }
    }

    #[inline]
    fn latest_before(&self, name: &[u8], before_pos: u32) -> Option<NodeId> {
        let list = self.by_name.get(name)?;
        let idx = list.partition_point(|&(p, _)| p < before_pos);
        idx.checked_sub(1).map(|i| list[i].1)
    }
}

struct YamlProjector<'a> {
    tree: &'a CstTree,
    root_val: NodeId,
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    anchors: BTreeMap<&'a [u8], NodeId>,
    anchor_timeline: Option<AnchorTimeline<'a>>,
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
    scratch_direct: Vec<MapEntry<'a>>,
    scratch_hash_slots: Vec<u32>,
    scratch_merge_out: Vec<MapEntry<'a>>,
    scratch_merge_local: Vec<MapEntry<'a>>,
    scratch_merge_stack: Vec<MergeTask>,
}

impl<'a> YamlProjector<'a> {
    #[inline]
    fn next_idx(&self) -> u32 {
        self.prov.len() as u32
    }
    #[inline]
    fn enter_depth(&mut self) -> Result<(), EE> {
        charge_budget(&mut self.depth, 1, self.limits.max_depth)
    }
    #[inline]
    fn charge_expansion_bytes(&mut self, bytes: usize) -> Result<(), EE> {
        charge_budget(&mut self.expanded_bytes, bytes, self.limits.max_alias_bytes)
    }
    #[inline]
    fn charge_expansion_node(&mut self, extra_bytes: usize) -> Result<(), EE> {
        charge_budget(&mut self.expanded_nodes, 1, self.limits.max_alias_nodes)?;
        self.charge_expansion_bytes(NODE_COST_BYTES.saturating_add(extra_bytes))
    }

    fn make_prov(&self, nid: NodeId, ctx: ProvCtx) -> Result<TapeProvenance, EE> {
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
    ) -> Result<(), EE> {
        self.regs = regs;
        (act == SinkAction::Continue)
            .then_some(())
            .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))
    }

    #[inline]
    fn emit_open(&mut self, nid: NodeId, lo: u64, kind: NK, ctx: ProvCtx) -> Result<(), EE> {
        self.prov.push(self.make_prov(nid, ctx)?);
        let open = self.sink.on_open(self.regs, lo, kind, NR::Value);
        self.check_act(open)
    }

    #[inline]
    fn record_token_comments(&mut self, tid: TokenId, tape_idx: u32) {
        record_token_comments_to_facts(self.tree, &mut self.facts, tid, tape_idx);
    }

    fn record_child_token_comments(&mut self, nid: NodeId, tape_idx: u32) {
        for &c in self.tree.children_of(nid) {
            if let Some(tid) = c.as_token() {
                self.record_token_comments(tid, tape_idx);
            }
        }
    }

    fn register_subtree_anchors(&mut self, root: NodeId) {
        super::anchors::walk_preorder(self.tree, vec![root], |nid| {
            if let Some(name) = anchor_bytes(self.tree, nid) {
                self.anchors.insert(name, nid);
            }
            true
        });
    }

    fn push_tok_fact(
        &mut self,
        tid: TokenId,
        rel: usize,
        len: usize,
        tape_idx: u32,
        fk: fn(FactSpan) -> FK,
    ) {
        if let Some(span) = self.token_subspan(tid, rel, len) {
            self.facts.push(tape_idx, fk(span));
        }
        self.record_token_comments(tid, tape_idx);
    }

    fn record_decorations(&mut self, nid: NodeId, tape_idx: u32, register: bool) {
        if register && let Some(at) = node_anchor_token(self.tree, nid) {
            let raw = self.tree.token_bytes(at);
            let name = raw.strip_prefix(b"&").unwrap_or(raw);
            self.anchors.insert(name, nid);
            self.push_tok_fact(
                at,
                raw.len() - name.len(),
                name.len(),
                tape_idx,
                FK::YamlAnchor,
            );
        }
        if let Some(tt) = node_tag_token(self.tree, nid) {
            self.push_tok_fact(
                tt,
                0,
                self.tree.token_bytes(tt).len(),
                tape_idx,
                FK::YamlTag,
            );
        }
    }

    fn record_container_header(
        &mut self,
        nid: NodeId,
        tape_idx: u32,
        ctx: ProvCtx,
    ) -> Result<u64, EE> {
        let flow = self
            .tree
            .node(nid)
            .ok_or(EE::InvalidTarget)?
            .has_flag(NF::FLOW);
        self.resolve_tag_str(nid)?;
        self.record_decorations(nid, tape_idx, matches!(ctx, ProvCtx::Direct));
        self.facts
            .push(tape_idx, FK::Style(if flow { FS::Flow } else { FS::Block }));
        for &c in self.tree.children_of(nid) {
            if let Some(tid) = c
                .as_token()
                .filter(|&t| self.tree.is_tok_kind(t, TK::PUNCT))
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

    fn resolve_tag_str(&mut self, nid: NodeId) -> Result<Option<Cow<'a, str>>, EE> {
        let Some(tt) = node_tag_token(self.tree, nid) else {
            return Ok(None);
        };
        let raw = core::str::from_utf8(self.tree.token_bytes(tt)).map_err(|_| EE::SyntaxError)?;
        let borrowed = if let Some(inner) = raw.strip_prefix("!<").and_then(|s| s.strip_suffix('>'))
        {
            inner
        } else if raw == "!" {
            raw
        } else {
            let rest = raw.strip_prefix('!').ok_or(EE::SyntaxError)?;
            let (handle, suffix, named) = match rest.find('!') {
                Some(b2) => (&raw[..=b2 + 1], &rest[b2 + 1..], true),
                None => ("!", rest, false),
            };
            if let Some(pfx) = self.tag_handles.get(handle) {
                let total = pfx.len().saturating_add(suffix.len());
                charge_budget(
                    &mut self.expanded_tag_bytes,
                    total,
                    self.limits.max_expanded_tag_bytes,
                )?;
                let mut full = String::with_capacity(total);
                full.push_str(pfx.as_str());
                full.push_str(suffix);
                return Ok(Some(Cow::Owned(full)));
            }
            if named && handle != "!!" {
                return Err(EE::SyntaxError);
            }
            raw
        };
        charge_budget(
            &mut self.expanded_tag_bytes,
            borrowed.len(),
            self.limits.max_expanded_tag_bytes,
        )?;
        Ok(Some(Cow::Borrowed(borrowed)))
    }

    fn lookup_anchor(&self, alias_nid: NodeId) -> Result<(TokenId, &'a [u8], NodeId), EE> {
        let tid = self.tree.first_token(alias_nid).ok_or(EE::InvalidTarget)?;
        let name = self
            .tree
            .token_bytes(tid)
            .strip_prefix(b"*")
            .ok_or(EE::SyntaxError)?;
        Ok((tid, name, *self.anchors.get(name).ok_or(EE::SyntaxError)?))
    }

    fn push_alias_target(&mut self, target: NodeId) -> Result<(), EE> {
        if self.expanding.len() >= self.limits.max_alias_depth {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        if self.expanding.contains(&target) {
            return Err(EE::SyntaxError);
        }
        self.expanding.push(target);
        Ok(())
    }

    fn run_projection(&mut self, root_val: NodeId) -> Result<(), EE> {
        let mut stack: Vec<EmitTask<'a>> = Vec::with_capacity(64);
        stack.push(EmitTask::Node(root_val, NR::Value, ProvCtx::Direct));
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
                    self.record_child_token_comments(nid, self.next_idx())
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
                    let mv =
                        entry_value_node(self.tree, merge_entry_nid).ok_or(EE::InvalidTarget)?;
                    let mut merge_out = core::mem::take(&mut self.scratch_merge_out);
                    merge_out.clear();
                    let res = self.collect_merge_entries(mv, &mut merge_out);
                    if res.is_ok() {
                        if matches!(ctx, ProvCtx::Direct) {
                            self.register_subtree_anchors(merge_entry_nid);
                        }
                        let (mark, seed) = (stack.len(), self.hash_seed);
                        let (direct_keys, merged_seen) =
                            self.merge_frames.last_mut().ok_or(EE::InvalidTarget)?;
                        for MapEntry(src_en, rk, prepared, _) in merge_out.drain(..) {
                            let (Some(rk), Some(prepared)) = (rk, prepared) else {
                                continue;
                            };
                            if direct_keys.contains(&rk, seed) || !merged_seen.insert(rk, seed) {
                                continue;
                            }
                            let mv =
                                entry_value_node(self.tree, src_en).ok_or(EE::InvalidTarget)?;
                            let inh = match ctx {
                                ProvCtx::Direct => ProvCtx::Inherited(target_map, src_en),
                                other => other,
                            };
                            push_prepared_entry(&mut stack, None, prepared, mv, inh);
                        }
                        stack[mark..].reverse();
                    }
                    merge_out.clear();
                    self.scratch_merge_out = merge_out;
                    res?;
                }
                EmitTask::PreparedKey(entry_nid, key, ctx) => {
                    if let Some(enid) = entry_nid {
                        self.record_child_token_comments(enid, self.next_idx());
                    }
                    if !matches!(ctx, ProvCtx::Direct) {
                        self.charge_expansion_node(0)?;
                    }
                    self.emit_prepared_scalar(key, NR::Key, ctx)?;
                }
                EmitTask::Node(nid, role, ctx) => {
                    if !matches!(ctx, ProvCtx::Direct) {
                        self.charge_expansion_node(0)?;
                    }
                    match self.tree.kind_of(nid).ok_or(EE::InvalidTarget)? {
                        SK::SCALAR => {
                            let sc = self.prepare_scalar(nid)?;
                            self.emit_prepared_scalar(sc, role, ctx)?;
                        }
                        SK::YAML_ALIAS => {
                            let (tid, name, target) = self.lookup_anchor(nid)?;
                            let name_len = name.len();
                            self.push_alias_target(target)?;
                            self.push_tok_fact(tid, 1, name_len, self.next_idx(), FK::YamlAlias);
                            stack.push(EmitTask::PopAlias);
                            let next_ctx = match ctx {
                                ProvCtx::Direct => ProvCtx::Alias(nid, target),
                                other => other,
                            };
                            stack.push(EmitTask::Node(target, role, next_ctx));
                        }
                        SK::SEQUENCE | SK::MAPPING if role == NR::Key => {
                            self.enter_depth()?;
                            let res = self.emit_complex_key(nid, ctx);
                            self.depth -= 1;
                            res?;
                        }
                        SK::SEQUENCE => {
                            self.enter_depth()?;
                            let lo = self.record_container_header(nid, self.next_idx(), ctx)?;
                            self.emit_open(nid, lo, NK::Array, ctx)?;
                            stack.push(EmitTask::CloseContainer(nid, lo, NK::Array));
                            for &c in self.tree.children_of(nid).iter().rev() {
                                if let Some(item) =
                                    c.as_node().filter(|&n| self.tree.is_kind(n, SK::ITEM))
                                {
                                    if let Some(vn) = entry_value_node(self.tree, item) {
                                        stack.push(EmitTask::Node(vn, NR::Value, ctx));
                                    }
                                    stack.push(EmitTask::TokenComments(item));
                                }
                            }
                        }
                        SK::MAPPING => {
                            self.enter_depth()?;
                            self.push_mapping_tasks(nid, ctx, &mut stack)?;
                        }
                        _ => return Err(EE::InvalidTarget),
                    }
                }
            }
        }
        Ok(())
    }

    fn emit_complex_key(&mut self, nid: NodeId, ctx: ProvCtx) -> Result<(), EE> {
        self.resolve_tag_str(nid)?;
        let expanded = !matches!(ctx, ProvCtx::Direct);
        if !expanded {
            self.register_subtree_anchors(nid);
        }
        let budget = expanded.then(|| {
            self.limits
                .max_alias_bytes
                .saturating_sub(self.expanded_bytes)
        });
        let repr = self.canonical_complex_key_bounded(nid, budget)?;
        if expanded {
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
            .on_scalar_bytes(self.regs, &repr, NK::String, NR::Key, fl);
        self.check_act(act)
    }

    fn emit_prepared_scalar(
        &mut self,
        sc: PreparedScalar<'a>,
        role: NR,
        ctx: ProvCtx,
    ) -> Result<(), EE> {
        let tape_idx = self.next_idx();
        self.record_decorations(sc.nid, tape_idx, matches!(ctx, ProvCtx::Direct));
        if !matches!(ctx, ProvCtx::Direct) {
            self.charge_expansion_bytes(sc.raw.len())?;
        }
        self.record_token_comments(sc.tid, tape_idx);
        if let Some((lo, hi)) = sc.header_comment
            && let Some(span) = self.token_subspan(sc.tid, lo, hi - lo)
        {
            self.facts.push(tape_idx, FK::Comment(span));
        }
        if let Some(st) = match sc.style {
            YSS::Single => Some(FS::Single),
            YSS::Double => Some(FS::Double),
            YSS::Literal => Some(FS::Literal),
            YSS::Folded => Some(FS::Folded),
            YSS::Plain => None,
        } {
            self.facts.push(tape_idx, FK::Style(st));
        }
        self.prov.push(self.make_prov(sc.nid, ctx)?);
        let (off, synth) = (u64::from(sc.tok.span.offset()), sc.tok.span.is_synth());
        let res = match sc.val {
            YSV::Null => self.emit_atom(
                !synth,
                off,
                if synth { b"null" } else { b"" },
                NK::Null,
                role,
                0,
            ),
            YSV::Bool(b) => {
                let (k, lit): (_, &[u8]) = if b {
                    (NK::True, b"true")
                } else {
                    (NK::False, b"false")
                };
                self.emit_atom(!synth, off, if synth { lit } else { sc.raw }, k, role, 0)
            }
            YSV::Int(dec, nst) => {
                match nst {
                    YamlNumStyle::Hex => self.facts.push(tape_idx, FK::Style(FS::Hex)),
                    YamlNumStyle::Octal => self.facts.push(tape_idx, FK::Style(FS::Octal)),
                    YamlNumStyle::Decimal => {}
                }
                let dec_b = dec.as_ref();
                let fl = if dec_b.strip_prefix(b"-").unwrap_or(dec_b).len() <= 18 {
                    tape_flags::INT_FAST
                } else {
                    0
                };
                self.emit_atom(!synth && dec_b == sc.raw, off, dec_b, NK::Number, role, fl)
            }
            YSV::Float(dec) => self.emit_atom(
                !synth && dec.as_ref() == sc.raw,
                off,
                dec.as_ref(),
                NK::Number,
                role,
                tape_flags::HAS_FRAC_OR_EXP,
            ),
            YSV::NonFinite(f) => {
                self.sink
                    .on_typed_scalar(self.regs, f.to_bits(), 0, NK::Float, role, 0)
            }
            YSV::String(bytes) => {
                let slice = bytes.as_ref();
                let fl = if slice.is_ascii() {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                self.emit_atom(
                    !synth && sc.style == YSS::Plain && slice == sc.raw,
                    off,
                    slice,
                    NK::String,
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
        kind: NK,
        role: NR,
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

    fn prepare_scalar(&mut self, nid: NodeId) -> Result<PreparedScalar<'a>, EE> {
        let (_, tid) = scalar_payload_token(self.tree, nid).ok_or(EE::InvalidTarget)?;
        let tok = *self.tree.token(tid).ok_or(EE::InvalidTarget)?;
        let raw = self.tree.token_bytes(tid);
        let style = token_style(self.tree, tid);
        let parent_indent = if matches!(style, YSS::Literal | YSS::Folded) {
            let p = self.tree.parent_of(nid);
            if self.tree.is_kind(p, SK::YAML_DOCUMENT) {
                0
            } else {
                node_base_indent_col(self.tree, p)
            }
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
    ) -> Result<(), EE> {
        let tape_idx = self.next_idx();
        let lo = self.record_container_header(nid, tape_idx, ctx)?;
        let mut direct = core::mem::take(&mut self.scratch_direct);
        let mut slots = core::mem::take(&mut self.scratch_hash_slots);
        direct.clear();

        let res: Result<(), EE> = (|| {
            let is_direct = matches!(ctx, ProvCtx::Direct);
            let mut has_any_merge = false;
            for &c in self.tree.children_of(nid) {
                let Some(en) = c.as_node() else { continue };
                match self.tree.kind_of(en) {
                    Some(SK::YAML_MERGE_KEY) => {
                        has_any_merge = true;
                        direct.push(MapEntry(en, None, None, true));
                    }
                    Some(SK::ENTRY) => {
                        let kn = entry_key_node(self.tree, en).ok_or(EE::InvalidTarget)?;
                        let direct_pos = if is_direct && self.tree.is_kind(kn, SK::YAML_ALIAS) {
                            let tl = self.anchor_timeline.get_or_insert_with(|| {
                                AnchorTimeline::build(self.tree, self.root_val)
                            });
                            Some(tl.preorder.get(en.0 as usize).copied().unwrap_or(0))
                        } else {
                            None
                        };
                        let (rk, prepared) =
                            self.resolve_key_prepared(kn, !is_direct, direct_pos)?;
                        direct.push(MapEntry(en, Some(rk), Some(prepared), true));
                    }
                    _ => continue,
                }
            }
            let seed = self.hash_seed;
            dedup_entries(&mut direct, self.dup_policy, seed, &mut slots)?;
            self.emit_open(nid, lo, NK::Object, ctx)?;
            stack.push(EmitTask::CloseContainer(nid, lo, NK::Object));
            if has_any_merge {
                let mut direct_keys = KeySet::new();
                for entry in direct.iter_mut() {
                    if entry.3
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
                if !entry.3 {
                    if is_direct {
                        stack.push(EmitTask::RegisterAnchors(entry.0));
                    } else {
                        self.charge_expansion_node(0)?;
                    }
                    continue;
                }
                if let Some(prepared) = entry.2.take() {
                    let vn = entry_value_node(self.tree, entry.0).ok_or(EE::InvalidTarget)?;
                    push_prepared_entry(stack, Some(entry.0), prepared, vn, ctx);
                } else {
                    stack.push(EmitTask::ExpandMerge(nid, entry.0, ctx));
                }
            }
            stack[mark..].reverse();
            Ok(())
        })();
        direct.clear();
        (self.scratch_direct, self.scratch_hash_slots) = (direct, slots);
        res
    }

    fn collect_merge_entries(
        &mut self,
        root_target: NodeId,
        out: &mut Vec<MapEntry<'a>>,
    ) -> Result<(), EE> {
        let mut stack = core::mem::take(&mut self.scratch_merge_stack);
        let mut local = core::mem::take(&mut self.scratch_merge_local);
        let mut slots = core::mem::take(&mut self.scratch_hash_slots);
        stack.clear();
        stack.push(MergeTask::Target(root_target, 0));
        let (max_merge_depth, saved_exp) =
            (self.limits.max_alias_depth.max(1), self.expanding.len());
        let res: Result<(), EE> = (|| {
            while let Some(task) = stack.pop() {
                match task {
                    MergeTask::PopAlias => {
                        self.expanding.pop();
                    }
                    MergeTask::Target(target, mdepth) => {
                        if mdepth >= max_merge_depth {
                            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
                        }
                        self.charge_expansion_node(0)?;
                        match self.tree.kind_of(target).ok_or(EE::InvalidTarget)? {
                            SK::YAML_ALIAS => {
                                let (_, _, anchor) = self.lookup_anchor(target)?;
                                self.push_alias_target(anchor)?;
                                stack.push(MergeTask::PopAlias);
                                stack.push(MergeTask::Target(anchor, mdepth + 1));
                            }
                            SK::MAPPING => {
                                local.clear();
                                let nested_mark = stack.len();
                                for &c in self.tree.children_of(target) {
                                    let Some(en) = c.as_node() else { continue };
                                    match self.tree.kind_of(en) {
                                        Some(SK::ENTRY) => {
                                            let mk = entry_key_node(self.tree, en)
                                                .ok_or(EE::InvalidTarget)?;
                                            let _ = entry_value_node(self.tree, en)
                                                .ok_or(EE::InvalidTarget)?;
                                            self.charge_expansion_node(0)?;
                                            let (rk, prepared) =
                                                self.resolve_key_prepared(mk, true, None)?;
                                            local.push(MapEntry(
                                                en,
                                                Some(rk),
                                                Some(prepared),
                                                true,
                                            ));
                                        }
                                        Some(SK::YAML_MERGE_KEY) => {
                                            self.charge_expansion_node(0)?;
                                            if let Some(mv) = entry_value_node(self.tree, en) {
                                                stack.push(MergeTask::Target(mv, mdepth + 1));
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
                                )?;
                                out.extend(local.drain(..).filter(|e| e.3));
                            }
                            SK::SEQUENCE => {
                                let mark = stack.len();
                                for &c in self.tree.children_of(target) {
                                    let Some(item) =
                                        c.as_node().filter(|&n| self.tree.is_kind(n, SK::ITEM))
                                    else {
                                        continue;
                                    };
                                    let elem = entry_value_node(self.tree, item)
                                        .ok_or(EE::InvalidTarget)?;
                                    if !matches!(
                                        self.tree.kind_of(elem).ok_or(EE::InvalidTarget)?,
                                        SK::YAML_ALIAS | SK::MAPPING
                                    ) {
                                        return Err(EE::SyntaxError);
                                    }
                                    stack.push(MergeTask::Target(elem, mdepth + 1));
                                }
                                stack[mark..].reverse();
                            }
                            _ => return Err(EE::SyntaxError),
                        }
                    }
                }
            }
            Ok(())
        })();
        self.expanding.truncate(saved_exp);
        stack.clear();
        local.clear();
        (
            self.scratch_merge_stack,
            self.scratch_merge_local,
            self.scratch_hash_slots,
        ) = (stack, local, slots);
        res
    }

    fn lookup_anchor_at(
        &self,
        alias_nid: NodeId,
        direct_pos: Option<u32>,
    ) -> Result<(TokenId, &'a [u8], NodeId), EE> {
        let tid = self.tree.first_token(alias_nid).ok_or(EE::InvalidTarget)?;
        let name = self
            .tree
            .token_bytes(tid)
            .strip_prefix(b"*")
            .ok_or(EE::SyntaxError)?;
        let target = if let Some(pos) = direct_pos
            && let Some(tl) = &self.anchor_timeline
        {
            tl.latest_before(name, pos).ok_or(EE::SyntaxError)?
        } else {
            *self.anchors.get(name).ok_or(EE::SyntaxError)?
        };
        Ok((tid, name, target))
    }

    fn resolve_key_prepared(
        &mut self,
        key_nid: NodeId,
        expanded: bool,
        direct_pos: Option<u32>,
    ) -> Result<(RK<'a>, PreparedKey<'a>), EE> {
        if self.tree.is_kind(key_nid, SK::SCALAR) {
            if expanded {
                let raw_len = scalar_payload_token(self.tree, key_nid)
                    .map_or(0, |(_, t)| self.tree.token_bytes(t).len());
                self.charge_expansion_bytes(raw_len)?;
            }
            let sc = self.prepare_scalar(key_nid)?;
            let rk = RK::from_scalar(&sc.val);
            if expanded {
                let dec_len = rk_byte_len(&rk);
                if dec_len > sc.raw.len() {
                    self.charge_expansion_bytes(dec_len - sc.raw.len())?;
                }
            }
            return Ok((rk, PreparedKey::Scalar(sc)));
        }
        let (mut cur, saved_exp_len, mut via_alias) = (key_nid, self.expanding.len(), false);
        let res = (|| -> Result<RK<'a>, EE> {
            loop {
                let charge = expanded || via_alias;
                match self.tree.kind_of(cur).ok_or(EE::InvalidTarget)? {
                    SK::SCALAR => {
                        if charge {
                            let raw_len = scalar_payload_token(self.tree, cur)
                                .map_or(0, |(_, t)| self.tree.token_bytes(t).len());
                            self.charge_expansion_bytes(raw_len)?;
                        }
                        let sc = self.prepare_scalar(cur)?;
                        let rk = RK::from_scalar(&sc.val);
                        if charge {
                            let dec_len = rk_byte_len(&rk);
                            if dec_len > sc.raw.len() {
                                self.charge_expansion_bytes(dec_len - sc.raw.len())?;
                            }
                        }
                        return Ok(rk);
                    }
                    SK::YAML_ALIAS => {
                        self.charge_expansion_node(0)?;
                        let (_, _, target) = self.lookup_anchor_at(cur, direct_pos)?;
                        self.push_alias_target(target)?;
                        via_alias = true;
                        cur = target;
                    }
                    _ => {
                        let budget = charge.then(|| {
                            self.limits
                                .max_alias_bytes
                                .saturating_sub(self.expanded_bytes)
                        });
                        let repr = self.canonical_complex_key_bounded(cur, budget)?;
                        if charge {
                            self.charge_expansion_bytes(repr.len())?;
                        }
                        return Ok(RK::Complex(repr));
                    }
                }
            }
        })();
        self.expanding.truncate(saved_exp_len);
        Ok((res?, PreparedKey::Node(key_nid)))
    }

    fn canonical_complex_key_bounded(
        &self,
        nid: NodeId,
        max_bytes: Option<usize>,
    ) -> Result<Vec<u8>, EE> {
        if let Some(cap) = max_bytes {
            if let Some(r) = self.tree.clean_subtree_origin_range(nid)
                && r.len() > cap
            {
                return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
            }
            let mut total = 0usize;
            let mut stack = vec![ChildId::node(nid)?];
            while let Some(cid) = stack.pop() {
                if let Some(tid) = cid.as_token() {
                    let add = self.tree.token_bytes(tid).len()
                        + self
                            .tree
                            .leading_trivia(tid)
                            .iter()
                            .map(|p| self.tree.trivia_bytes(*p).len())
                            .sum::<usize>()
                        + self
                            .tree
                            .trailing_trivia(tid)
                            .iter()
                            .map(|p| self.tree.trivia_bytes(*p).len())
                            .sum::<usize>();
                    total = total.saturating_add(add);
                    if total > cap {
                        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
                    }
                } else if let Some(cn) = cid.as_node() {
                    stack.extend(self.tree.children_of(cn).iter().rev().copied());
                }
            }
        }
        let mut out = Vec::new();
        self.tree.render_subtree_into(nid, &mut out);
        Ok(core::str::from_utf8(&out)
            .map_err(|_| EE::SyntaxError)?
            .trim()
            .as_bytes()
            .to_vec())
    }
}

#[inline]
fn rk_byte_len(rk: &RK<'_>) -> usize {
    match rk {
        RK::Null | RK::Bool(_) => 0,
        RK::Int(b) | RK::Float(b) | RK::String(b) => b.len(),
        RK::Complex(b) => b.len(),
    }
}

pub(crate) type DecodedCow<'a> = (Cow<'a, [u8]>, Option<(usize, usize)>);

pub(crate) fn decode_scalar_token_cow(
    raw: &[u8],
    style: YSS,
    parent_indent: usize,
) -> Result<DecodedCow<'_>, EE> {
    match style {
        YSS::Plain => Ok((decode_plain_scalar_cow(raw), None)),
        YSS::Single => Ok((decode_single_quoted_cow(raw)?, None)),
        YSS::Double => Ok((decode_double_quoted_cow(raw)?, None)),
        YSS::Literal | YSS::Folded => {
            let d = decode_block_scalar(raw, parent_indent)?;
            Ok((Cow::Owned(d.bytes), d.header_comment))
        }
    }
}

pub(crate) fn decode_scalar_token(
    raw: &[u8],
    style: YSS,
    parent_indent: usize,
) -> Result<Vec<u8>, EE> {
    decode_scalar_token_cow(raw, style, parent_indent).map(|(b, _)| b.into_owned())
}
