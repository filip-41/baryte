//! YAML 1.2 `TreeTape`, `TreeFacts`, and `TapeProvenance` projector with explicit heap state
//! stacks, zero-copy `Cow` scalar decoding, small-mapping linear dedup, alias/merge-key
//! resolution, cycle detection, and byte-weighted expansion budgets.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::{string::String, vec, vec::Vec};

use super::parse::{
    DEFAULT_YAML_MAX_DEPTH, FastProps, MAX_TAG_HANDLES_PER_DOC, MAX_TAG_PREFIX_BYTES,
    YamlModePolicy, check_yaml_input_bytes, parse_tag_directive, parse_yaml_with_policy,
    push_fast_prop, record_fast_tag_directive, resolve_fast_tag,
};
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
use crate::model::cst::tree::{
    ChildId, CstToken, CstTree, NodeId, TokenId, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactKind as FK, FactSpan, FactStyle as FS, TreeFacts};
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape, ValidateSink,
    node_flags as tape_flags,
};

const MAX_PROJECTION_DEPTH: usize = 128;
const MAX_ALIAS_DEPTH: usize = 64;
const MAX_ALIAS_EXPANSION_NODES: usize = 65_536;
const BASE_ALIAS_BYTES: usize = 16 * 1024 * 1024;
const MAX_INPUT_FOR_ALIAS_BUDGET: usize = 32 * 1024 * 1024;
const NODE_COST_BYTES: usize = 256;
pub(super) const MAX_EXPANDED_TAG_BYTES: usize = 16 * 1024 * 1024;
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

fn dedup_keyed<T>(
    entries: &mut [T],
    policy: DuplicateKeyPolicy,
    seed: u64,
    slots: &mut Vec<u32>,
    key_of: impl Fn(&T) -> Option<&RK<'_>>,
    is_kept: impl Fn(&T) -> bool,
    drop_entry: impl Fn(&mut T),
) -> Result<(), EE> {
    if policy == DuplicateKeyPolicy::All {
        return Ok(());
    }
    reset_hash_slots(slots, entries.len());
    let use_hash = !slots.is_empty();
    for i in 0..entries.len() {
        let Some(rk_i) = key_of(&entries[i]) else {
            continue;
        };
        let (slot_idx, prev_opt) = if use_hash {
            let idx = probe_slot(slots, rk_i, seed, |j| key_of(&entries[j]) == Some(rk_i));
            (idx, (slots[idx] != u32::MAX).then_some(slots[idx] as usize))
        } else {
            (
                0,
                (0..i).find(|&j| is_kept(&entries[j]) && key_of(&entries[j]) == Some(rk_i)),
            )
        };
        match prev_opt {
            Some(prev) => match policy {
                DuplicateKeyPolicy::Refuse => return Err(EE::SyntaxError),
                DuplicateKeyPolicy::First => drop_entry(&mut entries[i]),
                DuplicateKeyPolicy::Last => {
                    drop_entry(&mut entries[prev]);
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

fn dedup_entries(
    entries: &mut [MapEntry<'_>],
    policy: DuplicateKeyPolicy,
    seed: u64,
    slots: &mut Vec<u32>,
) -> Result<(), EE> {
    dedup_keyed(
        entries,
        policy,
        seed,
        slots,
        |e| e.1.as_ref(),
        |e| e.3,
        |e| e.3 = false,
    )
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

// ---------------------------------------------------------------------------
// Zero-CST YAML fast path (`TapePolicy` + `FastDoc` + `FastYamlProjector`)
// ---------------------------------------------------------------------------

const MERGE_KEY_BIT: u32 = 1u32 << 31;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum FastKind {
    EmptyNull,
    Plain,
    Single,
    Double,
    Literal,
    Folded,
    Alias,
    Seq,
    Map,
}

impl FastKind {
    #[inline(always)]
    const fn scalar_style(self) -> Option<YSS> {
        match self {
            Self::EmptyNull | Self::Plain => Some(YSS::Plain),
            Self::Single => Some(YSS::Single),
            Self::Double => Some(YSS::Double),
            Self::Literal => Some(YSS::Literal),
            Self::Folded => Some(YSS::Folded),
            Self::Alias | Self::Seq | Self::Map => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FastNode {
    kind: FastKind,
    aux: u16,
    start: u32,
    end: u32,
    child_start: u32,
    child_len: u32,
    prop_idx: u32,
}

#[derive(Debug, Clone, Copy)]
struct FastProp {
    anchor: Option<(u32, u32)>,
    tag: Option<(u32, u32)>,
}

struct FastDoc<'a> {
    src: &'a [u8],
    nodes: Vec<FastNode>,
    children: Vec<u32>,
    props: Vec<FastProp>,
    pending_children: Vec<u32>,
    open_containers: Vec<(u32, usize)>,
    tag_handles: BTreeMap<&'a str, &'a str>,
}

impl<'a> FastDoc<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            nodes: Vec::with_capacity((src.len() >> 4).clamp(16, 4096)),
            children: Vec::with_capacity((src.len() >> 4).clamp(16, 4096)),
            props: Vec::new(),
            pending_children: Vec::with_capacity(64),
            open_containers: Vec::with_capacity(32),
            tag_handles: BTreeMap::new(),
        }
    }

    fn clear(&mut self) {
        self.nodes.clear();
        self.children.clear();
        self.props.clear();
        self.pending_children.clear();
        self.open_containers.clear();
        self.tag_handles.clear();
    }

    #[inline(always)]
    fn push_props(&mut self, p: FastProps) -> Result<u32, EE> {
        if p.anchor.is_none() && p.tag.is_none() {
            return Ok(u32::MAX);
        }
        let idx = u32::try_from(self.props.len())
            .map_err(|_| EE::Limit(CstLimitError::NodeLimitExceeded))?;
        self.props.push(FastProp {
            anchor: p.anchor,
            tag: p.tag,
        });
        Ok(idx)
    }

    #[inline(always)]
    fn push_node(&mut self, node: FastNode) -> Result<u32, EE> {
        let len = self.nodes.len();
        if len >= MERGE_KEY_BIT as usize {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        let id = len as u32;
        self.nodes.push(node);
        self.pending_children.push(id);
        Ok(id)
    }

    #[inline(always)]
    fn anchor_bytes(&self, node: &FastNode) -> Option<&'a [u8]> {
        if node.prop_idx == u32::MAX {
            return None;
        }
        let (s, e) = self.props[node.prop_idx as usize].anchor?;
        let raw = &self.src[s as usize..e as usize];
        Some(raw.strip_prefix(b"&").unwrap_or(raw))
    }

    #[inline(always)]
    fn tag_str(&self, node: &FastNode) -> Result<Option<&'a str>, EE> {
        if node.prop_idx == u32::MAX {
            return Ok(None);
        }
        let Some((s, e)) = self.props[node.prop_idx as usize].tag else {
            return Ok(None);
        };
        core::str::from_utf8(&self.src[s as usize..e as usize])
            .map(Some)
            .map_err(|_| EE::SyntaxError)
    }

    #[inline(always)]
    fn children_of(&self, node: &FastNode) -> &[u32] {
        let s = node.child_start as usize;
        &self.children[s..s + node.child_len as usize]
    }
}

struct FastDocSink<'a, F> {
    doc: FastDoc<'a>,
    on_doc: F,
}

struct TapePolicy<'a, F>(core::marker::PhantomData<(&'a [u8], F)>);

impl<'a, F: FnMut(&FastDoc<'a>) -> Result<bool, EE>> YamlModePolicy for TapePolicy<'a, F> {
    const COLLECT_TRIVIA: bool = false;
    type Sink = FastDocSink<'a, F>;
    type NodeRef = u32;
    type Props = FastProps;

    #[inline(always)]
    fn src(s: &Self::Sink) -> &[u8] {
        s.doc.src
    }
    #[inline(always)]
    fn empty_props() -> Self::Props {
        FastProps::default()
    }
    #[inline(always)]
    fn props_is_empty(p: &Self::Props) -> bool {
        p.anchor.is_none() && p.tag.is_none()
    }
    #[inline(always)]
    fn props_last_ended_line(p: &Self::Props) -> bool {
        p.last_ended_line
    }
    #[inline(always)]
    fn push_prop(
        p: &mut Self::Props,
        kind: TK,
        start: usize,
        end: usize,
        _: Vec<TriviaPiece>,
        _: Vec<TriviaPiece>,
        ended_line: bool,
    ) -> Result<(), EE> {
        push_fast_prop(p, kind, start, end, ended_line)
    }
    #[inline(always)]
    fn start_doc(s: &mut Self::Sink) -> Result<(), EE> {
        s.doc.clear();
        Ok(())
    }
    fn finish_doc(s: &mut Self::Sink) -> Result<bool, EE> {
        (s.on_doc)(&s.doc)
    }
    fn on_directive(
        s: &mut Self::Sink,
        start: usize,
        end: usize,
        _: &mut Vec<TriviaPiece>,
        _: &[TriviaPiece],
    ) -> Result<(), EE> {
        record_fast_tag_directive(s.doc.src, start, end, &mut s.doc.tag_handles)
    }
    fn start_container(
        s: &mut Self::Sink,
        kind: SK,
        _: bool,
        _: u32,
        open_pos: usize,
        props: Self::Props,
    ) -> Result<Self::NodeRef, EE> {
        let start = props.first_start.unwrap_or(open_pos as u32);
        let prop_idx = s.doc.push_props(props)?;
        let fkind = if kind == SK::SEQUENCE {
            FastKind::Seq
        } else {
            FastKind::Map
        };
        let nid = s.doc.push_node(FastNode {
            kind: fkind,
            aux: 0,
            start,
            end: start,
            child_start: 0,
            child_len: 0,
            prop_idx,
        })?;
        let mark = s.doc.pending_children.len();
        s.doc.open_containers.push((nid, mark));
        Ok(nid)
    }
    fn finish_container(s: &mut Self::Sink, end_pos: usize) -> Result<(), EE> {
        let (nid, mark) = s.doc.open_containers.pop().ok_or(EE::InvalidTarget)?;
        let child_start = u32::try_from(s.doc.children.len())
            .map_err(|_| EE::Limit(CstLimitError::ChildLimitExceeded))?;
        s.doc
            .children
            .extend_from_slice(&s.doc.pending_children[mark..]);
        s.doc.pending_children.truncate(mark);
        let child_len = u32::try_from(s.doc.children.len() - child_start as usize)
            .map_err(|_| EE::Limit(CstLimitError::ChildLimitExceeded))?;
        let node = &mut s.doc.nodes[nid as usize];
        node.end = end_pos as u32;
        node.child_start = child_start;
        node.child_len = child_len;
        Ok(())
    }
    #[inline(always)]
    fn start_entry(_: &mut Self::Sink, _: bool) -> Result<Self::NodeRef, EE> {
        Ok(0)
    }
    #[inline(always)]
    fn mark_merge_key(s: &mut Self::Sink, _: u32, _: u32, _: bool) {
        if let Some(last) = s.doc.pending_children.last_mut() {
            *last |= MERGE_KEY_BIT;
        }
    }
    fn on_empty_null(
        s: &mut Self::Sink,
        props: Self::Props,
        pos: usize,
        _: &mut Vec<TriviaPiece>,
        _: &[TriviaPiece],
    ) -> Result<(), EE> {
        let prop_idx = s.doc.push_props(props)?;
        let _ = s.doc.push_node(FastNode {
            kind: FastKind::EmptyNull,
            aux: 0,
            start: pos as u32,
            end: pos as u32,
            child_start: u32::MAX,
            child_len: 0,
            prop_idx,
        })?;
        Ok(())
    }
    fn on_alias(
        s: &mut Self::Sink,
        _: bool,
        start: usize,
        end: usize,
        _: &mut Vec<TriviaPiece>,
        _: &[TriviaPiece],
    ) -> Result<(), EE> {
        let _ = s.doc.push_node(FastNode {
            kind: FastKind::Alias,
            aux: 0,
            start: start as u32,
            end: end as u32,
            child_start: u32::MAX,
            child_len: 0,
            prop_idx: u32::MAX,
        })?;
        Ok(())
    }
    fn on_scalar(
        s: &mut Self::Sink,
        _: bool,
        _: TK,
        flags: u8,
        parent_indent: usize,
        start: usize,
        end: usize,
        props: Self::Props,
        _: &mut Vec<TriviaPiece>,
        _: &[TriviaPiece],
    ) -> Result<(), EE> {
        let prop_idx = s.doc.push_props(props)?;
        let fkind = if (flags & TF::SINGLE_QUOTED) != 0 {
            FastKind::Single
        } else if (flags & TF::DOUBLE_QUOTED) != 0 {
            FastKind::Double
        } else if (flags & TF::BLOCK_SCALAR) != 0 {
            if s.doc.src.get(start) == Some(&b'>') {
                FastKind::Folded
            } else {
                FastKind::Literal
            }
        } else {
            FastKind::Plain
        };
        let _ = s.doc.push_node(FastNode {
            kind: fkind,
            aux: parent_indent.min(u16::MAX as usize) as u16,
            start: start as u32,
            end: end as u32,
            child_start: u32::MAX,
            child_len: 0,
            prop_idx,
        })?;
        Ok(())
    }
}

struct FastPreparedScalar<'a> {
    nid: u32,
    off: u64,
    raw: &'a [u8],
    style: YSS,
    val: YSV<'a>,
}

enum FastPreparedKey<'a> {
    Scalar(FastPreparedScalar<'a>),
    Node(u32),
}

struct FastMapEntry<'a>(u32, u32, Option<RK<'a>>, Option<FastPreparedKey<'a>>, bool);

enum FastEmitTask<'a> {
    Node(u32, NR, bool),
    PreparedKey(FastPreparedScalar<'a>, bool),
    RegisterAnchors(u32),
    ExpandMerge(u32, bool),
    PopMergeFrame,
    CloseContainer(u64, NK),
    PopAlias,
}

enum FastMergeTask {
    Target(u32, usize),
    PopAlias,
}

struct FastAnchorTimeline<'a> {
    by_name: BTreeMap<&'a [u8], Vec<u32>>,
}

impl<'a> FastAnchorTimeline<'a> {
    fn build(doc: &FastDoc<'a>) -> Self {
        let mut by_name: BTreeMap<&'a [u8], Vec<u32>> = BTreeMap::new();
        for (i, node) in doc.nodes.iter().enumerate() {
            if let Some(name) = doc.anchor_bytes(node) {
                by_name.entry(name).or_default().push(i as u32);
            }
        }
        Self { by_name }
    }

    #[inline]
    fn latest_before(&self, name: &[u8], before_nid: u32) -> Option<u32> {
        let list = self.by_name.get(name)?;
        let idx = list.partition_point(|&p| p < before_nid);
        idx.checked_sub(1).map(|i| list[i])
    }
}

fn dedup_fast_entries(
    entries: &mut [FastMapEntry<'_>],
    policy: DuplicateKeyPolicy,
    seed: u64,
    slots: &mut Vec<u32>,
) -> Result<(), EE> {
    dedup_keyed(
        entries,
        policy,
        seed,
        slots,
        |e| e.2.as_ref(),
        |e| e.4,
        |e| e.4 = false,
    )
}

struct FastYamlProjector<'a, 'd, S: DemandSink> {
    doc: &'d FastDoc<'a>,
    sink: S,
    regs: S::Regs,
    anchors: BTreeMap<&'a [u8], u32>,
    anchor_timeline: Option<FastAnchorTimeline<'a>>,
    dup_policy: DuplicateKeyPolicy,
    limits: YamlProjectionLimits,
    hash_seed: u64,
    depth: usize,
    expanding: Vec<u32>,
    expanded_nodes: usize,
    expanded_bytes: usize,
    expanded_tag_bytes: usize,
    merge_frames: Vec<(KeySet<'a>, KeySet<'a>)>,
    scratch_direct: Vec<FastMapEntry<'a>>,
    scratch_hash_slots: Vec<u32>,
    scratch_merge_out: Vec<FastMapEntry<'a>>,
    scratch_merge_local: Vec<FastMapEntry<'a>>,
    scratch_merge_stack: Vec<FastMergeTask>,
}

impl<'a, 'd, S: DemandSink> FastYamlProjector<'a, 'd, S> {
    fn new(
        doc: &'d FastDoc<'a>,
        mut sink: S,
        dup_policy: DuplicateKeyPolicy,
        limits: YamlProjectionLimits,
    ) -> Self {
        let regs = sink.init_regs();
        Self {
            doc,
            sink,
            regs,
            anchors: BTreeMap::new(),
            anchor_timeline: None,
            dup_policy,
            limits,
            hash_seed: mix64(0x9E37_79B9_7F4A_7C15 ^ (doc.src.len() as u64)),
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
        }
    }

    #[inline(always)]
    fn enter_depth(&mut self) -> Result<(), EE> {
        charge_budget(&mut self.depth, 1, self.limits.max_depth)
    }
    #[inline(always)]
    fn charge_expansion_bytes(&mut self, bytes: usize) -> Result<(), EE> {
        charge_budget(&mut self.expanded_bytes, bytes, self.limits.max_alias_bytes)
    }
    #[inline(always)]
    fn charge_expansion_node(&mut self, extra_bytes: usize) -> Result<(), EE> {
        charge_budget(&mut self.expanded_nodes, 1, self.limits.max_alias_nodes)?;
        self.charge_expansion_bytes(NODE_COST_BYTES.saturating_add(extra_bytes))
    }
    #[inline(always)]
    fn check_act(&mut self, (regs, act): (S::Regs, SinkAction)) -> Result<(), EE> {
        self.regs = regs;
        (act == SinkAction::Continue)
            .then_some(())
            .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))
    }

    fn register_anchor_of(&mut self, nid: u32) {
        if let Some(name) = self.doc.anchor_bytes(&self.doc.nodes[nid as usize]) {
            self.anchors.insert(name, nid);
        }
    }

    fn register_subtree_anchors(&mut self, root: u32) {
        let mut stack = vec![root];
        while let Some(nid) = stack.pop() {
            let node = &self.doc.nodes[nid as usize];
            if let Some(name) = self.doc.anchor_bytes(node) {
                self.anchors.insert(name, nid);
            }
            if matches!(node.kind, FastKind::Seq | FastKind::Map) {
                for &c in self.doc.children_of(node).iter().rev() {
                    stack.push(c & !MERGE_KEY_BIT);
                }
            }
        }
    }

    fn resolve_tag(&mut self, nid: u32) -> Result<Option<Cow<'a, str>>, EE> {
        let Some(raw) = self.doc.tag_str(&self.doc.nodes[nid as usize])? else {
            return Ok(None);
        };
        resolve_fast_tag(
            raw,
            &self.doc.tag_handles,
            &mut self.expanded_tag_bytes,
            self.limits.max_expanded_tag_bytes,
        )
        .map(Some)
    }

    fn lookup_anchor_at(&self, alias_nid: u32, direct_pos: Option<u32>) -> Result<u32, EE> {
        let node = &self.doc.nodes[alias_nid as usize];
        let name = self.doc.src[node.start as usize..node.end as usize]
            .strip_prefix(b"*")
            .ok_or(EE::SyntaxError)?;
        if let Some(pos) = direct_pos
            && let Some(tl) = &self.anchor_timeline
        {
            tl.latest_before(name, pos).ok_or(EE::SyntaxError)
        } else {
            self.anchors.get(name).copied().ok_or(EE::SyntaxError)
        }
    }

    fn push_alias_target(&mut self, target: u32) -> Result<(), EE> {
        if self.expanding.len() >= self.limits.max_alias_depth {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        if self.expanding.contains(&target) {
            return Err(EE::SyntaxError);
        }
        self.expanding.push(target);
        Ok(())
    }

    fn prepare_scalar(&mut self, nid: u32) -> Result<FastPreparedScalar<'a>, EE> {
        let node = self.doc.nodes[nid as usize];
        let style = node.kind.scalar_style().ok_or(EE::InvalidTarget)?;
        let raw = if node.kind == FastKind::EmptyNull {
            b""
        } else {
            &self.doc.src[node.start as usize..node.end as usize]
        };
        let parent_indent = if matches!(node.kind, FastKind::Literal | FastKind::Folded) {
            node.aux as usize
        } else {
            0
        };
        let (decoded, _) = decode_scalar_token_cow(raw, style, parent_indent)?;
        let tag = self.resolve_tag(nid)?;
        let val = resolve_yaml_scalar(decoded, style, tag.as_deref())?;
        Ok(FastPreparedScalar {
            nid,
            off: u64::from(node.start),
            raw,
            style,
            val,
        })
    }

    #[inline(always)]
    fn emit_atom(
        &mut self,
        zero_copy: bool,
        off: u64,
        bytes: &[u8],
        kind: NK,
        role: NR,
        flags: u16,
    ) -> Result<(), EE> {
        let act = if zero_copy {
            self.sink
                .on_scalar(self.regs, off, bytes.len() as u32, kind, role, flags)
        } else {
            self.sink
                .on_scalar_bytes(self.regs, bytes, kind, role, flags)
        };
        self.check_act(act)
    }

    fn emit_prepared_scalar(
        &mut self,
        sc: FastPreparedScalar<'a>,
        role: NR,
        is_direct: bool,
    ) -> Result<(), EE> {
        if is_direct {
            self.register_anchor_of(sc.nid);
        } else {
            self.charge_expansion_bytes(sc.raw.len())?;
        }
        match sc.val {
            YSV::Null => self.emit_atom(true, sc.off, b"", NK::Null, role, 0),
            YSV::Bool(b) => {
                let k = if b { NK::True } else { NK::False };
                self.emit_atom(true, sc.off, sc.raw, k, role, 0)
            }
            YSV::Int(dec, _) => {
                let dec_b = dec.as_ref();
                let fl = if dec_b.strip_prefix(b"-").unwrap_or(dec_b).len() <= 18 {
                    tape_flags::INT_FAST
                } else {
                    0
                };
                self.emit_atom(dec_b == sc.raw, sc.off, dec_b, NK::Number, role, fl)
            }
            YSV::Float(dec) => self.emit_atom(
                dec.as_ref() == sc.raw,
                sc.off,
                dec.as_ref(),
                NK::Number,
                role,
                tape_flags::HAS_FRAC_OR_EXP,
            ),
            YSV::NonFinite(f) => {
                let act = self
                    .sink
                    .on_typed_scalar(self.regs, f.to_bits(), 0, NK::Float, role, 0);
                self.check_act(act)
            }
            YSV::String(bytes) => {
                let slice = bytes.as_ref();
                let fl = if slice.is_ascii() {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                self.emit_atom(
                    sc.style == YSS::Plain && slice == sc.raw,
                    sc.off,
                    slice,
                    NK::String,
                    role,
                    fl,
                )
            }
        }
    }

    fn canonical_complex_key(&self, nid: u32, max_bytes: Option<usize>) -> Result<&'a [u8], EE> {
        let node = self.doc.nodes[nid as usize];
        let slice = &self.doc.src[node.start as usize..node.end as usize];
        if let Some(cap) = max_bytes
            && slice.len() > cap
        {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        let s = core::str::from_utf8(slice).map_err(|_| EE::SyntaxError)?;
        Ok(s.trim().as_bytes())
    }

    fn emit_complex_key(&mut self, nid: u32, is_direct: bool) -> Result<(), EE> {
        self.resolve_tag(nid)?;
        if is_direct {
            self.register_subtree_anchors(nid);
        }
        let budget = (!is_direct).then(|| {
            self.limits
                .max_alias_bytes
                .saturating_sub(self.expanded_bytes)
        });
        let repr = self.canonical_complex_key(nid, budget)?;
        if !is_direct {
            self.charge_expansion_bytes(repr.len())?;
        }
        let fl = if repr.is_ascii() {
            tape_flags::PURE_ASCII
        } else {
            0
        };
        let act = self
            .sink
            .on_scalar_bytes(self.regs, repr, NK::String, NR::Key, fl);
        self.check_act(act)
    }

    fn resolve_key_prepared(
        &mut self,
        key_nid: u32,
        expanded: bool,
        direct_pos: Option<u32>,
    ) -> Result<(RK<'a>, FastPreparedKey<'a>), EE> {
        let node = self.doc.nodes[key_nid as usize];
        if node.kind.scalar_style().is_some() {
            if expanded {
                let raw_len = if node.kind == FastKind::EmptyNull {
                    0
                } else {
                    (node.end - node.start) as usize
                };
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
            return Ok((rk, FastPreparedKey::Scalar(sc)));
        }
        let (mut cur, saved_exp_len, mut via_alias) = (key_nid, self.expanding.len(), false);
        let res = (|| -> Result<RK<'a>, EE> {
            loop {
                let charge = expanded || via_alias;
                let cn = self.doc.nodes[cur as usize];
                if cn.kind.scalar_style().is_some() {
                    if charge {
                        let raw_len = if cn.kind == FastKind::EmptyNull {
                            0
                        } else {
                            (cn.end - cn.start) as usize
                        };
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
                if cn.kind == FastKind::Alias {
                    self.charge_expansion_node(0)?;
                    let target = self.lookup_anchor_at(cur, direct_pos)?;
                    self.push_alias_target(target)?;
                    via_alias = true;
                    cur = target;
                } else {
                    let budget = charge.then(|| {
                        self.limits
                            .max_alias_bytes
                            .saturating_sub(self.expanded_bytes)
                    });
                    let repr = self.canonical_complex_key(cur, budget)?;
                    if charge {
                        self.charge_expansion_bytes(repr.len())?;
                    }
                    return Ok(RK::Complex(repr.to_vec()));
                }
            }
        })();
        self.expanding.truncate(saved_exp_len);
        Ok((res?, FastPreparedKey::Node(key_nid)))
    }

    fn push_mapping_tasks(
        &mut self,
        nid: u32,
        is_direct: bool,
        stack: &mut Vec<FastEmitTask<'a>>,
    ) -> Result<(), EE> {
        let node = self.doc.nodes[nid as usize];
        self.resolve_tag(nid)?;
        if is_direct {
            self.register_anchor_of(nid);
        }
        let mut direct = core::mem::take(&mut self.scratch_direct);
        let mut slots = core::mem::take(&mut self.scratch_hash_slots);
        direct.clear();

        let res: Result<(), EE> = (|| {
            let mut has_any_merge = false;
            let cs = node.child_start as usize;
            let clen = node.child_len as usize;
            let mut i = 0usize;
            while i + 1 < clen {
                let raw_k = self.doc.children[cs + i];
                let vn = self.doc.children[cs + i + 1];
                i += 2;
                if (raw_k & MERGE_KEY_BIT) != 0 {
                    has_any_merge = true;
                    direct.push(FastMapEntry(raw_k & !MERGE_KEY_BIT, vn, None, None, true));
                } else {
                    let kn = raw_k;
                    let direct_pos =
                        if is_direct && self.doc.nodes[kn as usize].kind == FastKind::Alias {
                            let _ = self
                                .anchor_timeline
                                .get_or_insert_with(|| FastAnchorTimeline::build(self.doc));
                            Some(kn)
                        } else {
                            None
                        };
                    let (rk, prepared) = self.resolve_key_prepared(kn, !is_direct, direct_pos)?;
                    direct.push(FastMapEntry(kn, vn, Some(rk), Some(prepared), true));
                }
            }
            let seed = self.hash_seed;
            dedup_fast_entries(&mut direct, self.dup_policy, seed, &mut slots)?;
            let open = self
                .sink
                .on_open(self.regs, u64::from(node.start), NK::Object, NR::Value);
            self.check_act(open)?;
            stack.push(FastEmitTask::CloseContainer(
                u64::from(node.end),
                NK::Object,
            ));
            if has_any_merge {
                let mut direct_keys = KeySet::new();
                for entry in direct.iter_mut() {
                    if entry.4
                        && let Some(rk) = entry.2.take()
                    {
                        direct_keys.insert(rk, seed);
                    }
                }
                self.merge_frames.push((direct_keys, KeySet::new()));
                stack.push(FastEmitTask::PopMergeFrame);
            }
            let mark = stack.len();
            for entry in &mut direct {
                if !entry.4 {
                    if is_direct {
                        stack.push(FastEmitTask::RegisterAnchors(entry.0));
                        stack.push(FastEmitTask::RegisterAnchors(entry.1));
                    } else {
                        self.charge_expansion_node(0)?;
                    }
                    continue;
                }
                if let Some(prepared) = entry.3.take() {
                    match prepared {
                        FastPreparedKey::Scalar(key) => {
                            stack.push(FastEmitTask::PreparedKey(key, is_direct));
                        }
                        FastPreparedKey::Node(kn) => {
                            stack.push(FastEmitTask::Node(kn, NR::Key, is_direct));
                        }
                    }
                    stack.push(FastEmitTask::Node(entry.1, NR::Value, is_direct));
                } else {
                    stack.push(FastEmitTask::ExpandMerge(entry.1, is_direct));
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
        root_target: u32,
        out: &mut Vec<FastMapEntry<'a>>,
    ) -> Result<(), EE> {
        let mut stack = core::mem::take(&mut self.scratch_merge_stack);
        let mut local = core::mem::take(&mut self.scratch_merge_local);
        let mut slots = core::mem::take(&mut self.scratch_hash_slots);
        stack.clear();
        stack.push(FastMergeTask::Target(root_target, 0));
        let (max_merge_depth, saved_exp) =
            (self.limits.max_alias_depth.max(1), self.expanding.len());
        let res: Result<(), EE> = (|| {
            while let Some(task) = stack.pop() {
                match task {
                    FastMergeTask::PopAlias => {
                        self.expanding.pop();
                    }
                    FastMergeTask::Target(target, mdepth) => {
                        if mdepth >= max_merge_depth {
                            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
                        }
                        self.charge_expansion_node(0)?;
                        let node = self.doc.nodes[target as usize];
                        match node.kind {
                            FastKind::Alias => {
                                let anchor = self.lookup_anchor_at(target, None)?;
                                self.push_alias_target(anchor)?;
                                stack.push(FastMergeTask::PopAlias);
                                stack.push(FastMergeTask::Target(anchor, mdepth + 1));
                            }
                            FastKind::Map => {
                                local.clear();
                                let nested_mark = stack.len();
                                let cs = node.child_start as usize;
                                let clen = node.child_len as usize;
                                let mut i = 0usize;
                                while i + 1 < clen {
                                    let raw_k = self.doc.children[cs + i];
                                    let vn = self.doc.children[cs + i + 1];
                                    i += 2;
                                    self.charge_expansion_node(0)?;
                                    if (raw_k & MERGE_KEY_BIT) != 0 {
                                        stack.push(FastMergeTask::Target(vn, mdepth + 1));
                                    } else {
                                        let (rk, prepared) =
                                            self.resolve_key_prepared(raw_k, true, None)?;
                                        local.push(FastMapEntry(
                                            raw_k,
                                            vn,
                                            Some(rk),
                                            Some(prepared),
                                            true,
                                        ));
                                    }
                                }
                                stack[nested_mark..].reverse();
                                dedup_fast_entries(
                                    &mut local,
                                    self.dup_policy,
                                    self.hash_seed,
                                    &mut slots,
                                )?;
                                out.extend(local.drain(..).filter(|e| e.4));
                            }
                            FastKind::Seq => {
                                let mark = stack.len();
                                let cs = node.child_start as usize;
                                let clen = node.child_len as usize;
                                for idx in 0..clen {
                                    let elem = self.doc.children[cs + idx];
                                    if !matches!(
                                        self.doc.nodes[elem as usize].kind,
                                        FastKind::Alias | FastKind::Map
                                    ) {
                                        return Err(EE::SyntaxError);
                                    }
                                    stack.push(FastMergeTask::Target(elem, mdepth + 1));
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

    fn run(mut self) -> Result<S, EE> {
        if self.doc.nodes.is_empty() {
            return Err(EE::InvalidTarget);
        }
        let mut stack: Vec<FastEmitTask<'a>> = Vec::with_capacity(64);
        stack.push(FastEmitTask::Node(0, NR::Value, true));
        while let Some(task) = stack.pop() {
            match task {
                FastEmitTask::PopAlias => {
                    self.expanding.pop();
                }
                FastEmitTask::PopMergeFrame => {
                    self.merge_frames.pop();
                }
                FastEmitTask::RegisterAnchors(nid) => self.register_subtree_anchors(nid),
                FastEmitTask::CloseContainer(close_off, kind) => {
                    let close = self.sink.on_close(self.regs, close_off, kind);
                    self.check_act(close)?;
                    self.depth -= 1;
                }
                FastEmitTask::ExpandMerge(mv, is_direct) => {
                    let mut merge_out = core::mem::take(&mut self.scratch_merge_out);
                    merge_out.clear();
                    let res = self.collect_merge_entries(mv, &mut merge_out);
                    if res.is_ok() {
                        if is_direct {
                            self.register_subtree_anchors(mv);
                        }
                        let (mark, seed) = (stack.len(), self.hash_seed);
                        let (direct_keys, merged_seen) =
                            self.merge_frames.last_mut().ok_or(EE::InvalidTarget)?;
                        for FastMapEntry(_, vn, rk, prepared, _) in merge_out.drain(..) {
                            let (Some(rk), Some(prepared)) = (rk, prepared) else {
                                continue;
                            };
                            if direct_keys.contains(&rk, seed) || !merged_seen.insert(rk, seed) {
                                continue;
                            }
                            match prepared {
                                FastPreparedKey::Scalar(key) => {
                                    stack.push(FastEmitTask::PreparedKey(key, false));
                                }
                                FastPreparedKey::Node(kn) => {
                                    stack.push(FastEmitTask::Node(kn, NR::Key, false));
                                }
                            }
                            stack.push(FastEmitTask::Node(vn, NR::Value, false));
                        }
                        stack[mark..].reverse();
                    }
                    merge_out.clear();
                    self.scratch_merge_out = merge_out;
                    res?;
                }
                FastEmitTask::PreparedKey(key, is_direct) => {
                    if !is_direct {
                        self.charge_expansion_node(0)?;
                    }
                    self.emit_prepared_scalar(key, NR::Key, is_direct)?;
                }
                FastEmitTask::Node(nid, role, is_direct) => {
                    if !is_direct {
                        self.charge_expansion_node(0)?;
                    }
                    let node = self.doc.nodes[nid as usize];
                    match node.kind {
                        FastKind::EmptyNull
                        | FastKind::Plain
                        | FastKind::Single
                        | FastKind::Double
                        | FastKind::Literal
                        | FastKind::Folded => {
                            let sc = self.prepare_scalar(nid)?;
                            self.emit_prepared_scalar(sc, role, is_direct)?;
                        }
                        FastKind::Alias => {
                            let target = self.lookup_anchor_at(nid, None)?;
                            self.push_alias_target(target)?;
                            stack.push(FastEmitTask::PopAlias);
                            stack.push(FastEmitTask::Node(target, role, false));
                        }
                        FastKind::Seq | FastKind::Map if role == NR::Key => {
                            self.enter_depth()?;
                            let res = self.emit_complex_key(nid, is_direct);
                            self.depth -= 1;
                            res?;
                        }
                        FastKind::Seq => {
                            self.enter_depth()?;
                            self.resolve_tag(nid)?;
                            if is_direct {
                                self.register_anchor_of(nid);
                            }
                            let open = self.sink.on_open(
                                self.regs,
                                u64::from(node.start),
                                NK::Array,
                                NR::Value,
                            );
                            self.check_act(open)?;
                            stack
                                .push(FastEmitTask::CloseContainer(u64::from(node.end), NK::Array));
                            let cs = node.child_start as usize;
                            let clen = node.child_len as usize;
                            for idx in (0..clen).rev() {
                                stack.push(FastEmitTask::Node(
                                    self.doc.children[cs + idx],
                                    NR::Value,
                                    is_direct,
                                ));
                            }
                        }
                        FastKind::Map => {
                            self.enter_depth()?;
                            self.push_mapping_tasks(nid, is_direct, &mut stack)?;
                        }
                    }
                }
            }
        }
        self.sink.finish_regs(self.regs);
        Ok(self.sink)
    }
}

pub(super) fn validate_yaml_docs_fast(
    src: &[u8],
    max_depth: usize,
    dup_policy: DuplicateKeyPolicy,
) -> Result<(), EE> {
    check_yaml_input_bytes(src)?;
    let limits = YamlProjectionLimits {
        max_depth,
        ..YamlProjectionLimits::for_source_len(src.len())
    };
    let sink = FastDocSink {
        doc: FastDoc::new(src),
        on_doc: |doc: &FastDoc<'_>| {
            let _ = FastYamlProjector::new(doc, ValidateSink, dup_policy, limits).run()?;
            Ok(true)
        },
    };
    let _ = parse_yaml_with_policy::<TapePolicy<'_, _>>(sink, max_depth)?;
    Ok(())
}

/// Parses the first document of a YAML 1.2 input directly into a zero-copy [`TreeTape`]
/// without cloning `src` or constructing a [`CstTree`], enforcing the default maximum container
/// nesting depth (`128`) and [`DuplicateKeyPolicy::Last`].
pub fn parse_yaml_to_tape(src: &[u8]) -> Result<TreeTape<'_>, EE> {
    parse_yaml_to_tape_with_depth(src, DEFAULT_YAML_MAX_DEPTH, DuplicateKeyPolicy::Last)
}

/// Parses the first document of a YAML 1.2 input directly into a zero-copy [`TreeTape`]
/// without building a [`CstTree`], validating any trailing documents in the stream.
pub fn parse_yaml_to_tape_with_depth<'a>(
    src: &'a [u8],
    max_depth: usize,
    dup_policy: DuplicateKeyPolicy,
) -> Result<TreeTape<'a>, EE> {
    check_yaml_input_bytes(src)?;
    let limits = YamlProjectionLimits {
        max_depth,
        ..YamlProjectionLimits::for_source_len(src.len())
    };
    let mut first_tape: Option<TreeTape<'a>> = None;
    let sink = FastDocSink {
        doc: FastDoc::new(src),
        on_doc: |doc: &FastDoc<'a>| {
            if first_tape.is_none() {
                let ts = TapeSink::with_capacity(doc.src, doc.nodes.len());
                let ts = FastYamlProjector::new(doc, ts, dup_policy, limits).run()?;
                let root_close = doc
                    .nodes
                    .first()
                    .map_or(doc.src.len() as u64, |n| u64::from(n.end));
                let tape = ts
                    .finish(root_close)
                    .map_err(|_| EE::Limit(CstLimitError::NodeLimitExceeded))?;
                first_tape = Some(tape);
            } else {
                let _ = FastYamlProjector::new(doc, ValidateSink, dup_policy, limits).run()?;
            }
            Ok(true)
        },
    };
    let _ = parse_yaml_with_policy::<TapePolicy<'a, _>>(sink, max_depth)?;
    first_tape.ok_or(EE::InvalidTarget)
}

/// Streams every document in a YAML 1.2 input directly into a reused zero-copy [`TreeTape`]
/// buffer without cloning `src` or building a [`CstTree`].
pub fn for_each_yaml_doc_tape<'a, E: From<EE>>(
    src: &'a [u8],
    max_depth: usize,
    dup_policy: DuplicateKeyPolicy,
    mut on_doc: impl FnMut(&TreeTape<'a>) -> Result<(), E>,
) -> Result<(), E> {
    check_yaml_input_bytes(src)?;
    let limits = YamlProjectionLimits {
        max_depth,
        ..YamlProjectionLimits::for_source_len(src.len())
    };
    let mut reusable_sink = Some(TapeSink::with_capacity(src, (src.len() >> 4).min(256)));
    let mut user_err: Option<E> = None;
    let parse_res = {
        let sink = FastDocSink {
            doc: FastDoc::new(src),
            on_doc: |doc: &FastDoc<'a>| {
                let mut ts = reusable_sink.take().unwrap();
                ts.reset();
                let mut ts = FastYamlProjector::new(doc, ts, dup_policy, limits).run()?;
                let root_close = doc
                    .nodes
                    .first()
                    .map_or(doc.src.len() as u64, |n| u64::from(n.end));
                let res = {
                    let tape = ts
                        .finish_in_place(root_close)
                        .map_err(|_| EE::Limit(CstLimitError::NodeLimitExceeded))?;
                    on_doc(tape)
                };
                reusable_sink = Some(ts);
                match res {
                    Ok(()) => Ok(true),
                    Err(e) => {
                        user_err = Some(e);
                        Ok(false)
                    }
                }
            },
        };
        parse_yaml_with_policy::<TapePolicy<'a, _>>(sink, max_depth).map(|_| ())
    };
    if let Some(e) = user_err {
        return Err(e);
    }
    parse_res?;
    Ok(())
}

#[cfg(test)]
mod zero_cst_tests {
    use super::*;
    use crate::formats::yaml::cst::{parse_yaml_cst, validate_yaml, validate_yaml_with_depth};
    use crate::model::cst::source::SourceBuf;

    fn assert_yaml_zero_cst_matches_cst(src: &[u8], policy: DuplicateKeyPolicy) {
        let cst_res = SourceBuf::from_utf8(src.to_vec())
            .map_err(EE::Limit)
            .and_then(|sb| {
                let tree = parse_yaml_cst(sb)?;
                let mut docs = Vec::new();
                for i in 0..document_nodes(&tree).len() {
                    let (tape, _, _) = project_yaml_document_tape(&tree, i, policy)?;
                    let nodes = tape.nodes().to_vec();
                    let raw: Vec<Option<Vec<u8>>> = nodes
                        .iter()
                        .map(|&n| tape.raw_bytes(n).map(<[u8]>::to_vec))
                        .collect();
                    let lens: Vec<(u32, u32)> = (0..nodes.len() as u32)
                        .filter_map(|idx| tape.container_len(idx).map(|c| (idx, c)))
                        .collect();
                    docs.push((nodes, raw, lens, tape.root_close()));
                }
                Ok(docs)
            });

        let mut fast_docs = Vec::new();
        let fast_res = for_each_yaml_doc_tape::<EE>(src, DEFAULT_YAML_MAX_DEPTH, policy, |tape| {
            let nodes = tape.nodes().to_vec();
            let raw: Vec<Option<Vec<u8>>> = nodes
                .iter()
                .map(|&n| tape.raw_bytes(n).map(<[u8]>::to_vec))
                .collect();
            let lens: Vec<(u32, u32)> = (0..nodes.len() as u32)
                .filter_map(|idx| tape.container_len(idx).map(|c| (idx, c)))
                .collect();
            fast_docs.push((nodes, raw, lens, tape.root_close()));
            Ok(())
        });

        if policy == DuplicateKeyPolicy::Last {
            let val_res = validate_yaml(src);
            assert_eq!(
                val_res.is_ok(),
                cst_res.is_ok(),
                "validate_yaml mismatch for {:?}: cst={:?}, val={:?}",
                core::str::from_utf8(src),
                cst_res.as_ref().err(),
                val_res.err()
            );
            let single_res = parse_yaml_to_tape(src);
            assert_eq!(
                single_res.is_ok(),
                cst_res.is_ok(),
                "parse_yaml_to_tape mismatch for {:?}",
                core::str::from_utf8(src)
            );
        }

        match (cst_res, fast_res) {
            (Err(_), Err(_)) => {}
            (Ok(cd), Ok(())) => {
                assert_eq!(
                    fast_docs.len(),
                    cd.len(),
                    "doc count mismatch for {:?}",
                    core::str::from_utf8(src)
                );
                for (di, ((cn, cr, cl, crc), (fnodes, fraw, flens, frc))) in
                    cd.iter().zip(fast_docs.iter()).enumerate()
                {
                    assert_eq!(
                        fnodes.len(),
                        cn.len(),
                        "doc {di} node count mismatch for {:?}",
                        core::str::from_utf8(src)
                    );
                    for (ni, (&c, &f)) in cn.iter().zip(fnodes.iter()).enumerate() {
                        assert_eq!(
                            (f.kind(), f.role(), f.flags(), f.n()),
                            (c.kind(), c.role(), c.flags(), c.n()),
                            "doc {di} node {ni} meta mismatch for {:?}",
                            core::str::from_utf8(src)
                        );
                        if (f.flags() & tape_flags::IN_ARENA) == 0
                            && (c.flags() & tape_flags::IN_ARENA) == 0
                        {
                            assert_eq!(f.lo, c.lo, "doc {di} node {ni} lo mismatch");
                        }
                        assert_eq!(fraw[ni], cr[ni], "doc {di} node {ni} raw mismatch");
                    }
                    assert_eq!(flens, cl, "doc {di} container lens mismatch");
                    assert_eq!(frc, crc, "doc {di} root_close mismatch");
                }
            }
            (c, f) => panic!(
                "verdict mismatch ({policy:?}) for {:?}: cst={:?}, fast={:?}",
                core::str::from_utf8(src),
                c.err(),
                f.err()
            ),
        }
    }

    #[test]
    fn zero_cst_yaml_matches_cst_across_yaml12_corpus() {
        let cases: &[&[u8]] = &[
            b"",
            b"# only comment\n",
            b"\xEF\xBB\xBFa: 1\nb: true\nc: null\nd: 0x10\ne: 0o77\nf: .inf\ng: -.inf\nh: .nan\n",
            b"%YAML 1.2\n%TAG !e! tag:example.com,2000:app/\n---\n!e!foo bar\n...\n---\n[1, {a: 'it''s', b: \"a\\nb\"}, [k: v]]\n",
            b"base: &b\n  x: 1\n  y: 2\nchild:\n  <<: *b\n  y: 9\n  z: *b\n",
            b"a: &a\n  k: 1\nb: &b\n  k: 2\n  m: 3\nc:\n  <<: [*a, *b]\n  n: 4\n",
            b"? &k [1, 2]\n: first\n*k : second\n",
            b"a: &x old\nold: 0\n? [&x new]\n: 1\n*x : 2\n",
            b"lit: |-\n  line1\n  line2\nfold: >2+\n    p1\n    p2\n\n",
            b"a: 1\na: 2\n",
            b"1: int\n'1': str\n0x1: hex\n",
            b"!!str 123\n",
            b"!!int '42'\n",
            b"!!bool true\n",
            b"!!null ~\n",
            b"!!float 3\n",
            b"a:\n",
            b"---\n---\n",
            // Invalid cases
            b"a: *missing\n",
            b"a: &c [*c]\n",
            b"a:\n  <<: 123\n",
            b"a:\n  <<: [123]\n",
            b"!!int 'not_a_number'\n",
            b"!!bool 'maybe'\n",
            b"!undef!tag val\n",
            b"a: \"unterminated\n",
            b"a:\n\t- bad_tab\n",
            b"a: \x01ctrl\n",
            b"a: \xFF\xFE\n",
            b"[1, 2",
        ];
        for &src in cases {
            for policy in [
                DuplicateKeyPolicy::Last,
                DuplicateKeyPolicy::First,
                DuplicateKeyPolicy::All,
                DuplicateKeyPolicy::Refuse,
            ] {
                assert_yaml_zero_cst_matches_cst(src, policy);
            }
        }
        let deep = b"a:\n  b:\n    c: 1\n";
        assert!(validate_yaml_with_depth(deep, 3).is_ok());
        assert!(validate_yaml_with_depth(deep, 2).is_err());
        assert!(parse_yaml_to_tape_with_depth(deep, 3, DuplicateKeyPolicy::Last).is_ok());
        assert!(parse_yaml_to_tape_with_depth(deep, 2, DuplicateKeyPolicy::Last).is_err());
    }
}
