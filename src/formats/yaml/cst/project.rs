//! YAML 1.2 `TreeTape`, `TreeFacts`, and `TapeProvenance` projector with explicit heap state
//! stacks, zero-copy `Cow` scalar decoding, small-mapping linear dedup, alias/merge-key
//! resolution, cycle detection, and byte-weighted expansion budgets.
//!
//! Both the lossless CST projector ([`project_yaml_document_tape_with_limits`]) and the zero-CST
//! fast path ([`parse_yaml_to_tape`], [`for_each_yaml_doc_tape`], [`validate_yaml_docs_fast`])
//! share one monomorphized [`Projector`] state machine parameterized by [`YamlBackend`].

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::{vec, vec::Vec};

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
    alias_bytes, anchor_bytes, document_nodes, document_value_node, entry_key_node,
    entry_value_node, node_anchor_token, node_base_indent_col, node_tag_token,
    scalar_payload_token, token_style,
};
use crate::model::columnar::hash::{hash_bytes, mix64};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::record_token_comments_to_facts;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaPiece, node_flags as NF, token_flags as TF,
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
            if tag_handles.insert(handle, pfx).is_some() {
                return Err(EE::SyntaxError);
            }
        }
    }
    let mut backend = CstBackend {
        tree,
        root_val,
        facts: TreeFacts::with_seed(tree.index_seed()),
        prov: Vec::with_capacity(tree.nodes().len()),
        anchor_timeline: None,
        tag_handles,
    };
    backend.record_child_token_comments(doc_nid, 0);
    if doc_index + 1 == docs.len()
        && let Some(eof) = tree
            .last_child_token(tree.root())
            .filter(|&t| tree.is_tok_kind(t, TK::EOF))
    {
        backend.record_token_comments(eof, 0);
    }
    let (sink, mut backend) = Projector::new(
        backend,
        TapeSink::new(tree.source().as_bytes()),
        dup_policy,
        limits,
    )
    .run()?;
    let root_close = tree
        .last_token(root_val)
        .and_then(|t| tree.token(t))
        .map_or(tree.source().len() as u64, |t| t.span.end() as u64);
    let tape = sink
        .finish(root_close)
        .map_err(|_| EE::Limit(CstLimitError::NodeLimitExceeded))?;
    backend.facts.finalize();
    Ok((
        tape,
        (!backend.facts.is_empty()).then_some(backend.facts),
        backend.prov,
    ))
}

// ---------------------------------------------------------------------------
// Shared key-dedup, scalar-decode, timeline, and budget primitives
// ---------------------------------------------------------------------------

#[inline(always)]
fn charge_budget(acc: &mut usize, add: usize, limit: usize) -> Result<(), EE> {
    let next = acc.saturating_add(add);
    (next <= limit)
        .then(|| *acc = next)
        .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))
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

fn dedup_entries<M>(
    entries: &mut [MapEntry<'_, M>],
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
        let Some(rk_i) = entries[i].rk.as_ref() else {
            continue;
        };
        let (slot_idx, prev_opt) = if use_hash {
            let idx = probe_slot(slots, rk_i, seed, |j| entries[j].rk.as_ref() == Some(rk_i));
            (idx, (slots[idx] != u32::MAX).then_some(slots[idx] as usize))
        } else {
            (
                0,
                (0..i).find(|&j| entries[j].keep && entries[j].rk.as_ref() == Some(rk_i)),
            )
        };
        match prev_opt {
            Some(prev) => match policy {
                DuplicateKeyPolicy::Refuse => return Err(EE::SyntaxError),
                DuplicateKeyPolicy::First => entries[i].keep = false,
                DuplicateKeyPolicy::Last => {
                    entries[prev].keep = false;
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
    by_name: BTreeMap<&'a [u8], Vec<(u32, u32)>>,
}

impl<'a> AnchorTimeline<'a> {
    #[inline]
    fn latest_before(&self, name: &[u8], before_pos: u32) -> Option<u32> {
        let list = self.by_name.get(name)?;
        let idx = list.partition_point(|&(p, _)| p < before_pos);
        idx.checked_sub(1).map(|i| list[i].1)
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
// Unified zero-cost YAML projector core
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProjKind {
    Scalar,
    Alias,
    Seq,
    Map,
}

#[derive(Debug, Clone, Copy)]
enum ProvCtx {
    Direct,
    Alias(u32, u32),
    Inherited(u32, u32),
}

enum RawMapEntry {
    Entry { entry: u32, key: u32, val: u32 },
    Merge { entry: u32, val: Option<u32> },
}

struct PreparedScalar<'a, M> {
    nid: u32,
    off: u64,
    raw: &'a [u8],
    style: YSS,
    val: YSV<'a>,
    meta: M,
}

enum PreparedKey<'a, M> {
    Scalar(PreparedScalar<'a, M>),
    Node(u32),
}

struct MapEntry<'a, M> {
    entry: u32,
    val: u32,
    rk: Option<RK<'a>>,
    prepared: Option<PreparedKey<'a, M>>,
    keep: bool,
}

enum EmitTask<'a, M> {
    Node(u32, NR, ProvCtx),
    PreparedKey(Option<u32>, PreparedScalar<'a, M>, ProvCtx),
    TokenComments(u32),
    RegisterAnchors(u32),
    ExpandMerge(u32, u32, u32, ProvCtx),
    PopMergeFrame,
    CloseContainer(u64, NK),
    PopAlias,
}

enum MergeTask {
    Target(u32, usize),
    PopAlias,
}

type RawScalarParts<'a, M> = (u64, &'a [u8], YSS, usize, M);

trait YamlBackend<'a>: Sized {
    type Tree: Copy;
    type ScalarMeta;
    const HAS_FACTS: bool = false;

    fn tree(&self) -> Self::Tree;
    fn hash_seed(&self) -> u64;
    fn root_node(&self) -> Result<u32, EE>;
    fn tag_handles(&self) -> &BTreeMap<&'a str, &'a str>;
    fn node_kind(tree: Self::Tree, nid: u32) -> Result<ProjKind, EE>;
    fn anchor_bytes(tree: Self::Tree, nid: u32) -> Option<&'a [u8]>;
    fn alias_name_bytes(tree: Self::Tree, nid: u32) -> Result<&'a [u8], EE>;
    fn tag_str(tree: Self::Tree, nid: u32) -> Result<Option<&'a str>, EE>;
    fn scalar_raw_len(tree: Self::Tree, nid: u32) -> usize;
    fn scalar_parts(tree: Self::Tree, nid: u32)
    -> Result<RawScalarParts<'a, Self::ScalarMeta>, EE>;
    fn map_len(tree: Self::Tree, nid: u32) -> usize;
    fn map_entry_at(tree: Self::Tree, nid: u32, idx: usize) -> Result<Option<RawMapEntry>, EE>;
    fn seq_len(tree: Self::Tree, nid: u32) -> usize;
    fn seq_item_at(tree: Self::Tree, nid: u32, idx: usize) -> Option<(Option<u32>, u32)>;
    fn visit_subtree_anchors(tree: Self::Tree, root: u32, f: impl FnMut(&'a [u8], u32));
    fn canonical_complex_key(
        tree: Self::Tree,
        nid: u32,
        max_bytes: Option<usize>,
    ) -> Result<Cow<'a, [u8]>, EE>;
    fn alias_direct_pos(&mut self, entry: u32, kn: u32) -> u32;
    fn timeline(&self) -> Option<&AnchorTimeline<'a>>;
    fn on_container_header(&mut self, nid: u32, ctx: ProvCtx) -> Result<(u64, u64), EE>;

    #[inline(always)]
    fn is_synth(_: &Self::ScalarMeta) -> bool {
        false
    }
    #[inline(always)]
    fn set_header_comment(_: &mut Self::ScalarMeta, _: Option<(usize, usize)>) {}
    #[inline(always)]
    fn merge_anchor_root(_merge_entry: u32, mv: u32) -> u32 {
        mv
    }
    #[inline(always)]
    fn push_dropped_anchors(entry: u32, val: u32, stack: &mut Vec<EmitTask<'a, Self::ScalarMeta>>) {
        stack.push(EmitTask::RegisterAnchors(entry));
        stack.push(EmitTask::RegisterAnchors(val));
    }
    #[inline(always)]
    fn on_push_prov(&mut self, _: u32, _: ProvCtx) -> Result<(), EE> {
        Ok(())
    }
    #[inline(always)]
    fn on_scalar_emit(
        &mut self,
        _: &PreparedScalar<'a, Self::ScalarMeta>,
        _: ProvCtx,
    ) -> Result<(), EE> {
        Ok(())
    }
    #[inline(always)]
    fn on_alias_visit(&mut self, _: u32, _: usize) {}
    #[inline(always)]
    fn on_token_comments(&mut self, _: u32) {}
}

struct Projector<'a, B: YamlBackend<'a>, S: DemandSink> {
    backend: B,
    sink: S,
    regs: S::Regs,
    anchors: BTreeMap<&'a [u8], u32>,
    dup_policy: DuplicateKeyPolicy,
    limits: YamlProjectionLimits,
    hash_seed: u64,
    depth: usize,
    expanding: Vec<u32>,
    expanded_nodes: usize,
    expanded_bytes: usize,
    expanded_tag_bytes: usize,
    merge_frames: Vec<(KeySet<'a>, KeySet<'a>)>,
    scratch_direct: Vec<MapEntry<'a, B::ScalarMeta>>,
    scratch_hash_slots: Vec<u32>,
    scratch_merge_out: Vec<MapEntry<'a, B::ScalarMeta>>,
    scratch_merge_local: Vec<MapEntry<'a, B::ScalarMeta>>,
    scratch_merge_stack: Vec<MergeTask>,
}

impl<'a, B: YamlBackend<'a>, S: DemandSink> Projector<'a, B, S> {
    fn new(
        backend: B,
        mut sink: S,
        dup_policy: DuplicateKeyPolicy,
        limits: YamlProjectionLimits,
    ) -> Self {
        let (regs, hash_seed) = (sink.init_regs(), backend.hash_seed());
        Self {
            backend,
            sink,
            regs,
            anchors: BTreeMap::new(),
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

    #[inline(always)]
    fn emit_open(&mut self, nid: u32, lo: u64, kind: NK, ctx: ProvCtx) -> Result<(), EE> {
        self.backend.on_push_prov(nid, ctx)?;
        let open = self.sink.on_open(self.regs, lo, kind, NR::Value);
        self.check_act(open)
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

    #[inline(always)]
    fn register_anchor_of(&mut self, nid: u32) {
        if let Some(name) = B::anchor_bytes(self.backend.tree(), nid) {
            self.anchors.insert(name, nid);
        }
    }

    fn register_subtree_anchors(&mut self, root: u32) {
        B::visit_subtree_anchors(self.backend.tree(), root, |name, nid| {
            self.anchors.insert(name, nid);
        });
    }

    fn resolve_tag(&mut self, nid: u32) -> Result<Option<Cow<'a, str>>, EE> {
        let Some(raw) = B::tag_str(self.backend.tree(), nid)? else {
            return Ok(None);
        };
        resolve_fast_tag(
            raw,
            self.backend.tag_handles(),
            &mut self.expanded_tag_bytes,
            self.limits.max_expanded_tag_bytes,
        )
        .map(Some)
    }

    fn lookup_anchor_at(
        &self,
        alias_nid: u32,
        direct_pos: Option<u32>,
    ) -> Result<(&'a [u8], u32), EE> {
        let name = B::alias_name_bytes(self.backend.tree(), alias_nid)?;
        let target = if let Some(pos) = direct_pos {
            self.backend
                .timeline()
                .and_then(|tl| tl.latest_before(name, pos))
                .ok_or(EE::SyntaxError)?
        } else {
            self.anchors.get(name).copied().ok_or(EE::SyntaxError)?
        };
        Ok((name, target))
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

    fn prepare_scalar(&mut self, nid: u32) -> Result<PreparedScalar<'a, B::ScalarMeta>, EE> {
        let (off, raw, style, parent_indent, mut meta) = B::scalar_parts(self.backend.tree(), nid)?;
        let (decoded, header_comment) = decode_scalar_token_cow(raw, style, parent_indent)?;
        let tag = self.resolve_tag(nid)?;
        let val = resolve_yaml_scalar(decoded, style, tag.as_deref())?;
        B::set_header_comment(&mut meta, header_comment);
        Ok(PreparedScalar {
            nid,
            off,
            raw,
            style,
            val,
            meta,
        })
    }

    fn prepare_key_scalar(
        &mut self,
        nid: u32,
        charge: bool,
    ) -> Result<(RK<'a>, PreparedScalar<'a, B::ScalarMeta>), EE> {
        if charge {
            self.charge_expansion_bytes(B::scalar_raw_len(self.backend.tree(), nid))?;
        }
        let sc = self.prepare_scalar(nid)?;
        let rk = RK::from_scalar(&sc.val);
        if charge {
            let dec_len = rk_byte_len(&rk);
            if dec_len > sc.raw.len() {
                self.charge_expansion_bytes(dec_len - sc.raw.len())?;
            }
        }
        Ok((rk, sc))
    }

    fn emit_prepared_scalar(
        &mut self,
        sc: PreparedScalar<'a, B::ScalarMeta>,
        role: NR,
        ctx: ProvCtx,
    ) -> Result<(), EE> {
        if matches!(ctx, ProvCtx::Direct) {
            self.register_anchor_of(sc.nid);
        } else {
            self.charge_expansion_bytes(sc.raw.len())?;
        }
        self.backend.on_scalar_emit(&sc, ctx)?;
        let synth = B::is_synth(&sc.meta);
        match sc.val {
            YSV::Null => self.emit_atom(
                !synth,
                sc.off,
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
                self.emit_atom(!synth, sc.off, if synth { lit } else { sc.raw }, k, role, 0)
            }
            YSV::Int(dec, _) => {
                let dec_b = dec.as_ref();
                let fl = if dec_b.strip_prefix(b"-").unwrap_or(dec_b).len() <= 18 {
                    tape_flags::INT_FAST
                } else {
                    0
                };
                self.emit_atom(
                    !synth && dec_b == sc.raw,
                    sc.off,
                    dec_b,
                    NK::Number,
                    role,
                    fl,
                )
            }
            YSV::Float(dec) => self.emit_atom(
                !synth && dec.as_ref() == sc.raw,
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
                    !synth && sc.style == YSS::Plain && slice == sc.raw,
                    sc.off,
                    slice,
                    NK::String,
                    role,
                    fl,
                )
            }
        }
    }

    fn emit_complex_key(&mut self, nid: u32, ctx: ProvCtx) -> Result<(), EE> {
        self.resolve_tag(nid)?;
        let is_direct = matches!(ctx, ProvCtx::Direct);
        if is_direct {
            self.register_subtree_anchors(nid);
        }
        let budget = (!is_direct).then(|| {
            self.limits
                .max_alias_bytes
                .saturating_sub(self.expanded_bytes)
        });
        let repr = B::canonical_complex_key(self.backend.tree(), nid, budget)?;
        if !is_direct {
            self.charge_expansion_bytes(repr.len())?;
        }
        self.backend.on_push_prov(nid, ctx)?;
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

    fn resolve_key_prepared(
        &mut self,
        key_nid: u32,
        expanded: bool,
        direct_pos: Option<u32>,
    ) -> Result<(RK<'a>, PreparedKey<'a, B::ScalarMeta>), EE> {
        let tree = self.backend.tree();
        if B::node_kind(tree, key_nid)? == ProjKind::Scalar {
            let (rk, sc) = self.prepare_key_scalar(key_nid, expanded)?;
            return Ok((rk, PreparedKey::Scalar(sc)));
        }
        let (mut cur, saved_exp_len, mut via_alias) = (key_nid, self.expanding.len(), false);
        let res = (|| -> Result<RK<'a>, EE> {
            loop {
                let charge = expanded || via_alias;
                match B::node_kind(tree, cur)? {
                    ProjKind::Scalar => return Ok(self.prepare_key_scalar(cur, charge)?.0),
                    ProjKind::Alias => {
                        self.charge_expansion_node(0)?;
                        let (_, target) = self.lookup_anchor_at(cur, direct_pos)?;
                        self.push_alias_target(target)?;
                        via_alias = true;
                        cur = target;
                    }
                    ProjKind::Seq | ProjKind::Map => {
                        let budget = charge.then(|| {
                            self.limits
                                .max_alias_bytes
                                .saturating_sub(self.expanded_bytes)
                        });
                        let repr = B::canonical_complex_key(tree, cur, budget)?;
                        if charge {
                            self.charge_expansion_bytes(repr.len())?;
                        }
                        return Ok(RK::Complex(repr.into_owned()));
                    }
                }
            }
        })();
        self.expanding.truncate(saved_exp_len);
        Ok((res?, PreparedKey::Node(key_nid)))
    }

    #[inline(always)]
    fn push_prepared_entry(
        stack: &mut Vec<EmitTask<'a, B::ScalarMeta>>,
        comment_nid: Option<u32>,
        prepared: PreparedKey<'a, B::ScalarMeta>,
        vn: u32,
        ctx: ProvCtx,
    ) {
        match prepared {
            PreparedKey::Scalar(key) => stack.push(EmitTask::PreparedKey(comment_nid, key, ctx)),
            PreparedKey::Node(kn) => {
                if B::HAS_FACTS
                    && let Some(cn) = comment_nid
                {
                    stack.push(EmitTask::TokenComments(cn));
                }
                stack.push(EmitTask::Node(kn, NR::Key, ctx));
            }
        }
        stack.push(EmitTask::Node(vn, NR::Value, ctx));
    }

    fn push_mapping_tasks(
        &mut self,
        nid: u32,
        ctx: ProvCtx,
        stack: &mut Vec<EmitTask<'a, B::ScalarMeta>>,
    ) -> Result<(), EE> {
        let is_direct = matches!(ctx, ProvCtx::Direct);
        self.resolve_tag(nid)?;
        if is_direct {
            self.register_anchor_of(nid);
        }
        let (lo, close_off) = self.backend.on_container_header(nid, ctx)?;
        let mut direct = core::mem::take(&mut self.scratch_direct);
        let mut slots = core::mem::take(&mut self.scratch_hash_slots);
        direct.clear();

        let tree = self.backend.tree();
        let res: Result<(), EE> = (|| {
            let mut has_any_merge = false;
            for idx in 0..B::map_len(tree, nid) {
                let Some(item) = B::map_entry_at(tree, nid, idx)? else {
                    continue;
                };
                match item {
                    RawMapEntry::Merge { entry, val } => {
                        has_any_merge = true;
                        direct.push(MapEntry {
                            entry,
                            val: val.ok_or(EE::InvalidTarget)?,
                            rk: None,
                            prepared: None,
                            keep: true,
                        });
                    }
                    RawMapEntry::Entry { entry, key, val } => {
                        let direct_pos = (is_direct && B::node_kind(tree, key)? == ProjKind::Alias)
                            .then(|| self.backend.alias_direct_pos(entry, key));
                        let (rk, prepared) =
                            self.resolve_key_prepared(key, !is_direct, direct_pos)?;
                        direct.push(MapEntry {
                            entry,
                            val,
                            rk: Some(rk),
                            prepared: Some(prepared),
                            keep: true,
                        });
                    }
                }
            }
            let seed = self.hash_seed;
            dedup_entries(&mut direct, self.dup_policy, seed, &mut slots)?;
            self.emit_open(nid, lo, NK::Object, ctx)?;
            stack.push(EmitTask::CloseContainer(close_off, NK::Object));
            if has_any_merge {
                let mut direct_keys = KeySet::new();
                for entry in direct.iter_mut() {
                    if entry.keep
                        && let Some(rk) = entry.rk.take()
                    {
                        direct_keys.insert(rk, seed);
                    }
                }
                self.merge_frames.push((direct_keys, KeySet::new()));
                stack.push(EmitTask::PopMergeFrame);
            }
            let mark = stack.len();
            for entry in &mut direct {
                if !entry.keep {
                    if is_direct {
                        B::push_dropped_anchors(entry.entry, entry.val, stack);
                    } else {
                        self.charge_expansion_node(0)?;
                    }
                    continue;
                }
                if let Some(prepared) = entry.prepared.take() {
                    let cn = B::HAS_FACTS.then_some(entry.entry);
                    Self::push_prepared_entry(stack, cn, prepared, entry.val, ctx);
                } else {
                    stack.push(EmitTask::ExpandMerge(nid, entry.entry, entry.val, ctx));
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
        out: &mut Vec<MapEntry<'a, B::ScalarMeta>>,
    ) -> Result<(), EE> {
        let mut stack = core::mem::take(&mut self.scratch_merge_stack);
        let mut local = core::mem::take(&mut self.scratch_merge_local);
        let mut slots = core::mem::take(&mut self.scratch_hash_slots);
        stack.clear();
        stack.push(MergeTask::Target(root_target, 0));
        let (max_merge_depth, saved_exp) =
            (self.limits.max_alias_depth.max(1), self.expanding.len());
        let tree = self.backend.tree();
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
                        match B::node_kind(tree, target)? {
                            ProjKind::Alias => {
                                let (_, anchor) = self.lookup_anchor_at(target, None)?;
                                self.push_alias_target(anchor)?;
                                stack.push(MergeTask::PopAlias);
                                stack.push(MergeTask::Target(anchor, mdepth + 1));
                            }
                            ProjKind::Map => {
                                local.clear();
                                let nested_mark = stack.len();
                                for idx in 0..B::map_len(tree, target) {
                                    let Some(item) = B::map_entry_at(tree, target, idx)? else {
                                        continue;
                                    };
                                    self.charge_expansion_node(0)?;
                                    match item {
                                        RawMapEntry::Entry { entry, key, val } => {
                                            let (rk, prepared) =
                                                self.resolve_key_prepared(key, true, None)?;
                                            local.push(MapEntry {
                                                entry,
                                                val,
                                                rk: Some(rk),
                                                prepared: Some(prepared),
                                                keep: true,
                                            });
                                        }
                                        RawMapEntry::Merge { val, .. } => {
                                            if let Some(mv) = val {
                                                stack.push(MergeTask::Target(mv, mdepth + 1));
                                            }
                                        }
                                    }
                                }
                                stack[nested_mark..].reverse();
                                dedup_entries(
                                    &mut local,
                                    self.dup_policy,
                                    self.hash_seed,
                                    &mut slots,
                                )?;
                                out.extend(local.drain(..).filter(|e| e.keep));
                            }
                            ProjKind::Seq => {
                                let mark = stack.len();
                                for idx in 0..B::seq_len(tree, target) {
                                    let Some((vn, _)) = B::seq_item_at(tree, target, idx) else {
                                        continue;
                                    };
                                    let elem = vn.ok_or(EE::InvalidTarget)?;
                                    if !matches!(
                                        B::node_kind(tree, elem)?,
                                        ProjKind::Alias | ProjKind::Map
                                    ) {
                                        return Err(EE::SyntaxError);
                                    }
                                    stack.push(MergeTask::Target(elem, mdepth + 1));
                                }
                                stack[mark..].reverse();
                            }
                            ProjKind::Scalar => return Err(EE::SyntaxError),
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

    fn run(mut self) -> Result<(S, B), EE> {
        let root = self.backend.root_node()?;
        let tree = self.backend.tree();
        let mut stack: Vec<EmitTask<'a, B::ScalarMeta>> = Vec::with_capacity(64);
        stack.push(EmitTask::Node(root, NR::Value, ProvCtx::Direct));
        while let Some(task) = stack.pop() {
            match task {
                EmitTask::PopAlias => {
                    self.expanding.pop();
                }
                EmitTask::PopMergeFrame => {
                    self.merge_frames.pop();
                }
                EmitTask::RegisterAnchors(nid) => self.register_subtree_anchors(nid),
                EmitTask::TokenComments(nid) => self.backend.on_token_comments(nid),
                EmitTask::CloseContainer(close_off, kind) => {
                    let close = self.sink.on_close(self.regs, close_off, kind);
                    self.check_act(close)?;
                    self.depth -= 1;
                }
                EmitTask::ExpandMerge(target_map, merge_entry, mv, ctx) => {
                    let mut merge_out = core::mem::take(&mut self.scratch_merge_out);
                    merge_out.clear();
                    let res = self.collect_merge_entries(mv, &mut merge_out);
                    if res.is_ok() {
                        if matches!(ctx, ProvCtx::Direct) {
                            self.register_subtree_anchors(B::merge_anchor_root(merge_entry, mv));
                        }
                        let (mark, seed) = (stack.len(), self.hash_seed);
                        let (direct_keys, merged_seen) =
                            self.merge_frames.last_mut().ok_or(EE::InvalidTarget)?;
                        for entry in merge_out.drain(..) {
                            let (Some(rk), Some(prepared)) = (entry.rk, entry.prepared) else {
                                continue;
                            };
                            if direct_keys.contains(&rk, seed) || !merged_seen.insert(rk, seed) {
                                continue;
                            }
                            let inh = match ctx {
                                ProvCtx::Direct => ProvCtx::Inherited(target_map, entry.entry),
                                other => other,
                            };
                            Self::push_prepared_entry(&mut stack, None, prepared, entry.val, inh);
                        }
                        stack[mark..].reverse();
                    }
                    merge_out.clear();
                    self.scratch_merge_out = merge_out;
                    res?;
                }
                EmitTask::PreparedKey(cn, key, ctx) => {
                    if B::HAS_FACTS
                        && let Some(nid) = cn
                    {
                        self.backend.on_token_comments(nid);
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
                    match B::node_kind(tree, nid)? {
                        ProjKind::Scalar => {
                            let sc = self.prepare_scalar(nid)?;
                            self.emit_prepared_scalar(sc, role, ctx)?;
                        }
                        ProjKind::Alias => {
                            let (name, target) = self.lookup_anchor_at(nid, None)?;
                            let name_len = name.len();
                            self.push_alias_target(target)?;
                            self.backend.on_alias_visit(nid, name_len);
                            stack.push(EmitTask::PopAlias);
                            let next_ctx = match ctx {
                                ProvCtx::Direct => ProvCtx::Alias(nid, target),
                                other => other,
                            };
                            stack.push(EmitTask::Node(target, role, next_ctx));
                        }
                        ProjKind::Seq | ProjKind::Map if role == NR::Key => {
                            self.enter_depth()?;
                            let res = self.emit_complex_key(nid, ctx);
                            self.depth -= 1;
                            res?;
                        }
                        ProjKind::Seq => {
                            self.enter_depth()?;
                            self.resolve_tag(nid)?;
                            if matches!(ctx, ProvCtx::Direct) {
                                self.register_anchor_of(nid);
                            }
                            let (lo, close_off) = self.backend.on_container_header(nid, ctx)?;
                            self.emit_open(nid, lo, NK::Array, ctx)?;
                            stack.push(EmitTask::CloseContainer(close_off, NK::Array));
                            for i in (0..B::seq_len(tree, nid)).rev() {
                                if let Some((vn, item_nid)) = B::seq_item_at(tree, nid, i) {
                                    if let Some(v) = vn {
                                        stack.push(EmitTask::Node(v, NR::Value, ctx));
                                    }
                                    if B::HAS_FACTS {
                                        stack.push(EmitTask::TokenComments(item_nid));
                                    }
                                }
                            }
                        }
                        ProjKind::Map => {
                            self.enter_depth()?;
                            self.push_mapping_tasks(nid, ctx, &mut stack)?;
                        }
                    }
                }
            }
        }
        self.sink.finish_regs(self.regs);
        Ok((self.sink, self.backend))
    }
}

// ---------------------------------------------------------------------------
// Lossless CST backend (`CstBackend`)
// ---------------------------------------------------------------------------

struct CstBackend<'a> {
    tree: &'a CstTree,
    root_val: NodeId,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    anchor_timeline: Option<AnchorTimeline<'a>>,
    tag_handles: BTreeMap<&'a str, &'a str>,
}

impl<'a> CstBackend<'a> {
    #[inline]
    fn next_idx(&self) -> u32 {
        self.prov.len() as u32
    }

    fn make_prov(nid: u32, ctx: ProvCtx) -> Result<TapeProvenance, EE> {
        Ok(match ctx {
            ProvCtx::Direct => TapeProvenance::Direct(ChildId::node(NodeId(nid))?),
            ProvCtx::Alias(site, anchor) => TapeProvenance::YamlAlias {
                alias_site: NodeId(site),
                anchor_node: NodeId(anchor),
            },
            ProvCtx::Inherited(map, src) => TapeProvenance::YamlInherited {
                target_map: NodeId(map),
                source_node: NodeId(src),
            },
        })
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

    fn record_decorations(&mut self, nid: NodeId, tape_idx: u32, is_direct: bool) {
        if is_direct && let Some(at) = node_anchor_token(self.tree, nid) {
            let raw = self.tree.token_bytes(at);
            let name = raw.strip_prefix(b"&").unwrap_or(raw);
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
}

impl<'a> YamlBackend<'a> for CstBackend<'a> {
    type Tree = &'a CstTree;
    type ScalarMeta = (TokenId, bool, Option<(usize, usize)>);
    const HAS_FACTS: bool = true;

    #[inline]
    fn tree(&self) -> Self::Tree {
        self.tree
    }
    #[inline]
    fn hash_seed(&self) -> u64 {
        mix64(self.tree.index_seed() ^ (self.tree.source().len() as u64))
    }
    #[inline]
    fn root_node(&self) -> Result<u32, EE> {
        Ok(self.root_val.0)
    }
    #[inline]
    fn tag_handles(&self) -> &BTreeMap<&'a str, &'a str> {
        &self.tag_handles
    }

    fn node_kind(tree: Self::Tree, nid: u32) -> Result<ProjKind, EE> {
        match tree.kind_of(NodeId(nid)).ok_or(EE::InvalidTarget)? {
            SK::SCALAR => Ok(ProjKind::Scalar),
            SK::YAML_ALIAS => Ok(ProjKind::Alias),
            SK::SEQUENCE => Ok(ProjKind::Seq),
            SK::MAPPING => Ok(ProjKind::Map),
            _ => Err(EE::InvalidTarget),
        }
    }

    #[inline]
    fn anchor_bytes(tree: Self::Tree, nid: u32) -> Option<&'a [u8]> {
        anchor_bytes(tree, NodeId(nid))
    }

    #[inline]
    fn alias_name_bytes(tree: Self::Tree, nid: u32) -> Result<&'a [u8], EE> {
        let _ = tree.first_token(NodeId(nid)).ok_or(EE::InvalidTarget)?;
        alias_bytes(tree, NodeId(nid)).ok_or(EE::SyntaxError)
    }

    fn tag_str(tree: Self::Tree, nid: u32) -> Result<Option<&'a str>, EE> {
        let Some(tt) = node_tag_token(tree, NodeId(nid)) else {
            return Ok(None);
        };
        core::str::from_utf8(tree.token_bytes(tt))
            .map(Some)
            .map_err(|_| EE::SyntaxError)
    }

    fn scalar_raw_len(tree: Self::Tree, nid: u32) -> usize {
        scalar_payload_token(tree, NodeId(nid)).map_or(0, |(_, t)| tree.token_bytes(t).len())
    }

    fn scalar_parts(
        tree: Self::Tree,
        nid: u32,
    ) -> Result<RawScalarParts<'a, Self::ScalarMeta>, EE> {
        let n = NodeId(nid);
        let (_, tid) = scalar_payload_token(tree, n).ok_or(EE::InvalidTarget)?;
        let tok = *tree.token(tid).ok_or(EE::InvalidTarget)?;
        let raw = tree.token_bytes(tid);
        let style = token_style(tree, tid);
        let parent_indent = if matches!(style, YSS::Literal | YSS::Folded) {
            let p = tree.parent_of(n);
            if tree.is_kind(p, SK::YAML_DOCUMENT) {
                0
            } else {
                node_base_indent_col(tree, p)
            }
        } else {
            0
        };
        Ok((
            u64::from(tok.span.offset()),
            raw,
            style,
            parent_indent,
            (tid, tok.span.is_synth(), None),
        ))
    }

    #[inline]
    fn is_synth(meta: &Self::ScalarMeta) -> bool {
        meta.1
    }
    #[inline]
    fn set_header_comment(meta: &mut Self::ScalarMeta, hc: Option<(usize, usize)>) {
        meta.2 = hc;
    }
    #[inline]
    fn merge_anchor_root(merge_entry: u32, _: u32) -> u32 {
        merge_entry
    }
    #[inline]
    fn push_dropped_anchors(entry: u32, _: u32, stack: &mut Vec<EmitTask<'a, Self::ScalarMeta>>) {
        stack.push(EmitTask::RegisterAnchors(entry));
    }

    #[inline]
    fn map_len(tree: Self::Tree, nid: u32) -> usize {
        tree.children_of(NodeId(nid)).len()
    }

    fn map_entry_at(tree: Self::Tree, nid: u32, idx: usize) -> Result<Option<RawMapEntry>, EE> {
        let Some(en) = tree.children_of(NodeId(nid))[idx].as_node() else {
            return Ok(None);
        };
        match tree.kind_of(en) {
            Some(SK::YAML_MERGE_KEY) => Ok(Some(RawMapEntry::Merge {
                entry: en.0,
                val: entry_value_node(tree, en).map(|v| v.0),
            })),
            Some(SK::ENTRY) => Ok(Some(RawMapEntry::Entry {
                entry: en.0,
                key: entry_key_node(tree, en).ok_or(EE::InvalidTarget)?.0,
                val: entry_value_node(tree, en).ok_or(EE::InvalidTarget)?.0,
            })),
            _ => Ok(None),
        }
    }

    #[inline]
    fn seq_len(tree: Self::Tree, nid: u32) -> usize {
        tree.children_of(NodeId(nid)).len()
    }

    fn seq_item_at(tree: Self::Tree, nid: u32, idx: usize) -> Option<(Option<u32>, u32)> {
        let item = tree.children_of(NodeId(nid))[idx]
            .as_node()
            .filter(|&n| tree.is_kind(n, SK::ITEM))?;
        Some((entry_value_node(tree, item).map(|v| v.0), item.0))
    }

    fn visit_subtree_anchors(tree: Self::Tree, root: u32, mut f: impl FnMut(&'a [u8], u32)) {
        super::anchors::walk_preorder(tree, vec![NodeId(root)], |nid| {
            if let Some(name) = anchor_bytes(tree, nid) {
                f(name, nid.0);
            }
            true
        });
    }

    fn canonical_complex_key(
        tree: Self::Tree,
        nid: u32,
        max_bytes: Option<usize>,
    ) -> Result<Cow<'a, [u8]>, EE> {
        let n = NodeId(nid);
        if let Some(cap) = max_bytes {
            if let Some(r) = tree.clean_subtree_origin_range(n)
                && r.len() > cap
            {
                return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
            }
            let (mut total, mut stack) = (0usize, vec![ChildId::node(n)?]);
            while let Some(cid) = stack.pop() {
                if let Some(tid) = cid.as_token() {
                    let add = tree.token_bytes(tid).len()
                        + tree
                            .leading_trivia(tid)
                            .iter()
                            .map(|p| tree.trivia_bytes(*p).len())
                            .sum::<usize>()
                        + tree
                            .trailing_trivia(tid)
                            .iter()
                            .map(|p| tree.trivia_bytes(*p).len())
                            .sum::<usize>();
                    total = total.saturating_add(add);
                    if total > cap {
                        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
                    }
                } else if let Some(cn) = cid.as_node() {
                    stack.extend(tree.children_of(cn).iter().rev().copied());
                }
            }
        }
        let mut out = Vec::new();
        tree.render_subtree_into(n, &mut out);
        Ok(Cow::Owned(
            core::str::from_utf8(&out)
                .map_err(|_| EE::SyntaxError)?
                .trim()
                .as_bytes()
                .to_vec(),
        ))
    }

    fn alias_direct_pos(&mut self, entry: u32, _: u32) -> u32 {
        let (tree, root_val) = (self.tree, self.root_val);
        let tl = self.anchor_timeline.get_or_insert_with(|| {
            let mut preorder = vec![u32::MAX; tree.nodes().len()];
            let mut by_name: BTreeMap<&'a [u8], Vec<(u32, u32)>> = BTreeMap::new();
            let mut seq = 0u32;
            super::anchors::walk_preorder(tree, vec![root_val], |nid| {
                let p = seq;
                seq = seq.saturating_add(1);
                if let Some(slot) = preorder.get_mut(nid.0 as usize) {
                    *slot = p;
                }
                if let Some(name) = anchor_bytes(tree, nid) {
                    by_name.entry(name).or_default().push((p, nid.0));
                }
                true
            });
            AnchorTimeline { preorder, by_name }
        });
        tl.preorder.get(entry as usize).copied().unwrap_or(0)
    }

    #[inline]
    fn timeline(&self) -> Option<&AnchorTimeline<'a>> {
        self.anchor_timeline.as_ref()
    }

    fn on_push_prov(&mut self, nid: u32, ctx: ProvCtx) -> Result<(), EE> {
        self.prov.push(Self::make_prov(nid, ctx)?);
        Ok(())
    }

    fn on_container_header(&mut self, nid: u32, ctx: ProvCtx) -> Result<(u64, u64), EE> {
        let (n, tape_idx) = (NodeId(nid), self.next_idx());
        let flow = self
            .tree
            .node(n)
            .ok_or(EE::InvalidTarget)?
            .has_flag(NF::FLOW);
        self.record_decorations(n, tape_idx, matches!(ctx, ProvCtx::Direct));
        self.facts
            .push(tape_idx, FK::Style(if flow { FS::Flow } else { FS::Block }));
        for &c in self.tree.children_of(n) {
            if let Some(tid) = c
                .as_token()
                .filter(|&t| self.tree.is_tok_kind(t, TK::PUNCT))
            {
                self.record_token_comments(tid, tape_idx);
            }
        }
        let lo = self
            .tree
            .first_token(n)
            .and_then(|t| self.tree.token(t))
            .map_or(0, |t| u64::from(t.span.offset()));
        let close_off = self
            .tree
            .last_token(n)
            .and_then(|t| self.tree.token(t))
            .map_or(lo, |t| t.span.end() as u64);
        Ok((lo, close_off))
    }

    fn on_scalar_emit(
        &mut self,
        sc: &PreparedScalar<'a, Self::ScalarMeta>,
        ctx: ProvCtx,
    ) -> Result<(), EE> {
        let ((tid, _, header_comment), tape_idx) = (sc.meta, self.next_idx());
        self.record_decorations(NodeId(sc.nid), tape_idx, matches!(ctx, ProvCtx::Direct));
        self.record_token_comments(tid, tape_idx);
        if let Some((lo, hi)) = header_comment
            && let Some(span) = self.token_subspan(tid, lo, hi - lo)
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
        if let YSV::Int(_, nst) = sc.val {
            match nst {
                YamlNumStyle::Hex => self.facts.push(tape_idx, FK::Style(FS::Hex)),
                YamlNumStyle::Octal => self.facts.push(tape_idx, FK::Style(FS::Octal)),
                YamlNumStyle::Decimal => {}
            }
        }
        self.prov.push(Self::make_prov(sc.nid, ctx)?);
        Ok(())
    }

    fn on_alias_visit(&mut self, alias_nid: u32, name_len: usize) {
        if let Some(tid) = self.tree.first_token(NodeId(alias_nid)) {
            self.push_tok_fact(tid, 1, name_len, self.next_idx(), FK::YamlAlias);
        }
    }

    fn on_token_comments(&mut self, nid: u32) {
        self.record_child_token_comments(NodeId(nid), self.next_idx());
    }
}

// ---------------------------------------------------------------------------
// Zero-CST YAML fast path (`TapePolicy` + `FastDoc` + `FastBackend`)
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
        let cap = (src.len() >> 4).clamp(16, 4096);
        Self {
            src,
            nodes: Vec::with_capacity(cap),
            children: Vec::with_capacity(cap),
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
        let (s, e) = self.props.get(node.prop_idx as usize)?.anchor?;
        let raw = &self.src[s as usize..e as usize];
        Some(raw.strip_prefix(b"&").unwrap_or(raw))
    }

    #[inline(always)]
    fn tag_str(&self, node: &FastNode) -> Result<Option<&'a str>, EE> {
        let Some((s, e)) = self.props.get(node.prop_idx as usize).and_then(|p| p.tag) else {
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

    #[inline(always)]
    fn root_close(&self) -> u64 {
        self.nodes
            .first()
            .map_or(self.src.len() as u64, |n| u64::from(n.end))
    }
}

struct FastDocSink<'a, 'f> {
    doc: FastDoc<'a>,
    on_doc: &'f mut dyn FnMut(&FastDoc<'a>) -> Result<bool, EE>,
}

struct TapePolicy<'a, 'f>(core::marker::PhantomData<(&'a [u8], &'f mut ())>);

impl<'a: 'f, 'f> YamlModePolicy for TapePolicy<'a, 'f> {
    const COLLECT_TRIVIA: bool = false;
    type Sink = FastDocSink<'a, 'f>;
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

struct FastBackend<'a, 'd> {
    doc: &'d FastDoc<'a>,
    anchor_timeline: Option<AnchorTimeline<'a>>,
}

impl<'a, 'd> FastBackend<'a, 'd> {
    #[inline(always)]
    const fn new(doc: &'d FastDoc<'a>) -> Self {
        Self {
            doc,
            anchor_timeline: None,
        }
    }
}

impl<'a, 'd> YamlBackend<'a> for FastBackend<'a, 'd> {
    type Tree = &'d FastDoc<'a>;
    type ScalarMeta = ();

    #[inline(always)]
    fn tree(&self) -> Self::Tree {
        self.doc
    }
    #[inline(always)]
    fn hash_seed(&self) -> u64 {
        mix64(0x9E37_79B9_7F4A_7C15 ^ (self.doc.src.len() as u64))
    }
    #[inline(always)]
    fn root_node(&self) -> Result<u32, EE> {
        (!self.doc.nodes.is_empty())
            .then_some(0)
            .ok_or(EE::InvalidTarget)
    }
    #[inline(always)]
    fn tag_handles(&self) -> &BTreeMap<&'a str, &'a str> {
        &self.doc.tag_handles
    }
    #[inline(always)]
    fn node_kind(doc: Self::Tree, nid: u32) -> Result<ProjKind, EE> {
        Ok(match doc.nodes[nid as usize].kind {
            FastKind::Alias => ProjKind::Alias,
            FastKind::Seq => ProjKind::Seq,
            FastKind::Map => ProjKind::Map,
            _ => ProjKind::Scalar,
        })
    }
    #[inline(always)]
    fn anchor_bytes(doc: Self::Tree, nid: u32) -> Option<&'a [u8]> {
        doc.anchor_bytes(&doc.nodes[nid as usize])
    }
    #[inline(always)]
    fn alias_name_bytes(doc: Self::Tree, nid: u32) -> Result<&'a [u8], EE> {
        let n = &doc.nodes[nid as usize];
        doc.src[n.start as usize..n.end as usize]
            .strip_prefix(b"*")
            .ok_or(EE::SyntaxError)
    }
    #[inline(always)]
    fn tag_str(doc: Self::Tree, nid: u32) -> Result<Option<&'a str>, EE> {
        doc.tag_str(&doc.nodes[nid as usize])
    }
    #[inline(always)]
    fn scalar_raw_len(doc: Self::Tree, nid: u32) -> usize {
        let n = doc.nodes[nid as usize];
        if n.kind == FastKind::EmptyNull {
            0
        } else {
            (n.end - n.start) as usize
        }
    }
    #[inline(always)]
    fn scalar_parts(doc: Self::Tree, nid: u32) -> Result<RawScalarParts<'a, ()>, EE> {
        let n = doc.nodes[nid as usize];
        let style = n.kind.scalar_style().ok_or(EE::InvalidTarget)?;
        let raw = if n.kind == FastKind::EmptyNull {
            b""
        } else {
            &doc.src[n.start as usize..n.end as usize]
        };
        let parent_indent = if matches!(n.kind, FastKind::Literal | FastKind::Folded) {
            n.aux as usize
        } else {
            0
        };
        Ok((u64::from(n.start), raw, style, parent_indent, ()))
    }
    #[inline(always)]
    fn map_len(doc: Self::Tree, nid: u32) -> usize {
        (doc.nodes[nid as usize].child_len as usize) >> 1
    }
    #[inline(always)]
    fn map_entry_at(doc: Self::Tree, nid: u32, idx: usize) -> Result<Option<RawMapEntry>, EE> {
        let cs = doc.nodes[nid as usize].child_start as usize + (idx << 1);
        let (raw_k, val) = (doc.children[cs], doc.children[cs + 1]);
        Ok(Some(if (raw_k & MERGE_KEY_BIT) != 0 {
            RawMapEntry::Merge {
                entry: raw_k & !MERGE_KEY_BIT,
                val: Some(val),
            }
        } else {
            RawMapEntry::Entry {
                entry: raw_k,
                key: raw_k,
                val,
            }
        }))
    }
    #[inline(always)]
    fn seq_len(doc: Self::Tree, nid: u32) -> usize {
        doc.nodes[nid as usize].child_len as usize
    }
    #[inline(always)]
    fn seq_item_at(doc: Self::Tree, nid: u32, idx: usize) -> Option<(Option<u32>, u32)> {
        let cs = doc.nodes[nid as usize].child_start as usize;
        Some((Some(doc.children[cs + idx]), 0))
    }
    fn visit_subtree_anchors(doc: Self::Tree, root: u32, mut f: impl FnMut(&'a [u8], u32)) {
        let mut stack = vec![root];
        while let Some(nid) = stack.pop() {
            let node = &doc.nodes[nid as usize];
            if let Some(name) = doc.anchor_bytes(node) {
                f(name, nid);
            }
            if matches!(node.kind, FastKind::Seq | FastKind::Map) {
                for &c in doc.children_of(node).iter().rev() {
                    stack.push(c & !MERGE_KEY_BIT);
                }
            }
        }
    }
    fn canonical_complex_key(
        doc: Self::Tree,
        nid: u32,
        max_bytes: Option<usize>,
    ) -> Result<Cow<'a, [u8]>, EE> {
        let n = doc.nodes[nid as usize];
        let slice = &doc.src[n.start as usize..n.end as usize];
        if let Some(cap) = max_bytes
            && slice.len() > cap
        {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(Cow::Borrowed(
            core::str::from_utf8(slice)
                .map_err(|_| EE::SyntaxError)?
                .trim()
                .as_bytes(),
        ))
    }
    fn alias_direct_pos(&mut self, _: u32, kn: u32) -> u32 {
        let doc = self.doc;
        let _ = self.anchor_timeline.get_or_insert_with(|| {
            let mut by_name: BTreeMap<&'a [u8], Vec<(u32, u32)>> = BTreeMap::new();
            for (i, node) in doc.nodes.iter().enumerate() {
                if let Some(name) = doc.anchor_bytes(node) {
                    by_name.entry(name).or_default().push((i as u32, i as u32));
                }
            }
            AnchorTimeline {
                preorder: Vec::new(),
                by_name,
            }
        });
        kn
    }
    #[inline(always)]
    fn timeline(&self) -> Option<&AnchorTimeline<'a>> {
        self.anchor_timeline.as_ref()
    }
    #[inline(always)]
    fn on_container_header(&mut self, nid: u32, _: ProvCtx) -> Result<(u64, u64), EE> {
        let n = self.doc.nodes[nid as usize];
        Ok((u64::from(n.start), u64::from(n.end)))
    }
}

fn parse_fast_yaml_docs<'a>(
    src: &'a [u8],
    max_depth: usize,
    mut on_doc: impl FnMut(&FastDoc<'a>, YamlProjectionLimits) -> Result<bool, EE>,
) -> Result<(), EE> {
    parse_fast_yaml_docs_dyn(src, max_depth, &mut on_doc)
}

#[inline(never)]
fn parse_fast_yaml_docs_dyn<'a>(
    src: &'a [u8],
    max_depth: usize,
    on_doc: &mut dyn FnMut(&FastDoc<'a>, YamlProjectionLimits) -> Result<bool, EE>,
) -> Result<(), EE> {
    check_yaml_input_bytes(src)?;
    let limits = YamlProjectionLimits {
        max_depth,
        ..YamlProjectionLimits::for_source_len(src.len())
    };
    let mut cb = |doc: &FastDoc<'a>| on_doc(doc, limits);
    let sink = FastDocSink {
        doc: FastDoc::new(src),
        on_doc: &mut cb,
    };
    let _ = parse_yaml_with_policy::<TapePolicy<'a, '_>>(sink, max_depth)?;
    Ok(())
}

pub(super) fn validate_yaml_docs_fast(
    src: &[u8],
    max_depth: usize,
    dup_policy: DuplicateKeyPolicy,
) -> Result<(), EE> {
    parse_fast_yaml_docs(src, max_depth, |doc, limits| {
        let _ = Projector::new(FastBackend::new(doc), ValidateSink, dup_policy, limits).run()?;
        Ok(true)
    })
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
    let mut first_tape: Option<TreeTape<'a>> = None;
    parse_fast_yaml_docs(src, max_depth, |doc, limits| {
        if first_tape.is_none() {
            let ts = TapeSink::with_capacity(doc.src, doc.nodes.len());
            let (ts, _) = Projector::new(FastBackend::new(doc), ts, dup_policy, limits).run()?;
            let tape = ts
                .finish(doc.root_close())
                .map_err(|_| EE::Limit(CstLimitError::NodeLimitExceeded))?;
            first_tape = Some(tape);
        } else {
            let _ =
                Projector::new(FastBackend::new(doc), ValidateSink, dup_policy, limits).run()?;
        }
        Ok(true)
    })?;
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
    let mut reusable_sink = Some(TapeSink::with_capacity(src, (src.len() >> 4).min(256)));
    let mut user_err: Option<E> = None;
    let parse_res = parse_fast_yaml_docs(src, max_depth, |doc, limits| {
        let mut ts = reusable_sink.take().unwrap();
        ts.reset();
        let (mut ts, _) = Projector::new(FastBackend::new(doc), ts, dup_policy, limits).run()?;
        let res = {
            let tape = ts
                .finish_in_place(doc.root_close())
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
    });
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
