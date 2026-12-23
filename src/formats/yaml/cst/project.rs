//! YAML 1.2 `TreeTape`, `TreeFacts`, and `TapeProvenance` projector with alias/merge-key
//! resolution, cycle detection, byte-weighted expansion budget, recursion depth cap, and
//! configurable duplicate-key policies.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::parse::{MAX_TAG_HANDLES_PER_DOC, MAX_TAG_PREFIX_BYTES, is_valid_tag_handle};
use super::scalar::{
    DecodedBlockScalar, ResolvedKey, YamlNumStyle, YamlScalarStyle, YamlScalarValue,
    decode_block_scalar, decode_double_quoted, decode_plain_scalar, decode_single_quoted,
    resolve_yaml_scalar,
};
use super::{
    detect_token_style, document_nodes, document_value_node, entry_key_node, entry_value_node,
    node_anchor_token, node_base_indent_col, node_tag_token, scalar_payload_token,
};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, node_flags};
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};
use crate::model::facts::{FactKind, FactSpan, FactStyle, TreeFacts};
use crate::model::{
    DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, TreeTape, node_flags as tape_flags,
};

const MAX_PROJECTION_DEPTH: usize = 256;
const MAX_ALIAS_DEPTH: usize = 64;
const MAX_ALIAS_EXPANSION_NODES: usize = 65_536;
const BASE_ALIAS_BYTES: usize = 16 * 1024 * 1024;
const MAX_INPUT_FOR_ALIAS_BUDGET: usize = 32 * 1024 * 1024;
const NODE_COST_BYTES: usize = 256;
const MAX_EXPANDED_TAG_BYTES: usize = 16 * 1024 * 1024;

/// Resource caps enforced during YAML CST-to-`TreeTape` projection to neutralize alias bombs,
/// merge-key DAG amplification, deep alias chains, and `%TAG` expansion bombs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YamlProjectionLimits {
    /// Maximum total structural/alias/merge recursion depth.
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
    let mut proj = YamlProjector {
        tree,
        sink,
        regs,
        facts: TreeFacts::new(),
        prov: Vec::new(),
        anchors: BTreeMap::new(),
        tag_handles,
        dup_policy,
        limits,
        depth: 0,
        expanding: Vec::new(),
        expanded_nodes: 0,
        expanded_bytes: 0,
        expanded_tag_bytes: 0,
    };
    proj.record_doc_outer_comments(doc_nid, is_last_doc);
    proj.emit_node(root_val, NodeRole::Value, ProvCtx::Direct)?;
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

struct YamlProjector<'a> {
    tree: &'a CstTree,
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    anchors: BTreeMap<Vec<u8>, NodeId>,
    tag_handles: BTreeMap<String, String>,
    dup_policy: DuplicateKeyPolicy,
    limits: YamlProjectionLimits,
    depth: usize,
    expanding: Vec<NodeId>,
    expanded_nodes: usize,
    expanded_bytes: usize,
    expanded_tag_bytes: usize,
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

    fn record_token_comments(&mut self, tid: TokenId, tape_idx: u32) {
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
                self.anchors.insert(name.to_vec(), nid);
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
            self.anchors.insert(name.to_vec(), nid);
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

    fn resolve_tag_str(&mut self, nid: NodeId) -> Result<Option<String>, EditError> {
        let Some(tt) = node_tag_token(self.tree, nid) else {
            return Ok(None);
        };
        let raw =
            core::str::from_utf8(self.tree.token_bytes(tt)).map_err(|_| EditError::SyntaxError)?;
        if let Some(inner) = raw.strip_prefix("!<").and_then(|s| s.strip_suffix('>')) {
            self.charge_tag_bytes(inner.len())?;
            return Ok(Some(String::from(inner)));
        }
        if raw == "!" {
            self.charge_tag_bytes(1)?;
            return Ok(Some(String::from(raw)));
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
                return Ok(Some(full));
            }
            if handle == "!!" {
                self.charge_tag_bytes(raw.len())?;
                return Ok(Some(String::from(raw)));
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
            return Ok(Some(full));
        }
        self.charge_tag_bytes(raw.len())?;
        Ok(Some(String::from(raw)))
    }

    fn lookup_anchor(&self, alias_nid: NodeId) -> Result<(TokenId, &[u8], NodeId), EditError> {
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

    fn emit_node(&mut self, nid: NodeId, role: NodeRole, ctx: ProvCtx) -> Result<(), EditError> {
        self.enter_depth()?;
        let res = self.emit_node_inner(nid, role, ctx);
        self.depth -= 1;
        res
    }

    fn emit_node_inner(
        &mut self,
        nid: NodeId,
        role: NodeRole,
        ctx: ProvCtx,
    ) -> Result<(), EditError> {
        self.bump_budget(ctx)?;
        match self
            .tree
            .node(nid)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind()
        {
            SyntaxKind::SCALAR => self.emit_scalar(nid, role, ctx),
            SyntaxKind::YAML_ALIAS => self.emit_alias(nid, role),
            SyntaxKind::SEQUENCE | SyntaxKind::MAPPING if role == NodeRole::Key => {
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
                let res = self.sink.on_scalar_bytes(
                    self.regs,
                    &repr,
                    NodeKind::String,
                    NodeRole::Key,
                    fl,
                );
                self.check_act(res)
            }
            SyntaxKind::SEQUENCE => self.emit_sequence(nid, ctx),
            SyntaxKind::MAPPING => self.emit_mapping(nid, ctx),
            _ => Err(EditError::InvalidTarget),
        }
    }

    fn emit_alias(&mut self, alias_nid: NodeId, role: NodeRole) -> Result<(), EditError> {
        let (tid, name, target) = self.lookup_anchor(alias_nid)?;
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
        let res = self.emit_node(
            target,
            role,
            ProvCtx::Alias {
                alias_site: alias_nid,
                anchor_node: target,
            },
        );
        self.expanding.pop();
        res
    }

    fn emit_scalar(&mut self, nid: NodeId, role: NodeRole, ctx: ProvCtx) -> Result<(), EditError> {
        let tape_idx = self.next_idx();
        self.record_decorations(nid, tape_idx, matches!(ctx, ProvCtx::Direct));
        let (_, tid) = scalar_payload_token(self.tree, nid).ok_or(EditError::InvalidTarget)?;
        let tok = *self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let raw = self.tree.token_bytes(tid);
        if !matches!(ctx, ProvCtx::Direct) {
            self.charge_expansion_bytes(raw.len())?;
        }
        self.record_token_comments(tid, tape_idx);

        let style = detect_token_style(&tok, Some(raw)).unwrap_or(YamlScalarStyle::Plain);
        let DecodedBlockScalar {
            bytes: decoded,
            header_comment,
        } = decode_scalar_token(raw, style, scalar_parent_indent(self.tree, nid))?;
        if let Some((lo, hi)) = header_comment
            && let Some(span) = self.token_subspan(tid, lo, hi - lo)
        {
            self.facts.push(tape_idx, FactKind::Comment(span));
        }
        if style != YamlScalarStyle::Plain {
            let fs = match style {
                YamlScalarStyle::Single => FactStyle::Single,
                YamlScalarStyle::Double => FactStyle::Double,
                YamlScalarStyle::Literal => FactStyle::Literal,
                YamlScalarStyle::Folded => FactStyle::Folded,
                YamlScalarStyle::Plain => FactStyle::Plain,
            };
            self.facts.push(tape_idx, FactKind::Style(fs));
        }
        let tag = self.resolve_tag_str(nid)?;
        let val = resolve_yaml_scalar(decoded, style, tag.as_deref())?;
        self.prov.push(self.make_prov(nid, ctx)?);
        let off = u64::from(tok.span.offset());
        let res = match val {
            YamlScalarValue::Null => {
                if tok.span.is_synth() {
                    self.sink
                        .on_scalar_bytes(self.regs, b"null", NodeKind::Null, role, 0)
                } else {
                    self.sink
                        .on_scalar(self.regs, off, 0, NodeKind::Null, role, 0)
                }
            }
            YamlScalarValue::Bool(b) => {
                let kind = if b { NodeKind::True } else { NodeKind::False };
                if tok.span.is_synth() {
                    self.sink.on_scalar_bytes(
                        self.regs,
                        if b { b"true" } else { b"false" },
                        kind,
                        role,
                        0,
                    )
                } else {
                    self.sink
                        .on_scalar(self.regs, off, raw.len() as u32, kind, role, 0)
                }
            }
            YamlScalarValue::Int(dec, nst) => {
                if nst == YamlNumStyle::Hex {
                    self.facts.push(tape_idx, FactKind::Style(FactStyle::Hex));
                } else if nst == YamlNumStyle::Octal {
                    self.facts.push(tape_idx, FactKind::Style(FactStyle::Octal));
                }
                let digits = dec.strip_prefix(b"-").unwrap_or(&dec).len();
                let fl = if digits <= 18 {
                    tape_flags::INT_FAST
                } else {
                    0
                };
                if !tok.span.is_synth() && dec.as_slice() == raw {
                    self.sink.on_scalar(
                        self.regs,
                        off,
                        raw.len() as u32,
                        NodeKind::Number,
                        role,
                        fl,
                    )
                } else {
                    self.sink
                        .on_scalar_bytes(self.regs, &dec, NodeKind::Number, role, fl)
                }
            }
            YamlScalarValue::Float(dec) => {
                if !tok.span.is_synth() && dec.as_slice() == raw {
                    self.sink.on_scalar(
                        self.regs,
                        off,
                        raw.len() as u32,
                        NodeKind::Number,
                        role,
                        tape_flags::HAS_FRAC_OR_EXP,
                    )
                } else {
                    self.sink.on_scalar_bytes(
                        self.regs,
                        &dec,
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
                let fl = if bytes.is_ascii() {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                if !tok.span.is_synth()
                    && style == YamlScalarStyle::Plain
                    && bytes.as_slice() == raw
                {
                    self.sink.on_scalar(
                        self.regs,
                        off,
                        raw.len() as u32,
                        NodeKind::String,
                        role,
                        fl,
                    )
                } else {
                    self.sink
                        .on_scalar_bytes(self.regs, &bytes, NodeKind::String, role, fl)
                }
            }
        };
        self.check_act(res)
    }

    fn emit_sequence(&mut self, nid: NodeId, ctx: ProvCtx) -> Result<(), EditError> {
        let tape_idx = self.next_idx();
        let lo = self.record_container_header(nid, tape_idx, ctx)?;
        self.prov.push(self.make_prov(nid, ctx)?);
        let open = self
            .sink
            .on_open(self.regs, lo, NodeKind::Array, NodeRole::Value);
        self.check_act(open)?;

        for &c in self.tree.children_of(nid) {
            let Some(item) = c.as_node() else { continue };
            if self
                .tree
                .node(item)
                .is_none_or(|n| n.syntax_kind() != SyntaxKind::ITEM)
            {
                continue;
            }
            let item_idx = self.next_idx();
            for &ic in self.tree.children_of(item) {
                if let Some(tid) = ic.as_token() {
                    self.record_token_comments(tid, item_idx);
                }
            }
            if let Some(vn) = entry_value_node(self.tree, item) {
                self.emit_node(vn, NodeRole::Value, ctx)?;
            }
        }
        let close_off = self
            .tree
            .last_token(nid)
            .and_then(|t| self.tree.token(t))
            .map_or(lo, |t| t.span.end() as u64);
        let close = self.sink.on_close(self.regs, close_off, NodeKind::Array);
        self.check_act(close)
    }

    fn emit_mapping(&mut self, nid: NodeId, ctx: ProvCtx) -> Result<(), EditError> {
        let tape_idx = self.next_idx();
        let lo = self.record_container_header(nid, tape_idx, ctx)?;
        let mut direct: Vec<(NodeId, Option<ResolvedKey>, bool)> = Vec::new();
        for &c in self.tree.children_of(nid) {
            let Some(en) = c.as_node() else { continue };
            match self.tree.node(en).map(|n| n.syntax_kind()) {
                Some(SyntaxKind::YAML_MERGE_KEY) => direct.push((en, None, true)),
                Some(SyntaxKind::ENTRY) => {
                    let kn = entry_key_node(self.tree, en).ok_or(EditError::InvalidTarget)?;
                    direct.push((en, Some(self.resolve_key(kn)?), false));
                }
                _ => {}
            }
        }
        let mut keep = vec![true; direct.len()];
        let mut seen_direct: BTreeMap<ResolvedKey, usize> = BTreeMap::new();
        let mut direct_keys: BTreeSet<ResolvedKey> = BTreeSet::new();
        for (i, (_, rk_opt, is_merge)) in direct.iter().enumerate() {
            if *is_merge {
                continue;
            }
            let rk = rk_opt.as_ref().ok_or(EditError::InvalidTarget)?;
            if let Some(&prev) = seen_direct.get(rk) {
                match self.dup_policy {
                    DuplicateKeyPolicy::Refuse => return Err(EditError::SyntaxError),
                    DuplicateKeyPolicy::First => keep[i] = false,
                    DuplicateKeyPolicy::Last => {
                        keep[prev] = false;
                        seen_direct.insert(rk.clone(), i);
                    }
                    DuplicateKeyPolicy::All => {}
                }
            } else {
                seen_direct.insert(rk.clone(), i);
            }
            direct_keys.insert(rk.clone());
        }

        self.prov.push(self.make_prov(nid, ctx)?);
        let open = self
            .sink
            .on_open(self.regs, lo, NodeKind::Object, NodeRole::Value);
        self.check_act(open)?;

        let mut merged_seen: BTreeSet<ResolvedKey> = BTreeSet::new();
        for (idx, (en, _, is_merge)) in direct.into_iter().enumerate() {
            if !keep[idx] {
                if matches!(ctx, ProvCtx::Direct) {
                    self.register_subtree_anchors(en);
                }
                continue;
            }
            if is_merge {
                let mv = entry_value_node(self.tree, en).ok_or(EditError::InvalidTarget)?;
                let mut entries = Vec::new();
                self.collect_merge_entries(mv, &mut entries)?;
                for (mk, mv_node, src_en, rk) in entries {
                    if direct_keys.contains(&rk) || !merged_seen.insert(rk) {
                        continue;
                    }
                    let inh = match ctx {
                        ProvCtx::Direct => ProvCtx::Inherited {
                            target_map: nid,
                            source_node: src_en,
                        },
                        other => other,
                    };
                    self.emit_node(mk, NodeRole::Key, inh)?;
                    self.emit_node(mv_node, NodeRole::Value, inh)?;
                }
            } else {
                let kn = entry_key_node(self.tree, en).ok_or(EditError::InvalidTarget)?;
                let vn = entry_value_node(self.tree, en).ok_or(EditError::InvalidTarget)?;
                let eidx = self.next_idx();
                for &ec in self.tree.children_of(en) {
                    if let Some(tid) = ec.as_token() {
                        self.record_token_comments(tid, eidx);
                    }
                }
                self.emit_node(kn, NodeRole::Key, ctx)?;
                self.emit_node(vn, NodeRole::Value, ctx)?;
            }
        }
        let close_off = self
            .tree
            .last_token(nid)
            .and_then(|t| self.tree.token(t))
            .map_or(lo, |t| t.span.end() as u64);
        let close = self.sink.on_close(self.regs, close_off, NodeKind::Object);
        self.check_act(close)
    }

    fn collect_merge_entries(
        &mut self,
        target: NodeId,
        out: &mut Vec<(NodeId, NodeId, NodeId, ResolvedKey)>,
    ) -> Result<(), EditError> {
        self.enter_depth()?;
        let res = self.collect_merge_entries_inner(target, out);
        self.depth -= 1;
        res
    }

    fn collect_merge_entries_inner(
        &mut self,
        target: NodeId,
        out: &mut Vec<(NodeId, NodeId, NodeId, ResolvedKey)>,
    ) -> Result<(), EditError> {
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
                let res = self.collect_merge_from_map(anchor, out);
                self.expanding.pop();
                res
            }
            SyntaxKind::MAPPING => self.collect_merge_from_map(target, out),
            SyntaxKind::SEQUENCE => {
                for &c in self.tree.children_of(target) {
                    let Some(item) = c.as_node() else { continue };
                    if self
                        .tree
                        .node(item)
                        .is_none_or(|n| n.syntax_kind() != SyntaxKind::ITEM)
                    {
                        continue;
                    }
                    let elem = entry_value_node(self.tree, item).ok_or(EditError::InvalidTarget)?;
                    if !matches!(
                        self.tree
                            .node(elem)
                            .ok_or(EditError::InvalidTarget)?
                            .syntax_kind(),
                        SyntaxKind::YAML_ALIAS | SyntaxKind::MAPPING
                    ) {
                        return Err(EditError::SyntaxError);
                    }
                    self.collect_merge_entries(elem, out)?;
                }
                Ok(())
            }
            _ => Err(EditError::SyntaxError),
        }
    }

    fn collect_merge_from_map(
        &mut self,
        map_nid: NodeId,
        out: &mut Vec<(NodeId, NodeId, NodeId, ResolvedKey)>,
    ) -> Result<(), EditError> {
        self.enter_depth()?;
        let res = self.collect_merge_from_map_inner(map_nid, out);
        self.depth -= 1;
        res
    }

    fn collect_merge_from_map_inner(
        &mut self,
        map_nid: NodeId,
        out: &mut Vec<(NodeId, NodeId, NodeId, ResolvedKey)>,
    ) -> Result<(), EditError> {
        if self
            .tree
            .node(map_nid)
            .is_none_or(|n| n.syntax_kind() != SyntaxKind::MAPPING)
        {
            return Err(EditError::SyntaxError);
        }
        let mut local: Vec<(NodeId, NodeId, NodeId, ResolvedKey)> = Vec::new();
        let mut nested = Vec::new();
        for &c in self.tree.children_of(map_nid) {
            let Some(en) = c.as_node() else { continue };
            match self.tree.node(en).map(|n| n.syntax_kind()) {
                Some(SyntaxKind::ENTRY) => {
                    let mk = entry_key_node(self.tree, en).ok_or(EditError::InvalidTarget)?;
                    let mv = entry_value_node(self.tree, en).ok_or(EditError::InvalidTarget)?;
                    let key_bytes = self
                        .tree
                        .first_token(mk)
                        .map_or(0, |t| self.tree.token_bytes(t).len());
                    self.charge_expansion_node(key_bytes)?;
                    let rk = self.resolve_key(mk)?;
                    local.push((mk, mv, en, rk));
                }
                Some(SyntaxKind::YAML_MERGE_KEY) => {
                    self.charge_expansion_node(0)?;
                    if let Some(mv) = entry_value_node(self.tree, en) {
                        nested.push(mv);
                    }
                }
                _ => {}
            }
        }
        let mut keep = vec![true; local.len()];
        let mut seen: BTreeMap<ResolvedKey, usize> = BTreeMap::new();
        for (i, (_, _, _, rk)) in local.iter().enumerate() {
            if let Some(&prev) = seen.get(rk) {
                match self.dup_policy {
                    DuplicateKeyPolicy::Refuse => return Err(EditError::SyntaxError),
                    DuplicateKeyPolicy::First => keep[i] = false,
                    DuplicateKeyPolicy::Last => {
                        keep[prev] = false;
                        seen.insert(rk.clone(), i);
                    }
                    DuplicateKeyPolicy::All => {}
                }
            } else {
                seen.insert(rk.clone(), i);
            }
        }
        for (entry, k) in local.into_iter().zip(keep) {
            if k {
                out.push(entry);
            }
        }
        for mv in nested {
            self.collect_merge_entries(mv, out)?;
        }
        Ok(())
    }

    fn resolve_key(&mut self, key_nid: NodeId) -> Result<ResolvedKey, EditError> {
        self.enter_depth()?;
        let res = match self
            .tree
            .node(key_nid)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind()
        {
            SyntaxKind::SCALAR => {
                let (_, tid) =
                    scalar_payload_token(self.tree, key_nid).ok_or(EditError::InvalidTarget)?;
                let tok = self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
                let raw = self.tree.token_bytes(tid);
                let style = detect_token_style(tok, Some(raw)).unwrap_or(YamlScalarStyle::Plain);
                let decoded =
                    decode_scalar_token(raw, style, scalar_parent_indent(self.tree, key_nid))?
                        .bytes;
                let tag = self.resolve_tag_str(key_nid)?;
                let val = resolve_yaml_scalar(decoded, style, tag.as_deref())?;
                Ok(ResolvedKey::from_scalar(&val))
            }
            SyntaxKind::YAML_ALIAS => {
                let (_, _, target) = self.lookup_anchor(key_nid)?;
                if self.expanding.len() >= self.limits.max_alias_depth {
                    return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                }
                if self.expanding.contains(&target) {
                    return Err(EditError::SyntaxError);
                }
                self.expanding.push(target);
                let inner = self.resolve_key(target);
                self.expanding.pop();
                inner
            }
            _ => Ok(ResolvedKey::Complex(self.canonical_complex_key(key_nid)?)),
        };
        self.depth -= 1;
        res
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

pub(crate) fn decode_scalar_token(
    raw: &[u8],
    style: YamlScalarStyle,
    parent_indent: usize,
) -> Result<DecodedBlockScalar, EditError> {
    match style {
        YamlScalarStyle::Plain => Ok(DecodedBlockScalar {
            bytes: decode_plain_scalar(raw),
            header_comment: None,
        }),
        YamlScalarStyle::Single => Ok(DecodedBlockScalar {
            bytes: decode_single_quoted(raw)?,
            header_comment: None,
        }),
        YamlScalarStyle::Double => Ok(DecodedBlockScalar {
            bytes: decode_double_quoted(raw)?,
            header_comment: None,
        }),
        YamlScalarStyle::Literal | YamlScalarStyle::Folded => {
            decode_block_scalar(raw, parent_indent)
        }
    }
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
