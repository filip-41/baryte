//! Direct `DemandSink -> VectorBatch` streaming JSON projection ([`ProjectionPlan`],
//! [`ColumnarProjectState`], [`ColumnarProjectSink`]).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use crate::model::columnar::parse_num::{parse_f64_fast, parse_i64_fast};
use crate::model::columnar::{
    BudgetAccount, BufferBacking, ColumnData, ColumnVector, LogicalType, MAX_BUFFER_CHUNK_BYTES,
    NumericDriftMode, State4, StringView, UNION_TAG_NON_VALUE, UnionScalar, VectorBatch,
    promote_flat_to_union, write_union_child_at,
};
use crate::model::{
    DemandSink, NodeKind, NodeRole, ParseErrorKind, SinkAction, SourceError, SourceErrorKind,
    node_flags, unescape_json_string,
};

const F64_EXACT_INT_LIMIT: u64 = 1u64 << 53;
const MAX_TRIE_ENTRIES: usize = 0x7FFE;
const NO_MATCH: u16 = 0xFFFF;
const NODE_BIT: u16 = 0x8000;
const FLAG_ROOT_OUTLIER: u16 = 1 << 0;
const FLAG_ROOT_NULL: u16 = 1 << 1;

/// Duplicate object-key resolution policy for columnar JSON projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Duplicates {
    /// Keep the last occurrence of a repeated key (RFC 8259 / jq default).
    #[default]
    Last,
    /// Keep the first occurrence (enables early `SkipSubtree` / `SkipRestOfContainer`).
    First,
    /// Reject duplicate keys (bypasses [`ColumnarProjectSink`]).
    Refuse,
    /// Retain all duplicate keys (bypasses [`ColumnarProjectSink`]).
    All,
}

/// Target column type specification for a projected JSON path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColSpec {
    /// Fixed signed 64-bit integer column.
    Int64,
    /// Fixed IEEE-754 64-bit float column.
    Float64,
    /// Fixed boolean column.
    Bool,
    /// Fixed UTF-8 `StringView` column.
    Utf8,
    /// Dynamic numeric column starting as `FlatI64` and promoting on drift.
    AdaptiveNumeric,
}

impl ColSpec {
    const fn initial_type(self) -> LogicalType {
        match self {
            Self::Int64 | Self::AdaptiveNumeric => LogicalType::Int64,
            Self::Float64 => LogicalType::Float64,
            Self::Bool => LogicalType::Bool,
            Self::Utf8 => LogicalType::Utf8,
        }
    }
}

#[derive(Debug, Clone)]
struct TrieNode {
    parent: u16,
    leaf_lo: u16,
    leaf_hi: u16,
    node_hi: u16,
    subtree_mask: u64,
    edges: Vec<(Vec<u8>, u16)>,
}

/// Precompiled DFS-preorder projection trie supporting up to 32,766 projected columns.
#[derive(Debug, Clone)]
pub struct ProjectionPlan {
    nodes: Vec<TrieNode>,
    leaf_specs: Vec<ColSpec>,
    pub(super) schema: Vec<LogicalType>,
    all_leaves_mask: u64,
    use_inline_mask: bool,
    /// Duplicate-key policy (`First` or `Last`).
    pub dups: Duplicates,
    /// Numeric drift widening policy (`Sql3vl` or `StrictExact`).
    pub drift_mode: NumericDriftMode,
}

fn invalid_plan(msg: &'static str) -> SourceError {
    SourceError::new("json", SourceErrorKind::InvalidArgument, msg)
}

enum TrieBuild<'a> {
    Leaf(ColSpec),
    Obj(Vec<(&'a str, TrieBuild<'a>)>),
}

fn insert_trie_path<'a>(
    children: &mut Vec<(&'a str, TrieBuild<'a>)>,
    segs: &[&'a str],
    spec: ColSpec,
) -> Result<(), SourceError> {
    if let Some((_, existing)) = children.iter_mut().find(|(k, _)| *k == segs[0]) {
        return match (existing, segs.len() == 1) {
            (TrieBuild::Leaf(_), true) => Err(invalid_plan("duplicate projection path")),
            (TrieBuild::Obj(sub), false) => insert_trie_path(sub, &segs[1..], spec),
            _ => Err(invalid_plan("prefix-overlapping projection paths")),
        };
    }
    if segs.len() == 1 {
        children.push((segs[0], TrieBuild::Leaf(spec)));
    } else {
        let mut sub = Vec::new();
        insert_trie_path(&mut sub, &segs[1..], spec)?;
        children.push((segs[0], TrieBuild::Obj(sub)));
    }
    Ok(())
}

fn emit_trie_node(
    parent: u16,
    entries: Vec<(&str, TrieBuild<'_>)>,
    nodes: &mut Vec<TrieNode>,
    specs: &mut Vec<ColSpec>,
) -> u16 {
    let (me, leaf_lo) = (nodes.len() as u16, specs.len() as u16);
    nodes.push(TrieNode {
        parent,
        leaf_lo,
        leaf_hi: leaf_lo,
        node_hi: me + 1,
        subtree_mask: 0,
        edges: Vec::new(),
    });
    let edges = entries
        .into_iter()
        .map(|(k, e)| {
            let target = match e {
                TrieBuild::Leaf(s) => {
                    specs.push(s);
                    (specs.len() - 1) as u16
                }
                TrieBuild::Obj(sub) => NODE_BIT | emit_trie_node(me, sub, nodes, specs),
            };
            (k.as_bytes().to_vec(), target)
        })
        .collect();
    let (leaf_hi, node_hi) = (specs.len() as u16, nodes.len() as u16);
    let n = &mut nodes[me as usize];
    (n.leaf_hi, n.node_hi, n.subtree_mask, n.edges) = (
        leaf_hi,
        node_hi,
        if leaf_hi <= 64 && leaf_hi > leaf_lo {
            let count = leaf_hi - leaf_lo;
            if count == 64 {
                u64::MAX
            } else {
                ((1u64 << count) - 1) << leaf_lo
            }
        } else {
            0
        },
        edges,
    );
    me
}

impl ProjectionPlan {
    /// Compiles dotted paths into a DFS-preorder projection trie, rejecting unsupported
    /// [`Duplicates`], empty paths, duplicate paths, or prefix-overlapping paths.
    pub fn compile(
        paths: &[(&[&str], ColSpec)],
        dups: Duplicates,
        drift_mode: NumericDriftMode,
    ) -> Result<Self, SourceError> {
        if !matches!(dups, Duplicates::First | Duplicates::Last) {
            return Err(invalid_plan(
                "ColumnarProjectSink requires Duplicates::First or Duplicates::Last",
            ));
        }
        if paths.len() > MAX_TRIE_ENTRIES {
            return Err(invalid_plan("too many projected columns"));
        }
        let mut root = Vec::new();
        for &(segs, spec) in paths {
            if segs.is_empty() {
                return Err(invalid_plan("projection path must be non-empty"));
            }
            insert_trie_path(&mut root, segs, spec)?;
        }
        let (mut nodes, mut leaf_specs) = (Vec::new(), Vec::new());
        emit_trie_node(0, root, &mut nodes, &mut leaf_specs);
        if nodes.len() > MAX_TRIE_ENTRIES {
            return Err(invalid_plan("projection trie node count limit exceeded"));
        }
        let use_inline_mask = leaf_specs.len() <= 64;
        Ok(Self {
            all_leaves_mask: if use_inline_mask {
                nodes[0].subtree_mask
            } else {
                0
            },
            schema: leaf_specs.iter().map(|s| s.initial_type()).collect(),
            nodes,
            leaf_specs,
            use_inline_mask,
            dups,
            drift_mode,
        })
    }

    #[inline(always)]
    const fn is_strict(&self) -> bool {
        matches!(self.drift_mode, NumericDriftMode::StrictExact)
    }

    /// Returns the initial logical schema of batches produced by this plan.
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &[LogicalType] {
        &self.schema
    }
}

/// Compact `Copy` register state passed by value through the JSON parser loop (`<= 16 B`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct ProjectRegs {
    /// Current container nesting depth (`0` = outside root, `1` = root object).
    pub depth: u16,
    /// Current trie node index.
    pub cur_node: u16,
    /// Matched edge target (`NO_MATCH`, leaf slot, or `NODE_BIT | node_idx`).
    pub matched_slot: u16,
    /// Row-level flags (`bit 0`: root outlier, `bit 1`: root null).
    pub flags: u16,
    /// Inline 64-column seen-leaf bitset (used when `leaf_specs.len() <= 64`).
    pub seen_mask: u64,
}

const _: () = {
    assert!(size_of::<ProjectRegs>() <= 16);
};

#[derive(Clone, Copy)]
struct PendingDecodeView {
    col_idx: usize,
    row_idx: usize,
    off: u32,
    len: u32,
}

/// Reusable per-batch scratch state for [`ColumnarProjectSink`], amortized across rows and batches.
pub struct ColumnarProjectState {
    has_gt_2p53: Vec<bool>,
    seen_leaves_ext: Vec<u64>,
    seen_nodes: Vec<u64>,
    bad_type_nodes: Vec<u64>,
    bad_type_leaves: Vec<u64>,
    unesc_scratch: Vec<u8>,
    decode_buf: Vec<u8>,
    pending_decode: Vec<PendingDecodeView>,
    row_pending_start: usize,
}

impl ColumnarProjectState {
    /// Allocates reusable scratch state sized for `plan`.
    #[must_use]
    pub fn new(plan: &ProjectionPlan) -> Self {
        let (nc, nn) = (plan.leaf_specs.len(), plan.nodes.len());
        let (cw, nw) = (nc.div_ceil(64), nn.div_ceil(64));
        Self {
            has_gt_2p53: vec![false; nc],
            seen_leaves_ext: if plan.use_inline_mask {
                Vec::new()
            } else {
                vec![0; cw]
            },
            seen_nodes: vec![0; nw],
            bad_type_nodes: vec![0; nw],
            bad_type_leaves: vec![0; cw],
            unesc_scratch: Vec::new(),
            decode_buf: Vec::new(),
            pending_decode: Vec::new(),
            row_pending_start: 0,
        }
    }

    /// Resets per-batch state while retaining allocated capacities.
    pub fn reset_batch(&mut self) {
        self.has_gt_2p53.fill(false);
        self.decode_buf.clear();
        self.pending_decode.clear();
        self.row_pending_start = 0;
    }

    fn reset_row(&mut self) {
        self.seen_leaves_ext.fill(0);
        self.seen_nodes.fill(0);
        self.bad_type_nodes.fill(0);
        self.bad_type_leaves.fill(0);
        self.row_pending_start = self.pending_decode.len();
    }

    #[inline(always)]
    fn invalidate_pending(&mut self, col_idx: usize) {
        let mut i = self.row_pending_start;
        while i < self.pending_decode.len() {
            if self.pending_decode[i].col_idx == col_idx {
                self.pending_decode.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    #[inline]
    fn record_pending(&mut self, col_idx: usize, row_idx: usize, bytes: &[u8]) {
        self.invalidate_pending(col_idx);
        let (off, len) = (self.decode_buf.len() as u32, bytes.len() as u32);
        self.decode_buf.extend_from_slice(bytes);
        self.pending_decode.push(PendingDecodeView {
            col_idx,
            row_idx,
            off,
            len,
        });
    }

    /// Commits surviving unescaped `> 12 B` strings as a [`BufferBacking`] on `batch` and patches
    /// their `StringView` locations.
    pub fn finish_batch<'src>(
        &mut self,
        batch: &mut VectorBatch<'src>,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<(), ParseErrorKind> {
        if self.pending_decode.is_empty() {
            return Ok(());
        }
        let bk = BufferBacking::from_vec_with_budget(core::mem::take(&mut self.decode_buf), budget)
            .ok_or(ParseErrorKind::OutOfMemory)?;
        let buf_idx = batch.push_buffer(bk);
        let slice = batch.buffers[buf_idx as usize].as_slice();
        for p in self.pending_decode.drain(..) {
            let sv = StringView::new_outline(
                &slice[p.off as usize..(p.off + p.len) as usize],
                buf_idx,
                p.off,
            );
            match &mut batch.columns[p.col_idx].data {
                ColumnData::StringView(v) => v[p.row_idx] = sv,
                ColumnData::Variant(d) => {
                    let (t, o) = (d.tags[p.row_idx] as usize, d.offsets[p.row_idx] as usize);
                    if let Some(ColumnData::StringView(v)) =
                        d.children.get_mut(t).map(|c| &mut c.data)
                    {
                        v[o] = sv;
                    }
                }
                _ => {}
            }
        }
        self.row_pending_start = 0;
        Ok(())
    }
}

#[inline(always)]
fn bit_get(w: &[u64], i: u16) -> bool {
    ((w[i as usize >> 6] >> (i & 63)) & 1) != 0
}
#[inline(always)]
fn bit_set(w: &mut [u64], i: u16) {
    w[i as usize >> 6] |= 1u64 << (i & 63);
}
#[inline(always)]
fn bit_clear(w: &mut [u64], i: u16) {
    w[i as usize >> 6] &= !(1u64 << (i & 63));
}

fn reset_cell_default(col: &mut ColumnVector, r: usize) {
    col.state_mut().set(r, State4::Absent);
    match &mut col.data {
        ColumnData::FlatI64(v) => v[r] = 0,
        ColumnData::FlatF64(v) => v[r] = 0.0,
        ColumnData::FlatBool(v) => v[r] = 0,
        ColumnData::StringView(v) => v[r] = StringView::EMPTY,
        ColumnData::Variant(d) => (d.tags[r], d.offsets[r]) = (UNION_TAG_NON_VALUE, 0),
        _ => {}
    }
}

/// Streaming [`DemandSink`] projecting JSON records directly into a [`VectorBatch`].
pub struct ColumnarProjectSink<'a, 'src, 'rec> {
    plan: &'a ProjectionPlan,
    batch: &'a mut VectorBatch<'src>,
    state: &'a mut ColumnarProjectState,
    parse_base: &'rec [u8],
    borrowed_base: Option<&'src [u8]>,
    chunk_buf_idx: u32,
    parse_base_off: u32,
    row_idx: usize,
}

impl<'a, 'src, 'rec> ColumnarProjectSink<'a, 'src, 'rec> {
    /// Appends one row slot to `batch` and returns a sink scanning `parse_base`.
    ///
    /// Pass `borrowed_base: Some(slice)` when `parse_base` borrows directly from `'src`, or
    /// `None` for transient tracked chunk slices.
    pub fn new(
        plan: &'a ProjectionPlan,
        batch: &'a mut VectorBatch<'src>,
        state: &'a mut ColumnarProjectState,
        parse_base: &'rec [u8],
        borrowed_base: Option<&'src [u8]>,
        chunk_buf_idx: u32,
        parse_base_off: u32,
    ) -> Self {
        let row_idx = batch.raw_len;
        for col in &mut batch.columns {
            match &mut col.data {
                ColumnData::FlatI64(v) => v.push(0),
                ColumnData::FlatF64(v) => v.push(0.0),
                ColumnData::FlatBool(v) => v.push(0),
                ColumnData::StringView(v) => v.push(StringView::EMPTY),
                ColumnData::Variant(d) => {
                    d.tags.push(UNION_TAG_NON_VALUE);
                    d.offsets.push(0);
                }
                _ => {}
            }
            col.state_mut().push_state(State4::Valid);
        }
        if let Some(om) = &mut batch.outlier_mask {
            om.push(false);
        }
        batch.raw_len = row_idx + 1;
        state.reset_row();
        Self {
            plan,
            batch,
            state,
            parse_base,
            borrowed_base,
            chunk_buf_idx,
            parse_base_off,
            row_idx,
        }
    }

    #[inline(always)]
    fn leaf_seen(&self, regs: &ProjectRegs, slot: u16) -> bool {
        if self.plan.use_inline_mask {
            (regs.seen_mask & (1u64 << slot)) != 0
        } else {
            bit_get(&self.state.seen_leaves_ext, slot)
        }
    }

    #[inline(always)]
    fn mark_leaf_seen(&mut self, regs: &mut ProjectRegs, slot: u16) {
        if self.plan.use_inline_mask {
            regs.seen_mask |= 1u64 << slot;
        } else {
            bit_set(&mut self.state.seen_leaves_ext, slot);
        }
    }

    #[inline(always)]
    fn all_node_leaves_seen(&self, regs: &ProjectRegs, node_idx: u16) -> bool {
        let node = &self.plan.nodes[node_idx as usize];
        if self.plan.use_inline_mask {
            (regs.seen_mask & node.subtree_mask) == node.subtree_mask
        } else {
            (node.leaf_lo..node.leaf_hi).all(|s| bit_get(&self.state.seen_leaves_ext, s))
        }
    }

    #[inline]
    fn reset_descendants(&mut self, node_idx: u16, regs: &mut ProjectRegs) {
        let node = &self.plan.nodes[node_idx as usize];
        for n in node_idx..node.node_hi {
            bit_clear(&mut self.state.bad_type_nodes, n);
            bit_clear(&mut self.state.seen_nodes, n);
        }
        if self.plan.use_inline_mask {
            if (regs.seen_mask & node.subtree_mask) == 0 {
                return;
            }
            regs.seen_mask &= !node.subtree_mask;
        }
        let r = self.row_idx;
        for slot in node.leaf_lo..node.leaf_hi {
            bit_clear(&mut self.state.bad_type_leaves, slot);
            if !self.plan.use_inline_mask {
                if !bit_get(&self.state.seen_leaves_ext, slot) {
                    continue;
                }
                bit_clear(&mut self.state.seen_leaves_ext, slot);
            }
            self.state.invalidate_pending(slot as usize);
            reset_cell_default(&mut self.batch.columns[slot as usize], r);
        }
    }

    #[inline(always)]
    fn decode_scalar(
        &mut self,
        slot: usize,
        lo: u64,
        len: u32,
        kind: NodeKind,
        flags: u16,
    ) -> Option<UnionScalar> {
        let (start, r) = (lo as usize, self.row_idx);
        let raw = &self.parse_base[start..start + len as usize];
        match kind {
            NodeKind::True | NodeKind::False => Some(UnionScalar::Bool(kind == NodeKind::True)),
            NodeKind::Number => {
                if (flags & node_flags::HAS_FRAC_OR_EXP) == 0
                    && let Some(n) = parse_i64_fast(raw)
                {
                    Some(UnionScalar::I64(n))
                } else {
                    parse_f64_fast(raw).map(UnionScalar::F64)
                }
            }
            NodeKind::String if (flags & node_flags::NEEDS_DECODE) == 0 => {
                let sv = if let Some(inline) = StringView::try_new_inline(raw) {
                    inline
                } else if let Some(off) = self.parse_base_off.checked_add(lo as u32)
                    && (off as usize).saturating_add(raw.len()) <= MAX_BUFFER_CHUNK_BYTES
                {
                    StringView::new_outline(raw, self.chunk_buf_idx, off)
                } else if let Some(bbase) = self.borrowed_base {
                    let bs = &bbase[start..start + len as usize];
                    let bidx = self.batch.push_buffer(BufferBacking::Borrowed(bs));
                    StringView::new_outline(bs, bidx, 0)
                } else {
                    self.state.record_pending(slot, r, raw);
                    StringView::EMPTY
                };
                Some(UnionScalar::Str(sv))
            }
            NodeKind::String
                if unescape_json_string(raw, &mut self.state.unesc_scratch).is_ok() =>
            {
                let sv =
                    StringView::try_new_inline(&self.state.unesc_scratch).unwrap_or_else(|| {
                        let dec = core::mem::take(&mut self.state.unesc_scratch);
                        self.state.record_pending(slot, r, &dec);
                        self.state.unesc_scratch = dec;
                        StringView::EMPTY
                    });
                Some(UnionScalar::Str(sv))
            }
            _ => None,
        }
    }

    #[inline(always)]
    fn write_scalar(&mut self, slot: usize, lo: u64, len: u32, kind: NodeKind, flags: u16) {
        let r = self.row_idx;
        self.state.invalidate_pending(slot);
        bit_clear(&mut self.state.bad_type_leaves, slot as u16);
        let Some(val) = self.decode_scalar(slot, lo, len, kind, flags) else {
            self.batch.columns[slot].state_mut().set(r, State4::Null);
            if let ColumnData::Variant(d) = &mut self.batch.columns[slot].data {
                (d.tags[r], d.offsets[r]) = (UNION_TAG_NON_VALUE, 0);
            }
            return;
        };
        self.batch.columns[slot].state_mut().set(r, State4::Valid);
        let (spec, sql_drift) = (
            self.plan.leaf_specs[slot],
            self.plan.drift_mode == NumericDriftMode::Sql3vl,
        );
        match (&mut self.batch.columns[slot].data, val) {
            (ColumnData::FlatBool(v), UnionScalar::Bool(b)) => v[r] = u8::from(b),
            (ColumnData::FlatI64(v), UnionScalar::I64(n)) => {
                v[r] = n;
                self.state.has_gt_2p53[slot] |= n.unsigned_abs() > F64_EXACT_INT_LIMIT;
            }
            (ColumnData::FlatI64(v), UnionScalar::F64(f))
                if spec == ColSpec::AdaptiveNumeric
                    && sql_drift
                    && !self.state.has_gt_2p53[slot] =>
            {
                let mut fvec: Vec<f64> = v.iter().map(|&x| x as f64).collect();
                fvec[r] = f;
                let st = self.batch.columns[slot].state().clone();
                self.batch.columns[slot] =
                    ColumnVector::with_state(LogicalType::Float64, ColumnData::FlatF64(fvec), st);
            }
            (ColumnData::FlatF64(v), UnionScalar::F64(f)) => v[r] = f,
            (ColumnData::FlatF64(v), UnionScalar::I64(n))
                if spec != ColSpec::AdaptiveNumeric
                    || (sql_drift && n.unsigned_abs() <= F64_EXACT_INT_LIMIT) =>
            {
                v[r] = n as f64;
            }
            (ColumnData::StringView(v), UnionScalar::Str(sv)) => v[r] = sv,
            _ => {
                let ok = matches!(
                    (spec, val),
                    (ColSpec::AdaptiveNumeric, _)
                        | (ColSpec::Int64, UnionScalar::I64(_))
                        | (ColSpec::Float64, UnionScalar::I64(_) | UnionScalar::F64(_))
                        | (ColSpec::Bool, UnionScalar::Bool(_))
                        | (ColSpec::Utf8, UnionScalar::Str(_))
                );
                if !ok {
                    bit_set(&mut self.state.bad_type_leaves, slot as u16);
                }
                promote_flat_to_union(&mut self.batch.columns[slot], r);
                if let ColumnData::Variant(d) = &mut self.batch.columns[slot].data {
                    write_union_child_at(d, r, val);
                }
            }
        }
    }
}

impl DemandSink for ColumnarProjectSink<'_, '_, '_> {
    const IS_NOOP: bool = false;
    const CAN_SKIP: bool = true;
    type Regs = ProjectRegs;

    #[inline(always)]
    fn init_regs(&mut self) -> Self::Regs {
        ProjectRegs {
            matched_slot: NO_MATCH,
            ..ProjectRegs::default()
        }
    }

    #[inline(always)]
    fn finish_regs(&mut self, regs: Self::Regs) {
        let r = self.row_idx;
        let root_null = (regs.flags & FLAG_ROOT_NULL) != 0;
        let root_outlier = (regs.flags & FLAG_ROOT_OUTLIER) != 0;
        let bad = root_outlier
            || (self.plan.is_strict() && self.state.bad_type_nodes.iter().any(|&w| w != 0))
            || self.state.bad_type_leaves.iter().any(|&w| w != 0);
        if !root_null && bad {
            self.batch.mark_outlier(r);
        }
        if root_null || root_outlier {
            self.state
                .pending_decode
                .truncate(self.state.row_pending_start);
            let st = if root_null {
                State4::Null
            } else {
                State4::Absent
            };
            self.batch
                .columns
                .iter_mut()
                .for_each(|c| c.state_mut().set(r, st));
            return;
        }
        if self.plan.use_inline_mask {
            let mut m = self.plan.all_leaves_mask & !regs.seen_mask;
            while m != 0 {
                self.batch.columns[m.trailing_zeros() as usize]
                    .state_mut()
                    .set(r, State4::Absent);
                m &= m - 1;
            }
        } else {
            for slot in 0..self.plan.leaf_specs.len() {
                if !bit_get(&self.state.seen_leaves_ext, slot as u16) {
                    self.batch.columns[slot].state_mut().set(r, State4::Absent);
                }
            }
        }
    }

    #[inline(always)]
    fn on_scalar(
        &mut self,
        mut regs: Self::Regs,
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> (Self::Regs, SinkAction) {
        if regs.depth == 0 {
            regs.flags |= if kind == NodeKind::Null && self.plan.is_strict() {
                FLAG_ROOT_NULL
            } else {
                FLAG_ROOT_OUTLIER
            };
            return (regs, SinkAction::Continue);
        }
        if role == NodeRole::Key {
            let raw = &self.parse_base[lo as usize..lo as usize + len as usize];
            let key_bytes: &[u8] = if (flags & node_flags::NEEDS_DECODE) == 0 {
                raw
            } else if unescape_json_string(raw, &mut self.state.unesc_scratch).is_ok() {
                &self.state.unesc_scratch
            } else {
                return (regs, SinkAction::SkipSubtree);
            };
            for (k, target) in &self.plan.nodes[regs.cur_node as usize].edges {
                if k.as_slice() != key_bytes {
                    continue;
                }
                if (*target & NODE_BIT) == 0 {
                    if self.plan.dups == Duplicates::First && self.leaf_seen(&regs, *target) {
                        return (regs, SinkAction::SkipSubtree);
                    }
                } else {
                    let child = *target & !NODE_BIT;
                    if self.plan.dups == Duplicates::First && bit_get(&self.state.seen_nodes, child)
                    {
                        return (regs, SinkAction::SkipSubtree);
                    }
                    if self.plan.dups == Duplicates::Last {
                        self.reset_descendants(child, &mut regs);
                    }
                }
                regs.matched_slot = *target;
                return (regs, SinkAction::Continue);
            }
            return (regs, SinkAction::SkipSubtree);
        }
        let target = regs.matched_slot;
        regs.matched_slot = NO_MATCH;
        if target == NO_MATCH {
            return (regs, SinkAction::Continue);
        }
        if (target & NODE_BIT) != 0 {
            let child = target & !NODE_BIT;
            bit_set(&mut self.state.seen_nodes, child);
            if kind != NodeKind::Null && self.plan.is_strict() {
                bit_set(&mut self.state.bad_type_nodes, child);
            }
            return (regs, SinkAction::Continue);
        }
        self.write_scalar(target as usize, lo, len, kind, flags);
        self.mark_leaf_seen(&mut regs, target);
        let act = if self.plan.dups == Duplicates::First
            && self.all_node_leaves_seen(&regs, regs.cur_node)
        {
            SinkAction::SkipRestOfContainer
        } else {
            SinkAction::Continue
        };
        (regs, act)
    }

    #[inline(always)]
    fn on_open(
        &mut self,
        mut regs: Self::Regs,
        _lo: u64,
        kind: NodeKind,
        _role: NodeRole,
    ) -> (Self::Regs, SinkAction) {
        if regs.depth == 0 {
            if kind != NodeKind::Object {
                regs.flags |= FLAG_ROOT_OUTLIER;
                return (regs, SinkAction::SkipSubtree);
            }
            (regs.depth, regs.cur_node, regs.matched_slot) = (1, 0, NO_MATCH);
            return (regs, SinkAction::Continue);
        }
        let target = regs.matched_slot;
        regs.matched_slot = NO_MATCH;
        if target == NO_MATCH {
            return (regs, SinkAction::SkipSubtree);
        }
        if (target & NODE_BIT) != 0 {
            let child = target & !NODE_BIT;
            bit_set(&mut self.state.seen_nodes, child);
            if kind != NodeKind::Object {
                if self.plan.is_strict() {
                    bit_set(&mut self.state.bad_type_nodes, child);
                }
                return (regs, SinkAction::SkipSubtree);
            }
            (regs.depth, regs.cur_node) = (regs.depth + 1, child);
            return (regs, SinkAction::Continue);
        }
        self.mark_leaf_seen(&mut regs, target);
        self.state.invalidate_pending(target as usize);
        reset_cell_default(&mut self.batch.columns[target as usize], self.row_idx);
        bit_set(&mut self.state.bad_type_leaves, target);
        (regs, SinkAction::SkipSubtree)
    }

    #[inline(always)]
    fn on_close(
        &mut self,
        mut regs: Self::Regs,
        _close_offset: u64,
        _kind: NodeKind,
    ) -> (Self::Regs, SinkAction) {
        if regs.depth == 0 {
            return (regs, SinkAction::Continue);
        }
        regs.depth -= 1;
        if regs.depth >= 1 {
            let parent = self.plan.nodes[regs.cur_node as usize].parent;
            regs.cur_node = parent;
            if self.plan.dups == Duplicates::First && self.all_node_leaves_seen(&regs, parent) {
                return (regs, SinkAction::SkipRestOfContainer);
            }
        }
        (regs, SinkAction::Continue)
    }
}
