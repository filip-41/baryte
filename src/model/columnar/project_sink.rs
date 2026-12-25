//! Direct `DemandSink -> VectorBatch` streaming projection ([`ProjectionPlan`],
//! [`ColumnarProjectState`], [`ColumnarProjectSink`]).

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use super::hash::{hash_bytes, mix64, runtime_hash_seed};
use super::parse_num::{
    parse_date32_ymd, parse_decimal128_exact, parse_f64_fast, parse_i64_fast,
    parse_timestamp64_iso8601,
};
use super::variant::{
    VARIANT_EMPTY_METADATA, VariantColumn, VariantScalar, VariantSubtreeEncoder, pack_variant_view,
    promote_flat_to_variant, variant_enc, write_variant_scalar_inline,
};
use super::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType,
    MAX_BUFFER_CHUNK_BYTES, NumericDriftMode, OutlierRows, StringView, TimeUnit, VectorBatch,
};
use crate::host::Rng;
use crate::model::{
    DemandSink, MAX_SCALAR_LEN, NodeKind, NodeRole, ParseErrorKind, SinkAction, SourceError,
    SourceErrorKind, node_flags, unescape_json_string,
};

const F64_EXACT_INT_LIMIT: u64 = 1u64 << 53;
const MAX_TRIE_ENTRIES: usize = 0x7FFE;
const NO_MATCH: u16 = 0xFFFF;
const NODE_BIT: u16 = 0x8000;
const FLAG_ROOT_OUTLIER: u16 = 1 << 0;
const FLAG_ROOT_NULL: u16 = 1 << 1;
const FLAG_IN_VARIANT: u16 = 1 << 2;
const TRIE_HASH_THRESHOLD: usize = 8;

/// Duplicate object-key resolution policy for columnar projection.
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

/// Target column type specification for a projected path.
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
    /// Semi-structured Parquet VARIANT v1 column streaming arbitrary scalars, arrays, and nested
    /// objects without outlier fallback.
    Dynamic,
    /// Fixed ISO-8601 `Date32` column (days since Unix epoch).
    Date32,
    /// Fixed ISO-8601 `Timestamp64` column with tick resolution `unit` and timezone ID `tz_id`.
    Timestamp64 {
        /// Tick resolution unit.
        unit: TimeUnit,
        /// Interned timezone identifier (`0` = naive / optional TZ, nonzero = require TZ / UTC).
        tz_id: u16,
    },
    /// Fixed exact base-10 `Decimal` column (`1..=38` digits).
    Decimal128 {
        /// Total decimal precision (`1..=38`).
        precision: u8,
        /// Fractional decimal scale (may be negative).
        scale: i8,
    },
}

impl ColSpec {
    const fn initial_type(self) -> LogicalType {
        match self {
            Self::Int64 | Self::AdaptiveNumeric => LogicalType::Int64,
            Self::Float64 => LogicalType::Float64,
            Self::Bool => LogicalType::Bool,
            Self::Utf8 => LogicalType::Utf8,
            Self::Dynamic => LogicalType::Variant,
            Self::Date32 => LogicalType::Date32,
            Self::Timestamp64 { unit, tz_id } => LogicalType::Timestamp64 { unit, tz_id },
            Self::Decimal128 { precision, scale } => LogicalType::Decimal { precision, scale },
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
    edge_hash: Option<(u64, Vec<u16>)>,
}

impl TrieNode {
    #[inline(always)]
    fn find_edge(&self, key: &[u8]) -> Option<u16> {
        if let Some((seed, table)) = &self.edge_hash {
            let mask = table.len() - 1;
            let mut slot = (hash_bytes(key, *seed) as usize) & mask;
            loop {
                let idx = table[slot];
                if idx == u16::MAX {
                    return None;
                }
                let (ref k, target) = self.edges[idx as usize];
                if k.as_slice() == key {
                    return Some(target);
                }
                slot = (slot + 1) & mask;
            }
        }
        self.edges
            .iter()
            .find_map(|(k, target)| (k.as_slice() == key).then_some(*target))
    }

    fn build_edge_hash(
        node_idx: u16,
        edges: &[(Vec<u8>, u16)],
        base_seed: u64,
    ) -> Option<(u64, Vec<u16>)> {
        if edges.len() <= TRIE_HASH_THRESHOLD {
            return None;
        }
        let cap = (edges.len() * 2).next_power_of_two();
        let mask = cap - 1;
        let seed = mix64(base_seed ^ u64::from(node_idx).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        let mut table = vec![u16::MAX; cap];
        for (i, (k, _)) in edges.iter().enumerate() {
            let mut slot = (hash_bytes(k, seed) as usize) & mask;
            while table[slot] != u16::MAX {
                slot = (slot + 1) & mask;
            }
            table[slot] = i as u16;
        }
        Some((seed, table))
    }
}

/// Precompiled DFS-preorder projection trie supporting up to 32,766 projected columns.
#[derive(Debug, Clone)]
pub struct ProjectionPlan {
    nodes: Vec<TrieNode>,
    leaf_specs: Vec<ColSpec>,
    schema: Vec<LogicalType>,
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
    hash_seed: u64,
) -> u16 {
    let (me, leaf_lo) = (nodes.len() as u16, specs.len() as u16);
    nodes.push(TrieNode {
        parent,
        leaf_lo,
        leaf_hi: leaf_lo,
        node_hi: me + 1,
        subtree_mask: 0,
        edges: Vec::new(),
        edge_hash: None,
    });
    let edges: Vec<(Vec<u8>, u16)> = entries
        .into_iter()
        .map(|(k, e)| {
            let target = match e {
                TrieBuild::Leaf(s) => {
                    specs.push(s);
                    (specs.len() - 1) as u16
                }
                TrieBuild::Obj(sub) => NODE_BIT | emit_trie_node(me, sub, nodes, specs, hash_seed),
            };
            (k.as_bytes().to_vec(), target)
        })
        .collect();
    let edge_hash = TrieNode::build_edge_hash(me, &edges, hash_seed);
    let (leaf_hi, node_hi) = (specs.len() as u16, nodes.len() as u16);
    let n = &mut nodes[me as usize];
    (n.leaf_hi, n.node_hi, n.subtree_mask, n.edges, n.edge_hash) = (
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
        edge_hash,
    );
    me
}

impl ProjectionPlan {
    /// Compiles dotted paths into a DFS-preorder projection trie with a runtime-seeded edge hash.
    pub fn compile(
        paths: &[(&[&str], ColSpec)],
        dups: Duplicates,
        drift_mode: NumericDriftMode,
    ) -> Result<Self, SourceError> {
        Self::compile_with_seed(
            paths,
            dups,
            drift_mode,
            runtime_hash_seed(paths.len() as u64 ^ 0x9e37_79b9_7f4a_7c15),
        )
    }

    /// Compiles dotted paths into a DFS-preorder projection trie seeded from `rng`.
    pub fn compile_with_rng(
        paths: &[(&[&str], ColSpec)],
        dups: Duplicates,
        drift_mode: NumericDriftMode,
        rng: &mut impl Rng,
    ) -> Result<Self, SourceError> {
        Self::compile_with_seed(paths, dups, drift_mode, rng.next_u64())
    }

    /// Compiles dotted paths into a DFS-preorder projection trie with an explicit hash `seed`.
    pub fn compile_with_seed(
        paths: &[(&[&str], ColSpec)],
        dups: Duplicates,
        drift_mode: NumericDriftMode,
        seed: u64,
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
            if let ColSpec::Decimal128 { precision, .. } = spec
                && !(1..=38).contains(&precision)
            {
                return Err(invalid_plan("decimal precision must be in 1..=38"));
            }
            insert_trie_path(&mut root, segs, spec)?;
        }
        let (mut nodes, mut leaf_specs) = (Vec::new(), Vec::new());
        emit_trie_node(0, root, &mut nodes, &mut leaf_specs, seed);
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

/// Compact `Copy` register state passed by value through the parser loop (`<= 16 B`).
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
struct PendingSlice {
    chunk_idx: u32,
    off: u32,
    len: u32,
    pre_encoded: bool,
}

/// Reusable per-batch scratch state for [`ColumnarProjectSink`].
pub struct ColumnarProjectState {
    has_gt_2p53: Vec<bool>,
    seen_leaves_ext: Vec<u64>,
    seen_nodes: Vec<u64>,
    bad_type_nodes: Vec<u64>,
    bad_type_leaves: Vec<u64>,
    unesc_scratch: Vec<u8>,
    decode_chunks: Vec<Vec<u8>>,
    decode_buf: Vec<u8>,
    pending_decode: Vec<(usize, usize, PendingSlice)>,
    pending_outliers: Vec<(u32, PendingSlice)>,
    row_pending_start: usize,
    pending_error: Option<ParseErrorKind>,
    variant_enc: VariantSubtreeEncoder,
    variant_slot: u16,
    variant_meta_scratch: Vec<u8>,
    variant_val_scratch: Vec<u8>,
    row_variant_meta: Vec<(usize, Vec<u8>)>,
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
            decode_chunks: Vec::new(),
            decode_buf: Vec::new(),
            pending_decode: Vec::new(),
            pending_outliers: Vec::new(),
            row_pending_start: 0,
            pending_error: None,
            variant_enc: VariantSubtreeEncoder::new(),
            variant_slot: NO_MATCH,
            variant_meta_scratch: Vec::new(),
            variant_val_scratch: Vec::new(),
            row_variant_meta: Vec::new(),
        }
    }

    fn clear_pending(&mut self) {
        self.decode_chunks.clear();
        self.decode_buf.clear();
        self.pending_decode.clear();
        self.pending_outliers.clear();
        self.row_pending_start = 0;
        self.row_variant_meta.clear();
    }

    /// Resets per-batch state while retaining allocated capacities.
    pub fn reset_batch(&mut self) {
        self.has_gt_2p53.fill(false);
        self.clear_pending();
        self.pending_error = None;
    }

    fn reset_row(&mut self) {
        self.seen_leaves_ext.fill(0);
        self.seen_nodes.fill(0);
        self.bad_type_nodes.fill(0);
        self.bad_type_leaves.fill(0);
        self.row_pending_start = self.pending_decode.len();
        self.row_variant_meta.clear();
        self.variant_slot = NO_MATCH;
    }

    #[inline(always)]
    fn invalidate_pending(&mut self, col_idx: usize) {
        let mut i = self.row_pending_start;
        while i < self.pending_decode.len() {
            if self.pending_decode[i].0 == col_idx {
                self.pending_decode.swap_remove(i);
            } else {
                i += 1;
            }
        }
        if let Some(pos) = self
            .row_variant_meta
            .iter()
            .position(|(c, _)| *c == col_idx)
        {
            self.row_variant_meta.swap_remove(pos);
        }
    }

    #[inline]
    fn append_decode_bytes(&mut self, bytes: &[u8], pre_encoded: bool) -> Option<PendingSlice> {
        let err = if bytes.len() > MAX_SCALAR_LEN || bytes.len() > MAX_BUFFER_CHUNK_BYTES {
            Some(ParseErrorKind::NodeLimitExceeded)
        } else {
            if !self.decode_buf.is_empty()
                && self.decode_buf.len().saturating_add(bytes.len()) > MAX_BUFFER_CHUNK_BYTES
            {
                self.decode_chunks
                    .push(core::mem::take(&mut self.decode_buf));
            }
            if self.decode_buf.try_reserve(bytes.len()).is_err() {
                Some(ParseErrorKind::OutOfMemory)
            } else if let (Ok(chunk_idx), Ok(off)) = (
                u32::try_from(self.decode_chunks.len()),
                u32::try_from(self.decode_buf.len()),
            ) {
                self.decode_buf.extend_from_slice(bytes);
                return Some(PendingSlice {
                    chunk_idx,
                    off,
                    len: bytes.len() as u32,
                    pre_encoded,
                });
            } else {
                Some(ParseErrorKind::OutOfMemory)
            }
        };
        if self.pending_error.is_none() {
            self.pending_error = err;
        }
        None
    }

    #[inline]
    fn record_pending(&mut self, col_idx: usize, row_idx: usize, bytes: &[u8]) {
        self.invalidate_pending(col_idx);
        if let Some(ps) = self.append_decode_bytes(bytes, false) {
            self.pending_decode.push((col_idx, row_idx, ps));
        }
    }

    #[inline]
    fn record_pending_variant(&mut self, col_idx: usize, row_idx: usize, encoded_val: &[u8]) {
        if let Some(ps) = self.append_decode_bytes(encoded_val, true) {
            self.pending_decode.push((col_idx, row_idx, ps));
        }
    }

    #[inline]
    fn record_pending_outlier(&mut self, row_idx: u32, bytes: &[u8]) {
        if let Some(ps) = self.append_decode_bytes(bytes, false) {
            self.pending_outliers.push((row_idx, ps));
        }
    }

    /// Commits surviving `> 12 B` decoded strings, streamed variant payloads, and pending outlier
    /// slices onto `batch`.
    pub fn finish_batch<'src>(
        &mut self,
        batch: &mut VectorBatch<'src>,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<(), ParseErrorKind> {
        if let Some(err) = self.pending_error.take() {
            self.clear_pending();
            return Err(err);
        }
        if self.pending_decode.is_empty() && self.pending_outliers.is_empty() {
            self.decode_chunks.clear();
            self.decode_buf.clear();
            return Ok(());
        }
        if !self.decode_buf.is_empty() {
            self.decode_chunks
                .push(core::mem::take(&mut self.decode_buf));
        }

        let mut chunks = core::mem::take(&mut self.decode_chunks);
        let mut needs_buf = vec![false; chunks.len()];
        for &(col_idx, _, ps) in &self.pending_decode {
            if matches!(batch.columns[col_idx].data, ColumnData::StringView { .. }) {
                needs_buf[ps.chunk_idx as usize] = true;
            }
        }
        for &(_, ps) in &self.pending_outliers {
            needs_buf[ps.chunk_idx as usize] = true;
        }

        let mut chunk_bks: Vec<Option<BufferBacking<'src>>> = vec![None; chunks.len()];
        for (c_idx, raw_buf) in chunks.iter_mut().enumerate() {
            if needs_buf[c_idx] {
                let bk = BufferBacking::from_vec_with_budget(core::mem::take(raw_buf), budget)
                    .ok_or(ParseErrorKind::OutOfMemory)?;
                chunk_bks[c_idx] = Some(bk);
            }
        }
        let mut var_packs: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut var_tmp = Vec::new();

        for (col_idx, row_idx, ps) in self.pending_decode.drain(..) {
            let c_idx = ps.chunk_idx as usize;
            let range = ps.off as usize..(ps.off + ps.len) as usize;
            let slice = match &chunk_bks[c_idx] {
                Some(bk) => &bk.as_slice()[range],
                None => &chunks[c_idx][range],
            };
            match &mut batch.columns[col_idx].data {
                ColumnData::StringView { views, buffers } => {
                    let bk = chunk_bks[c_idx]
                        .as_ref()
                        .expect("StringView chunk must be built");
                    let buf_idx = ensure_col_buf(buffers, bk);
                    views[row_idx] = StringView::new_outline(slice, buf_idx, ps.off);
                }
                ColumnData::Variant(vc) => {
                    let payload = if ps.pre_encoded {
                        slice
                    } else {
                        var_tmp.clear();
                        variant_enc::encode_str(&mut var_tmp, slice);
                        &var_tmp
                    };
                    let pack = match var_packs.iter_mut().find(|(ci, _)| *ci == col_idx) {
                        Some((_, p)) => p,
                        None => {
                            var_packs.push((col_idx, Vec::new()));
                            &mut var_packs.last_mut().unwrap().1
                        }
                    };
                    vc.values[row_idx] = pack_variant_view(payload, pack, &mut vc.buffers, budget)
                        .ok_or(ParseErrorKind::OutOfMemory)?;
                }
                _ => {}
            }
        }
        for (col_idx, pack) in var_packs {
            if !pack.is_empty()
                && let ColumnData::Variant(vc) = &mut batch.columns[col_idx].data
            {
                let bk = BufferBacking::from_vec_with_budget(pack, budget)
                    .ok_or(ParseErrorKind::OutOfMemory)?;
                let _ = vc.buffers.push(bk);
            }
        }
        for (row_idx, ps) in self.pending_outliers.drain(..) {
            let bk = chunk_bks[ps.chunk_idx as usize]
                .as_ref()
                .expect("outlier chunk must be built");
            let slice = &bk.as_slice()[ps.off as usize..(ps.off + ps.len) as usize];
            let orows = batch.outlier_rows.get_or_insert_with(OutlierRows::default);
            let buf_idx = ensure_col_buf(&mut orows.buffers, bk);
            orows.push_row(row_idx, StringView::new_outline(slice, buf_idx, ps.off));
        }
        self.row_pending_start = 0;
        Ok(())
    }
}

#[inline]
fn ensure_col_buf<'src>(buffers: &mut BufferBackingList<'src>, bk: &BufferBacking<'src>) -> u32 {
    let target = bk.as_slice();
    for (i, b) in buffers.as_slice().iter().enumerate() {
        let s = b.as_slice();
        if core::ptr::eq(s.as_ptr(), target.as_ptr()) && s.len() == target.len() {
            return i as u32;
        }
    }
    buffers.push(bk.clone())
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

fn reset_cell_default(col: &mut ColumnVector<'_>, r: usize) {
    col.set_absent(r);
    match &mut col.data {
        ColumnData::FlatI32(v) => v[r] = 0,
        ColumnData::FlatI64(v) => v[r] = 0,
        ColumnData::FlatI128(v) => v[r] = 0,
        ColumnData::FlatF64(v) => v[r] = 0.0,
        ColumnData::FlatBool(v) => v[r] = 0,
        ColumnData::StringView { views, .. } => views[r] = StringView::EMPTY,
        ColumnData::Variant(vc) => vc.values[r] = VariantColumn::null_view(),
        _ => {}
    }
}

enum DecodedScalar {
    Null,
    Value(VariantScalar),
    Date32(i32),
    Timestamp64(i64),
    Decimal128(i128),
    Outlier,
}

/// Streaming [`DemandSink`] projecting records directly into a [`VectorBatch`].
pub struct ColumnarProjectSink<'a, 'src, 'rec> {
    plan: &'a ProjectionPlan,
    batch: &'a mut VectorBatch<'src>,
    state: &'a mut ColumnarProjectState,
    parse_base: &'rec [u8],
    borrowed_base: Option<&'src [u8]>,
    chunk_buf: Option<&'a BufferBacking<'src>>,
    parse_base_off: u32,
    row_idx: usize,
}

impl<'a, 'src, 'rec> ColumnarProjectSink<'a, 'src, 'rec> {
    /// Appends one row slot to `batch` and returns a sink scanning `parse_base`.
    pub fn new(
        plan: &'a ProjectionPlan,
        batch: &'a mut VectorBatch<'src>,
        state: &'a mut ColumnarProjectState,
        parse_base: &'rec [u8],
        borrowed_base: Option<&'src [u8]>,
        chunk_buf: Option<&'a BufferBacking<'src>>,
        parse_base_off: u32,
    ) -> Self {
        let row_idx = batch.raw_len;
        for col in &mut batch.columns {
            match &mut col.data {
                ColumnData::FlatI32(v) => v.push(0),
                ColumnData::FlatI64(v) => v.push(0),
                ColumnData::FlatI128(v) => v.push(0),
                ColumnData::FlatF64(v) => v.push(0.0),
                ColumnData::FlatBool(v) => v.push(0),
                ColumnData::StringView { views, .. } => views.push(StringView::EMPTY),
                ColumnData::Variant(vc) => vc.values.push(VariantColumn::null_view()),
                _ => {}
            }
            col.push_valid_row();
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
            chunk_buf,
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

    #[inline]
    fn decode_maybe_unescaped<'b>(
        raw: &'b [u8],
        flags: u16,
        scratch: &'b mut Vec<u8>,
    ) -> Option<&'b [u8]> {
        if (flags & node_flags::NEEDS_DECODE) == 0 {
            Some(raw)
        } else {
            unescape_json_string(raw, scratch)
                .ok()
                .map(|()| scratch.as_slice())
        }
    }

    #[inline(always)]
    fn decode_scalar_common(
        &mut self,
        slot: usize,
        raw: &[u8],
        kind: NodeKind,
        flags: u16,
        on_raw_str: impl FnOnce(&mut Self, &[u8]) -> StringView,
    ) -> DecodedScalar {
        if kind == NodeKind::Null {
            return DecodedScalar::Null;
        }
        match self.plan.leaf_specs[slot] {
            ColSpec::Date32 => {
                if kind != NodeKind::String {
                    return DecodedScalar::Outlier;
                }
                return Self::decode_maybe_unescaped(raw, flags, &mut self.state.unesc_scratch)
                    .and_then(parse_date32_ymd)
                    .map_or(DecodedScalar::Outlier, DecodedScalar::Date32);
            }
            ColSpec::Timestamp64 { unit, tz_id } => {
                if kind != NodeKind::String {
                    return DecodedScalar::Outlier;
                }
                return Self::decode_maybe_unescaped(raw, flags, &mut self.state.unesc_scratch)
                    .and_then(|b| parse_timestamp64_iso8601(b, unit, tz_id != 0))
                    .map_or(DecodedScalar::Outlier, DecodedScalar::Timestamp64);
            }
            ColSpec::Decimal128 { precision, scale } => {
                let bytes = match kind {
                    NodeKind::Number => Some(raw),
                    NodeKind::String => {
                        Self::decode_maybe_unescaped(raw, flags, &mut self.state.unesc_scratch)
                    }
                    _ => None,
                };
                return bytes
                    .and_then(|b| parse_decimal128_exact(b, precision, scale))
                    .map_or(DecodedScalar::Outlier, DecodedScalar::Decimal128);
            }
            _ => {}
        }
        let r = self.row_idx;
        match kind {
            NodeKind::True | NodeKind::False => {
                DecodedScalar::Value(VariantScalar::Bool(kind == NodeKind::True))
            }
            NodeKind::Number => {
                if (flags & node_flags::HAS_FRAC_OR_EXP) == 0 {
                    if let Some(n) = parse_i64_fast(raw) {
                        return DecodedScalar::Value(VariantScalar::I64(n));
                    }
                    if self.plan.is_strict() {
                        return DecodedScalar::Outlier;
                    }
                }
                match parse_f64_fast(raw).filter(|f| f.is_finite()) {
                    Some(f) => DecodedScalar::Value(VariantScalar::F64(f)),
                    None => DecodedScalar::Outlier,
                }
            }
            NodeKind::String if (flags & node_flags::NEEDS_DECODE) == 0 => {
                DecodedScalar::Value(VariantScalar::Str(on_raw_str(self, raw)))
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
                DecodedScalar::Value(VariantScalar::Str(sv))
            }
            _ => DecodedScalar::Outlier,
        }
    }

    #[inline(always)]
    fn write_decoded_scalar(&mut self, slot: usize, decoded: DecodedScalar) {
        let r = self.row_idx;
        let val = match decoded {
            DecodedScalar::Null => {
                self.batch.columns[slot].set_null(r);
                if let ColumnData::Variant(vc) = &mut self.batch.columns[slot].data {
                    vc.values[r] = VariantColumn::null_view();
                }
                return;
            }
            DecodedScalar::Date32(days) => {
                self.batch.columns[slot].set_valid(r);
                if let ColumnData::FlatI32(v) = &mut self.batch.columns[slot].data {
                    v[r] = days;
                }
                return;
            }
            DecodedScalar::Timestamp64(ticks) => {
                self.batch.columns[slot].set_valid(r);
                if let ColumnData::FlatI64(v) = &mut self.batch.columns[slot].data {
                    v[r] = ticks;
                }
                return;
            }
            DecodedScalar::Decimal128(dec) => {
                self.batch.columns[slot].set_valid(r);
                match &mut self.batch.columns[slot].data {
                    ColumnData::FlatI32(v) => v[r] = dec as i32,
                    ColumnData::FlatI64(v) => v[r] = dec as i64,
                    ColumnData::FlatI128(v) => v[r] = dec,
                    _ => {}
                }
                return;
            }
            DecodedScalar::Outlier => {
                bit_set(&mut self.state.bad_type_leaves, slot as u16);
                reset_cell_default(&mut self.batch.columns[slot], r);
                return;
            }
            DecodedScalar::Value(v) => v,
        };
        let (spec, sql_drift) = (
            self.plan.leaf_specs[slot],
            self.plan.drift_mode == NumericDriftMode::Sql3vl,
        );
        if matches!(
            spec,
            ColSpec::Date32 | ColSpec::Timestamp64 { .. } | ColSpec::Decimal128 { .. }
        ) {
            bit_set(&mut self.state.bad_type_leaves, slot as u16);
            reset_cell_default(&mut self.batch.columns[slot], r);
            return;
        }
        self.batch.columns[slot].set_valid(r);
        match (&mut self.batch.columns[slot].data, val) {
            (ColumnData::FlatBool(v), VariantScalar::Bool(b)) => v[r] = u8::from(b),
            (ColumnData::FlatI64(v), VariantScalar::I64(n))
                if matches!(spec, ColSpec::Int64 | ColSpec::AdaptiveNumeric) =>
            {
                v[r] = n;
                self.state.has_gt_2p53[slot] |= n.unsigned_abs() > F64_EXACT_INT_LIMIT;
            }
            (ColumnData::FlatI64(v), VariantScalar::F64(f))
                if spec == ColSpec::AdaptiveNumeric
                    && sql_drift
                    && !self.state.has_gt_2p53[slot] =>
            {
                let mut fvec: Vec<f64> = v.iter().map(|&x| x as f64).collect();
                fvec[r] = f;
                let validity = self.batch.columns[slot].validity().cloned();
                let absent = self.batch.columns[slot]
                    .absent()
                    .cloned()
                    .map(alloc::boxed::Box::new);
                self.batch.columns[slot] = ColumnVector::with_validity_and_absent(
                    LogicalType::Float64,
                    ColumnData::FlatF64(fvec),
                    validity,
                    absent,
                );
            }
            (ColumnData::FlatF64(v), VariantScalar::F64(f)) => v[r] = f,
            (ColumnData::FlatF64(v), VariantScalar::I64(n))
                if spec != ColSpec::AdaptiveNumeric
                    || (sql_drift && n.unsigned_abs() <= F64_EXACT_INT_LIMIT) =>
            {
                v[r] = n as f64;
            }
            (ColumnData::StringView { views, .. }, VariantScalar::Str(sv)) => views[r] = sv,
            _ => {
                let ok = matches!(
                    (spec, val),
                    (ColSpec::AdaptiveNumeric | ColSpec::Dynamic, _)
                        | (ColSpec::Int64, VariantScalar::I64(_))
                        | (
                            ColSpec::Float64,
                            VariantScalar::I64(_) | VariantScalar::F64(_)
                        )
                        | (ColSpec::Bool, VariantScalar::Bool(_))
                        | (ColSpec::Utf8, VariantScalar::Str(_))
                );
                if !ok {
                    bit_set(&mut self.state.bad_type_leaves, slot as u16);
                }
                promote_flat_to_variant(&mut self.batch.columns[slot], r);
                if let ColumnData::Variant(vc) = &mut self.batch.columns[slot].data
                    && !write_variant_scalar_inline(vc, r, val)
                    && let VariantScalar::Str(sv) = val
                {
                    if let Some(bytes) = sv.inline_bytes()
                        && !bytes.is_empty()
                    {
                        self.state.record_pending(slot, r, bytes);
                    }
                    vc.values[r] = VariantColumn::null_view();
                }
            }
        }
    }

    #[inline(always)]
    fn handle_key_bytes(
        &mut self,
        mut regs: ProjectRegs,
        key_bytes: &[u8],
    ) -> (ProjectRegs, SinkAction) {
        let Some(target) = self.plan.nodes[regs.cur_node as usize].find_edge(key_bytes) else {
            return (regs, SinkAction::SkipSubtree);
        };
        if (target & NODE_BIT) == 0 {
            if self.plan.dups == Duplicates::First && self.leaf_seen(&regs, target) {
                return (regs, SinkAction::SkipSubtree);
            }
        } else {
            let child = target & !NODE_BIT;
            if self.plan.dups == Duplicates::First && bit_get(&self.state.seen_nodes, child) {
                return (regs, SinkAction::SkipSubtree);
            }
            if self.plan.dups == Duplicates::Last {
                self.reset_descendants(child, &mut regs);
            }
        }
        regs.matched_slot = target;
        (regs, SinkAction::Continue)
    }

    #[inline(always)]
    fn handle_key_maybe_escaped(
        &mut self,
        regs: ProjectRegs,
        raw: &[u8],
        flags: u16,
    ) -> (ProjectRegs, SinkAction) {
        if (flags & node_flags::NEEDS_DECODE) == 0 {
            return self.handle_key_bytes(regs, raw);
        }
        let mut tmp = core::mem::take(&mut self.state.unesc_scratch);
        let res = if unescape_json_string(raw, &mut tmp).is_ok() {
            self.handle_key_bytes(regs, &tmp)
        } else {
            (regs, SinkAction::SkipSubtree)
        };
        self.state.unesc_scratch = tmp;
        res
    }

    #[inline(always)]
    fn handle_scalar_value(
        &mut self,
        mut regs: ProjectRegs,
        kind: NodeKind,
        decode: impl FnOnce(&mut Self, usize) -> DecodedScalar,
    ) -> (ProjectRegs, SinkAction) {
        let target = regs.matched_slot;
        regs.matched_slot = NO_MATCH;
        if target == NO_MATCH {
            return (regs, SinkAction::Continue);
        }
        if (target & NODE_BIT) != 0 {
            let child = target & !NODE_BIT;
            bit_set(&mut self.state.seen_nodes, child);
            if self.plan.is_strict() {
                if kind == NodeKind::Null {
                    let node = &self.plan.nodes[child as usize];
                    let r = self.row_idx;
                    for slot in node.leaf_lo..node.leaf_hi {
                        self.mark_leaf_seen(&mut regs, slot);
                        self.state.invalidate_pending(slot as usize);
                        self.batch.columns[slot as usize].set_null(r);
                        if let ColumnData::Variant(vc) = &mut self.batch.columns[slot as usize].data
                        {
                            vc.values[r] = VariantColumn::null_view();
                        }
                    }
                } else {
                    bit_set(&mut self.state.bad_type_nodes, child);
                }
            }
            return (regs, SinkAction::Continue);
        }
        let slot = target as usize;
        self.state.invalidate_pending(slot);
        bit_clear(&mut self.state.bad_type_leaves, target);
        let decoded = decode(self, slot);
        self.write_decoded_scalar(slot, decoded);
        if self.state.pending_error.is_some() {
            return (regs, SinkAction::Abort);
        }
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
    fn handle_root_scalar(
        &self,
        mut regs: ProjectRegs,
        kind: NodeKind,
    ) -> (ProjectRegs, SinkAction) {
        regs.flags |= if kind == NodeKind::Null && self.plan.is_strict() {
            FLAG_ROOT_NULL
        } else {
            FLAG_ROOT_OUTLIER
        };
        (regs, SinkAction::Continue)
    }

    #[inline]
    fn feed_variant_scalar(&mut self, raw: &[u8], kind: NodeKind, role: NodeRole, flags: u16) {
        let enc = &mut self.state.variant_enc;
        if role == NodeRole::Key {
            if let Some(k) = Self::decode_maybe_unescaped(raw, flags, &mut self.state.unesc_scratch)
            {
                enc.push_key(k);
            } else {
                enc.mark_failed();
            }
            return;
        }
        match kind {
            NodeKind::Null => enc.push_scalar_with(variant_enc::encode_null),
            NodeKind::True | NodeKind::False => {
                enc.push_scalar_with(|o| variant_enc::encode_bool(o, kind == NodeKind::True));
            }
            NodeKind::Number => {
                if (flags & node_flags::HAS_FRAC_OR_EXP) == 0 {
                    if let Some(n) = parse_i64_fast(raw) {
                        enc.push_i64(n);
                        return;
                    }
                    if self.plan.is_strict()
                        && let Some(dec) = parse_decimal128_exact(raw, 38, 0)
                    {
                        enc.push_scalar_with(|o| variant_enc::encode_decimal(o, dec, 38, 0));
                        return;
                    }
                }
                match parse_f64_fast(raw).filter(|f| f.is_finite()) {
                    Some(f) => enc.push_scalar_with(|o| variant_enc::encode_f64(o, f)),
                    None => enc.mark_failed(),
                }
            }
            NodeKind::String => {
                match Self::decode_maybe_unescaped(raw, flags, &mut self.state.unesc_scratch) {
                    Some(s) => enc.push_scalar_with(|o| variant_enc::encode_str(o, s)),
                    None => enc.mark_failed(),
                }
            }
            _ => enc.mark_failed(),
        }
    }

    #[inline]
    fn finish_variant_subtree(&mut self, mut regs: ProjectRegs) -> (ProjectRegs, SinkAction) {
        regs.flags &= !FLAG_IN_VARIANT;
        let slot_u16 = self.state.variant_slot;
        self.state.variant_slot = NO_MATCH;
        let slot = slot_u16 as usize;
        let r = self.row_idx;
        let mut meta = core::mem::take(&mut self.state.variant_meta_scratch);
        let mut val = core::mem::take(&mut self.state.variant_val_scratch);
        let ok = self.state.variant_enc.finish_into(&mut meta, &mut val);
        if ok {
            self.batch.columns[slot].set_valid(r);
            if let ColumnData::Variant(vc) = &mut self.batch.columns[slot].data {
                if let Some(inline) = StringView::try_new_inline(&val) {
                    vc.values[r] = inline;
                } else {
                    self.state.record_pending_variant(slot, r, &val);
                    vc.values[r] = VariantColumn::null_view();
                }
            }
            if meta.as_slice() != VARIANT_EMPTY_METADATA {
                if let Some(entry) = self
                    .state
                    .row_variant_meta
                    .iter_mut()
                    .find(|(c, _)| *c == slot)
                {
                    entry.1.clear();
                    entry.1.extend_from_slice(&meta);
                } else {
                    self.state.row_variant_meta.push((slot, meta.clone()));
                }
            }
        } else {
            bit_set(&mut self.state.bad_type_leaves, slot_u16);
            reset_cell_default(&mut self.batch.columns[slot], r);
        }
        self.state.variant_meta_scratch = meta;
        self.state.variant_val_scratch = val;
        if self.state.pending_error.is_some() {
            return (regs, SinkAction::Abort);
        }
        self.mark_leaf_seen(&mut regs, slot_u16);
        let act = if self.plan.dups == Duplicates::First
            && self.all_node_leaves_seen(&regs, regs.cur_node)
        {
            SinkAction::SkipRestOfContainer
        } else {
            SinkAction::Continue
        };
        (regs, act)
    }

    fn capture_raw_outlier(&mut self, row: usize) {
        let raw = self.parse_base;
        if raw.len() > MAX_SCALAR_LEN || raw.len() > MAX_BUFFER_CHUNK_BYTES {
            if self.state.pending_error.is_none() {
                self.state.pending_error = Some(ParseErrorKind::NodeLimitExceeded);
            }
            return;
        }
        if let Some(inline) = StringView::try_new_inline(raw) {
            self.batch.record_outlier_row(row as u32, inline);
        } else if let Some(cb) = self.chunk_buf
            && (self.parse_base_off as usize).saturating_add(raw.len()) <= MAX_BUFFER_CHUNK_BYTES
            && cb.len() >= (self.parse_base_off as usize).saturating_add(raw.len())
        {
            let orows = self
                .batch
                .outlier_rows
                .get_or_insert_with(OutlierRows::default);
            let bidx = ensure_col_buf(&mut orows.buffers, cb);
            orows.push_row(
                row as u32,
                StringView::new_outline(raw, bidx, self.parse_base_off),
            );
        } else if let Some(bbase) = self.borrowed_base {
            self.batch
                .record_outlier_bytes(row as u32, bbase, BufferBacking::Borrowed(bbase));
        } else {
            self.state.record_pending_outlier(row as u32, raw);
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
            self.capture_raw_outlier(r);
        }
        if root_null || root_outlier {
            self.state
                .pending_decode
                .truncate(self.state.row_pending_start);
            self.state.row_variant_meta.clear();
            for c in &mut self.batch.columns {
                if let ColumnData::Variant(vc) = &mut c.data
                    && !vc.metadata.is_shared()
                {
                    vc.metadata.push_row_meta(r, &VARIANT_EMPTY_METADATA);
                }
                if root_null {
                    c.set_null(r);
                } else {
                    c.set_absent(r);
                }
            }
            return;
        }
        for (slot, col) in self.batch.columns.iter_mut().enumerate() {
            if let ColumnData::Variant(vc) = &mut col.data {
                if let Some((_, meta)) =
                    self.state.row_variant_meta.iter().find(|(c, _)| *c == slot)
                {
                    vc.metadata.push_row_meta(r, meta);
                } else if !vc.metadata.is_shared() {
                    vc.metadata.push_row_meta(r, &VARIANT_EMPTY_METADATA);
                }
            }
        }
        self.state.row_variant_meta.clear();
        if self.plan.use_inline_mask {
            let mut m = self.plan.all_leaves_mask & !regs.seen_mask;
            while m != 0 {
                self.batch.columns[m.trailing_zeros() as usize].set_absent(r);
                m &= m - 1;
            }
        } else {
            for slot in 0..self.plan.leaf_specs.len() {
                if !bit_get(&self.state.seen_leaves_ext, slot as u16) {
                    self.batch.columns[slot].set_absent(r);
                }
            }
        }
    }

    #[inline(always)]
    fn on_scalar(
        &mut self,
        regs: Self::Regs,
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> (Self::Regs, SinkAction) {
        if regs.depth == 0 {
            return self.handle_root_scalar(regs, kind);
        }
        let start = lo as usize;
        let raw = &self.parse_base[start..start + len as usize];
        if (regs.flags & FLAG_IN_VARIANT) != 0 {
            self.feed_variant_scalar(raw, kind, role, flags);
            return (regs, SinkAction::Continue);
        }
        if role == NodeRole::Key {
            return self.handle_key_maybe_escaped(regs, raw, flags);
        }
        self.handle_scalar_value(regs, kind, |this, slot| {
            this.decode_scalar_common(slot, raw, kind, flags, |s, r| {
                if let Some(inline) = StringView::try_new_inline(r) {
                    inline
                } else if let ColumnData::StringView { buffers, .. } =
                    &mut s.batch.columns[slot].data
                {
                    if let Some(cb) = s.chunk_buf
                        && let Some(off) = s.parse_base_off.checked_add(lo as u32)
                        && (off as usize).saturating_add(r.len())
                            <= cb.len().min(MAX_BUFFER_CHUNK_BYTES)
                    {
                        let bidx = ensure_col_buf(buffers, cb);
                        StringView::new_outline(r, bidx, off)
                    } else if let Some(bbase) = s.borrowed_base {
                        let bs = &bbase[start..start + len as usize];
                        let bidx = buffers.push(BufferBacking::Borrowed(bs));
                        StringView::new_outline(bs, bidx, 0)
                    } else {
                        s.state.record_pending(slot, s.row_idx, r);
                        StringView::EMPTY
                    }
                } else {
                    s.state.record_pending(slot, s.row_idx, r);
                    StringView::EMPTY
                }
            })
        })
    }

    #[inline]
    fn on_scalar_bytes(
        &mut self,
        regs: Self::Regs,
        bytes: &[u8],
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> (Self::Regs, SinkAction) {
        if regs.depth == 0 {
            return self.handle_root_scalar(regs, kind);
        }
        if (regs.flags & FLAG_IN_VARIANT) != 0 {
            self.feed_variant_scalar(bytes, kind, role, flags);
            return (regs, SinkAction::Continue);
        }
        if role == NodeRole::Key {
            return self.handle_key_maybe_escaped(regs, bytes, flags);
        }
        self.handle_scalar_value(regs, kind, |this, slot| {
            this.decode_scalar_common(slot, bytes, kind, flags, |s, r| {
                StringView::try_new_inline(r).unwrap_or_else(|| {
                    s.state.record_pending(slot, s.row_idx, r);
                    StringView::EMPTY
                })
            })
        })
    }

    #[inline]
    fn on_typed_scalar(
        &mut self,
        regs: Self::Regs,
        payload: u64,
        meta: u32,
        kind: NodeKind,
        role: NodeRole,
        _flags: u16,
    ) -> (Self::Regs, SinkAction) {
        if regs.depth == 0 {
            return self.handle_root_scalar(regs, kind);
        }
        if (regs.flags & FLAG_IN_VARIANT) != 0 {
            let enc = &mut self.state.variant_enc;
            if role == NodeRole::Key {
                enc.mark_failed();
                return (regs, SinkAction::Continue);
            }
            match kind {
                NodeKind::Null => enc.push_scalar_with(variant_enc::encode_null),
                NodeKind::True | NodeKind::False => {
                    enc.push_scalar_with(|o| variant_enc::encode_bool(o, kind == NodeKind::True));
                }
                NodeKind::Int => enc.push_i64(payload as i64),
                NodeKind::Uint => match i64::try_from(payload) {
                    Ok(n) => enc.push_i64(n),
                    Err(_) => {
                        enc.push_scalar_with(|o| {
                            variant_enc::encode_decimal(o, i128::from(payload), 20, 0);
                        });
                    }
                },
                NodeKind::Float => {
                    let f = f64::from_bits(payload);
                    if f.is_finite() {
                        enc.push_scalar_with(|o| variant_enc::encode_f64(o, f));
                    } else {
                        enc.mark_failed();
                    }
                }
                NodeKind::Date32 => {
                    enc.push_scalar_with(|o| variant_enc::encode_date32(o, payload as i32));
                }
                NodeKind::Timestamp64 => {
                    let tz_id = (meta & 0xFFFF) as u16;
                    let unit = match (meta >> 16) & 0x3 {
                        0 => TimeUnit::Second,
                        1 => TimeUnit::Millisecond,
                        2 => TimeUnit::Microsecond,
                        _ => TimeUnit::Nanosecond,
                    };
                    let mut ok = true;
                    enc.push_scalar_with(|o| {
                        ok = variant_enc::encode_timestamp64(o, payload as i64, tz_id, unit);
                    });
                    if !ok {
                        enc.mark_failed();
                    }
                }
                NodeKind::Decimal64 => {
                    let (prec, scale) = ((meta & 0xFF) as u8, ((meta >> 8) & 0xFF) as i8);
                    enc.push_scalar_with(|o| {
                        variant_enc::encode_decimal(o, i128::from(payload as i64), prec, scale);
                    });
                }
                _ => enc.mark_failed(),
            }
            return (regs, SinkAction::Continue);
        }
        if role == NodeRole::Key {
            return (regs, SinkAction::SkipSubtree);
        }
        self.handle_scalar_value(regs, kind, |this, slot| {
            if kind == NodeKind::Null {
                return DecodedScalar::Null;
            }
            match this.plan.leaf_specs[slot] {
                ColSpec::Date32 => {
                    return if kind == NodeKind::Date32 {
                        DecodedScalar::Date32(payload as i32)
                    } else {
                        DecodedScalar::Outlier
                    };
                }
                ColSpec::Timestamp64 { unit, .. } => {
                    return if kind == NodeKind::Timestamp64 && ((meta >> 16) & 0x3) == unit as u32 {
                        DecodedScalar::Timestamp64(payload as i64)
                    } else {
                        DecodedScalar::Outlier
                    };
                }
                ColSpec::Decimal128 { precision, scale } => {
                    return match kind {
                        NodeKind::Int => {
                            scale_int_to_decimal128(i128::from(payload as i64), precision, scale)
                                .map_or(DecodedScalar::Outlier, DecodedScalar::Decimal128)
                        }
                        NodeKind::Uint => {
                            scale_int_to_decimal128(i128::from(payload), precision, scale)
                                .map_or(DecodedScalar::Outlier, DecodedScalar::Decimal128)
                        }
                        NodeKind::Decimal64 => {
                            let src_scale = ((meta >> 8) & 0xFF) as i8;
                            if src_scale == scale
                                && i128::from(payload as i64).unsigned_abs()
                                    < 10u128.pow(u32::from(precision))
                            {
                                DecodedScalar::Decimal128(i128::from(payload as i64))
                            } else {
                                DecodedScalar::Outlier
                            }
                        }
                        _ => DecodedScalar::Outlier,
                    };
                }
                _ => {}
            }
            match kind {
                NodeKind::True | NodeKind::False => {
                    DecodedScalar::Value(VariantScalar::Bool(kind == NodeKind::True))
                }
                NodeKind::Int => DecodedScalar::Value(VariantScalar::I64(payload as i64)),
                NodeKind::Uint => match i64::try_from(payload) {
                    Ok(n) => DecodedScalar::Value(VariantScalar::I64(n)),
                    Err(_) if this.plan.is_strict() => DecodedScalar::Outlier,
                    Err(_) => DecodedScalar::Value(VariantScalar::F64(payload as f64)),
                },
                NodeKind::Float => {
                    let f = f64::from_bits(payload);
                    if f.is_finite() {
                        DecodedScalar::Value(VariantScalar::F64(f))
                    } else {
                        DecodedScalar::Outlier
                    }
                }
                _ => DecodedScalar::Outlier,
            }
        })
    }

    #[inline(always)]
    fn on_open(
        &mut self,
        mut regs: Self::Regs,
        _lo: u64,
        kind: NodeKind,
        _role: NodeRole,
    ) -> (Self::Regs, SinkAction) {
        if (regs.flags & FLAG_IN_VARIANT) != 0 {
            return if self
                .state
                .variant_enc
                .open_container(kind == NodeKind::Object)
            {
                (regs, SinkAction::Continue)
            } else {
                (regs, SinkAction::SkipSubtree)
            };
        }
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
        let slot = target as usize;
        if self.plan.leaf_specs[slot] == ColSpec::Dynamic
            && matches!(kind, NodeKind::Object | NodeKind::Array)
        {
            self.state.invalidate_pending(slot);
            bit_clear(&mut self.state.bad_type_leaves, target);
            self.state
                .variant_enc
                .reset(self.plan.dups == Duplicates::First);
            if self
                .state
                .variant_enc
                .open_container(kind == NodeKind::Object)
            {
                self.state.variant_slot = target;
                regs.flags |= FLAG_IN_VARIANT;
                return (regs, SinkAction::Continue);
            }
        }
        self.mark_leaf_seen(&mut regs, target);
        self.state.invalidate_pending(slot);
        reset_cell_default(&mut self.batch.columns[slot], self.row_idx);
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
        if (regs.flags & FLAG_IN_VARIANT) != 0 {
            if self.state.variant_enc.close_container() {
                return self.finish_variant_subtree(regs);
            }
            return (regs, SinkAction::Continue);
        }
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

#[inline]
fn scale_int_to_decimal128(val: i128, precision: u8, scale: i8) -> Option<i128> {
    if !(1..=38).contains(&precision) {
        return None;
    }
    if val == 0 {
        return Some(0);
    }
    let neg = val < 0;
    let mut mag = val.unsigned_abs();
    let shift = i32::from(scale);
    if shift > 0 {
        mag = mag.checked_mul(10u128.checked_pow(shift as u32)?)?;
    } else if shift < 0 {
        for _ in 0..(-shift) as u32 {
            if !mag.is_multiple_of(10) {
                return None;
            }
            mag /= 10;
        }
    }
    if mag >= 10u128.pow(u32::from(precision)) {
        return None;
    }
    let out = i128::try_from(mag).ok()?;
    Some(if neg { -out } else { out })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::ScalarValue;

    fn empty_batch(plan: &ProjectionPlan, cap: usize) -> VectorBatch<'static> {
        VectorBatch {
            columns: plan
                .schema()
                .iter()
                .map(|t| ColumnVector::new_empty(t.clone(), cap))
                .collect(),
            sel: None,
            raw_len: 0,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    }

    type TypedField<'a> = (&'a [u8], NodeKind, u64, u32);

    fn run_typed_rows(plan: &ProjectionPlan, rows: &[&[TypedField<'_>]]) -> VectorBatch<'static> {
        let mut state = ColumnarProjectState::new(plan);
        let mut batch = empty_batch(plan, rows.len());
        for fields in rows {
            let mut sink =
                ColumnarProjectSink::new(plan, &mut batch, &mut state, b"{}", None, None, 0);
            let mut regs = sink.init_regs();
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            for &(k, kind, payload, meta) in *fields {
                (regs, _) = sink.on_scalar_bytes(regs, k, NodeKind::String, NodeRole::Key, 0);
                (regs, _) = sink.on_typed_scalar(regs, payload, meta, kind, NodeRole::Value, 0);
            }
            (regs, _) = sink.on_close(regs, 1, NodeKind::Object);
            sink.finish_regs(regs);
        }
        state.finish_batch(&mut batch, None).unwrap();
        batch
    }

    #[test]
    fn typed_scalar_decimal_temporal_dispatch_and_type_preservation() {
        let plan = ProjectionPlan::compile_with_seed(
            &[
                (
                    &["dec"],
                    ColSpec::Decimal128 {
                        precision: 18,
                        scale: 2,
                    },
                ),
                (
                    &["dec_big"],
                    ColSpec::Decimal128 {
                        precision: 22,
                        scale: 2,
                    },
                ),
                (&["dt"], ColSpec::Date32),
                (
                    &["ts"],
                    ColSpec::Timestamp64 {
                        unit: TimeUnit::Millisecond,
                        tz_id: 0,
                    },
                ),
            ],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
            7,
        )
        .unwrap();

        let ts_ms_meta = (TimeUnit::Millisecond as u32) << 16;
        let batch = run_typed_rows(
            &plan,
            &[
                // Row 0: Int & Uint into Decimal128 (scaled by 10^2), valid Date32 & Timestamp64.
                &[
                    (b"dec", NodeKind::Uint, 42u64, 0),
                    (b"dec_big", NodeKind::Uint, u64::MAX, 0),
                    (b"dt", NodeKind::Date32, 19_782u64, 0),
                    (b"ts", NodeKind::Timestamp64, 1_500u64, ts_ms_meta),
                ],
                // Row 1: Incompatible Int into Date32 & Timestamp64, Float into Decimal128.
                &[
                    (b"dec", NodeKind::Float, 1.5f64.to_bits(), 0),
                    (b"dt", NodeKind::Int, 123u64, 0),
                    (b"ts", NodeKind::Int, 999u64, 0),
                ],
                // Row 2: Subsequent valid typed rows must remain intact (no Variant promotion).
                &[
                    (b"dec", NodeKind::Int, (-7i64) as u64, 0),
                    (b"dt", NodeKind::Date32, 20_000u64, 0),
                    (b"ts", NodeKind::Timestamp64, 2_500u64, ts_ms_meta),
                ],
            ],
        );

        assert_eq!(
            batch.columns[0].slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: 4200,
                precision: 18,
                scale: 2,
            }
        );
        assert_eq!(
            batch.columns[1].slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: i128::from(u64::MAX) * 100,
                precision: 22,
                scale: 2,
            }
        );
        assert_eq!(
            batch.columns[2].slice_row_typed_scalar(0),
            ScalarValue::Date32(19_782)
        );
        assert_eq!(
            batch.columns[3].slice_row_typed_scalar(0),
            ScalarValue::Timestamp64 {
                ticks: 1_500,
                tz_id: 0,
                unit: TimeUnit::Millisecond,
            }
        );
        assert!(batch.is_outlier(1));
        assert!(matches!(batch.columns[0].data, ColumnData::FlatI64(_)));
        assert!(matches!(batch.columns[2].data, ColumnData::FlatI32(_)));
        assert!(matches!(batch.columns[3].data, ColumnData::FlatI64(_)));
        assert_eq!(
            batch.columns[0].slice_row_typed_scalar(2),
            ScalarValue::Decimal128 {
                value: -700,
                precision: 18,
                scale: 2,
            }
        );
        assert_eq!(
            batch.columns[2].slice_row_typed_scalar(2),
            ScalarValue::Date32(20_000)
        );
        assert_eq!(
            batch.columns[3].slice_row_typed_scalar(2),
            ScalarValue::Timestamp64 {
                ticks: 2_500,
                tz_id: 0,
                unit: TimeUnit::Millisecond,
            }
        );
    }

    #[test]
    fn dynamic_container_failures_mark_row_as_outlier() {
        let plan = ProjectionPlan::compile_with_seed(
            &[(&["v"], ColSpec::Dynamic)],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
            13,
        )
        .unwrap();
        let mut state = ColumnarProjectState::new(&plan);
        let mut batch = empty_batch(&plan, 5);

        // Row 0: overflowing JSON number inside Dynamic object.
        {
            let mut sink =
                ColumnarProjectSink::new(&plan, &mut batch, &mut state, b"{}", None, None, 0);
            let mut regs = sink.init_regs();
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            (regs, _) = sink.on_scalar_bytes(regs, b"v", NodeKind::String, NodeRole::Key, 0);
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            (regs, _) = sink.on_scalar_bytes(regs, b"k", NodeKind::String, NodeRole::Key, 0);
            (regs, _) = sink.on_scalar_bytes(
                regs,
                b"1e999",
                NodeKind::Number,
                NodeRole::Value,
                node_flags::HAS_FRAC_OR_EXP,
            );
            (regs, _) = sink.on_close(regs, 1, NodeKind::Object);
            (regs, _) = sink.on_close(regs, 1, NodeKind::Object);
            sink.finish_regs(regs);
        }
        // Row 1: non-finite typed float inside Dynamic array.
        {
            let mut sink =
                ColumnarProjectSink::new(&plan, &mut batch, &mut state, b"{}", None, None, 0);
            let mut regs = sink.init_regs();
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            (regs, _) = sink.on_scalar_bytes(regs, b"v", NodeKind::String, NodeRole::Key, 0);
            (regs, _) = sink.on_open(regs, 0, NodeKind::Array, NodeRole::Value);
            (regs, _) = sink.on_typed_scalar(
                regs,
                f64::NAN.to_bits(),
                0,
                NodeKind::Float,
                NodeRole::Value,
                0,
            );
            (regs, _) = sink.on_close(regs, 1, NodeKind::Array);
            (regs, _) = sink.on_close(regs, 1, NodeKind::Object);
            sink.finish_regs(regs);
        }
        // Row 2: overflowing Timestamp64 inside Dynamic array.
        {
            let mut sink =
                ColumnarProjectSink::new(&plan, &mut batch, &mut state, b"{}", None, None, 0);
            let mut regs = sink.init_regs();
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            (regs, _) = sink.on_scalar_bytes(regs, b"v", NodeKind::String, NodeRole::Key, 0);
            (regs, _) = sink.on_open(regs, 0, NodeKind::Array, NodeRole::Value);
            (regs, _) = sink.on_typed_scalar(
                regs,
                i64::MAX as u64,
                0, // TimeUnit::Second
                NodeKind::Timestamp64,
                NodeRole::Value,
                0,
            );
            (regs, _) = sink.on_close(regs, 1, NodeKind::Array);
            (regs, _) = sink.on_close(regs, 1, NodeKind::Object);
            sink.finish_regs(regs);
        }
        // Row 3: invalid escaped key inside Dynamic object.
        {
            let mut sink =
                ColumnarProjectSink::new(&plan, &mut batch, &mut state, b"{}", None, None, 0);
            let mut regs = sink.init_regs();
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            (regs, _) = sink.on_scalar_bytes(regs, b"v", NodeKind::String, NodeRole::Key, 0);
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            (regs, _) = sink.on_scalar_bytes(
                regs,
                b"\\x",
                NodeKind::String,
                NodeRole::Key,
                node_flags::NEEDS_DECODE,
            );
            (regs, _) = sink.on_typed_scalar(regs, 1, 0, NodeKind::Int, NodeRole::Value, 0);
            (regs, _) = sink.on_close(regs, 1, NodeKind::Object);
            (regs, _) = sink.on_close(regs, 1, NodeKind::Object);
            sink.finish_regs(regs);
        }
        // Row 4: non-string typed key inside Dynamic object.
        {
            let mut sink =
                ColumnarProjectSink::new(&plan, &mut batch, &mut state, b"{}", None, None, 0);
            let mut regs = sink.init_regs();
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            (regs, _) = sink.on_scalar_bytes(regs, b"v", NodeKind::String, NodeRole::Key, 0);
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            (regs, _) = sink.on_typed_scalar(regs, 7, 0, NodeKind::Int, NodeRole::Key, 0);
            (regs, _) = sink.on_typed_scalar(regs, 1, 0, NodeKind::Int, NodeRole::Value, 0);
            (regs, _) = sink.on_close(regs, 1, NodeKind::Object);
            (regs, _) = sink.on_close(regs, 1, NodeKind::Object);
            sink.finish_regs(regs);
        }

        state.finish_batch(&mut batch, None).unwrap();
        for r in 0..5 {
            assert!(batch.is_outlier(r), "row {r} must be flagged as outlier");
        }
    }
}
