//! Parquet VARIANT v1 columnar storage ([`VariantColumn`]), self-describing `no_std` binary
//! encoder, zero-allocation [`VariantRef`] cursor, and cross-batch schema-drift promotion
//! ([`merge_and_promote`]).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::hash::{
    cmp_i64_f64, cmp_u64_f64, f64_to_sortable_u64, hash_array_init, hash_array_step, hash_bool,
    hash_bytes, hash_null_key, hash_numeric_decimal128, hash_numeric_f64, hash_numeric_i64,
    hash_object_init, hash_object_step, runtime_hash_seed,
};
use super::predicate::{CmpOp, PredicateOp, cmp_decimal_vs_f64, cmp_decimal128_exact};
use super::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys,
    LogicalType, MAX_BUFFER_CHUNK_BYTES, ScalarValue, StringView, TimeUnit, ValidityBitmap,
    timestamp_to_nanos,
};
use crate::host::Rng;

/// Minimal Parquet VARIANT v1 metadata for values containing no object keys.
pub const VARIANT_EMPTY_METADATA: [u8; 3] = [0x01, 0x00, 0x00];

const BASIC_PRIMITIVE: u8 = 0;
const BASIC_SHORT_STRING: u8 = 1;
const BASIC_OBJECT: u8 = 2;
const BASIC_ARRAY: u8 = 3;

const PRIM_NULL: u8 = 0;
const PRIM_TRUE: u8 = 1;
const PRIM_FALSE: u8 = 2;
const PRIM_INT8: u8 = 3;
const PRIM_INT16: u8 = 4;
const PRIM_INT32: u8 = 5;
const PRIM_INT64: u8 = 6;
const PRIM_DOUBLE: u8 = 7;
const PRIM_DECIMAL4: u8 = 8;
const PRIM_DECIMAL8: u8 = 9;
const PRIM_DECIMAL16: u8 = 10;
const PRIM_DATE: u8 = 11;
const PRIM_TIMESTAMP_UTC_MICROS: u8 = 12;
const PRIM_TIMESTAMP_NTZ_MICROS: u8 = 13;
const PRIM_FLOAT: u8 = 14;
const PRIM_BINARY: u8 = 15;
const PRIM_LONG_STRING: u8 = 16;
const PRIM_TIMESTAMP_UTC_NANOS: u8 = 18;
const PRIM_TIMESTAMP_NTZ_NANOS: u8 = 19;

const VARIANT_NULL_BYTE: u8 = (PRIM_NULL << 2) | BASIC_PRIMITIVE;
const F64_EXACT_INT_LIMIT: u64 = 1u64 << 53;
/// Maximum permitted nesting depth for Parquet VARIANT v1 containers.
pub(crate) const MAX_VARIANT_DEPTH: usize = 128;

/// Unpacks a length-prefixed Parquet VARIANT v1 payload (`[meta_len: u32 LE][metadata][value]`).
#[inline]
#[must_use]
pub(crate) fn decode_variant_framed(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let meta_len = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
    if meta_len < VARIANT_EMPTY_METADATA.len() {
        return None;
    }
    let end = 4usize.checked_add(meta_len)?;
    let meta = bytes.get(4..end)?;
    VariantMetadata::parse(meta)?;
    Some((meta, &bytes[end..]))
}

#[inline(always)]
const fn make_header(basic_type: u8, value_header: u8) -> u8 {
    (value_header << 2) | (basic_type & 0x03)
}

#[inline(always)]
const fn uint_byte_size(max_val: usize) -> u8 {
    if max_val <= 0xFF {
        1
    } else if max_val <= 0xFFFF {
        2
    } else if max_val <= 0xFF_FFFF {
        3
    } else {
        4
    }
}

#[inline(always)]
fn write_le_uint(out: &mut Vec<u8>, val: u32, size: u8) {
    out.extend_from_slice(&val.to_le_bytes()[..size as usize]);
}

#[inline(always)]
fn read_le_uint(data: &[u8], off: usize, size: u8) -> Option<u32> {
    let s = data.get(off..off.checked_add(size as usize)?)?;
    Some(match size {
        1 => u32::from(s[0]),
        2 => u32::from(u16::from_le_bytes([s[0], s[1]])),
        3 => u32::from(s[0]) | (u32::from(s[1]) << 8) | (u32::from(s[2]) << 16),
        4 => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        _ => return None,
    })
}

#[inline(always)]
fn read_offset_slice(
    data: &[u8],
    offsets_start: usize,
    idx: usize,
    off_size: u8,
    values_start: usize,
) -> Option<&[u8]> {
    let os = off_size as usize;
    let o0 = offsets_start.checked_add(idx.checked_mul(os)?)?;
    let s = read_le_uint(data, o0, off_size)? as usize;
    let e = read_le_uint(data, o0.checked_add(os)?, off_size)? as usize;
    if e < s {
        return None;
    }
    data.get(values_start.checked_add(s)?..values_start.checked_add(e)?)
}

fn write_offsets_and_slices<'a>(
    out: &mut Vec<u8>,
    off_size: u8,
    slices: impl Iterator<Item = &'a [u8]> + Clone,
) {
    let mut acc = 0u32;
    write_le_uint(out, 0, off_size);
    for s in slices.clone() {
        acc += s.len() as u32;
        write_le_uint(out, acc, off_size);
    }
    for s in slices {
        out.extend_from_slice(s);
    }
}

/// Dialect-neutral numeric schema-drift promotion policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NumericDriftMode {
    /// Widen `Int64 + Float64 -> Float64` only when no valid integer has `|v| > 2^53`; else variant.
    #[default]
    Sql3vl,
    /// Preserve exact integer vs float identity (`Jq2vl` / `Sq`): always promote to [`VariantColumn`].
    StrictExact,
}

/// Zero-allocation parsed view over Parquet VARIANT v1 metadata bytes.
#[derive(Debug, Clone, Copy)]
pub struct VariantMetadata<'a> {
    raw: &'a [u8],
    sorted: bool,
    off_size: u8,
    dict_size: u32,
    offsets_start: usize,
    bytes_start: usize,
}

impl<'a> VariantMetadata<'a> {
    /// Parses Parquet VARIANT v1 metadata bytes without allocating.
    #[inline]
    #[must_use]
    pub fn parse(raw: &'a [u8]) -> Option<Self> {
        let hdr = *raw.first()?;
        if (hdr & 0x0F) != 1 {
            return None;
        }
        let sorted = ((hdr >> 4) & 1) != 0;
        let off_size = ((hdr >> 6) & 3) + 1;
        let dict_size = read_le_uint(raw, 1, off_size)?;
        let offsets_start = 1 + off_size as usize;
        let bytes_start = offsets_start.checked_add(
            (dict_size as usize)
                .checked_add(1)?
                .checked_mul(off_size as usize)?,
        )?;
        (bytes_start <= raw.len()).then_some(Self {
            raw,
            sorted,
            off_size,
            dict_size,
            offsets_start,
            bytes_start,
        })
    }

    /// Returns the number of field names stored in the metadata dictionary.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.dict_size as usize
    }

    /// Returns `true` if the metadata dictionary has zero entries.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.dict_size == 0
    }

    /// Returns `true` if dictionary entries are sorted lexicographically.
    #[inline]
    #[must_use]
    pub const fn is_sorted(&self) -> bool {
        self.sorted
    }

    /// Returns the UTF-8 field name bytes for `field_id` in O(1), or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get_key(&self, field_id: u32) -> Option<&'a [u8]> {
        (field_id < self.dict_size).then_some(())?;
        read_offset_slice(
            self.raw,
            self.offsets_start,
            field_id as usize,
            self.off_size,
            self.bytes_start,
        )
    }

    /// Looks up `name` in the dictionary, using binary search when `is_sorted()`.
    #[must_use]
    pub fn find_key(&self, name: &[u8]) -> Option<u32> {
        if self.sorted {
            let (mut lo, mut hi) = (0u32, self.dict_size);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                match self.get_key(mid)?.cmp(name) {
                    Ordering::Equal => return Some(mid),
                    Ordering::Less => lo = mid + 1,
                    Ordering::Greater => hi = mid,
                }
            }
            None
        } else {
            (0..self.dict_size).find(|&id| self.get_key(id) == Some(name))
        }
    }
}

/// Encodes a sorted deduplicated slice of UTF-8 field names into Parquet VARIANT v1 metadata bytes.
#[must_use]
pub fn encode_variant_metadata(sorted_unique_keys: &[&[u8]]) -> Vec<u8> {
    if sorted_unique_keys.is_empty() {
        return VARIANT_EMPTY_METADATA.to_vec();
    }
    let total_bytes: usize = sorted_unique_keys.iter().map(|k| k.len()).sum();
    let off_size = uint_byte_size(total_bytes.max(sorted_unique_keys.len()));
    let mut out =
        Vec::with_capacity(1 + (sorted_unique_keys.len() + 2) * (off_size as usize) + total_bytes);
    out.push(1u8 | (1u8 << 4) | ((off_size - 1) << 6));
    write_le_uint(&mut out, sorted_unique_keys.len() as u32, off_size);
    write_offsets_and_slices(&mut out, off_size, sorted_unique_keys.iter().copied());
    out
}

/// Dictionary builder producing sorted Parquet VARIANT v1 metadata and remapping IDs.
#[derive(Debug)]
pub struct VariantMetadataBuilder {
    keys: Vec<Vec<u8>>,
    index: Vec<u32>,
    seed: u64,
}

impl Default for VariantMetadataBuilder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl VariantMetadataBuilder {
    /// Creates an empty metadata builder with a runtime-seeded hash table.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::with_seed(runtime_hash_seed(0x517c_c1b7_2722_0a95))
    }

    /// Creates an empty metadata builder using an explicit 64-bit hash `seed`.
    #[inline]
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        Self {
            keys: Vec::new(),
            index: Vec::new(),
            seed,
        }
    }

    /// Creates an empty metadata builder seeded from a caller-provided [`Rng`].
    #[inline]
    #[must_use]
    pub fn with_rng(rng: &mut impl Rng) -> Self {
        Self::with_seed(rng.next_u64())
    }

    fn grow_index(&mut self) {
        let cap = (self.keys.len() * 2).max(16).next_power_of_two();
        let mask = cap - 1;
        let mut table = vec![u32::MAX; cap];
        for (i, k) in self.keys.iter().enumerate() {
            let mut slot = (hash_bytes(k, self.seed) as usize) & mask;
            while table[slot] != u32::MAX {
                slot = (slot + 1) & mask;
            }
            table[slot] = i as u32;
        }
        self.index = table;
    }

    /// Interns `key` and returns its temporary insertion-order ID.
    pub fn intern(&mut self, key: &[u8]) -> u32 {
        if self.keys.len() <= 8 && self.index.is_empty() {
            if let Some(pos) = self.keys.iter().position(|k| k.as_slice() == key) {
                return pos as u32;
            }
            let id = self.keys.len() as u32;
            self.keys.push(key.to_vec());
            if self.keys.len() > 8 {
                self.grow_index();
            }
            return id;
        }
        if (self.keys.len() + 1) * 2 > self.index.len() {
            self.grow_index();
        }
        let mask = self.index.len() - 1;
        let mut slot = (hash_bytes(key, self.seed) as usize) & mask;
        loop {
            let entry = self.index[slot];
            if entry == u32::MAX {
                let id = self.keys.len() as u32;
                self.keys.push(key.to_vec());
                self.index[slot] = id;
                return id;
            }
            if self.keys[entry as usize].as_slice() == key {
                return entry;
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Clears all interned keys while retaining allocated capacities for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.keys.clear();
        self.index.clear();
    }

    /// Finalizes sorted VARIANT v1 metadata bytes into `meta_out` and temporary-to-sorted ID
    /// remapping into `remap_out` without consuming `self`.
    pub fn finish_into(&self, meta_out: &mut Vec<u8>, remap_out: &mut Vec<u32>) {
        meta_out.clear();
        remap_out.clear();
        if self.keys.is_empty() {
            meta_out.extend_from_slice(&VARIANT_EMPTY_METADATA);
            return;
        }
        let mut order: Vec<u32> = (0..self.keys.len() as u32).collect();
        order.sort_unstable_by(|&a, &b| self.keys[a as usize].cmp(&self.keys[b as usize]));
        remap_out.resize(self.keys.len(), 0);
        let mut sorted_refs: Vec<&[u8]> = Vec::with_capacity(self.keys.len());
        for (sorted_id, &temp_id) in order.iter().enumerate() {
            remap_out[temp_id as usize] = sorted_id as u32;
            sorted_refs.push(self.keys[temp_id as usize].as_slice());
        }
        let total_bytes: usize = sorted_refs.iter().map(|k| k.len()).sum();
        let off_size = uint_byte_size(total_bytes.max(sorted_refs.len()));
        meta_out.reserve(1 + (sorted_refs.len() + 2) * (off_size as usize) + total_bytes);
        meta_out.push(1u8 | (1u8 << 4) | ((off_size - 1) << 6));
        write_le_uint(meta_out, sorted_refs.len() as u32, off_size);
        write_offsets_and_slices(meta_out, off_size, sorted_refs.iter().copied());
    }

    /// Finalizes sorted VARIANT v1 metadata bytes plus a table mapping `temp_id -> sorted_id`.
    #[must_use]
    pub fn finish(self) -> (Vec<u8>, Vec<u32>) {
        let (mut meta, mut remap) = (Vec::new(), Vec::new());
        self.finish_into(&mut meta, &mut remap);
        (meta, remap)
    }
}

#[derive(Clone, Copy)]
enum SubtreeNode {
    Raw { off: u32, len: u32 },
    Array { start: u32, len: u32 },
    Object { start: u32, len: u32 },
}

struct SubtreeFrame {
    is_object: bool,
    entry_base: usize,
    pending_key: Option<u32>,
}

/// Reusable streaming Parquet VARIANT v1 subtree encoder driven directly from parser callbacks
/// without materializing an intermediate [`crate::model::TreeTape`].
///
/// Records scalars straight into a flat primitive buffer and closes containers in strict
/// post-order so final serialization completes in one iterative forward pass with sorted
/// [`VariantMetadata`] field IDs.
pub struct VariantSubtreeEncoder {
    meta: VariantMetadataBuilder,
    scalars: Vec<u8>,
    nodes: Vec<SubtreeNode>,
    children: Vec<(u32, u32)>,
    entry_stack: Vec<(u32, u32)>,
    frames: Vec<SubtreeFrame>,
    remap: Vec<u32>,
    val_slab: Vec<u8>,
    node_spans: Vec<(bool, u32, u32)>,
    dedup_slots: Vec<(u32, u32)>,
    dedup_gen: u32,
    keep_first_dup: bool,
    has_dups: bool,
    failed: bool,
}

impl Default for VariantSubtreeEncoder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl VariantSubtreeEncoder {
    /// Creates an empty reusable streaming subtree encoder.
    #[must_use]
    pub fn new() -> Self {
        Self::with_seed(runtime_hash_seed(0x9e37_79b9_7f4a_7c15))
    }

    /// Creates an empty reusable streaming subtree encoder with an explicit metadata hash `seed`.
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        Self {
            meta: VariantMetadataBuilder::with_seed(seed),
            scalars: Vec::new(),
            nodes: Vec::new(),
            children: Vec::new(),
            entry_stack: Vec::new(),
            frames: Vec::new(),
            remap: Vec::new(),
            val_slab: Vec::new(),
            node_spans: Vec::new(),
            dedup_slots: Vec::new(),
            dedup_gen: 0,
            keep_first_dup: false,
            has_dups: false,
            failed: false,
        }
    }

    /// Resets encoder state for the next subtree while retaining allocated capacities.
    #[inline]
    pub fn reset(&mut self, keep_first_dup: bool) {
        self.meta.clear();
        self.scalars.clear();
        self.nodes.clear();
        self.children.clear();
        self.entry_stack.clear();
        self.frames.clear();
        self.keep_first_dup = keep_first_dup;
        self.has_dups = false;
        self.failed = false;
    }

    /// Marks the active subtree as failed so [`Self::finish_into`] returns `false`.
    #[inline]
    pub fn mark_failed(&mut self) {
        self.failed = true;
    }

    /// Opens a nested object (`is_object == true`) or array (`is_object == false`).
    #[inline]
    pub fn open_container(&mut self, is_object: bool) -> bool {
        if self.failed || self.frames.len() >= MAX_VARIANT_DEPTH {
            self.failed = true;
            return false;
        }
        self.frames.push(SubtreeFrame {
            is_object,
            entry_base: self.entry_stack.len(),
            pending_key: None,
        });
        true
    }

    /// Records the next object member key in the active object frame.
    #[inline]
    pub fn push_key(&mut self, key: &[u8]) {
        if self.failed {
            return;
        }
        let tid = self.meta.intern(key);
        if let Some(f) = self.frames.last_mut()
            && f.is_object
        {
            f.pending_key = Some(tid);
        }
    }

    #[inline]
    fn attach_node(&mut self, node_idx: u32) {
        if let Some(f) = self.frames.last_mut() {
            let key = if f.is_object {
                let Some(k) = f.pending_key.take() else {
                    self.failed = true;
                    return;
                };
                k
            } else {
                0
            };
            self.entry_stack.push((key, node_idx));
        }
    }

    /// Encodes a primitive scalar into the active subtree using `enc`.
    #[inline]
    pub fn push_scalar_with(&mut self, enc: impl FnOnce(&mut Vec<u8>)) {
        if self.failed {
            return;
        }
        let off = self.scalars.len();
        enc(&mut self.scalars);
        let len = self.scalars.len() - off;
        let (Ok(o), Ok(l), Ok(ni)) = (
            u32::try_from(off),
            u32::try_from(len),
            u32::try_from(self.nodes.len()),
        ) else {
            self.failed = true;
            return;
        };
        self.nodes.push(SubtreeNode::Raw { off: o, len: l });
        self.attach_node(ni);
    }

    /// Encodes a signed 64-bit integer using the narrowest Parquet VARIANT integer width.
    #[inline]
    pub fn push_i64(&mut self, v: i64) {
        self.push_scalar_with(|out| {
            if let Ok(n) = i8::try_from(v) {
                variant_enc::encode_i8(out, n);
            } else if let Ok(n) = i16::try_from(v) {
                variant_enc::encode_i16(out, n);
            } else if let Ok(n) = i32::try_from(v) {
                variant_enc::encode_i32(out, n);
            } else {
                variant_enc::encode_i64(out, v);
            }
        });
    }

    /// Closes the innermost open container; returns `true` once the root container has closed.
    #[inline]
    pub fn close_container(&mut self) -> bool {
        let Some(frame) = self.frames.pop() else {
            return true;
        };
        if self.failed {
            self.entry_stack.truncate(frame.entry_base);
            return self.frames.is_empty();
        }
        let start = self.children.len();
        if frame.is_object {
            let entries = &self.entry_stack[frame.entry_base..];
            if entries.len() <= 16 {
                for &(k, ni) in entries {
                    if let Some(ex) = self.children[start..].iter_mut().find(|(ek, _)| *ek == k) {
                        self.has_dups = true;
                        if !self.keep_first_dup {
                            ex.1 = ni;
                        }
                    } else {
                        self.children.push((k, ni));
                    }
                }
            } else {
                self.dedup_gen = self.dedup_gen.wrapping_add(1);
                if self.dedup_gen == 0 {
                    self.dedup_slots.fill((0, 0));
                    self.dedup_gen = 1;
                }
                if self.dedup_slots.len() < self.meta.keys.len() {
                    self.dedup_slots.resize(self.meta.keys.len(), (0, 0));
                }
                let epoch = self.dedup_gen;
                for &(k, ni) in entries {
                    let slot = &mut self.dedup_slots[k as usize];
                    if slot.0 == epoch {
                        self.has_dups = true;
                        if !self.keep_first_dup {
                            self.children[slot.1 as usize].1 = ni;
                        }
                    } else {
                        *slot = (epoch, self.children.len() as u32);
                        self.children.push((k, ni));
                    }
                }
            }
        } else {
            self.children
                .extend_from_slice(&self.entry_stack[frame.entry_base..]);
        }
        self.entry_stack.truncate(frame.entry_base);
        let (Ok(s32), Ok(l32), Ok(ni)) = (
            u32::try_from(start),
            u32::try_from(self.children.len() - start),
            u32::try_from(self.nodes.len()),
        ) else {
            self.failed = true;
            return self.frames.is_empty();
        };
        self.nodes.push(if frame.is_object {
            SubtreeNode::Object {
                start: s32,
                len: l32,
            }
        } else {
            SubtreeNode::Array {
                start: s32,
                len: l32,
            }
        });
        self.attach_node(ni);
        self.frames.is_empty()
    }

    /// Serializes the completed subtree into Parquet VARIANT v1 `(meta_out, val_out)` bytes in one
    /// iterative bottom-up pass. Returns `false` if encoding failed or no value was emitted.
    pub fn finish_into(&mut self, meta_out: &mut Vec<u8>, val_out: &mut Vec<u8>) -> bool {
        meta_out.clear();
        val_out.clear();
        if self.failed || !self.frames.is_empty() || self.nodes.is_empty() {
            return false;
        }
        self.meta.finish_into(meta_out, &mut self.remap);
        self.val_slab.clear();
        self.node_spans.clear();
        self.node_spans.reserve(self.nodes.len());
        let live = self.has_dups.then(|| {
            let mut mark = vec![false; self.nodes.len()];
            let root = self.nodes.len() - 1;
            mark[root] = true;
            let mut stack = vec![root];
            while let Some(idx) = stack.pop() {
                if let SubtreeNode::Array { start, len } | SubtreeNode::Object { start, len } =
                    self.nodes[idx]
                {
                    for &(_, cidx) in &self.children[start as usize..start as usize + len as usize]
                    {
                        let ci = cidx as usize;
                        if !mark[ci] {
                            mark[ci] = true;
                            stack.push(ci);
                        }
                    }
                }
            }
            mark
        });
        let mut order: Vec<(u32, usize)> = Vec::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            if live.as_ref().is_some_and(|m| !m[idx]) {
                self.node_spans.push((true, 0, 0));
                continue;
            }
            match *node {
                SubtreeNode::Raw { off, len } => self.node_spans.push((true, off, len)),
                SubtreeNode::Array { start, len } | SubtreeNode::Object { start, len } => {
                    let is_obj = matches!(node, SubtreeNode::Object { .. });
                    let slice = &self.children[start as usize..start as usize + len as usize];
                    order.clear();
                    let (mut total, mut max_id) = (0usize, 0usize);
                    for &(tid, cidx) in slice {
                        let sid = if is_obj { self.remap[tid as usize] } else { 0 };
                        max_id = max_id.max(sid as usize);
                        let Some(next) =
                            total.checked_add(self.node_spans[cidx as usize].2 as usize)
                        else {
                            return false;
                        };
                        total = next;
                        order.push((sid, cidx as usize));
                    }
                    if u32::try_from(total).is_err() {
                        return false;
                    }
                    if is_obj {
                        order.sort_unstable_by_key(|&(sid, _)| sid);
                    }
                    let (off_sz, id_sz) = (uint_byte_size(total), uint_byte_size(max_id));
                    let out_off = self.val_slab.len();
                    let large = u8::from(order.len() > 255);
                    self.val_slab.push(if is_obj {
                        make_header(
                            BASIC_OBJECT,
                            (off_sz - 1) | ((id_sz - 1) << 2) | (large << 4),
                        )
                    } else {
                        make_header(BASIC_ARRAY, (off_sz - 1) | (large << 2))
                    });
                    variant_enc::write_container_len(&mut self.val_slab, order.len());
                    if is_obj {
                        for &(sid, _) in &order {
                            write_le_uint(&mut self.val_slab, sid, id_sz);
                        }
                    }
                    let mut acc = 0u32;
                    write_le_uint(&mut self.val_slab, 0, off_sz);
                    for &(_, cidx) in &order {
                        acc += self.node_spans[cidx].2;
                        write_le_uint(&mut self.val_slab, acc, off_sz);
                    }
                    for &(_, cidx) in &order {
                        let (is_s, co, cl) = self.node_spans[cidx];
                        let range = co as usize..co as usize + cl as usize;
                        if is_s {
                            self.val_slab.extend_from_slice(&self.scalars[range]);
                        } else {
                            self.val_slab.extend_from_within(range);
                        }
                    }
                    let (Ok(o32), Ok(l32)) = (
                        u32::try_from(out_off),
                        u32::try_from(self.val_slab.len() - out_off),
                    ) else {
                        return false;
                    };
                    self.node_spans.push((false, o32, l32));
                }
            }
        }
        let Some(&(is_s, ro, rl)) = self.node_spans.last() else {
            return false;
        };
        let range = ro as usize..ro as usize + rl as usize;
        val_out.extend_from_slice(if is_s {
            &self.scalars[range]
        } else {
            &self.val_slab[range]
        });
        true
    }
}

/// Zero-`unsafe` Parquet VARIANT v1 primitive and container encoder helpers.
pub mod variant_enc {
    use super::*;

    /// Encodes `null` (1 byte).
    #[inline]
    pub fn encode_null(out: &mut Vec<u8>) {
        out.push(VARIANT_NULL_BYTE);
    }

    /// Encodes a boolean (1 byte).
    #[inline]
    pub fn encode_bool(out: &mut Vec<u8>, v: bool) {
        out.push(make_header(
            BASIC_PRIMITIVE,
            if v { PRIM_TRUE } else { PRIM_FALSE },
        ));
    }

    macro_rules! enc_fixed {
        ($(#[doc = $doc:literal] $name:ident($ty:ty, $prim:expr);)+) => {
            $(
                #[doc = $doc]
                #[inline]
                pub fn $name(out: &mut Vec<u8>, v: $ty) {
                    out.push(make_header(BASIC_PRIMITIVE, $prim));
                    out.extend_from_slice(&v.to_le_bytes());
                }
            )+
        };
    }

    enc_fixed! {
        /// Encodes an `i8` (2 bytes).
        encode_i8(i8, PRIM_INT8);
        /// Encodes an `i16` (3 bytes).
        encode_i16(i16, PRIM_INT16);
        /// Encodes an `i32` (5 bytes).
        encode_i32(i32, PRIM_INT32);
        /// Encodes an `i64` (9 bytes).
        encode_i64(i64, PRIM_INT64);
        /// Encodes an IEEE-754 `f64` (9 bytes).
        encode_f64(f64, PRIM_DOUBLE);
        /// Encodes a `Date32` (days since Unix epoch, 5 bytes).
        encode_date32(i32, PRIM_DATE);
    }

    macro_rules! enc_dec {
        ($(#[doc = $doc:literal] $name:ident($ty:ty, $prec:expr, $prim:expr);)+) => {
            $(
                #[doc = $doc]
                #[inline]
                pub fn $name(out: &mut Vec<u8>, value: $ty, scale: i8) {
                    if scale < 0 {
                        encode_decimal(out, i128::from(value), $prec, scale);
                        return;
                    }
                    out.push(make_header(BASIC_PRIMITIVE, $prim));
                    out.push(scale as u8);
                    out.extend_from_slice(&value.to_le_bytes());
                }
            )+
        };
    }

    enc_dec! {
        /// Encodes a `Decimal4` (`scale: i8`, `value: i32`), normalizing negative scales.
        encode_decimal4(i32, 9, PRIM_DECIMAL4);
        /// Encodes a `Decimal8` (`scale: i8`, `value: i64`), normalizing negative scales.
        encode_decimal8(i64, 18, PRIM_DECIMAL8);
        /// Encodes a `Decimal16` (`scale: i8`, `value: i128`), normalizing negative scales.
        encode_decimal16(i128, 38, PRIM_DECIMAL16);
    }

    /// Encodes a `Decimal(precision, scale)` using the narrowest matching VARIANT decimal width.
    #[inline]
    pub fn encode_decimal(out: &mut Vec<u8>, value: i128, precision: u8, scale: i8) {
        let (norm_val, norm_scale, norm_prec) = if scale < 0 {
            if value == 0 {
                (0i128, 0i8, precision)
            } else {
                let shift = (-i32::from(scale)) as u32;
                match 10i128.checked_pow(shift).and_then(|p| value.checked_mul(p)) {
                    Some(scaled) => (scaled, 0i8, 38u8),
                    None => {
                        let mut s = alloc::format!("{value}");
                        s.extend(core::iter::repeat_n('0', shift as usize));
                        encode_str(out, s.as_bytes());
                        return;
                    }
                }
            }
        } else {
            (value, scale, precision)
        };
        if norm_prec <= 9
            && let Ok(v) = i32::try_from(norm_val)
        {
            encode_decimal4(out, v, norm_scale);
        } else if norm_prec <= 18
            && let Ok(v) = i64::try_from(norm_val)
        {
            encode_decimal8(out, v, norm_scale);
        } else {
            encode_decimal16(out, norm_val, norm_scale);
        }
    }

    /// Encodes a `Timestamp64` into Parquet VARIANT v1 UTC or NTZ micros/nanos (9 bytes).
    #[inline]
    #[must_use]
    pub fn encode_timestamp64(out: &mut Vec<u8>, ticks: i64, tz_id: u16, unit: TimeUnit) -> bool {
        let is_utc = tz_id != 0;
        let (prim_us, prim_ns) = if is_utc {
            (PRIM_TIMESTAMP_UTC_MICROS, PRIM_TIMESTAMP_UTC_NANOS)
        } else {
            (PRIM_TIMESTAMP_NTZ_MICROS, PRIM_TIMESTAMP_NTZ_NANOS)
        };
        let (prim, val) = match unit {
            TimeUnit::Microsecond => (prim_us, ticks),
            TimeUnit::Nanosecond => (prim_ns, ticks),
            TimeUnit::Millisecond => match ticks.checked_mul(1_000) {
                Some(v) => (prim_us, v),
                None => return false,
            },
            TimeUnit::Second => match ticks.checked_mul(1_000_000) {
                Some(v) => (prim_us, v),
                None => return false,
            },
        };
        out.push(make_header(BASIC_PRIMITIVE, prim));
        out.extend_from_slice(&val.to_le_bytes());
        true
    }

    /// Encodes a UTF-8 string using `ShortString` (`<= 63 B`) or `LongString` (`>= 64 B`).
    #[inline]
    pub fn encode_str(out: &mut Vec<u8>, bytes: &[u8]) {
        if bytes.len() <= 63 {
            out.push(make_header(BASIC_SHORT_STRING, bytes.len() as u8));
        } else {
            out.push(make_header(BASIC_PRIMITIVE, PRIM_LONG_STRING));
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        }
        out.extend_from_slice(bytes);
    }

    /// Encodes a binary payload (`PRIM_BINARY`).
    #[inline]
    pub fn encode_binary(out: &mut Vec<u8>, bytes: &[u8]) {
        out.push(make_header(BASIC_PRIMITIVE, PRIM_BINARY));
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
    }

    #[inline]
    pub(super) fn write_container_len(out: &mut Vec<u8>, len: usize) {
        if len > 255 {
            out.extend_from_slice(&(len as u32).to_le_bytes());
        } else {
            out.push(len as u8);
        }
    }

    /// Encodes an array of already-encoded VARIANT element byte slices.
    pub fn encode_array(out: &mut Vec<u8>, elems: &[&[u8]]) {
        let off_size = uint_byte_size(elems.iter().map(|e| e.len()).sum());
        out.push(make_header(
            BASIC_ARRAY,
            (off_size - 1) | (u8::from(elems.len() > 255) << 2),
        ));
        write_container_len(out, elems.len());
        write_offsets_and_slices(out, off_size, elems.iter().copied());
    }

    /// Encodes an object from `(field_id, encoded_value)` entries sorted by ascending `field_id`.
    pub fn encode_object(out: &mut Vec<u8>, fields: &[(u32, &[u8])]) {
        let off_size = uint_byte_size(fields.iter().map(|(_, v)| v.len()).sum());
        let id_size = uint_byte_size(fields.iter().map(|&(id, _)| id as usize).max().unwrap_or(0));
        out.push(make_header(
            BASIC_OBJECT,
            (off_size - 1) | ((id_size - 1) << 2) | (u8::from(fields.len() > 255) << 4),
        ));
        write_container_len(out, fields.len());
        for &(id, _) in fields {
            write_le_uint(out, id, id_size);
        }
        write_offsets_and_slices(out, off_size, fields.iter().map(|&(_, v)| v));
    }

    /// Encodes an owned [`ScalarValue`] into Parquet VARIANT v1 bytes.
    pub fn encode_scalar(out: &mut Vec<u8>, val: &ScalarValue) {
        match val {
            ScalarValue::Null | ScalarValue::Absent => encode_null(out),
            &ScalarValue::Bool(b) => encode_bool(out, b),
            &ScalarValue::Int32(v) => encode_i32(out, v),
            &ScalarValue::Int64(v) => encode_i64(out, v),
            &ScalarValue::UInt64(v) => match i64::try_from(v) {
                Ok(n) => encode_i64(out, n),
                Err(_) => encode_decimal16(out, i128::from(v), 0),
            },
            &ScalarValue::Int128(v) => encode_decimal16(out, v, 0),
            &ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            } => encode_decimal(out, value, precision, scale),
            &ScalarValue::Date32(d) => encode_date32(out, d),
            &ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
                if !encode_timestamp64(out, ticks, tz_id, unit) {
                    encode_null(out);
                }
            }
            &ScalarValue::Float64(f) => encode_f64(out, f),
            ScalarValue::Utf8(s) => encode_str(out, s.as_bytes()),
            ScalarValue::Binary(b) => encode_binary(out, b),
            ScalarValue::Variant(b) => match decode_variant_framed(b) {
                Some((_, raw)) if !raw.is_empty() => out.extend_from_slice(raw),
                _ => encode_null(out),
            },
            ScalarValue::List(items) => {
                let encoded: Vec<Vec<u8>> = items
                    .iter()
                    .map(|it| {
                        let mut buf = Vec::new();
                        encode_scalar(&mut buf, it);
                        buf
                    })
                    .collect();
                let refs: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
                encode_array(out, &refs);
            }
            ScalarValue::Struct(_) => encode_null(out),
        }
    }
}

/// Zero-allocation cursor over a Parquet VARIANT v1 array value.
#[derive(Debug, Clone, Copy)]
pub struct VariantArrayRef<'a> {
    metadata: &'a [u8],
    data: &'a [u8],
    len: usize,
    off_size: u8,
    values_start: usize,
}

impl<'a> VariantArrayRef<'a> {
    /// Returns the number of elements in this array.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this array has zero elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the raw VARIANT value bytes for element `idx`.
    #[inline]
    #[must_use]
    pub fn get_raw(&self, idx: usize) -> Option<&'a [u8]> {
        (idx < self.len).then_some(())?;
        read_offset_slice(self.data, 0, idx, self.off_size, self.values_start)
    }

    /// Decodes element `idx` as a zero-allocation [`VariantRef`].
    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<VariantRef<'a>> {
        VariantRef::decode(self.metadata, self.get_raw(idx)?)
    }
}

/// Zero-allocation cursor over a Parquet VARIANT v1 object value.
#[derive(Debug, Clone, Copy)]
pub struct VariantObjectRef<'a> {
    metadata: &'a [u8],
    data: &'a [u8],
    len: usize,
    id_size: u8,
    off_size: u8,
    offsets_start: usize,
    values_start: usize,
}

impl<'a> VariantObjectRef<'a> {
    /// Returns the number of key-value fields in this object.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this object has zero fields.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the `(field_id, raw_value_bytes)` of field `idx`.
    #[inline]
    #[must_use]
    pub fn get_raw_at(&self, idx: usize) -> Option<(u32, &'a [u8])> {
        (idx < self.len).then_some(())?;
        let fid = read_le_uint(
            self.data,
            idx.checked_mul(self.id_size as usize)?,
            self.id_size,
        )?;
        let raw = read_offset_slice(
            self.data,
            self.offsets_start,
            idx,
            self.off_size,
            self.values_start,
        )?;
        Some((fid, raw))
    }

    /// Returns the UTF-8 key bytes of field `idx` without decoding its value.
    #[inline]
    #[must_use]
    pub fn get_key_at(&self, idx: usize) -> Option<&'a [u8]> {
        let fid = read_le_uint(
            self.data,
            idx.checked_mul(self.id_size as usize)?,
            self.id_size,
        )?;
        VariantMetadata::parse(self.metadata)?.get_key(fid)
    }

    /// Looks up the raw VARIANT value bytes for `key` without decoding the child value.
    #[must_use]
    pub fn get_raw_by_key(&self, key: &[u8]) -> Option<&'a [u8]> {
        let meta = VariantMetadata::parse(self.metadata)?;
        if meta.is_sorted() {
            let (mut lo, mut hi) = (0usize, self.len);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let (fid, raw) = self.get_raw_at(mid)?;
                match meta.get_key(fid)?.cmp(key) {
                    Ordering::Equal => return Some(raw),
                    Ordering::Less => lo = mid + 1,
                    Ordering::Greater => hi = mid,
                }
            }
            None
        } else {
            (0..self.len).find_map(|i| {
                let (fid, raw) = self.get_raw_at(i)?;
                (meta.get_key(fid) == Some(key)).then_some(raw)
            })
        }
    }

    /// Decodes field `idx` as `(key_bytes, VariantRef)` without allocating.
    #[inline]
    #[must_use]
    pub fn get_at(&self, idx: usize) -> Option<(&'a [u8], VariantRef<'a>)> {
        let meta = VariantMetadata::parse(self.metadata)?;
        let (fid, raw) = self.get_raw_at(idx)?;
        Some((meta.get_key(fid)?, VariantRef::decode(self.metadata, raw)?))
    }

    /// Looks up `key` in this object without allocating (binary search when metadata is sorted).
    #[inline]
    #[must_use]
    pub fn get(&self, key: &[u8]) -> Option<VariantRef<'a>> {
        VariantRef::decode(self.metadata, self.get_raw_by_key(key)?)
    }
}

/// Zero-allocation decoded Parquet VARIANT v1 value cursor.
#[derive(Debug, Clone, Copy)]
pub enum VariantRef<'a> {
    /// Explicit `null`.
    Null,
    /// Boolean scalar.
    Bool(bool),
    /// Signed 8-bit integer.
    Int8(i8),
    /// Signed 16-bit integer.
    Int16(i16),
    /// Signed 32-bit integer.
    Int32(i32),
    /// Signed 64-bit integer.
    Int64(i64),
    /// IEEE-754 64-bit float (`f32` widens losslessly to `f64`).
    Float64(f64),
    /// 32-bit scaled decimal (`precision <= 9`).
    Decimal4 {
        /// Unscaled 32-bit mantissa.
        value: i32,
        /// Decimal scale.
        scale: i8,
    },
    /// 64-bit scaled decimal (`precision <= 18`).
    Decimal8 {
        /// Unscaled 64-bit mantissa.
        value: i64,
        /// Decimal scale.
        scale: i8,
    },
    /// 128-bit scaled decimal (`precision <= 38`).
    Decimal16 {
        /// Unscaled 128-bit mantissa.
        value: i128,
        /// Decimal scale.
        scale: i8,
    },
    /// Days since Unix epoch (`1970-01-01`).
    Date32(i32),
    /// 64-bit timestamp ticks with timezone indicator and unit.
    Timestamp64 {
        /// Ticks since Unix epoch.
        ticks: i64,
        /// Timezone identifier (`0` = NTZ, `1` = UTC).
        tz_id: u16,
        /// Tick resolution.
        unit: TimeUnit,
    },
    /// UTF-8 string bytes.
    Str(&'a [u8]),
    /// Raw binary bytes.
    Binary(&'a [u8]),
    /// Nested VARIANT array cursor.
    Array(VariantArrayRef<'a>),
    /// Nested VARIANT object cursor.
    Object(VariantObjectRef<'a>),
}

#[inline(always)]
fn parse_container_len(value: &[u8], is_large: bool) -> Option<(usize, &[u8])> {
    if is_large {
        let len = u32::from_le_bytes(value.get(1..5)?.try_into().ok()?) as usize;
        Some((len, value.get(5..)?))
    } else {
        Some((usize::from(*value.get(1)?), value.get(2..)?))
    }
}

fn cmp_obj_entries<'a>(
    len_a: usize,
    len_b: usize,
    get_ka: impl Fn(usize) -> &'a [u8],
    get_kb: impl Fn(usize) -> &'a [u8],
    get_va: impl Fn(usize) -> VariantRef<'a>,
    get_vb: impl Fn(usize) -> VariantRef<'a>,
    depth: usize,
) -> Ordering {
    let min_len = len_a.min(len_b);
    for i in 0..min_len {
        let kord = get_ka(i).cmp(get_kb(i));
        if kord != Ordering::Equal {
            return kord;
        }
    }
    let lord = len_a.cmp(&len_b);
    if lord != Ordering::Equal {
        return lord;
    }
    for i in 0..min_len {
        let vord = get_va(i).cmp_jq_total_depth(&get_vb(i), depth + 1);
        if vord != Ordering::Equal {
            return vord;
        }
    }
    Ordering::Equal
}

#[cfg(feature = "engine-vec")]
fn cmp_numeric_refs(a: VariantRef<'_>, b: VariantRef<'_>) -> Result<Option<Ordering>, ()> {
    match (a, b) {
        (VariantRef::Float64(x), VariantRef::Float64(y)) => Ok(x.partial_cmp(&y)),
        (VariantRef::Float64(x), y) => y
            .as_decimal()
            .map(|(v, s)| cmp_decimal_vs_f64(v, s, x).map(Ordering::reverse))
            .ok_or(()),
        (x, VariantRef::Float64(y)) => x
            .as_decimal()
            .map(|(v, s)| cmp_decimal_vs_f64(v, s, y))
            .ok_or(()),
        (x, y) => match (x.as_decimal(), y.as_decimal()) {
            (Some((va, sa)), Some((vb, sb))) => Ok(Some(cmp_decimal128_exact(va, sa, vb, sb))),
            _ => Err(()),
        },
    }
}

impl<'a> VariantRef<'a> {
    /// Decodes a Parquet VARIANT v1 value from `(metadata, value)` with zero heap allocations.
    #[inline]
    #[must_use]
    pub fn decode(metadata: &'a [u8], value: &'a [u8]) -> Option<Self> {
        macro_rules! le {
            ($ty:ty, $s:expr, $e:expr) => {
                <$ty>::from_le_bytes(value.get($s..$e)?.try_into().ok()?)
            };
        }
        let hdr = *value.first()?;
        let (basic, vh) = (hdr & 0x03, hdr >> 2);
        match basic {
            BASIC_SHORT_STRING => Some(Self::Str(value.get(1..1 + vh as usize)?)),
            BASIC_PRIMITIVE => match vh {
                PRIM_NULL => Some(Self::Null),
                PRIM_TRUE | PRIM_FALSE => Some(Self::Bool(vh == PRIM_TRUE)),
                PRIM_INT8 => Some(Self::Int8(*value.get(1)? as i8)),
                PRIM_INT16 => Some(Self::Int16(le!(i16, 1, 3))),
                PRIM_INT32 => Some(Self::Int32(le!(i32, 1, 5))),
                PRIM_INT64 => Some(Self::Int64(le!(i64, 1, 9))),
                PRIM_DOUBLE => Some(Self::Float64(le!(f64, 1, 9))),
                PRIM_FLOAT => Some(Self::Float64(f64::from(le!(f32, 1, 5)))),
                PRIM_DECIMAL4 => Some(Self::Decimal4 {
                    scale: *value.get(1)? as i8,
                    value: le!(i32, 2, 6),
                }),
                PRIM_DECIMAL8 => Some(Self::Decimal8 {
                    scale: *value.get(1)? as i8,
                    value: le!(i64, 2, 10),
                }),
                PRIM_DECIMAL16 => Some(Self::Decimal16 {
                    scale: *value.get(1)? as i8,
                    value: le!(i128, 2, 18),
                }),
                PRIM_DATE => Some(Self::Date32(le!(i32, 1, 5))),
                PRIM_TIMESTAMP_UTC_MICROS
                | PRIM_TIMESTAMP_NTZ_MICROS
                | PRIM_TIMESTAMP_UTC_NANOS
                | PRIM_TIMESTAMP_NTZ_NANOS => Some(Self::Timestamp64 {
                    ticks: le!(i64, 1, 9),
                    tz_id: u16::from(matches!(
                        vh,
                        PRIM_TIMESTAMP_UTC_MICROS | PRIM_TIMESTAMP_UTC_NANOS
                    )),
                    unit: if matches!(vh, PRIM_TIMESTAMP_UTC_MICROS | PRIM_TIMESTAMP_NTZ_MICROS) {
                        TimeUnit::Microsecond
                    } else {
                        TimeUnit::Nanosecond
                    },
                }),
                PRIM_BINARY | PRIM_LONG_STRING => {
                    let len = le!(u32, 1, 5) as usize;
                    let slice = value.get(5..5usize.checked_add(len)?)?;
                    Some(if vh == PRIM_BINARY {
                        Self::Binary(slice)
                    } else {
                        Self::Str(slice)
                    })
                }
                _ => None,
            },
            BASIC_ARRAY => {
                let off_size = (vh & 3) + 1;
                let (len, data) = parse_container_len(value, ((vh >> 2) & 1) != 0)?;
                let values_start = len.checked_add(1)?.checked_mul(off_size as usize)?;
                (values_start <= data.len()).then_some(Self::Array(VariantArrayRef {
                    metadata,
                    data,
                    len,
                    off_size,
                    values_start,
                }))
            }
            BASIC_OBJECT => {
                let (off_size, id_size) = ((vh & 3) + 1, ((vh >> 2) & 3) + 1);
                let (len, data) = parse_container_len(value, ((vh >> 4) & 1) != 0)?;
                let offsets_start = len.checked_mul(id_size as usize)?;
                let values_start = offsets_start
                    .checked_add(len.checked_add(1)?.checked_mul(off_size as usize)?)?;
                (values_start <= data.len()).then_some(Self::Object(VariantObjectRef {
                    metadata,
                    data,
                    len,
                    id_size,
                    off_size,
                    offsets_start,
                    values_start,
                }))
            }
            _ => None,
        }
    }

    /// Returns `true` if this value is [`VariantRef::Null`].
    #[inline]
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Extracts `(unscaled, scale)` for integer or decimal variants without allocating.
    #[inline]
    #[must_use]
    pub const fn as_decimal(&self) -> Option<(i128, i8)> {
        match *self {
            Self::Int8(v) => Some((v as i128, 0)),
            Self::Int16(v) => Some((v as i128, 0)),
            Self::Int32(v) => Some((v as i128, 0)),
            Self::Int64(v) => Some((v as i128, 0)),
            Self::Decimal4 { value, scale } => Some((value as i128, scale)),
            Self::Decimal8 { value, scale } => Some((value as i128, scale)),
            Self::Decimal16 { value, scale } => Some((value, scale)),
            _ => None,
        }
    }

    /// Zero-allocation hash in the unified Mersenne `2^61 - 1` cross-type numeric hash space.
    #[must_use]
    pub fn hash(&self, seed: u64) -> u64 {
        self.hash_depth(seed, 0)
    }

    fn hash_depth(&self, seed: u64, depth: usize) -> u64 {
        if depth >= MAX_VARIANT_DEPTH {
            return hash_null_key(seed);
        }
        match *self {
            Self::Null => hash_null_key(seed),
            Self::Bool(b) => hash_bool(b, seed),
            Self::Int8(v) => hash_numeric_i64(i64::from(v), seed),
            Self::Int16(v) => hash_numeric_i64(i64::from(v), seed),
            Self::Int32(v) | Self::Date32(v) => hash_numeric_i64(i64::from(v), seed),
            Self::Int64(v) => hash_numeric_i64(v, seed),
            Self::Timestamp64 { ticks, unit, .. } => {
                hash_numeric_decimal128(timestamp_to_nanos(ticks, unit), 0, seed)
            }
            Self::Float64(f) => hash_numeric_f64(f, seed),
            Self::Decimal4 { value, scale } => {
                hash_numeric_decimal128(i128::from(value), scale, seed)
            }
            Self::Decimal8 { value, scale } => {
                hash_numeric_decimal128(i128::from(value), scale, seed)
            }
            Self::Decimal16 { value, scale } => hash_numeric_decimal128(value, scale, seed),
            Self::Str(s) | Self::Binary(s) => hash_bytes(s, seed),
            Self::Array(arr) => {
                let mut acc = hash_array_init(arr.len(), seed);
                for i in 0..arr.len() {
                    let eh = arr
                        .get(i)
                        .map_or_else(|| hash_null_key(seed), |v| v.hash_depth(seed, depth + 1));
                    acc = hash_array_step(acc, i, eh);
                }
                acc
            }
            Self::Object(obj) => {
                let mut acc = hash_object_init(obj.len(), seed);
                for i in 0..obj.len() {
                    if let Some((k, v)) = obj.get_at(i) {
                        acc = hash_object_step(acc, k, v.hash_depth(seed, depth + 1), seed);
                    }
                }
                acc
            }
        }
    }

    #[inline]
    const fn jq_rank(&self) -> u8 {
        match self {
            Self::Null => 0,
            Self::Bool(false) => 1,
            Self::Bool(true) => 2,
            Self::Int8(_)
            | Self::Int16(_)
            | Self::Int32(_)
            | Self::Int64(_)
            | Self::Float64(_)
            | Self::Decimal4 { .. }
            | Self::Decimal8 { .. }
            | Self::Decimal16 { .. } => 3,
            Self::Str(_) => 4,
            Self::Binary(_) => 5,
            Self::Date32(_) | Self::Timestamp64 { .. } => 6,
            Self::Array(_) => 7,
            Self::Object(_) => 8,
        }
    }

    /// Zero-allocation total order matching `CmpMode::JqTotalOrder`.
    #[must_use]
    pub fn cmp_jq_total(&self, other: &VariantRef<'_>) -> Ordering {
        self.cmp_jq_total_depth(other, 0)
    }

    /// Zero-allocation total order aligning `Float64(NaN)` with SQL `MIN`/`MAX` semantics.
    #[must_use]
    pub fn cmp_sql_minmax(&self, other: &VariantRef<'_>) -> Ordering {
        let (ra, rb) = (self.jq_rank(), other.jq_rank());
        if ra != rb {
            return ra.cmp(&rb);
        }
        if ra == 3 {
            return match (*self, *other) {
                (Self::Float64(a), VariantRef::Float64(b)) => {
                    super::hash::f64_to_minmax_u64(a).cmp(&super::hash::f64_to_minmax_u64(b))
                }
                (Self::Float64(a), _) if a.is_nan() => Ordering::Greater,
                (_, VariantRef::Float64(b)) if b.is_nan() => Ordering::Less,
                _ => self.cmp_jq_total(other),
            };
        }
        self.cmp_jq_total(other)
    }

    fn cmp_jq_total_depth(&self, other: &VariantRef<'_>, depth: usize) -> Ordering {
        let (ra, rb) = (self.jq_rank(), other.jq_rank());
        if ra != rb {
            return ra.cmp(&rb);
        }
        if depth >= MAX_VARIANT_DEPTH {
            return Ordering::Equal;
        }
        match (*self, *other) {
            (Self::Null, VariantRef::Null) | (Self::Bool(_), VariantRef::Bool(_)) => {
                Ordering::Equal
            }
            (Self::Float64(a), VariantRef::Float64(b)) => {
                f64_to_sortable_u64(a).cmp(&f64_to_sortable_u64(b))
            }
            (Self::Float64(a), b) => b.as_decimal().map_or(Ordering::Equal, |(v, s)| {
                cmp_decimal_vs_f64_total(v, s, a).reverse()
            }),
            (a, VariantRef::Float64(b)) => a
                .as_decimal()
                .map_or(Ordering::Equal, |(v, s)| cmp_decimal_vs_f64_total(v, s, b)),
            (a, b) if ra == 3 => a
                .as_decimal()
                .zip(b.as_decimal())
                .map_or(Ordering::Equal, |((va, sa), (vb, sb))| {
                    cmp_decimal128_exact(va, sa, vb, sb)
                }),
            (Self::Str(a), VariantRef::Str(b)) | (Self::Binary(a), VariantRef::Binary(b)) => {
                a.cmp(b)
            }
            (Self::Date32(a), VariantRef::Date32(b)) => a.cmp(&b),
            (
                Self::Timestamp64 {
                    ticks: a, unit: ua, ..
                },
                VariantRef::Timestamp64 {
                    ticks: b, unit: ub, ..
                },
            ) => timestamp_to_nanos(a, ua).cmp(&timestamp_to_nanos(b, ub)),
            (Self::Date32(_), VariantRef::Timestamp64 { .. }) => Ordering::Less,
            (Self::Timestamp64 { .. }, VariantRef::Date32(_)) => Ordering::Greater,
            (Self::Array(a), VariantRef::Array(b)) => {
                for i in 0..a.len().min(b.len()) {
                    let ord = a
                        .get(i)
                        .unwrap_or(VariantRef::Null)
                        .cmp_jq_total_depth(&b.get(i).unwrap_or(VariantRef::Null), depth + 1);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.len().cmp(&b.len())
            }
            (Self::Object(a), VariantRef::Object(b)) => {
                let sorted_a = VariantMetadata::parse(a.metadata).is_some_and(|m| m.is_sorted());
                let sorted_b = VariantMetadata::parse(b.metadata).is_some_and(|m| m.is_sorted());
                if sorted_a && sorted_b {
                    cmp_obj_entries(
                        a.len(),
                        b.len(),
                        |i| a.get_key_at(i).unwrap_or(&[]),
                        |i| b.get_key_at(i).unwrap_or(&[]),
                        |i| a.get_at(i).map_or(VariantRef::Null, |(_, v)| v),
                        |i| b.get_at(i).map_or(VariantRef::Null, |(_, v)| v),
                        depth,
                    )
                } else {
                    let mut ea: Vec<_> = (0..a.len()).filter_map(|i| a.get_at(i)).collect();
                    let mut eb: Vec<_> = (0..b.len()).filter_map(|i| b.get_at(i)).collect();
                    ea.sort_unstable_by(|x, y| x.0.cmp(y.0));
                    eb.sort_unstable_by(|x, y| x.0.cmp(y.0));
                    cmp_obj_entries(
                        ea.len(),
                        eb.len(),
                        |i| ea[i].0,
                        |i| eb[i].0,
                        |i| ea[i].1,
                        |i| eb[i].1,
                        depth,
                    )
                }
            }
            _ => Ordering::Equal,
        }
    }

    /// Strict same-family comparison for `Sql3vl` and `Sq` dialects.
    #[cfg(feature = "engine-vec")]
    pub(crate) fn cmp_strict(&self, other: &VariantRef<'_>) -> Result<Option<Ordering>, ()> {
        match (*self, *other) {
            (Self::Bool(a), VariantRef::Bool(b)) => Ok(Some(a.cmp(&b))),
            (Self::Str(a), VariantRef::Str(b)) | (Self::Binary(a), VariantRef::Binary(b)) => {
                Ok(Some(a.cmp(b)))
            }
            (Self::Date32(a), VariantRef::Date32(b)) => Ok(Some(a.cmp(&b))),
            (
                Self::Timestamp64 {
                    ticks: a, unit: ua, ..
                },
                VariantRef::Timestamp64 {
                    ticks: b, unit: ub, ..
                },
            ) => Ok(Some(
                timestamp_to_nanos(a, ua).cmp(&timestamp_to_nanos(b, ub)),
            )),
            (a, b) => cmp_numeric_refs(a, b),
        }
    }

    /// Deep structural equality matching `jq 1.8.2`.
    #[cfg(feature = "engine-vec")]
    #[must_use]
    pub(crate) fn eq_jq(&self, other: &VariantRef<'_>) -> bool {
        self.eq_jq_depth(other, 0)
    }

    #[cfg(feature = "engine-vec")]
    fn eq_jq_depth(&self, other: &VariantRef<'_>, depth: usize) -> bool {
        if depth >= MAX_VARIANT_DEPTH {
            return false;
        }
        match (*self, *other) {
            (Self::Null, VariantRef::Null) => true,
            (Self::Array(a), VariantRef::Array(b)) => {
                a.len() == b.len()
                    && (0..a.len()).all(|i| {
                        a.get(i)
                            .unwrap_or(VariantRef::Null)
                            .eq_jq_depth(&b.get(i).unwrap_or(VariantRef::Null), depth + 1)
                    })
            }
            (Self::Object(a), VariantRef::Object(b)) => {
                a.len() == b.len()
                    && (0..a.len()).all(|i| {
                        a.get_at(i).is_some_and(|(ka, va)| {
                            b.get(ka).is_some_and(|vb| va.eq_jq_depth(&vb, depth + 1))
                        })
                    })
            }
            _ => self.cmp_strict(other) == Ok(Some(Ordering::Equal)),
        }
    }

    /// Zero-allocation comparison against a [`ScalarValue`].
    #[must_use]
    pub fn cmp_vs_scalar(&self, rhs: &ScalarValue) -> Option<Ordering> {
        match (*self, rhs) {
            (Self::Bool(a), ScalarValue::Bool(b)) => Some(a.cmp(b)),
            (Self::Str(a), ScalarValue::Utf8(b)) => Some(a.cmp(b.as_bytes())),
            (Self::Binary(a), ScalarValue::Binary(b)) => Some(a.cmp(b.as_slice())),
            (Self::Date32(a), ScalarValue::Date32(b)) => Some(a.cmp(b)),
            (
                Self::Timestamp64 {
                    ticks: a, unit: ua, ..
                },
                ScalarValue::Timestamp64 {
                    ticks: b, unit: ub, ..
                },
            ) => Some(timestamp_to_nanos(a, ua).cmp(&timestamp_to_nanos(*b, *ub))),
            (Self::Float64(a), ScalarValue::Float64(b)) => a.partial_cmp(b),
            (Self::Float64(a), ScalarValue::Int32(b)) => a.partial_cmp(&f64::from(*b)),
            (Self::Float64(a), ScalarValue::Int64(b)) => cmp_i64_f64(*b, a).map(Ordering::reverse),
            (Self::Float64(a), ScalarValue::UInt64(b)) => cmp_u64_f64(*b, a).map(Ordering::reverse),
            (Self::Float64(a), r) => {
                let (v, s) = super::predicate::scalar_as_decimal(r)?;
                cmp_decimal_vs_f64(v, s, a).map(Ordering::reverse)
            }
            (v, ScalarValue::Float64(b)) => {
                let (val, scale) = v.as_decimal()?;
                cmp_decimal_vs_f64(val, scale, *b)
            }
            (v, r) => {
                let ((va, sa), (vb, sb)) =
                    (v.as_decimal()?, super::predicate::scalar_as_decimal(r)?);
                Some(cmp_decimal128_exact(va, sa, vb, sb))
            }
        }
    }

    /// Zero-allocation predicate evaluation supporting exact cross-type numeric comparisons.
    #[must_use]
    pub fn eval_predicate(&self, op: &PredicateOp) -> bool {
        if self.is_null() {
            return matches!(op, PredicateOp::IsNull);
        }
        match op {
            PredicateOp::IsNull => false,
            PredicateOp::IsNotNull => true,
            PredicateOp::Cmp(cmp, target) => self.eval_cmp_scalar(*cmp, target),
            PredicateOp::Between {
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
            } => {
                let lo_op = if *lo_inclusive { CmpOp::Ge } else { CmpOp::Gt };
                let hi_op = if *hi_inclusive { CmpOp::Le } else { CmpOp::Lt };
                self.eval_cmp_scalar(lo_op, lo) && self.eval_cmp_scalar(hi_op, hi)
            }
            PredicateOp::InList(list) => list
                .iter()
                .any(|item| self.eval_cmp_scalar(CmpOp::Eq, item)),
        }
    }

    #[inline]
    fn eval_cmp_scalar(&self, cmp: CmpOp, target: &ScalarValue) -> bool {
        let lhs_num = matches!(self, Self::Float64(_)) || self.as_decimal().is_some();
        let rhs_num = matches!(target, ScalarValue::Float64(_))
            || super::predicate::scalar_as_decimal(target).is_some();
        if lhs_num
            && rhs_num
            && (matches!(self, Self::Float64(f) if f.is_nan())
                || matches!(target, ScalarValue::Float64(f) if f.is_nan()))
        {
            return cmp == CmpOp::Ne;
        }
        self.cmp_vs_scalar(target)
            .is_some_and(|ord| super::predicate::eval_ord(ord, cmp))
    }

    /// Materializes this [`VariantRef`] as an owned [`ScalarValue`].
    #[must_use]
    pub fn to_scalar(&self, raw_value: &[u8], typed: bool) -> ScalarValue {
        match *self {
            Self::Null => ScalarValue::Null,
            Self::Bool(b) => ScalarValue::Bool(b),
            Self::Int8(v) => ScalarValue::Int32(i32::from(v)),
            Self::Int16(v) => ScalarValue::Int32(i32::from(v)),
            Self::Int32(v) => ScalarValue::Int32(v),
            Self::Int64(v) => ScalarValue::Int64(v),
            Self::Float64(f) => ScalarValue::Float64(f),
            Self::Decimal4 { value, scale } if typed || scale != 0 => ScalarValue::Decimal128 {
                value: i128::from(value),
                precision: 9,
                scale,
            },
            Self::Decimal4 { value, .. } => ScalarValue::Int32(value),
            Self::Decimal8 { value, scale } if typed || scale != 0 => ScalarValue::Decimal128 {
                value: i128::from(value),
                precision: 18,
                scale,
            },
            Self::Decimal8 { value, .. } => ScalarValue::Int64(value),
            Self::Decimal16 { value, scale } if typed || scale != 0 => ScalarValue::Decimal128 {
                value,
                precision: 38,
                scale,
            },
            Self::Decimal16 { value, .. } => ScalarValue::Int128(value),
            Self::Date32(d) if typed => ScalarValue::Date32(d),
            Self::Date32(d) => ScalarValue::Int32(d),
            Self::Timestamp64 { ticks, tz_id, unit } if typed => {
                ScalarValue::Timestamp64 { ticks, tz_id, unit }
            }
            Self::Timestamp64 { ticks, .. } => ScalarValue::Int64(ticks),
            Self::Str(s) => ScalarValue::Utf8(String::from_utf8_lossy(s).into_owned()),
            Self::Binary(b) => ScalarValue::Binary(b.to_vec()),
            Self::Array(arr) => ScalarValue::variant(arr.metadata, raw_value),
            Self::Object(obj) => ScalarValue::variant(obj.metadata, raw_value),
        }
    }
}

#[inline]
fn cmp_decimal_vs_f64_total(v: i128, scale: i8, f: f64) -> Ordering {
    if f.is_nan() {
        Ordering::Greater
    } else {
        cmp_decimal_vs_f64(v, scale, f).unwrap_or(Ordering::Equal)
    }
}

/// Parquet VARIANT v1 metadata storage for [`VariantColumn`]: either one shared dictionary
/// across all rows (`O(1)` `Arc::ptr_eq` uniform fast path) or per-row views enabling `O(rows)`
/// zero-rewrite heterogeneous merges without recursive `field_id` remapping.
#[derive(Debug, Clone)]
pub enum VariantMeta {
    /// Uniform Parquet VARIANT v1 metadata dictionary shared by every row in the column.
    Shared(Arc<[u8]>),
    /// Per-row Parquet VARIANT v1 metadata slices backed by shared metadata buffers.
    PerRow {
        /// One [`StringView`] per row resolving to that row's Parquet VARIANT v1 metadata.
        views: Vec<StringView>,
        /// Shared owned buffers storing distinct out-of-line (`> 12 B`) metadata dictionaries.
        buffers: BufferBackingList<'static>,
    },
}

impl Default for VariantMeta {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

#[inline]
fn intern_meta_view(meta: &[u8], buffers: &mut BufferBackingList<'static>) -> StringView {
    let m = if meta.is_empty() {
        &VARIANT_EMPTY_METADATA[..]
    } else {
        meta
    };
    StringView::try_new_inline(m).unwrap_or_else(|| {
        if let Some(pos) = buffers
            .as_slice()
            .iter()
            .enumerate()
            .rev()
            .take(8)
            .find_map(|(i, b)| (b.as_slice() == m).then_some(i as u32))
        {
            return StringView::new_outline(m, pos, 0);
        }
        let idx = buffers.push(BufferBacking::from_vec(m.to_vec()));
        StringView::new_outline(m, idx, 0)
    })
}

impl VariantMeta {
    /// Creates uniform empty Parquet VARIANT v1 metadata (`[0x01, 0x00, 0x00]`).
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self::Shared(Arc::from(&VARIANT_EMPTY_METADATA[..]))
    }

    /// Wraps a uniform Parquet VARIANT v1 metadata blob (substituting empty metadata if empty).
    #[inline]
    #[must_use]
    pub fn from_shared(meta: impl Into<Arc<[u8]>>) -> Self {
        let arc: Arc<[u8]> = meta.into();
        if arc.is_empty() {
            Self::empty()
        } else {
            Self::Shared(arc)
        }
    }

    /// Returns the Parquet VARIANT v1 metadata bytes governing physical `row`.
    #[inline]
    #[must_use]
    pub fn meta_for_row(&self, row: usize) -> &[u8] {
        match self {
            Self::Shared(arc) => arc.as_ref(),
            Self::PerRow { views, buffers } => {
                views.get(row).map_or(&VARIANT_EMPTY_METADATA[..], |sv| {
                    sv.as_bytes(buffers.as_slice())
                })
            }
        }
    }

    /// Returns `true` when all rows share a single uniform metadata dictionary.
    #[inline]
    #[must_use]
    pub const fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }

    fn push_per_row_view(
        views: &mut Vec<StringView>,
        buffers: &mut BufferBackingList<'static>,
        other: &VariantMeta,
        other_rows: usize,
    ) {
        match other {
            Self::Shared(b) => {
                let sv = intern_meta_view(b, buffers);
                views.resize(views.len() + other_rows, sv);
            }
            Self::PerRow {
                views: ov,
                buffers: ob,
            } => {
                let base = buffers.len() as u32;
                for buf in ob.as_slice() {
                    let _ = buffers.push(buf.clone());
                }
                for &sv in ov.iter().take(other_rows) {
                    views.push(if base == 0 || sv.is_inline() {
                        sv
                    } else {
                        sv.with_loc(sv.buf_idx().unwrap_or(0) + base, sv.offset().unwrap_or(0))
                    });
                }
            }
        }
    }

    /// Appends one row's metadata `meta` onto `self` (currently covering `self_rows`).
    #[inline]
    pub fn push_row_meta(&mut self, self_rows: usize, meta: &[u8]) {
        let m = if meta.is_empty() {
            &VARIANT_EMPTY_METADATA[..]
        } else {
            meta
        };
        if let Self::Shared(a) = &*self {
            if a.as_ref() == m || m == VARIANT_EMPTY_METADATA {
                return;
            }
            if self_rows == 0 || a.as_ref() == VARIANT_EMPTY_METADATA {
                *self = Self::from_shared(m);
                return;
            }
        }
        if self_rows == 0 {
            *self = Self::from_shared(m);
            return;
        }
        match self {
            Self::PerRow { views, buffers } => views.push(intern_meta_view(m, buffers)),
            Self::Shared(a) => {
                let mut buffers = BufferBackingList::Empty;
                let sv_a = intern_meta_view(a, &mut buffers);
                let mut views = vec![sv_a; self_rows];
                views.push(intern_meta_view(m, &mut buffers));
                *self = Self::PerRow { views, buffers };
            }
        }
    }

    /// Appends metadata for `other_rows` onto `self` (currently covering `self_rows`).
    ///
    /// Takes an O(1) `Arc::ptr_eq` / equality fast path when uniform and transitions in O(rows)
    /// to [`VariantMeta::PerRow`] on heterogeneous merges without rewriting object field IDs.
    pub fn append(&mut self, self_rows: usize, other: &Self, other_rows: usize) {
        if other_rows == 0 {
            return;
        }
        if let (Self::Shared(a), Self::Shared(b)) = (&*self, other) {
            if Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref() || b.as_ref() == VARIANT_EMPTY_METADATA
            {
                return;
            }
            if self_rows == 0 || a.as_ref() == VARIANT_EMPTY_METADATA {
                *self = Self::Shared(Arc::clone(b));
                return;
            }
        }
        if self_rows == 0 {
            *self = other.clone();
            return;
        }
        match self {
            Self::PerRow { views, buffers } => {
                Self::push_per_row_view(views, buffers, other, other_rows);
            }
            Self::Shared(a) => {
                let mut buffers = BufferBackingList::Empty;
                let sv_a = intern_meta_view(a, &mut buffers);
                let mut views = vec![sv_a; self_rows];
                Self::push_per_row_view(&mut views, &mut buffers, other, other_rows);
                *self = Self::PerRow { views, buffers };
            }
        }
    }

    /// Compacts per-row metadata against `sel` (O(1) no-op for `Shared`).
    pub(crate) fn compact_by_sel(&mut self, sel: &[u32]) {
        if let Self::PerRow { views, .. } = self {
            super::vector::compact_vec_by_sel(views, sel);
        }
    }

    pub(crate) fn pad_null_rows(&mut self, null_len: usize, null_first: bool) {
        if let Self::PerRow { views, .. } = self {
            let empty_sv = StringView::new_inline(&VARIANT_EMPTY_METADATA);
            *views = pad_slice(views, empty_sv, null_len, null_first);
        }
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        match self {
            Self::Shared(a) => a.len(),
            Self::PerRow { views, buffers } => views
                .len()
                .saturating_mul(16)
                .saturating_add(buffers.untracked_bytes()),
        }
    }
}

/// Parquet VARIANT v1 columnar array stored inside [`ColumnData::Variant`], owning its own
/// metadata ([`VariantMeta`]) and backing buffers ([`BufferBackingList`]).
#[derive(Debug, Clone)]
pub struct VariantColumn<'src> {
    /// Parquet VARIANT v1 metadata dictionary (`Shared` uniform fast path or `PerRow`).
    pub metadata: VariantMeta,
    /// Per-row Parquet VARIANT v1 binary values backed by [`Self::buffers`].
    pub values: Vec<StringView>,
    /// Per-column backing buffers referenced by out-of-line [`StringView`] values.
    pub buffers: BufferBackingList<'src>,
}

impl Default for VariantColumn<'_> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<'src> VariantColumn<'src> {
    /// Returns the inline 1-byte Parquet VARIANT v1 `null` [`StringView`].
    #[inline]
    #[must_use]
    pub fn null_view() -> StringView {
        StringView::new_inline(&[VARIANT_NULL_BYTE])
    }

    /// Creates an empty [`VariantColumn`] with minimal empty metadata `[0x01, 0x00, 0x00]`.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Creates an empty [`VariantColumn`] with reserved row capacity and minimal metadata.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            metadata: VariantMeta::empty(),
            values: Vec::with_capacity(capacity),
            buffers: BufferBackingList::Empty,
        }
    }

    /// Creates a [`VariantColumn`] from uniform `metadata`, `values`, and per-column `buffers`.
    #[inline]
    #[must_use]
    pub fn from_parts(
        metadata: impl Into<Arc<[u8]>>,
        values: Vec<StringView>,
        buffers: BufferBackingList<'src>,
    ) -> Self {
        Self {
            metadata: VariantMeta::from_shared(metadata),
            values,
            buffers,
        }
    }

    /// Creates a [`VariantColumn`] from explicit [`VariantMeta`], `values`, and `buffers`.
    #[inline]
    #[must_use]
    pub fn from_meta_parts(
        metadata: VariantMeta,
        values: Vec<StringView>,
        buffers: BufferBackingList<'src>,
    ) -> Self {
        Self {
            metadata,
            values,
            buffers,
        }
    }

    /// Returns the number of physical rows stored in this column.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if this column contains zero physical rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns the Parquet VARIANT v1 metadata slice governing physical `row`.
    #[inline]
    #[must_use]
    pub fn meta_for_row(&self, row: usize) -> &[u8] {
        self.metadata.meta_for_row(row)
    }

    /// Returns a zero-allocation [`VariantRef`] cursor for physical row `row`.
    #[inline]
    #[must_use]
    pub fn value_ref(&self, row: usize) -> Option<VariantRef<'_>> {
        VariantRef::decode(
            self.metadata.meta_for_row(row),
            self.values.get(row)?.as_bytes(self.buffers.as_slice()),
        )
    }

    /// Returns the raw VARIANT value byte slice for physical row `row`.
    #[inline]
    #[must_use]
    pub fn raw_value(&self, row: usize) -> &[u8] {
        self.values
            .get(row)
            .map_or(&[], |sv| sv.as_bytes(self.buffers.as_slice()))
    }

    #[inline]
    fn row_scalar_inner(&self, row: usize, typed: bool) -> ScalarValue {
        let raw = self.raw_value(row);
        VariantRef::decode(self.metadata.meta_for_row(row), raw)
            .map_or(ScalarValue::Null, |v| v.to_scalar(raw, typed))
    }

    /// Materializes a valid row `row` as a [`ScalarValue`].
    #[inline]
    #[must_use]
    pub fn slice_row_scalar(&self, row: usize) -> ScalarValue {
        self.row_scalar_inner(row, false)
    }

    /// Materializes a valid row `row` preserving logical metadata (`Date32`/`Timestamp64`/`Decimal128`).
    #[inline]
    #[must_use]
    pub fn slice_row_typed_scalar(&self, row: usize) -> ScalarValue {
        self.row_scalar_inner(row, true)
    }

    /// Hashes a valid row `row` in the unified cross-type hash space without allocating.
    #[inline]
    #[must_use]
    pub fn hash_valid_row(&self, row: usize, seed: u64) -> u64 {
        self.value_ref(row)
            .map_or_else(|| hash_null_key(seed), |v| v.hash(seed))
    }

    /// Appends all rows from `other` into `self` with zero recursive `field_id` remapping.
    pub fn append(&mut self, other: &VariantColumn<'src>) {
        let (self_rows, other_rows) = (self.values.len(), other.values.len());
        self.metadata.append(self_rows, &other.metadata, other_rows);
        let base = self.buffers.len() as u32;
        for buf in other.buffers.as_slice() {
            let _ = self.buffers.push(buf.clone());
        }
        if base == 0 {
            self.values.extend_from_slice(&other.values);
        } else {
            self.values.reserve(other_rows);
            for &sv in &other.values {
                self.values.push(if sv.is_inline() {
                    sv
                } else {
                    sv.with_loc(sv.buf_idx().unwrap_or(0) + base, sv.offset().unwrap_or(0))
                });
            }
        }
    }

    /// Converts all borrowed backing buffers into owned `'static` buffers.
    #[must_use]
    pub fn into_owned_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Option<VariantColumn<'static>> {
        Some(VariantColumn {
            metadata: self.metadata,
            values: self.values,
            buffers: self.buffers.into_owned_with_budget(budget)?,
        })
    }

    pub(crate) fn compact_by_sel(&mut self, sel: &[u32]) {
        super::vector::compact_vec_by_sel(&mut self.values, sel);
        self.metadata.compact_by_sel(sel);
    }

    pub(crate) fn clear_for_reuse(&mut self) {
        self.values.clear();
        self.buffers.clear();
        self.metadata = VariantMeta::empty();
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        self.metadata
            .estimated_bytes()
            .saturating_add(self.values.len().saturating_mul(16))
            .saturating_add(self.buffers.untracked_bytes())
    }
}

fn flush_pack_buf<'src>(
    pack_buf: &mut Vec<u8>,
    dst_bufs: &mut BufferBackingList<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> bool {
    if pack_buf.is_empty() {
        return true;
    }
    let len = pack_buf.len();
    let bk = if let Some(acct) = budget {
        if !acct.try_reserve(len) {
            return false;
        }
        BufferBacking::from_tracked(Arc::new(super::TrackedBuf::with_budget(
            core::mem::take(pack_buf),
            len,
            Arc::clone(acct),
        )))
    } else {
        BufferBacking::from_vec(core::mem::take(pack_buf))
    };
    let _ = dst_bufs.push(bk);
    true
}

/// Interns one encoded VARIANT value slice into an inline [`StringView`] (`<= 12 B`) or appends it
/// into `pack_buf`, flushing `pack_buf` onto `dst_bufs` whenever it would exceed
/// [`MAX_BUFFER_CHUNK_BYTES`].
#[inline]
pub(crate) fn pack_variant_view<'src>(
    encoded: &[u8],
    pack_buf: &mut Vec<u8>,
    dst_bufs: &mut BufferBackingList<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Option<StringView> {
    if let Some(inline) = StringView::try_new_inline(encoded) {
        return Some(inline);
    }
    if encoded.len() > MAX_BUFFER_CHUNK_BYTES {
        return None;
    }
    if !pack_buf.is_empty()
        && pack_buf.len().saturating_add(encoded.len()) > MAX_BUFFER_CHUNK_BYTES
        && !flush_pack_buf(pack_buf, dst_bufs, budget)
    {
        return None;
    }
    let buf_idx = u32::try_from(dst_bufs.len()).ok()?;
    let off = u32::try_from(pack_buf.len()).ok()?;
    pack_buf.extend_from_slice(encoded);
    Some(StringView::new_outline(encoded, buf_idx, off))
}

/// Zero-allocation scalar payload passed into [`write_variant_scalar_inline`].
#[derive(Clone, Copy)]
pub(crate) enum VariantScalar {
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(StringView),
}

fn encode_col_row_bytes(col: &ColumnVector<'_>, row: usize, out: &mut Vec<u8>) {
    out.clear();
    append_col_row_bytes(col, row, out);
}

fn append_col_row_bytes(col: &ColumnVector<'_>, row: usize, out: &mut Vec<u8>) {
    if !col.is_valid(row) {
        variant_enc::encode_null(out);
        return;
    }
    match &col.data {
        ColumnData::FlatBool(v) => variant_enc::encode_bool(out, v[row] != 0),
        ColumnData::FlatI32(v) => match col.logical_type {
            LogicalType::Date32 => variant_enc::encode_date32(out, v[row]),
            LogicalType::Decimal { precision, scale } => {
                variant_enc::encode_decimal(out, i128::from(v[row]), precision, scale);
            }
            _ => variant_enc::encode_i32(out, v[row]),
        },
        ColumnData::FlatI64(v) => match col.logical_type {
            LogicalType::Timestamp64 { unit, tz_id } => {
                if !variant_enc::encode_timestamp64(out, v[row], tz_id, unit) {
                    variant_enc::encode_null(out);
                }
            }
            LogicalType::Decimal { precision, scale } => {
                variant_enc::encode_decimal(out, i128::from(v[row]), precision, scale);
            }
            _ => variant_enc::encode_i64(out, v[row]),
        },
        ColumnData::FlatU64(v) => match i64::try_from(v[row]) {
            Ok(n) => variant_enc::encode_i64(out, n),
            Err(_) => variant_enc::encode_decimal16(out, i128::from(v[row]), 0),
        },
        ColumnData::FlatI128(v) => match col.logical_type {
            LogicalType::Decimal { precision, scale } => {
                variant_enc::encode_decimal(out, v[row], precision, scale);
            }
            _ => variant_enc::encode_decimal16(out, v[row], 0),
        },
        ColumnData::FlatF64(v) => variant_enc::encode_f64(out, v[row]),
        ColumnData::StringView { views, buffers } => {
            let bytes = views[row].as_bytes(buffers.as_slice());
            if matches!(col.logical_type, LogicalType::Binary) {
                variant_enc::encode_binary(out, bytes);
            } else {
                variant_enc::encode_str(out, bytes);
            }
        }
        ColumnData::Dictionary { keys, values } => {
            append_col_row_bytes(values, keys.get(row), out);
        }
        ColumnData::Constant { value, .. } => variant_enc::encode_scalar(out, value),
        ColumnData::Variant(v) => match v.raw_value(row) {
            [] => variant_enc::encode_null(out),
            raw => out.extend_from_slice(raw),
        },
        ColumnData::List { .. } | ColumnData::Struct { .. } => {
            variant_enc::encode_scalar(out, &col.slice_row_typed_scalar(row));
        }
    }
}

fn encode_variant_raw_into(enc: &mut VariantSubtreeEncoder, meta: &[u8], raw: &[u8], depth: usize) {
    if depth >= MAX_VARIANT_DEPTH {
        enc.mark_failed();
        return;
    }
    match VariantRef::decode(meta, raw) {
        Some(VariantRef::Array(arr)) => {
            if !enc.open_container(false) {
                return;
            }
            for i in 0..arr.len() {
                match arr.get_raw(i) {
                    Some(elem) => encode_variant_raw_into(enc, meta, elem, depth + 1),
                    None => enc.push_scalar_with(variant_enc::encode_null),
                }
            }
            enc.close_container();
        }
        Some(VariantRef::Object(obj)) => {
            if !enc.open_container(true) {
                return;
            }
            let parsed_meta = VariantMetadata::parse(meta);
            for i in 0..obj.len() {
                if let (Some(pm), Some((fid, vraw))) = (parsed_meta, obj.get_raw_at(i))
                    && let Some(k) = pm.get_key(fid)
                {
                    enc.push_key(k);
                    encode_variant_raw_into(enc, meta, vraw, depth + 1);
                }
            }
            enc.close_container();
        }
        Some(_) => enc.push_scalar_with(|o| o.extend_from_slice(raw)),
        None => enc.push_scalar_with(variant_enc::encode_null),
    }
}

fn encode_scalar_into(enc: &mut VariantSubtreeEncoder, val: &ScalarValue, depth: usize) {
    if depth >= MAX_VARIANT_DEPTH {
        enc.mark_failed();
        return;
    }
    match val {
        ScalarValue::Variant(b) => match decode_variant_framed(b) {
            Some((meta, raw)) => encode_variant_raw_into(enc, meta, raw, depth),
            None => enc.push_scalar_with(variant_enc::encode_null),
        },
        ScalarValue::List(items) => {
            if !enc.open_container(false) {
                return;
            }
            for it in items {
                encode_scalar_into(enc, it, depth + 1);
            }
            enc.close_container();
        }
        ScalarValue::Struct(fields) => {
            if !enc.open_container(true) {
                return;
            }
            for (name, v) in fields {
                enc.push_key(name.as_bytes());
                encode_scalar_into(enc, v, depth + 1);
            }
            enc.close_container();
        }
        _ => enc.push_scalar_with(|o| variant_enc::encode_scalar(o, val)),
    }
}

fn encode_col_row_into(
    enc: &mut VariantSubtreeEncoder,
    col: &ColumnVector<'_>,
    row: usize,
    depth: usize,
) {
    if depth >= MAX_VARIANT_DEPTH {
        enc.mark_failed();
        return;
    }
    if !col.is_valid(row) {
        enc.push_scalar_with(variant_enc::encode_null);
        return;
    }
    match &col.data {
        ColumnData::Struct { fields, .. } => {
            if !enc.open_container(true) {
                return;
            }
            for (name, fcol) in fields {
                enc.push_key(name.as_bytes());
                encode_col_row_into(enc, fcol, row, depth + 1);
            }
            enc.close_container();
        }
        ColumnData::List { offsets, values } => {
            if !enc.open_container(false) {
                return;
            }
            for idx in offsets[row] as usize..offsets[row + 1] as usize {
                encode_col_row_into(enc, values, idx, depth + 1);
            }
            enc.close_container();
        }
        ColumnData::Variant(v) => {
            encode_variant_raw_into(enc, v.metadata.meta_for_row(row), v.raw_value(row), depth);
        }
        ColumnData::Dictionary { keys, values } => {
            encode_col_row_into(enc, values, keys.get(row), depth);
        }
        ColumnData::Constant { value, .. } => encode_scalar_into(enc, value, depth),
        _ => enc.push_scalar_with(|o| append_col_row_bytes(col, row, o)),
    }
}

fn scalar_uses_subtree_encoder(val: &ScalarValue) -> bool {
    match val {
        ScalarValue::Struct(_) | ScalarValue::Variant(_) => true,
        ScalarValue::List(items) => items.iter().any(scalar_uses_subtree_encoder),
        _ => false,
    }
}

fn col_uses_subtree_encoder(col: &ColumnVector<'_>) -> bool {
    match &col.data {
        ColumnData::Struct { .. } | ColumnData::List { .. } => true,
        ColumnData::Dictionary { values, .. } => col_uses_subtree_encoder(values),
        ColumnData::Constant { value, .. } => scalar_uses_subtree_encoder(value),
        _ => false,
    }
}

fn encode_col_to_variant<'src>(
    col: &ColumnVector<'src>,
    skip_row: Option<usize>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> VariantColumn<'src> {
    let n = col.len();
    let mut vc = VariantColumn::with_capacity(n);
    let (mut pack, mut scratch) = (Vec::new(), Vec::with_capacity(32));
    if col_uses_subtree_encoder(col) {
        let mut enc = VariantSubtreeEncoder::new();
        let mut meta_scratch = Vec::new();
        for r in 0..n {
            if skip_row == Some(r) || !col.is_valid(r) {
                vc.metadata.push_row_meta(r, &VARIANT_EMPTY_METADATA);
                vc.values.push(VariantColumn::null_view());
                continue;
            }
            enc.reset(false);
            encode_col_row_into(&mut enc, col, r, 0);
            if enc.finish_into(&mut meta_scratch, &mut scratch) {
                vc.metadata.push_row_meta(r, &meta_scratch);
                let sv = pack_variant_view(&scratch, &mut pack, &mut vc.buffers, budget)
                    .or_else(|| pack_variant_view(&scratch, &mut pack, &mut vc.buffers, None))
                    .unwrap_or_else(VariantColumn::null_view);
                vc.values.push(sv);
            } else {
                vc.metadata.push_row_meta(r, &VARIANT_EMPTY_METADATA);
                vc.values.push(VariantColumn::null_view());
            }
        }
    } else {
        for r in 0..n {
            if skip_row == Some(r) || !col.is_valid(r) {
                vc.values.push(VariantColumn::null_view());
                continue;
            }
            encode_col_row_bytes(col, r, &mut scratch);
            let sv = pack_variant_view(&scratch, &mut pack, &mut vc.buffers, budget)
                .or_else(|| pack_variant_view(&scratch, &mut pack, &mut vc.buffers, None))
                .unwrap_or_else(VariantColumn::null_view);
            vc.values.push(sv);
        }
    }
    if !flush_pack_buf(&mut pack, &mut vc.buffers, budget) {
        flush_pack_buf(&mut pack, &mut vc.buffers, None);
    }
    vc
}

/// Encodes a slice of owned [`ScalarValue`]s into an owned [`VariantColumn<'static>`],
/// preserving raw `ScalarValue::Variant` metadata+payload bytes and nested `List`/`Struct`/
/// `Date32`/`Timestamp64`/`Decimal128` values.
#[cfg(feature = "engine-vec")]
pub(crate) fn variant_column_from_scalars(scalars: &[ScalarValue]) -> VariantColumn<'static> {
    let n = scalars.len();
    let mut vc = VariantColumn::with_capacity(n);
    let (mut pack, mut scratch, mut meta_scratch) =
        (Vec::new(), Vec::with_capacity(32), Vec::new());
    let mut enc: Option<VariantSubtreeEncoder> = None;
    for (r, s) in scalars.iter().enumerate() {
        match s {
            ScalarValue::Null | ScalarValue::Absent => {
                vc.metadata.push_row_meta(r, &VARIANT_EMPTY_METADATA);
                vc.values.push(VariantColumn::null_view());
            }
            ScalarValue::Variant(framed) => {
                if let Some((meta, raw)) = decode_variant_framed(framed) {
                    vc.metadata.push_row_meta(r, meta);
                    let sv = pack_variant_view(raw, &mut pack, &mut vc.buffers, None)
                        .unwrap_or_else(VariantColumn::null_view);
                    vc.values.push(sv);
                } else {
                    vc.metadata.push_row_meta(r, &VARIANT_EMPTY_METADATA);
                    vc.values.push(VariantColumn::null_view());
                }
            }
            other if scalar_uses_subtree_encoder(other) => {
                let e = enc.get_or_insert_with(VariantSubtreeEncoder::new);
                e.reset(false);
                encode_scalar_into(e, other, 0);
                if e.finish_into(&mut meta_scratch, &mut scratch) {
                    vc.metadata.push_row_meta(r, &meta_scratch);
                    let sv = pack_variant_view(&scratch, &mut pack, &mut vc.buffers, None)
                        .unwrap_or_else(VariantColumn::null_view);
                    vc.values.push(sv);
                } else {
                    vc.metadata.push_row_meta(r, &VARIANT_EMPTY_METADATA);
                    vc.values.push(VariantColumn::null_view());
                }
            }
            other => {
                vc.metadata.push_row_meta(r, &VARIANT_EMPTY_METADATA);
                scratch.clear();
                variant_enc::encode_scalar(&mut scratch, other);
                let sv = pack_variant_view(&scratch, &mut pack, &mut vc.buffers, None)
                    .unwrap_or_else(VariantColumn::null_view);
                vc.values.push(sv);
            }
        }
    }
    flush_pack_buf(&mut pack, &mut vc.buffers, None);
    vc
}

/// Promotes a flat column to a Parquet VARIANT v1 [`ColumnData::Variant`] column owning its own
/// backing buffers, skipping `skip_row`.
pub(crate) fn promote_flat_to_variant(col: &mut ColumnVector<'_>, skip_row: usize) {
    if matches!(col.data, ColumnData::Variant(_)) {
        return;
    }
    let (validity, absent) = (col.validity().cloned(), col.absent().cloned().map(Box::new));
    let vc = encode_col_to_variant(col, Some(skip_row), None);
    *col = ColumnVector::with_validity_and_absent(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(vc)),
        validity,
        absent,
    );
}

/// Attempts to encode `val` directly into an inline `<= 12 B` [`StringView`] for `vc.values[row]`.
#[inline]
pub(crate) fn write_variant_scalar_inline(
    vc: &mut VariantColumn<'_>,
    row: usize,
    val: VariantScalar,
) -> bool {
    let mut tmp = Vec::with_capacity(16);
    match val {
        VariantScalar::Bool(b) => variant_enc::encode_bool(&mut tmp, b),
        VariantScalar::I64(n) => variant_enc::encode_i64(&mut tmp, n),
        VariantScalar::F64(f) => variant_enc::encode_f64(&mut tmp, f),
        VariantScalar::Str(sv) => {
            let Some(bytes) = sv.inline_bytes() else {
                return false;
            };
            if bytes.len() > 11 {
                return false;
            }
            variant_enc::encode_str(&mut tmp, bytes);
        }
    }
    if let Some(inline) = StringView::try_new_inline(&tmp) {
        vc.values[row] = inline;
        true
    } else {
        false
    }
}

fn has_i64_gt_2p53(vals: &[i64], col: &ColumnVector<'_>) -> bool {
    if col.is_fast_all_valid() {
        vals.iter().any(|&v| v.unsigned_abs() > F64_EXACT_INT_LIMIT)
    } else {
        vals.iter()
            .enumerate()
            .any(|(i, &v)| col.is_valid(i) && v.unsigned_abs() > F64_EXACT_INT_LIMIT)
    }
}

fn concat_bitmap(
    a: Option<&ValidityBitmap>,
    a_len: usize,
    b: Option<&ValidityBitmap>,
    b_len: usize,
    default_bit: bool,
) -> Option<ValidityBitmap> {
    if a.is_none() && b.is_none() {
        return None;
    }
    let mut bm = ValidityBitmap::with_capacity(a_len + b_len);
    for (side, len) in [(a, a_len), (b, b_len)] {
        match side {
            None => {
                for _ in 0..len {
                    bm.push(default_bit);
                }
            }
            Some(v) => {
                for i in 0..len {
                    bm.push(if default_bit {
                        v.is_valid(i)
                    } else {
                        i < v.len() && v.is_valid(i)
                    });
                }
            }
        }
    }
    let keep = if default_bit {
        !bm.all_are_valid()
    } else {
        bm.count_valid() > 0
    };
    keep.then_some(bm)
}

fn append_string_views<'src>(
    dv: &mut Vec<StringView>,
    db: &mut BufferBackingList<'src>,
    sv: &[StringView],
    sb: &BufferBackingList<'src>,
) {
    let base = db.len() as u32;
    for buf in sb.as_slice() {
        let _ = db.push(buf.clone());
    }
    if base == 0 {
        dv.extend_from_slice(sv);
    } else {
        dv.reserve(sv.len());
        for &v in sv {
            dv.push(if v.is_inline() {
                v
            } else {
                v.with_loc(v.buf_idx().unwrap_or(0) + base, v.offset().unwrap_or(0))
            });
        }
    }
}

fn can_append_same_type(dst: &ColumnVector<'_>, src: &ColumnVector<'_>) -> bool {
    let compatible = dst.logical_type == src.logical_type
        || matches!(
            (&dst.logical_type, &src.logical_type),
            (
                LogicalType::Dict { value_type: a, .. },
                LogicalType::Dict { value_type: b, .. }
            ) if a == b
        );
    if !compatible {
        return false;
    }
    match (&dst.data, &src.data) {
        (ColumnData::FlatI32(_), ColumnData::FlatI32(_))
        | (ColumnData::FlatI64(_), ColumnData::FlatI64(_))
        | (ColumnData::FlatU64(_), ColumnData::FlatU64(_))
        | (ColumnData::FlatI128(_), ColumnData::FlatI128(_))
        | (ColumnData::FlatF64(_), ColumnData::FlatF64(_))
        | (ColumnData::FlatBool(_), ColumnData::FlatBool(_))
        | (ColumnData::StringView { .. }, ColumnData::StringView { .. })
        | (ColumnData::Variant(_), ColumnData::Variant(_)) => true,
        (ColumnData::Dictionary { values: dv, .. }, ColumnData::Dictionary { values: sv, .. }) => {
            Arc::ptr_eq(dv, sv)
        }
        (ColumnData::Constant { value: dv, .. }, ColumnData::Constant { value: sv, .. }) => {
            dv == sv
        }
        (ColumnData::Struct { fields: df, .. }, ColumnData::Struct { fields: sf, .. }) => {
            df.len() == sf.len()
                && df
                    .iter()
                    .zip(sf)
                    .all(|((a, d), (b, s))| a == b && can_append_same_type(d, s))
        }
        (
            ColumnData::List {
                offsets: doff,
                values: dv,
            },
            ColumnData::List {
                offsets: soff,
                values: sv,
            },
        ) => {
            doff.last()
                .copied()
                .unwrap_or(0)
                .checked_add(soff.last().copied().unwrap_or(0))
                .is_some()
                && can_append_same_type(dv, sv)
        }
        _ => false,
    }
}

fn append_same_type_unchecked<'src>(dst: &mut ColumnVector<'src>, src: &ColumnVector<'src>) {
    let (dst_len, src_len) = (dst.len(), src.len());
    macro_rules! ext {
        ($($v:ident),+) => {
            match (&mut dst.data, &src.data) {
                $((ColumnData::$v(d), ColumnData::$v(s)) => d.extend_from_slice(s),)+
                (
                    ColumnData::StringView { views: dv, buffers: db },
                    ColumnData::StringView { views: sv, buffers: sb },
                ) => append_string_views(dv, db, sv, sb),
                (
                    ColumnData::Dictionary { keys: dk, .. },
                    ColumnData::Dictionary { keys: sk, .. },
                ) => {
                    dk.extend_from(sk);
                    if let LogicalType::Dict { key_bits, .. } = &mut dst.logical_type {
                        *key_bits = dk.key_bits();
                    }
                }
                (ColumnData::Constant { len: dl, .. }, ColumnData::Constant { len: sl, .. }) => {
                    *dl += *sl;
                }
                (ColumnData::Variant(dv), ColumnData::Variant(sv)) => dv.append(sv),
                (
                    ColumnData::Struct { fields: df, len: dl },
                    ColumnData::Struct { fields: sf, len: sl },
                ) => {
                    for ((_, d), (_, s)) in df.iter_mut().zip(sf) {
                        append_same_type_unchecked(d, s);
                    }
                    *dl += *sl;
                }
                (
                    ColumnData::List { offsets: doff, values: dv },
                    ColumnData::List { offsets: soff, values: sv },
                ) => {
                    append_same_type_unchecked(dv, sv);
                    let base = *doff.last().unwrap_or(&0);
                    doff.extend(soff.iter().skip(1).map(|&o| base + o));
                }
                _ => unreachable!("verified by can_append_same_type"),
            }
        };
    }
    ext!(FlatI32, FlatI64, FlatU64, FlatI128, FlatF64, FlatBool);
    let val = concat_bitmap(dst.validity(), dst_len, src.validity(), src_len, true);
    let abs = concat_bitmap(dst.absent(), dst_len, src.absent(), src_len, false).map(Box::new);
    dst.set_validity_and_absent(val, abs);
}

fn try_append_same_type<'src>(dst: &mut ColumnVector<'src>, src: &ColumnVector<'src>) -> bool {
    if !can_append_same_type(dst, src) {
        return false;
    }
    append_same_type_unchecked(dst, src);
    true
}

/// Appends `src` into `dst` in-place when types match, or promotes via [`merge_and_promote`].
#[cfg(feature = "engine-vec")]
pub(crate) fn append_or_promote<'src>(
    dst: &mut ColumnVector<'src>,
    src: &ColumnVector<'src>,
    mode: NumericDriftMode,
    budget: Option<&Arc<dyn BudgetAccount>>,
) {
    if !try_append_same_type(dst, src) {
        let left = core::mem::replace(dst, ColumnVector::new_empty(LogicalType::Null, 0));
        *dst = merge_and_promote_into(&left, src, mode, budget);
    }
}

/// Merges two [`ColumnVector`]s across potential schema drift, preserving per-column buffer
/// ownership and zero-rewrite [`VariantMeta`] transitions.
#[must_use]
pub fn merge_and_promote<'src>(
    a: &ColumnVector<'src>,
    b: &ColumnVector<'src>,
    mode: NumericDriftMode,
) -> ColumnVector<'src> {
    merge_and_promote_into(a, b, mode, None)
}

fn effective_validity(col: &ColumnVector<'_>) -> Option<ValidityBitmap> {
    if matches!(
        col.data,
        ColumnData::Constant {
            value: ScalarValue::Null | ScalarValue::Absent,
            ..
        }
    ) {
        return (!col.is_empty()).then(|| ValidityBitmap::all_null(col.len()));
    }
    col.validity().cloned()
}

fn effective_absent(col: &ColumnVector<'_>) -> Option<ValidityBitmap> {
    if matches!(
        col.data,
        ColumnData::Constant {
            value: ScalarValue::Absent,
            ..
        }
    ) {
        return (!col.is_empty()).then(|| ValidityBitmap::all_valid(col.len()));
    }
    col.absent().cloned()
}

fn materialize_const_into_flat<'src>(
    ty: &LogicalType,
    val: &ScalarValue,
    len: usize,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Option<ColumnData<'src>> {
    let pack_bytes = |b: &[u8]| {
        let mut buffers = BufferBackingList::Empty;
        let sv = StringView::try_new_inline(b).unwrap_or_else(|| {
            let bk = BufferBacking::from_vec_with_budget(b.to_vec(), budget)
                .unwrap_or_else(|| BufferBacking::from_vec(b.to_vec()));
            let idx = buffers.push(bk);
            StringView::new_outline(b, idx, 0)
        });
        ColumnData::StringView {
            views: vec![sv; len],
            buffers,
        }
    };
    match (ty, val) {
        (LogicalType::Bool, ScalarValue::Bool(b)) => {
            Some(ColumnData::FlatBool(vec![u8::from(*b); len]))
        }
        (LogicalType::Int32, ScalarValue::Int32(v))
        | (LogicalType::Date32, ScalarValue::Date32(v)) => Some(ColumnData::FlatI32(vec![*v; len])),
        (LogicalType::Int64, ScalarValue::Int64(v)) => Some(ColumnData::FlatI64(vec![*v; len])),
        (LogicalType::UInt64, ScalarValue::UInt64(v)) => Some(ColumnData::FlatU64(vec![*v; len])),
        (
            LogicalType::Timestamp64 {
                unit: tu,
                tz_id: tz,
            },
            ScalarValue::Timestamp64 { ticks, tz_id, unit },
        ) if tu == unit && tz == tz_id => Some(ColumnData::FlatI64(vec![*ticks; len])),
        (LogicalType::Float64, ScalarValue::Float64(v)) => Some(ColumnData::FlatF64(vec![*v; len])),
        (
            LogicalType::Decimal { precision, scale },
            ScalarValue::Decimal128 {
                value, scale: s, ..
            },
        ) if scale == s => {
            if *precision <= 9 {
                i32::try_from(*value)
                    .ok()
                    .map(|v| ColumnData::FlatI32(vec![v; len]))
            } else if *precision <= 18 {
                i64::try_from(*value)
                    .ok()
                    .map(|v| ColumnData::FlatI64(vec![v; len]))
            } else {
                Some(ColumnData::FlatI128(vec![*value; len]))
            }
        }
        (LogicalType::Utf8, ScalarValue::Utf8(s)) => Some(pack_bytes(s.as_bytes())),
        (LogicalType::Binary, ScalarValue::Binary(b)) => Some(pack_bytes(b)),
        _ => None,
    }
}

fn pad_slice<T: Copy>(src: &[T], zero: T, pad_len: usize, pad_first: bool) -> Vec<T> {
    let mut out = Vec::with_capacity(pad_len + src.len());
    if pad_first {
        out.resize(pad_len, zero);
        out.extend_from_slice(src);
    } else {
        out.extend_from_slice(src);
        out.resize(src.len() + pad_len, zero);
    }
    out
}

fn prepend_or_append_null_side<'src>(
    typed: &ColumnVector<'src>,
    null_len: usize,
    null_first: bool,
    merged_val: Option<ValidityBitmap>,
    merged_abs: Option<Box<ValidityBitmap>>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Option<ColumnVector<'src>> {
    macro_rules! pad_flat {
        ($($var:ident => $zero:expr),+ $(,)?) => {
            match &typed.data {
                $(ColumnData::$var(v) => ColumnData::$var(pad_slice(v, $zero, null_len, null_first)),)+
                ColumnData::StringView { views, buffers } => ColumnData::StringView {
                    views: pad_slice(views, StringView::EMPTY, null_len, null_first),
                    buffers: buffers.clone(),
                },
                ColumnData::Variant(vc) => {
                    let mut meta = vc.metadata.clone();
                    meta.pad_null_rows(null_len, null_first);
                    ColumnData::Variant(Box::new(VariantColumn::from_meta_parts(
                        meta,
                        pad_slice(&vc.values, VariantColumn::null_view(), null_len, null_first),
                        vc.buffers.clone(),
                    )))
                }
                ColumnData::Dictionary { keys, values } => {
                    if values.is_empty() && null_len > 0 {
                        return None;
                    }
                    ColumnData::Dictionary {
                        keys: match keys {
                            DictKeys::U16(k) => DictKeys::U16(pad_slice(k, 0, null_len, null_first)),
                            DictKeys::U32(k) => DictKeys::U32(pad_slice(k, 0, null_len, null_first)),
                        },
                        values: Arc::clone(values),
                    }
                }
                ColumnData::Constant { value, len } => {
                    let flat = materialize_const_into_flat(
                        &typed.logical_type,
                        value,
                        *len,
                        budget,
                    )?;
                    let tmp = ColumnVector::new(typed.logical_type.clone(), flat);
                    return prepend_or_append_null_side(
                        &tmp,
                        null_len,
                        null_first,
                        merged_val,
                        merged_abs,
                        budget,
                    );
                }
                ColumnData::Struct { fields, len } => {
                    let null_bm = (null_len > 0).then(|| ValidityBitmap::all_null(null_len));
                    let mut out_fields = Vec::with_capacity(fields.len());
                    for (name, fcol) in fields {
                        let (eff_v, eff_a, flen) =
                            (effective_validity(fcol), effective_absent(fcol), fcol.len());
                        let (v_pair, a_pair) = if null_first {
                            (
                                (null_bm.as_ref(), null_len, eff_v.as_ref(), flen),
                                (None, null_len, eff_a.as_ref(), flen),
                            )
                        } else {
                            (
                                (eff_v.as_ref(), flen, null_bm.as_ref(), null_len),
                                (eff_a.as_ref(), flen, None, null_len),
                            )
                        };
                        let cval = concat_bitmap(v_pair.0, v_pair.1, v_pair.2, v_pair.3, true);
                        let cabs =
                            concat_bitmap(a_pair.0, a_pair.1, a_pair.2, a_pair.3, false).map(Box::new);
                        let padded = if fcol.logical_type == LogicalType::Null {
                            ColumnVector::with_validity_and_absent(
                                LogicalType::Null,
                                ColumnData::Constant {
                                    value: ScalarValue::Null,
                                    len: flen + null_len,
                                },
                                cval,
                                cabs,
                            )
                        } else {
                            prepend_or_append_null_side(
                                fcol,
                                null_len,
                                null_first,
                                cval,
                                cabs,
                                budget,
                            )?
                        };
                        out_fields.push((name.clone(), padded));
                    }
                    ColumnData::Struct {
                        fields: out_fields,
                        len: *len + null_len,
                    }
                }
                ColumnData::List { offsets, values } => {
                    let mut new_offsets = Vec::with_capacity(
                        offsets.len() + null_len + usize::from(offsets.is_empty()),
                    );
                    if offsets.is_empty() {
                        new_offsets.resize(null_len + 1, 0);
                    } else if null_first {
                        new_offsets.resize(null_len, 0);
                        new_offsets.extend_from_slice(offsets);
                    } else {
                        let end = *offsets.last().unwrap_or(&0);
                        new_offsets.extend_from_slice(offsets);
                        new_offsets.resize(offsets.len() + null_len, end);
                    }
                    ColumnData::List {
                        offsets: new_offsets,
                        values: values.clone(),
                    }
                }
            }
        };
    }
    let data = pad_flat!(
        FlatI32 => 0,
        FlatI64 => 0,
        FlatU64 => 0,
        FlatI128 => 0,
        FlatF64 => 0.0,
        FlatBool => 0,
    );
    Some(ColumnVector::with_validity_and_absent(
        typed.logical_type.clone(),
        data,
        merged_val,
        merged_abs,
    ))
}

fn col_to_variant_column<'src>(
    col: &ColumnVector<'src>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> VariantColumn<'src> {
    if let ColumnData::Variant(vc) = &col.data {
        return (**vc).clone();
    }
    let n = col.len();
    if let ColumnData::Dictionary { keys, values } = &col.data
        && let ColumnData::Variant(inner_vc) = &values.data
    {
        let mut out_vals = Vec::with_capacity(n);
        let meta = match &inner_vc.metadata {
            VariantMeta::Shared(arc) => VariantMeta::Shared(Arc::clone(arc)),
            VariantMeta::PerRow { views, buffers } => {
                let mapped = (0..n)
                    .map(|r| {
                        if col.is_valid(r) {
                            views[keys.get(r)]
                        } else {
                            StringView::new_inline(&VARIANT_EMPTY_METADATA)
                        }
                    })
                    .collect();
                VariantMeta::PerRow {
                    views: mapped,
                    buffers: buffers.clone(),
                }
            }
        };
        for r in 0..n {
            out_vals.push(if col.is_valid(r) {
                inner_vc.values[keys.get(r)]
            } else {
                VariantColumn::null_view()
            });
        }
        return VariantColumn::from_meta_parts(meta, out_vals, inner_vc.buffers.clone());
    }
    if let ColumnData::Constant {
        value: ScalarValue::Variant(framed),
        len,
    } = &col.data
        && let Some((meta, raw)) = decode_variant_framed(framed)
    {
        let mut buffers = BufferBackingList::Empty;
        let sv = StringView::try_new_inline(raw).unwrap_or_else(|| {
            let bk = BufferBacking::from_vec_with_budget(raw.to_vec(), budget)
                .unwrap_or_else(|| BufferBacking::from_vec(raw.to_vec()));
            let idx = buffers.push(bk);
            StringView::new_outline(raw, idx, 0)
        });
        return VariantColumn::from_parts(meta.to_vec(), vec![sv; *len], buffers);
    }
    if let ColumnData::Constant { value, len } = &col.data
        && scalar_uses_subtree_encoder(value)
    {
        let mut enc = VariantSubtreeEncoder::new();
        let (mut meta, mut raw) = (Vec::new(), Vec::new());
        encode_scalar_into(&mut enc, value, 0);
        if enc.finish_into(&mut meta, &mut raw) {
            let mut buffers = BufferBackingList::Empty;
            let sv = StringView::try_new_inline(&raw).unwrap_or_else(|| {
                let bk = BufferBacking::from_vec_with_budget(raw.clone(), budget)
                    .unwrap_or_else(|| BufferBacking::from_vec(raw.clone()));
                let idx = buffers.push(bk);
                StringView::new_outline(&raw, idx, 0)
            });
            return VariantColumn::from_parts(meta, vec![sv; *len], buffers);
        }
        return VariantColumn::from_parts(
            VARIANT_EMPTY_METADATA.to_vec(),
            vec![VariantColumn::null_view(); *len],
            BufferBackingList::Empty,
        );
    }
    encode_col_to_variant(col, None, budget)
}

fn merge_and_promote_into<'src>(
    a: &ColumnVector<'src>,
    b: &ColumnVector<'src>,
    mode: NumericDriftMode,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> ColumnVector<'src> {
    let mut fast = a.clone();
    if try_append_same_type(&mut fast, b) {
        return fast;
    }
    let total = a.len() + b.len();
    let (eff_a_val, eff_b_val) = (effective_validity(a), effective_validity(b));
    let (eff_a_abs, eff_b_abs) = (effective_absent(a), effective_absent(b));
    let merged_val = concat_bitmap(
        eff_a_val.as_ref(),
        a.len(),
        eff_b_val.as_ref(),
        b.len(),
        true,
    );
    let merged_abs = concat_bitmap(
        eff_a_abs.as_ref(),
        a.len(),
        eff_b_abs.as_ref(),
        b.len(),
        false,
    )
    .map(Box::new);

    if a.logical_type == LogicalType::Null && b.logical_type == LogicalType::Null {
        return ColumnVector::with_validity_and_absent(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: total,
            },
            merged_val,
            merged_abs,
        );
    }

    for (null_side, typed_side, null_first) in [(a, b, true), (b, a, false)] {
        if null_side.logical_type == LogicalType::Null
            && let Some(res) = prepend_or_append_null_side(
                typed_side,
                null_side.len(),
                null_first,
                merged_val.clone(),
                merged_abs.clone(),
                budget,
            )
        {
            return res;
        }
    }

    if a.logical_type == b.logical_type
        && (matches!(a.data, ColumnData::Constant { .. })
            || matches!(b.data, ColumnData::Constant { .. }))
    {
        let mat_side = |col: &ColumnVector<'src>,
                        val: &Option<ValidityBitmap>,
                        abs: &Option<ValidityBitmap>| match &col.data {
            ColumnData::Constant { value, len } => {
                materialize_const_into_flat(&col.logical_type, value, *len, budget).map(|d| {
                    ColumnVector::with_validity_and_absent(
                        col.logical_type.clone(),
                        d,
                        val.clone(),
                        abs.clone().map(Box::new),
                    )
                })
            }
            _ => Some(col.clone()),
        };
        if let (Some(mut fa), Some(fb)) = (
            mat_side(a, &eff_a_val, &eff_a_abs),
            mat_side(b, &eff_b_val, &eff_b_abs),
        ) && try_append_same_type(&mut fa, &fb)
        {
            return fa;
        }
    }

    if let (
        ColumnData::Dictionary {
            keys: ka,
            values: va,
        },
        ColumnData::Dictionary {
            keys: kb,
            values: vb,
        },
    ) = (&a.data, &b.data)
        && va.logical_type == vb.logical_type
    {
        let vals = merge_and_promote_into(va, vb, mode, budget);
        let base = va.len() as u32;
        let combined_u32: Vec<u32> = (0..ka.len())
            .map(|i| ka.get(i) as u32)
            .chain((0..kb.len()).map(|i| kb.get(i) as u32 + base))
            .collect();
        let dkeys = DictKeys::from_u32_vec(combined_u32, vals.len());
        let lt = LogicalType::Dict {
            key_bits: dkeys.key_bits(),
            value_type: Box::new(vals.logical_type.clone()),
        };
        return ColumnVector::with_validity_and_absent(
            lt,
            ColumnData::Dictionary {
                keys: dkeys,
                values: Arc::new(vals),
            },
            merged_val,
            merged_abs,
        );
    }

    if mode == NumericDriftMode::Sql3vl {
        let widen = match (&a.data, &b.data) {
            (ColumnData::FlatI64(vi), ColumnData::FlatF64(vf))
                if a.logical_type == LogicalType::Int64 && !has_i64_gt_2p53(vi, a) =>
            {
                Some(
                    vi.iter()
                        .map(|&x| x as f64)
                        .chain(vf.iter().copied())
                        .collect(),
                )
            }
            (ColumnData::FlatF64(vf), ColumnData::FlatI64(vi))
                if b.logical_type == LogicalType::Int64 && !has_i64_gt_2p53(vi, b) =>
            {
                Some(
                    vf.iter()
                        .copied()
                        .chain(vi.iter().map(|&x| x as f64))
                        .collect(),
                )
            }
            _ => None,
        };
        if let Some(out) = widen {
            return ColumnVector::with_validity_and_absent(
                LogicalType::Float64,
                ColumnData::FlatF64(out),
                merged_val,
                merged_abs,
            );
        }
    }

    let mut vc_a = col_to_variant_column(a, budget);
    let vc_b = col_to_variant_column(b, budget);
    vc_a.append(&vc_b);
    ColumnVector::with_validity_and_absent(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(vc_a)),
        merged_val,
        merged_abs,
    )
}

#[cfg(test)]
mod variant_invariant_tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn variant_hash_commutes_unsorted_objects_and_normalizes_timestamp_units() {
        let seed = 0x1234_5678_9abc_def0u64;

        // Build two unsorted metadata dictionaries with reversed key orders: ["beta", "alpha"] vs ["alpha", "beta"].
        let build_unsorted_meta = |keys: &[&[u8]]| -> Vec<u8> {
            let mut out = Vec::new();
            out.push(0x01); // version=1, sorted=0, offset_size=1
            out.push(keys.len() as u8);
            let mut off = 0u8;
            out.push(off);
            for k in keys {
                off += k.len() as u8;
                out.push(off);
            }
            for k in keys {
                out.extend_from_slice(k);
            }
            out
        };

        let meta_ab = build_unsorted_meta(&[b"alpha", b"beta"]);
        let meta_ba = build_unsorted_meta(&[b"beta", b"alpha"]);

        let mut v1 = Vec::new();
        variant_enc::encode_i64(&mut v1, 10);
        let mut v2 = Vec::new();
        variant_enc::encode_str(&mut v2, b"hello");

        let mut obj_ab = Vec::new();
        variant_enc::encode_object(&mut obj_ab, &[(0, &v1), (1, &v2)]);
        let mut obj_ba = Vec::new();
        variant_enc::encode_object(&mut obj_ba, &[(0, &v2), (1, &v1)]);

        let ref_ab = VariantRef::decode(&meta_ab, &obj_ab).unwrap();
        let ref_ba = VariantRef::decode(&meta_ba, &obj_ba).unwrap();
        assert_eq!(ref_ab.cmp_jq_total(&ref_ba), Ordering::Equal);
        assert_eq!(ref_ab.hash(seed), ref_ba.hash(seed));

        // Cross-unit equal Timestamp64 instants must hash identically.
        let ts_us = VariantRef::Timestamp64 {
            ticks: 1_000,
            unit: TimeUnit::Microsecond,
            tz_id: 0,
        };
        let ts_ns = VariantRef::Timestamp64 {
            ticks: 1_000_000,
            unit: TimeUnit::Nanosecond,
            tz_id: 0,
        };
        let ts_ms = VariantRef::Timestamp64 {
            ticks: 1,
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        };
        assert_eq!(ts_us.cmp_jq_total(&ts_ns), Ordering::Equal);
        assert_eq!(ts_ms.cmp_jq_total(&ts_ns), Ordering::Equal);
        assert_eq!(ts_us.hash(seed), ts_ns.hash(seed));
        assert_eq!(ts_ms.hash(seed), ts_ns.hash(seed));

        // Temporal VariantRef must not compare numerically against Int32 / Int64 scalars.
        assert_eq!(
            VariantRef::Date32(10).cmp_vs_scalar(&ScalarValue::Int32(10)),
            None
        );
        assert_eq!(
            VariantRef::Date32(10).cmp_vs_scalar(&ScalarValue::Int64(10)),
            None
        );
        assert_eq!(ts_ns.cmp_vs_scalar(&ScalarValue::Int64(1_000_000)), None);
        assert_eq!(
            ts_us.cmp_vs_scalar(&ScalarValue::Timestamp64 {
                ticks: 1_000_000,
                tz_id: 0,
                unit: TimeUnit::Nanosecond,
            }),
            Some(Ordering::Equal)
        );
    }

    #[test]
    fn dictionary_variant_promote_framing_timestamp_hash_and_validity_invariants() {
        use crate::model::columnar::hash::{hash_col_row, hash_scalar};
        use crate::model::columnar::{ColumnData, ColumnVector, LogicalType, ValidityBitmap};
        use alloc::sync::Arc;

        // 1. Strict decode_variant_framed rejects unframed bytes.
        assert!(decode_variant_framed(&[0x00]).is_none());
        assert!(decode_variant_framed(&[0xFF, 0xFF, 0xFF, 0x7F]).is_none());

        // 2. encode_timestamp64 checked overflow returns false instead of saturating.
        let mut raw_ts = Vec::new();
        assert!(!variant_enc::encode_timestamp64(
            &mut raw_ts,
            i64::MAX,
            0,
            TimeUnit::Second,
        ));

        // 3. Dictionary validity/absent lifting + Constant Null/Absent predicates never lie.
        let mut inner = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 0, 0]));
        let mut vbm = ValidityBitmap::all_valid(3);
        vbm.set_null(1);
        vbm.set_null(2);
        let mut abm = ValidityBitmap::all_null(3);
        abm.set_valid(2);
        inner.set_validity_and_absent(Some(vbm), Some(Box::new(abm)));
        let dict = ColumnVector::wrap_dictionary_arc(vec![0, 1, 2, 0], Arc::new(inner));
        assert!(!dict.is_fast_all_valid());
        assert!(dict.is_valid(0));
        assert!(dict.is_null(1) && !dict.is_absent(1));
        assert!(dict.is_absent(2) && !dict.is_null(2));
        assert!(dict.is_valid(3));

        let c_null = ColumnVector::new(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: 2,
            },
        );
        assert!(!c_null.is_fast_all_valid());
        assert!(c_null.is_null(0) && !c_null.is_valid(0));
        let c_abs = ColumnVector::new(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Absent,
                len: 2,
            },
        );
        assert!(!c_abs.is_fast_all_valid());
        assert!(c_abs.is_absent(0) && !c_abs.is_null(0));

        // 4. hash_col_row and hash_scalar normalize Timestamp64 across units to match VariantRef::hash.
        let seed = 0xCAFE_BABEu64;
        let col_s = ColumnVector::new(
            LogicalType::Timestamp64 {
                unit: TimeUnit::Second,
                tz_id: 0,
            },
            ColumnData::FlatI64(vec![1]),
        );
        let col_ns = ColumnVector::new(
            LogicalType::Timestamp64 {
                unit: TimeUnit::Nanosecond,
                tz_id: 0,
            },
            ColumnData::FlatI64(vec![1_000_000_000]),
        );
        let h_s = hash_col_row(&col_s, 0, seed);
        let h_ns = hash_col_row(&col_ns, 0, seed);
        let h_var = VariantRef::Timestamp64 {
            ticks: 1_000,
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        }
        .hash(seed);
        assert_eq!(h_s, h_ns);
        assert_eq!(h_s, h_var);
        assert_eq!(
            hash_scalar(
                &ScalarValue::Timestamp64 {
                    ticks: 1,
                    tz_id: 0,
                    unit: TimeUnit::Second,
                },
                seed,
            ),
            h_ns
        );

        // 5. merge_and_promote_into with Dictionary<Variant> transitions metadata cleanly.
        let make_dict_var = |key: &[u8], val: i64| -> ColumnVector<'static> {
            let mut mb = VariantMetadataBuilder::with_seed(11);
            let kid = mb.intern(key);
            let (meta, rm) = mb.finish();
            let mut iv = Vec::new();
            variant_enc::encode_i64(&mut iv, val);
            let mut obj = Vec::new();
            variant_enc::encode_object(&mut obj, &[(rm[kid as usize], &iv)]);
            let mut bufs = BufferBackingList::Empty;
            let sv = StringView::try_new_inline(&obj).unwrap_or_else(|| {
                let idx = bufs.push(BufferBacking::from_vec(obj.clone()));
                StringView::new_outline(&obj, idx, 0)
            });
            let inner_v = ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(meta, vec![sv], bufs))),
            );
            ColumnVector::wrap_dictionary_arc(vec![0, 0], Arc::new(inner_v))
        };
        let dst_col = make_dict_var(b"first_key", 11);
        let src_col = make_dict_var(b"second_key", 22);
        let merged_dict = merge_and_promote(&dst_col, &src_col, NumericDriftMode::Sql3vl);
        let ColumnData::Dictionary { keys, values } = &merged_dict.data else {
            panic!("expected Dictionary<Variant>");
        };
        let ColumnData::Variant(vc) = &values.data else {
            panic!("expected inner Variant column");
        };
        assert!(!vc.metadata.is_shared());
        let VariantRef::Object(o0) = vc.value_ref(keys.get(0)).unwrap() else {
            panic!("expected Object at row 0");
        };
        let VariantRef::Object(o2) = vc.value_ref(keys.get(2)).unwrap() else {
            panic!("expected Object at row 2");
        };
        assert!(matches!(
            o0.get(b"first_key"),
            Some(VariantRef::Int8(11) | VariantRef::Int64(11))
        ));
        assert!(matches!(
            o2.get(b"second_key"),
            Some(VariantRef::Int8(22) | VariantRef::Int64(22))
        ));

        let int_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![77]));
        let promoted = merge_and_promote(&dst_col, &int_col, NumericDriftMode::Sql3vl);
        let ColumnData::Variant(vc2) = &promoted.data else {
            panic!("expected promoted flat Variant column");
        };
        let VariantRef::Object(p0) = vc2.value_ref(0).unwrap() else {
            panic!("expected Object at row 0");
        };
        assert!(matches!(
            p0.get(b"first_key"),
            Some(VariantRef::Int8(11) | VariantRef::Int64(11))
        ));
        assert!(matches!(
            vc2.value_ref(2),
            Some(VariantRef::Int8(77) | VariantRef::Int64(77))
        ));
    }

    #[test]
    fn try_append_same_type_is_atomic_on_struct_and_list_failure() {
        let make_dict_col = |vals: Vec<i64>, keys: Vec<u16>| {
            let inner = Arc::new(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vals),
            ));
            ColumnVector::new(
                LogicalType::Dict {
                    key_bits: 16,
                    value_type: Box::new(LogicalType::Int64),
                },
                ColumnData::Dictionary {
                    keys: DictKeys::U16(keys),
                    values: inner,
                },
            )
        };
        let struct_ty = LogicalType::Struct(Arc::from([
            (Box::from("a"), LogicalType::Int64),
            (
                Box::from("b"),
                LogicalType::Dict {
                    key_bits: 16,
                    value_type: Box::new(LogicalType::Int64),
                },
            ),
        ]));
        let make_struct = |a: Vec<i64>, b_vals: Vec<i64>, b_keys: Vec<u16>| {
            let len = a.len();
            ColumnVector::new(
                struct_ty.clone(),
                ColumnData::Struct {
                    fields: vec![
                        (
                            Box::from("a"),
                            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(a)),
                        ),
                        (Box::from("b"), make_dict_col(b_vals, b_keys)),
                    ],
                    len,
                },
            )
        };
        let mut dst = make_struct(vec![1, 2], vec![10], vec![0, 0]);
        let src = make_struct(vec![3], vec![20], vec![0]);
        // Distinct dictionary Arcs force failure on field 1; field 0 must stay untouched.
        assert!(!try_append_same_type(&mut dst, &src));
        assert_eq!(dst.len(), 2);
        let ColumnData::Struct { fields, .. } = &dst.data else {
            panic!("expected Struct");
        };
        assert_eq!(fields[0].1.len(), 2);
        assert_eq!(fields[1].1.len(), 2);

        // Same atomicity for List<Struct>.
        let list_ty = LogicalType::List(Box::new(struct_ty));
        let mut ldst = ColumnVector::new(
            list_ty.clone(),
            ColumnData::List {
                offsets: vec![0, 2],
                values: Box::new(dst.clone()),
            },
        );
        let lsrc = ColumnVector::new(
            list_ty,
            ColumnData::List {
                offsets: vec![0, 1],
                values: Box::new(src),
            },
        );
        assert!(!try_append_same_type(&mut ldst, &lsrc));
        assert_eq!(ldst.len(), 1);
        let ColumnData::List { offsets, values } = &ldst.data else {
            panic!("expected List");
        };
        assert_eq!(offsets, &[0, 2]);
        let ColumnData::Struct { fields, .. } = &values.data else {
            panic!("expected inner Struct");
        };
        assert_eq!(fields[0].1.len(), 2);
    }

    #[test]
    fn null_merge_and_variant_promotion_preserve_struct_list_and_nested_variant_meta() {
        use crate::model::columnar::hash::{hash_col_row, hash_scalar};

        let make_var_obj = |key: &[u8], val: i64| -> Vec<u8> {
            let mut mb = VariantMetadataBuilder::with_seed(5);
            let kid = mb.intern(key);
            let (meta, rm) = mb.finish();
            let mut iv = Vec::new();
            variant_enc::encode_i64(&mut iv, val);
            let mut obj = Vec::new();
            variant_enc::encode_object(&mut obj, &[(rm[kid as usize], &iv)]);
            let mut framed = Vec::with_capacity(4 + meta.len() + obj.len());
            framed.extend_from_slice(&(meta.len() as u32).to_le_bytes());
            framed.extend_from_slice(&meta);
            framed.extend_from_slice(&obj);
            framed
        };

        let struct_ty = LogicalType::Struct(Arc::from([
            (Box::from("x"), LogicalType::Int64),
            (Box::from("y"), LogicalType::Utf8),
        ]));
        let s_col = ColumnVector::new(
            struct_ty.clone(),
            ColumnData::Struct {
                fields: vec![
                    (
                        Box::from("x"),
                        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20])),
                    ),
                    (
                        Box::from("y"),
                        ColumnVector::new(
                            LogicalType::Utf8,
                            ColumnData::StringView {
                                views: vec![
                                    StringView::new_inline(b"hi"),
                                    StringView::new_inline(b"yo"),
                                ],
                                buffers: BufferBackingList::Empty,
                            },
                        ),
                    ),
                ],
                len: 2,
            },
        );
        let null_col = ColumnVector::new(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: 2,
            },
        );

        // Null + Struct and Struct + Null both preserve typed Struct columns.
        let ns = merge_and_promote(&null_col, &s_col, NumericDriftMode::Sql3vl);
        assert_eq!(ns.logical_type, struct_ty);
        assert!(ns.is_null(0) && ns.is_null(1) && ns.is_valid(2) && ns.is_valid(3));
        assert_eq!(
            ns.slice_row_typed_scalar(2),
            s_col.slice_row_typed_scalar(0)
        );
        let sn = merge_and_promote(&s_col, &null_col, NumericDriftMode::Sql3vl);
        assert_eq!(sn.logical_type, struct_ty);
        assert!(sn.is_valid(0) && sn.is_valid(1) && sn.is_null(2) && sn.is_null(3));
        assert_eq!(
            sn.slice_row_typed_scalar(1),
            s_col.slice_row_typed_scalar(1)
        );

        // Null + List and List + Null preserve typed List columns.
        let l_col = ColumnVector::new(
            LogicalType::List(Box::new(LogicalType::Int64)),
            ColumnData::List {
                offsets: vec![0, 2, 3],
                values: Box::new(ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![1, 2, 3]),
                )),
            },
        );
        let nl = merge_and_promote(&null_col, &l_col, NumericDriftMode::Sql3vl);
        assert_eq!(nl.logical_type, l_col.logical_type);
        assert!(nl.is_null(0) && nl.is_null(1));
        assert_eq!(
            nl.slice_row_typed_scalar(2),
            ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Int64(2)])
        );
        let ln = merge_and_promote(&l_col, &null_col, NumericDriftMode::Sql3vl);
        assert_eq!(ln.logical_type, l_col.logical_type);
        assert_eq!(
            ln.slice_row_typed_scalar(1),
            ScalarValue::List(vec![ScalarValue::Int64(3)])
        );
        assert!(ln.is_null(2) && ln.is_null(3));

        // Struct promoted to Variant encodes objects with full metadata and matches hash_col_row.
        let int_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![99]));
        let promoted_s = merge_and_promote(&s_col, &int_col, NumericDriftMode::Sql3vl);
        let ColumnData::Variant(vc_s) = &promoted_s.data else {
            panic!("expected Variant");
        };
        let VariantRef::Object(o0) = vc_s.value_ref(0).unwrap() else {
            panic!("expected Object at row 0");
        };
        assert!(matches!(o0.get(b"x"), Some(VariantRef::Int64(10))));
        assert!(matches!(o0.get(b"y"), Some(VariantRef::Str(b"hi"))));

        // Hash parity across typed Struct/List, ScalarValue::Struct/List, and promoted Variant.
        let seed = 0x517c_c1b7_2722_0a95u64;
        assert_eq!(
            hash_col_row(&s_col, 0, seed),
            hash_col_row(&promoted_s, 0, seed)
        );
        assert_eq!(
            hash_col_row(&s_col, 0, seed),
            hash_scalar(&s_col.slice_row_typed_scalar(0), seed)
        );
        // Reversed field order in Struct must hash identically to Variant Object.
        let s_rev = ScalarValue::Struct(vec![
            (Box::from("y"), ScalarValue::Utf8(String::from("hi"))),
            (Box::from("x"), ScalarValue::Int64(10)),
        ]);
        assert_eq!(
            hash_scalar(&s_rev, seed),
            hash_col_row(&promoted_s, 0, seed)
        );

        // Nested List<Struct> hash parity with promoted Variant.
        let ls_col = ColumnVector::new(
            LogicalType::List(Box::new(struct_ty)),
            ColumnData::List {
                offsets: vec![0, 2],
                values: Box::new(s_col),
            },
        );
        let promoted_ls = merge_and_promote(&ls_col, &int_col, NumericDriftMode::Sql3vl);
        assert_eq!(
            hash_col_row(&ls_col, 0, seed),
            hash_col_row(&promoted_ls, 0, seed)
        );
        assert_eq!(
            hash_col_row(&ls_col, 0, seed),
            hash_scalar(&ls_col.slice_row_typed_scalar(0), seed)
        );

        // List<Variant> and Constant(List<Variant>) preserve nested object metadata.
        let framed_a = make_var_obj(b"alpha", 1);
        let framed_b = make_var_obj(b"beta", 2);
        let (ma, ra) = decode_variant_framed(&framed_a).unwrap();
        let (mb, rb) = decode_variant_framed(&framed_b).unwrap();
        let mut inner_vc = VariantColumn::with_capacity(2);
        inner_vc.metadata.push_row_meta(0, ma);
        let mut b0 = BufferBackingList::Empty;
        let sv_a = StringView::try_new_inline(ra).unwrap_or_else(|| {
            let i = b0.push(BufferBacking::from_vec(ra.to_vec()));
            StringView::new_outline(ra, i, 0)
        });
        inner_vc.values.push(sv_a);
        inner_vc.metadata.push_row_meta(1, mb);
        let sv_b = StringView::try_new_inline(rb).unwrap_or_else(|| {
            let i = b0.push(BufferBacking::from_vec(rb.to_vec()));
            StringView::new_outline(rb, i, 0)
        });
        inner_vc.values.push(sv_b);
        inner_vc.buffers = b0;
        let list_var = ColumnVector::new(
            LogicalType::List(Box::new(LogicalType::Variant)),
            ColumnData::List {
                offsets: vec![0, 2],
                values: Box::new(ColumnVector::new(
                    LogicalType::Variant,
                    ColumnData::Variant(Box::new(inner_vc)),
                )),
            },
        );
        let prom_lv = merge_and_promote(&list_var, &int_col, NumericDriftMode::Sql3vl);
        let ColumnData::Variant(vc_lv) = &prom_lv.data else {
            panic!("expected Variant");
        };
        let VariantRef::Array(arr) = vc_lv.value_ref(0).unwrap() else {
            panic!("expected Array");
        };
        let VariantRef::Object(e0) = arr.get(0).unwrap() else {
            panic!("expected Object 0");
        };
        let VariantRef::Object(e1) = arr.get(1).unwrap() else {
            panic!("expected Object 1");
        };
        assert!(matches!(e0.get(b"alpha"), Some(VariantRef::Int64(1))));
        assert!(matches!(e1.get(b"beta"), Some(VariantRef::Int64(2))));

        let const_lv = ColumnVector::new(
            LogicalType::List(Box::new(LogicalType::Variant)),
            ColumnData::Constant {
                value: ScalarValue::List(vec![
                    ScalarValue::Variant(framed_a),
                    ScalarValue::Variant(framed_b),
                ]),
                len: 2,
            },
        );
        let prom_clv = merge_and_promote(&const_lv, &int_col, NumericDriftMode::Sql3vl);
        let ColumnData::Variant(vc_clv) = &prom_clv.data else {
            panic!("expected Variant");
        };
        let VariantRef::Array(carr) = vc_clv.value_ref(1).unwrap() else {
            panic!("expected Array");
        };
        let VariantRef::Object(ce1) = carr.get(1).unwrap() else {
            panic!("expected Object");
        };
        assert!(matches!(ce1.get(b"beta"), Some(VariantRef::Int64(2))));
    }

    #[test]
    fn dict_outer_null_stays_null_and_empty_dict_null_merge_is_safe() {
        // Inner dict entry 0 is Absent; outer row 0 is explicit Null with dummy key 0.
        let mut inner = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 42]));
        inner.set_absent(0);
        let dict = ColumnVector::with_validity_and_absent(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Int64),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(vec![0, 0, 1]),
                values: Arc::new(inner),
            },
            Some({
                let mut bm = ValidityBitmap::all_valid(3);
                bm.set_null(0);
                bm
            }),
            None,
        );
        assert!(dict.is_null(0) && !dict.is_absent(0));
        assert!(dict.is_absent(1) && !dict.is_null(1));
        assert!(dict.is_valid(2));

        // Merging non-empty Null batch with 0-row empty Dictionary must not emit OOB key 0.
        let empty_dict = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Int64),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(Vec::new()),
                values: Arc::new(ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(Vec::new()),
                )),
            },
        );
        let nulls = ColumnVector::new(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: 2,
            },
        );
        let merged = merge_and_promote(&nulls, &empty_dict, NumericDriftMode::Sql3vl);
        assert_eq!(merged.len(), 2);
        assert!(merged.is_null(0) && merged.is_null(1));
        assert_eq!(merged.slice_row_typed_scalar(0), ScalarValue::Null);
    }

    #[test]
    fn subtree_encoder_wide_dedup_and_dead_subtree_skip() {
        let mut enc = VariantSubtreeEncoder::with_seed(99);
        for keep_first in [false, true] {
            enc.reset(keep_first);
            assert!(enc.open_container(true));
            for i in 0..32u32 {
                let k = alloc::format!("k{i:02}");
                enc.push_key(k.as_bytes());
                if i == 5 {
                    // Large nested array overwritten (or retained) by duplicate "k05".
                    assert!(enc.open_container(false));
                    for j in 0..20i64 {
                        enc.push_i64(j);
                    }
                    assert!(!enc.close_container());
                } else {
                    enc.push_i64(i64::from(i));
                }
            }
            enc.push_key(b"k05");
            enc.push_i64(777);
            assert!(enc.close_container());

            let (mut meta, mut val) = (Vec::new(), Vec::new());
            assert!(enc.finish_into(&mut meta, &mut val));
            let VariantRef::Object(obj) = VariantRef::decode(&meta, &val).unwrap() else {
                panic!("expected Object");
            };
            assert_eq!(obj.len(), 32);
            if keep_first {
                assert!(matches!(obj.get(b"k05"), Some(VariantRef::Array(a)) if a.len() == 20));
            } else {
                assert!(matches!(obj.get(b"k05"), Some(VariantRef::Int16(777))));
                // Dead 20-element array must not be serialized into val_slab.
                assert!(enc.val_slab.len() <= val.len() + 4);
            }
        }
    }
}
