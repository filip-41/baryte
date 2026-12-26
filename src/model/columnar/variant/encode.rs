//! Parquet VARIANT v1 metadata builder, streaming subtree encoder, and scalar encoders.

use alloc::vec;
use alloc::vec::Vec;

use super::super::hash::{DEFAULT_HASH_SEED, hash_bytes};
use super::super::{ScalarValue, TimeUnit};
use super::{
    BASIC_ARRAY, BASIC_OBJECT, BASIC_PRIMITIVE, BASIC_SHORT_STRING, MAX_VARIANT_DEPTH, PRIM_BINARY,
    PRIM_DATE, PRIM_DECIMAL4, PRIM_DECIMAL8, PRIM_DECIMAL16, PRIM_DOUBLE, PRIM_FALSE, PRIM_INT8,
    PRIM_INT16, PRIM_INT32, PRIM_INT64, PRIM_LONG_STRING, PRIM_TIMESTAMP_NTZ_MICROS,
    PRIM_TIMESTAMP_NTZ_NANOS, PRIM_TIMESTAMP_UTC_MICROS, PRIM_TIMESTAMP_UTC_NANOS, PRIM_TRUE,
    VARIANT_EMPTY_METADATA, VARIANT_NULL_BYTE, decode_variant_framed, make_header, uint_byte_size,
    write_le_uint, write_offsets_and_slices,
};

fn write_sorted_metadata(out: &mut Vec<u8>, sorted_unique_keys: &[&[u8]]) {
    if sorted_unique_keys.is_empty() {
        out.extend_from_slice(&VARIANT_EMPTY_METADATA);
        return;
    }
    let total_bytes: usize = sorted_unique_keys.iter().map(|k| k.len()).sum();
    let off_size = uint_byte_size(total_bytes.max(sorted_unique_keys.len()));
    out.reserve(1 + (sorted_unique_keys.len() + 2) * (off_size as usize) + total_bytes);
    out.push(1u8 | (1u8 << 4) | ((off_size - 1) << 6));
    write_le_uint(out, sorted_unique_keys.len() as u32, off_size);
    write_offsets_and_slices(out, off_size, sorted_unique_keys.iter().copied());
}

/// Encodes a sorted deduplicated slice of UTF-8 field names into Parquet VARIANT v1 metadata bytes.
#[must_use]
pub fn encode_variant_metadata(sorted_unique_keys: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    write_sorted_metadata(&mut out, sorted_unique_keys);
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
    /// Creates an empty metadata builder with a deterministic default hash seed.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::with_seed(DEFAULT_HASH_SEED)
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
        write_sorted_metadata(meta_out, &sorted_refs);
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
    pub(super) val_slab: Vec<u8>,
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
    /// Creates an empty reusable streaming subtree encoder with a deterministic default hash seed.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_seed(DEFAULT_HASH_SEED)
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

    /// Encodes a borrowed [`crate::model::value_view::ValueView`] into Parquet VARIANT v1 bytes.
    /// Returns `false` for `List`/`Struct` or overflowing `BigInt`/`Timestamp64` values.
    #[inline(never)]
    pub(crate) fn encode_value_view(
        out: &mut Vec<u8>,
        view: crate::model::value_view::ValueView<'_>,
    ) -> bool {
        use crate::model::value_view::ValueView;
        match view {
            ValueView::Null | ValueView::Absent => encode_null(out),
            ValueView::Bool(b) => encode_bool(out, b),
            ValueView::Int32(v) => encode_i32(out, v),
            ValueView::Int64(v) => encode_i64(out, v),
            ValueView::UInt64(v) => match i64::try_from(v) {
                Ok(n) => encode_i64(out, n),
                Err(_) => encode_decimal16(out, i128::from(v), 0),
            },
            ValueView::Int128(v) => encode_decimal16(out, v.get(), 0),
            ValueView::Decimal128 {
                value,
                precision,
                scale,
            } => encode_decimal(out, value.get(), precision, scale),
            ValueView::Date32(d) => encode_date32(out, d),
            ValueView::Timestamp64 { ticks, unit, tz_id } => {
                if !encode_timestamp64(out, ticks, tz_id, unit) {
                    return false;
                }
            }
            ValueView::Float64(f) => encode_f64(out, f),
            ValueView::Utf8(b) => encode_str(out, b),
            ValueView::Binary(b) => encode_binary(out, b),
            ValueView::Variant(b) => match decode_variant_framed(b) {
                Some((_, raw)) if !raw.is_empty() => out.extend_from_slice(raw),
                _ => encode_null(out),
            },
            ValueView::BigInt { .. } | ValueView::List(_) | ValueView::Struct(_) => return false,
        }
        true
    }

    /// Encodes an owned [`ScalarValue`] into Parquet VARIANT v1 bytes.
    pub fn encode_scalar(out: &mut Vec<u8>, val: &ScalarValue) {
        if encode_value_view(out, val.as_view()) {
            return;
        }
        match val {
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
            _ => encode_null(out),
        }
    }
}
