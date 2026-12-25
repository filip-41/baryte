//! Persistent [`VmStore`] pairing [`BufferTable`] and [`ValueArena`] with `O(writes + allocs)`
//! chunk-boundary detach and mid-chunk copying compaction.

use alloc::vec;
use alloc::vec::Vec;

use crate::engine::EngineError;
use crate::engine::budget::BudgetChunker;
use crate::model::columnar::{BufferTable, MAX_BUFFER_CHUNK_BYTES, ScalarValue};
use crate::model::value::{
    ARENA_FLAG_OLD, ARENA_FLAG_SHARED, ArenaSlot, ArenaSlotKind, ValueArena, ValueHandle, ValueTag,
};

use super::exec::ForkFrame;

pub(crate) const DEFAULT_COMPACTION_THRESHOLD_BYTES: usize = 64 * 1024;

/// Persistent VM memory store separating [`BufferTable`] + [`ValueArena`] from per-step execution.
pub struct VmStore<'src> {
    /// Unified backing-buffer and scratch string table.
    pub buffers: BufferTable<'src>,
    /// Cold container arena with `SHARED` COW and `dirty_old_slots`.
    pub arena: ValueArena,
    chunk_base_buf: u32,
    chunk_buf_count: u32,
    chunk_src: &'src [u8],
    /// Fast-path flag: `false` on pure-scalar pipelines so chunk-boundary detach runs in O(1).
    pub has_live_tree_nodes: bool,
    /// Mid-chunk copying compaction threshold in owned scratch bytes.
    pub compaction_threshold_bytes: usize,
    /// Total mid-chunk copying compactions executed.
    pub compactions_run: u64,
}

impl<'src> VmStore<'src> {
    /// Creates a new [`VmStore`] bound to `chunk_src`.
    #[must_use]
    pub fn new(chunk_src: &'src [u8]) -> Self {
        let mut buffers = BufferTable::new();
        let (chunk_base_buf, chunk_buf_count) = buffers.register_slice_chunked(chunk_src);
        Self {
            buffers,
            arena: ValueArena::new(),
            chunk_base_buf,
            chunk_buf_count,
            chunk_src,
            has_live_tree_nodes: false,
            compaction_threshold_bytes: DEFAULT_COMPACTION_THRESHOLD_BYTES,
            compactions_run: 0,
        }
    }

    /// Resolves any string or binary [`ValueHandle`] to its byte slice.
    #[inline]
    #[must_use]
    pub fn str_bytes<'a>(&'a self, h: &'a ValueHandle) -> &'a [u8] {
        if let Some(inline) = h.inline_bytes() {
            inline
        } else if let Some((buf_id, off, len)) = h.as_span() {
            self.buffers.get_span(buf_id, off, len).unwrap_or(&[])
        } else {
            &[]
        }
    }

    /// Interns owned bytes into an inline `<= 14 B` handle or scratch [`BufferTable`] span.
    #[inline]
    pub fn alloc_owned_str(&mut self, bytes: &[u8]) -> ValueHandle {
        ValueHandle::try_str_inline(bytes).unwrap_or_else(|| {
            let (id, off) = self.buffers.alloc_scratch(bytes);
            ValueHandle::from_str_span(id, off, bytes.len() as u32)
        })
    }

    /// Creates a zero-copy string handle referencing `off..off + len` inside the active chunk.
    #[inline]
    pub fn alloc_chunk_str(&mut self, off: u32, len: u32) -> ValueHandle {
        let start = off as usize;
        let Some(slice) = self
            .chunk_src
            .get(start..start.saturating_add(len as usize))
        else {
            return ValueHandle::NULL;
        };
        if let Some(inline) = ValueHandle::try_str_inline(slice) {
            return inline;
        }
        let (win, local) = (
            start / MAX_BUFFER_CHUNK_BYTES,
            start % MAX_BUFFER_CHUNK_BYTES,
        );
        if local.saturating_add(len as usize) <= MAX_BUFFER_CHUNK_BYTES
            && (win as u32) < self.chunk_buf_count
        {
            ValueHandle::from_str_span(self.chunk_base_buf + win as u32, local as u32, len)
        } else {
            self.alloc_owned_str(slice)
        }
    }

    /// Allocates an array container in [`ValueArena`].
    #[inline]
    pub fn alloc_array(&mut self, elems: Vec<ValueHandle>) -> ValueHandle {
        self.has_live_tree_nodes = true;
        self.arena.alloc_array(elems)
    }

    /// Allocates an object container in [`ValueArena`].
    #[inline]
    pub fn alloc_object(&mut self, entries: Vec<(ValueHandle, ValueHandle)>) -> ValueHandle {
        self.has_live_tree_nodes = true;
        self.arena.alloc_object(entries)
    }

    /// Marks an arena container handle as `ARENA_FLAG_SHARED`.
    #[inline]
    pub fn mark_shared(&mut self, val: ValueHandle) {
        self.arena.mark_shared(val);
    }

    /// Converts an owned [`ScalarValue`] into a [`ValueHandle`].
    pub fn from_scalar(&mut self, val: &ScalarValue) -> ValueHandle {
        match val {
            ScalarValue::Null => ValueHandle::NULL,
            ScalarValue::Absent => ValueHandle::ABSENT,
            &ScalarValue::Bool(b) => ValueHandle::from_bool(b),
            &ScalarValue::Int32(n) | &ScalarValue::Date32(n) => ValueHandle::from_i64(i64::from(n)),
            &ScalarValue::Int64(n) | &ScalarValue::Timestamp64 { ticks: n, .. } => {
                ValueHandle::from_i64(n)
            }
            &ScalarValue::Int128(n) => i64::try_from(n)
                .map_or_else(|_| ValueHandle::from_f64(n as f64), ValueHandle::from_i64),
            &ScalarValue::Decimal128 { value, scale, .. } => {
                let (mut f, mut b, mut e) = (1.0f64, 10.0f64, i32::from(scale).unsigned_abs());
                while e > 0 {
                    if (e & 1) != 0 {
                        f *= b;
                    }
                    b *= b;
                    e >>= 1;
                }
                ValueHandle::from_f64(if scale >= 0 {
                    (value as f64) / f
                } else {
                    (value as f64) * f
                })
            }
            &ScalarValue::Float64(f) => ValueHandle::from_f64(f),
            ScalarValue::Utf8(s) => self.alloc_owned_str(s.as_bytes()),
            ScalarValue::Binary(b) | ScalarValue::Variant(b) => ValueHandle::try_bytes_inline(b)
                .unwrap_or_else(|| {
                    let (id, off) = self.buffers.alloc_scratch(b);
                    ValueHandle::from_bytes_span(id, off, b.len() as u32)
                }),
        }
    }

    /// Sets `key` to `new_val` on object slot `obj_slot` with `SHARED` COW and `dirty_old_slots`.
    pub fn set_object_field(
        &mut self,
        obj_slot: u32,
        key: ValueHandle,
        new_val: ValueHandle,
    ) -> ValueHandle {
        let target = self.arena.prepare_object_write(obj_slot);
        let key_bytes = self.str_bytes(&key).to_vec();
        let pos = self.arena.slot(target).and_then(|s| match &s.kind {
            ArenaSlotKind::Object(es) => {
                es.iter().position(|(k, _)| self.str_bytes(k) == key_bytes)
            }
            _ => None,
        });
        if let Some(ArenaSlot {
            kind: ArenaSlotKind::Object(es),
            ..
        }) = self.arena.slot_mut(target)
        {
            if let Some(p) = pos {
                es[p].1 = new_val;
            } else {
                es.push((key, new_val));
            }
        }
        ValueHandle::from_arena_object(target)
    }

    /// Reports total estimated heap bytes owned by this store (arena + scratch slabs).
    #[inline]
    #[must_use]
    pub fn estimated_owned_bytes(&self) -> usize {
        self.arena
            .estimated_bytes()
            .saturating_add(self.buffers.scratch_bytes())
    }

    /// Updates `chunker` with this store's current owned memory footprint.
    #[inline]
    pub fn sync_budget(&self, chunker: &mut BudgetChunker<'_>) -> Result<(), EngineError> {
        chunker.set_usage(self.estimated_owned_bytes())
    }

    #[inline]
    fn make_span(tag: ValueTag, buf_id: u32, off: u32, len: u32) -> ValueHandle {
        if tag == ValueTag::BytesSpan {
            ValueHandle::from_bytes_span(buf_id, off, len)
        } else {
            ValueHandle::from_str_span(buf_id, off, len)
        }
    }

    fn for_each_slot_handle(kind: &mut ArenaSlotKind, mut f: impl FnMut(&mut ValueHandle)) {
        match kind {
            ArenaSlotKind::Array(elems) => elems.iter_mut().for_each(&mut f),
            ArenaSlotKind::Object(entries) => entries.iter_mut().for_each(|(k, v)| {
                f(k);
                f(v);
            }),
        }
    }

    fn detach_handle(buffers: &mut BufferTable<'src>, base: u32, count: u32, h: &mut ValueHandle) {
        if let Some((bid, off, len)) = h.as_span()
            && bid >= base
            && bid < base + count
        {
            let bytes = buffers.get_span(bid, off, len).unwrap_or(&[]).to_vec();
            let (nb, noff) = buffers.alloc_scratch(&bytes);
            *h = Self::make_span(h.tag(), nb, noff, len);
        }
    }

    fn detach_slot(&mut self, slot_idx: usize) {
        let (base, count) = (self.chunk_base_buf, self.chunk_buf_count);
        if let Some(slot) = self.arena.slot_mut(slot_idx as u32) {
            Self::for_each_slot_handle(&mut slot.kind, |v| {
                Self::detach_handle(&mut self.buffers, base, count, v)
            });
            slot.flags |= ARENA_FLAG_OLD;
        }
    }

    /// Linear `O(writes + allocs)` chunk-boundary detach and zero-copy scratch preservation.
    pub fn detach_and_rebind<'next>(
        mut self,
        next_chunk: &'next [u8],
        live_roots: &mut [ValueHandle],
        fork_roots: &mut [ForkFrame],
    ) -> VmStore<'next> {
        if self.has_live_tree_nodes {
            for id in self.arena.take_dirty_old_slots() {
                self.detach_slot(id as usize);
            }
            for id in self.arena.alloc_watermark()..self.arena.len() {
                self.detach_slot(id);
            }
            self.arena.seal_chunk();
        }
        let (base, count) = (self.chunk_base_buf, self.chunk_buf_count);
        for v in live_roots
            .iter_mut()
            .chain(fork_roots.iter_mut().map(|f| &mut f.saved_val))
        {
            Self::detach_handle(&mut self.buffers, base, count, v);
        }
        let (buffers, chunk_base_buf, chunk_buf_count) =
            self.buffers.rebind_chunk(base, count, next_chunk);
        VmStore {
            buffers,
            chunk_base_buf,
            chunk_buf_count,
            chunk_src: next_chunk,
            ..self
        }
    }

    /// Mid-chunk copying compaction tracing every live root slice and `fork_roots`.
    pub fn compact_if_needed(
        &mut self,
        root_slices: &mut [&mut [ValueHandle]],
        fork_roots: &mut [ForkFrame],
        force: bool,
    ) -> bool {
        if !force && self.buffers.scratch_bytes() < self.compaction_threshold_bytes {
            return false;
        }
        self.compactions_run += 1;
        let (mut remap, mut new_slots, mut worklist) =
            (vec![None; self.arena.len()], Vec::new(), Vec::new());
        let mut new_bufs: BufferTable<'src> = BufferTable::new();
        let (new_base, new_count) = new_bufs.register_slice_chunked(self.chunk_src);
        let (old_base, old_count, old_bufs) =
            (self.chunk_base_buf, self.chunk_buf_count, &self.buffers);

        let rewrite = |val: &mut ValueHandle,
                       remap: &mut [Option<u32>],
                       wl: &mut Vec<u32>,
                       nb: &mut BufferTable<'src>| {
            if let Some(old_slot) = val.arena_slot()
                && let Some(entry) = remap.get_mut(old_slot as usize)
            {
                let id = *entry.get_or_insert_with(|| {
                    let n = wl.len() as u32;
                    wl.push(old_slot);
                    n
                });
                *val = match val.tag() {
                    ValueTag::ArenaArr => ValueHandle::from_arena_array(id),
                    ValueTag::ArenaObj => ValueHandle::from_arena_object(id),
                    _ => *val,
                };
            } else if let Some((bid, off, len)) = val.as_span() {
                let (db, doff) = if bid >= old_base && bid < old_base + old_count {
                    (new_base + (bid - old_base), off)
                } else {
                    nb.alloc_scratch(old_bufs.get_span(bid, off, len).unwrap_or(&[]))
                };
                *val = Self::make_span(val.tag(), db, doff, len);
            }
        };

        for s in root_slices.iter_mut() {
            s.iter_mut()
                .for_each(|v| rewrite(v, &mut remap, &mut worklist, &mut new_bufs));
        }
        fork_roots
            .iter_mut()
            .for_each(|f| rewrite(&mut f.saved_val, &mut remap, &mut worklist, &mut new_bufs));
        let mut cur = 0;
        while cur < worklist.len() {
            let old_id = worklist[cur];
            cur += 1;
            let Some(mut slot) = self.arena.slot(old_id).cloned() else {
                continue;
            };
            Self::for_each_slot_handle(&mut slot.kind, |v| {
                rewrite(v, &mut remap, &mut worklist, &mut new_bufs)
            });
            slot.flags &= ARENA_FLAG_SHARED;
            new_slots.push(slot);
        }
        self.arena.replace_compacted(new_slots);
        (self.buffers, self.chunk_base_buf, self.chunk_buf_count) = (new_bufs, new_base, new_count);
        self.has_live_tree_nodes = self.arena.has_live_containers;
        true
    }
}
