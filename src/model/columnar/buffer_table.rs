//! Shared backing-buffer table ([`BufferTable`]) and compact inline [`BufIdxRemap`].

use alloc::vec::Vec;

use super::{BufferBacking, StringView};

/// Maximum byte length of a single chunk registered in [`BufferTable`] (`1 GiB`, strictly `< i32::MAX`).
pub const MAX_BUFFER_CHUNK_BYTES: usize = 1 << 30;

const MIN_SCRATCH_CAP: usize = 8 * 1024;
const MAX_SCRATCH_GROW_CAP: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone)]
enum TableBuffer<'src> {
    Shared(BufferBacking<'src>),
    Scratch(Vec<u8>),
}

/// Compact inline `u32` buffer-index remapping table (`[u32; 4]` inline, `Vec<u32>` overflow).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BufIdxRemap {
    inline: [u32; 4],
    len: usize,
    overflow: Vec<u32>,
}

impl BufIdxRemap {
    /// Creates an empty remap table.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inline: [0; 4],
            len: 0,
            overflow: Vec::new(),
        }
    }

    /// Appends the mapped destination buffer index for the next source buffer index.
    #[inline]
    pub fn push(&mut self, dst_idx: u32) {
        if self.len < 4 {
            self.inline[self.len] = dst_idx;
        } else {
            self.overflow.push(dst_idx);
        }
        self.len += 1;
    }

    /// Returns `true` if no entries have been added.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Looks up the remapped destination buffer index for `src_idx`.
    #[inline(always)]
    #[must_use]
    pub fn get(&self, src_idx: u32) -> u32 {
        let i = src_idx as usize;
        if i < 4 {
            self.inline[i]
        } else {
            self.overflow[i - 4]
        }
    }

    /// Rewrites `sv`'s buffer index; inline `<= 12 B` views pass through unchanged.
    #[inline(always)]
    #[must_use]
    pub fn remap_view(&self, sv: StringView) -> StringView {
        match (sv.buf_idx(), sv.offset()) {
            (Some(b), Some(off)) => sv.with_loc(self.get(b), off),
            _ => sv,
        }
    }
}

/// Unified table of shared [`BufferBacking`] slices and exponentially growing decode scratch slabs.
#[derive(Debug, Clone)]
pub struct BufferTable<'src> {
    buffers: Vec<TableBuffer<'src>>,
    active_scratch: Option<u32>,
    next_scratch_cap: usize,
}

impl Default for BufferTable<'_> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<'src> BufferTable<'src> {
    /// Creates an empty [`BufferTable`] with initial scratch capacity of 8 KiB.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffers: Vec::new(),
            active_scratch: None,
            next_scratch_cap: MIN_SCRATCH_CAP,
        }
    }

    #[inline]
    pub(crate) fn register_shared(&mut self, buf: BufferBacking<'src>) -> u32 {
        let idx = u32::try_from(self.buffers.len()).expect("BufferTable exceeded u32::MAX");
        assert!(idx <= i32::MAX as u32, "BufferTable exceeded i32::MAX");
        self.buffers.push(TableBuffer::Shared(buf));
        idx
    }

    /// Registers `slice` split into `<= 1 GiB` zero-copy windows.
    pub fn register_slice_chunked(&mut self, slice: &'src [u8]) -> (u32, u32) {
        let base = self.buffers.len() as u32;
        if slice.is_empty() {
            self.register_shared(BufferBacking::Borrowed(slice));
            return (base, 1);
        }
        let chunks = slice.chunks(MAX_BUFFER_CHUNK_BYTES);
        let count = chunks.len() as u32;
        for c in chunks {
            self.register_shared(BufferBacking::Borrowed(c));
        }
        (base, count)
    }

    /// Copies `bytes` into an owned append-only scratch slab and returns `(buf_id, offset)`.
    pub fn alloc_scratch(&mut self, bytes: &[u8]) -> (u32, u32) {
        if let Some(id) = self.active_scratch
            && let Some(TableBuffer::Scratch(slab)) = self.buffers.get_mut(id as usize)
            && slab.len().saturating_add(bytes.len()) <= MAX_BUFFER_CHUNK_BYTES
            && (slab.len() + bytes.len() <= slab.capacity()
                || slab.capacity() < MAX_SCRATCH_GROW_CAP)
        {
            let off = slab.len() as u32;
            slab.extend_from_slice(bytes);
            return (id, off);
        }
        let cap = self
            .next_scratch_cap
            .max(bytes.len())
            .min(MAX_BUFFER_CHUNK_BYTES);
        self.next_scratch_cap = self
            .next_scratch_cap
            .saturating_mul(2)
            .min(MAX_SCRATCH_GROW_CAP);
        let mut slab = Vec::with_capacity(cap);
        slab.extend_from_slice(bytes);
        let id = u32::try_from(self.buffers.len()).expect("BufferTable exceeded u32::MAX");
        assert!(id <= i32::MAX as u32, "BufferTable exceeded i32::MAX");
        self.buffers.push(TableBuffer::Scratch(slab));
        self.active_scratch = Some(id);
        (id, 0)
    }

    /// Moves existing scratch slabs unchanged into a new `BufferTable<'next>`, reuses old chunk
    /// slots `chunk_base..chunk_base + chunk_count` in-place when possible, and registers
    /// `next_chunk`.
    pub fn rebind_chunk<'next>(
        self,
        chunk_base: u32,
        chunk_count: u32,
        next_chunk: &'next [u8],
    ) -> (BufferTable<'next>, u32, u32) {
        let old_end = (chunk_base + chunk_count) as usize;
        let mut next_bufs: Vec<TableBuffer<'next>> = self
            .buffers
            .into_iter()
            .enumerate()
            .map(|(i, buf)| match buf {
                _ if i >= chunk_base as usize && i < old_end => TableBuffer::Scratch(Vec::new()),
                TableBuffer::Scratch(v) => TableBuffer::Scratch(v),
                TableBuffer::Shared(bk) => TableBuffer::Shared(bk.into_owned()),
            })
            .collect();
        let new_chunks: Vec<TableBuffer<'next>> = if next_chunk.is_empty() {
            alloc::vec![TableBuffer::Shared(BufferBacking::Borrowed(next_chunk))]
        } else {
            next_chunk
                .chunks(MAX_BUFFER_CHUNK_BYTES)
                .map(|c| TableBuffer::Shared(BufferBacking::Borrowed(c)))
                .collect()
        };
        let new_count = new_chunks.len() as u32;
        let new_base = if new_count <= chunk_count && old_end <= next_bufs.len() {
            for (k, c) in new_chunks.into_iter().enumerate() {
                next_bufs[chunk_base as usize + k] = c;
            }
            while next_bufs.len() > (chunk_base + new_count) as usize
                && matches!(next_bufs.last(), Some(TableBuffer::Scratch(v)) if v.is_empty())
                && self.active_scratch != Some((next_bufs.len() - 1) as u32)
            {
                next_bufs.pop();
            }
            chunk_base
        } else {
            if old_end == next_bufs.len() {
                next_bufs.truncate(chunk_base as usize);
            }
            let base = u32::try_from(next_bufs.len()).expect("BufferTable exceeded u32::MAX");
            assert!(
                base.saturating_add(new_count) <= i32::MAX as u32,
                "BufferTable exceeded i32::MAX"
            );
            next_bufs.extend(new_chunks);
            base
        };
        (
            BufferTable {
                buffers: next_bufs,
                active_scratch: self.active_scratch,
                next_scratch_cap: self.next_scratch_cap,
            },
            new_base,
            new_count,
        )
    }

    /// Returns `offset..offset + len` within `buf_id`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get_span(&self, buf_id: u32, offset: u32, len: u32) -> Option<&[u8]> {
        let slice = match self.buffers.get(buf_id as usize)? {
            TableBuffer::Shared(b) => b.as_slice(),
            TableBuffer::Scratch(v) => v.as_slice(),
        };
        let start = offset as usize;
        slice.get(start..start.checked_add(len as usize)?)
    }

    /// Total byte length across all owned scratch slabs in this table.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        self.buffers
            .iter()
            .map(|b| match b {
                TableBuffer::Scratch(v) => v.len(),
                TableBuffer::Shared(_) => 0,
            })
            .fold(0, usize::saturating_add)
    }
}
