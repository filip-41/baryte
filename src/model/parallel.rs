//! Reusable Direct-to-Tape pre-sized builder and cross-chunk container reconciliation helpers.
//!
//! Format-agnostic layer (`model`): any parallel single-document format (JSON, XML, YAML, CSV,
//! CBOR) can pre-size an uninitialized `TreeTape` buffer, write disjoint chunk slices in parallel
//! with parallel first-touch page faults, and reconcile cross-chunk container spans and `max_depth`
//! bounds in `O(K)`.

use alloc::vec::Vec;
use core::mem::{ManuallyDrop, MaybeUninit};

use crate::host::parallel::DisjointBuf;

use super::tape_sink::MAX_TAPE_NODES;
use super::{
    ChildCount, Node, NodeKind, NodeRole, ParseError, ParseErrorKind, TreeTape, node_flags,
};

/// Uninitialized pre-sized flat-tape backing buffer for parallel direct-to-tape construction.
///
/// Allocates via `try_reserve_exact` without zeroing so parallel workers fault pages on first
/// write across cores, then transfers ownership into [`TreeTape`] with zero copies.
pub(crate) struct ParallelTapeBuf {
    buf: Vec<MaybeUninit<Node>>,
}

impl ParallelTapeBuf {
    /// Allocates space for exactly `total_nodes` nodes, guarding against `MAX_TAPE_NODES` and OOM.
    pub(crate) fn new(total_nodes: usize) -> Result<Self, ParseErrorKind> {
        if total_nodes > MAX_TAPE_NODES {
            return Err(ParseErrorKind::NodeLimitExceeded);
        }
        let mut buf = Vec::new();
        if buf.try_reserve_exact(total_nodes).is_err() {
            return Err(ParseErrorKind::OutOfMemory);
        }
        // SAFETY: `MaybeUninit<Node>` requires no initialization; callers write disjoint slices
        // before calling `finish`.
        unsafe {
            buf.set_len(total_nodes);
        }
        Ok(Self { buf })
    }

    /// Creates an empty zero-capacity buffer (for `BUILD == false` validation paths).
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self { buf: Vec::new() }
    }

    /// Returns a lifetime-bound [`DisjointBuf`] view for parallel chunk writers.
    #[inline]
    pub(crate) fn disjoint(&mut self) -> DisjointBuf<'_, MaybeUninit<Node>> {
        DisjointBuf::from_slice(&mut self.buf)
    }

    /// Returns mutable access for serial Phase 2B cross-chunk patching.
    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [MaybeUninit<Node>] {
        &mut self.buf
    }

    /// Transfers the fully initialized node buffer (plus optional decoded-scalar `arena`) into a
    /// [`TreeTape`] with zero copies.
    ///
    /// # Safety
    /// Every element in `0..self.buf.len()` must have been initialized by Phase 2A / 2B.
    pub(crate) unsafe fn finish<'src>(
        self,
        src: &'src [u8],
        arena: Vec<u8>,
        mut counts: Vec<ChildCount>,
        root_close: u64,
    ) -> TreeTape<'src> {
        if counts.len() > 1 {
            counts.sort_unstable_by_key(|c| c.node);
        }
        let len = self.buf.len();
        let cap = self.buf.capacity();
        let mut md = ManuallyDrop::new(self.buf);
        // SAFETY: `MaybeUninit<Node>` has identical layout/alignment to `Node`, and caller
        // guarantees all `len` slots are initialized.
        let nodes = unsafe { Vec::from_raw_parts(md.as_mut_ptr().cast::<Node>(), len, cap) };
        TreeTape::from_parallel_parts(src, nodes, arena, counts, root_close)
    }
}

/// Patches a container node's span `n` and direct-child count (`flags` or overflow `ChildCount`).
/// Shared between Phase 2A local container closes and Phase 2B cross-chunk container closes.
/// Returns `false` on allocation failure when pushing an overflow `ChildCount`.
#[inline(always)]
pub(crate) fn patch_container_node(
    node: &mut Node,
    open_global_idx: u32,
    cur_global_idx: u32,
    children: u32,
    counts: &mut Vec<ChildCount>,
) -> bool {
    node.n = cur_global_idx - open_global_idx;
    if children < u32::from(node_flags::CONTAINER_MAX_CHILDREN) {
        node.flags = children as u16;
        true
    } else {
        node.flags = node_flags::CONTAINER_MAX_CHILDREN;
        if counts.try_reserve(1).is_err() {
            return false;
        }
        counts.push(ChildCount {
            node: open_global_idx,
            count: children,
        });
        true
    }
}

/// Disjoint direct-to-tape cursor for one parallel chunk (`&mut tape[tape_base..tape_base + n]`).
pub(crate) struct ChunkTapeWriter<'a> {
    slice: &'a mut [MaybeUninit<Node>],
    tape_base: u32,
    pos: u32,
}

impl<'a> ChunkTapeWriter<'a> {
    /// Creates a writer over chunk `c`'s pre-sized disjoint tape slice.
    #[inline(always)]
    pub(crate) fn new(slice: &'a mut [MaybeUninit<Node>], tape_base: u32) -> Self {
        Self {
            slice,
            tape_base,
            pos: 0,
        }
    }

    /// Global node index of the next node to be written.
    #[inline(always)]
    pub(crate) const fn cur_global_idx(&self) -> u32 {
        self.tape_base + self.pos
    }

    /// Number of nodes written in this chunk so far.
    #[inline(always)]
    pub(crate) const fn written(&self) -> u32 {
        self.pos
    }

    /// Appends one node and returns its global index.
    #[inline(always)]
    pub(crate) fn write(
        &mut self,
        lo: u64,
        n: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> u32 {
        let g_idx = self.tape_base + self.pos;
        let p = self.pos as usize;
        if p < self.slice.len() {
            // SAFETY: Checked `p < self.slice.len()`.
            unsafe {
                self.slice
                    .get_unchecked_mut(p)
                    .write(Node::new_raw(lo, n, kind, role, flags));
            }
            self.pos += 1;
        }
        g_idx
    }

    /// Appends `count` consecutive single-byte `Array`/`Value` open nodes starting at `start_lo`
    /// in a 4×-unrolled loop. Returns the global index of the first node written.
    #[inline(always)]
    pub(crate) fn write_array_run(&mut self, start_lo: u64, count: usize) -> u32 {
        let first_g = self.tape_base + self.pos;
        let p = self.pos as usize;
        let avail = self.slice.len().saturating_sub(p);
        let n = count.min(avail);
        if n == 0 {
            return first_g;
        }
        let hi = 1u64
            | (u64::from(NodeKind::Array as u8) << 32)
            | (u64::from(NodeRole::Value as u8) << 40);
        // SAFETY: `p + n <= self.slice.len()`, and `Node` is `#[repr(C, align(8))]` (16 bytes).
        unsafe {
            let mut dst = self.slice.as_mut_ptr().add(p).cast::<u64>();
            let mut i = 0usize;
            while i + 4 <= n {
                let lo = start_lo + i as u64;
                dst.write(lo);
                dst.add(1).write(hi);
                dst.add(2).write(lo + 1);
                dst.add(3).write(hi);
                dst.add(4).write(lo + 2);
                dst.add(5).write(hi);
                dst.add(6).write(lo + 3);
                dst.add(7).write(hi);
                dst = dst.add(8);
                i += 4;
            }
            while i < n {
                dst.write(start_lo + i as u64);
                dst.add(1).write(hi);
                dst = dst.add(2);
                i += 1;
            }
        }
        self.pos += n as u32;
        first_g
    }

    /// Patches a container opened and closed inside this chunk. Returns `false` on OOM.
    #[inline(always)]
    pub(crate) fn patch_local_close(
        &mut self,
        open_global_idx: u32,
        children: u32,
        local_counts: &mut Vec<ChildCount>,
    ) -> bool {
        let cur_g = self.tape_base + self.pos;
        if let Some(rel) = open_global_idx.checked_sub(self.tape_base)
            && (rel as usize) < (self.pos as usize)
        {
            let rel = rel as usize;
            // SAFETY: `self.pos as usize <= self.slice.len()` and `self.slice[..self.pos as usize]`
            // is initialized by prior `write` / `write_array_run` calls.
            let node = unsafe { self.slice.get_unchecked_mut(rel).assume_init_mut() };
            return patch_container_node(node, open_global_idx, cur_g, children, local_counts);
        }
        true
    }

    /// Patches an `Array`/`Value` container opened and closed inside this chunk with `< 65535`
    /// children using a single 8-byte write.
    #[inline(always)]
    pub(crate) fn patch_local_array_small(&mut self, open_global_idx: u32, children: u32) {
        let cur_g = self.tape_base + self.pos;
        if let Some(rel) = open_global_idx.checked_sub(self.tape_base)
            && (rel as usize) < (self.pos as usize)
        {
            let rel = rel as usize;
            let hi = u64::from(cur_g - open_global_idx)
                | (u64::from(NodeKind::Array as u8) << 32)
                | (u64::from(NodeRole::Value as u8) << 40)
                | (u64::from(children) << 48);
            // SAFETY: `rel < self.pos as usize <= self.slice.len()`, so `Node` at `rel` is
            // 8-byte aligned and initialized.
            unsafe {
                self.slice
                    .as_mut_ptr()
                    .add(rel)
                    .cast::<u64>()
                    .add(1)
                    .write(hi);
            }
        }
    }
}

/// Cross-chunk open container frame tracked on Phase 2B's global stack.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GlobalContainerFrame {
    pub kind: NodeKind,
    pub open_node_idx: u32,
    pub children: u32,
}

/// Run-length-compressed local depth-peak record emitted by Phase 2A for exact chronological
/// `max_depth` error interleaving in Phase 2B (1-byte-stride open runs).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DepthPeak {
    /// Byte offset of the first opening token in this strictly-increasing depth run.
    pub open_pos: usize,
    /// Number of consecutive opens (`>= 1`) whose offsets are `open_pos + 0..count`.
    pub count: u32,
    /// Signed relative depth (`local_depth - unmatched_closes`) reached by `open_pos`.
    pub start_rel_depth: i32,
}

/// Checks `peaks` (sorted by `open_pos`) for any opening token strictly before `limit_pos` whose
/// absolute depth `base_depth + rel_depth` exceeds `max_depth` (overflow-safe for any `max_depth`).
#[inline]
pub(crate) fn check_depth_peaks_before(
    peaks: &[DepthPeak],
    base_depth: usize,
    max_depth: usize,
    limit_pos: usize,
) -> Result<(), ParseError> {
    let base = base_depth as i64;
    let limit_d = (max_depth as u64).min((i64::MAX - 1) as u64) as i64;
    for pk in peaks {
        if pk.open_pos >= limit_pos {
            break;
        }
        let start_d = base + i64::from(pk.start_rel_depth);
        let max_in_run = start_d + i64::from(pk.count) - 1;
        if max_in_run > limit_d {
            let delta = (limit_d + 1 - start_d).max(0) as usize;
            let exceed_pos = pk.open_pos + delta;
            if exceed_pos < limit_pos {
                return Err(ParseError::new(exceed_pos, ParseErrorKind::DepthExceeded));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_tape_writer_patch_ignores_unwritten_or_out_of_range_indices() {
        let mut backing = [MaybeUninit::<Node>::uninit(); 4];
        let mut w = ChunkTapeWriter::new(&mut backing, 10);
        let g0 = w.write(0, 1, NodeKind::Array, NodeRole::Value, 0);
        assert_eq!(g0, 10);
        assert_eq!(w.written(), 1);

        let mut counts = Vec::new();
        // Below `tape_base` and `>= tape_base + pos` (uninitialized slots) are safely ignored.
        assert!(w.patch_local_close(9, 1, &mut counts));
        assert!(w.patch_local_close(11, 1, &mut counts));
        assert!(w.patch_local_close(13, 1, &mut counts));
        w.patch_local_array_small(9, 1);
        w.patch_local_array_small(11, 1);
        w.patch_local_array_small(13, 1);

        // Patching an initialized slot (`rel < pos`) updates it as expected.
        let _g1 = w.write(1, 1, NodeKind::True, NodeRole::Value, 0);
        w.patch_local_array_small(g0, 1);
        // SAFETY: Slot 0 was written by `w.write` above.
        let n0 = unsafe { backing[0].assume_init_read() };
        assert_eq!(n0.n, 2);
        assert_eq!(n0.flags, 1);
    }
}
